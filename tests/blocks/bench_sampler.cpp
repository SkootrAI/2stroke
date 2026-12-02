// Timing of the block sampler and its 2 % gate (not a ctest; run under tools/gpu-guard.sh):
// twostroke_bench_blocks [filter]. Each figure is device time per sample() call (two launches) in graph replay: 50 calls
// in one graph, replayed 10 times. The builds are measured in turns, in an order that rotates each round; a ratio is
// taken within a round, and its median over the rounds counts. The gate is for the build that select() picks for a
// released shape, against the build with every size a constant; the other ratios are for information.
// Run one test per process (each is well under 3 minutes). One device arena and one pinned buffer for the whole process:
// host memory that is registered and moved while the GPU works is a suspect of eGPU hangs.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "backend/backend.h"
#include "blocks/sampler/sampler.h"
#include "core/test.h"
#include "kernels/dense/dense_format.h"
#include "kernels/sampling/sampling.h"
#include "sampler_fixed.h"

using namespace ts;
using namespace ts::backend;
using namespace ts::blocks::sampler;
namespace ik = ts::kernels::sampling;

namespace {

constexpr int kPerGraph = 50, kReplays = 10, kRounds = 21;

void ok_or_throw(const Status& s) {
  if (!s.is_ok()) throw std::runtime_error(s.to_string());
}

struct Gpu {
  static constexpr size_t kArena = size_t{1} << 30, kPinned = size_t{4} << 20;
  std::unique_ptr<Backend> backend;
  std::unique_ptr<Device> dev;
  std::unique_ptr<Stream> s;
  Buffer arena, pinned;
  static Gpu& get() {
    static std::unique_ptr<Gpu> g;
    if (!g) {
      auto b = create_default_backend();
      if (!b.is_ok() || (*b)->device_count() < 1) SKIP("no GPU backend");
      const auto take = [](auto r) {
        ok_or_throw(r.status());
        return std::move(*r);
      };
      g = std::make_unique<Gpu>();
      g->backend = std::move(*b);
      g->dev = take(g->backend->open_device(0));
      g->s = take(g->dev->create_stream());
      g->arena = take(g->dev->alloc(kArena));
      g->pinned = take(g->dev->alloc(kPinned, MemoryKind::kHostPinned));
      std::printf("  [device 0: %s]\n", g->dev->info().arch.c_str());
    }
    return *g;
  }
};

// Zeroed memory of the arena, from its start again for every Pool.
class Pool {
 public:
  explicit Pool(Gpu& g) : g_(g) { ok_or_throw(g_.s->synchronize()); }
  void* raw(size_t bytes) {
    const size_t off = used_;
    used_ = (used_ + bytes + 511) / 256 * 256;
    if (used_ > Gpu::kArena) throw std::runtime_error("the bench arena is too small");
    ok_or_throw(g_.dev->fill_bytes_async(g_.arena, off, 0, bytes, *g_.s));
    return g_.arena.as<uint8_t>() + off;
  }
  template <typename T>
  T* zeros(size_t n) { return static_cast<T*>(raw(n * sizeof(T))); }
  // p[i] = fn(i), through the pinned buffer in pieces.
  template <typename T, typename F>
  void put(T* p, size_t n, const F& fn) {
    const size_t per = Gpu::kPinned / sizeof(T);
    const size_t off = static_cast<size_t>(reinterpret_cast<uint8_t*>(p) - g_.arena.as<uint8_t>());
    for (size_t at = 0; at < n; at += per) {
      const size_t c = std::min(per, n - at);
      ok_or_throw(g_.s->synchronize());
      for (size_t i = 0; i < c; ++i) g_.pinned.as<T>()[i] = fn(at + i);
      ok_or_throw(g_.dev->copy_to_device_async(g_.arena, off + at * sizeof(T), g_.pinned.data(), c * sizeof(T), *g_.s));
    }
    ok_or_throw(g_.s->synchronize());
  }

 private:
  Gpu& g_;
  size_t used_ = 0;
};

struct Setup {
  Pool pool;
  SamplerArgs a;
  ik::SampleArgs k;
  model::StepBatch batch;
  SampleParams* params = nullptr;
  Setup(Gpu& g, int V, int ld, int B) : pool(g) {
    const int S = B + 1;
    a.vocab = V;
    a.logits_ld = ld;
    a.ban_ids[0] = V - 50;
    float* logits = pool.zeros<float>(static_cast<size_t>(B) * ld);
    kernels::dense::Rng r(5);
    pool.put(logits, static_cast<size_t>(B) * ld, [&](size_t) { return static_cast<float>(30.0 * std::tanh(4.0 * r.normal() / 30.0)); });
    int32_t* seq = pool.zeros<int32_t>(B);
    pool.put(seq, B, [](size_t i) { return static_cast<int32_t>(i); });
    a.logits = logits;
    a.rows = B;
    a.row_seq = seq;
    a.row_logit = seq;
    params = pool.zeros<SampleParams>(B);
    a.params = params;
    a.counts = pool.zeros<uint16_t>(static_cast<size_t>(S) * counts_ld(V));
    a.seen = pool.zeros<uint32_t>(static_cast<size_t>(S) * mask_words(V));
    a.rng_step = pool.zeros<uint64_t>(S);
    a.bias_ids = pool.zeros<int32_t>(static_cast<size_t>(B) * kMaxLogitBias);
    a.bias_values = pool.zeros<float>(static_cast<size_t>(B) * kMaxLogitBias);
    a.out_token = pool.zeros<int32_t>(B);
    a.next_ids = pool.zeros<int32_t>(B);
    a.out_logprob = pool.zeros<float>(B);
    a.top_ids = pool.zeros<int32_t>(static_cast<size_t>(B) * kMaxTopLogprobs);
    a.top_logprobs = pool.zeros<float>(static_cast<size_t>(B) * kMaxTopLogprobs);
    a.error = pool.zeros<uint32_t>(S);
    a.max_seqs = S;
    a.ws_bytes = workspace_bytes(V, B);
    if (V == model::kVocab) a.ws_bytes = std::max(a.ws_bytes, ik::sample_workspace_bytes(B));
    a.ws = pool.raw(a.ws_bytes);
    if (V != model::kVocab || ld != model::kLogitsLd) return;
    // The same buffers for the Inkling sampler (its strides are the same at this size).
    batch.rows = batch.tokens = B;
    batch.row_seq = a.row_seq;
    batch.row_logit = a.row_logit;
    k.logits = a.logits;
    k.rows = B;
    k.batch = &batch;
    k.params = reinterpret_cast<const ik::SampleParams*>(params);
    k.counts = a.counts;
    k.seen = a.seen;
    k.rng_step = a.rng_step;
    k.bias_ids = a.bias_ids;
    k.bias_values = a.bias_values;
    k.out_token = a.out_token;
    k.next_ids = a.next_ids;
    k.out_logprob = a.out_logprob;
    k.top_ids = a.top_ids;
    k.top_logprobs = a.top_logprobs;
    k.seqs.max_seqs = S;
    k.seqs.error = a.error;
    k.ws.ptr = a.ws;
    k.ws.bytes = a.ws_bytes;
  }
};

struct Timer {
  Device& d;
  Stream& s;
  std::unique_ptr<Graph> g;
  Timer(Device& dev, Stream& st, const std::function<Status()>& launch) : d(dev), s(st) {
    for (int i = 0; i < 5; ++i) ok_or_throw(launch());
    ok_or_throw(s.synchronize());
    ok_or_throw(s.begin_capture());
    for (int i = 0; i < kPerGraph; ++i) ok_or_throw(launch());
    auto r = s.end_capture();
    ok_or_throw(r.status());
    g = std::move(*r);
    ok_or_throw(g->launch(s));
    ok_or_throw(s.synchronize());
  }
  double us() {
    ok_or_throw(g->launch(s));
    ok_or_throw(s.synchronize());
    auto e0 = d.create_event();
    auto e1 = d.create_event();
    ok_or_throw(e0.status());
    ok_or_throw(e1.status());
    ok_or_throw((*e0)->record(s));
    for (int r = 0; r < kReplays; ++r) ok_or_throw(g->launch(s));
    ok_or_throw((*e1)->record(s));
    ok_or_throw((*e1)->synchronize());
    auto ms = (*e1)->elapsed_ms_since(**e0);
    ok_or_throw(ms.status());
    return *ms * 1000.0 / (kPerGraph * kReplays);
  }
};

struct Cfg {
  const char* name;
  float temp, top_p, min_p;
  int top_k;
  uint32_t flags;
  int ntop;
  float pen;
};
const Cfg kCfgs[] = {
    {"greedy", 0.0f, 1.0f, 0.0f, 0, 0, 0, 0.0f},
    {"greedy + penalties + logprobs(5)", 0.0f, 1.0f, 0.0f, 0, kSampleLogprobs, 5, 0.5f},
    {"temperature 0.8", 0.8f, 1.0f, 0.0f, 0, 0, 0, 0.0f},
    {"temperature 0.8 + ban", 0.8f, 1.0f, 0.0f, 0, kSampleBan, 0, 0.0f},
    {"top_k 50", 1.0f, 1.0f, 0.0f, 50, 0, 0, 0.0f},
    {"top_p 0.9 (flat: slow path)", 1.0f, 0.9f, 0.0f, 0, 0, 0, 0.0f},
    {"top_k 20, top_p 0.95", 0.6f, 0.95f, 0.0f, 20, 0, 0, 0.0f},
    {"min_p 0.05", 1.0f, 1.0f, 0.05f, 0, 0, 0, 0.0f},
    {"top_k 5000 (slow path)", 1.0f, 1.0f, 0.0f, 5000, 0, 0, 0.0f},
};

SampleParams params_of(const Cfg& c) {
  SampleParams p{};
  p.temperature = c.temp;
  p.top_p = c.top_p;
  p.min_p = c.min_p;
  p.top_k = c.top_k;
  p.repetition_penalty = c.pen > 0 ? 1.1f : 1.0f;
  p.presence_penalty = c.pen;
  p.flags = c.flags;
  p.top_logprobs = c.ntop;
  p.seed = 3;
  return p;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
double at(std::vector<double> v, double q) {
  std::sort(v.begin(), v.end());
  return v[static_cast<size_t>(q * (v.size() - 1) + 0.5)];
}

struct Impl {
  const char* name;
  Status (*fn)(Stream&, const SamplerArgs&);  // null: the Inkling sampler
};

// Ratios of every other build to the last one; with `gate` the first build must be within 2 % of it.
void compare(int V, int ld, const std::vector<Impl>& impls, bool gate) {
  Gpu& g = Gpu::get();
  Device& d = *g.dev;
  Stream& s = *g.s;
  {
    for (int B : {1, 16}) {
      Setup su(g, V, ld, B);
      for (const Cfg& c : kCfgs) {
        const SampleParams pc = params_of(c);
        su.pool.put(su.params, B, [&](size_t) { return pc; });
        std::vector<std::unique_ptr<Timer>> tm;
        for (const Impl& im : impls)
          tm.push_back(std::make_unique<Timer>(d, s, [&] { return im.fn ? im.fn(s, su.a) : ik::sample(s, su.k); }));
        std::vector<std::vector<double>> us(impls.size());
        for (int r = 0; r < kRounds; ++r)
          for (size_t k = 0; k < impls.size(); ++k) {
            const size_t i = (k + r) % impls.size();
            us[i].push_back(tm[i]->us());
          }
        std::printf("    V=%d B=%2d %-33s", V, B, c.name);
        for (size_t i = 0; i < impls.size(); ++i)
          std::printf(" | %s %.2f (%.2f..%.2f) us", impls[i].name, median(us[i]), at(us[i], 0), at(us[i], 1));
        for (size_t i = 0; i + 1 < impls.size(); ++i) {
          std::vector<double> q;
          for (int r = 0; r < kRounds; ++r) q.push_back(us[i][r] / us.back()[r]);
          std::printf(" | %s / %s %.4f (q25 %.4f q75 %.4f)", impls[i].name, impls.back().name, median(q), at(q, 0.25), at(q, 0.75));
          if (gate && i == 0) CHECK_LE(median(q), 1.02);
        }
        std::printf("\n");
        ok_or_throw(s.synchronize());
      }
    }
  }
}

}  // namespace

TEST(bench_sampler_151669) {
  compare(151669, 151936, {{"picked", select(151669, 151936).sample}, {"generic", sample}, {"fixed", fixed_151669::sample}}, true);
}
TEST(bench_sampler_248320) {  // slot 2 is empty, so generic is what is picked today; `trial` is the filled slot
  compare(248320, 248320, {{"trial", trial_248320::sample}, {"generic", sample}, {"fixed", fixed_248320::sample}}, true);
}
TEST(bench_sampler_200058) {  // no released shape
  compare(200058, 200064, {{"generic", sample}, {"inkling", nullptr}, {"fixed", fixed_200058::sample}}, false);
}
TEST(bench_sampler_32000) { compare(32000, 32064, {{"generic", sample}}, false); }
TEST(bench_sampler_noise) {  // the same build twice: what the method cannot tell apart
  compare(151669, 151936, {{"fixed again", fixed_151669::sample}, {"fixed", fixed_151669::sample}}, false);
}
