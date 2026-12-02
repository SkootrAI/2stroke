// The GPU process of the sampler tests: plays the scripts named on the command line (none: all it finds), under
// tools/gpu-guard.sh 0. With TS_SAMPLER_HOST it plays them on the host backend with the CPU reference in the place of every
// kernel: a test of these tests. One device arena, one pinned buffer, no large host memory. See sampler_script.h.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "backend/backend.h"
#include "sampler_script.h"
#if TS_SAMPLER_HOST
#include "backend/host/host_backend.h"
#else
#include "kernels/sampling/sampling.h"
#include "device_trace.h"
#include "sampler_fixed.h"
#endif

using namespace ts;
using namespace ts::sampler_script;
namespace bs = ts::blocks::sampler;
#if !TS_SAMPLER_HOST
namespace ik = ts::kernels::sampling;
#endif

namespace {

void must(const Status& s) {
  if (!s.is_ok()) throw std::runtime_error(s.to_string());
}
template <typename T>
T must(Result<T> r) {
  must(r.status());
  return std::move(*r);
}

constexpr size_t kPinned = size_t{32} << 20;
constexpr size_t kWs = size_t{256} << 20;

struct Player {
  std::unique_ptr<backend::Backend> backend;
  std::unique_ptr<backend::Device> host;
#if !TS_SAMPLER_HOST
  std::unique_ptr<blocks_test::TracedDevice> traced;
#endif
  backend::Device* dev = nullptr;
  std::unique_ptr<backend::Stream> s;
  backend::Buffer arena, ws, pinned;

  Player() {
#if TS_SAMPLER_HOST
    host = backend::host::create_host_device();
    dev = host.get();
#else
    backend = must(backend::create_default_backend());
    traced = std::make_unique<blocks_test::TracedDevice>(must(backend->open_device(0)));
    dev = traced->dev.get();
#endif
    s = must(dev->create_stream());
    arena = must(dev->alloc(kArena));
    ws = must(dev->alloc(kWs));
    pinned = must(dev->alloc(kPinned, backend::MemoryKind::kHostPinned));
  }
  template <typename T>
  T* at(T* p) const {  // a script address
    if (!p) return nullptr;
    return reinterpret_cast<T*>(arena.as<uint8_t>() + offset(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p)), 1));
  }
  template <typename T>
  T* at_u(uint64_t a) const { return a ? reinterpret_cast<T*>(arena.as<uint8_t>() + offset(a, 1)) : nullptr; }
  static size_t offset(uint64_t a, uint64_t n) {
    if (a < kBase || a - kBase > kArena || n > kArena - (a - kBase)) throw std::runtime_error("a script address is outside the arena");
    return static_cast<size_t>(a - kBase);
  }
  const uint8_t* peek(uint64_t a, size_t n, size_t where = 0) {
    must(dev->copy_to_host_async(pinned.as<uint8_t>() + where, arena, offset(a, n), n, *s));
    must(s->synchronize());
    return pinned.as<uint8_t>() + where;
  }
  bs::SamplerArgs args(const SampleOp& o) const {
    bs::SamplerArgs a = o.args;
    a.logits = at(a.logits);
    a.row_seq = at(a.row_seq);
    a.row_logit = at(a.row_logit);
    a.params = at(a.params);
    a.counts = at(a.counts);
    a.seen = at(a.seen);
    a.rng_step = at(a.rng_step);
    a.bias_ids = at(a.bias_ids);
    a.bias_values = at(a.bias_values);
    a.allow_mask = at(a.allow_mask);
    a.out_token = at(a.out_token);
    a.next_ids = at(a.next_ids);
    a.out_logprob = at(a.out_logprob);
    a.top_ids = at(a.top_ids);
    a.top_logprobs = at(a.top_logprobs);
    a.error = at(a.error);
    a.ws = ws.data();
    const size_t need = bs::workspace_bytes(a.vocab, a.rows);
    if (need > kWs) throw std::runtime_error("the workspace is too small");
    a.ws_bytes = need - std::min(need, static_cast<size_t>(o.ws_short));
    return a;
  }
  Status sample(const SampleOp& o) {
    const bs::SamplerArgs a = args(o);
#if TS_SAMPLER_HOST
    // The reference has no shapes of its own; a compiled copy refuses another one.
    if (o.build == kSelected151669 && (a.vocab != 151669 || a.logits_ld != 151936)) return invalid_argument("another shape");
    return bs::sample(*s, a);
#else
    switch (o.build) {
      case kGeneric: return bs::sample(*s, a);
      case kSelected151669: return bs::select(151669, 151936).sample(*s, a);
      case kFixed200058: return bs::fixed_200058::sample(*s, a);
      case kFixed151669: return bs::fixed_151669::sample(*s, a);
      case kFixed248320: return bs::fixed_248320::sample(*s, a);
      case kTrial248320: return bs::trial_248320::sample(*s, a);
    }
    return invalid_argument("unknown build");
#endif
  }
  Status inkling(const SampleOp& o) {
    const bs::SamplerArgs k = args(o);
#if TS_SAMPLER_HOST
    return bs::sample(*s, k);
#else
    model::StepBatch batch;
    batch.rows = batch.tokens = k.rows;
    batch.row_seq = k.row_seq;
    batch.row_logit = k.row_logit;
    ik::SampleArgs a;
    a.logits = k.logits;
    a.rows = k.rows;
    a.batch = &batch;
    a.params = reinterpret_cast<const ik::SampleParams*>(k.params);
    a.counts = k.counts;
    a.seen = k.seen;
    a.rng_step = k.rng_step;
    a.bias_ids = k.bias_ids;
    a.bias_values = k.bias_values;
    a.allow_mask = k.allow_mask;
    a.out_token = k.out_token;
    a.out_logprob = k.out_logprob;
    a.top_ids = k.top_ids;
    a.top_logprobs = k.top_logprobs;
    a.seqs.max_seqs = k.max_seqs;
    a.seqs.error = k.error;
    a.ws.ptr = ws.data();
    a.ws.bytes = ik::sample_workspace_bytes(k.rows);
    if (a.ws.bytes > kWs) throw std::runtime_error("the workspace is too small");
    return ik::sample(*s, a);
#endif
  }

  void play(const std::string& name) {
    const std::string in_path = record_file(name, ".script");
    const uint64_t h[2] = {kMagic, file_hash(in_path)};
    std::FILE* in = std::fopen(in_path.c_str(), "rb");
    std::FILE* out = std::fopen(record_file(name, ".rec").c_str(), "wb");
    if (!in || !out) throw std::runtime_error("cannot open the script or record of " + name);
    put(out, h, 16);
    uint32_t m[2];
    get(in, m, 8);
    if (m[0] != kMagic) throw std::runtime_error("not a script: " + name);
    size_t ops = 0;
    for (;; ++ops) {
      Head hd;
      get(in, &hd, sizeof hd);
      if (hd.op == Op::kEnd) break;
      switch (hd.op) {
        case Op::kFill: must(dev->fill_bytes_async(arena, offset(hd.a, hd.n), static_cast<uint8_t>(hd.value), hd.n, *s)); break;
        case Op::kUpload:
          for (uint64_t d = 0; d < hd.n; d += kPinned) {
            const size_t c = static_cast<size_t>(std::min<uint64_t>(kPinned, hd.n - d));
            must(s->synchronize());  // the pinned buffer may be in flight
            get(in, pinned.data(), c);
            must(dev->copy_to_device_async(arena, offset(hd.a + d, c), pinned.data(), c, *s));
          }
          break;
        case Op::kDown:
          must(s->synchronize());
          for (uint64_t d = 0; d < hd.n; d += kPinned) {
            const size_t c = static_cast<size_t>(std::min<uint64_t>(kPinned, hd.n - d));
            put(out, peek(hd.a + d, c), c);
          }
          break;
        case Op::kEqual: {
          must(s->synchronize());
          uint8_t same = 1;
          for (uint64_t d = 0; d < hd.n; d += kPinned / 2) {
            const size_t c = static_cast<size_t>(std::min<uint64_t>(kPinned / 2, hd.n - d));
            const uint8_t *x = peek(hd.a + d, c), *y = peek(hd.b + d, c, kPinned / 2);
            if (std::memcmp(x, y, c) != 0) same = 0;
          }
          put(out, &same, 1);
          break;
        }
        case Op::kSample:
        case Op::kInkling: {
          SampleOp o;
          get(in, &o, sizeof o);
          const Status st = hd.op == Op::kSample ? sample(o) : inkling(o);
          if (st.is_ok() != (o.expect_ok != 0)) throw std::runtime_error(name + ": a launch was " + (st.is_ok() ? "not refused" : st.to_string()));
          break;
        }
        case Op::kSeed:
        case Op::kMark: {
          HistoryOp o;
          get(in, &o, sizeof o);
          const int32_t* ids = at_u<int32_t>(o.ids);
          if (hd.op == Op::kSeed)
            must(bs::seed_history(*s, o.vocab, ids, o.n, o.seq, at_u<uint16_t>(o.counts), at_u<uint32_t>(o.seen), at_u<uint64_t>(o.rng)));
          else
            must(bs::mark_seen(*s, o.vocab, ids, o.n, o.seq, at_u<uint32_t>(o.seen)));
          break;
        }
        case Op::kPhilox: {
          PhiloxOp o;
          get(in, &o, sizeof o);
          must(bs::philox_fill(*s, o.seed, o.step, o.n, at_u<uint32_t>(o.out)));
          break;
        }
        default: throw std::runtime_error("unknown operation in " + name);
      }
    }
    must(s->synchronize());
    std::fclose(in);
    if (std::fclose(out) != 0) throw std::runtime_error("cannot write the record of " + name);
    std::printf("%s: %zu operations\n", name.c_str(), ops);
    std::fflush(stdout);
  }
};

}  // namespace

int main(int argc, char** argv) {
  std::vector<std::string> names(argv + 1, argv + argc);
  if (names.empty()) {
    std::fprintf(stderr, "usage: twostroke_sampler_record <test>... (as twostroke_sampler_prepare printed them)\n");
    return 2;
  }
#if !TS_SAMPLER_HOST
  // The choice by shape needs no device work.
  const bool select_ok = bs::select(151669, 151936).sample != &bs::sample && std::string(bs::select(151669, 151936).name) == "compiled, slot 1" &&
                         bs::select(151669, 151680).sample == &bs::sample && bs::select(151936, 151936).sample == &bs::sample &&
                         bs::select(248320, 248320).sample == &bs::sample && bs::select(200058, 200064).sample == &bs::sample &&
                         bs::workspace_bytes(bs::kMaxVocab + 1, 1) == 0 && bs::workspace_bytes(0, 1) == 0;
  if (!select_ok) {
    std::fprintf(stderr, "select() or workspace_bytes() gave something else\n");
    return 1;
  }
#endif
  try {
    Player p;
    for (const std::string& n : names) p.play(n);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAILED: %s\n", e.what());
    return 1;
  }
  return 0;
}
