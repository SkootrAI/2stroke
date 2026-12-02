// Timing of the misc kernels and the sampler at decode shapes (not a ctest; run by hand under the GPU
// lock): twostroke_bench_misc [filter]. For each case: 50 launches captured into one graph, replayed 10
// times; the figure is device time per launch (event timing), which includes the per-node launch cost.
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "core/test.h"
#include "gpu_util.h"
#include "kernels/dense/dense.h"
#include "kernels/misc/misc.h"
#include "kernels/sampling/sampling.h"
#include "blocks/inkling2/layout.h"
#include "scene.h"

using namespace ts;
using namespace ts::model;
using namespace ts::misc_test;
using namespace ts::backend;
namespace km = ts::kernels::misc;
namespace ks = ts::kernels::sampling;

namespace {

double time_graph(Device& d, Stream& s, const std::function<Status()>& launch) {
  for (int i = 0; i < 5; ++i) ok_or_throw(launch());
  ok_or_throw(s.synchronize());
  constexpr int kPerGraph = 50, kReplays = 10;
  ok_or_throw(s.begin_capture());
  for (int i = 0; i < kPerGraph; ++i) ok_or_throw(launch());
  auto g = s.end_capture();
  ok_or_throw(g.status());
  ok_or_throw((*g)->launch(s));
  ok_or_throw(s.synchronize());
  auto e0 = d.create_event();
  auto e1 = d.create_event();
  ok_or_throw(e0.status());
  ok_or_throw(e1.status());
  ok_or_throw((*e0)->record(s));
  for (int r = 0; r < kReplays; ++r) ok_or_throw((*g)->launch(s));
  ok_or_throw((*e1)->record(s));
  ok_or_throw((*e1)->synchronize());
  auto ms = (*e1)->elapsed_ms_since(**e0);
  ok_or_throw(ms.status());
  return *ms * 1000.0 / (kPerGraph * kReplays);
}

}  // namespace

TEST(bench_misc_decode) {
  for_each_device([](Device& d, Stream& s) {
    for (int B : {1, 4, 16}) {
      Pool pool(d);
      std::vector<int> rows(B, 1);
      Scene sc(pool, rows, 1);
      auto run = [&](const char* name, int visit, Status (*fn)(Stream&, const VisitCtx&)) {
        VisitCtx c = sc.ctx(visit);
        const double us = time_graph(d, s, [&] { return fn(s, c); });
        std::printf("    B=%2d %-34s %7.1f us\n", B, name, us);
      };
      run("attn_input plain local (visit 1)", 1, km::attn_input);
      run("attn_input plain global (visit 5)", 5, km::attn_input);
      run("attn_input gated local (visit 19)", 19, km::attn_input);
      run("attn_input gated global (visit 23)", 23, km::attn_input);
      run("mlp_input gated (visit 19)", 19, km::mlp_input);
      run("mlp_read plain (visit 45)", 45, km::mlp_read);
      ModelWeights w;
      std::vector<float> oq = normal(kHidden, 3, 1.0), fn = normal(kHidden, 4, 0.1, 1.0);
      w.output_query = pool.up(oq);
      w.final_norm = pool.up(fn);
      km::FinalArgs fa;
      fa.w = &w;
      fa.batch = &sc.batch;
      fa.buf = &sc.buf;
      fa.out = pool.zeros<uint16_t>(static_cast<size_t>(sc.rows) * kHidden);
      std::printf("    B=%2d %-34s %7.1f us\n", B, "final_output", time_graph(d, s, [&] { return km::final_output(s, fa); }));
      VisitCtx cc = sc.ctx(13);
      const uint16_t* z = sc.buf.u[0];
      std::printf("    B=%2d %-34s %7.1f us\n", B, "branch_conv (unfused)",
                  time_graph(d, s, [&] { return km::branch_conv(s, cc, km::ConvBranch::kMlp, z); }));
    }
  });
}

TEST(bench_gate_stages) {
  // Where the time of one gated launch goes (B = 1): per kind, the latest start, wait-done and end,
  // relative to the earliest start (realtime counter, 100 MHz).
  for_each_device([](Device& d, Stream& s) {
    for (int B : {1, 16}) {
      for (int visit : {23, -19}) {
        Pool pool(d);
        Scene sc(pool, std::vector<int>(B, 1), 2);
        const bool mlp = visit < 0;
        VisitCtx c = sc.ctx(mlp ? -visit : visit);
        const int grid = 8192;
        uint64_t* tr = pool.zeros<uint64_t>(4ull * grid);
        km::debug_set_gate_trace(tr);
        for (int rep = 0; rep < 3; ++rep) ok_or_throw(mlp ? km::mlp_input(s, c) : km::attn_input(s, c));
        ok_or_throw(s.synchronize());
        km::debug_set_gate_trace(nullptr);
        auto v = pool.down(tr, 4ull * grid);
        uint64_t t0 = ~0ull;
        for (int i = 0; i < grid; ++i)
          if (v[4 * i]) t0 = std::min(t0, v[4 * i]);
        double st[3] = {0, 0, 0}, wt[3] = {0, 0, 0}, en[3] = {0, 0, 0}, st_min[3] = {1e9, 1e9, 1e9};
        int cnt[3] = {0, 0, 0};
        for (int i = 0; i < grid; ++i) {
          if (!v[4 * i]) continue;
          const int k = static_cast<int>(v[4 * i + 3]);
          ++cnt[k];
          st[k] = std::max(st[k], (v[4 * i] - t0) / 100.0);
          st_min[k] = std::min(st_min[k], (v[4 * i] - t0) / 100.0);
          if (v[4 * i + 1]) wt[k] = std::max(wt[k], (v[4 * i + 1] - t0) / 100.0);
          en[k] = std::max(en[k], (v[4 * i + 2] - t0) / 100.0);
        }
        for (int i = 0; i < grid; ++i)
          if (v[4 * i] && v[4 * i + 3] == 0)
            std::printf("      reader ticket %d: start %.2f, read done %.2f, end %.2f us\n", i, (v[4 * i] - t0) / 100.0,
                        v[4 * i + 1] ? (v[4 * i + 1] - t0) / 100.0 : -1.0, (v[4 * i + 2] - t0) / 100.0);
        const char* kn[3] = {"reader", "down", "apply"};
        std::printf("    B=%2d %s visit %d:\n", B, mlp ? "mlp_input" : "attn_input", mlp ? -visit : visit);
        for (int k = 0; k < 3; ++k)
          std::printf("      %-6s x%4d  start %6.2f..%6.2f us  waited by %6.2f us  done by %6.2f us\n", kn[k], cnt[k],
                      st_min[k], st[k], wt[k], en[k]);
      }
    }
  });
}

TEST(bench_prefill_gated) {
  // A 2048-token chunk (one row): gated inputs at prefill size, plus a finiteness check of the outputs.
  for_each_device([](Device& d, Stream& s) {
    Pool pool(d);
    Scene sc(pool, {2048}, 9);
    for (int visit : {23, 31}) {
      VisitCtx c = sc.ctx(visit);
      auto e0 = d.create_event();
      auto e1 = d.create_event();
      ok_or_throw(km::attn_input(s, c));
      ok_or_throw(km::mlp_input(s, c));
      ok_or_throw(s.synchronize());
      ok_or_throw((*e0)->record(s));
      for (int i = 0; i < 5; ++i) ok_or_throw(km::attn_input(s, c));
      ok_or_throw((*e1)->record(s));
      ok_or_throw((*e1)->synchronize());
      const double ta = *(*e1)->elapsed_ms_since(**e0) * 1000.0 / 5;
      ok_or_throw((*e0)->record(s));
      for (int i = 0; i < 5; ++i) ok_or_throw(km::mlp_input(s, c));
      ok_or_throw((*e1)->record(s));
      ok_or_throw((*e1)->synchronize());
      const double tm = *(*e1)->elapsed_ms_since(**e0) * 1000.0 / 5;
      size_t bad = 0;
      for (int r = 0; r < 3; ++r)
        for (uint16_t x : pool.down(sc.buf.u[r], 2048ull * kHidden)) bad += !std::isfinite(kernels::dense::bf16_bits_to_float(x));
      std::printf("    T=2048 visit %d: attn_input %.0f us, mlp_input %.0f us, non-finite u %zu\n", visit, ta, tm, bad);
    }
  });
}

TEST(bench_lm_head) {
  for_each_device([](Device& d, Stream& s) {
    Pool pool(d);
    using namespace ts::kernels::dense;
    DenseWeights w;
    w.type = WeightType::kQ8;
    w.n = kVocab;
    w.k = kHidden;
    w.group = 128;
    w.data = pool.raw(static_cast<size_t>(kVocab) * kHidden);
    w.scales = pool.zeros<float>(static_cast<size_t>(kVocab) * 18);
    ok_or_throw(fill_random_q8(s, w, 31, 1e-3f, 4e-3f));
    ModelWeights mw;
    mw.lm_head = w;
    for (int B : {1, 4, 16}) {
      km::HeadArgs a;
      a.w = &mw;
      a.y = pool.up(to_bf16(normal(static_cast<size_t>(B) * kHidden, 32, 1.0)));
      a.rows = B;
      a.raw = pool.zeros<uint16_t>(static_cast<size_t>(B) * kLogitsLd);
      a.logits = pool.zeros<float>(static_cast<size_t>(B) * kLogitsLd);
      const double us = time_graph(d, s, [&] { return km::lm_head(s, a); });
      const double gbs = static_cast<double>(w.bytes()) / (us * 1e3);
      std::printf("    B=%2d lm_head (Q8G GEMV + softcap)     %7.1f us  (%.0f GB/s of head weights)\n", B, us, gbs);
    }
  });
}

TEST(bench_sample) {
  for_each_device([](Device& d, Stream& s) {
    for (int B : {1, 16}) {
      Pool pool(d);
      const int max_seqs = B + 1;
      std::vector<float> logits(static_cast<size_t>(B) * kLogitsLd);
      kernels::dense::Rng r(5);
      for (auto& x : logits) x = static_cast<float>(30.0 * std::tanh(4.0 * r.normal() / 30.0));
      std::vector<int> seq(B), lrow(B);
      for (int b = 0; b < B; ++b) {
        seq[b] = b;
        lrow[b] = b;
      }
      StepBatch batch;
      batch.rows = B;
      batch.tokens = B;
      batch.row_seq = pool.up(seq);
      batch.row_logit = pool.up(lrow);
      ks::SampleArgs a;
      a.logits = pool.up(logits);
      a.rows = B;
      a.batch = &batch;
      ks::SampleParams* params = pool.zeros<ks::SampleParams>(B);
      a.params = params;
      a.counts = pool.zeros<uint16_t>(static_cast<size_t>(max_seqs) * kLogitsLd);
      a.seen = pool.zeros<uint32_t>(static_cast<size_t>(max_seqs) * ks::kMaskWords);
      a.rng_step = pool.zeros<uint64_t>(max_seqs);
      a.bias_ids = pool.zeros<int32_t>(static_cast<size_t>(B) * ks::kMaxLogitBias);
      a.bias_values = pool.zeros<float>(static_cast<size_t>(B) * ks::kMaxLogitBias);
      a.out_token = pool.zeros<int32_t>(B);
      a.next_ids = pool.zeros<int32_t>(B);
      a.out_logprob = pool.zeros<float>(B);
      a.top_ids = pool.zeros<int32_t>(static_cast<size_t>(B) * ks::kMaxTopLogprobs);
      a.top_logprobs = pool.zeros<float>(static_cast<size_t>(B) * ks::kMaxTopLogprobs);
      a.seqs.max_seqs = max_seqs;
      a.seqs.error = pool.zeros<uint32_t>(max_seqs);
      a.ws.bytes = ks::sample_workspace_bytes(B);
      a.ws.ptr = pool.raw(a.ws.bytes);
      struct Cfg {
        const char* name;
        float temp, top_p, min_p;
        int top_k;
        uint32_t flags;
        int ntop;
        float pen;
      };
      const Cfg cfgs[] = {
          {"greedy", 0.0f, 1.0f, 0.0f, 0, 0, 0, 0.0f},
          {"greedy + penalties + logprobs(5)", 0.0f, 1.0f, 0.0f, 0, ks::kSampleLogprobs, 5, 0.5f},
          {"temperature 0.8", 0.8f, 1.0f, 0.0f, 0, 0, 0, 0.0f},
          {"top_k 50", 1.0f, 1.0f, 0.0f, 50, 0, 0, 0.0f},
          {"top_p 0.9 (flat logits: slow path)", 1.0f, 0.9f, 0.0f, 0, 0, 0, 0.0f},
          {"min_p 0.05", 1.0f, 1.0f, 0.05f, 0, 0, 0, 0.0f},
          {"top_k 5000 (slow path)", 1.0f, 1.0f, 0.0f, 5000, 0, 0, 0.0f},
      };
      for (const Cfg& c : cfgs) {
        std::vector<ks::SampleParams> P(B);
        for (auto& p : P) {
          p = ks::SampleParams{};
          p.temperature = c.temp;
          p.top_p = c.top_p;
          p.min_p = c.min_p;
          p.top_k = c.top_k;
          p.repetition_penalty = c.pen > 0 ? 1.1f : 1.0f;
          p.presence_penalty = c.pen;
          p.flags = c.flags;
          p.top_logprobs = c.ntop;
          p.seed = 3;
        }
        pool.put(params, P);
        std::printf("    B=%2d sample %-34s %7.1f us\n", B, c.name, time_graph(d, s, [&] { return ks::sample(s, a); }));
      }
    }
  });
}
