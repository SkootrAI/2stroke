// GPU tests of the block sampler against the CPU reference (tests/blocks/sampler_ref.h): the suites of
// tests/misc/test_sampling_gpu.cpp for every vocabulary of the table below, plus the checks that only a run-time
// vocabulary needs, plus equality with the Inkling sampler at its size.
//
// The device and the host draw with the same integer RNG bits, but logf / expf differ in the last
// ulp, so a GPU token is accepted when it is the reference's token, or when the reference ranks it
// within 1e-4 of its own best score (a near tie the device may break the other way).
//
// This file never touches a device: it is built as twostroke_sampler_prepare and twostroke_sampler_check, and the GPU
// process between them plays scripts (sampler_script.h).
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "blocks/philox.h"
#include "blocks/sampler/sampler.h"
#include "core/test.h"
#include "kernels/dense/dense_format.h"
#include "core/device_error.h"
#include "sampler_ref.h"
#include "sampler_script.h"

using namespace ts;
using namespace ts::blocks::sampler;
using namespace ts::sampler_script;

using ts::model::kErrNonFinite;

// While preparing nothing is checked: what a test reads back is zeros.
#undef CHECK
#define CHECK(cond)                                                                                      \
  do {                                                                                                   \
    const bool ts_ok_ = (cond); /* always: the condition may hold device operations */                   \
    if (TS_SAMPLER_CHECK && !ts_ok_) ::ts::test::report_failure(__FILE__, __LINE__, "CHECK(" #cond ")"); \
  } while (0)
#undef TS_CHECK_OP_
#define TS_CHECK_OP_(a, b, op)                                                                                  \
  do {                                                                                                          \
    const auto ts_a_ = (a);                                                                                     \
    const auto ts_b_ = (b);                                                                                     \
    if (TS_SAMPLER_CHECK && !(ts_a_ op ts_b_))                                                                  \
      ::ts::test::report_failure(__FILE__, __LINE__,                                                            \
                                 "CHECK(" #a " " #op " " #b "): " + ::ts::test::to_display(ts_a_) + " vs " +    \
                                     ::ts::test::to_display(ts_b_));                                            \
  } while (0)
#undef CHECK_NEAR
#define CHECK_NEAR(a, b, tol)                                                                             \
  do {                                                                                                    \
    const double ts_a_ = static_cast<double>(a), ts_b_ = static_cast<double>(b);                          \
    if (TS_SAMPLER_CHECK && !(std::fabs(ts_a_ - ts_b_) <= static_cast<double>(tol)))                      \
      ::ts::test::report_failure(__FILE__, __LINE__, "CHECK_NEAR(" #a ", " #b "): " + std::to_string(ts_a_) + \
                                                         " vs " + std::to_string(ts_b_));                 \
  } while (0)

namespace {

constexpr bool kChecking = TS_SAMPLER_CHECK;

struct Case {
  const char* name;
  int V, ld;  // ld > V: the columns V.. hold values that must never matter
  Which fn;
  bool edge;  // only in the suites that make sense for any size
};
bool values_bans(Which b) {  // the gate's baselines have one ban id
  return b == kGeneric || b == kSelected151669 || b == kTrial248320;
}
const Case kCases[] = {
    {"V=200058", 200058, 200064, kGeneric, false},
    {"V=151669 (head rows 151936)", 151669, 151936, kGeneric, false},
    {"V=32000", 32000, 32064, kGeneric, false},
    {"V=248320", 248320, 248320, kGeneric, false},
    {"V=200058, fixed build", 200058, 200064, kFixed200058, false},
    {"V=151669, fixed build", 151669, 151936, kFixed151669, false},
    {"V=248320, fixed build", 248320, 248320, kFixed248320, false},
    {"V=151669, compiled copy (selected)", 151669, 151936, kSelected151669, false},
    {"V=248320, trial of slot 2", 248320, 248320, kTrial248320, false},
    {"V=100", 100, 128, kGeneric, true},
    {"V=4096", 4096, 4096, kGeneric, true},
    {"V=4097", 4097, 4160, kGeneric, true},
    {"V=262144", 262144, 262144, kGeneric, true},
};

// One script per test.
struct TestScript : Script {
  explicit TestScript(const char* name) : Script(name, kChecking) {
    if (missing()) SKIP("no record: run twostroke_sampler_prepare and twostroke_sampler_record first");
    if (!kChecking) std::printf("  script %s\n", name);
  }
};

void for_each_case(const char* name, bool with_edges, const std::function<void(Script&, const Case&)>& fn) {
  TestScript s(name);
  for (const Case& c : kCases) {
    if (c.edge && !with_edges) continue;
    if (kChecking) std::printf("   %s\n", c.name);
    s.reset();
    fn(s, c);
  }
}

struct Bench {
  Script& pool;
  const Case& c;
  const int V, ld, cld, mw;  // vocabulary; strides of logits, counts, seen / mask words
  int rows, max_seqs;
  std::vector<float> logits;  // [rows][ld]
  std::vector<SampleParams> params;
  std::vector<int> row_seq, row_logit;
  std::vector<uint16_t> counts;  // [max_seqs][cld]
  std::vector<uint32_t> seen;    // [max_seqs][mw]
  std::vector<uint64_t> rng;
  std::vector<int32_t> bias_ids;
  std::vector<float> bias_values;
  std::vector<uint32_t> mask;  // [rows][mw]
  // device
  float* d_logits = nullptr;
  SampleParams* d_params = nullptr;
  uint16_t* d_counts = nullptr;
  uint32_t* d_seen = nullptr;
  uint64_t* d_rng = nullptr;
  int32_t *d_bias_ids = nullptr, *d_tok = nullptr, *d_next = nullptr, *d_top_ids = nullptr;
  float *d_bias_values = nullptr, *d_lp = nullptr, *d_top_lp = nullptr;
  uint32_t *d_mask = nullptr, *d_err = nullptr;
  int *d_row_seq = nullptr, *d_row_logit = nullptr;
  SamplerArgs args;

  Bench(Script& p, const Case& cs, int nrows, uint64_t seed)
      : pool(p), c(cs), V(cs.V), ld(cs.ld), cld(counts_ld(cs.V)), mw(mask_words(cs.V)), rows(nrows), max_seqs(nrows + 1) {
    logits.assign(static_cast<size_t>(rows) * ld, 0.0f);
    kernels::dense::Rng r(seed);
    for (auto& x : logits) x = static_cast<float>(30.0 * std::tanh(4.0 * r.normal() / 30.0));
    poison();
    params.resize(rows);
    for (auto& P : params) {
      P = SampleParams{};
      P.temperature = 1.0f;
      P.top_p = 1.0f;
      P.repetition_penalty = 1.0f;
      P.seed = 1234;
    }
    for (int b = 0; b < rows; ++b) {
      row_seq.push_back((b * 7 + 1) % max_seqs);  // distinct slots (7 is coprime to every max_seqs used), not in row order
      row_logit.push_back(b);
    }
    counts.assign(static_cast<size_t>(max_seqs) * cld, 0);
    seen.assign(static_cast<size_t>(max_seqs) * mw, 0);
    rng.assign(max_seqs, 0);
    bias_ids.assign(static_cast<size_t>(rows) * kMaxLogitBias, 0);
    bias_values.assign(static_cast<size_t>(rows) * kMaxLogitBias, 0.0f);
    mask.assign(static_cast<size_t>(rows) * mw, 0xffffffffu);
    d_logits = pool.zeros<float>(logits.size());
    d_params = pool.zeros<SampleParams>(rows);
    d_counts = pool.zeros<uint16_t>(counts.size());
    d_seen = pool.zeros<uint32_t>(seen.size());
    d_rng = pool.zeros<uint64_t>(max_seqs);
    d_bias_ids = pool.zeros<int32_t>(bias_ids.size());
    d_bias_values = pool.zeros<float>(bias_values.size());
    d_mask = pool.zeros<uint32_t>(mask.size());
    d_tok = pool.zeros<int32_t>(rows);
    d_next = pool.zeros<int32_t>(rows);
    d_lp = pool.zeros<float>(rows);
    d_top_ids = pool.zeros<int32_t>(static_cast<size_t>(rows) * kMaxTopLogprobs);
    d_top_lp = pool.zeros<float>(static_cast<size_t>(rows) * kMaxTopLogprobs);
    d_err = pool.zeros<uint32_t>(max_seqs);
    d_row_seq = pool.zeros<int>(rows);
    d_row_logit = pool.zeros<int>(rows);
    args.vocab = V;
    args.logits_ld = ld;
    args.ban_ids[0] = ban();
    args.row_seq = d_row_seq;
    args.row_logit = d_row_logit;
    args.logits = d_logits;
    args.rows = rows;
    args.params = d_params;
    args.counts = d_counts;
    args.seen = d_seen;
    args.rng_step = d_rng;
    args.bias_ids = d_bias_ids;
    args.bias_values = d_bias_values;
    args.allow_mask = d_mask;
    args.out_token = d_tok;
    args.next_ids = d_next;
    args.out_logprob = d_lp;
    args.top_ids = d_top_ids;
    args.top_logprobs = d_top_lp;
    args.max_seqs = max_seqs;
    args.error = d_err;
  }
  int ban() const { return V - 50; }
  // Head rows that are no ids: NaN, inf and the largest logit of the row.
  void poison() {
    for (int b = 0; b < rows; ++b)
      for (int i = V; i < ld; ++i) logits[static_cast<size_t>(b) * ld + i] = i % 3 == 0 ? NAN : i % 3 == 1 ? INFINITY : 1e30f;
  }
  void run() { pool.sample(c.fn, args); }
  void upload() {
    pool.put_at(d_logits, logits);
    pool.put_at(d_params, params);
    pool.put_at(d_counts, counts);
    pool.put_at(d_seen, seen);
    pool.put_at(d_rng, rng);
    pool.put_at(d_bias_ids, bias_ids);
    pool.put_at(d_bias_values, bias_values);
    pool.put_at(d_mask, mask);
    pool.put_at(d_row_seq, row_seq);
    pool.put_at(d_row_logit, row_logit);
  }
  // The state as at upload(), with the random positions of now (nothing large is sent again).
  void restore_state() {
    pool.fill(d_counts, counts.size(), 0);
    pool.fill(d_seen, seen.size(), 0);
    pool.put_at(d_rng, rng);
  }
  sampler_ref::RowResult ref(int b) const {
    if (!kChecking) {
      sampler_ref::RowResult r;
      r.l.resize(static_cast<size_t>(V));
      r.kept.resize(static_cast<size_t>(V));
      r.top_ids.resize(static_cast<size_t>(params[b].top_logprobs));
      r.top_logprobs.resize(r.top_ids.size());
      return r;
    }
    sampler_ref::RowInput in;
    const int s = row_seq[b];
    in.vocab = V;
    in.ban_ids.assign(args.ban_ids, args.ban_ids + kMaxBans);
    in.logits = logits.data() + static_cast<size_t>(b) * ld;
    in.P = params[b];
    in.counts = counts.data() + static_cast<size_t>(s) * cld;
    in.seen = seen.data() + static_cast<size_t>(s) * mw;
    in.bias_ids = bias_ids.data() + static_cast<size_t>(b) * kMaxLogitBias;
    in.bias_values = bias_values.data() + static_cast<size_t>(b) * kMaxLogitBias;
    in.allow_mask = mask.data() + static_cast<size_t>(b) * mw;
    in.rng_step = rng[s];
    return sampler_ref::sample_row(in);
  }
};

// Accept the GPU token if it equals the reference's, or the reference scores it within tol of its best.
bool token_ok(const sampler_ref::RowResult& r, int gpu_tok, uint64_t seed, uint64_t step, bool greedy, double* gap) {
  *gap = 0;
  if (gpu_tok == r.token) return true;
  if (gpu_tok < 0 || gpu_tok >= static_cast<int>(r.kept.size()) || !r.kept[gpu_tok]) return false;
  const float s = greedy ? r.l[gpu_tok] : r.l[gpu_tok] + sampler_ref::gumbel(seed, step, gpu_tok);
  *gap = r.best_score - s;
  return *gap <= 1e-4 * (1.0 + std::fabs(r.best_score));
}

}  // namespace

TEST(sampler_philox_matches_host) {
  TestScript pool("philox");
  const int n = 300000;
  uint32_t* out = pool.zeros<uint32_t>(n);
  pool.philox(0x123456789abcdefull, (1ull << 33) + 7, n, out);
  auto v = pool.down(out, n);
  size_t bad = 0;
  for (int i = 0; i < n; ++i) bad += v[i] != blocks::noise_bits(0x123456789abcdefull, (1ull << 33) + 7, static_cast<uint32_t>(i));
  CHECK_EQ(bad, 0u);
}

TEST(sampler_modes_against_reference) {
  for_each_case("modes_against_reference", true, [](Script& pool, const Case& c) {
    const int V = c.V;
    // 12 rows, each a different configuration, on distinct sequence slots.
    const int R = 12;
    Bench bn(pool, c, R, 7);
    // History for the penalties.
    kernels::dense::Rng rr(99);
    for (int k = 0; k < 3000; ++k) {
      const int sq = static_cast<int>(rr.next_u64() % bn.max_seqs);
      const int id = static_cast<int>(rr.next_u64() % V);
      bn.counts[static_cast<size_t>(sq) * bn.cld + id] = static_cast<uint16_t>(1 + rr.next_u64() % 4);
      bn.seen[static_cast<size_t>(sq) * bn.mw + id / 32] |= 1u << (id % 32);
    }
    for (int sq = 0; sq < bn.max_seqs; ++sq) bn.rng[sq] = 100 + 17 * sq;
    auto& P = bn.params;
    P[0].temperature = 0.0f;                                     // greedy
    P[1].temperature = 0.0f;                                     // greedy + all processors
    P[1].repetition_penalty = 1.3f;
    P[1].presence_penalty = 0.5f;
    P[1].frequency_penalty = 0.7f;
    P[2].temperature = 1.0f;                                     // plain
    P[3].temperature = 0.7f;                                     // plain + penalties + bias
    P[3].presence_penalty = -0.4f;
    P[3].repetition_penalty = 0.9f;
    P[4].temperature = 1.0f;  P[4].top_k = 50;                   // reference default (fast path)
    P[5].temperature = 0.8f;  P[5].top_p = 0.9f;                 // top-p (fast path, peaked)
    P[6].temperature = 1.5f;  P[6].top_k = 40;  P[6].top_p = 0.5f;
    P[7].temperature = 1.0f;  P[7].min_p = 0.05f;
    P[8].temperature = 1.0f;  P[8].top_k = 5000;                 // slow path (k beyond the candidates)
    P[9].temperature = 2.0f;  P[9].top_p = 0.95f;                // slow path (flat distribution)
    P[10].temperature = 1.0f; P[10].top_k = 7; P[10].min_p = 0.2f; P[10].flags = kSampleUseMask;
    P[11].temperature = 0.0f; P[11].flags = kSampleUseMask;      // greedy under a mask
    for (int b : {5, 9}) {
      // Peaked rows for top-p: a few hundred strong ids.
      for (int i = 0; i < 400; ++i) bn.logits[static_cast<size_t>(b) * bn.ld + (i * 499) % V] += 12.0f;
    }
    // Biases on rows 3 and 4 (duplicates and an out-of-range id included).
    for (int b : {3, 4}) {
      const int nb = 5;
      P[b].n_bias = nb;
      const int ids[nb] = {17, 17, V * 4 / 5, V + 42, V - 59};
      const float vals[nb] = {6.0f, 5.0f, -100.0f, 50.0f, 9.0f};
      for (int e = 0; e < nb; ++e) {
        bn.bias_ids[static_cast<size_t>(b) * kMaxLogitBias + e] = ids[e];
        bn.bias_values[static_cast<size_t>(b) * kMaxLogitBias + e] = vals[e];
      }
    }
    // Masks: row 10 allows only ids % 3 == 0, row 11 only the first and the last V / 200.
    for (int i = 0; i < V; ++i) {
      if (i % 3 != 0) bn.mask[10ull * bn.mw + i / 32] &= ~(1u << (i % 32));
      if (!(i <= V / 200 || i >= V - V / 200)) bn.mask[11ull * bn.mw + i / 32] &= ~(1u << (i % 32));
    }
    for (int b = 0; b < R; ++b) {
      P[b].flags |= kSampleLogprobs;
      P[b].top_logprobs = b % 2 ? 20 : 5;
      P[b].seed = 1000 + b;
    }
    int ok_steps = 0, near_ties = 0;
    const int steps = 8;
    bn.upload();
    for (int step = 0; step < steps; ++step) {
      std::vector<sampler_ref::RowResult> refs;
      for (int b = 0; b < R; ++b) refs.push_back(bn.ref(b));
      bn.run();
      auto tok = pool.down(bn.d_tok, R);
      auto nxt = pool.down(bn.d_next, R);
      auto lp = pool.down(bn.d_lp, R);
      auto tid = pool.down(bn.d_top_ids, static_cast<size_t>(R) * kMaxTopLogprobs);
      auto tlp = pool.down(bn.d_top_lp, static_cast<size_t>(R) * kMaxTopLogprobs);
      auto err = pool.down(bn.d_err, bn.max_seqs);
      for (int b = 0; b < R; ++b) {
        const auto& r = refs[b];
        double gap = 0;
        const bool greedy = !(P[b].temperature > 0.0f);
        const bool ok = token_ok(r, tok[b], P[b].seed, bn.rng[bn.row_seq[b]], greedy, &gap);
        if (kChecking && !ok) std::printf("    row %d step %d: gpu %d ref %d (kept %d) gap %.3g\n", b, step, tok[b], r.token, r.n_kept, gap);
        CHECK(ok);
        if (ok && tok[b] != r.token) ++near_ties;
        if (ok) ++ok_steps;
        CHECK_EQ(nxt[b], tok[b]);
        CHECK_NEAR(lp[b], r.logprob, 1e-4 * (1 + std::fabs(r.logprob)));
        for (size_t j = 0; j < r.top_ids.size(); ++j) {
          CHECK_EQ(tid[static_cast<size_t>(b) * kMaxTopLogprobs + j], r.top_ids[j]);
          CHECK_NEAR(tlp[static_cast<size_t>(b) * kMaxTopLogprobs + j], r.top_logprobs[j], 1e-4 * (1 + std::fabs(r.top_logprobs[j])));
        }
      }
      for (uint32_t e : err) CHECK_EQ(e, 0u);
      // Advance the host model of the state exactly as specified.
      for (int b = 0; b < R; ++b) {
        const int sq = bn.row_seq[b];
        if (tok[b] < 0 || tok[b] >= V) continue;  // reported above
        uint16_t& c = bn.counts[static_cast<size_t>(sq) * bn.cld + tok[b]];
        if (c != 0xffff) ++c;
        bn.seen[static_cast<size_t>(sq) * bn.mw + tok[b] / 32] |= 1u << (tok[b] % 32);
        bn.rng[sq] += 1;
      }
      CHECK(pool.down(bn.d_rng, bn.rng.size()) == bn.rng);
      if (step == steps - 1) {
        CHECK(pool.down(bn.d_counts, bn.counts.size()) == bn.counts);
        CHECK(pool.down(bn.d_seen, bn.seen.size()) == bn.seen);
      }
      if (kChecking && step == 0) {
        for (int b = 0; b < R; ++b) std::printf("    row %2d: kept %6d token %6d\n", b, refs[b].n_kept, tok[b]);
      }
    }
    if (kChecking)
      std::printf("    %d row-steps accepted, %d of them near ties broken the other way\n", ok_steps, near_ties);
  });
}

TEST(sampler_distribution_matches_softmax) {
  // 4000 draws over a 6-id support (every other logit -inf), 50 rows on their own slots, 80 steps:
  // frequencies against softmax(l / T) restricted to the top 5, by chi-square.
  for_each_case("distribution_matches_softmax", false, [](Script& pool, const Case& c) {
    const int V = c.V;
    const int R = 50, steps = 80;
    Bench bn(pool, c, R, 3);
    const int ids[6] = {5, 77, 4096, 4097, V / 4 * 3, V - 1};
    const float l[6] = {1.0f, 0.5f, 0.0f, -0.3f, 0.8f, -2.0f};
    for (int b = 0; b < R; ++b) {
      float* row = bn.logits.data() + static_cast<size_t>(b) * bn.ld;
      for (int i = 0; i < V; ++i) row[i] = -INFINITY;
      for (int k = 0; k < 6; ++k) row[ids[k]] = l[k];
      bn.params[b].temperature = 0.9f;
      bn.params[b].top_k = 5;
      bn.params[b].seed = 77 + b;
    }
    bn.upload();
    std::vector<int> hits(6, 0);
    int other = 0;
    for (int st = 0; st < steps; ++st) {
      bn.run();
      auto tok = pool.down(bn.d_tok, R);
      for (int t : tok) {
        int k = 0;
        while (k < 6 && ids[k] != t) ++k;
        if (k < 6)
          ++hits[k];
        else
          ++other;
      }
    }
    // The -inf logits are non-finite, so the error bit is set (by design) - not checked here.
    double z = 0;
    for (int k = 0; k < 5; ++k) z += std::exp(l[k] / 0.9);
    double chi = 0;
    const int n = R * steps;
    for (int k = 0; k < 5; ++k) {
      const double e = n * std::exp(l[k] / 0.9) / z;
      chi += (hits[k] - e) * (hits[k] - e) / e;
    }
    if (kChecking)
      std::printf("    hits %d %d %d %d %d | %d (top-k excluded) | other %d, chi2 %.2f (4 dof)\n", hits[0], hits[1], hits[2],
                hits[3], hits[4], hits[5], other, chi);
    CHECK_EQ(hits[5], 0);
    CHECK_EQ(other, 0);
    CHECK_LT(chi, 20.0);  // p < 5e-4 for 4 degrees of freedom
  });
}

TEST(sampler_inactive_rows_and_nonfinite) {
  for_each_case("inactive_rows_and_nonfinite", false, [](Script& pool, const Case& c) {
    const int V = c.V;
    Bench bn(pool, c, 4, 5);
    bn.row_seq[1] = -1;    // inactive
    bn.row_logit[2] = -1;  // no logits this step (prefill chunk)
    bn.logits[3ull * bn.ld + 10] = NAN;
    bn.params[3].temperature = 0.0f;
    bn.upload();
    pool.put_at(bn.d_tok, std::vector<int32_t>{-7, -7, -7, -7});
    bn.run();
    auto tok = pool.down(bn.d_tok, 4);
    CHECK_EQ(tok[1], -7);
    CHECK_EQ(tok[2], -7);
    CHECK(tok[0] >= 0 && tok[0] < V);
    CHECK_EQ(tok[3], bn.ref(3).token);
    auto err = pool.down(bn.d_err, bn.max_seqs);
    CHECK_EQ(err[bn.row_seq[3]], static_cast<uint32_t>(kErrNonFinite));
    CHECK_EQ(err[bn.row_seq[0]], 0u);
    auto rng = pool.down(bn.d_rng, bn.max_seqs);
    CHECK_EQ(rng[bn.row_seq[0]], 1u);
    CHECK_EQ(rng[bn.row_seq[2]], 0u);  // untouched
    // All logits non-finite on row 0: token 0 and the error bit.
    for (int i = 0; i < V; ++i) bn.logits[i] = -INFINITY;
    bn.upload();
    bn.run();
    tok = pool.down(bn.d_tok, 4);
    err = pool.down(bn.d_err, bn.max_seqs);
    CHECK_EQ(tok[0], 0);
    CHECK_EQ(err[bn.row_seq[0]], static_cast<uint32_t>(kErrNonFinite));
  });
}

TEST(sampler_seed_history_and_determinism) {
  for_each_case("seed_history_and_determinism", false, [](Script& pool, const Case& c) {
    const int V = c.V;
    Bench bn(pool, c, 2, 9);
    bn.params[0].top_p = 0.8f;
    bn.params[0].repetition_penalty = 1.5f;
    bn.params[1].top_k = 100;
    bn.params[1].presence_penalty = 1.0f;
    bn.upload();
    std::vector<int32_t> prompt = {1, 2, 3, V - 1, V, 300000, -5, 64};
    const int32_t* dp = pool.up(prompt);
    const int sq = bn.row_seq[0];
    // dirty state first
    pool.put_at(bn.d_counts, std::vector<uint16_t>(bn.cld, 3), static_cast<size_t>(sq) * bn.cld);
    pool.put_at(bn.d_rng, std::vector<uint64_t>{99}, sq);
    pool.seed_history(V, dp, static_cast<int>(prompt.size()), sq, bn.d_counts, bn.d_seen, bn.d_rng);
    auto seen = pool.down(bn.d_seen + static_cast<size_t>(sq) * bn.mw, bn.mw);
    auto cnt = pool.down(bn.d_counts + static_cast<size_t>(sq) * bn.cld, bn.cld);
    auto rng = pool.down(bn.d_rng + sq, 1);
    size_t set = 0;
    for (uint32_t w : seen) set += __builtin_popcount(w);
    CHECK_EQ(set, 5u);  // 1, 2, 3, 64, V - 1
    CHECK((seen[(V - 1) / 32] >> ((V - 1) % 32)) & 1u);
    size_t nz = 0;
    for (uint16_t c : cnt) nz += c != 0;
    CHECK_EQ(nz, 0u);
    CHECK_EQ(rng[0], 0u);
    // More prompt ids on top: the bits add up, counts and the position stay.
    pool.put_at(bn.d_counts, std::vector<uint16_t>(1, 7), static_cast<size_t>(sq) * bn.cld);
    pool.put_at(bn.d_rng, std::vector<uint64_t>{5}, sq);
    const std::vector<int32_t> more = {2, 65, V, -1};
    pool.mark_seen(V, pool.up(more), static_cast<int>(more.size()), sq, bn.d_seen);
    seen[65 / 32] |= 1u << (65 % 32);
    CHECK(pool.down(bn.d_seen + static_cast<size_t>(sq) * bn.mw, bn.mw) == seen);
    CHECK_EQ(pool.down(bn.d_counts + static_cast<size_t>(sq) * bn.cld, 1)[0], 7);
    CHECK_EQ(pool.down(bn.d_rng + sq, 1)[0], 5u);
    // Same inputs twice -> same tokens (sequence of 20 steps).
    auto run = [&]() {
      pool.seed_history(V, dp, static_cast<int>(prompt.size()), sq, bn.d_counts, bn.d_seen, bn.d_rng);
      pool.seed_history(V, dp, 0, bn.row_seq[1], bn.d_counts, bn.d_seen, bn.d_rng);
      std::vector<int> out;
      for (int i = 0; i < 20; ++i) {
        bn.run();
        auto t = pool.down(bn.d_tok, 2);
        out.insert(out.end(), t.begin(), t.end());
      }
      return out;
    };
    auto a = run();
    auto b = run();
    CHECK(a == b);
  });
}

TEST(sampler_ban_against_reference) {
  // Ban flag (kSampleBan): the banned id is the raw favourite of every row and is never chosen under the flag, greedy
  // and sampled, with and without an allow mask and a logit_bias on it, in every truncation path. Rows without the flag
  // in the same batch do choose it. Logprobs stay raw: it still heads every top list.
  for_each_case("ban_against_reference", false, [](Script& pool, const Case& c) {
    const int V = c.V;
    const int banned = V - 50;
    const int R = 18;  // rows 0-13 are banned (max_seqs 19 is coprime to 7)
    const int kBanned = 14;
    Bench bn(pool, c, R, 21);
    auto& P = bn.params;
    for (int b = 0; b < R; ++b) {
      float* row = bn.logits.data() + static_cast<size_t>(b) * bn.ld;
      row[banned] = 45.0f;
      P[b].flags = kSampleLogprobs | (b < kBanned ? kSampleBan : 0u);
      P[b].top_logprobs = 5;
      P[b].seed = 500 + b;
    }
    auto mask = [&](int b) {  // ids % 3 == 1, the banned id among them
      P[b].flags |= kSampleUseMask;
      for (int i = 0; i < V; ++i)
        if (i % 3 != banned % 3) bn.mask[static_cast<size_t>(b) * bn.mw + i / 32] &= ~(1u << (i % 32));
    };
    auto bias = [&](int b) {
      P[b].n_bias = 2;
      bn.bias_ids[static_cast<size_t>(b) * kMaxLogitBias] = banned;
      bn.bias_values[static_cast<size_t>(b) * kMaxLogitBias] = 100.0f;
      bn.bias_ids[static_cast<size_t>(b) * kMaxLogitBias + 1] = 500;
      bn.bias_values[static_cast<size_t>(b) * kMaxLogitBias + 1] = 3.0f;
    };
    for (int b = 0; b < 8; ++b) {  // bit 0: sampled, bit 1: mask, bit 2: bias on the banned id
      P[b].temperature = b & 1 ? 1.0f : 0.0f;
      if (b & 2) mask(b);
      if (b & 4) bias(b);
    }
    P[8].top_k = 5;                                    // fast path
    P[9].top_k = 1;                                    // the one kept id is the best allowed one
    P[10].top_p = 0.9f;                                // fast path, peaked
    P[11].top_k = 5000;                                // slow path
    P[12].min_p = 0.05f;
    P[13].temperature = 0.7f;  P[13].top_k = 40;  P[13].top_p = 0.9f;
    bias(13);
    for (int b : {10, 13})
      for (int i = 0; i < 400; ++i) bn.logits[static_cast<size_t>(b) * bn.ld + (i * 499) % V] += 12.0f;
    for (int b : {0, 1}) {  // the runner-up next to the banned id: the chunk's other threads are not hit by the ban
      bn.logits[static_cast<size_t>(b) * bn.ld + banned - 1] = 25.0f;
      bn.logits[static_cast<size_t>(b) * bn.ld + banned + 1] = 24.5f;
    }
    P[14].temperature = 0.0f;                          // controls without the flag
    P[15].temperature = 1.0f;
    P[16].temperature = 0.0f;
    mask(16);
    P[17].temperature = 1.0f;
    bias(17);
    bn.upload();
    for (int step = 0; step < 8; ++step) {
      bn.restore_state();
      bn.run();
      auto tok = pool.down(bn.d_tok, R);
      auto nxt = pool.down(bn.d_next, R);
      auto lp = pool.down(bn.d_lp, R);
      auto tid = pool.down(bn.d_top_ids, static_cast<size_t>(R) * kMaxTopLogprobs);
      auto tlp = pool.down(bn.d_top_lp, static_cast<size_t>(R) * kMaxTopLogprobs);
      auto err = pool.down(bn.d_err, bn.max_seqs);
      for (int b = 0; b < R; ++b) {
        const auto r = bn.ref(b);
        double gap = 0;
        const bool greedy = !(P[b].temperature > 0.0f);
        const bool ok = token_ok(r, tok[b], P[b].seed, bn.rng[bn.row_seq[b]], greedy, &gap);
        if (kChecking && !ok) std::printf("    row %d step %d: gpu %d ref %d (kept %d) gap %.3g\n", b, step, tok[b], r.token, r.n_kept, gap);
        CHECK(ok);
        if (b < kBanned)
          CHECK_NE(tok[b], banned);
        else
          CHECK_EQ(tok[b], banned);
        if (P[b].flags & kSampleUseMask) CHECK_EQ(tok[b] % 3, banned % 3);
        CHECK_EQ(nxt[b], tok[b]);
        CHECK_NEAR(lp[b], r.logprob, 1e-4 * (1 + std::fabs(r.logprob)));
        CHECK_EQ(r.top_ids.size(), 5u);
        CHECK_EQ(r.top_ids[0], banned);
        for (size_t j = 0; j < r.top_ids.size(); ++j) {
          CHECK_EQ(tid[static_cast<size_t>(b) * kMaxTopLogprobs + j], r.top_ids[j]);
          CHECK_NEAR(tlp[static_cast<size_t>(b) * kMaxTopLogprobs + j], r.top_logprobs[j], 1e-4 * (1 + std::fabs(r.top_logprobs[j])));
        }
      }
      for (uint32_t e : err) CHECK_EQ(e, 0u);  // a ban is not a non-finite logit
      for (int b = 0; b < R; ++b) bn.rng[bn.row_seq[b]] += 1;
    }
  });
}

TEST(sampler_ban_with_a_mask_of_only_that_id) {
  // The mask allows only the banned id. Without the ban it is the token; with it nothing survives: token 0 and kErrNonFinite
  // (nothing to sample), greedy and sampled.
  for_each_case("ban_with_a_mask_of_only_that_id", false, [](Script& pool, const Case& c) {
    const int V = c.V;
    const int banned = V - 50;
    const int R = 4;
    Bench bn(pool, c, R, 22);
    for (int b = 0; b < R; ++b) {
      for (int w = 0; w < bn.mw; ++w) bn.mask[static_cast<size_t>(b) * bn.mw + w] = 0;
      bn.mask[static_cast<size_t>(b) * bn.mw + banned / 32] = 1u << (banned % 32);
      bn.params[b].temperature = b & 1 ? 1.0f : 0.0f;
      bn.params[b].flags = kSampleUseMask | (b >= 2 ? kSampleBan : 0u);
    }
    bn.upload();
    bn.run();
    auto tok = pool.down(bn.d_tok, R);
    auto err = pool.down(bn.d_err, bn.max_seqs);
    for (int b = 0; b < R; ++b) {
      const auto r = bn.ref(b);
      CHECK_EQ(tok[b], r.token);
      CHECK_EQ(tok[b], b < 2 ? banned : 0);
      CHECK_EQ(r.nonfinite, b >= 2);
      CHECK_EQ(err[bn.row_seq[b]], b < 2 ? 0u : static_cast<uint32_t>(kErrNonFinite));
    }
  });
}

TEST(sampler_bans_as_values) {
  // Eight ban ids: both ends, both sides of a chunk border, two in one thread's share, one outside the vocabulary and
  // one unused. The banned ids are the raw favourites; each row bans none or all; the mask and greedy / sampled vary.
  for_each_case("bans_as_values", false, [](Script& pool, const Case& c) {
    if (!values_bans(c.fn)) return;
    const int V = c.V;
    const int R = 12;
    Bench bn(pool, c, R, 31);
    const int ids[kMaxBans] = {0, 4095, 4096, 100, 356, V - 1, V, INT_MIN};
    for (int e = 0; e < kMaxBans; ++e) bn.args.ban_ids[e] = ids[e];
    for (int b = 0; b < R; ++b) {
      float* row = bn.logits.data() + static_cast<size_t>(b) * bn.ld;
      for (int e = 0; e < 6; ++e) row[ids[e]] = 60.0f + e;
      row[5000] = 40.0f;
      auto& P = bn.params[b];
      P.seed = 70 + b;
      P.temperature = b & 1 ? 1.0f : 0.0f;
      P.flags = kSampleLogprobs | (b < 8 ? kSampleBan : 0u);
      P.top_logprobs = 6;
      if (b & 2) P.top_k = 40;
      if (b & 4) P.top_p = 0.9f;
    }
    bn.upload();
    for (int step = 0; step < 4; ++step) {
      bn.restore_state();
      bn.run();
      auto tok = pool.down(bn.d_tok, R);
      auto tid = pool.down(bn.d_top_ids, static_cast<size_t>(R) * kMaxTopLogprobs);
      for (int b = 0; b < R; ++b) {
        const auto r = bn.ref(b);
        CHECK_EQ(tok[b], r.token);
        bool banned = false;
        for (int e = 0; e < 6; ++e) banned |= tok[b] == ids[e];
        CHECK_EQ(banned, b >= 8);
        for (int j = 0; j < 6; ++j) CHECK_EQ(tid[static_cast<size_t>(b) * kMaxTopLogprobs + j], ids[5 - j]);
        bn.rng[bn.row_seq[b]] += 1;
      }
      for (uint32_t e : pool.down(bn.d_err, bn.max_seqs)) CHECK_EQ(e, 0u);
    }
  });
}

TEST(sampler_top_logprobs_from_the_last_chunks) {
  // All 20 top entries lie in the last chunk: the merge must see the lists of every chunk.
  for_each_case("top_logprobs_from_the_last_chunks", false, [](Script& pool, const Case& c) {
    const int V = c.V;
    Bench bn(pool, c, 2, 41);
    for (int b = 0; b < 2; ++b) {
      for (int j = 0; j < 25; ++j) bn.logits[static_cast<size_t>(b) * bn.ld + V - 1 - 2 * j] = 50.0f + j;
      bn.params[b].flags = kSampleLogprobs;
      bn.params[b].top_logprobs = b ? 20 : 19;
    }
    bn.upload();
    bn.run();
    auto tid = pool.down(bn.d_top_ids, 2ull * kMaxTopLogprobs);
    auto tlp = pool.down(bn.d_top_lp, 2ull * kMaxTopLogprobs);
    for (int b = 0; b < 2; ++b) {
      const auto r = bn.ref(b);
      for (size_t j = 0; j < r.top_ids.size(); ++j) {
        CHECK_EQ(r.top_ids[j], V - 1 - 2 * static_cast<int>(24 - j));
        CHECK_EQ(tid[static_cast<size_t>(b) * kMaxTopLogprobs + j], r.top_ids[j]);
        CHECK_NEAR(tlp[static_cast<size_t>(b) * kMaxTopLogprobs + j], r.top_logprobs[j], 1e-4 * (1 + std::fabs(r.top_logprobs[j])));
      }
    }
  });
}

TEST(sampler_bad_arguments_are_refused) {
  TestScript pool("bad_arguments");
  const Case c{"", 32000, 32064, kGeneric, false};
  Bench bn(pool, c, 1, 1);
  bn.upload();
  auto refused = [&](const std::function<void(SamplerArgs&)>& f) {
    SamplerArgs a = bn.args;
    f(a);
    pool.sample(kGeneric, a, false);
  };
  refused([](SamplerArgs& a) { a.vocab = 0; });
  refused([](SamplerArgs& a) { a.vocab = kMaxVocab + 1; a.logits_ld = kMaxVocab + 1; });
  refused([](SamplerArgs& a) { a.logits_ld = a.vocab - 1; });
  refused([](SamplerArgs& a) { a.error = nullptr; });
  refused([](SamplerArgs& a) { a.top_ids = nullptr; });
  pool.sample(kGeneric, bn.args, false, 1);         // the workspace is a byte short
  pool.sample(kSelected151669, bn.args, false);     // a compiled copy refuses another shape
  pool.sample(kGeneric, bn.args);
  CHECK(pool.down(bn.d_tok, 1)[0] >= 0);
}

TEST(sampler_compiled_equals_generic) {
  // Same inputs, generic and compiled: every output and all state, bit for bit, over 8 x 6 x 2 combinations of draw and
  // truncation modes, processors and logprobs; rows of one batch mix the modes; B = 1, 16.
  struct Pair {
    const char* name;
    int V, ld;
    Which fn;
  };
  const Pair pairs[] = {{"151669 selected", 151669, 151936, kSelected151669},
                        {"248320 trial", 248320, 248320, kTrial248320},
                        {"151669 fixed", 151669, 151936, kFixed151669},
                        {"200058 fixed", 200058, 200064, kFixed200058},
                        {"248320 fixed", 248320, 248320, kFixed248320}};
  TestScript pool("compiled_equals_generic");
  {
    for (const Pair& pr : pairs) {
      for (int R : {16, 1}) {
        for (int batch = 0; batch < 96; batch += R == 1 ? 7 : 16) {
                pool.reset();
          const Case c{"", pr.V, pr.ld, kGeneric, false};
          Bench bn(pool, c, R, 61 + batch);
          if (values_bans(pr.fn)) {
            const int ids[kMaxBans] = {bn.ban(), 0, 4095, 4096, 100, 356, pr.V - 1, INT_MIN};
            for (int e = 0; e < kMaxBans; ++e) bn.args.ban_ids[e] = ids[e];
          }
          kernels::dense::Rng rr(900 + batch);
          for (auto& w : bn.mask) w = static_cast<uint32_t>(rr.next_u64());
          for (int b = 0; b < R; ++b) {
            const int m = batch + b, mode = m % 8, proc = m / 8 % 6, lp = m / 48;
            auto& P = bn.params[b];
            P.seed = 5000 + m;
            P.temperature = mode == 0 ? 0.0f : mode == 5 ? 2.0f : 0.8f;
            if (mode == 2) P.top_k = 50;
            if (mode == 3) P.top_k = 5000;
            if (mode == 4 || mode == 5) P.top_p = 0.9f;
            if (mode == 6) P.min_p = 0.05f;
            if (mode == 7) P.top_k = 40, P.top_p = 0.8f, P.min_p = 0.01f;
            if (proc == 1 || proc == 5) P.repetition_penalty = 1.2f, P.presence_penalty = 0.4f, P.frequency_penalty = 0.3f;
            if (proc == 2 || proc == 5) {
              P.n_bias = 3;
              const int ids[3] = {17, pr.V - 1, pr.V};
              for (int e = 0; e < 3; ++e) {
                bn.bias_ids[static_cast<size_t>(b) * kMaxLogitBias + e] = ids[e];
                bn.bias_values[static_cast<size_t>(b) * kMaxLogitBias + e] = 12.0f;
              }
            }
            if (proc == 3 || proc == 5) P.flags |= kSampleUseMask;
            if (proc == 4 || proc == 5) P.flags |= kSampleBan;
            if (lp) P.flags |= kSampleLogprobs, P.top_logprobs = 1 + m % 20;
            float* row = bn.logits.data() + static_cast<size_t>(b) * bn.ld;
            row[bn.ban()] = 29.0f;
            if (mode == 4)
              for (int i = 0; i < 300; ++i) row[(i * 499) % pr.V] += 12.0f;
            if (m % 13 == 5) row[12] = NAN;
          }
          bn.upload();
          SamplerArgs g = bn.args;
          g.counts = pool.zeros<uint16_t>(bn.counts.size());
          g.seen = pool.zeros<uint32_t>(bn.seen.size());
          g.rng_step = pool.zeros<uint64_t>(bn.max_seqs);
          g.error = pool.zeros<uint32_t>(bn.max_seqs);
          g.out_token = pool.zeros<int32_t>(R);
          g.next_ids = pool.zeros<int32_t>(R);
          g.out_logprob = pool.zeros<float>(R);
          g.top_ids = pool.zeros<int32_t>(static_cast<size_t>(R) * kMaxTopLogprobs);
          g.top_logprobs = pool.zeros<float>(static_cast<size_t>(R) * kMaxTopLogprobs);
          for (int step = 0; step < 4; ++step) {
            pool.sample(pr.fn, bn.args);
            pool.sample(kGeneric, g);
            const size_t nt = static_cast<size_t>(R) * kMaxTopLogprobs;
            CHECK(pool.equal(bn.d_tok, g.out_token, R));
            CHECK(pool.equal(bn.d_next, g.next_ids, R));
            CHECK(pool.equal(bn.d_lp, g.out_logprob, R));
            CHECK(pool.equal(bn.d_top_ids, g.top_ids, nt));
            CHECK(pool.equal(bn.d_top_lp, g.top_logprobs, nt));
          }
          CHECK(pool.equal(bn.d_counts, g.counts, bn.counts.size()));
          CHECK(pool.equal(bn.d_seen, g.seen, bn.seen.size()));
          CHECK(pool.equal(bn.d_rng, g.rng_step, bn.rng.size()));
          CHECK(pool.equal(bn.d_err, g.error, bn.max_seqs));
        }
      }
      if (kChecking) std::printf("    %s: equal to the generic build\n", pr.name);
    }
  }
}

TEST(sampler_equals_the_inkling_sampler) {
  // Same inputs, both samplers on the device: tokens, log-probabilities, top lists and state are bit-identical.
  TestScript pool("equals_inkling");
  {
    for (int which = 0; which < 2; ++which) {
      const Case& c = kCases[which == 0 ? 0 : 4];
      pool.reset();
      CHECK_EQ(c.V, 200058);  // the Inkling sampler's sizes
      CHECK_EQ(c.ld, 200064);
      const int R = 16;
      Bench bn(pool, c, R, 51);
      CHECK_EQ(bn.ban(), 200008);  // its ban id
      kernels::dense::Rng rr(3);
      for (int b = 0; b < R; ++b) {
        auto& P = bn.params[b];
        P.seed = 900 + b;
        P.temperature = b % 5 == 0 ? 0.0f : 0.5f + 0.2f * (b % 4);
        P.top_k = b % 3 == 1 ? 40 : b == 8 ? 5000 : 0;
        P.top_p = b % 4 == 2 ? 0.9f : 1.0f;
        P.min_p = b % 6 == 3 ? 0.02f : 0.0f;
        P.repetition_penalty = b % 2 ? 1.2f : 1.0f;
        P.presence_penalty = b % 3 == 0 ? 0.4f : 0.0f;
        P.frequency_penalty = b % 4 == 0 ? 0.3f : 0.0f;
        // A third of the rows without logprobs: those skip the raw statistics, and the token must not change.
        P.flags = (b % 3 == 2 ? 0u : kSampleLogprobs) | (b % 2 ? kSampleBan : 0u) | (b % 7 == 0 ? kSampleUseMask : 0u);
        P.top_logprobs = 20;
        P.n_bias = b % 4;
        for (int e = 0; e < 3; ++e) {
          bn.bias_ids[static_cast<size_t>(b) * kMaxLogitBias + e] = static_cast<int>(rr.next_u64() % c.V);
          bn.bias_values[static_cast<size_t>(b) * kMaxLogitBias + e] = 8.0f;
        }
        bn.logits[static_cast<size_t>(b) * bn.ld + bn.ban()] = 29.0f;
        if (b % 3 == 0)
          for (int i = 0; i < 300; ++i) bn.logits[static_cast<size_t>(b) * bn.ld + (i * 499) % c.V] += 9.0f;
      }
      bn.logits[6ull * bn.ld + 12] = NAN;
      for (size_t i = 0; i < bn.mask.size(); ++i) bn.mask[i] = static_cast<uint32_t>(rr.next_u64());
      bn.upload();
      // The Inkling sampler's own state and outputs; its strides are the same at this size.
      SamplerArgs a = bn.args;
      a.counts = pool.zeros<uint16_t>(bn.counts.size());
      a.seen = pool.zeros<uint32_t>(bn.seen.size());
      a.rng_step = pool.zeros<uint64_t>(bn.max_seqs);
      a.out_token = pool.zeros<int32_t>(R);
      a.out_logprob = pool.zeros<float>(R);
      a.top_ids = pool.zeros<int32_t>(static_cast<size_t>(R) * kMaxTopLogprobs);
      a.top_logprobs = pool.zeros<float>(static_cast<size_t>(R) * kMaxTopLogprobs);
      a.error = pool.zeros<uint32_t>(bn.max_seqs);
      for (int step = 0; step < 32; ++step) {
        bn.run();
        pool.sample(kGeneric, a, true, 0, Op::kInkling);
        CHECK(pool.equal(bn.d_tok, a.out_token, R));
        CHECK(pool.equal(bn.d_lp, a.out_logprob, R));
        CHECK(pool.equal(bn.d_top_ids, a.top_ids, static_cast<size_t>(R) * kMaxTopLogprobs));
        CHECK(pool.equal(bn.d_top_lp, a.top_logprobs, static_cast<size_t>(R) * kMaxTopLogprobs));
      }
      CHECK(pool.equal(bn.d_counts, a.counts, bn.counts.size()));
      CHECK(pool.equal(bn.d_seen, a.seen, bn.seen.size()));
      CHECK(pool.equal(bn.d_rng, a.rng_step, bn.rng.size()));
      CHECK(pool.equal(bn.d_err, a.error, bn.max_seqs));
    }
  }
}
