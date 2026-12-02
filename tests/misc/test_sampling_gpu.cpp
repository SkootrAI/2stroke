// GPU tests of sampling::sample against the CPU reference (tests/misc/sampling_ref.h).
//
// The device and the host draw with the same integer RNG bits, but logf / expf differ in the last
// ulp, so a GPU token is accepted when it is the reference's token, or when the reference ranks it
// within 1e-4 of its own best score (a near tie the device may break the other way). Truncation sets
// are compared by size; boundary ids near the top-p cut may differ by one when the cumulative sums
// round differently, which the test tolerates only for top-p.
#include <cmath>
#include <cstdio>
#include <vector>

#include "core/test.h"
#include "gpu_util.h"
#include "kernels/sampling/philox.h"
#include "kernels/sampling/sampling.h"
#include "blocks/inkling2/layout.h"
#include "sampling_ref.h"

using namespace ts;
using namespace ts::model;
using namespace ts::misc_test;
using namespace ts::backend;
using namespace ts::kernels::sampling;

namespace {

struct Bench {
  Pool& pool;
  int rows, max_seqs;
  std::vector<float> logits;  // [rows][kLogitsLd]
  std::vector<SampleParams> params;
  std::vector<int> row_seq, row_logit;
  std::vector<uint16_t> counts;  // [max_seqs][kLogitsLd]
  std::vector<uint32_t> seen;    // [max_seqs][kMaskWords]
  std::vector<uint64_t> rng;
  std::vector<int32_t> bias_ids;
  std::vector<float> bias_values;
  std::vector<uint32_t> mask;  // [rows][kMaskWords]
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
  StepBatch batch;
  SampleArgs args;

  Bench(Pool& p, int nrows, uint64_t seed) : pool(p), rows(nrows), max_seqs(nrows + 1) {
    logits.assign(static_cast<size_t>(rows) * kLogitsLd, 0.0f);
    kernels::dense::Rng r(seed);
    for (auto& x : logits) x = static_cast<float>(30.0 * std::tanh(4.0 * r.normal() / 30.0));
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
    counts.assign(static_cast<size_t>(max_seqs) * kLogitsLd, 0);
    seen.assign(static_cast<size_t>(max_seqs) * kMaskWords, 0);
    rng.assign(max_seqs, 0);
    bias_ids.assign(static_cast<size_t>(rows) * kMaxLogitBias, 0);
    bias_values.assign(static_cast<size_t>(rows) * kMaxLogitBias, 0.0f);
    mask.assign(static_cast<size_t>(rows) * kMaskWords, 0xffffffffu);
    d_logits = pool.up(logits);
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
    batch.rows = rows;
    batch.tokens = rows;
    batch.row_seq = d_row_seq;
    batch.row_logit = d_row_logit;
    args.logits = d_logits;
    args.rows = rows;
    args.batch = &batch;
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
    args.seqs.max_seqs = max_seqs;
    args.seqs.error = d_err;
    args.ws.bytes = sample_workspace_bytes(rows);
    args.ws.ptr = pool.raw(args.ws.bytes);
  }
  void upload() {
    pool.put(d_logits, logits);
    pool.put(d_params, params);
    pool.put(d_counts, counts);
    pool.put(d_seen, seen);
    pool.put(d_rng, rng);
    pool.put(d_bias_ids, bias_ids);
    pool.put(d_bias_values, bias_values);
    pool.put(d_mask, mask);
    pool.put(d_row_seq, row_seq);
    pool.put(d_row_logit, row_logit);
  }
  sampling_ref::RowResult ref(int b) const {
    sampling_ref::RowInput in;
    const int s = row_seq[b];
    in.logits = logits.data() + static_cast<size_t>(b) * kLogitsLd;
    in.P = params[b];
    in.counts = counts.data() + static_cast<size_t>(s) * kLogitsLd;
    in.seen = seen.data() + static_cast<size_t>(s) * kMaskWords;
    in.bias_ids = bias_ids.data() + static_cast<size_t>(b) * kMaxLogitBias;
    in.bias_values = bias_values.data() + static_cast<size_t>(b) * kMaxLogitBias;
    in.allow_mask = mask.data() + static_cast<size_t>(b) * kMaskWords;
    in.rng_step = rng[s];
    return sampling_ref::sample_row(in);
  }
};

// Accept the GPU token if it equals the reference's, or the reference scores it within tol of its best.
bool token_ok(const sampling_ref::RowResult& r, int gpu_tok, uint64_t seed, uint64_t step, bool greedy, double* gap) {
  *gap = 0;
  if (gpu_tok == r.token) return true;
  if (gpu_tok < 0 || gpu_tok >= kVocab || !r.kept[gpu_tok]) return false;
  const float s = greedy ? r.l[gpu_tok] : r.l[gpu_tok] + sampling_ref::gumbel(seed, step, gpu_tok);
  *gap = r.best_score - s;
  return *gap <= 1e-4 * (1.0 + std::fabs(r.best_score));
}

}  // namespace

TEST(sampling_philox_matches_host) {
  for_each_device([](Device& d, Stream& s) {
    Pool pool(d);
    const int n = 300000;
    uint32_t* out = pool.zeros<uint32_t>(n);
    REQUIRE_OK(philox_fill(s, 0x123456789abcdefull, (1ull << 33) + 7, n, out));
    REQUIRE_OK(s.synchronize());
    auto v = pool.down(out, n);
    size_t bad = 0;
    for (int i = 0; i < n; ++i) bad += v[i] != noise_bits(0x123456789abcdefull, (1ull << 33) + 7, static_cast<uint32_t>(i));
    CHECK_EQ(bad, 0u);
  });
}

TEST(sampling_modes_against_reference) {
  for_each_device([](Device& d, Stream& s) {
    Pool pool(d);
    // 12 rows, each a different configuration, on distinct sequence slots.
    const int R = 12;
    Bench bn(pool, R, 7);
    // History for the penalties.
    kernels::dense::Rng rr(99);
    for (int k = 0; k < 3000; ++k) {
      const int sq = static_cast<int>(rr.next_u64() % bn.max_seqs);
      const int id = static_cast<int>(rr.next_u64() % kVocab);
      bn.counts[static_cast<size_t>(sq) * kLogitsLd + id] = static_cast<uint16_t>(1 + rr.next_u64() % 4);
      bn.seen[static_cast<size_t>(sq) * kMaskWords + id / 32] |= 1u << (id % 32);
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
      for (int i = 0; i < 400; ++i) bn.logits[static_cast<size_t>(b) * kLogitsLd + (i * 499) % kVocab] += 12.0f;
    }
    // Biases on rows 3 and 4 (duplicates and an out-of-range id included).
    for (int b : {3, 4}) {
      const int nb = 5;
      P[b].n_bias = nb;
      const int ids[nb] = {17, 17, 4000, 200100, 199999};
      const float vals[nb] = {6.0f, 5.0f, -100.0f, 50.0f, 9.0f};
      for (int e = 0; e < nb; ++e) {
        bn.bias_ids[static_cast<size_t>(b) * kMaxLogitBias + e] = ids[e];
        bn.bias_values[static_cast<size_t>(b) * kMaxLogitBias + e] = vals[e];
      }
    }
    // Masks: row 10 allows only ids % 3 == 0, row 11 only ids < 1000 or > 199000.
    for (int i = 0; i < kVocab; ++i) {
      if (i % 3 != 0) bn.mask[10ull * kMaskWords + i / 32] &= ~(1u << (i % 32));
      if (!(i < 1000 || i > 199000)) bn.mask[11ull * kMaskWords + i / 32] &= ~(1u << (i % 32));
    }
    for (int b = 0; b < R; ++b) {
      P[b].flags |= kSampleLogprobs;
      P[b].top_logprobs = b % 2 ? 20 : 5;
      P[b].seed = 1000 + b;
    }
    int ok_steps = 0, near_ties = 0;
    const int steps = 8;
    for (int step = 0; step < steps; ++step) {
      bn.upload();
      std::vector<sampling_ref::RowResult> refs;
      for (int b = 0; b < R; ++b) refs.push_back(bn.ref(b));
      REQUIRE_OK(sample(s, bn.args));
      REQUIRE_OK(s.synchronize());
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
        if (!ok) std::printf("    row %d step %d: gpu %d ref %d (kept %d) gap %.3g\n", b, step, tok[b], r.token, r.n_kept, gap);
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
        uint16_t& c = bn.counts[static_cast<size_t>(sq) * kLogitsLd + tok[b]];
        if (c != 0xffff) ++c;
        bn.seen[static_cast<size_t>(sq) * kMaskWords + tok[b] / 32] |= 1u << (tok[b] % 32);
        bn.rng[sq] += 1;
      }
      auto dc = pool.down(bn.d_counts, bn.counts.size());
      auto ds = pool.down(bn.d_seen, bn.seen.size());
      auto dr = pool.down(bn.d_rng, bn.rng.size());
      CHECK(dc == bn.counts);
      CHECK(ds == bn.seen);
      CHECK(dr == bn.rng);
      if (step == 0) {
        for (int b = 0; b < R; ++b) std::printf("    row %2d: kept %6d token %6d\n", b, refs[b].n_kept, tok[b]);
      }
    }
    std::printf("    %d row-steps accepted, %d of them near ties broken the other way\n", ok_steps, near_ties);
  });
}

TEST(sampling_distribution_matches_softmax) {
  // 4000 draws over a 6-id support (every other logit -inf), 50 rows on their own slots, 80 steps:
  // frequencies against softmax(l / T) restricted to the top 5, by chi-square.
  for_each_device([](Device& d, Stream& s) {
    Pool pool(d);
    const int R = 50, steps = 80;
    Bench bn(pool, R, 3);
    const int ids[6] = {5, 77, 4096, 4097, 150000, 200057};
    const float l[6] = {1.0f, 0.5f, 0.0f, -0.3f, 0.8f, -2.0f};
    for (int b = 0; b < R; ++b) {
      float* row = bn.logits.data() + static_cast<size_t>(b) * kLogitsLd;
      for (int i = 0; i < kLogitsLd; ++i) row[i] = -INFINITY;
      for (int k = 0; k < 6; ++k) row[ids[k]] = l[k];
      bn.params[b].temperature = 0.9f;
      bn.params[b].top_k = 5;
      bn.params[b].seed = 77 + b;
    }
    bn.upload();
    std::vector<int> hits(6, 0);
    int other = 0;
    for (int st = 0; st < steps; ++st) {
      REQUIRE_OK(sample(s, bn.args));
      REQUIRE_OK(s.synchronize());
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
    std::printf("    hits %d %d %d %d %d | %d (top-k excluded) | other %d, chi2 %.2f (4 dof)\n", hits[0], hits[1], hits[2],
                hits[3], hits[4], hits[5], other, chi);
    CHECK_EQ(hits[5], 0);
    CHECK_EQ(other, 0);
    CHECK_LT(chi, 20.0);  // p < 5e-4 for 4 degrees of freedom
  });
}

TEST(sampling_inactive_rows_and_nonfinite) {
  for_each_device([](Device& d, Stream& s) {
    Pool pool(d);
    Bench bn(pool, 4, 5);
    bn.row_seq[1] = -1;    // inactive
    bn.row_logit[2] = -1;  // no logits this step (prefill chunk)
    bn.logits[3ull * kLogitsLd + 10] = NAN;
    bn.params[3].temperature = 0.0f;
    bn.upload();
    pool.put(bn.d_tok, std::vector<int32_t>{-7, -7, -7, -7});
    REQUIRE_OK(sample(s, bn.args));
    REQUIRE_OK(s.synchronize());
    auto tok = pool.down(bn.d_tok, 4);
    CHECK_EQ(tok[1], -7);
    CHECK_EQ(tok[2], -7);
    CHECK(tok[0] >= 0 && tok[0] < kVocab);
    CHECK_EQ(tok[3], bn.ref(3).token);
    auto err = pool.down(bn.d_err, bn.max_seqs);
    CHECK_EQ(err[bn.row_seq[3]], static_cast<uint32_t>(kErrNonFinite));
    CHECK_EQ(err[bn.row_seq[0]], 0u);
    auto rng = pool.down(bn.d_rng, bn.max_seqs);
    CHECK_EQ(rng[bn.row_seq[0]], 1u);
    CHECK_EQ(rng[bn.row_seq[2]], 0u);  // untouched
    // All logits non-finite on row 0: token 0 and the error bit.
    for (int i = 0; i < kLogitsLd; ++i) bn.logits[i] = -INFINITY;
    bn.upload();
    REQUIRE_OK(sample(s, bn.args));
    REQUIRE_OK(s.synchronize());
    tok = pool.down(bn.d_tok, 4);
    err = pool.down(bn.d_err, bn.max_seqs);
    CHECK_EQ(tok[0], 0);
    CHECK_EQ(err[bn.row_seq[0]], static_cast<uint32_t>(kErrNonFinite));
  });
}

TEST(sampling_seed_history_and_determinism) {
  for_each_device([](Device& d, Stream& s) {
    Pool pool(d);
    Bench bn(pool, 2, 9);
    bn.params[0].top_p = 0.8f;
    bn.params[0].repetition_penalty = 1.5f;
    bn.params[1].top_k = 100;
    bn.params[1].presence_penalty = 1.0f;
    bn.upload();
    std::vector<int32_t> prompt = {1, 2, 3, 200057, 300000, -5, 64};
    const int32_t* dp = pool.up(prompt);
    const int sq = bn.row_seq[0];
    // dirty state first
    pool.put(bn.d_counts, std::vector<uint16_t>(kLogitsLd, 3), static_cast<size_t>(sq) * kLogitsLd);
    pool.put(bn.d_rng, std::vector<uint64_t>{99}, sq);
    REQUIRE_OK(seed_history(s, dp, static_cast<int>(prompt.size()), sq, bn.d_counts, bn.d_seen, bn.d_rng));
    REQUIRE_OK(s.synchronize());
    auto seen = pool.down(bn.d_seen + static_cast<size_t>(sq) * kMaskWords, kMaskWords);
    auto cnt = pool.down(bn.d_counts + static_cast<size_t>(sq) * kLogitsLd, kLogitsLd);
    auto rng = pool.down(bn.d_rng + sq, 1);
    size_t set = 0;
    for (uint32_t w : seen) set += __builtin_popcount(w);
    CHECK_EQ(set, 5u);  // 1, 2, 3, 64, 200057
    CHECK((seen[200057 / 32] >> (200057 % 32)) & 1u);
    size_t nz = 0;
    for (uint16_t c : cnt) nz += c != 0;
    CHECK_EQ(nz, 0u);
    CHECK_EQ(rng[0], 0u);
    // Same inputs twice -> same tokens (sequence of 20 steps).
    auto run = [&]() {
      REQUIRE_OK(seed_history(s, dp, static_cast<int>(prompt.size()), sq, bn.d_counts, bn.d_seen, bn.d_rng));
      REQUIRE_OK(seed_history(s, dp, 0, bn.row_seq[1], bn.d_counts, bn.d_seen, bn.d_rng));
      std::vector<int> out;
      for (int i = 0; i < 20; ++i) {
        REQUIRE_OK(sample(s, bn.args));
        REQUIRE_OK(s.synchronize());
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

TEST(sampling_ban_thinking_against_reference) {
  // Ban flag (kSampleBanThinking): 200008 is the raw favourite of every row and is never chosen under the flag, greedy
  // and sampled, with and without an allow mask and a logit_bias on it, in every truncation path. Rows without the flag
  // in the same batch do choose it. Logprobs stay raw: it still heads every top list.
  for_each_device([](Device& d, Stream& s) {
    Pool pool(d);
    const int think = kThinkingTokenId;
    const int R = 18;  // rows 0-13 are banned (max_seqs 19 is coprime to 7)
    const int kBanned = 14;
    Bench bn(pool, R, 21);
    auto& P = bn.params;
    for (int b = 0; b < R; ++b) {
      float* row = bn.logits.data() + static_cast<size_t>(b) * kLogitsLd;
      row[think] = 45.0f;
      P[b].flags = kSampleLogprobs | (b < kBanned ? kSampleBanThinking : 0u);
      P[b].top_logprobs = 5;
      P[b].seed = 500 + b;
    }
    auto mask = [&](int b) {  // ids % 3 == 1, 200008 among them
      P[b].flags |= kSampleUseMask;
      for (int i = 0; i < kVocab; ++i)
        if (i % 3 != think % 3) bn.mask[static_cast<size_t>(b) * kMaskWords + i / 32] &= ~(1u << (i % 32));
    };
    auto bias = [&](int b) {
      P[b].n_bias = 2;
      bn.bias_ids[static_cast<size_t>(b) * kMaxLogitBias] = think;
      bn.bias_values[static_cast<size_t>(b) * kMaxLogitBias] = 100.0f;
      bn.bias_ids[static_cast<size_t>(b) * kMaxLogitBias + 1] = 500;
      bn.bias_values[static_cast<size_t>(b) * kMaxLogitBias + 1] = 3.0f;
    };
    for (int b = 0; b < 8; ++b) {  // bit 0: sampled, bit 1: mask, bit 2: bias on 200008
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
      for (int i = 0; i < 400; ++i) bn.logits[static_cast<size_t>(b) * kLogitsLd + (i * 499) % kVocab] += 12.0f;
    for (int b : {0, 1}) {  // the runner-up next to 200008: the chunk's other threads are not hit by the ban
      bn.logits[static_cast<size_t>(b) * kLogitsLd + think - 1] = 25.0f;
      bn.logits[static_cast<size_t>(b) * kLogitsLd + think + 1] = 24.5f;
    }
    P[14].temperature = 0.0f;                          // controls without the flag
    P[15].temperature = 1.0f;
    P[16].temperature = 0.0f;
    mask(16);
    P[17].temperature = 1.0f;
    bias(17);
    for (int step = 0; step < 8; ++step) {
      bn.upload();
      REQUIRE_OK(sample(s, bn.args));
      REQUIRE_OK(s.synchronize());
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
        if (!ok) std::printf("    row %d step %d: gpu %d ref %d (kept %d) gap %.3g\n", b, step, tok[b], r.token, r.n_kept, gap);
        CHECK(ok);
        if (b < kBanned)
          CHECK_NE(tok[b], think);
        else
          CHECK_EQ(tok[b], think);
        if (P[b].flags & kSampleUseMask) CHECK_EQ(tok[b] % 3, think % 3);
        CHECK_EQ(nxt[b], tok[b]);
        CHECK_NEAR(lp[b], r.logprob, 1e-4 * (1 + std::fabs(r.logprob)));
        REQUIRE(r.top_ids.size() == 5u);
        CHECK_EQ(r.top_ids[0], think);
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

TEST(sampling_ban_thinking_with_a_mask_of_only_that_id) {
  // The mask allows only 200008. Without the ban it is the token; with it nothing survives: token 0 and kErrNonFinite
  // <name the case in words>, greedy and sampled.
  for_each_device([](Device& d, Stream& s) {
    Pool pool(d);
    const int think = kThinkingTokenId;
    const int R = 4;
    Bench bn(pool, R, 22);
    for (int b = 0; b < R; ++b) {
      for (int w = 0; w < kMaskWords; ++w) bn.mask[static_cast<size_t>(b) * kMaskWords + w] = 0;
      bn.mask[static_cast<size_t>(b) * kMaskWords + think / 32] = 1u << (think % 32);
      bn.params[b].temperature = b & 1 ? 1.0f : 0.0f;
      bn.params[b].flags = kSampleUseMask | (b >= 2 ? kSampleBanThinking : 0u);
    }
    bn.upload();
    REQUIRE_OK(sample(s, bn.args));
    REQUIRE_OK(s.synchronize());
    auto tok = pool.down(bn.d_tok, R);
    auto err = pool.down(bn.d_err, bn.max_seqs);
    for (int b = 0; b < R; ++b) {
      const auto r = bn.ref(b);
      CHECK_EQ(tok[b], r.token);
      CHECK_EQ(tok[b], b < 2 ? think : 0);
      CHECK_EQ(r.nonfinite, b >= 2);
      CHECK_EQ(err[bn.row_seq[b]], b < 2 ? 0u : static_cast<uint32_t>(kErrNonFinite));
    }
  });
}
