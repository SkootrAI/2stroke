// Host tests of the sampler's RNG and of the CPU reference sampler's semantics (sampling.h).
#include <cmath>
#include <vector>

#include "core/test.h"
#include "kernels/sampling/philox.h"
#include "sampling_ref.h"

using namespace ts;
using namespace ts::kernels::sampling;
using ts::model::kLogitsLd;
using ts::model::kVocab;

TEST(philox_is_a_function_of_seed_step_and_id) {
  CHECK_EQ(noise_bits(1, 2, 3), noise_bits(1, 2, 3));
  CHECK_NE(noise_bits(1, 2, 3), noise_bits(1, 2, 4));
  CHECK_NE(noise_bits(1, 2, 3), noise_bits(1, 3, 3));
  CHECK_NE(noise_bits(1, 2, 3), noise_bits(2, 2, 3));
  CHECK_NE(noise_bits(1ull << 32, 0, 0), noise_bits(0, 0, 0));  // high seed word is used
  CHECK_NE(noise_bits(0, 1ull << 32, 0), noise_bits(0, 0, 0));  // high step word is used
}

TEST(philox_uniform_and_gumbel_statistics) {
  // 2^20 draws: 256-bucket chi-square of u, the bit balance, and the Gumbel mean (Euler's gamma).
  const int n = 1 << 20;
  std::vector<int> hist(256, 0);
  std::vector<int> ones(32, 0);
  double gsum = 0.0;
  float umin = 1.0f, umax = 0.0f;
  for (int i = 0; i < n; ++i) {
    const uint32_t b = noise_bits(12345, static_cast<uint64_t>(i >> 12), static_cast<uint32_t>(i & 4095));
    for (int k = 0; k < 32; ++k) ones[k] += (b >> k) & 1;
    const float u = noise_uniform(b);
    umin = std::fmin(umin, u);
    umax = std::fmax(umax, u);
    hist[static_cast<int>(u * 256.0f)]++;
    gsum += -std::log(-std::log(static_cast<double>(u)));
  }
  double chi = 0.0;
  const double e = n / 256.0;
  for (int h : hist) chi += (h - e) * (h - e) / e;
  // 255 degrees of freedom: mean 255, sd 22.6; 400 is beyond 6 sd.
  CHECK_LT(chi, 400.0);
  for (int k = 0; k < 32; ++k) CHECK_NEAR(ones[k], n / 2.0, 6 * std::sqrt(n / 4.0));
  CHECK_GT(umin, 0.0f);
  CHECK_LT(umax, 1.0f);
  CHECK_NEAR(gsum / n, 0.5772156649, 0.01);
}

namespace {

struct Row {
  std::vector<float> logits = std::vector<float>(kLogitsLd, -10.0f);
  std::vector<uint16_t> counts = std::vector<uint16_t>(kLogitsLd, 0);
  std::vector<uint32_t> seen = std::vector<uint32_t>(kMaskWords, 0);
  std::vector<int32_t> bias_ids;
  std::vector<float> bias_values;
  SampleParams P{};
  Row() {
    P.temperature = 1.0f;
    P.top_p = 1.0f;
    P.repetition_penalty = 1.0f;
  }
  sampling_ref::RowResult run(uint64_t step = 0) {
    sampling_ref::RowInput in;
    in.logits = logits.data();
    in.P = P;
    in.P.n_bias = static_cast<int>(bias_ids.size());
    in.counts = counts.data();
    in.seen = seen.data();
    in.bias_ids = bias_ids.data();
    in.bias_values = bias_values.data();
    in.rng_step = step;
    return sampling_ref::sample_row(in);
  }
};

}  // namespace

TEST(sampling_ref_greedy_penalties_bias) {
  Row r;
  r.P.temperature = 0.0f;
  r.logits[10] = 5.0f;
  r.logits[20] = 4.5f;
  CHECK_EQ(r.run().token, 10);
  r.seen[10 >> 5] |= 1u << (10 & 31);
  r.P.repetition_penalty = 1.2f;  // 5 / 1.2 = 4.17 < 4.5
  CHECK_EQ(r.run().token, 20);
  r.P.repetition_penalty = 1.0f;
  r.counts[10] = 2;
  r.P.frequency_penalty = 0.3f;  // 5 - 0.6 = 4.4
  CHECK_EQ(r.run().token, 20);
  r.P.frequency_penalty = 0.0f;
  r.bias_ids = {20, 20, 300000};
  r.bias_values = {-0.4f, -0.4f, 100.0f};  // duplicates add; out-of-range id ignored
  CHECK_EQ(r.run().token, 10);
  r.logits[30] = 5.0f;  // tie with 10 -> lower id
  CHECK_EQ(r.run().token, 10);
}

TEST(sampling_ref_truncation_sets) {
  Row r;
  for (int i = 0; i < 10; ++i) r.logits[i] = 10.0f - i;  // a clear ranking over 10 ids
  r.P.top_k = 3;
  CHECK_EQ(r.run().n_kept, 3);
  r.P.top_k = 0;
  r.P.min_p = std::exp(-2.5f);  // keeps l >= max - 2.5: ids 0, 1, 2
  CHECK_EQ(r.run().n_kept, 3);
  r.P.min_p = 0.0f;
  // top_p 0.7: p0 = 0.632, p0 + p1 = 0.865 -> 2 ids
  r.P.top_p = 0.7f;
  CHECK_EQ(r.run().n_kept, 2);
  r.P.top_p = 0.6f;
  CHECK_EQ(r.run().n_kept, 1);
  // all draws land in the kept set
  r.P.top_p = 0.9f;
  for (int s = 0; s < 50; ++s) CHECK_LT(r.run(s).token, 3);
}

// Ban flag: kSampleBanThinking removes <|content_thinking|> from the choice, and logprobs stay raw.
TEST(sampling_ref_thinking_ban) {
  const int think = model::kThinkingTokenId;
  Row r;
  r.logits[think] = 9.0f;  // the clear favourite
  r.logits[500] = 6.0f;
  r.logits[501] = 5.5f;
  r.P.flags = kSampleLogprobs;
  r.P.top_logprobs = 2;
  // Flag off: the same result as before the flag existed (greedy and sampled).
  r.P.temperature = 0.0f;
  sampling_ref::RowResult off = r.run();
  CHECK_EQ(off.token, think);
  // Flag on, greedy: the next best id; the logprob of the token and the top list are the raw model's.
  r.P.flags |= kSampleBanThinking;
  sampling_ref::RowResult on = r.run();
  CHECK_EQ(on.token, 500);
  CHECK(!on.nonfinite);
  CHECK_EQ(on.top_ids.size(), 2u);
  CHECK_EQ(on.top_ids[0], think);  // raw: the banned id is still the most likely one
  CHECK(on.l[think] == -INFINITY);
  CHECK_EQ(on.l[500], off.l[500]);  // nothing else moves
  // Sampled: 200008 is never drawn, and the other ids keep their order of scores.
  r.P.temperature = 1.0f;
  r.logits[500] = 9.0f;
  for (int s = 0; s < 24; ++s) CHECK_NE(r.run(static_cast<uint64_t>(s)).token, think);
  // Flag off at temperature 1: bit-identical to a row that never had the flag.
  r.P.flags = kSampleLogprobs;
  for (int s = 0; s < 4; ++s) {
    sampling_ref::RowResult a = r.run(static_cast<uint64_t>(s));
    Row plain;
    plain.logits = r.logits;
    plain.P = r.P;
    sampling_ref::RowResult b = plain.run(static_cast<uint64_t>(s));
    CHECK_EQ(a.token, b.token);
    CHECK_EQ(a.best_score, b.best_score);
    CHECK_EQ(a.logprob, b.logprob);
  }
}

TEST(sampling_ref_thinking_ban_with_a_mask_of_only_that_id) {
  // A mask that allows only 200008, plus the ban: nothing survives, so token 0 and kErrNonFinite.
  const int think = model::kThinkingTokenId;
  Row r;
  r.P.temperature = 0.0f;
  std::vector<uint32_t> mask(kMaskWords, 0u);
  mask[think >> 5] |= 1u << (think & 31);
  r.P.flags = kSampleUseMask;
  sampling_ref::RowInput in;
  in.logits = r.logits.data();
  in.counts = r.counts.data();
  in.seen = r.seen.data();
  in.allow_mask = mask.data();
  in.P = r.P;
  sampling_ref::RowResult m = sampling_ref::sample_row(in);
  CHECK_EQ(m.token, think);
  CHECK(!m.nonfinite);
  in.P.flags = kSampleUseMask | kSampleBanThinking;
  sampling_ref::RowResult both = sampling_ref::sample_row(in);
  CHECK_EQ(both.token, 0);
  CHECK(both.nonfinite);
  CHECK_EQ(both.n_kept, 0);
}

TEST(sampling_ban_flag_layout) {
  CHECK_EQ(sizeof(SampleParams), 48u);
  CHECK_EQ(static_cast<uint32_t>(kSampleBanThinking) & (kSampleLogprobs | kSampleUseMask), 0u);
  CHECK_EQ(model::kThinkingTokenId, 200008);
}
