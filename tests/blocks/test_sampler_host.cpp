// Host tests of the block sampler's RNG and CPU reference (blocks/sampler/sampler.h) for several vocabularies, and the
// anchor: at Inkling's size the reference gives exactly the results of the Inkling sampler's reference.
#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>

#include "../misc/sampling_ref.h"
#include "blocks/philox.h"
#include "blocks/sampler/sampler.h"
#include "core/test.h"
#include "kernels/dense/dense_format.h"
#include "kernels/sampling/philox.h"
#include "sampler_ref.h"

using namespace ts;
using namespace ts::blocks::sampler;

namespace {

const int kVocabs[] = {200058, 151669, 32000, 248320, 100, 4096, 4097, 262144};

struct Row {
  int V;
  std::vector<float> logits;
  std::vector<uint16_t> counts;
  std::vector<uint32_t> seen, mask;
  std::vector<int32_t> bias_ids, bans;
  std::vector<float> bias_values;
  SampleParams P{};
  explicit Row(int v)
      : V(v), logits(v, -10.0f), counts(counts_ld(v), 0), seen(mask_words(v), 0), mask(mask_words(v), 0xffffffffu) {
    P.temperature = 1.0f;
    P.top_p = 1.0f;
    P.repetition_penalty = 1.0f;
  }
  sampler_ref::RowResult run(uint64_t step = 0) const {
    sampler_ref::RowInput in;
    in.vocab = V;
    in.ban_ids = bans;
    in.logits = logits.data();
    in.P = P;
    in.P.n_bias = static_cast<int>(bias_ids.size());
    in.counts = counts.data();
    in.seen = seen.data();
    in.bias_ids = bias_ids.data();
    in.bias_values = bias_values.data();
    in.allow_mask = mask.data();
    in.rng_step = step;
    return sampler_ref::sample_row(in);
  }
};

}  // namespace

TEST(sampler_philox_copy_has_the_same_bits) {
  kernels::dense::Rng r(1);
  for (int k = 0; k < 200000; ++k) {
    const uint64_t seed = r.next_u64(), step = r.next_u64();
    const uint32_t id = static_cast<uint32_t>(r.next_u64());
    const uint32_t a = blocks::noise_bits(seed, step, id);
    REQUIRE(a == kernels::sampling::noise_bits(seed, step, id));
    REQUIRE(blocks::noise_uniform(a) == kernels::sampling::noise_uniform(a));
  }
}

TEST(sampler_params_have_the_inkling_layout) {
  CHECK_EQ(sizeof(SampleParams), sizeof(kernels::sampling::SampleParams));
  CHECK_EQ(offsetof(SampleParams, seed), offsetof(kernels::sampling::SampleParams, seed));
  CHECK_EQ(offsetof(SampleParams, flags), offsetof(kernels::sampling::SampleParams, flags));
  CHECK_EQ(static_cast<uint32_t>(kSampleLogprobs), static_cast<uint32_t>(kernels::sampling::kSampleLogprobs));
  CHECK_EQ(static_cast<uint32_t>(kSampleUseMask), static_cast<uint32_t>(kernels::sampling::kSampleUseMask));
  CHECK_EQ(static_cast<uint32_t>(kSampleBan), static_cast<uint32_t>(kernels::sampling::kSampleBanThinking));
  CHECK_EQ(kMaxTopLogprobs, kernels::sampling::kMaxTopLogprobs);
  CHECK_EQ(kMaxLogitBias, kernels::sampling::kMaxLogitBias);
}

TEST(sampler_strides) {
  CHECK_EQ(mask_words(200058), 6252);
  CHECK_EQ(mask_words(151669), 4740);
  CHECK_EQ(counts_ld(151669), 151680);
  CHECK_EQ(chunk_count(151669), 38);
  CHECK_EQ(chunk_count(248320), 61);
  CHECK_EQ(chunk_count(4096), 1);
  CHECK_EQ(chunk_count(4097), 2);
  CHECK_EQ(chunk_count(kMaxVocab), kMaxChunks);
}

TEST(sampler_ref_equals_the_inkling_reference) {
  const int V = model::kVocab;
  kernels::dense::Rng rr(7);
  for (int cfg = 0; cfg < 48; ++cfg) {
    Row r(V);
    for (auto& x : r.logits) x = static_cast<float>(30.0 * std::tanh(4.0 * rr.normal() / 30.0));
    r.logits[model::kThinkingTokenId] = cfg % 2 ? 29.5f : 0.0f;
    if (cfg % 11 == 5) r.logits[77] = NAN;
    r.counts.resize(model::kLogitsLd, 0);
    for (int k = 0; k < 2000; ++k) {
      const int id = static_cast<int>(rr.next_u64() % V);
      r.counts[id] = static_cast<uint16_t>(1 + rr.next_u64() % 4);
      r.seen[id / 32] |= 1u << (id % 32);
    }
    for (auto& w : r.mask) w = static_cast<uint32_t>(rr.next_u64());
    r.P.temperature = cfg % 4 == 0 ? 0.0f : 0.4f + 0.3f * (cfg % 5);
    r.P.top_k = cfg % 3 == 1 ? 40 : 0;
    r.P.top_p = cfg % 5 == 2 ? 0.9f : 1.0f;
    r.P.min_p = cfg % 7 == 3 ? 0.05f : 0.0f;
    r.P.repetition_penalty = cfg % 2 ? 1.2f : 1.0f;
    r.P.presence_penalty = cfg % 3 ? 0.3f : 0.0f;
    r.P.frequency_penalty = cfg % 5 ? 0.2f : 0.0f;
    r.P.seed = 1000 + cfg;
    r.P.flags = kSampleLogprobs | (cfg % 3 == 0 ? kSampleUseMask : 0u) | (cfg % 2 ? kSampleBan : 0u);
    r.P.top_logprobs = 20;
    r.bans = {-1, model::kThinkingTokenId};
    r.bias_ids = {17, 17, V + 42, V - 1};
    r.bias_values = {6.0f, 5.0f, 50.0f, 4.0f};
    const sampler_ref::RowResult a = r.run(5 + cfg);
    sampling_ref::RowInput in;
    in.logits = r.logits.data();
    static_assert(sizeof(in.P) == sizeof(r.P), "params");
    std::memcpy(static_cast<void*>(&in.P), &r.P, sizeof(in.P));
    in.P.n_bias = static_cast<int>(r.bias_ids.size());
    in.counts = r.counts.data();
    in.seen = r.seen.data();
    in.bias_ids = r.bias_ids.data();
    in.bias_values = r.bias_values.data();
    in.allow_mask = r.mask.data();
    in.rng_step = 5 + cfg;
    const sampling_ref::RowResult b = sampling_ref::sample_row(in);
    CHECK_EQ(a.token, b.token);
    CHECK_EQ(a.nonfinite, b.nonfinite);
    CHECK(a.l == b.l);
    CHECK(a.kept == b.kept);
    CHECK_EQ(a.n_kept, b.n_kept);
    CHECK_EQ(a.best_score, b.best_score);
    CHECK_EQ(a.second_score, b.second_score);
    CHECK_EQ(a.logprob, b.logprob);
    CHECK(a.top_ids == b.top_ids);
    CHECK(a.top_logprobs == b.top_logprobs);
  }
}

TEST(sampler_ref_greedy_penalties_bias) {
  for (int V : kVocabs) {
    Row r(V);
    r.P.temperature = 0.0f;
    r.logits[10] = 5.0f;
    r.logits[20] = 4.5f;
    CHECK_EQ(r.run().token, 10);
    r.seen[0] |= 1u << 10;
    r.P.repetition_penalty = 1.2f;  // 5 / 1.2 = 4.17 < 4.5
    CHECK_EQ(r.run().token, 20);
    r.P.repetition_penalty = 1.0f;
    r.counts[10] = 2;
    r.P.frequency_penalty = 0.3f;  // 5 - 0.6 = 4.4
    CHECK_EQ(r.run().token, 20);
    r.P.frequency_penalty = 0.0f;
    r.bias_ids = {20, 20, V, 300000, -1};
    r.bias_values = {-0.4f, -0.4f, 100.0f, 100.0f, 100.0f};  // duplicates add; out-of-range ids ignored
    CHECK_EQ(r.run().token, 10);
    r.logits[30] = 5.0f;  // tie with 10 -> lower id
    CHECK_EQ(r.run().token, 10);
    r.logits[V - 1] = 6.0f;  // the last id can be sampled
    CHECK_EQ(r.run().token, V - 1);
  }
}

TEST(sampler_ref_truncation_sets) {
  for (int V : kVocabs) {
    Row r(V);
    for (float& x : r.logits) x = -30.0f;
    for (int i = 0; i < 10; ++i) r.logits[i] = 10.0f - i;  // a clear ranking over 10 ids
    r.P.top_k = 3;
    CHECK_EQ(r.run().n_kept, 3);
    r.P.top_k = V;  // off
    CHECK_EQ(r.run().n_kept, V);
    r.P.top_k = 0;
    r.P.min_p = std::exp(-2.5f);  // keeps l >= max - 2.5: ids 0, 1, 2
    CHECK_EQ(r.run().n_kept, 3);
    r.P.min_p = 0.0f;
    r.P.top_p = 0.7f;  // p0 = 0.632, p0 + p1 = 0.865 -> 2 ids
    CHECK_EQ(r.run().n_kept, 2);
    r.P.top_p = 0.6f;
    CHECK_EQ(r.run().n_kept, 1);
    r.P.top_p = 0.9f;  // all draws land in the kept set
    for (int s = 0; s < 10; ++s) CHECK_LT(r.run(s).token, 3);
  }
}

TEST(sampler_ref_bans) {
  for (int V : kVocabs) {
    Row r(V);
    r.bans = {50, V - 1, V, -1};
    r.logits[50] = 9.0f;
    r.logits[V - 1] = 8.0f;
    r.logits[60] = 6.0f;
    r.P.flags = kSampleLogprobs;
    r.P.top_logprobs = 2;
    r.P.temperature = 0.0f;
    CHECK_EQ(r.run().token, 50);  // flag off: no ban
    r.P.flags |= kSampleBan;
    sampler_ref::RowResult on = r.run();
    CHECK_EQ(on.token, 60);
    CHECK(!on.nonfinite);
    CHECK_EQ(on.top_ids[0], 50);  // logprobs stay raw
    CHECK_EQ(on.top_ids[1], V - 1);
    r.P.temperature = 1.0f;
    for (int s = 0; s < 8; ++s) {
      const int t = r.run(s).token;
      CHECK(t != 50 && t != V - 1);
    }
    // A mask of only a banned id: nothing survives.
    for (auto& w : r.mask) w = 0;
    r.mask[50 / 32] = 1u << (50 % 32);
    r.P.flags = kSampleUseMask;
    CHECK_EQ(r.run().token, 50);
    r.P.flags = kSampleUseMask | kSampleBan;
    on = r.run();
    CHECK_EQ(on.token, 0);
    CHECK(on.nonfinite);
  }
}
