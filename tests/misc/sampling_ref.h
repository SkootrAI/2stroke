// CPU reference of the sampler: the normative definition in kernels/sampling/sampling.h, written
// directly (full sort of the vocabulary, double-precision cumulative sums). Host only.
#pragma once

#include <cstdint>
#include <vector>

#include "blocks/inkling2/layout.h"

namespace ts {
namespace sampling_ref {

struct RowInput {
  const float* logits = nullptr;     // [kVocab] (at least)
  kernels::sampling::SampleParams P{};
  const uint16_t* counts = nullptr;  // [kLogitsLd]
  const uint32_t* seen = nullptr;    // [kMaskWords]
  const int32_t* bias_ids = nullptr; // [n_bias]
  const float* bias_values = nullptr;
  const uint32_t* allow_mask = nullptr;  // [kMaskWords] or null
  uint64_t rng_step = 0;
};

struct RowResult {
  int token = 0;
  bool nonfinite = false;
  std::vector<float> l;          // processed (tempered) logits; greedy: v
  std::vector<char> kept;        // truncation result (all valid ids when not truncated)
  int n_kept = 0;
  float best_score = 0.0f;       // l + g of the token (greedy: v)
  float second_score = 0.0f;     // the best score among the other kept ids
  float logprob = 0.0f;
  std::vector<int> top_ids;
  std::vector<float> top_logprobs;
};

float gumbel(uint64_t seed, uint64_t step, int id);
RowResult sample_row(const RowInput& in);

}  // namespace sampling_ref
}  // namespace ts
