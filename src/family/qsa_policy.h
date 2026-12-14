#pragma once

namespace ts {
namespace family {

// Up to three committed keys in the partial block plus the entire verify step
// (StepCore allows eight drafts and one input). Rejected positions are overwritten
// on replay before their completed block can participate in a sparse prefill.
constexpr int kQsaContinuousRing = 16;

inline bool qsa_continuous_enabled(const char* value) {
  return value && value[0] == '1' && !value[1];
}

inline bool qsa_can_rollback(int drafts) {
  return drafts >= 0 && drafts <= kQsaContinuousRing - 4;
}

// The selectors run only above their budget. Index verification and batched
// rows even though their attention remains dense.
inline int qsa_selection_budget(int budget, int max_context, int rows, bool verify) {
  return verify || rows != 1 ? max_context : budget;
}

}  // namespace family
}  // namespace ts
