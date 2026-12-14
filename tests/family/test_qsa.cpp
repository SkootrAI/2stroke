#include "core/test.h"
#include "family/qsa_policy.h"

using namespace ts::family;

TEST(qsa_continuous_requires_opt_in) {
  CHECK(!qsa_continuous_enabled(nullptr));
  for (auto value : {"", "0", "false", "yes", "11", "1 "}) CHECK(!qsa_continuous_enabled(value));
  CHECK(qsa_continuous_enabled("1"));
}

TEST(qsa_continuous_selects_only_single_row_prefill) {
  CHECK_EQ(qsa_selection_budget(2048, 8192, 1, false), 2048);
  CHECK_EQ(qsa_selection_budget(2048, 8192, 1, true), 8192);
  CHECK_EQ(qsa_selection_budget(2048, 8192, 2, false), 8192);
  CHECK_EQ(qsa_selection_budget(2048, 8192, 2, true), 8192);
}

TEST(qsa_continuous_ring_retains_committed_partial_block) {
  CHECK(!qsa_can_rollback(-1));
  CHECK(qsa_can_rollback(8));
  CHECK(!qsa_can_rollback(kQsaContinuousRing - 3));
  for (int drafts = 1; qsa_can_rollback(drafts); ++drafts) {
    for (int past = 2048; past < 2048 + kQsaContinuousRing; ++past) {
      int ring[kQsaContinuousRing] = {};
      for (int pos = past & ~3; pos < past + 1 + drafts; ++pos)
        ring[pos & (kQsaContinuousRing - 1)] = pos;
      // Include complete rollback and all accepted drafts, across every block alignment.
      for (int committed = 0; committed <= drafts + 1; ++committed) {
        const int next = past + committed;
        for (int pos = next & ~3; pos < next; ++pos)
          CHECK_EQ(ring[pos & (kQsaContinuousRing - 1)], pos);
      }
    }
  }
}
