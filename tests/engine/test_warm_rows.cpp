// engine::warm_row_counts: the row counts the engine warms before serving. Every max-seqs value ends the
// list, odd ones included (3, 5 and 7 once made the warm-up loop run forever, so the server never started).
#include <vector>

#include "core/test.h"
#include "engine/warm_rows.h"

using ts::engine::warm_row_counts;

TEST(warm_rows_examples) {
  CHECK(warm_row_counts(0).empty());
  CHECK(warm_row_counts(-4).empty());
  CHECK(warm_row_counts(1) == std::vector<int>({1}));
  CHECK(warm_row_counts(2) == std::vector<int>({1, 2}));
  CHECK(warm_row_counts(3) == std::vector<int>({1, 2, 3}));
  CHECK(warm_row_counts(5) == std::vector<int>({1, 2, 4, 5}));
  CHECK(warm_row_counts(6) == std::vector<int>({1, 2, 4, 6}));
  CHECK(warm_row_counts(7) == std::vector<int>({1, 2, 4, 7}));
  CHECK(warm_row_counts(8) == std::vector<int>({1, 2, 4, 8}));
  CHECK(warm_row_counts(12) == std::vector<int>({1, 2, 4, 8, 12}));
  CHECK(warm_row_counts(16) == std::vector<int>({1, 2, 4, 8, 16}));
}

TEST(warm_rows_every_size) {
  for (int n = 1; n <= 256; ++n) {
    const std::vector<int> r = warm_row_counts(n);
    REQUIRE(!r.empty());
    CHECK_EQ(r.front(), 1);
    CHECK_EQ(r.back(), n);
    for (size_t i = 1; i < r.size(); ++i) {
      CHECK_LT(r[i - 1], r[i]);
      if (i + 1 < r.size()) CHECK_EQ(r[i], 2 * r[i - 1]);
    }
  }
}
