// The row counts whose decode graphs ModelEngineRunner::warm_graphs captures before serving. Host code
// with no model or device types, so the host tests can check it.
#pragma once

#include <vector>

namespace ts {
namespace engine {

// The powers of two below rows_max, then rows_max itself: 8 gives 1 2 4 8, 6 gives 1 2 4 6, 3 gives 1 2 3.
// Empty when rows_max < 1.
inline std::vector<int> warm_row_counts(int rows_max) {
  std::vector<int> out;
  for (int rows = 1; rows < rows_max; rows *= 2) out.push_back(rows);
  if (rows_max >= 1) out.push_back(rows_max);
  return out;
}

}  // namespace engine
}  // namespace ts
