// Reads of a matrix as the decode kernel does them, and in other orders, without its arithmetic: to find what limits a memory.
#pragma once

#include <cstddef>
#include <cstdint>

#include "backend/backend.h"

namespace ts {
namespace blocks_test {

// A wave reads 8 rows of `row_bytes` (64 KB at 8 KB a row), 2 KB an iteration, every lane four loads of 16 bytes.
enum ReadPattern {
  kRows = 0,      // as the decode kernel: 256 bytes of each of the 8 rows an iteration, all waves from the start of their rows
  kRowsTurned,    // the same, every wave starting at another iteration and going round
  kRun,           // the wave's bytes as one run, 2 KB an iteration
  kRunTurned,     // the same, started elsewhere
  kRowPairs,      // 1 KB of each of two rows an iteration, the 8 rows in four pairs one after the other
  kReadPatterns
};
inline const char* read_pattern_name(int p) {
  const char* n[] = {"rows", "rows, started apart", "one run", "one run, started apart", "two rows at a time"};
  return n[p];
}
// pad_kb: local memory a group of 8 waves takes for nothing (0, 16, 32 or 60), which limits the waves in flight.
Status read_matrix(backend::Stream& stream, const void* w, int rows, int row_bytes, uint32_t* sink, ReadPattern p, int pad_kb);

}  // namespace blocks_test
}  // namespace ts
