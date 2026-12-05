// Where a block reports errors: the per-slot words of model/device_error.h, found through the row
// arrays of the step (StepView and SeqView). Host header; the pointers are device memory.
#pragma once

#include <cstdint>
#include <cstring>

#include "blocks/step.h"

namespace ts {
namespace blocks {

struct RowErrors {
  const int32_t* tok_row = nullptr;  // [T] batch row of each token row, -1 = unused; null: every row is live, no errors
  const int32_t* row_seq = nullptr;  // [B] sequence slot, -1 = inactive (its token rows are not touched)
  uint32_t* error = nullptr;         // [max_seqs] sticky bits; null: errors are not recorded
  int max_seqs = 0;
};

// The token rows of a step. A step without tok_row: every row is live and no errors are recorded.
inline RowErrors token_rows(const StepView& step, const SeqView& seqs) {
  return RowErrors{step.tok_row, step.row_seq, seqs.error, seqs.max_seqs};
}

// The decode kernel takes up to this many token rows and reads the weights once for all of them.
constexpr int kDecodeMaxTokens = 16;
// It is the automatic choice up to this many on gfx1201; above it the GEMM's 16-row tile is as fast or faster.
// On gfx1151, the BF16 decode kernel uses an 8-way K-split for LPDDR5X read order and beats the 16-row WMMA tile
// through 8 rows (avoiding the 50% wasted tile and slowdown at batch 8).
constexpr int kDecodeAutoTokens = 4;
inline int decode_auto_tokens(const char* arch) {
  if (arch && (std::strcmp(arch, "gfx1151") == 0 || std::strncmp(arch, "sm_12", 5) == 0)) return 8;
  return kDecodeAutoTokens;
}

}  // namespace blocks
}  // namespace ts
