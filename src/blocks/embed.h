// Token embedding: x[t][:] = table[input_ids[t]][:] for the token rows of a step, or a row of a table the host gives (image features).
// One launch. A table in BF16 reaches a BF16 residual bit for bit and an FP32 residual exactly.
//
// An id outside the table sets kErrBadToken for the row's slot and gives a row of zeros. Rows that are not live are not
// written. The launcher only queues work.
#pragma once

#include <cstdint>

#include "backend/backend.h"
#include "blocks/step.h"
#include "core/status.h"
#include "kernels/dense/dense.h"

namespace ts {
namespace blocks {

struct EmbedArgs {
  const uint16_t* table = nullptr;  // [table_rows][width] BF16, or GGML Q8_0 U8 [table_rows][width/32][34] when table_q8_0
  int table_rows = 0;
  int width = 0;                    // a multiple of 8 (multiple of 32 when table_q8_0)
  bool table_q8_0 = false;
  StepView step;                    // tokens, input_ids, tok_row, row_seq
  SeqView seqs;
  // With step.embed_row: rows with embed_row[t] >= 0 take that row of embed_table instead.
  const void* embed_table = nullptr;   // [embed_rows][embed_ld] of x_type, 16-byte aligned rows
  int embed_rows = 0;
  int embed_ld = 0;
  void* x = nullptr;                   // [T][ldx] of x_type
  kernels::dense::DType x_type = kernels::dense::DType::kBF16;  // kBF16 or kF32
  int ldx = 0;                         // >= width, a multiple of 8
};

Status embed(backend::Stream& stream, const EmbedArgs& args);

}  // namespace blocks
}  // namespace ts
