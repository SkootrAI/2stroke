// RMSNorm: h[t][i] = gain[i] * x[t][i] / sqrt(mean_j x[t][j]^2 + eps). FP32 math, output rounded once to BF16.
// One launch. A row whose sum of squares is not finite sets kErrNonFinite for its slot; its output is whatever the
// math gives. Rows that are not live are not written. The launcher only queues work.
#pragma once

#include <cstdint>

#include "backend/backend.h"
#include "blocks/step.h"
#include "core/status.h"
#include "kernels/dense/dense.h"

namespace ts {
namespace blocks {

constexpr int kMaxNormWidth = 8192;

struct NormArgs {
  const void* x = nullptr;  // [T][ldx] of x_type, 16-byte aligned rows (kF32: 32-byte)
  kernels::dense::DType x_type = kernels::dense::DType::kBF16;  // kBF16 or kF32
  int ldx = 0;                     // a multiple of 8, >= width rounded up to 8
  const uint16_t* gain = nullptr;  // [width] BF16, readable up to width rounded up to 8, 16-byte aligned
  int width = 0;                   // 1..kMaxNormWidth
  float eps = 0.0f;                // inside the root
  float gain_bias = 0.0f;          // added to gain[i] in FP32 (1.0f for zero-centered 1+w RMSNorm)
  StepView step;                   // T = tokens output rows; tok_row, row_seq
  SeqView seqs;
  uint16_t* h = nullptr;           // [T][ldh] BF16
  int ldh = 0;                     // as ldx
  // For the head: the step's batch rows are the output rows (step.rows of them), row b reads x row row_logit[b], and a
  // row with row_logit[b] < 0 gets zeros. The slot of row b is row_seq[b]; tok_row is not used.
  bool logit_rows = false;
};

Status rmsnorm(backend::Stream& stream, const NormArgs& args);

}  // namespace blocks
}  // namespace ts
