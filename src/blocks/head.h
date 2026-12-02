// Head: the final RMSNorm of the token rows that want logits, then logits[b] = W h[b] in FP32. Two launches (norm,
// matrix). The matrix is the model's own head or the tied embedding; `w.n` may be fewer rows than are stored (only the
// rows that may be sampled). No softcap, no bias.
//
// A row without a wanted logit (row_logit < 0) gets logits of zero. Non-finite states set kErrNonFinite.
#pragma once

#include <cstdint>

#include "backend/backend.h"
#include "blocks/matrix.h"
#include "blocks/norm.h"
#include "core/status.h"

namespace ts {
namespace blocks {

struct HeadArgs {
  // Final norm: as NormArgs.
  const void* x = nullptr;  // [T][ldx] of x_type
  kernels::dense::DType x_type = kernels::dense::DType::kBF16;
  int ldx = 0;
  const uint16_t* gain = nullptr;
  float eps = 0.0f;
  float gain_bias = 0.0f;
  MatrixDesc w;             // [V_rows][width] BF16
  StepView step;            // B = rows, at most kDecodeMaxTokens; row_logit, row_seq
  SeqView seqs;
  uint16_t* scratch = nullptr;  // [B][ld_scratch] BF16: the normed rows
  int ld_scratch = 0;
  float* logits = nullptr;  // [B][ld_logits]
  int ld_logits = 0;        // >= w.n
};

Status head(backend::Stream& stream, const HeadArgs& args);

}  // namespace blocks
}  // namespace ts
