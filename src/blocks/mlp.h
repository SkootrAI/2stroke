// SwiGLU: y[t] = silu(W_gate h[t]) * (W_up h[t]), from FP32 sums, rounded once. One launch on both paths: the decode
// kernel walks the rows of both matrices together; the GEMM computes 64 gate and 64 up columns in one tile and
// multiplies them in its epilogue, so prefill needs no scratch memory for gate and up. The down projection is linear().
#pragma once

#include "backend/backend.h"
#include "blocks/linear.h"
#include "core/status.h"

namespace ts {
namespace blocks {

struct SwigluArgs {
  MatrixDesc gate;              // k a multiple of 64
  MatrixDesc up;                // same format and shape
  const uint16_t* h = nullptr;  // [tokens][ldh] BF16, 16-byte aligned rows
  int ldh = 0;
  int tokens = 0;
  uint16_t* y = nullptr;        // [tokens][ldy] BF16
  int ldy = 0;                  // >= gate.n
  LinearPath path = LinearPath::kAuto;
  // Optional hint: immediately-following down_proj (allows skipping BF16 y write and prefetch-detiling down weights).
  const MatrixDesc* next_down = nullptr;
};

Status swiglu(backend::Stream& stream, const SwigluArgs& args);

}  // namespace blocks
}  // namespace ts
