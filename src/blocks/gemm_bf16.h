// Prefill GEMM: Y[m][n] = epilogue(sum_k X[m][k] W[n][k]) with BF16 X and W, in BF16 WMMA with FP32 accumulation
// (gfx12 and gfx11). One launch. The epilogue is nothing, a residual add, or SwiGLU with a second matrix, then one
// rounding to the output type. Rows >= m, columns >= n and everything past them are never read or written.
#pragma once

#include <cstdint>

#include "backend/backend.h"
#include "core/status.h"
#include "kernels/dense/dense.h"

namespace ts {
namespace blocks {

constexpr int kGemmInputStep = 64;  // k must be a multiple of it

struct GemmBf16Args {
  const uint16_t* w = nullptr;     // [n][k] BF16, 16-byte aligned
  const uint16_t* w_up = nullptr;  // SwiGLU: w is the gate, this the up matrix; Y = silu(gate) * up
  int n = 0;
  int k = 0;
  const uint16_t* x = nullptr;  // [m][ldx] BF16, 16-byte aligned rows
  int ldx = 0;                  // >= k, a multiple of 8
  int m = 0;
  void* y = nullptr;            // [m][ldy] of y_type; must not overlap x
  kernels::dense::DType y_type = kernels::dense::DType::kBF16;  // kBF16 or kF32
  int ldy = 0;
  const void* residual = nullptr;  // [m][ld_residual] of y_type (not with w_up); may be y
  int ld_residual = 0;
};

Status gemm_bf16(backend::Stream& stream, const GemmBf16Args& args);

}  // namespace blocks
}  // namespace ts
