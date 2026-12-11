// Products with static-scale FP8 (E4M3FN) matrices: row-major [n][k] uint8_t codes with per-segment FP32 scale.
// Decode GEMV for up to kFp8GemvMax rows, WMMA GEMM (via gemm_bf16_device.h) for larger batches.
#pragma once

#include <cstdint>

#include "backend/backend.h"
#include "blocks/matrix.h"
#include "core/status.h"
#include "kernels/dense/dense.h"

namespace ts {
namespace blocks {

constexpr int kFp8GemvMax = 8;

struct Fp8Args {
  MatrixDesc w;                 // kFP8, row-major [n][k] uint8_t E4M3FN
  MatrixDesc w_up;              // SwiGLU with glu: w is gate, w_up is up; same shape
  bool glu = false;
  const uint16_t* x = nullptr;  // [tokens][ldx] BF16, 16-byte aligned rows
  int ldx = 0;                  // >= k, a multiple of 8
  int tokens = 0;
  void* y = nullptr;            // [tokens][ldy] of y_type
  kernels::dense::DType y_type = kernels::dense::DType::kBF16;
  int ldy = 0;
  const void* residual = nullptr;  // [tokens][ld_residual] of y_type (not with glu)
  int ld_residual = 0;
};

Status fp8_gemv(backend::Stream& stream, const Fp8Args& args);
Status fp8_gemm(backend::Stream& stream, const Fp8Args& args);
void fp8_warm_cublaslt();

}  // namespace blocks
}  // namespace ts
