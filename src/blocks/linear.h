// Matrix product over a MatrixDesc: y[t] = round(W x[t]) or round(residual[t] + W x[t]), FP32 accumulation, rounded
// once. One launch: up to kDecodeAutoTokens token rows use the decode kernel of kernels/dense (the weights are read once
// for all rows), more use the WMMA GEMM of gemm_bf16.h. Both compute the same sums in another order. NVFP4 matrices use the
// kernels of nvfp4.h, the decode kernel up to kNvfp4GemvMax rows.
//
// Only rows [0, tokens) and columns [0, n) of y are written. The launcher only queues work.
#pragma once

#include <cstdint>

#include "backend/backend.h"
#include "blocks/matrix.h"
#include "blocks/rows.h"
#include "core/status.h"
#include "kernels/dense/dense.h"

namespace ts {
namespace blocks {

enum class LinearPath : int {
  kAuto = 0,
  kGemv = 1,  // decode kernel, tokens <= kDecodeMaxTokens (NVFP4: kNvfp4GemvMax)
  kGemm = 2,
};

struct LinearArgs {
  MatrixDesc w;                 // k a multiple of 64
  const uint16_t* x = nullptr;  // [tokens][ldx] BF16, 16-byte aligned rows
  int ldx = 0;                  // >= k, a multiple of 8
  int tokens = 0;
  void* y = nullptr;            // [tokens][ldy] of y_type
  kernels::dense::DType y_type = kernels::dense::DType::kBF16;  // kBF16 or kF32
  int ldy = 0;                  // >= n
  const void* residual = nullptr;  // [tokens][ld_residual] of y_type, added before the rounding; may be y
  int ld_residual = 0;
  float sq_relu_clamp = 0.0f;      // >0: fuse clamped squared-ReLU (max(0, c*tanh(v/c))^2) into FP8 epilogue
  LinearPath path = LinearPath::kAuto;
#if defined(TWOSTROKE_HAVE_HIP)
  // Optional device workspace, disjoint from all operands and exclusively available on the launch stream.
  backend::Buffer* fp8_prefill_scratch = nullptr;
#endif
};

Status linear(backend::Stream& stream, const LinearArgs& args);

}  // namespace blocks
}  // namespace ts
