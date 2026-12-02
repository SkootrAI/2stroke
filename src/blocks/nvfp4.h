// Products with NVFP4 matrices (T16, blocks/matrix.h): the decode kernel for up to kNvfp4GemvMax token rows, and the
// WMMA GEMM for more. One launch each. Weights only: activations are BF16, sums are FP32, S multiplies the finished sum,
// one rounding to the output type. linear() and swiglu() call these.
//
// The GEMM feeds the WMMA with BF16(e * s), which is exact, so there is no range limit on x and no shift.
#pragma once

#include <cstdint>
#include <cstring>

#include "backend/backend.h"
#include "blocks/matrix.h"
#include "core/status.h"
#include "kernels/dense/dense.h"

namespace ts {
namespace blocks {

constexpr int kNvfp4GemvMax = 4;

// Automatic decode-vs-GEMM cutoff for NVFP4: gfx1201 (RDNA 4) wins with WMMA GEMM from 3+ tokens,
// while gfx1151 (Strix Halo) wins with turned/split GEMV up to 4 tokens.
inline int nvfp4_auto_gemv_max(const char* arch) {
  return !std::strcmp(arch, "gfx1201") ? 2 : kNvfp4GemvMax;
}

struct Nvfp4Args {
  MatrixDesc w;                 // kNVFP4, stacked segments
  MatrixDesc w_up;              // SwiGLU with glu: w is the gate; same shape
  bool glu = false;
  const uint16_t* x = nullptr;  // [tokens][ldx] BF16, 16-byte aligned rows
  int ldx = 0;                  // >= k, a multiple of 8
  int tokens = 0;
  void* y = nullptr;            // [tokens][ldy] of y_type
  kernels::dense::DType y_type = kernels::dense::DType::kBF16;  // kBF16 or kF32
  int ldy = 0;
  const void* residual = nullptr;  // [tokens][ld_residual] of y_type (not with glu); may be y
  int ld_residual = 0;
};

// The K split (its log2) a device uses for a matrix of k inputs, or -1: the planner splits only to have enough waves. A
// function of the width alone; nvfp4_turned() in nvfp4_device.h says why.
inline int nvfp4_split(const char* arch, int k) { return !std::strcmp(arch, "gfx1151") && k >= 1024 ? 2 : -1; }
// The decode kernel compiled for exactly this call (nvfp4_gemv_copies.hip). nvfp4_gemv() takes it on the devices of nvfp4_split().
bool has_nvfp4_gemv_copy(const Nvfp4Args& args);
Status nvfp4_gemv_copy(backend::Stream& stream, const Nvfp4Args& args);
// tokens <= kNvfp4GemvMax.
Status nvfp4_gemv(backend::Stream& stream, const Nvfp4Args& args);
Status nvfp4_gemm(backend::Stream& stream, const Nvfp4Args& args);

}  // namespace blocks
}  // namespace ts
