// Internal interface between the GEMV launcher (gemv.hip) and the WMMA GEMV (gemv_wmma.hip).
#pragma once

#include <cstdint>

#include "backend/backend.h"
#include "kernels/dense/dense_format.h"

namespace ts {
namespace kernels {
namespace dense {

struct WmmaGemvParams {
  const uint8_t* w;
  const uint8_t* w_up;
  const float* s;
  const float* s_up;
  int n;
  int k;
  int ngroups;
  int gshift;  // element index k >> gshift = group index (30 = per row)
  const void* x;
  const void* x1;  // rows >= seg1 read x1, rows >= seg2 read x2 (GemvArgs::x_seg); INT_MAX: unused
  const void* x2;
  int seg1;
  int seg2;
  int ldx;
  int nb;
  void* y;
  DType y_type;
  int ldy;
  Epilogue ep;
  int ks_shift;
  int glu;
};

// Launches the WMMA GEMV with `tiles` (1 or 2; 2 for GLU) 16-row tiles per warp, `kblock` (64 or
// 128) K elements per step, and `blocks` blocks of 256 threads (8 warps = 8 >> ks_shift row groups
// of `tiles` tiles each).
Status launch_gemv_wmma(backend::Stream& stream, const WmmaGemvParams& p, DType x_type, int tiles, int kblock,
                        int blocks);

}  // namespace dense
}  // namespace kernels
}  // namespace ts
