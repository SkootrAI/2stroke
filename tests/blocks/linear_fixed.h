// The blocks compiled for exact sizes: the same kernel source with constants, for the 2 % gate and
// its tests. Every function refuses a call that is not its size.
#pragma once

#include "blocks/embed.h"
#include "blocks/gemm_bf16.h"
#include "blocks/norm.h"
#include "blocks/nvfp4.h"
#include "blocks/nvfp4_table.h"
#include "kernels/dense/dense.h"

namespace ts {
namespace blocks_fixed {

// Widths 4,096 and 5,120, BF16 residual, ld = width.
Status embed(backend::Stream& s, const blocks::EmbedArgs& a);
Status rmsnorm(backend::Stream& s, const blocks::NormArgs& a);

// (n, k): 6144 x 4096, 4096 x 4096 (residual), 4096 x 12288 (residual), 12288 x 4096 (GLU), 8192 x 5120,
// 5120 x 17408 (residual), 17408 x 5120 (GLU); m = 2,048 or 16, BF16 output, ld = the width; and the head
// 151669 x 4096 at m = 16 in FP32.
Status gemm(backend::Stream& s, const blocks::GemmBf16Args& a);

// The same shapes plus the head 151669 x 4096 (FP32 output), at batch 1 and 4.
Status gemv(backend::Stream& s, const kernels::dense::GemvArgs& a);

// NVFP4, (n, k): 6144 x 4096, 4096 x 4096 (residual), 12288 x 4096 (GLU), 4096 x 12288 (residual); BF16 output, ld = the width.
bool nvfp4_fits(const blocks::Nvfp4Args& a);
// variant: for the SwiGLU shape with one row, the ways to build it with constants (nvfp4_variant_name()); else ignored.
Status nvfp4_gemv(backend::Stream& s, const blocks::Nvfp4Args& a, int variant = 0);
int nvfp4_variants();
const char* nvfp4_variant_name(int variant);
Status nvfp4_gemm(backend::Stream& s, const blocks::Nvfp4Args& a);
// The expansion by table at the same shapes, more than 16 rows; nvfp4_gemm() goes there where the engine expands by table.
Status nvfp4_gemm_table(backend::Stream& s, const blocks::Nvfp4Args& a);

// NVFP4 decode with run-time sizes, any shape, built for this many waves a SIMD (nvfp4_waves.hip), K split by 2^split (-1: as the
// engine splits; another split sums in another order).
// NVFP4 decode with the engine's waves, K split by 2^split (-1: as the engine), each wave's run from its start or turned.
bool nvfp4_engine_turned(backend::Stream& s);
Status nvfp4_gemv_cut(backend::Stream& s, const blocks::Nvfp4Args& a, bool turned, int split);
constexpr int kNvfp4Waves[] = {4, 5, 6, 7, 8, 9, 10, 12};
Status nvfp4_gemv_waves(backend::Stream& s, const blocks::Nvfp4Args& a, int waves, int split = -1);

// The tile variants of the GEMM, run-time sizes: 0 128 x 128, step 32, two buffers; 1 the prefill tile; 2 the batch
// tile (m <= 16); 3 and 4 the batch tile with step 64 and one or two buffers. m_first: -1 automatic, 0, 1.
Status gemm_variant(backend::Stream& s, const blocks::GemmBf16Args& a, int variant, int m_first);

}  // namespace blocks_fixed
}  // namespace ts
