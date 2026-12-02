// BF16 WMMA tiles of 16 x 16 x 16 with FP32 accumulation, in the operand forms of gfx12 and gfx11 (AMD RDNA4 and RDNA3
// ISA guides; the layouts are checked by the tests of the dense kernels on both). Include from .hip files only.
//
//   D (16 x 16, FP32) = A (16 x 16, BF16) * B (16 x 16, BF16) + C
//   gfx12: 8 values a lane. Lane l holds row (A) or column (B) l % 16, inner values 8 (l / 16) .. + 7. The 8 results of
//          lane l are D[8 (l / 16) + e][l % 16].
//   gfx11: 16 values a lane. Lane l holds row / column l % 16, all 16 inner values (lanes 16..31 repeat lanes 0..15).
//          The 8 results of lane l are D[2 e + l / 16][l % 16].
#pragma once

#include <cstdint>

#include "backend/device_compat.h"

#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__gfx1200__) || defined(__gfx1201__)
#define TS_TILE_GFX12 1
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
#define TS_TILE_GFX11 1
#else
#error "the WMMA blocks exist for gfx11 and gfx12 only"
#endif
#endif

namespace ts {
namespace blocks {
namespace tile {

typedef short short8 __attribute__((ext_vector_type(8)));
typedef short short16 __attribute__((ext_vector_type(16)));
typedef float float8 __attribute__((ext_vector_type(8)));

#if defined(TS_TILE_GFX12)

using Operand = short8;
// `row` points at the first inner value of this tile step, for the row (A) or column (B) lane % 16.
TS_DEVICE Operand load(const uint16_t* row, int lane) { return *reinterpret_cast<const short8*>(row + (lane >> 4) * 8); }
TS_DEVICE float8 mul_add(Operand a, Operand b, float8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c); }
TS_DEVICE int result_row(int lane, int e) { return 8 * (lane >> 4) + e; }

#elif defined(TS_TILE_GFX11)

using Operand = short16;
TS_DEVICE Operand load(const uint16_t* row, int) {
  const short8 lo = *reinterpret_cast<const short8*>(row), hi = *reinterpret_cast<const short8*>(row + 8);
  return __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}
TS_DEVICE float8 mul_add(Operand a, Operand b, float8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c); }
TS_DEVICE int result_row(int lane, int e) { return 2 * e + (lane >> 4); }

#else  // the host pass only parses kernel bodies

using Operand = short8;
TS_DEVICE Operand load(const uint16_t*, int) { return Operand{}; }
TS_DEVICE float8 mul_add(Operand, Operand, float8 c) { return c; }
TS_DEVICE int result_row(int, int e) { return e; }

#endif

// Nothing that uses `v` moves across this point.
TS_DEVICE void pin(float8& v) {
#if defined(__HIP_DEVICE_COMPILE__)
  __asm__ volatile("" : "+v"(v));
#else
  (void)v;
#endif
}

}  // namespace tile
}  // namespace blocks
}  // namespace ts
