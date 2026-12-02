// FP16 WMMA tiles of 16 x 16 x 16 with FP32 accumulation, in the operand forms of gfx12 and gfx11 (AMD RDNA4 and RDNA3 ISA
// guides). Include from .hip files only.
//
//   D (16 x 16, FP32) = A (16 x 16, FP16) * B (16 x 16, FP16) + C
//   gfx12: 8 values a lane. Lane l holds row (A) or column (B) l % 16, inner values 8 (l / 16) .. + 7. The 8 results of
//          lane l are D[8 (l / 16) + e][l % 16].
//   gfx11: 16 values a lane. Lane l holds row / column l % 16, all 16 inner values (lanes 16..31 repeat lanes 0..15). The
//          8 results of lane l are D[2 e + l / 16][l % 16].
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
namespace wmma16 {

typedef _Float16 half8 __attribute__((ext_vector_type(8)));
typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef float float8 __attribute__((ext_vector_type(8)));

#if defined(TS_TILE_GFX11)

constexpr int kInner = 16;  // inner values a lane holds
using Operand = half16;
TS_DEVICE int inner0(int) { return 0; }  // the lane's first inner value
TS_DEVICE float8 mul_add(Operand a, Operand b, float8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c); }
TS_DEVICE int result_row(int lane, int e) { return 2 * e + (lane >> 4); }
// `row` points at inner value 0 of the tile step.
TS_DEVICE Operand load(const _Float16* row, int) {
  const half8 lo = *reinterpret_cast<const half8*>(row), hi = *reinterpret_cast<const half8*>(row + 8);
  return __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}

#else  // gfx12, and the host pass that only parses

constexpr int kInner = 8;
using Operand = half8;
TS_DEVICE int inner0(int lane) { return (lane >> 4) * 8; }
#if defined(TS_TILE_GFX12)
TS_DEVICE float8 mul_add(Operand a, Operand b, float8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c); }
#else
TS_DEVICE float8 mul_add(Operand, Operand, float8 c) { return c; }
#endif
TS_DEVICE int result_row(int lane, int e) { return 8 * (lane >> 4) + e; }
TS_DEVICE Operand load(const _Float16* row, int lane) { return *reinterpret_cast<const half8*>(row + inner0(lane)); }

#endif

TS_DEVICE float8 zero8() { return float8{0, 0, 0, 0, 0, 0, 0, 0}; }

// Loads from LDS after this stay after it: the compiler would move the operands of every step up and then spill.
TS_DEVICE void use_before_next() { __asm__ volatile("" ::: "memory"); }

// The value exists here: what it is made of is not kept for later.
template <class V>
TS_DEVICE void pin(V& v) {
#if defined(__HIP_DEVICE_COMPILE__)
  __asm__ volatile("" : "+v"(v));
#else
  (void)v;
#endif
}

}  // namespace wmma16
}  // namespace blocks
}  // namespace ts
