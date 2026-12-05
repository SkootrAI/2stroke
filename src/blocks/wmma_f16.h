// FP16 WMMA/MMA tiles of 16 x 16 x 16 with FP32 accumulation, for AMD gfx11/gfx12 and NVIDIA sm_80+.
// Include from .hip files only.
//
//   D (16 x 16, FP32) = A (16 x 16, FP16) * B (16 x 16, FP16) + C
//   gfx12: 8 values a lane. Lane l holds row (A) or column (B) l % 16, inner values 8 (l / 16) .. + 7.
//          Result D[8 (l / 16) + e][l % 16].
//   gfx11: 16 values a lane. Lane l holds row / column l % 16, all 16 inner values (lanes 16..31 repeat 0..15).
//          Result D[2 e + l / 16][l % 16].
//   CUDA sm_80+: two mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 instructions.
//          Result D[(l >> 2) + ((e & 2) ? 8 : 0)][((e & 4) ? 8 : 0) + 2 * (l & 3) + (e & 1)].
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
#elif defined(__CUDA_ARCH__)
#if __CUDA_ARCH__ >= 800
#define TS_TILE_CUDA_MMA 1
#else
#error "CUDA FP16 MMA requires sm_80 or newer (Ampere, Ada, Hopper, Blackwell)"
#endif
#endif

namespace ts {
namespace blocks {
namespace wmma16 {

using half8 = ts_half8;
using half16 = ts_half16;
using float8 = ts_float8;

#if defined(TS_TILE_GFX11)

constexpr int kInner = 16;  // inner values a lane holds
using Operand = half16;
TS_DEVICE int inner0(int) { return 0; }  // the lane's first inner value
TS_DEVICE float8 mul_add(Operand a, Operand b, float8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c); }
TS_DEVICE int result_row(int lane, int e) { return 2 * e + (lane >> 4); }
TS_DEVICE int result_col(int lane, int) { return lane & 15; }
TS_DEVICE Operand load(const ts_f16* row, int) {
  const half8 lo = *reinterpret_cast<const half8*>(row), hi = *reinterpret_cast<const half8*>(row + 8);
  return __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}
TS_DEVICE Operand load_a(const ts_f16* base, int stride, int lane) { return load(base + (lane & 15) * stride, lane); }
TS_DEVICE Operand load_b(const ts_f16* base, int stride, int lane) { return load(base + (lane & 15) * stride, lane); }

#elif defined(TS_TILE_CUDA_MMA)

constexpr int kInner = 8;
struct Operand {
  uint32_t u[4];
};
TS_DEVICE int inner0(int lane) { return (lane >> 4) * 8; }
TS_DEVICE Operand load_a(const ts_f16* base, int stride, int lane) {
  const int row = lane & 15;
  const int col = (lane >> 4) * 8;
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(base + row * stride + col));
  Operand o;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(o.u[0]), "=r"(o.u[1]), "=r"(o.u[2]), "=r"(o.u[3])
               : "r"(addr));
  return o;
}
TS_DEVICE Operand load_b(const ts_f16* base, int stride, int lane) {
  const int m = lane >> 3;  // 0: r0c0, 1: r0c8, 2: r8c0, 3: r8c8
  const int row = (m >> 1) * 8 + (lane & 7);
  const int col = (m & 1) * 8;
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(base + row * stride + col));
  Operand o;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(o.u[0]), "=r"(o.u[1]), "=r"(o.u[2]), "=r"(o.u[3])
               : "r"(addr));
  return o;
}
// Transposed load from V[k][d] (row = k in 0..15, col = d in 0..15, row stride `stride`).
TS_DEVICE Operand load_b_transposed(const ts_f16* base, int stride, int lane) {
  const int m = lane >> 3;  // 0: k0d0, 1: k8d0, 2: k0d8, 3: k8d8
  const int row = (m & 1) * 8 + (lane & 7);
  const int col = (m >> 1) * 8;
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(base + row * stride + col));
  Operand o;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(o.u[0]), "=r"(o.u[1]), "=r"(o.u[2]), "=r"(o.u[3])
               : "r"(addr));
  return o;
}
TS_DEVICE float8 mul_add(Operand a, Operand b, float8 c) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a.u[0]), "r"(a.u[1]), "r"(a.u[2]), "r"(a.u[3]), "r"(b.u[0]), "r"(b.u[1]));
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
      : "r"(a.u[0]), "r"(a.u[1]), "r"(a.u[2]), "r"(a.u[3]), "r"(b.u[2]), "r"(b.u[3]));
  return c;
}
TS_DEVICE int result_row(int lane, int e) { return (lane >> 2) + ((e & 2) ? 8 : 0); }
TS_DEVICE int result_col(int lane, int e) { return ((e & 4) ? 8 : 0) + 2 * (lane & 3) + (e & 1); }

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
TS_DEVICE int result_col(int lane, int) { return lane & 15; }
TS_DEVICE Operand load(const ts_f16* row, int lane) { return *reinterpret_cast<const half8*>(row + inner0(lane)); }
TS_DEVICE Operand load_a(const ts_f16* base, int stride, int lane) { return load(base + (lane & 15) * stride, lane); }
TS_DEVICE Operand load_b(const ts_f16* base, int stride, int lane) { return load(base + (lane & 15) * stride, lane); }

#endif

TS_DEVICE float8 zero8() { return float8{0, 0, 0, 0, 0, 0, 0, 0}; }

// Loads from LDS after this stay after it: the compiler would move the operands of every step up and then spill.
TS_DEVICE void use_before_next() {
#if defined(__HIP_DEVICE_COMPILE__)
  __asm__ volatile("" ::: "memory");
#endif
}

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
