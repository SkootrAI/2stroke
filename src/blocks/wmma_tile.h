// BF16 WMMA/MMA tiles of 16 x 16 x 16 with FP32 accumulation, for AMD gfx11/gfx12 and NVIDIA sm_80+.
// Include from .hip files only.
//
//   D (16 x 16, FP32) = A (16 x 16, BF16) * B (16 x 16, BF16) + C
//   gfx12: 8 values a lane. Lane l holds row (A) or column (B) l % 16, inner values 8 (l / 16) .. + 7.
//          Result D[8 (l / 16) + e][l % 16].
//   gfx11: 16 values a lane. Lane l holds row / column l % 16, all 16 inner values (lanes 16..31 repeat 0..15).
//          Result D[2 e + l / 16][l % 16].
//   CUDA sm_80+: two mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 instructions.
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
#error "CUDA BF16 MMA requires sm_80 or newer (Ampere, Ada, Hopper, Blackwell)"
#endif
#endif

namespace ts {
namespace blocks {
namespace tile {

using short8 = ts_short8;
using short16 = ts_short16;
using float8 = ts_float8;

#if defined(TS_TILE_GFX12)

using Operand = short8;
TS_DEVICE Operand load(const uint16_t* row, int lane) { return *reinterpret_cast<const short8*>(row + (lane >> 4) * 8); }
TS_DEVICE Operand load_a(const uint16_t* base, int stride, int lane) { return load(base + (lane & 15) * stride, lane); }
TS_DEVICE Operand load_b(const uint16_t* base, int stride, int lane) { return load(base + (lane & 15) * stride, lane); }
TS_DEVICE float8 mul_add(Operand a, Operand b, float8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c); }
TS_DEVICE int result_row(int lane, int e) { return 8 * (lane >> 4) + e; }
TS_DEVICE int result_col(int lane, int) { return lane & 15; }

#elif defined(TS_TILE_GFX11)

using Operand = short16;
TS_DEVICE Operand load(const uint16_t* row, int) {
  const short8 lo = *reinterpret_cast<const short8*>(row), hi = *reinterpret_cast<const short8*>(row + 8);
  return __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}
TS_DEVICE Operand load_a(const uint16_t* base, int stride, int lane) { return load(base + (lane & 15) * stride, lane); }
TS_DEVICE Operand load_b(const uint16_t* base, int stride, int lane) { return load(base + (lane & 15) * stride, lane); }
TS_DEVICE float8 mul_add(Operand a, Operand b, float8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c); }
TS_DEVICE int result_row(int lane, int e) { return 2 * e + (lane >> 4); }
TS_DEVICE int result_col(int lane, int) { return lane & 15; }

#elif defined(TS_TILE_CUDA_MMA)

struct Operand {
  uint32_t u[4];
};
TS_DEVICE Operand load_a(const uint16_t* base, int stride, int lane) {
  const int g = lane >> 2, t = lane & 3;
  Operand o;
  o.u[0] = *reinterpret_cast<const uint32_t*>(base + g * stride + 2 * t);
  o.u[1] = *reinterpret_cast<const uint32_t*>(base + (g + 8) * stride + 2 * t);
  o.u[2] = *reinterpret_cast<const uint32_t*>(base + g * stride + 2 * t + 8);
  o.u[3] = *reinterpret_cast<const uint32_t*>(base + (g + 8) * stride + 2 * t + 8);
  return o;
}
TS_DEVICE Operand load_b(const uint16_t* base, int stride, int lane) {
  const int g = lane >> 2, t = lane & 3;
  Operand o;
  o.u[0] = *reinterpret_cast<const uint32_t*>(base + g * stride + 2 * t);
  o.u[1] = *reinterpret_cast<const uint32_t*>(base + g * stride + 2 * t + 8);
  o.u[2] = *reinterpret_cast<const uint32_t*>(base + (g + 8) * stride + 2 * t);
  o.u[3] = *reinterpret_cast<const uint32_t*>(base + (g + 8) * stride + 2 * t + 8);
  return o;
}
TS_DEVICE Operand load_a_smem(const uint16_t* base, int stride, int lane) {
  const int row = lane & 15;
  const int col = (lane >> 4) * 8;
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(base + row * stride + col));
  Operand o;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(o.u[0]), "=r"(o.u[1]), "=r"(o.u[2]), "=r"(o.u[3])
               : "r"(addr));
  return o;
}
TS_DEVICE Operand load_b_smem(const uint16_t* base, int stride, int lane) {
  const int row = ((lane & 16) >> 1) | (lane & 7);
  const int col = lane & 8;
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(base + row * stride + col));
  Operand o;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(o.u[0]), "=r"(o.u[1]), "=r"(o.u[2]), "=r"(o.u[3])
               : "r"(addr));
  return o;
}
TS_DEVICE float8 mul_add(Operand a, Operand b, float8 c) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a.u[0]), "r"(a.u[1]), "r"(a.u[2]), "r"(a.u[3]), "r"(b.u[0]), "r"(b.u[1]));
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
      : "r"(a.u[0]), "r"(a.u[1]), "r"(a.u[2]), "r"(a.u[3]), "r"(b.u[2]), "r"(b.u[3]));
  return c;
}
TS_DEVICE int result_row(int lane, int e) { return (lane >> 2) + ((e & 2) ? 8 : 0); }
TS_DEVICE int result_col(int lane, int e) { return ((e & 4) ? 8 : 0) + 2 * (lane & 3) + (e & 1); }

#else  // host pass only parses kernel bodies

using Operand = short8;
TS_DEVICE Operand load(const uint16_t*, int) { return Operand{}; }
TS_DEVICE Operand load_a(const uint16_t*, int, int) { return Operand{}; }
TS_DEVICE Operand load_b(const uint16_t*, int, int) { return Operand{}; }
TS_DEVICE float8 mul_add(Operand, Operand, float8 c) { return c; }
TS_DEVICE int result_row(int, int e) { return e; }
TS_DEVICE int result_col(int lane, int) { return lane & 15; }

#endif

#if !defined(TS_TILE_CUDA_MMA)
TS_DEVICE Operand load_a_smem(const uint16_t* base, int stride, int lane) { return load_a(base, stride, lane); }
TS_DEVICE Operand load_b_smem(const uint16_t* base, int stride, int lane) { return load_b(base, stride, lane); }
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
