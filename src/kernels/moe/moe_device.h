// Device helpers shared by the MoE kernels. Include only from .hip files in this directory, after
// backend/device_compat.h.
//
// Code -> FP16 conversion. Two codes of one 32-bit word become one FP16 pair with four bit operations:
//  - E2M1 (s e1 e0 m) placed at FP16 bits 15 and 11..9 is exactly E2M1 * 2^-14 (code 1 = 0.5 maps to the
//    FP16 subnormal 0x0200 = 2^-15; code 0 and 8 map to +-0).
//  - E4M3 (s eeee mmm) placed at FP16 bits 15 and 13..7 is exactly E4M3 * 2^-8 (E4M3 subnormals map to
//    FP16 subnormals; 0x7f / 0xff, the NaN codes, become finite values: they never occur in the weights).
// The pairs are (k, k + 4) within a group of 8 (NVFP4, nibbles i and i + 4 of a word) and (k, k + 2)
// within a group of 4 (MXFP8, bytes 0/2 and 1/3), hence the "pair order" of the FP16 inputs (moe.h).
#pragma once

#include <cstdint>

#include "blocks/inkling2/layout.h"

#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__gfx1200__) || defined(__gfx1201__)
#define TS_MOE_GFX12 1
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
#define TS_MOE_GFX11 1
#else
#error "MoE kernels are implemented for gfx11 and gfx12 only"
#endif
#endif

namespace ts {
namespace kernels {
namespace moe {
namespace dev {

typedef _Float16 half2_t __attribute__((ext_vector_type(2)));
typedef _Float16 half8_t __attribute__((ext_vector_type(8)));
typedef _Float16 half16_t __attribute__((ext_vector_type(16)));
typedef float float8_t __attribute__((ext_vector_type(8)));
typedef uint32_t u32x2_t __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4_t __attribute__((ext_vector_type(4)));
typedef uint32_t u32x8_t __attribute__((ext_vector_type(8)));

TS_DEVICE float bf16_to_float(uint32_t b16) { return __uint_as_float(b16 << 16); }
// Round to nearest even (NaN stays NaN), same as the host float_to_bf16_bits().
TS_DEVICE uint32_t float_to_bf16(float f) {
  uint32_t x = __float_as_uint(f);
  if ((x & 0x7fffffffu) > 0x7f800000u) return (x >> 16) | 0x40u;
  x += 0x7fffu + ((x >> 16) & 1u);
  return x >> 16;
}
TS_DEVICE float bf16_round(float f) { return __uint_as_float(float_to_bf16(f) << 16); }
TS_DEVICE uint32_t float_to_half(float f) { return __half_as_ushort(__float2half(f)); }
TS_DEVICE float half_to_float(uint32_t h) { return __half2float(__ushort_as_half(static_cast<unsigned short>(h))); }

// NVFP4: FP16 pair j (0..3) of word q = codes of k = j and k = j + 4 (nibbles j, j + 4).
TS_DEVICE uint32_t e2m1_pair(uint32_t q, int j) {
  const uint32_t s = q >> (4 * j);
  return ((s << 9) & 0x0e000e00u) | ((s << 12) & 0x80008000u);
}
// MXFP8: pair 0 = bytes 0 and 2, pair 1 = bytes 1 and 3.
TS_DEVICE uint32_t e4m3_pair0(uint32_t q) { return ((q << 7) & 0x3f803f80u) | ((q << 8) & 0x80008000u); }
TS_DEVICE uint32_t e4m3_pair1(uint32_t q) { return ((q >> 1) & 0x3f803f80u) | (q & 0x80008000u); }
// One E4M3 byte (the low 8 bits of b) as a float times 2^-8 (block scales; always >= 0 in the weights).
TS_DEVICE float e4m3_scaled(uint32_t b) {
  const uint32_t h = ((b & 0x7fu) << 7) | ((b & 0x80u) << 8);
  return half_to_float(h);
}
// UE8M0 byte as 2^(s - 127) (s = 0 gives 0 instead of 2^-127).
TS_DEVICE float ue8m0(uint32_t s) { return __uint_as_float((s & 0xffu) << 23); }

// a * b rounded to f32 on its own: the empty asm keeps the compiler from fusing it into a following add.
TS_DEVICE float mul_rn(float a, float b) {
  float p = a * b;
  asm volatile("" : "+v"(p));
  return p;
}

TS_DEVICE float dot2(uint32_t a, uint32_t b, float c) {
  return __builtin_amdgcn_fdot2(__builtin_bit_cast(half2_t, a), __builtin_bit_cast(half2_t, b), c, false);
}

// Position of element k inside its pair-order group.
template <model::ExpertFormat F>
TS_DEVICE int pair_pos(int k) {
  if (F == model::ExpertFormat::kNvfp4) return (k & ~7) + ((k & 7) < 4 ? 2 * (k & 3) : 2 * (k & 3) + 1);
  return (k & ~3) + ((k & 1) ? 2 : 0) + ((k & 2) ? 1 : 0);
}

// 8 consecutive bf16 (one uint4) -> 8 FP16 in pair order (NVFP4: one group of 8; MXFP8: two groups of 4).
template <model::ExpertFormat F>
TS_DEVICE u32x4_t bf16x8_to_pair_f16(u32x4_t v) {
  float f[8];
  for (int i = 0; i < 4; ++i) {
    f[2 * i] = __uint_as_float(v[i] << 16);
    f[2 * i + 1] = __uint_as_float(v[i] & 0xffff0000u);
  }
  uint32_t h[8];
  for (int i = 0; i < 8; ++i) h[pair_pos<F>(i)] = float_to_half(f[i]);
  return u32x4_t{h[0] | (h[1] << 16), h[2] | (h[3] << 16), h[4] | (h[5] << 16), h[6] | (h[7] << 16)};
}

TS_DEVICE float sigmoidf_(float v) { return 1.0f / (1.0f + __expf(-v)); }
TS_DEVICE float swiglu(float g, float u) {
  return (model::kGateCap * tanhf(g / model::kGateCap)) * (1.0f / (1.0f + expf(-g))) * (model::kUpCap * tanhf(u / model::kUpCap));
}

}  // namespace dev
}  // namespace moe
}  // namespace kernels
}  // namespace ts
