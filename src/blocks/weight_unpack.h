// Single-source device unpackers, exact dot-product helpers, and epilogue primitives
// shared across HIP (gfx1201, gfx1151) and CUDA (sm_80+, sm_120).
// Pure header: all helpers are TS_DEVICE (__device__ __forceinline__) for zero VGPR overhead.
#pragma once

#include <cstdint>

#include "blocks/block_device.h"

namespace ts {
namespace blocks {
namespace unpack {

using half2_t = ts_half2_v;

// Exact FP16x2 dot-product accumulated in FP32.
// On gfx1151 the packed dot can perturb even an exactly representable sum, so keep
// both products in FP32 with an asm barrier preventing contraction to v_dot2acc_f32_f16.
// On CUDA, accumulate in FP32 via fmaf (never __hfma2) to preserve exact Q8_0 / FP8 precision.
TS_DEVICE float dot2_f32_f16(half2_t x, half2_t w, float acc) {
#if defined(__gfx1151__)
  float partial = fmaf(float(x[1]), float(w[1]), acc);
  __asm__("" : "+v"(partial));
  return fmaf(float(x[0]), float(w[0]), partial);
#elif defined(TS_DEVICE_CUDA)
  const float2 xf = __half22float2(ts_bit_cast<__half2>(x));
  const float2 wf = __half22float2(ts_bit_cast<__half2>(w));
  return fmaf(xf.y, wf.y, fmaf(xf.x, wf.x, acc));
#else
  return ts_fdot2(x, w, acc);
#endif
}

// Four E4M3FN bytes -> two half2_t scaled by 2^-8 (exact for all finite codes; caller multiplies by 256 once).
TS_DEVICE void e4m3x4_to_h2(uint32_t u, half2_t* h0, half2_t* h1) {
#if defined(__HIP_DEVICE_COMPILE__)
  const uint32_t p0 = __builtin_amdgcn_perm(0u, u, 0x0c010c00u);
  const uint32_t p1 = __builtin_amdgcn_perm(0u, u, 0x0c030c02u);
  const uint32_t lo = ((p0 & 0x007f007fu) << 7) | ((p0 & 0x00800080u) << 8);
  const uint32_t hi = ((p1 & 0x007f007fu) << 7) | ((p1 & 0x00800080u) << 8);
#else
  const uint32_t lo = ((u & 0x7fu) << 7) | ((u & 0x80u) << 8) | ((u & 0x7f00u) << 15) | ((u & 0x8000u) << 16);
  const uint32_t hi = ((u & 0x7f0000u) >> 9) | ((u & 0x800000u) >> 8) | ((u & 0x7f000000u) >> 1) | (u & 0x80000000u);
#endif
  *h0 = ts_bit_cast<half2_t>(lo);
  *h1 = ts_bit_cast<half2_t>(hi);
}

// Four signed int8 bytes -> two exact half2_t via branchless magic-bias trick.
// XOR 0x80808080 maps [-128, 127] -> [0, 255]; packing into 0x6400 | u_i produces exact FP16
// (1024 + u_i = 1152 + b); adding -1152.0 in packed FP16 (0xE480E480) yields exact [-128.0, 127.0].
TS_DEVICE void i8x4_to_h2(uint32_t w4, half2_t* h0, half2_t* h1) {
  const uint32_t u = w4 ^ 0x80808080u;
#if defined(TS_DEVICE_CUDA)
  const uint32_t p0 = __byte_perm(u, 0x00006400u, 0x5150u);
  const uint32_t p1 = __byte_perm(u, 0x00006400u, 0x5352u);
  const __half2 bias = ts_bit_cast<__half2>(0xE480E480u);
  *h0 = ts_bit_cast<half2_t>(__hadd2(ts_bit_cast<__half2>(p0), bias));
  *h1 = ts_bit_cast<half2_t>(__hadd2(ts_bit_cast<__half2>(p1), bias));
#else
  const uint32_t p0 = 0x64006400u | (u & 0x000000FFu) | ((u & 0x0000FF00u) << 8);
  const uint32_t p1 = 0x64006400u | ((u >> 16) & 0x000000FFu) | ((u & 0xFF000000u) >> 8);
  const half2_t bias = ts_bit_cast<half2_t>(0xE480E480u);
  *h0 = ts_bit_cast<half2_t>(p0) + bias;
  *h1 = ts_bit_cast<half2_t>(p1) + bias;
#endif
}

// Convert two packed BF16 values in uint32_t to half2_t.
TS_DEVICE half2_t bf16x2_to_h2(uint32_t u) {
#if defined(__HIP_DEVICE_COMPILE__)
  return ts_bit_cast<half2_t>(
      __builtin_amdgcn_cvt_pkrtz(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u)));
#else
  return half2_t{static_cast<ts_f16>(ts_float_to_half(__uint_as_float(u << 16))),
                 static_cast<ts_f16>(ts_float_to_half(__uint_as_float(u & 0xffff0000u)))};
#endif
}

// Hardware FP16 -> FP32 scalar conversion.
TS_DEVICE float f16_to_f32(uint16_t h) {
  return ts_half_to_float(ts_bit_cast<ts_half>(h));
}

// Per-32-element Q8_0 block FP16 scale lookup given a 16-element vector index.
TS_DEVICE float q8_scale_f32(const uint16_t* sc_row, int vec16_idx) {
  return f16_to_f32(sc_row[vec16_idx >> 1]);
}

// Pack two FP32 values to BF16x2 with round-to-nearest-even.
TS_DEVICE uint32_t pack_bf16x2_rne(float a, float b) {
#if defined(TS_DEVICE_CUDA) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
  return ts_bit_cast<uint32_t>(p);
#else
  uint32_t ua = __float_as_uint(a);
  uint32_t ub = __float_as_uint(b);
  ua += 0x7fffu + ((ua >> 16) & 1u);
  ub += 0x7fffu + ((ub >> 16) & 1u);
#if defined(__HIP_DEVICE_COMPILE__)
  return __builtin_amdgcn_perm(ub, ua, 0x07060302u);
#else
  return (ua >> 16) | (ub & 0xffff0000u);
#endif
#endif
}

// Clamped squared-ReLU epilogue: max(0, c * tanh(v / c))^2 when clamp > 0.
TS_DEVICE float apply_sq_relu_clamp(float val, float clamp) {
  if (clamp > 0.0f) {
    const float v = (val > 0.0f) ? (clamp * tanhf(val / clamp)) : 0.0f;
    return v * v;
  }
  return val;
}

}  // namespace unpack
}  // namespace blocks
}  // namespace ts
