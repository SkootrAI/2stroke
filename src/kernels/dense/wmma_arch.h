// WMMA support for the dense kernels: architecture selection and operand vector types.
// Include only from .hip files in this directory, after backend/device_compat.h.
//
// WMMA operand layouts (AMD RDNA3 / RDNA4 ISA guides; checked on both GPUs with a probe kernel),
// for v_wmma_f32_16x16x16_{f16,bf16}: D (16 x 16, FP32) = A (16 x 16) * B (16 x 16) + C.
//   gfx11 (gfx1151): A and B are 16 values per lane. Lane l holds row (A) or column (B) l % 16
//     with all 16 K values; lanes 16..31 must hold the same data as lanes 0..15. The 8 results of
//     lane l are D[2 i + l / 16][l % 16], i = 0..7.
//   gfx12 (gfx1201): 8 values per lane. Lane l holds row / column l % 16 and K values
//     8 (l / 16) .. 8 (l / 16) + 7. The 8 results of lane l are D[8 (l / 16) + i][l % 16].
// Note: gfx1151's WMMA does not round like an IEEE FP32 sum: sums of products of small integers
// can come back off by about one ulp of the result. Tests allow FP32 rounding of every partial
// sum, as for any accumulation order, which covers it.
#pragma once

#include <cstdint>

#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__gfx1200__) || defined(__gfx1201__)
#define TS_WMMA_GFX12 1
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
#define TS_WMMA_GFX11 1
#else
#error "dense WMMA kernels are implemented for gfx11 and gfx12 only"
#endif
#endif

namespace ts {
namespace kernels {
namespace dense {
namespace wmma {

typedef _Float16 half2_t __attribute__((ext_vector_type(2)));
typedef _Float16 half8_t __attribute__((ext_vector_type(8)));
typedef _Float16 half16_t __attribute__((ext_vector_type(16)));
typedef short short8_t __attribute__((ext_vector_type(8)));
typedef short short16_t __attribute__((ext_vector_type(16)));
typedef float float8_t __attribute__((ext_vector_type(8)));
typedef uint32_t u32x2_t __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4_t __attribute__((ext_vector_type(4)));
typedef uint32_t u32x8_t __attribute__((ext_vector_type(8)));

// Kernels use these clang vector types rather than HIP's uint2 / uint4: the HIP types are
// structs with unions, which stop the compiler from keeping arrays of them in registers
// (they ended up in scratch memory, at a 2x cost in the prefill GEMM).

// The 4 int8 of `word` as FP16 integers (two packed half2, exact). With u = q + 128 (q ^ 0x80) in
// the low mantissa bits, the half 0x6400 | u is 1024 + u, so subtracting 1152 gives q.
__device__ __forceinline__ u32x2_t int8x4_to_f16(uint32_t word) {
  const uint32_t u = word ^ 0x80808080u;
  const uint32_t lo = (u & 0xffu) | ((u & 0xff00u) << 8) | 0x64006400u;
  const uint32_t hi = ((u >> 16) & 0xffu) | ((u >> 8) & 0xff0000u) | 0x64006400u;
  const half2_t bias = {static_cast<_Float16>(1152.0f), static_cast<_Float16>(1152.0f)};
  const half2_t a = __builtin_bit_cast(half2_t, lo) - bias;
  const half2_t b = __builtin_bit_cast(half2_t, hi) - bias;
  return u32x2_t{__builtin_bit_cast(uint32_t, a), __builtin_bit_cast(uint32_t, b)};
}

// The 4 int8 of `word` as BF16 integers (exact: |q| <= 127 needs 7 significant bits). Via float:
// the top half of the float of a small integer is its exact bfloat16.
__device__ __forceinline__ u32x2_t int8x4_to_bf16(uint32_t word) {
  const uint32_t u = word ^ 0x80808080u;
  const uint32_t f0 = __float_as_uint(static_cast<float>(u & 0xffu) - 128.0f);
  const uint32_t f1 = __float_as_uint(static_cast<float>((u >> 8) & 0xffu) - 128.0f);
  const uint32_t f2 = __float_as_uint(static_cast<float>((u >> 16) & 0xffu) - 128.0f);
  const uint32_t f3 = __float_as_uint(static_cast<float>(u >> 24) - 128.0f);
  return u32x2_t{(f0 >> 16) | (f1 & 0xffff0000u), (f2 >> 16) | (f3 & 0xffff0000u)};
}

}  // namespace wmma
}  // namespace dense
}  // namespace kernels
}  // namespace ts
