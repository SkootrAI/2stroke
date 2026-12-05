// bfloat16 bit conversions for the vision module (host and device). Round to nearest even; NaN stays
// a quiet NaN.
#pragma once

#include <cstdint>
#include <cstring>

#if defined(__HIP__) || defined(__HIPCC__) || defined(__CUDACC__)
#define TS_VIS_HD __host__ __device__ inline
#else
#define TS_VIS_HD inline
#endif

namespace ts {
namespace vision {

TS_VIS_HD uint32_t f32_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}
TS_VIS_HD float bits_f32(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
TS_VIS_HD uint16_t f32_to_bf16(float f) {
  const uint32_t u = f32_bits(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x40u);
  return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
TS_VIS_HD float bf16_to_f32(uint16_t b) { return bits_f32(static_cast<uint32_t>(b) << 16); }
TS_VIS_HD float round_bf16(float f) { return bf16_to_f32(f32_to_bf16(f)); }

}  // namespace vision
}  // namespace ts
