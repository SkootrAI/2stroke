// Scalar number formats for the CPU reference forward: bf16, FP8 E4M3, E2M1, UE8M0.
// Everything here follows the NVFP4 and MXFP8 definitions and the bf16 rounding rule
// (round to nearest even). Values are carried as float; "bf16-valued" floats are floats whose low
// 16 bits are zero.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace ts {
namespace ref {

inline float bits_to_float(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
inline uint32_t float_to_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

// bf16 bit pattern -> float (exact).
inline float bf16_to_float(uint16_t h) { return bits_to_float(static_cast<uint32_t>(h) << 16); }

// float -> bf16 bit pattern, round to nearest even. NaN stays a (quiet) NaN.
inline uint16_t float_to_bf16(float f) {
  uint32_t u = float_to_bits(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x40u);
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

// Round a float to the nearest bf16 value, returned as float.
inline float bf(float f) { return bf16_to_float(float_to_bf16(f)); }

// FP8 E4M3 (e4m3fn): 1 sign, 4 exponent bits (bias 7), 3 mantissa bits, no inf, 0x7f/0xff NaN.
inline float e4m3_to_float(uint8_t v) {
  const int s = v >> 7;
  const int e = (v >> 3) & 0xf;
  const int m = v & 7;
  float r;
  if (e == 0xf && m == 7) {
    r = NAN;
  } else if (e == 0) {
    r = std::ldexp(static_cast<float>(m), -9);  // subnormal: m/8 * 2^-6
  } else {
    r = std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7);
  }
  return s ? -r : r;
}

// E2M1 (4-bit) code -> value. Code 8 is -0, returned as 0.
inline float e2m1_to_float(uint8_t code) {
  static const float kTable[16] = {0.0f, 0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                                   0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  return kTable[code & 15];
}

// UE8M0 scale: 2^(s - 127). 0xff is NaN.
inline float ue8m0_to_float(uint8_t s) {
  if (s == 0xff) return NAN;
  return std::ldexp(1.0f, static_cast<int>(s) - 127);
}

}  // namespace ref
}  // namespace ts
