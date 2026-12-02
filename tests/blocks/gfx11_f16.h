// The FP16 matrix step of gfx11 (16 products a result, FP32 sums), bit for bit: read from the records of gfx1151 (1,572,864 results
// of test_wmma_probe.h, every one as this says) and held against a device by test_wmma_probe.cpp.
//
// The 16 inner values are taken in order as 8 pairs of neighbours; a pair is one operation acc + p0 + p1 on magnitudes:
//   - the unit is u = 2^(M - 24), M the larger of E - the largest sum of the operands' exponents of a product of the pair that is not
//     zero (an FP16 subnormal counts as 2^-14) - and the accumulator's exponent less 2;
//   - |acc|, |p0| and |p1| are cut to multiples of u; a product whose sign is not the accumulator's (an accumulator of zero is
//     positive; a zero product has the sign of its factors) costs one u more;
//   - the sum is rounded to nearest, ties to even; a sum of zero is positive. A pair of two zero products does nothing.
#pragma once

#include <algorithm>
#include <cmath>

namespace ts {
namespace blocks_test {

inline float gfx11_f16_step(float acc, const float* a, const float* b) {
  const auto exponent = [](float x) { return std::max(std::ilogb(x), -14); };
  for (int j = 0; j < 16; j += 2) {
    int e = -200;
    bool finite = std::isfinite(acc);
    for (int i = j; i < j + 2; ++i) {
      finite = finite && std::isfinite(a[i]) && std::isfinite(b[i]);
      if (a[i] != 0.0f && b[i] != 0.0f) e = std::max(e, exponent(a[i]) + exponent(b[i]));
    }
    if (!finite) {  // infinities and NaN: as any sum
      acc = acc + a[j] * b[j] + a[j + 1] * b[j + 1];
      continue;
    }
    if (e == -200) continue;
    const bool minus = std::signbit(acc);
    if (acc != 0.0f) e = std::max(e, std::ilogb(acc) - 2);
    const double up = std::ldexp(1.0, 24 - e), u = std::ldexp(1.0, e - 24);
    double n = std::floor(std::fabs(static_cast<double>(acc)) * up);  // in units of u: exact in FP64
    for (int i = j; i < j + 2; ++i) {
      const double p = std::floor(std::fabs(static_cast<double>(a[i]) * b[i]) * up);
      n += (std::signbit(a[i]) != std::signbit(b[i])) != minus ? -p - 1 : p;
    }
    acc = n == 0.0 ? 0.0f : static_cast<float>((minus ? -n : n) * u);
  }
  return acc;
}

}  // namespace blocks_test
}  // namespace ts
