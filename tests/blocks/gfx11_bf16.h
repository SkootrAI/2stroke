// What the BF16 matrix step of gfx11 makes of one product: x * w with x the only input that is not zero. Read from the records of
// gfx1151 (133,632 outputs of one-hot inputs, every one as this says) and held against them by test_nvfp4_gpu.cpp.
//
// The 16 inner values are taken as neighbours in pairs. Each product of the pair with a minus sign, a zero with a minus sign too, costs
// 2^(E - 24) of the pair's exponent E, and the sum is rounded to nearest, ties to even. So a product beside a zero that is the
// product of +0 and a negative weight is not exact: both negative, one FP32 step down; one negative and the value a power of
// two, down to the next number below it, which is half a step; else it is exact. Nothing a kernel does about its operands
// changes the sign of that zero, because it is the weight's. gfx12 is exact here.
#pragma once

#include <cmath>

namespace ts {
namespace blocks_test {

// The product x * w, whether it and its neighbour have a minus sign. E is the sum of the operands' exponents.
inline float gfx11_bf16_product(float x, float w, bool minus, bool neighbour_minus) {
  const float product = x * w;
  if (product == 0.0f) return product;
  const int e = std::ilogb(std::fabs(x)) + std::ilogb(std::fabs(w));
  const double cost = (static_cast<int>(minus) + static_cast<int>(neighbour_minus)) * std::ldexp(1.0, e - 24);
  return static_cast<float>(static_cast<double>(product) - cost);
}

}  // namespace blocks_test
}  // namespace ts
