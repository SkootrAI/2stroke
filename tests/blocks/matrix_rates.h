// What the matrix steps of a device do a second, alone and with what NVFP4 weights need beside them.
#pragma once

#include "backend/backend.h"

namespace ts {
namespace blocks_test {

// A step is 16 x 16 x 16: 4,096 products.
enum Rate {
  kBf16 = 0,      // BF16 step with its accumulator: what the GEMM runs
  kFp16,          // FP16 step with its accumulator
  kFp8,           // E4M3 step with its accumulator (gfx12)
  kFp8Scale,      // E4M3 step from zero, then the 256 results times a scale and into FP32 sums: one term activations
  kFp8TwoScale,   // two E4M3 steps (the two exact halves of a BF16 activation), then the scale
  kInt8,          // INT8 step with its accumulator
  kInt8Scale,     // INT8 step from zero, converted, times a scale and into FP32 sums
  kInt8TwoScale,  // two INT8 steps, the second shifted, then as above
  kRates
};
inline const char* rate_name(int r) {
  const char* n[] = {"BF16, accumulated", "FP16, accumulated", "E4M3, accumulated", "E4M3 + scale", "2 x E4M3 + scale", "INT8, accumulated", "INT8 + scale", "2 x INT8 + scale"};
  return n[r];
}
bool rate_exists(const char* arch, int r);
// `blocks` groups of 8 waves, each `iters` times 16 tiles of 4,096 products (two-step kinds: 16 tiles, 32 steps).
Status matrix_rate(backend::Stream& stream, int rate, int blocks, int iters, uint32_t* sink);

}  // namespace blocks_test
}  // namespace ts
