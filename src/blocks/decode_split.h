// How the BF16 decode kernel (kernels/dense, gemv) cuts a matrix: the lanes that share a row and the waves that share its inputs.
// The kernel is one and the same; this is only the configuration of a launch.
//
// On gfx1151 the order of the reads decides the speed: in the kernel's own cut every wave reads eight rows side by side, all from
// their first input, and the memory gives 70 to 170 GB/s; with the inputs cut among eight waves, and 32 lanes a row (16 for the narrow
// widths where 32 would leave most of them without work), it gives 180 to 220 (measured: tests/blocks/bench_linear.cpp, mode
// "splits", one and four rows, 1,024 to 12,288 inputs). Elsewhere, and for other widths, the kernel chooses.
//
// The cut is a function of the weights' width alone. It does not depend on the rows of a step, so a row's numbers do not
// depend on which rows share its step.
//
// The sums are in another order, so their last bits differ from the other cut's. With L lanes a lane adds k / 8L products one after the
// other, log2 L steps join the lanes and 7 the waves: no term meets more than k / 8L + log2 L + 7 roundings (28 at 4,096 inputs and 32
// lanes, 19 at 1,024 and 16), where 16 lanes and one wave meet k / 16 + 4 (260). Products of two BF16 numbers are exact in FP32.
// The worst-case error, that many times 2^-24 of the sum of |products|, is smaller at every width used here.
#pragma once

#include <cstring>

#include "kernels/dense/dense.h"

namespace ts {
namespace blocks {

inline kernels::dense::GemvConfig decode_split(const char* arch, const kernels::dense::GemvArgs& a) {
  using kernels::dense::DType;
  kernels::dense::GemvConfig c;
  const bool bf16 = a.w.type == kernels::dense::WeightType::kBF16 && a.x_type == DType::kBF16;
  if (!bf16 || std::strcmp(arch, "gfx1151") != 0) return c;
  const int k = a.w.k;
  if (k >= 2048 && k % 2048 == 0) {
    c.lanes_per_row = 32;
    c.ksplit = 8;
  } else if (k == 1024 || k == 3072) {
    c.lanes_per_row = 16;
    c.ksplit = 8;
  }
  return c;
}

}  // namespace blocks
}  // namespace ts
