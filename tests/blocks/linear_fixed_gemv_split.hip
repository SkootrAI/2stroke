// The decode kernel with constant sizes, the cuts of src/blocks/decode_split.h.
#include "linear_fixed_gemv.h"

namespace ts {
namespace blocks_fixed {

Status gemv_split(backend::Stream& s, const ScalarPlan& pl, bool* found) {
  *found = true;
#define TS_FIXED_GEMV(N, K, GLU, RES, F32, NB, LPR)                     \
  if (Fixed<N, K, GLU, RES, F32, NB, LPR, 8>::fits(pl.p, pl.bt))     \
    return launch_scalar_typed<WeightType::kBF16, DType::kBF16, NB, Fixed<N, K, GLU, RES, F32, NB, LPR, 8>>(s, pl.p, {}, pl.blocks);
  TS_FIXED_GEMV(6144, 4096, false, false, false, 1, 32)
  TS_FIXED_GEMV(6144, 4096, false, false, false, 4, 32)
  TS_FIXED_GEMV(4096, 4096, false, true, false, 1, 32)
  TS_FIXED_GEMV(4096, 4096, false, true, false, 4, 32)
  TS_FIXED_GEMV(4096, 12288, false, true, false, 1, 32)
  TS_FIXED_GEMV(4096, 12288, false, true, false, 4, 32)
  TS_FIXED_GEMV(12288, 4096, true, false, false, 1, 32)
  TS_FIXED_GEMV(12288, 4096, true, false, false, 4, 32)
  TS_FIXED_GEMV(151669, 4096, false, false, true, 1, 32)
  TS_FIXED_GEMV(151669, 4096, false, false, true, 4, 32)
  TS_FIXED_GEMV(4096, 1024, false, false, false, 1, 16)
  TS_FIXED_GEMV(4096, 1024, false, false, false, 4, 16)
  TS_FIXED_GEMV(1024, 2048, false, true, false, 1, 32)
  TS_FIXED_GEMV(1024, 2048, false, true, false, 4, 32)
  TS_FIXED_GEMV(3072, 1024, true, false, false, 1, 16)
  TS_FIXED_GEMV(3072, 1024, true, false, false, 4, 16)
  TS_FIXED_GEMV(1024, 3072, false, true, false, 1, 16)
  TS_FIXED_GEMV(1024, 3072, false, true, false, 4, 16)
  TS_FIXED_GEMV(151669, 1024, false, false, true, 1, 16)
  TS_FIXED_GEMV(151669, 1024, false, false, true, 4, 16)
#undef TS_FIXED_GEMV
  *found = false;
  return Status::ok();
}

}  // namespace blocks_fixed
}  // namespace ts
