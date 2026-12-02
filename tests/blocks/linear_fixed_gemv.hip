// The decode kernel of kernels/dense with constant sizes, from the generated header (src/blocks/linear.cmake).
#include "linear_fixed_gemv.h"

#include "blocks/decode_copies.h"
#include "linear_fixed.h"

namespace ts {
namespace blocks_fixed {

Status gemv(backend::Stream& s, const GemvArgs& a) {
  ScalarPlan pl;
  TS_RETURN_IF_ERROR(plan_scalar(a, blocks::decode_config(s, a), &pl));
  const bool typed = a.w.type == WeightType::kBF16 && a.x_type == DType::kBF16;
#define TS_FIXED_GEMV(N, K, GLU, RES, F32, NB, LPR, KS)                                       \
  if (typed && Fixed<N, K, GLU, RES, F32, NB, LPR, KS>::fits(pl.p, pl.bt))                    \
    return launch_scalar_typed<WeightType::kBF16, DType::kBF16, NB, Fixed<N, K, GLU, RES, F32, NB, LPR, KS>>(s, pl.p, {}, pl.blocks);
  TS_FIXED_GEMV(6144, 4096, false, false, false, 1, 16, 1)
  TS_FIXED_GEMV(6144, 4096, false, false, false, 4, 16, 1)
  TS_FIXED_GEMV(4096, 4096, false, true, false, 1, 16, 1)
  TS_FIXED_GEMV(4096, 4096, false, true, false, 4, 16, 1)
  TS_FIXED_GEMV(4096, 12288, false, true, false, 1, 16, 1)
  TS_FIXED_GEMV(4096, 12288, false, true, false, 4, 16, 1)
  TS_FIXED_GEMV(12288, 4096, true, false, false, 1, 16, 1)
  TS_FIXED_GEMV(12288, 4096, true, false, false, 4, 16, 1)
  TS_FIXED_GEMV(8192, 5120, false, false, false, 1, 16, 1)
  TS_FIXED_GEMV(8192, 5120, false, false, false, 4, 16, 1)
  TS_FIXED_GEMV(5120, 17408, false, true, false, 1, 16, 1)
  TS_FIXED_GEMV(5120, 17408, false, true, false, 4, 16, 1)
  TS_FIXED_GEMV(17408, 5120, true, false, false, 1, 16, 1)
  TS_FIXED_GEMV(17408, 5120, true, false, false, 4, 16, 1)
  TS_FIXED_GEMV(151669, 4096, false, false, true, 1, 16, 1)
  TS_FIXED_GEMV(151669, 4096, false, false, true, 4, 16, 1)
#undef TS_FIXED_GEMV
  bool found = false;
  if (typed) {
    const Status st = gemv_split(s, pl, &found);
    if (found) return st;
  }
  return invalid_argument("fixed gemv: not this size (n %d, k %d, batch %d, lanes 2^%d, split 2^%d)", pl.p.n, pl.p.k, pl.p.nb,
                          pl.p.lpr_shift, pl.p.ks_shift);
}

}  // namespace blocks_fixed
}  // namespace ts
