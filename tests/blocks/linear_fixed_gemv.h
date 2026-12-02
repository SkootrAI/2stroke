// The sizes a build of the decode kernel is made for: an output policy that overwrites them (gemv_device_fixed.h).
#pragma once

#include <climits>

#include "gemv_device_fixed.h"

namespace ts {
namespace blocks_fixed {
namespace {

using namespace kernels::dense;
using namespace kernels::dense::gemv_detail;

constexpr int log2c(int v) { return v <= 1 ? 0 : 1 + log2c(v / 2); }

template <int N, int K, bool GLU, bool RES, bool F32, int NB, int LPR, int KS>
struct Fixed : StdOut {
  static TS_DEVICE void fix(GemvParams& p) {
    p.n = N;
    p.k = K;
    p.gshift = 30;
    p.ngroups = 1;
    p.seg1 = INT_MAX;
    p.seg2 = INT_MAX;
    p.ldx = K;
    p.nb = NB;
    p.y_type = F32 ? DType::kF32 : DType::kBF16;
    p.ldy = N;
    p.ep.alpha = 1.0f;
    p.ep.softcap = 0.0f;
    p.ep.act = Activation::kNone;
    p.ep.glu = GLU ? GluKind::kSilu : GluKind::kNone;
    p.ep.mul = nullptr;
    if (!RES) p.ep.residual = nullptr;
    p.ep.ld_aux = N;
    p.lpr_shift = log2c(LPR);
    p.ks_shift = log2c(KS);
    p.glu = GLU;
  }
  static bool fits(const GemvParams& p, int bt) {
    return p.n == N && p.k == K && p.seg1 == INT_MAX && p.ldx == K && p.nb == NB && bt == NB &&
           p.y_type == (F32 ? DType::kF32 : DType::kBF16) && p.ldy == N && (p.glu != 0) == GLU &&
           (p.ep.residual != nullptr) == RES && (!RES || p.ep.ld_aux == N) && p.lpr_shift == log2c(LPR) && p.ks_shift == log2c(KS);
  }
};

}  // namespace

// The builds with 32 lanes a row and the inputs cut among eight waves (linear_fixed_gemv_split.hip), for a planned call.
Status gemv_split(backend::Stream& s, const ScalarPlan& pl, bool* found);

}  // namespace blocks_fixed
}  // namespace ts
