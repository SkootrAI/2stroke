#include "blocks/nvfp4_table_device.h"

namespace ts {
namespace blocks {
namespace {

using namespace nvfp4_detail;
using gemm_detail::BigTile;
using gemm_detail::Epi;
using Source = Nvfp4TableSource<BigTile>;

// The shapes whose run-time build is more than 2 % slower than one with constants (bench_linear.cpp): the four matrices of a model of
// 4,096 channels, any token rows, dense rows of BF16. Chosen by exact match, same bits.
template <int N, int K, bool GLU, bool RES, bool SQRELU = false>
struct TableCopy {
  static constexpr Epi kEpi = GLU ? Epi::kSwiglu : RES ? Epi::kResidual : SQRELU ? Epi::kSqRelu : Epi::kNone;
  template <class P>
  static TS_DEVICE void apply(P& p) {
    p.n = N;
    p.k = K;
    p.ldx = K;
    p.ldy = N;
    p.y_type = dev::DType::kBF16;
    p.glu = GLU ? 1 : 0;
    p.ld_residual = N;
    if (!RES) p.residual = nullptr;
  }
  static bool fits(const Nvfp4Args& a) {
    return a.w.n == N && a.w.k == K && a.ldx == K && a.ldy == N && a.y_type == kernels::dense::DType::kBF16 && a.glu == GLU &&
           (a.residual != nullptr) == RES && (!RES || a.ld_residual == N) &&
           (SQRELU ? a.sq_relu_clamp > 0.0f : a.sq_relu_clamp == 0.0f);
  }
};

// n, k, SwiGLU, residual, sq_relu
#define TS_TABLE_COPIES(X)            \
  X(6144, 4096, false, false, false)  \
  X(4096, 4096, false, true, false)   \
  X(12288, 4096, true, false, false)  \
  X(4096, 12288, false, true, false)  \
  X(18528, 3072, false, false, false) \
  X(18432, 3072, false, false, false) \
  X(3072, 1536, false, false, false)  \
  X(3072, 1536, false, true, false)   \
  X(4096, 3072, false, false, false)  \
  X(4096, 3072, false, false, true)   \
  X(3072, 4096, false, false, false)  \
  X(3072, 4096, false, true, false)   \
  X(12288, 3072, false, false, false) \
  X(12288, 3072, false, false, true)  \
  X(3072, 12288, false, false, false) \
  X(3072, 12288, false, true, false)

}  // namespace

bool has_table_copy(const Nvfp4Args& a) {
#define TS_X(N, K, G, R, S) \
  if (TableCopy<N, K, G, R, S>::fits(a)) return true;
  TS_TABLE_COPIES(TS_X)
#undef TS_X
  return false;
}

Status nvfp4_gemm_table(backend::Stream& s, const Nvfp4Args& a, bool copies) {
  GemmParams p;
  TS_RETURN_IF_ERROR(plan_gemm(a, &p));
  if (copies) {
#define TS_X(N, K, G, R, S) \
  if (TableCopy<N, K, G, R, S>::fits(a)) return gemm_detail::launch_one<BigTile, Source, TableCopy<N, K, G, R, S>::kEpi, false, TableCopy<N, K, G, R, S>>(s, p);
    TS_TABLE_COPIES(TS_X)
#undef TS_X
  }
  return gemm_detail::launch<BigTile, dev::RuntimeShape, Source>(s, p);
}

}  // namespace blocks
}  // namespace ts
