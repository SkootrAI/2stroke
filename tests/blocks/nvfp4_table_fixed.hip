// The NVFP4 GEMM with the expansion by table and the sizes of Qwen3-8B as constants: the baseline of the 2 % gate where the engine
// expands by table, not linked into the engine.
#include "linear_fixed.h"
#include "blocks/nvfp4_table_device.h"

namespace ts {
namespace blocks_fixed {
namespace {

using namespace blocks;
using namespace nvfp4_detail;
using gemm_detail::BigTile;
using gemm_detail::Epi;

template <int N, int K, bool GLU, bool RES>
struct TableSizes {
  static constexpr Epi kEpi = GLU ? Epi::kSwiglu : RES ? Epi::kResidual : Epi::kNone;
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
           (a.residual != nullptr) == RES && (!RES || a.ld_residual == N);
  }
};

template <class C>
Status run(backend::Stream& s, const Nvfp4Args& a) {
  GemmParams p;
  TS_RETURN_IF_ERROR(plan_gemm(a, &p));
  return gemm_detail::launch_one<BigTile, Nvfp4TableSource<BigTile>, C::kEpi, false, C>(s, p);
}

}  // namespace

Status nvfp4_gemm_table(backend::Stream& s, const Nvfp4Args& a) {
#define TS_RUN(N, K, G, R) \
  if (TableSizes<N, K, G, R>::fits(a)) return run<TableSizes<N, K, G, R>>(s, a);
  TS_RUN(6144, 4096, false, false)
  TS_RUN(4096, 4096, false, true)
  TS_RUN(12288, 4096, true, false)
  TS_RUN(4096, 12288, false, true)
#undef TS_RUN
  return invalid_argument("fixed nvfp4 table: not this size");
}

}  // namespace blocks_fixed
}  // namespace ts
