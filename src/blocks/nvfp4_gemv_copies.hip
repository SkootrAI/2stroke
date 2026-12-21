// The NVFP4 decode kernel compiled for exact shapes at 2 to 4 rows: those whose run-time build is up to 3 % slower than one with
// constants with the cut of gfx1151 (turned runs, four K splits; bench_linear.cpp, mode nvfp4-gate), and
// their neighbours. Used there only. Chosen by exact match, same bits.
#include "blocks/nvfp4_device.h"

namespace ts {
namespace blocks {
namespace {

using namespace nvfp4_detail;

template <int N, int K, bool GLU, bool RES>
struct GemvCopy {
  static TS_DEVICE void apply(GemvParams& p) {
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
    return a.tokens >= 2 && a.tokens <= kNvfp4GemvMax && a.w.n == N && a.w.k == K && a.ldx == K && a.ldy == N &&
           a.y_type == kernels::dense::DType::kBF16 && a.glu == GLU && (a.residual != nullptr) == RES && (!RES || a.ld_residual == N) &&
           (!((GLU || RES) && a.sq_relu_clamp > 0.0f));
  }
};

// n, k, SwiGLU, residual
#define TS_GEMV_COPIES(X)       \
  X(6144, 4096, false, false)   \
  X(4096, 4096, false, true)    \
  X(12288, 4096, true, false)   \
  X(4096, 12288, false, true)   \
  X(18432, 3072, false, false)  \
  X(18528, 3072, false, false)  \
  X(4608, 3072, false, false)   \
  X(768, 3072, false, false)    \
  X(3072, 768, false, false)    \
  X(3072, 1536, false, false)   \
  X(4096, 3072, false, false)   \
  X(3072, 4096, false, false)   \
  X(12288, 3072, false, false)  \
  X(3072, 12288, false, false)

template <class C>
Status run(backend::Stream& s, const Nvfp4Args& a, const GemvParams& p, int blocks) {
  if (a.tokens == 2) return launch_gemv<2, C>(s, p, blocks);
  if (a.tokens == 3) return launch_gemv<3, C>(s, p, blocks);
  return launch_gemv<4, C>(s, p, blocks);
}

}  // namespace

bool has_nvfp4_gemv_copy(const Nvfp4Args& a) {
#define TS_X(N, K, G, R) \
  if (GemvCopy<N, K, G, R>::fits(a)) return true;
  TS_GEMV_COPIES(TS_X)
#undef TS_X
  return false;
}

Status nvfp4_gemv_copy(backend::Stream& s, const Nvfp4Args& a) {
  GemvParams p;
  int blocks = 0;
  TS_RETURN_IF_ERROR(plan_gemv_on(s, a, &p, &blocks));
#define TS_X(N, K, G, R) \
  if (GemvCopy<N, K, G, R>::fits(a)) return run<GemvCopy<N, K, G, R>>(s, a, p, blocks);
  TS_GEMV_COPIES(TS_X)
#undef TS_X
  return invalid_argument("nvfp4: no decode copy for this call");
}

}  // namespace blocks
}  // namespace ts
