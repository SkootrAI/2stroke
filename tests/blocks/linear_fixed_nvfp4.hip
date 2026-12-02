// The NVFP4 kernels with the sizes of Qwen3-8B as constants: the baseline of the 2 % gate and of its tests, not linked into the
// engine. Not constants: token rows, pointers, scale segments.
#include "linear_fixed.h"
#include "blocks/decode_copies.h"
#include "blocks/nvfp4_gemm_device.h"

namespace ts {
namespace blocks_fixed {
namespace {

using namespace blocks;

using namespace nvfp4_detail;
using gemm_detail::BigTile;
using gemm_detail::SmallTile;

template <int N, int K, bool GLU, bool RES>
struct Copy {
  static constexpr gemm_detail::Epi kEpi = GLU ? gemm_detail::Epi::kSwiglu : RES ? gemm_detail::Epi::kResidual : gemm_detail::Epi::kNone;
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

// n, k, SwiGLU, residual
#define TS_NVFP4_COPIES(X)      \
  X(6144, 4096, false, false)   \
  X(4096, 4096, false, true)    \
  X(12288, 4096, true, false)   \
  X(4096, 12288, false, true)

template <class C>
Status gemv_copy(backend::Stream& s, const Nvfp4Args& a) {
  GemvParams p;
  int blocks = 0;
  TS_RETURN_IF_ERROR(plan_gemv_on(s, a, &p, &blocks));
  if (a.tokens == 1) return launch_gemv<1, C>(s, p, blocks);
  if (a.tokens == 2) return launch_gemv<2, C>(s, p, blocks);
  return launch_gemv<4, C>(s, p, blocks);
}

template <class C>
Status gemm_copy(backend::Stream& s, const Nvfp4Args& a) {
  GemmParams p;
  TS_RETURN_IF_ERROR(plan_gemm(a, &p));
  if (p.m <= SmallTile::kBM) return gemm_detail::launch_one<SmallTile, Nvfp4Source<SmallTile>, C::kEpi, false, C>(s, p);
  return gemm_detail::launch_one<BigTile, Nvfp4Source<BigTile>, C::kEpi, false, C>(s, p);
}

// The SwiGLU shape with one row again, with other constants, another place for the loop in the instruction cache, or another
// number of waves: in the first build (0) the loop is the generic's, instruction for instruction, and still 4 % slower.
template <int V>
struct GluVariant : Copy<12288, 4096, true, false> {
  template <class P>
  static TS_DEVICE void apply(P& p) {
    if (V != 7) p.n = 12288;
    if (V != 5) p.k = 4096;
    if (V != 8) {
      p.ldx = 4096;
      p.ldy = 12288;
      p.y_type = dev::DType::kBF16;
      p.ld_residual = 12288;
    }
    p.residual = nullptr;
    if (V != 6) p.glu = 1;
  }
};

}  // namespace
}  // namespace blocks_fixed
namespace blocks {
namespace nvfp4_detail {
template <int V>
struct LoopTune<blocks_fixed::GluVariant<V>> {
  static constexpr int waves(int) { return V == 9 ? 16 : V == 10 ? 8 : nvfp4_waves(1); }
  static constexpr bool kTurned = nvfp4_turned();
  TS_DEVICE static void before_loop() {
#if defined(__HIP_DEVICE_COMPILE__)
    if (V == 1) __asm__ volatile(".rept 4\n s_nop 0\n .endr");
    if (V == 2) __asm__ volatile(".rept 8\n s_nop 0\n .endr");
    if (V == 3) __asm__ volatile(".rept 12\n s_nop 0\n .endr");
    if (V == 4) __asm__ volatile(".rept 36\n s_nop 0\n .endr");
#endif
  }
};
}  // namespace nvfp4_detail
}  // namespace blocks
namespace blocks_fixed {
namespace {

const char* const kVariants[] = {"all", "all, loop 16 bytes on", "all, loop 32 bytes on", "all, loop 48 bytes on", "all, loop 144 bytes on",
                                 "all but k", "all but the SwiGLU flag", "all but n", "n, k, SwiGLU only", "all, for 16 waves", "all, for 8 waves"};
constexpr int kNumVariants = sizeof(kVariants) / sizeof(kVariants[0]);

template <int V>
Status run_variant(backend::Stream& s, const Nvfp4Args& a, int v) {
  if (v != V) {
    if constexpr (V + 1 < kNumVariants) return run_variant<V + 1>(s, a, v);
    return invalid_argument("fixed nvfp4: no variant %d", v);
  }
  GemvParams p;
  int blocks = 0;
  TS_RETURN_IF_ERROR(plan_gemv_on(s, a, &p, &blocks));
  return launch_gemv<1, GluVariant<V>>(s, p, blocks);
}

}  // namespace

bool nvfp4_fits(const Nvfp4Args& a) {
#define TS_FITS(N, K, G, R) if (Copy<N, K, G, R>::fits(a)) return true;
  TS_NVFP4_COPIES(TS_FITS)
#undef TS_FITS
  return false;
}

int nvfp4_variants() { return kNumVariants; }
const char* nvfp4_variant_name(int v) { return v >= 0 && v < kNumVariants ? kVariants[v] : "?"; }

Status nvfp4_gemv(backend::Stream& s, const Nvfp4Args& a, int variant) {
  if (Copy<12288, 4096, true, false>::fits(a) && a.tokens == 1) return run_variant<0>(s, a, variant);
#define TS_RUN(N, K, G, R) if (Copy<N, K, G, R>::fits(a)) return gemv_copy<Copy<N, K, G, R>>(s, a);
  TS_NVFP4_COPIES(TS_RUN)
#undef TS_RUN
  return invalid_argument("fixed nvfp4: not this size");
}

Status nvfp4_gemm(backend::Stream& s, const Nvfp4Args& a) {
  if (nvfp4_gemm_by_table(s, a)) return nvfp4_gemm_table(s, a);
#define TS_RUN(N, K, G, R) if (Copy<N, K, G, R>::fits(a)) return gemm_copy<Copy<N, K, G, R>>(s, a);
  TS_NVFP4_COPIES(TS_RUN)
#undef TS_RUN
  return invalid_argument("fixed nvfp4: not this size");
}

}  // namespace blocks_fixed
}  // namespace ts
