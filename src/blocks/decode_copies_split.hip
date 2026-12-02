// The decode kernel compiled for exact shapes with the cuts of decode_split.h, like decode_copies.hip: the shapes whose run-time
// build is more than 2 % slower than one with constants, and their neighbours. Same bits.
#include <climits>

#include "blocks/decode_copies.h"
#include "gemv_device_fixed.h"

namespace ts {
namespace blocks {
namespace {

using namespace kernels::dense;
using namespace kernels::dense::gemv_detail;

constexpr int kRowBatch = 4;
constexpr int log2c(int v) { return v <= 1 ? 0 : 1 + log2c(v / 2); }

template <int N, int K, bool GLU, bool RES, bool F32, int LPR, int KS>
struct SplitShape : StdOut {
  static constexpr DType kY = F32 ? DType::kF32 : DType::kBF16;
  static TS_DEVICE void fix(GemvParams& p) {
    p.n = N;
    p.k = K;
    p.gshift = 30;
    p.ngroups = 1;
    p.seg1 = INT_MAX;
    p.seg2 = INT_MAX;
    p.ldx = K;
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
  static bool fits(const GemvArgs& a, const GemvConfig& c) {
    return c.lanes_per_row == LPR && c.ksplit == KS && c.path == GemvPath::kAuto && a.w.type == WeightType::kBF16 && a.x_type == DType::kBF16 && a.y_type == kY &&
           a.w.n == N && a.w.k == K && a.ldx == K && a.ldy == N && a.ep.glu == (GLU ? GluKind::kSilu : GluKind::kNone) && (a.ep.residual != nullptr) == RES &&
           !a.ep.mul && (!RES || a.ep.ld_aux == N) && a.ep.alpha == 1.0f && a.ep.softcap == 0.0f && a.ep.act == Activation::kNone && !a.x_seg[0] &&
           !a.x_seg[1] && a.batch >= 1 && a.batch <= kRowBatch;
  }
};

// The number of rows as a constant too, for shapes whose loop has one turn or none: the kernel is all address and epilogue there, and
// the compiler orders it quite differently when it knows the rows (4096 x 1024: 5 % at one row).
template <class Shape, int ROWS>
struct WithRows : Shape {
  static TS_DEVICE void fix(GemvParams& p) {
    Shape::fix(p);
    p.nb = ROWS;
  }
};
template <class Shape>
struct RowsKnown : Shape {};

template <class Shape>
Status launch_rows(backend::Stream& s, const RowsKnown<Shape>*, const ScalarPlan& pl) {
  switch (pl.bt) {
    case 1: return launch_scalar_typed<WeightType::kBF16, DType::kBF16, 1, WithRows<Shape, 1>>(s, pl.p, {}, pl.blocks);
    case 2: return launch_scalar_typed<WeightType::kBF16, DType::kBF16, 2, WithRows<Shape, 2>>(s, pl.p, {}, pl.blocks);
    case 3: return launch_scalar_typed<WeightType::kBF16, DType::kBF16, 3, WithRows<Shape, 3>>(s, pl.p, {}, pl.blocks);
    default: return launch_scalar_typed<WeightType::kBF16, DType::kBF16, 4, WithRows<Shape, 4>>(s, pl.p, {}, pl.blocks);
  }
}
template <class Shape>
Status launch_rows(backend::Stream& s, const Shape*, const ScalarPlan& pl) {
  switch (pl.bt) {
    case 1: return launch_scalar_typed<WeightType::kBF16, DType::kBF16, 1, Shape>(s, pl.p, {}, pl.blocks);
    case 2: return launch_scalar_typed<WeightType::kBF16, DType::kBF16, 2, Shape>(s, pl.p, {}, pl.blocks);
    case 3: return launch_scalar_typed<WeightType::kBF16, DType::kBF16, 3, Shape>(s, pl.p, {}, pl.blocks);
    default: return launch_scalar_typed<WeightType::kBF16, DType::kBF16, 4, Shape>(s, pl.p, {}, pl.blocks);
  }
}

template <class Shape>
Status run(backend::Stream& s, const GemvArgs& a, const GemvConfig& c) {
  ScalarPlan pl;
  TS_RETURN_IF_ERROR(plan_scalar(a, c, &pl));
  return launch_rows(s, static_cast<const Shape*>(nullptr), pl);
}

//                        N       K     GLU    RES    F32   lanes waves
#define TS_SPLIT_SHAPES(X)                              \
  X(SplitShape<4096, 4096, false, true, false, 32, 8>)  \
  X(SplitShape<6144, 4096, false, false, false, 32, 8>) \
  X(SplitShape<4096, 12288, false, true, false, 32, 8>) \
  X(RowsKnown<SplitShape<4096, 1024, false, false, false, 16, 8>>) \
  X(SplitShape<1024, 2048, false, true, false, 32, 8>)  \
  X(SplitShape<3072, 1024, true, false, false, 16, 8>)  \
  X(SplitShape<1024, 3072, false, true, false, 16, 8>)  \
  X(RowsKnown<SplitShape<151669, 1024, false, false, true, 16, 8>>)

}  // namespace

bool has_split_copy(const GemvArgs& a, const GemvConfig& c) {
#define TS_X(...) \
  if (__VA_ARGS__::fits(a, c)) return true;
  TS_SPLIT_SHAPES(TS_X)
#undef TS_X
  return false;
}

Status decode_split_copy(backend::Stream& s, const GemvArgs& a, const GemvConfig& c) {
#define TS_X(...) \
  if (__VA_ARGS__::fits(a, c)) return run<__VA_ARGS__>(s, a, c);
  TS_SPLIT_SHAPES(TS_X)
#undef TS_X
  return gemv(s, a, c);
}

}  // namespace blocks
}  // namespace ts
