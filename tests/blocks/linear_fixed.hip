#include "linear_fixed.h"

#include "blocks/embed_device.h"
#include "blocks/gemm_bf16_device.h"
#include "blocks/norm_device.h"

namespace ts {
namespace blocks_fixed {
namespace {

using blocks::dev::DType;

template <int H>
struct EmbedShape {
  static TS_DEVICE void apply(blocks::embed_detail::Params& p) {
    p.width = H;
    p.ldx = H;
    p.x_f32 = 0;
    p.embed_row = nullptr;
  }
};

template <int H>
struct NormShape {
  static TS_DEVICE void apply(blocks::norm_detail::Params& p) {
    p.width = H;
    p.ldx = H;
    p.ldh = H;
    p.eps = 1e-6f;
    p.rcp_width = 1.0f / static_cast<float>(H);
    p.row_logit = nullptr;
  }
};

template <int N, int K, bool GLU, bool RES, int M>
struct GemmShape {
  static TS_DEVICE void apply(blocks::gemm_detail::Params& p) {
    p.m = M;
    p.n = N;
    p.k = K;
    p.ldx = K;
    p.ldy = N;
    p.y_type = DType::kBF16;
    p.glu = GLU;
    p.m_first = M < N * (GLU ? 2 : 1);
    p.ld_residual = N;
    if (!RES) p.residual = nullptr;
  }
};

struct HeadShape {
  static TS_DEVICE void apply(blocks::gemm_detail::Params& p) {
    p.m = 16;
    p.n = 151669;
    p.k = 4096;
    p.ldx = 4096;
    p.ldy = 151669;
    p.y_type = DType::kF32;
    p.glu = 0;
    p.m_first = 1;
    p.residual = nullptr;
  }
};

template <int N, int K, bool GLU, bool RES, int M>
bool fits(const blocks::gemm_detail::Params& p) {
  return p.m == M && p.n == N && p.k == K && p.ldx == K && p.ldy == N && p.y_type == DType::kBF16 && (p.glu != 0) == GLU &&
         (p.residual != nullptr) == RES && (!RES || p.ld_residual == N);
}

}  // namespace

Status embed(backend::Stream& s, const blocks::EmbedArgs& a) {
  blocks::embed_detail::Params p;
  TS_RETURN_IF_ERROR(blocks::embed_detail::plan(a, &p));
  if (p.ldx != p.width || p.x_f32 || p.embed_row) return invalid_argument("fixed embed: not this size");
  if (p.width == 4096) return blocks::embed_detail::launch<EmbedShape<4096>>(s, p);
  if (p.width == 5120) return blocks::embed_detail::launch<EmbedShape<5120>>(s, p);
  return invalid_argument("fixed embed: not this size");
}

Status rmsnorm(backend::Stream& s, const blocks::NormArgs& a) {
  blocks::norm_detail::Params p;
  TS_RETURN_IF_ERROR(blocks::norm_detail::plan(a, &p));
  if (p.ldx != p.width || p.ldh != p.width || p.row_logit || p.eps != 1e-6f || a.x_type != DType::kBF16)
    return invalid_argument("fixed norm: not this size");
  if (p.width == 4096) return blocks::norm_detail::launch<NormShape<4096>>(s, p, false);
  if (p.width == 5120) return blocks::norm_detail::launch<NormShape<5120>>(s, p, false);
  return invalid_argument("fixed norm: not this size");
}

Status gemm(backend::Stream& s, const blocks::GemmBf16Args& a) {
  using namespace blocks::gemm_detail;
  Params p;
  TS_RETURN_IF_ERROR(plan(a, &p));
#define TS_FIXED_GEMM(N, K, GLU, RES) \
  if (fits<N, K, GLU, RES, 2048>(p)) return launch<BigTile, GemmShape<N, K, GLU, RES, 2048>>(s, p); \
  if (fits<N, K, GLU, RES, 16>(p)) return launch<SmallTile, GemmShape<N, K, GLU, RES, 16>>(s, p);
  TS_FIXED_GEMM(6144, 4096, false, false)
  TS_FIXED_GEMM(4096, 4096, false, true)
  TS_FIXED_GEMM(4096, 12288, false, true)
  TS_FIXED_GEMM(12288, 4096, true, false)
  TS_FIXED_GEMM(8192, 5120, false, false)
  TS_FIXED_GEMM(5120, 17408, false, true)
  TS_FIXED_GEMM(17408, 5120, true, false)
#undef TS_FIXED_GEMM
  if (p.m == 16 && p.n == 151669 && p.k == 4096 && p.ldx == 4096 && p.ldy == 151669 && p.y_type == DType::kF32 && !p.glu && !p.residual)
    return launch<SmallTile, HeadShape>(s, p);
  return invalid_argument("fixed gemm: not this size (n %d, k %d, m %d)", p.n, p.k, p.m);
}

Status gemm_variant(backend::Stream& s, const blocks::GemmBf16Args& a, int variant, int m_first) {
  using namespace blocks::gemm_detail;
  using blocks::dev::RuntimeShape;
  Params p;
  TS_RETURN_IF_ERROR(plan(a, &p));
  if (m_first >= 0) p.m_first = m_first;
  switch (variant) {
    case 0: return launch<Tile<4, 2, 2, 4, 32, 2>, RuntimeShape>(s, p);
    case 1: return launch<BigTile, RuntimeShape>(s, p);
    case 2: return p.m <= 16 && p.k % 128 == 0 ? launch<SmallTile, RuntimeShape>(s, p) : invalid_argument("gemm variant 2");
    case 3: return p.m <= 16 ? launch<Tile<2, 1, 1, 8, 64, 1>, RuntimeShape>(s, p) : invalid_argument("gemm variant 3");
    case 4: return p.m <= 16 ? launch<Tile<2, 1, 1, 8, 64, 2>, RuntimeShape>(s, p) : invalid_argument("gemm variant 4");
  }
  return invalid_argument("gemm variant");
}

}  // namespace blocks_fixed
}  // namespace ts
