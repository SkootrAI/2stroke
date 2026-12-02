#include "blocks/decode_copies.h"
#include "blocks/nvfp4_gemm_device.h"
#include "blocks/nvfp4_table.h"

namespace ts {
namespace blocks {
namespace nvfp4_detail {

Status plan_gemm(const Nvfp4Args& a, GemmParams* out) {
  // The shared checks, without the row limit of the decode kernel.
  GemvParams g;
  int blocks = 0;
  Nvfp4Args one = a;
  one.tokens = a.tokens > 0 ? 1 : a.tokens;
  TS_RETURN_IF_ERROR(plan_gemv(one, &g, &blocks));
  GemmParams p{};
  p.x = g.x;
  p.ldx = g.ldx;
  p.m = a.tokens;
  p.codes = g.codes;
  p.scales = g.scales;
  p.codes_up = g.codes_up;
  p.scales_up = g.scales_up;
  p.n = g.n;
  p.k = g.k;
  p.y = g.y;
  p.y_type = g.y_type;
  p.ldy = g.ldy;
  p.residual = g.residual;
  p.ld_residual = g.ld_residual;
  p.glu = g.glu;
  // The smaller matrix is the one that is read again (gemm_bf16_device.h): X has 2 bytes a value, W 9 / 16.
  p.m_first = static_cast<int64_t>(p.m) * 32 < static_cast<int64_t>(p.n) * (p.glu ? 18 : 9);
  p.seg = g.seg;
  p.seg_up = g.seg_up;
  *out = p;
  return Status::ok();
}

}  // namespace nvfp4_detail

Status nvfp4_gemm_plain(backend::Stream& s, const Nvfp4Args& a) {
  using namespace nvfp4_detail;
  using gemm_detail::BigTile;
  using gemm_detail::SmallTile;
  GemmParams p;
  TS_RETURN_IF_ERROR(plan_gemm(a, &p));
  if (p.m <= SmallTile::kBM && p.k % SmallTile::kKB == 0)
    return gemm_detail::launch<SmallTile, dev::RuntimeShape, Nvfp4Source<SmallTile>>(s, p);
  return gemm_detail::launch<BigTile, dev::RuntimeShape, Nvfp4Source<BigTile>>(s, p);
}

bool nvfp4_gemm_by_table(backend::Stream& s, const Nvfp4Args& a) {
  const bool batch_tile = a.tokens <= gemm_detail::SmallTile::kBM && a.w.k % gemm_detail::SmallTile::kKB == 0;
  return !batch_tile && nvfp4_table(device_arch(s), has_table_copy(a));
}

Status nvfp4_gemm(backend::Stream& s, const Nvfp4Args& a) {
  return nvfp4_gemm_by_table(s, a) ? nvfp4_gemm_table(s, a, true) : nvfp4_gemm_plain(s, a);
}

}  // namespace blocks
}  // namespace ts
