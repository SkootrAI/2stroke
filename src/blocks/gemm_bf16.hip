#include "blocks/gemm_bf16_device.h"

namespace ts {
namespace blocks {
namespace gemm_detail {

Status plan(const GemmBf16Args& a, Params* p) {
  using kernels::dense::DType;
  const auto al = [](const void* q) { return reinterpret_cast<uintptr_t>(q) % 16 == 0; };
  if (!a.w || !a.x || !a.y || a.n <= 0 || a.m <= 0) return invalid_argument("gemm_bf16: bad arguments");
  if (a.k <= 0 || a.k % kGemmInputStep != 0) return invalid_argument("gemm_bf16: k = %d must be a multiple of %d", a.k, kGemmInputStep);
  if (a.ldx < a.k || a.ldx % 8 != 0 || !al(a.x) || !al(a.w) || !al(a.w_up))
    return invalid_argument("gemm_bf16: x rows and matrices must be 16-byte aligned (ldx %d >= k %d, a multiple of 8)", a.ldx, a.k);
  if (a.ldy < a.n) return invalid_argument("gemm_bf16: ldy %d must be >= n %d", a.ldy, a.n);
  if (a.y_type != DType::kBF16 && a.y_type != DType::kF32) return invalid_argument("gemm_bf16: the output is bf16 or f32");
  if (a.residual && a.w_up) return invalid_argument("gemm_bf16: no residual with SwiGLU");
  if (a.residual && a.ld_residual < a.n) return invalid_argument("gemm_bf16: ld_residual %d must be >= n %d", a.ld_residual, a.n);
  *p = Params{a.x, a.ldx, a.m, a.w, a.w_up, a.n, a.k, a.y, a.y_type, a.ldy, a.residual, a.ld_residual, a.w_up != nullptr,
              a.m < a.n * (a.w_up ? 2 : 1)};
  return Status::ok();
}

}  // namespace gemm_detail

Status gemm_bf16(backend::Stream& s, const GemmBf16Args& a) {
  gemm_detail::Params p;
  TS_RETURN_IF_ERROR(gemm_detail::plan(a, &p));
  if (p.m <= gemm_detail::SmallTile::kBM && p.k % gemm_detail::SmallTile::kKB == 0)
    return gemm_detail::launch<gemm_detail::SmallTile, dev::RuntimeShape>(s, p);
  return gemm_detail::launch<gemm_detail::BigTile, dev::RuntimeShape>(s, p);
}

}  // namespace blocks
}  // namespace ts
