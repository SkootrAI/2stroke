#include "blocks/norm_device.h"

namespace ts {
namespace blocks {
namespace norm_detail {

Status plan(const NormArgs& a, Params* p) {
  using kernels::dense::DType;
  const auto al = [](const void* q, size_t n) { return reinterpret_cast<uintptr_t>(q) % n == 0; };
  if (!a.x || !a.gain || !a.h || (a.logit_rows ? a.step.rows : a.step.tokens) <= 0) return invalid_argument("rmsnorm: bad arguments");
  if (a.x_type != DType::kBF16 && a.x_type != DType::kF32) return invalid_argument("rmsnorm: the input is bf16 or f32");
  if (a.width <= 0 || a.width > kMaxNormWidth) return invalid_argument("rmsnorm: width %d (1..%d)", a.width, kMaxNormWidth);
  const int up = (a.width + 7) / 8 * 8;
  if (a.ldx < up || a.ldx % 8 != 0 || a.ldh < up || a.ldh % 8 != 0)
    return invalid_argument("rmsnorm: ldx %d and ldh %d must be multiples of 8 and at least %d", a.ldx, a.ldh, up);
  if (!al(a.x, a.x_type == DType::kF32 ? 32 : 16) || !al(a.gain, 16) || !al(a.h, 16))
    return invalid_argument("rmsnorm: x, gain and h must be 16-byte aligned (f32 x: 32)");
  if (!(a.eps >= 0.0f)) return invalid_argument("rmsnorm: eps must not be negative");
  if (a.logit_rows && (!a.step.row_logit || !a.step.row_seq)) return invalid_argument("rmsnorm: logit rows need row_logit and row_seq");
  if (!a.logit_rows && a.step.tok_row && !a.step.row_seq) return invalid_argument("rmsnorm: tok_row needs row_seq");
  *p = Params{static_cast<const char*>(a.x), a.ldx, a.gain, a.width, a.eps, 1.0f / static_cast<float>(a.width),
              a.logit_rows ? a.step.rows : a.step.tokens, a.h, a.ldh, a.logit_rows ? a.step.row_logit : nullptr,
              token_rows(a.step, a.seqs), a.gain_bias};
  return Status::ok();
}

}  // namespace norm_detail

Status rmsnorm(backend::Stream& s, const NormArgs& a) {
  norm_detail::Params p;
  TS_RETURN_IF_ERROR(norm_detail::plan(a, &p));
  return norm_detail::launch<dev::RuntimeShape>(s, p, a.x_type == kernels::dense::DType::kF32);
}

}  // namespace blocks
}  // namespace ts
