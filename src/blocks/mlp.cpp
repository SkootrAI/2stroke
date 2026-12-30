#include "blocks/mlp.h"

#include "blocks/decode_copies.h"
#include "blocks/fp8.h"
#include "blocks/gemm_bf16.h"
#include "blocks/nvfp4.h"
#include "blocks/octane_ops.h"
#include "blocks/q8_0.h"

namespace ts {
namespace blocks {

Status swiglu(backend::Stream& s, const SwigluArgs& a) {
  using kernels::dense::DType;
  TS_RETURN_IF_ERROR(check_matrix(a.gate, "swiglu gate"));
  TS_RETURN_IF_ERROR(check_matrix(a.up, "swiglu up"));
  if (a.up.n != a.gate.n || a.up.k != a.gate.k || a.up.format != a.gate.format)
    return invalid_argument("swiglu: gate %d x %d and up %d x %d must have one shape and format", a.gate.n, a.gate.k, a.up.n, a.up.k);
  if (a.gate.k % kGemmInputStep != 0) return invalid_argument("swiglu: inputs must be a multiple of %d (found %d)", kGemmInputStep, a.gate.k);
  if (!a.h || !a.y || a.tokens <= 0 || reinterpret_cast<uintptr_t>(a.h) % 16 != 0 || a.ldh < a.gate.k || a.ldh % 8 != 0 ||
      a.ldy < a.gate.n)
    return invalid_argument("swiglu: bad arguments (ldh %d, ldy %d)", a.ldh, a.ldy);
  if (a.gate.format == MatrixFormat::kNVFP4) {
    Nvfp4Args v;
    v.w = a.gate;
    v.w_up = a.up;
    v.glu = true;
    v.x = a.h;
    v.ldx = a.ldh;
    v.tokens = a.tokens;
    v.y = a.y;
    v.ldy = a.ldy;
    v.next_w = a.next_down;
    const bool few = a.path == LinearPath::kGemv ||
                     (a.path == LinearPath::kAuto && a.tokens <= nvfp4_auto_gemv_max(device_arch(s)));
    return few ? nvfp4_gemv(s, v) : nvfp4_gemm(s, v);
  }
  if (a.gate.format == MatrixFormat::kOctane) {
    return octane_swiglu(s, a);
  }
  if (a.gate.format == MatrixFormat::kQ8_0) {
    return q8_0_swiglu(s, a);
  }
  if (a.gate.format == MatrixFormat::kFP8) {
    Fp8Args f;
    f.w = a.gate;
    f.w_up = a.up;
    f.glu = true;
    f.x = a.h;
    f.ldx = a.ldh;
    f.tokens = a.tokens;
    f.y = a.y;
    f.ldy = a.ldy;
    const bool few = a.path == LinearPath::kGemv || (a.path == LinearPath::kAuto && a.tokens <= decode_auto_tokens(device_arch(s)));
    return few ? fp8_gemv(s, f) : fp8_gemm(s, f);
  }
  const bool decode = a.path == LinearPath::kGemv || (a.path == LinearPath::kAuto && a.tokens <= decode_auto_tokens(device_arch(s)));
  if (decode) {
    if (a.tokens > kDecodeMaxTokens) return invalid_argument("swiglu: %d token rows on the decode path", a.tokens);
    kernels::dense::GemvArgs g;
    g.w.type = kernels::dense::WeightType::kBF16;
    g.w.n = a.gate.n;
    g.w.k = a.gate.k;
    g.w.data = a.gate.data;
    g.w_up = g.w;
    g.w_up.data = a.up.data;
    g.x = a.h;
    g.x_type = DType::kBF16;
    g.ldx = a.ldh;
    g.batch = a.tokens;
    g.y = a.y;
    g.y_type = DType::kBF16;
    g.ldy = a.ldy;
    g.ep.glu = kernels::dense::GluKind::kSilu;
    return blocks::decode(s, g);
  }
  GemmBf16Args g;
  g.w = static_cast<const uint16_t*>(a.gate.data);
  g.w_up = static_cast<const uint16_t*>(a.up.data);
  g.n = a.gate.n;
  g.k = a.gate.k;
  g.x = a.h;
  g.ldx = a.ldh;
  g.m = a.tokens;
  g.y = a.y;
  g.y_type = DType::kBF16;
  g.ldy = a.ldy;
  return gemm_bf16(s, g);
}

}  // namespace blocks
}  // namespace ts
