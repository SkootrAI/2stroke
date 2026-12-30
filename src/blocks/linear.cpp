#include "blocks/linear.h"

#include <cstring>

#include "blocks/decode_copies.h"
#include "blocks/fp8.h"
#include "blocks/gdn.h"
#include "blocks/gemm_bf16.h"
#include "blocks/nvfp4.h"
#include "blocks/octane_ops.h"
#include "blocks/q8_0.h"

namespace ts {
namespace blocks {
namespace {

using kernels::dense::DType;
using kernels::dense::GemvArgs;
using kernels::dense::WeightType;

bool aligned16(const void* p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; }

// What both paths ask for, so a call is valid on both or on neither.
Status check(const char* what, const MatrixDesc& w, const void* x, int ldx, int tokens, const void* y, DType y_type, int ldy,
             LinearPath path) {
  TS_RETURN_IF_ERROR(check_matrix(w, what));
  if (w.k % kGemmInputStep != 0) return invalid_argument("%s: inputs must be a multiple of %d (found %d)", what, kGemmInputStep, w.k);
  if (!x || !y || tokens <= 0) return invalid_argument("%s: bad arguments", what);
  if (!aligned16(x) || ldx < w.k || ldx % 8 != 0)
    return invalid_argument("%s: input rows must be 16-byte aligned (ldx %d >= %d, a multiple of 8)", what, ldx, w.k);
  if (y_type != DType::kBF16 && y_type != DType::kF32) return invalid_argument("%s: the output is bf16 or f32", what);
  if (ldy < w.n) return invalid_argument("%s: ldy %d must be >= %d", what, ldy, w.n);
  if (path == LinearPath::kGemv && tokens > kDecodeMaxTokens)
    return invalid_argument("%s: %d token rows on the decode path (at most %d)", what, tokens, kDecodeMaxTokens);
  return Status::ok();
}

bool use_gemv(const char* arch, LinearPath path, int tokens) {
  return path == LinearPath::kGemv || (path == LinearPath::kAuto && tokens <= decode_auto_tokens(arch));
}

kernels::dense::DenseWeights bf16_weights(const MatrixDesc& m) {
  kernels::dense::DenseWeights w;
  w.type = WeightType::kBF16;
  w.n = m.n;
  w.k = m.k;
  w.data = m.data;
  return w;
}

}  // namespace

Status linear(backend::Stream& s, const LinearArgs& a) {
  TS_RETURN_IF_ERROR(check("linear", a.w, a.x, a.ldx, a.tokens, a.y, a.y_type, a.ldy, a.path));
  if (a.residual && a.ld_residual < a.w.n) return invalid_argument("linear: ld_residual %d must be >= %d", a.ld_residual, a.w.n);
  if (a.w.format == MatrixFormat::kNVFP4) {
    Nvfp4Args v;
    v.w = a.w;
    v.x = a.x;
    v.ldx = a.ldx;
    v.tokens = a.tokens;
    v.y = a.y;
    v.y_type = a.y_type;
    v.ldy = a.ldy;
    v.residual = a.residual;
    v.ld_residual = a.ld_residual;
    v.sq_relu_clamp = a.sq_relu_clamp;
#if defined(TWOSTROKE_HAVE_HIP)
    if (a.fp8_prefill_scratch && a.fp8_prefill_scratch->valid() &&
        a.fp8_prefill_scratch->kind() == backend::MemoryKind::kDevice) {
      v.prefill_scratch = a.fp8_prefill_scratch->data();
      v.prefill_scratch_bytes = a.fp8_prefill_scratch->size();
    }
#endif
    if (v.residual && v.sq_relu_clamp > 0.0f) {
      return invalid_argument("linear: residual and sq_relu_clamp cannot both be set");
    }
    const bool decode = a.path == LinearPath::kGemv ||
                        (a.path == LinearPath::kAuto && a.tokens <= nvfp4_auto_gemv_max(device_arch(s)));
    return decode ? nvfp4_gemv(s, v) : nvfp4_gemm(s, v);
  }
  if (a.w.format == MatrixFormat::kOctane) {
    return octane_linear(s, a);
  }
  if (a.w.format == MatrixFormat::kQ8_0) {
#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA)
    const char* arch = device_arch(s);
    const bool decode = a.path == LinearPath::kGemv ||
                        (a.path == LinearPath::kAuto && a.tokens <= decode_auto_tokens(arch));
#if defined(TWOSTROKE_HAVE_HIP)
    const bool q8_fast_arch = std::strcmp(arch, "gfx1201") == 0 || std::strcmp(arch, "gfx1151") == 0;
#else
    const bool q8_fast_arch = true;
#endif
    if (a.w.scales != nullptr && decode && a.tokens <= kFp8GemvMax && q8_fast_arch) {
      Fp8Args f;
      f.w = a.w;
      f.x = a.x;
      f.ldx = a.ldx;
      f.tokens = a.tokens;
      f.y = a.y;
      f.y_type = a.y_type;
      f.ldy = a.ldy;
      f.residual = a.residual;
      f.ld_residual = a.ld_residual;
      f.sq_relu_clamp = a.sq_relu_clamp;
#if defined(TWOSTROKE_HAVE_HIP)
      f.fp8_prefill_scratch = a.fp8_prefill_scratch;
#endif
      return fp8_gemv(s, f);
    }
#endif
    return q8_0_linear(s, a);
  }
  if (a.w.format == MatrixFormat::kFP8) {
    Fp8Args f;
    f.w = a.w;
    f.x = a.x;
    f.ldx = a.ldx;
    f.tokens = a.tokens;
    f.y = a.y;
    f.y_type = a.y_type;
    f.ldy = a.ldy;
    f.residual = a.residual;
    f.ld_residual = a.ld_residual;
    f.sq_relu_clamp = a.sq_relu_clamp;
#if defined(TWOSTROKE_HAVE_HIP)
    f.fp8_prefill_scratch = a.fp8_prefill_scratch;
#endif
    const bool decode = a.path == LinearPath::kGemv || (a.path == LinearPath::kAuto && a.tokens <= decode_auto_tokens(device_arch(s)));
    return decode ? fp8_gemv(s, f) : fp8_gemm(s, f);
  }
  if (a.path == LinearPath::kAuto && a.w.n <= 256 && a.tokens >= 4 && a.tokens <= 64 && !a.residual &&
      a.y_type == DType::kBF16 && (a.w.k % 32 == 0) && std::strncmp(device_arch(s), "sm_", 3) == 0) {
    return bf16_tiny_n_mma(s, static_cast<const uint16_t*>(a.w.data), a.x, a.ldx, static_cast<uint16_t*>(a.y), a.ldy,
                           a.tokens, a.w.n, a.w.k);
  }
  if (use_gemv(device_arch(s), a.path, a.tokens) || (a.path == LinearPath::kAuto && a.w.n <= 256 && a.tokens <= 64)) {
    const int step = kDecodeMaxTokens;
    const size_t y_elem = a.y_type == DType::kF32 ? 4 : 2;
    for (int off = 0; off < a.tokens; off += step) {
      GemvArgs g;
      g.w = bf16_weights(a.w);
      g.x = a.x + static_cast<size_t>(off) * a.ldx;
      g.x_type = DType::kBF16;
      g.ldx = a.ldx;
      g.batch = a.tokens - off < step ? a.tokens - off : step;
      g.y = static_cast<uint8_t*>(a.y) + static_cast<size_t>(off) * a.ldy * y_elem;
      g.y_type = a.y_type;
      g.ldy = a.ldy;
      g.ep.residual = a.residual ? (static_cast<const uint8_t*>(a.residual) + static_cast<size_t>(off) * a.ld_residual * y_elem)
                                 : nullptr;
      g.ep.ld_aux = a.ld_residual;
      TS_RETURN_IF_ERROR(decode(s, g));
    }
    return Status::ok();
  }
  GemmBf16Args g;
  g.w = static_cast<const uint16_t*>(a.w.data);
  g.n = a.w.n;
  g.k = a.w.k;
  g.x = a.x;
  g.ldx = a.ldx;
  g.m = a.tokens;
  g.y = a.y;
  g.y_type = a.y_type;
  g.ldy = a.ldy;
  g.residual = a.residual;
  g.ld_residual = a.ld_residual;
  return gemm_bf16(s, g);
}

}  // namespace blocks
}  // namespace ts
