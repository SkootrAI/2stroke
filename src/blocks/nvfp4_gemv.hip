#include "blocks/nvfp4_device.h"
#include "blocks/decode_copies.h"

namespace ts {
namespace blocks {
namespace nvfp4_detail {

Segments segments_of(const MatrixDesc& m) {
  // Per-row FP8 scales replace the segment table, which may be empty.
  if (m.format == MatrixFormat::kFP8 && m.scales) return Segments{};
  Segments s;
  for (int i = 0; i < kMaxScaleSegments; ++i) {
    const int j = i < m.num_segments ? i : m.num_segments - 1;
    s.end[i] = i < m.num_segments - 1 ? m.segments[i].row_end : INT_MAX;
    s.scale[i] = m.segments[j].scale;
  }
  return s;
}

namespace {
Status check_call(const Nvfp4Args& a) {
  using kernels::dense::DType;
  TS_RETURN_IF_ERROR(check_matrix(a.w, "nvfp4"));
  if (a.w.format != MatrixFormat::kNVFP4) return invalid_argument("nvfp4: the matrix is %s", matrix_format_name(a.w.format));
  if (a.glu) {
    TS_RETURN_IF_ERROR(check_matrix(a.w_up, "nvfp4 up"));
    if (a.w_up.format != MatrixFormat::kNVFP4 || a.w_up.n != a.w.n || a.w_up.k != a.w.k)
      return invalid_argument("nvfp4: gate and up must have one shape and format");
    if (a.residual) return invalid_argument("nvfp4: no residual with SwiGLU");
  }
  if (!a.x || !a.y || a.tokens <= 0 || reinterpret_cast<uintptr_t>(a.x) % 16 != 0 || a.ldx < a.w.k || a.ldx % 8 != 0 || a.ldy < a.w.n)
    return invalid_argument("nvfp4: bad arguments (tokens %d, ldx %d, ldy %d)", a.tokens, a.ldx, a.ldy);
  if (a.y_type != DType::kBF16 && a.y_type != DType::kF32) return invalid_argument("nvfp4: the output is bf16 or f32");
  if (a.residual && a.ld_residual < a.w.n) return invalid_argument("nvfp4: ld_residual %d must be >= %d", a.ld_residual, a.w.n);
  return Status::ok();
}
}  // namespace

Status plan_gemv(const Nvfp4Args& a, GemvParams* out, int* blocks) {
  TS_RETURN_IF_ERROR(check_call(a));
  if (a.tokens > kNvfp4GemvMax) return invalid_argument("nvfp4: %d token rows on the decode kernel (at most %d)", a.tokens, kNvfp4GemvMax);
  if ((a.residual || a.glu) && a.sq_relu_clamp > 0.0f)
    return invalid_argument("nvfp4: sq_relu_clamp cannot be combined with glu or residual");
  GemvParams p{};
  p.codes = static_cast<const uint8_t*>(a.w.data);
  p.scales = static_cast<const uint8_t*>(a.w.scales);
  p.seg = segments_of(a.w);
  if (a.glu) {
    p.codes_up = static_cast<const uint8_t*>(a.w_up.data);
    p.scales_up = static_cast<const uint8_t*>(a.w_up.scales);
    p.seg_up = segments_of(a.w_up);
  }
  p.n = a.w.n;
  p.k = a.w.k;
  p.x = a.x;
  p.ldx = a.ldx;
  p.nb = a.tokens;
  p.y = a.y;
  p.y_type = a.y_type;
  p.ldy = a.ldy;
  p.residual = a.residual;
  p.ld_residual = a.ld_residual;
  p.glu = a.glu ? 1 : 0;
  p.x_seg[0] = a.x_seg[0];
  p.x_seg[1] = a.x_seg[1];
  p.seg_row[0] = a.seg_row[0];
  p.seg_row[1] = a.seg_row[1];
  p.sq_relu_clamp = a.sq_relu_clamp;
  // The smallest K split that gives enough warps, with at least 4 steps a slice.
  const int bands = a.w.n / 16;
  const int most = a.glu ? 2 : 3;  // SwiGLU needs two row warps a block
  int sh = 0;
  const auto blocks_at = [&](int shift) { return backend::div_up(bands, (kWarps >> shift) / (a.glu ? 2 : 1)); };
  while (sh < most && blocks_at(sh) * kWarps < kTargetWarps && (a.w.k / 64) >> (sh + 1) >= 4) ++sh;
  p.ks_shift = sh;
  *blocks = blocks_at(sh);
  *out = p;
  return Status::ok();
}

Status plan_gemv_on(backend::Stream& s, const Nvfp4Args& a, GemvParams* p, int* blocks) {
  TS_RETURN_IF_ERROR(plan_gemv(a, p, blocks));
  const char* arch = device_arch(s);
  const int split = nvfp4_split(arch, a.w.k);
  if (split >= 0) {
    split_gemv(split, p, blocks);
    return Status::ok();
  }
#if defined(TS_DEVICE_CUDA)
  // On smaller-SM Blackwell parts (sm_121 / GB10), cap target warps at 1024 to avoid unnecessary K-splits and LDS barriers.
  if (arch && std::strncmp(arch, "sm_121", 6) == 0) {
    const int bands = a.w.n / 16;
    const int most = a.glu ? 2 : 3;
    int sh = 0;
    const auto blocks_at = [&](int shift) { return backend::div_up(bands, (kWarps >> shift) / (a.glu ? 2 : 1)); };
    while (sh < most && blocks_at(sh) * kWarps < 1024 && (a.w.k / 64) >> (sh + 1) >= 4) ++sh;
    split_gemv(sh, p, blocks);
  }
#endif
  return Status::ok();
}

}  // namespace nvfp4_detail

Status nvfp4_gemv(backend::Stream& s, const Nvfp4Args& a) {
  if (!a.x_seg[0] && a.tokens <= 4 && nvfp4_split(device_arch(s), a.w.k) >= 0 && has_nvfp4_gemv_copy(a))
    return nvfp4_gemv_copy(s, a);
  nvfp4_detail::GemvParams p;
  int blocks = 0;
  TS_RETURN_IF_ERROR(nvfp4_detail::plan_gemv_on(s, a, &p, &blocks));
  switch (a.tokens) {
    case 1: return nvfp4_detail::launch_gemv<1, dev::RuntimeShape>(s, p, blocks);
    case 2: return nvfp4_detail::launch_gemv<2, dev::RuntimeShape>(s, p, blocks);
    case 3: return nvfp4_detail::launch_gemv<3, dev::RuntimeShape>(s, p, blocks);
    case 4: return nvfp4_detail::launch_gemv<4, dev::RuntimeShape>(s, p, blocks);
    default: return nvfp4_detail::launch_gemv<8, dev::RuntimeShape>(s, p, blocks);
  }
}

#if defined(TS_DEVICE_CUDA)
namespace nvfp4_detail {
template <int B>
Status launch_nvfp4_bf16_paired(backend::Stream& s, const GemvParams& p, int nvfp4_blocks, const uint16_t* w_bf16,
                                int n_bf16, uint16_t* y_bf16, int ld_bf16) {
  if (n_bf16 <= 256) {
    const int bf16_blocks = backend::div_up(n_bf16, kWarps / 4);  // BF16_KS = 4 -> 2 rows/CTA
    const int total = bf16_blocks + nvfp4_blocks;
    return TS_LAUNCH((nvfp4_bf16_paired_gemv_kernel<B, 4>), dim3(static_cast<unsigned>(total)), dim3(kThreads), 0, s,
                     p, w_bf16, n_bf16, y_bf16, ld_bf16, bf16_blocks);
  }
  const int bf16_blocks = backend::div_up(n_bf16, kWarps / 2);    // BF16_KS = 2 -> 4 rows/CTA
  const int total = bf16_blocks + nvfp4_blocks;
  return TS_LAUNCH((nvfp4_bf16_paired_gemv_kernel<B, 2>), dim3(static_cast<unsigned>(total)), dim3(kThreads), 0, s,
                   p, w_bf16, n_bf16, y_bf16, ld_bf16, bf16_blocks);
}
}  // namespace nvfp4_detail
#endif

Status try_nvfp4_bf16_paired_gemv(backend::Stream& s, const Nvfp4Args& a, const MatrixDesc& bf16,
                                  uint16_t* y_bf16, int ld_bf16, bool& launched) {
  // CUDA paired NVFP4+BF16 kernel increased register pressure and regressed 1s/MTP3 on 48-SM sm_121a.
  // Keep separate tuned GEMV kernels on CUDA/HIP; Metal provides its own paired kernel in metal_linear.cpp.
  launched = false;
  (void)s;
  (void)a;
  (void)bf16;
  (void)y_bf16;
  (void)ld_bf16;
  return Status::ok();
}

}  // namespace blocks
}  // namespace ts
