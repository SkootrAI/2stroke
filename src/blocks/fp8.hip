// Static-scale FP8 (E4M3FN) decode GEMV and prefill GEMM kernels.
#include "blocks/fp8.h"

#include <climits>
#include <cstring>

#include "blocks/decode_copies.h"
#include "blocks/gemm_bf16_device.h"
#include "blocks/nvfp4_device.h"

namespace ts {
namespace blocks {
namespace fp8_detail {

typedef _Float16 half2_t __attribute__((ext_vector_type(2)));

// Signed E4M3FN byte to FP32: bias 7 -> FP16 bias 15 (difference 2^-8), exact for all finite codes.
TS_DEVICE float e4m3fn_f(uint32_t b) {
  const uint32_t h16 = ((b & 0x7fu) << 7) | ((b & 0x80u) << 8);
  return static_cast<float>(__builtin_bit_cast(_Float16, static_cast<uint16_t>(h16))) * 256.0f;
}

// Four E4M3FN bytes -> two half2_t scaled by 2^-8 (exact for all finite codes; caller multiplies by 256 once).
TS_DEVICE void e4m3x4_to_h2(uint32_t u, half2_t* h0, half2_t* h1) {
  const uint32_t lo = ((u & 0x7fu) << 7) | ((u & 0x80u) << 8) | ((u & 0x7f00u) << 15) | ((u & 0x8000u) << 16);
  const uint32_t hi = ((u & 0x7f0000u) >> 9) | ((u & 0x800000u) >> 8) | ((u & 0x7f000000u) >> 1) | (u & 0x80000000u);
  *h0 = __builtin_bit_cast(half2_t, lo);
  *h1 = __builtin_bit_cast(half2_t, hi);
}

TS_DEVICE half2_t bf16x2_to_h2(uint32_t u) {
  return half2_t{static_cast<_Float16>(__uint_as_float(u << 16)),
                 static_cast<_Float16>(__uint_as_float(u & 0xffff0000u))};
}

TS_DEVICE dev::u32x4 expand_e4m3_8(uint32_t lo, uint32_t hi) {
  dev::u32x4 o;
  const uint32_t words[2] = {lo, hi};
#pragma unroll
  for (int w = 0; w < 2; ++w) {
    const uint32_t u = words[w];
    const float f0 = e4m3fn_f(u & 0xffu);
    const float f1 = e4m3fn_f((u >> 8) & 0xffu);
    const float f2 = e4m3fn_f((u >> 16) & 0xffu);
    const float f3 = e4m3fn_f((u >> 24) & 0xffu);
    o[2 * w] = (__float_as_uint(f0) >> 16) | (__float_as_uint(f1) & 0xffff0000u);
    o[2 * w + 1] = (__float_as_uint(f2) >> 16) | (__float_as_uint(f3) & 0xffff0000u);
  }
  return o;
}

struct GemvParams {
  const uint8_t* w;
  const uint8_t* w_up;
  int n;
  int k;
  const uint16_t* x;
  int ldx;
  int nb;
  void* y;
  dev::DType y_type;
  int ldy;
  const void* residual;
  int ld_residual;
  nvfp4_detail::Segments seg;
  nvfp4_detail::Segments seg_up;
  const float* row_scale;
  const float* row_scale_up;
  int ks_shift;
  int glu;
};

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / TS_WARP_SIZE;

// One warp (or 2^ks_shift warps splitting K) computes one output row (or one gate+up pair with glu).
// Each lane reads 16 contiguous E4M3 bytes per step (512 inputs/warp/step) with 2-stage prefetch and fdot2.
template <int B>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) fp8_gemv_kernel(GemvParams p) {
  TS_SHARED float part[kWarps][B];
  const int lane = static_cast<int>(ts_lane());
  const int warp = static_cast<int>(ts_warp());
  const int ks = 1 << p.ks_shift;
  const int kslice = warp & (ks - 1);
  const int unit = warp >> p.ks_shift;
  const int units = kWarps >> p.ks_shift;
  const int mat = p.glu ? (unit & 1) : 0;
  const int outs = p.glu ? (units / 2) : units;
  const int row = static_cast<int>(ts_block_x()) * outs + (p.glu ? (unit >> 1) : unit);
  if (p.ks_shift == 0 && !p.glu && row >= p.n) return;
  const int live_row = row < p.n ? row : p.n - 1;

  const uint8_t* wrow = (mat ? p.w_up : p.w) + static_cast<size_t>(live_row) * p.k;
  const int total_vec16 = p.k / 16;  // k is a multiple of 64
  const int per_slice = (total_vec16 + ks - 1) >> p.ks_shift;
  const int beg = kslice * per_slice;
  const int end = min(total_vec16, beg + per_slice);

  const uint16_t* xrow[B];
#pragma unroll
  for (int b = 0; b < B; ++b) xrow[b] = p.x + static_cast<size_t>(b < p.nb ? b : p.nb - 1) * p.ldx;

  float acc0[B], acc1[B];
#pragma unroll
  for (int b = 0; b < B; ++b) acc0[b] = acc1[b] = 0.0f;

  int v = beg + lane;
  if (v < end) {
    dev::u32x4 w_cur = reinterpret_cast<const dev::u32x4*>(wrow)[v];
    for (; v < end; v += TS_WARP_SIZE) {
      const int vn = v + TS_WARP_SIZE;
      dev::u32x4 w_nxt;
      if (vn < end) w_nxt = reinterpret_cast<const dev::u32x4*>(wrow)[vn];
      half2_t wh[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) e4m3x4_to_h2(w_cur[i], &wh[2 * i], &wh[2 * i + 1]);
#pragma unroll
      for (int b = 0; b < B; ++b) {
        const dev::u32x4 x0 = reinterpret_cast<const dev::u32x4*>(xrow[b])[2 * v];
        const dev::u32x4 x1 = reinterpret_cast<const dev::u32x4*>(xrow[b])[2 * v + 1];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          acc0[b] = __builtin_amdgcn_fdot2(bf16x2_to_h2(x0[i]), wh[i], acc0[b], false);
          acc1[b] = __builtin_amdgcn_fdot2(bf16x2_to_h2(x1[i]), wh[4 + i], acc1[b], false);
        }
      }
      w_cur = w_nxt;
    }
  }

  if (p.ks_shift == 0 && !p.glu) {
    const float sc = 256.0f * (p.row_scale ? p.row_scale[row] : nvfp4_detail::segment_scale(p.seg, row));
#pragma unroll
    for (int b = 0; b < B; ++b) {
      if (b >= p.nb) break;
      float vsum = ts_warp_sum(acc0[b] + acc1[b]);
      if (lane == 0) {
        float val = vsum * sc;
        if (p.residual) val += dev::load_elem(p.y_type, p.residual, static_cast<size_t>(b) * p.ld_residual + row);
        dev::store_elem(p.y_type, p.y, static_cast<size_t>(b) * p.ldy + row, val);
      }
    }
    return;
  }

#pragma unroll
  for (int b = 0; b < B; ++b) {
    float s = ts_warp_sum(acc0[b] + acc1[b]);
    if (lane == 0) part[warp][b] = s;
  }
  ts_barrier();

  if (kslice != 0 || mat != 0 || lane != 0 || row >= p.n) return;
  const float sc = 256.0f * (p.row_scale ? p.row_scale[row] : nvfp4_detail::segment_scale(p.seg, row));
  const float su = p.glu ? (256.0f * (p.row_scale_up ? p.row_scale_up[row] : nvfp4_detail::segment_scale(p.seg_up, row))) : 0.0f;
#pragma unroll
  for (int b = 0; b < B; ++b) {
    if (b >= p.nb) break;
    float vsum = 0.0f;
    for (int j = 0; j < ks; ++j) vsum += part[warp + j][b];
    float val = vsum * sc;
    if (p.glu) {
      float u = 0.0f;
      for (int j = 0; j < ks; ++j) u += part[warp + ks + j][b];
      val = dev::silu(val) * (u * su);
    }
    if (p.residual) val += dev::load_elem(p.y_type, p.residual, static_cast<size_t>(b) * p.ld_residual + row);
    dev::store_elem(p.y_type, p.y, static_cast<size_t>(b) * p.ldy + row, val);
  }
}

// Prefill GEMM source policy for gemm_bf16_device.h.
struct GemmParams {
  const uint16_t* x;
  int ldx;
  int m;
  const uint8_t* w;
  const uint8_t* w_up;
  int n;
  int k;
  void* y;
  dev::DType y_type;
  int ldy;
  const void* residual;
  int ld_residual;
  int glu;
  int m_first;
  nvfp4_detail::Segments seg;
  nvfp4_detail::Segments seg_up;
  const float* row_scale;
  const float* row_scale_up;
};

template <class T>
struct Fp8Source {
  using P = GemmParams;
  static constexpr int kVec = T::kKB / 8, kWv = T::kBN * kVec / gemm_detail::kThreads;
  static_assert(kWv >= 1 && kVec % kWv == 0, "a thread's vectors lie in one row");
  int wr, wc;
  const uint8_t* row;
  uint32_t lo[kWv], hi[kWv];
  template <bool GLU>
  TS_DEVICE void init(const P& p, int t, int n0) {
    wr = t * kWv / kVec;
    wc = t * kWv % kVec * 8;
    const int wl = n0 + (GLU ? wr & (T::kBN / 2 - 1) : wr);
    row = (GLU && wr >= T::kBN / 2 ? p.w_up : p.w) + static_cast<size_t>(wl < p.n ? wl : n0) * p.k + wc;
  }
  TS_DEVICE void fetch(int kt) {
    const uint32_t* src = reinterpret_cast<const uint32_t*>(row + kt * T::kKB);
#pragma unroll
    for (int i = 0; i < kWv; ++i) {
      lo[i] = src[2 * i];
      hi[i] = src[2 * i + 1];
    }
  }
  TS_DEVICE void put(dev::u32x4* d) const {
#pragma unroll
    for (int i = 0; i < kWv; ++i) d[i] = expand_e4m3_8(lo[i], hi[i]);
  }
  static TS_DEVICE float finish(const P& p, float sum, int n, bool up) {
    const float* rs = up ? p.row_scale_up : p.row_scale;
    return sum * (rs ? rs[n] : nvfp4_detail::segment_scale(up ? p.seg_up : p.seg, n));
  }
};

Status check_call(const Fp8Args& a) {
  using kernels::dense::DType;
  TS_RETURN_IF_ERROR(check_matrix(a.w, "fp8"));
  if (a.w.format != MatrixFormat::kFP8) return invalid_argument("fp8: matrix is %s", matrix_format_name(a.w.format));
  if (a.glu) {
    TS_RETURN_IF_ERROR(check_matrix(a.w_up, "fp8 up"));
    if (a.w_up.format != MatrixFormat::kFP8 || a.w_up.n != a.w.n || a.w_up.k != a.w.k)
      return invalid_argument("fp8: gate and up must have the same shape and format");
    if (a.residual) return invalid_argument("fp8: no residual with SwiGLU");
  }
  if (!a.x || !a.y || a.tokens <= 0 || reinterpret_cast<uintptr_t>(a.x) % 16 != 0 || a.ldx < a.w.k || a.ldx % 8 != 0 || a.ldy < a.w.n)
    return invalid_argument("fp8: bad arguments");
  if (a.y_type != DType::kBF16 && a.y_type != DType::kF32) return invalid_argument("fp8: output must be bf16 or f32");
  if (a.residual && a.ld_residual < a.w.n) return invalid_argument("fp8: ld_residual %d < %d", a.ld_residual, a.w.n);
  return Status::ok();
}

}  // namespace fp8_detail

Status fp8_gemv(backend::Stream& s, const Fp8Args& a) {
  TS_RETURN_IF_ERROR(fp8_detail::check_call(a));
  if (a.tokens > kFp8GemvMax) return invalid_argument("fp8: %d rows on decode kernel (max %d)", a.tokens, kFp8GemvMax);
  fp8_detail::GemvParams p{};
  p.w = static_cast<const uint8_t*>(a.w.data);
  p.seg = nvfp4_detail::segments_of(a.w);
  p.row_scale = static_cast<const float*>(a.w.scales);
  if (a.glu) {
    p.w_up = static_cast<const uint8_t*>(a.w_up.data);
    p.seg_up = nvfp4_detail::segments_of(a.w_up);
    p.row_scale_up = static_cast<const float*>(a.w_up.scales);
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
  const bool is_strix = std::strcmp(device_arch(s), "gfx1151") == 0;
  p.ks_shift = a.glu ? 1 : (a.w.n >= 4096 ? 0 : (is_strix ? 3 : 2));
  const int outs = (fp8_detail::kWarps >> p.ks_shift) / (a.glu ? 2 : 1);
  const unsigned blocks = static_cast<unsigned>(backend::div_up(a.w.n, outs));
  if (a.tokens == 1) return TS_LAUNCH((fp8_detail::fp8_gemv_kernel<1>), dim3(blocks), dim3(fp8_detail::kThreads), 0, s, p);
  if (a.tokens == 2) return TS_LAUNCH((fp8_detail::fp8_gemv_kernel<2>), dim3(blocks), dim3(fp8_detail::kThreads), 0, s, p);
  if (a.tokens <= 4) return TS_LAUNCH((fp8_detail::fp8_gemv_kernel<4>), dim3(blocks), dim3(fp8_detail::kThreads), 0, s, p);
  return TS_LAUNCH((fp8_detail::fp8_gemv_kernel<8>), dim3(blocks), dim3(fp8_detail::kThreads), 0, s, p);
}

Status fp8_gemm(backend::Stream& s, const Fp8Args& a) {
  TS_RETURN_IF_ERROR(fp8_detail::check_call(a));
  fp8_detail::GemmParams p{};
  p.x = a.x;
  p.ldx = a.ldx;
  p.m = a.tokens;
  p.w = static_cast<const uint8_t*>(a.w.data);
  p.w_up = a.glu ? static_cast<const uint8_t*>(a.w_up.data) : nullptr;
  p.n = a.w.n;
  p.k = a.w.k;
  p.y = a.y;
  p.y_type = a.y_type;
  p.ldy = a.ldy;
  p.residual = a.residual;
  p.ld_residual = a.ld_residual;
  p.glu = a.glu ? 1 : 0;
  p.m_first = static_cast<int64_t>(p.m) * 2 < static_cast<int64_t>(p.n) * (p.glu ? 2 : 1);
  p.seg = nvfp4_detail::segments_of(a.w);
  p.row_scale = static_cast<const float*>(a.w.scales);
  if (a.glu) {
    p.seg_up = nvfp4_detail::segments_of(a.w_up);
    p.row_scale_up = static_cast<const float*>(a.w_up.scales);
  }
  if (p.m <= gemm_detail::SmallTile::kBM && p.k % gemm_detail::SmallTile::kKB == 0)
    return gemm_detail::launch<gemm_detail::SmallTile, dev::RuntimeShape, fp8_detail::Fp8Source<gemm_detail::SmallTile>>(s, p);
  return gemm_detail::launch<gemm_detail::BigTile, dev::RuntimeShape, fp8_detail::Fp8Source<gemm_detail::BigTile>>(s, p);
}

}  // namespace blocks
}  // namespace ts
