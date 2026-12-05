// BF16 x BF16 GEMM for the vision encoder: Y[m][n] = epilogue(sum_k X[m][k] W[n][k]), FP32 accumulation
// in v_wmma_f32_16x16x16_bf16 (operand layouts: kernels/dense/wmma_arch.h).
//
// Tiling: 256 threads (8 warps) per 128 (M) x 128 (N) tile, K step 32. The warps form a 2 x 4 grid; each
// owns 64 x 32 = 4 x 2 WMMA tiles. X and W tiles go through double-buffered LDS (one barrier per K step):
// the global loads of step kt + 1 are issued before the multiply of step kt and stored after it.
// The epilogue applies the bias / GELU / LayerScale-residual rounding chain of the model definition per element.
#include "backend/device_compat.h"
#include "kernels/dense/wmma_arch.h"
#include "vision/bf16.h"
#include "vision/vision_kernels.h"

namespace ts {
namespace vision {
namespace kern {
namespace {

using ts::kernels::dense::wmma::float8_t;
using ts::kernels::dense::wmma::short16_t;
using ts::kernels::dense::wmma::short8_t;
using ts::kernels::dense::wmma::u32x4_t;

constexpr int kThreads = 256;
constexpr int kBM = 128;
constexpr int kBN = 128;
constexpr int kBK = 32;
constexpr int kStride = kBK + 8;  // bf16 per LDS row (80 bytes): rows start on different banks
constexpr int kTilesM = 4;
constexpr int kTilesN = 2;

struct Params {
  const uint16_t* x;
  int ldx;
  int m;
  const uint16_t* w;
  int n;
  int k;
  const uint16_t* bias;
  const uint16_t* gamma;
  uint16_t* y;
  int ldy;
  int epi;
};

TS_DEVICE float gelu(float x) {
  const float u = x * 0.70710678118654752440f;
  const float e = erff(u);
  const float h = 0.5f * x;
  return h * (1.0f + e);
}

TS_DEVICE void store_out(const Params& p, int row, int col, float v) {
  if (row >= p.m) return;
  uint16_t* dst = p.y + static_cast<size_t>(row) * p.ldy + col;
  switch (p.epi) {
    case 0: *dst = f32_to_bf16(v); break;
    case 1: *dst = f32_to_bf16(v + bf16_to_f32(p.bias[col])); break;
    case 2: *dst = f32_to_bf16(gelu(round_bf16(v))); break;
    case 3: *dst = f32_to_bf16(gelu(round_bf16(v + bf16_to_f32(p.bias[col])))); break;
    default: {
      const float t = round_bf16(v + bf16_to_f32(p.bias[col]));
      const float g = round_bf16(bf16_to_f32(p.gamma[col]) * t);
      *dst = f32_to_bf16(bf16_to_f32(*dst) + g);
    }
  }
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) gemm_bf16_kernel(Params p) {
  __shared__ __attribute__((aligned(16))) uint16_t xs[2][kBM * kStride];
  __shared__ __attribute__((aligned(16))) uint16_t ws[2][kBN * kStride];
  const int t = static_cast<int>(ts_thread_x());
  const int lane = t & 31, warp = t >> 5;
  const int n0 = static_cast<int>(ts_block_x()) * kBN;
  const int m0 = static_cast<int>(ts_block_y()) * kBM;
  const int wm = (warp >> 2) * 64, wn = (warp & 3) * 32;

  // Each thread loads 16 bf16 of X and 16 of W per K step: row t / 2, columns (t & 1) * 16.
  const int lr = t >> 1, lc = (t & 1) * 16;
  const int xm = m0 + lr;
  const bool xvalid = xm < p.m;
  const u32x4_t* xsrc = reinterpret_cast<const u32x4_t*>(p.x + static_cast<size_t>(xvalid ? xm : 0) * p.ldx + lc);
  const u32x4_t* wsrc = reinterpret_cast<const u32x4_t*>(p.w + static_cast<size_t>(n0 + lr) * p.k + lc);
  const u32x4_t zero = u32x4_t{0, 0, 0, 0};
  u32x4_t sx0, sx1, sw0, sw1;
  auto load = [&](int kt) {
    const int o = kt * (kBK / 8);
    sx0 = xvalid ? xsrc[o] : zero;
    sx1 = xvalid ? xsrc[o + 1] : zero;
    sw0 = wsrc[o];
    sw1 = wsrc[o + 1];
  };
  auto store = [&](int buf) {
    u32x4_t* xd = reinterpret_cast<u32x4_t*>(&xs[buf][lr * kStride + lc]);
    u32x4_t* wd = reinterpret_cast<u32x4_t*>(&ws[buf][lr * kStride + lc]);
    xd[0] = sx0;
    xd[1] = sx1;
    wd[0] = sw0;
    wd[1] = sw1;
  };

  float8_t acc[kTilesM * kTilesN];
#pragma unroll
  for (int i = 0; i < kTilesM * kTilesN; ++i) acc[i] = float8_t{0, 0, 0, 0, 0, 0, 0, 0};

  const int ktiles = p.k / kBK;
  load(0);
  store(0);
  ts_barrier();
  for (int kt = 0; kt < ktiles; ++kt) {
    const int buf = kt & 1;
    if (kt + 1 < ktiles) load(kt + 1);
    const uint16_t* xb = xs[buf];
    const uint16_t* wb = ws[buf];
#pragma unroll
    for (int ks = 0; ks < kBK; ks += 16) {
#if defined(TS_WMMA_GFX12) || defined(TS_WMMA_CUDA)
      const int koff = ks + (lane >> 4) * 8;
      short8_t a[kTilesM], b[kTilesN];
#pragma unroll
      for (int i = 0; i < kTilesM; ++i) a[i] = *reinterpret_cast<const short8_t*>(xb + (wm + i * 16 + (lane & 15)) * kStride + koff);
#pragma unroll
      for (int j = 0; j < kTilesN; ++j) b[j] = *reinterpret_cast<const short8_t*>(wb + (wn + j * 16 + (lane & 15)) * kStride + koff);
#pragma unroll
      for (int i = 0; i < kTilesM; ++i)
#pragma unroll
        for (int j = 0; j < kTilesN; ++j) {
#if defined(TS_WMMA_CUDA)
          acc[i * kTilesN + j] = ts_wmma_bf16_16x16x16(a[i], b[j], acc[i * kTilesN + j]);
#else
          acc[i * kTilesN + j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a[i], b[j], acc[i * kTilesN + j]);
#endif
        }
#elif defined(TS_WMMA_GFX11)
      short16_t a[kTilesM], b[kTilesN];
#pragma unroll
      for (int i = 0; i < kTilesM; ++i) {
        const uint16_t* src = xb + (wm + i * 16 + (lane & 15)) * kStride + ks;
        const short8_t lo = *reinterpret_cast<const short8_t*>(src), hi = *reinterpret_cast<const short8_t*>(src + 8);
        a[i] = __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
      }
#pragma unroll
      for (int j = 0; j < kTilesN; ++j) {
        const uint16_t* src = wb + (wn + j * 16 + (lane & 15)) * kStride + ks;
        const short8_t lo = *reinterpret_cast<const short8_t*>(src), hi = *reinterpret_cast<const short8_t*>(src + 8);
        b[j] = __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
      }
#pragma unroll
      for (int i = 0; i < kTilesM; ++i)
#pragma unroll
        for (int j = 0; j < kTilesN; ++j)
          acc[i * kTilesN + j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[i], b[j], acc[i * kTilesN + j]);
#else
      (void)xb;
      (void)wb;
#endif
    }
    if (kt + 1 < ktiles) store(buf ^ 1);
    ts_barrier();
  }

#pragma unroll
  for (int i = 0; i < kTilesM; ++i)
#pragma unroll
    for (int j = 0; j < kTilesN; ++j) {
      const int col = n0 + wn + j * 16 + (lane & 15);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
#if defined(TS_WMMA_GFX12) || defined(TS_WMMA_CUDA)
        const int row = m0 + wm + i * 16 + 8 * (lane >> 4) + e;
#else
        const int row = m0 + wm + i * 16 + 2 * e + (lane >> 4);
#endif
        store_out(p, row, col, acc[i * kTilesN + j][e]);
      }
    }
}

}  // namespace

Status gemm_bf16(backend::Stream& stream, const GemmArgs& a) {
  if (!a.x || !a.w || !a.y || a.m < 0 || a.n <= 0 || a.k <= 0) return invalid_argument("gemm_bf16: bad arguments");
  if (a.n % kBN != 0 || a.k % kBK != 0) return invalid_argument("gemm_bf16: n %% 128 and k %% 32 must be 0 (n=%d k=%d)", a.n, a.k);
  if (a.ldx % 8 != 0 || a.ldx < a.k || a.ldy < a.n) return invalid_argument("gemm_bf16: bad leading dimensions");
  if ((a.epi == Epi::kBias || a.epi == Epi::kBiasGelu || a.epi == Epi::kBiasScaleResidual) && !a.bias)
    return invalid_argument("gemm_bf16: epilogue needs a bias");
  if (a.epi == Epi::kBiasScaleResidual && !a.gamma) return invalid_argument("gemm_bf16: epilogue needs gamma");
  if (a.m == 0) return Status::ok();
  Params p{a.x, a.ldx, a.m, a.w, a.n, a.k, a.bias, a.gamma, a.y, a.ldy, static_cast<int>(a.epi)};
  const dim3 grid(a.n / kBN, (a.m + kBM - 1) / kBM);
  return TS_LAUNCH(gemm_bf16_kernel, grid, dim3(kThreads), 0, stream, p);
}

}  // namespace kern
}  // namespace vision
}  // namespace ts
