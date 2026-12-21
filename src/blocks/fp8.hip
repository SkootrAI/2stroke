// Static-scale FP8 (E4M3FN) decode GEMV and prefill GEMM kernels.
#include "blocks/fp8.h"

#include <atomic>
#include <climits>
#include <cstring>
#include <mutex>
#include <unordered_map>

#include "blocks/decode_copies.h"
#include "blocks/gemm_bf16_device.h"
#include "blocks/moe_topk_device.h"
#include "blocks/nvfp4_device.h"
#include "blocks/qwen4_router_device.h"
#include "core/log.h"
#if defined(TS_DEVICE_HIP) || defined(TS_DEVICE_CUDA)
#include "kernels/dense/gemv_device.h"
#endif

#if defined(TS_DEVICE_CUDA) && defined(TS_HAVE_CUBLASLT)
#include <cublasLt.h>
#endif

namespace ts {
namespace blocks {
namespace fp8_detail {

using half2_t = ts_half2_v;

// On gfx1151 the packed dot can perturb even an exactly representable sum.
// Keep both products in FP32. The register constraint prevents LLVM from
// contracting the two FMAs back to v_dot2acc_f32_f16.
TS_DEVICE float fp8_dot2(half2_t x, half2_t w, float acc) {
#if defined(__gfx1151__)
  float partial = fmaf(float(x[1]), float(w[1]), acc);
  __asm__("" : "+v"(partial));
  return fmaf(float(x[0]), float(w[0]), partial);
#else
  return ts_fdot2(x, w, acc);
#endif
}

// Four E4M3FN bytes -> two half2_t scaled by 2^-8 (exact for all finite codes; caller multiplies by 256 once).
TS_DEVICE void e4m3x4_to_h2(uint32_t u, half2_t* h0, half2_t* h1) {
#if defined(__HIP_DEVICE_COMPILE__)
  const uint32_t p0 = __builtin_amdgcn_perm(0u, u, 0x0c010c00u);
  const uint32_t p1 = __builtin_amdgcn_perm(0u, u, 0x0c030c02u);
  const uint32_t lo = ((p0 & 0x007f007fu) << 7) | ((p0 & 0x00800080u) << 8);
  const uint32_t hi = ((p1 & 0x007f007fu) << 7) | ((p1 & 0x00800080u) << 8);
#else
  const uint32_t lo = ((u & 0x7fu) << 7) | ((u & 0x80u) << 8) | ((u & 0x7f00u) << 15) | ((u & 0x8000u) << 16);
  const uint32_t hi = ((u & 0x7f0000u) >> 9) | ((u & 0x800000u) >> 8) | ((u & 0x7f000000u) >> 1) | (u & 0x80000000u);
#endif
  *h0 = ts_bit_cast<half2_t>(lo);
  *h1 = ts_bit_cast<half2_t>(hi);
}

TS_DEVICE half2_t bf16x2_to_h2(uint32_t u) {
#if defined(__HIP_DEVICE_COMPILE__)
  return ts_bit_cast<half2_t>(__builtin_amdgcn_cvt_pkrtz(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u)));
#else
  return half2_t{static_cast<ts_f16>(ts_float_to_half(__uint_as_float(u << 16))),
                 static_cast<ts_f16>(ts_float_to_half(__uint_as_float(u & 0xffff0000u)))};
#endif
}

TS_DEVICE void fp8_issue_before(dev::u32x4& q) {
#if defined(__HIP_DEVICE_COMPILE__)
  __asm__ volatile("" : "+v"(q) : : "memory");
#else
  (void)q;
#endif
}

TS_HOST_DEVICE constexpr int fp8_first_step(int row_id, int kslice, int nsteps) {
  return static_cast<int>(((static_cast<uint32_t>(row_id) * 8u + static_cast<uint32_t>(kslice)) * 2654435761u) >> 16) %
         nsteps;
}

constexpr bool fp8_turned() {
#if defined(__gfx1151__)
  return true;
#else
  return false;
#endif
}

// Expand 8 E4M3FN bytes -> 8 BF16 values scaled by 2^-8 (exact; caller multiplies accumulated sum by 256 once).
TS_DEVICE dev::u32x4 expand_e4m3_8(uint32_t lo, uint32_t hi) {
  dev::u32x4 o;
  half2_t h0, h1, h2, h3;
  e4m3x4_to_h2(lo, &h0, &h1);
  e4m3x4_to_h2(hi, &h2, &h3);
  const half2_t hs[4] = {h0, h1, h2, h3};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t bits = ts_bit_cast<uint32_t>(hs[i]);
    const float f0 = ts_half_to_float(ts_bit_cast<ts_half>(static_cast<uint16_t>(bits & 0xffffu)));
    const float f1 = ts_half_to_float(ts_bit_cast<ts_half>(static_cast<uint16_t>(bits >> 16)));
#if defined(__HIP_DEVICE_COMPILE__)
    o[i] = __builtin_amdgcn_perm(__float_as_uint(f1), __float_as_uint(f0), 0x07060302u);
#else
    o[i] = (__float_as_uint(f0) >> 16) | (__float_as_uint(f1) & 0xffff0000u);
#endif
  }
  return o;
}

TS_DEVICE float apply_sq_relu_clamp(float val, float clamp) {
  if (clamp > 0.0f) {
    const float v = (val > 0.0f) ? (clamp * tanhf(val / clamp)) : 0.0f;
    return v * v;
  }
  return val;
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
  float sq_relu_clamp;
};

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / TS_WARP_SIZE;

// One warp (or 2^ks_shift warps splitting K) computes one output row (or one gate+up pair with glu).
// Each lane reads 16 contiguous E4M3 bytes per step (512 inputs/warp/step) with 2-stage prefetch and fdot2.
template <int B, bool USE_NT = false>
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

  const int span = end - beg;
  const int nfull = span >> 5;
  constexpr bool kTurned = fp8_turned();
  const int turn = (kTurned && nfull > 1) ? fp8_first_step(live_row, kslice, nfull) : 0;
  auto load_w = [&](int v_idx) -> dev::u32x4 {
#if defined(TS_DEVICE_CUDA)
    const uint4 w0 = __ldcs(reinterpret_cast<const uint4*>(wrow) + v_idx);
    return dev::u32x4{w0.x, w0.y, w0.z, w0.w};
#else
    return USE_NT ? ts_nt_load(reinterpret_cast<const dev::u32x4*>(wrow) + v_idx)
                  : reinterpret_cast<const dev::u32x4*>(wrow)[v_idx];
#endif
  };
  auto step_v = [&](int it) -> int {
    int st = it;
    if constexpr (kTurned) {
      st += turn;
      if (st >= nfull) st -= nfull;
    }
    return beg + (st << 5) + lane;
  };
  if (nfull > 0) {
    int v_cur = step_v(0);
    dev::u32x4 w_cur = load_w(v_cur);
    for (int it = 0; it < nfull; ++it) {
      int v_nxt = v_cur;
      dev::u32x4 w_nxt = {};
      if (it + 1 < nfull) {
        v_nxt = step_v(it + 1);
        w_nxt = load_w(v_nxt);
      }
      fp8_issue_before(w_cur);
      half2_t wh[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) e4m3x4_to_h2(w_cur[i], &wh[2 * i], &wh[2 * i + 1]);
#pragma unroll
      for (int b = 0; b < B; ++b) {
        const dev::u32x4 x0 = reinterpret_cast<const dev::u32x4*>(xrow[b])[2 * v_cur];
        const dev::u32x4 x1 = reinterpret_cast<const dev::u32x4*>(xrow[b])[2 * v_cur + 1];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          acc0[b] = fp8_dot2(bf16x2_to_h2(x0[i]), wh[i], acc0[b]);
          acc1[b] = fp8_dot2(bf16x2_to_h2(x1[i]), wh[4 + i], acc1[b]);
        }
      }
      v_cur = v_nxt;
      w_cur = w_nxt;
    }
  }
  const int v_tail = beg + (nfull << 5) + lane;
  if (v_tail < end) {
    dev::u32x4 w_cur = load_w(v_tail);
    half2_t wh[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) e4m3x4_to_h2(w_cur[i], &wh[2 * i], &wh[2 * i + 1]);
#pragma unroll
    for (int b = 0; b < B; ++b) {
      const dev::u32x4 x0 = reinterpret_cast<const dev::u32x4*>(xrow[b])[2 * v_tail];
      const dev::u32x4 x1 = reinterpret_cast<const dev::u32x4*>(xrow[b])[2 * v_tail + 1];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc0[b] = fp8_dot2(bf16x2_to_h2(x0[i]), wh[i], acc0[b]);
        acc1[b] = fp8_dot2(bf16x2_to_h2(x1[i]), wh[4 + i], acc1[b]);
      }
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
        val = apply_sq_relu_clamp(val, p.sq_relu_clamp);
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
    if (!p.glu) val = apply_sq_relu_clamp(val, p.sq_relu_clamp);
    dev::store_elem(p.y_type, p.y, static_cast<size_t>(b) * p.ldy + row, val);
  }
}

// Multi-block split-K FP8 GEMV for small-N wide-K projections (e.g. hyper_connection inject [4, 8192]):
// grid = (n, kSplits), block = 256 threads -> saturates all 64 CUs on R9700 / SMs on Blackwell.
[[maybe_unused]] constexpr int kSplitKMaxN = 64;
[[maybe_unused]] constexpr int kSplitKMaxB = kFp8GemvMax;
[[maybe_unused]] constexpr int kSplitKSlices = 16;

float* get_fp8_splitk_scratch() {
  static std::mutex mu;
  static std::unordered_map<int, float*> per_dev;
  int dev = 0;
#if defined(TS_DEVICE_CUDA)
  if (cudaGetDevice(&dev) != cudaSuccess) return nullptr;
#else
  if (hipGetDevice(&dev) != hipSuccess) return nullptr;
#endif
  std::lock_guard<std::mutex> lk(mu);
  auto it = per_dev.find(dev);
  if (it != per_dev.end()) return it->second;
  const size_t bytes = static_cast<size_t>(kSplitKMaxN * kSplitKMaxB) * sizeof(float);
  void* ptr = nullptr;
#if defined(TS_DEVICE_CUDA)
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  const cudaError_t ex_err = cudaThreadExchangeStreamCaptureMode(&mode);
  if (ex_err != cudaSuccess) {
    TS_LOG_WARN("fp8 get_splitk_scratch: cudaThreadExchangeStreamCaptureMode enter failed: %s",
                cudaGetErrorString(ex_err));
  }
  const cudaError_t alloc_err = cudaMalloc(&ptr, bytes);
  if (alloc_err != cudaSuccess) {
    TS_LOG_WARN("fp8 get_splitk_scratch: cudaMalloc(%zu) failed: %s", bytes, cudaGetErrorString(alloc_err));
    ptr = nullptr;
  }
  if (ex_err == cudaSuccess) {
    const cudaError_t res_err = cudaThreadExchangeStreamCaptureMode(&mode);
    if (res_err != cudaSuccess) {
      TS_LOG_WARN("fp8 get_splitk_scratch: cudaThreadExchangeStreamCaptureMode restore failed: %s",
                  cudaGetErrorString(res_err));
    }
  }
#else
  hipStreamCaptureMode mode = hipStreamCaptureModeRelaxed;
  const hipError_t ex_err = hipThreadExchangeStreamCaptureMode(&mode);
  if (ex_err != hipSuccess) {
    TS_LOG_WARN("fp8 get_splitk_scratch: hipThreadExchangeStreamCaptureMode enter failed: %s",
                hipGetErrorString(ex_err));
  }
  const hipError_t alloc_err = hipMalloc(&ptr, bytes);
  if (alloc_err != hipSuccess) {
    TS_LOG_WARN("fp8 get_splitk_scratch: hipMalloc(%zu) failed: %s", bytes, hipGetErrorString(alloc_err));
    ptr = nullptr;
  }
  if (ex_err == hipSuccess) {
    const hipError_t res_err = hipThreadExchangeStreamCaptureMode(&mode);
    if (res_err != hipSuccess) {
      TS_LOG_WARN("fp8 get_splitk_scratch: hipThreadExchangeStreamCaptureMode restore failed: %s",
                  hipGetErrorString(res_err));
    }
  }
#endif
  float* fp = static_cast<float*>(ptr);
  if (fp) per_dev[dev] = fp;
  return fp;
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) fp8_gemv_splitk_zero_kernel(float* scratch, int total) {
  const int idx = static_cast<int>(ts_block_x() * ts_block_dim_x() + ts_thread_x());
  if (idx < total) scratch[idx] = 0.0f;
}

template <int B>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) fp8_gemv_splitk_kernel(GemvParams p, float* scratch, int k_splits) {
  TS_SHARED float part[kWarps][B];
  const int row = static_cast<int>(ts_block_x());
  const int split = static_cast<int>(ts_block_y());
  if (row >= p.n) return;
  const int lane = static_cast<int>(ts_lane());
  const int warp = static_cast<int>(ts_warp());

  const uint8_t* wrow = p.w + static_cast<size_t>(row) * p.k;
  const int total_vec16 = p.k / 16;
  const int per_split = (total_vec16 + k_splits - 1) / k_splits;
  const int s_beg = split * per_split;
  const int s_end = min(total_vec16, s_beg + per_split);

  const uint16_t* xrow[B];
#pragma unroll
  for (int b = 0; b < B; ++b) xrow[b] = p.x + static_cast<size_t>(b < p.nb ? b : p.nb - 1) * p.ldx;

  float acc0[B], acc1[B];
#pragma unroll
  for (int b = 0; b < B; ++b) acc0[b] = acc1[b] = 0.0f;

  const int tid = static_cast<int>(ts_thread_x());
  for (int v = s_beg + tid; v < s_end; v += kThreads) {
#if defined(TS_DEVICE_CUDA)
    const uint4 w0 = __ldcs(reinterpret_cast<const uint4*>(wrow) + v);
    const dev::u32x4 w_cur{w0.x, w0.y, w0.z, w0.w};
#else
    const dev::u32x4 w_cur = reinterpret_cast<const dev::u32x4*>(wrow)[v];
#endif
    half2_t wh[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) e4m3x4_to_h2(w_cur[i], &wh[2 * i], &wh[2 * i + 1]);
#pragma unroll
    for (int b = 0; b < B; ++b) {
      const dev::u32x4 x0 = reinterpret_cast<const dev::u32x4*>(xrow[b])[2 * v];
      const dev::u32x4 x1 = reinterpret_cast<const dev::u32x4*>(xrow[b])[2 * v + 1];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc0[b] = fp8_dot2(bf16x2_to_h2(x0[i]), wh[i], acc0[b]);
        acc1[b] = fp8_dot2(bf16x2_to_h2(x1[i]), wh[4 + i], acc1[b]);
      }
    }
  }
#pragma unroll
  for (int b = 0; b < B; ++b) {
    const float ws = ts_warp_sum(acc0[b] + acc1[b]);
    if (lane == 0) part[warp][b] = ws;
  }
  ts_barrier();
  if (warp == 0 && lane < B && lane < p.nb) {
    float vsum = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) vsum += part[w][lane];
    atomicAdd(&scratch[lane * p.n + row], vsum);
  }
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) fp8_gemv_splitk_finish_kernel(GemvParams p, float* scratch) {
  const int idx = static_cast<int>(ts_block_x() * ts_block_dim_x() + ts_thread_x());
  const int total = p.nb * p.n;
  if (idx >= total) return;
  const int b = idx / p.n;
  const int row = idx - b * p.n;
  const float vsum = scratch[idx];
  scratch[idx] = 0.0f;  // self-zero for next call
  const float sc = 256.0f * (p.row_scale ? p.row_scale[row] : nvfp4_detail::segment_scale(p.seg, row));
  float val = vsum * sc;
  if (p.residual) val += dev::load_elem(p.y_type, p.residual, static_cast<size_t>(b) * p.ld_residual + row);
  val = apply_sq_relu_clamp(val, p.sq_relu_clamp);
  dev::store_elem(p.y_type, p.y, static_cast<size_t>(b) * p.ldy + row, val);
}

#if !defined(TS_DEVICE_CUDA)
TS_DEVICE float fp8_halfwarp_sum(float v) {
#pragma unroll
  for (int m = 8; m > 0; m >>= 1) v += ts_shfl_xor(v, m);
  return v;
}

// Single-kernel tiny-N FP8 GEMV for ROCm (1 block of 256 threads per output row, zero atomics, zero scratch).
template <int B, bool USE_NT>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) fp8_gemv_tiny_n_hip_kernel(GemvParams p) {
  TS_SHARED float part[kWarps][B];
  const int row = static_cast<int>(ts_block_x());
  if (row >= p.n) return;
  const int tid = static_cast<int>(ts_thread_x());
  const int lane = static_cast<int>(ts_lane());
  const int warp = static_cast<int>(ts_warp());

  const uint8_t* wrow = p.w + static_cast<size_t>(row) * p.k;
  const int total_vec16 = p.k >> 4;

  const uint16_t* xrow[B];
#pragma unroll
  for (int b = 0; b < B; ++b) xrow[b] = p.x + static_cast<size_t>(b < p.nb ? b : p.nb - 1) * p.ldx;

  float acc[B];
#pragma unroll
  for (int b = 0; b < B; ++b) acc[b] = 0.0f;

  for (int v = tid; v < total_vec16; v += kThreads) {
    const dev::u32x4 wv = USE_NT ? ts_nt_load(reinterpret_cast<const dev::u32x4*>(wrow) + v)
                                 : reinterpret_cast<const dev::u32x4*>(wrow)[v];
    half2_t wh[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) e4m3x4_to_h2(wv[i], &wh[2 * i], &wh[2 * i + 1]);
#pragma unroll
    for (int b = 0; b < B; ++b) {
      const dev::u32x4 x0 = reinterpret_cast<const dev::u32x4*>(xrow[b])[2 * v];
      const dev::u32x4 x1 = reinterpret_cast<const dev::u32x4*>(xrow[b])[2 * v + 1];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc[b] = fp8_dot2(bf16x2_to_h2(x0[i]), wh[i], acc[b]);
        acc[b] = fp8_dot2(bf16x2_to_h2(x1[i]), wh[4 + i], acc[b]);
      }
    }
  }
#pragma unroll
  for (int b = 0; b < B; ++b) {
    const float s = ts_warp_sum(acc[b]);
    if (lane == 0) part[warp][b] = s;
  }
  ts_barrier();
  if (warp == 0 && lane < B && lane < p.nb) {
    float vsum = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) vsum += part[w][lane];
    const float sc = 256.0f * (p.row_scale ? p.row_scale[row] : nvfp4_detail::segment_scale(p.seg, row));
    float val = vsum * sc;
    if (p.residual) val += dev::load_elem(p.y_type, p.residual, static_cast<size_t>(lane) * p.ld_residual + row);
    val = apply_sq_relu_clamp(val, p.sq_relu_clamp);
    dev::store_elem(p.y_type, p.y, static_cast<size_t>(lane) * p.ldy + row, val);
  }
}

// Half-warp FP8 GEMV for k == 256: 16 lanes cover all 256 inputs in 1 vector load, R rows share X.
template <int B, int R, bool USE_NT>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) fp8_gemv_k256_hw_hip_kernel(GemvParams p) {
  const int tid = static_cast<int>(ts_thread_x());
  const int hlane = tid & 15;
  const int hwarp = tid >> 4;
  const int row0 = (static_cast<int>(ts_block_x()) * 16 + hwarp) * R;
  if (row0 >= p.n) return;

  half2_t xh[B][8];
#pragma unroll
  for (int b = 0; b < B; ++b) {
    const uint16_t* xp = p.x + static_cast<size_t>(b < p.nb ? b : p.nb - 1) * p.ldx;
    const dev::u32x4 x0 = reinterpret_cast<const dev::u32x4*>(xp)[2 * hlane];
    const dev::u32x4 x1 = reinterpret_cast<const dev::u32x4*>(xp)[2 * hlane + 1];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      xh[b][i] = bf16x2_to_h2(x0[i]);
      xh[b][4 + i] = bf16x2_to_h2(x1[i]);
    }
  }

  dev::u32x4 wv[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int rr = row0 + r < p.n ? row0 + r : p.n - 1;
    wv[r] = USE_NT ? ts_nt_load(reinterpret_cast<const dev::u32x4*>(p.w + static_cast<size_t>(rr) * 256) + hlane)
                   : reinterpret_cast<const dev::u32x4*>(p.w + static_cast<size_t>(rr) * 256)[hlane];
  }

#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int rr = row0 + r;
    if (rr >= p.n) break;
    fp8_issue_before(wv[r]);
    half2_t wh[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) e4m3x4_to_h2(wv[r][i], &wh[2 * i], &wh[2 * i + 1]);
    const float sc = 256.0f * (p.row_scale ? p.row_scale[rr] : nvfp4_detail::segment_scale(p.seg, rr));
#pragma unroll
    for (int b = 0; b < B; ++b) {
      if (b >= p.nb) break;
      float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc0 = fp8_dot2(xh[b][i], wh[i], acc0);
        acc1 = fp8_dot2(xh[b][4 + i], wh[4 + i], acc1);
      }
      const float vsum = fp8_halfwarp_sum(acc0 + acc1);
      if (hlane == 0) {
        float val = vsum * sc;
        if (p.residual) val += dev::load_elem(p.y_type, p.residual, static_cast<size_t>(b) * p.ld_residual + rr);
        val = apply_sq_relu_clamp(val, p.sq_relu_clamp);
        dev::store_elem(p.y_type, p.y, static_cast<size_t>(b) * p.ldy + rr, val);
      }
    }
  }
}

#if defined(__HIP_DEVICE_COMPILE__)
#define TS_FP8_WAVES(n) __attribute__((amdgpu_waves_per_eu(2, n)))
#else
#define TS_FP8_WAVES(n)
#endif

#if defined(TS_DEVICE_HIP)
// Four 512-byte tiles per vocabulary row. Bit 6 of each byte is usually set.
// Each lane stores the other seven bits in 14 bytes, split into aligned planes.
struct alignas(16) Head7Tile {
  ts_u32x2 first[32];
  uint32_t third[32];
  uint16_t last[32];
};
static_assert(sizeof(Head7Tile) == 448);

struct Head7Chunk {
  dev::u32x4 header;
  ts_u32x2 ab;
  uint32_t c;
  uint16_t tail;
};

TS_DEVICE uint32_t head7_missing(dev::u32x4 packet, unsigned lane, const uint16_t* overflow) {
  const uint32_t active = packet[0], multi = packet[1];
  if (multi == ~0u) return overflow[32 * packet[2] + lane];
  // One nibble for a single missing bit, four for a complete lane mask.
#if defined(__HIP_DEVICE_COMPILE__)
  const unsigned prior = __builtin_amdgcn_mbcnt_lo(active, 0) + 3 * __builtin_amdgcn_mbcnt_lo(multi, 0);
#else
  const unsigned lower = (1u << lane) - 1;
  const unsigned prior = __builtin_popcount(active & lower) + 3 * __builtin_popcount(multi & lower);
#endif
  const unsigned shift = (prior * 4) & 63;  // Trailing inactive lanes may have prior == 16.
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_alignbit)
  const uint32_t lo = __builtin_amdgcn_alignbit(packet[3], packet[2], shift & 31);
  const uint32_t v = (shift & 32) ? packet[3] >> (shift & 31) : lo;
#else
  const uint32_t v = uint32_t(((uint64_t(packet[3]) << 32) | packet[2]) >> shift);
#endif
  const unsigned mask = (multi & (1u << lane)) ? (v & 65535u) : (1u << (v & 15));
  return active & (1u << lane) ? mask : 0;
}

TS_DEVICE uint32_t head7_spread(uint32_t v) { return (v | (v << 12)) & 0x0f0f0f0fu; }

TS_DEVICE dev::u32x4 restore_fp8_bits(ts_u32x2 ab, uint32_t third, uint16_t tail, uint32_t missing) {
  constexpr uint32_t bit = 0x40404040u;
  const uint32_t a = ab[0], b = ab[1], c = third, h = head7_spread(tail);
  const uint32_t d = ((a & bit) >> 6) | ((b & bit) >> 5) | ((c & bit) >> 4) |
                     ((h & 0x07070707u) << 3) | ((h & 0x08080808u) << 4);
  const uint32_t ok = head7_spread(missing ^ 65535u);
  return dev::u32x4{(a & ~bit) | ((ok << 6) & bit), (b & ~bit) | ((ok << 5) & bit),
                    (c & ~bit) | ((ok << 4) & bit), d | ((ok << 3) & bit)};
}

TS_DEVICE dev::u32x4 head7_decode(Head7Chunk chunk, unsigned lane, const uint16_t* overflow) {
  return restore_fp8_bits(chunk.ab, chunk.c, chunk.tail, head7_missing(chunk.header, lane, overflow));
}

// One block. Separate the two BF16 vectors per lane for contiguous reads.
// A fifth tile in the 5120-byte per-forward buffer pads the last prefetch.
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) head7_prepare(const uint16_t* x, void* planes) {
  static_assert(kThreads == 256 && TS_WARP_SIZE == 32);
  const unsigned i = ts_thread_x();
  auto* dst = static_cast<dev::u32x4*>(planes);
  const unsigned src = (i & ~63u) | ((i & 31u) << 1) | ((i >> 5) & 1u);
  dst[i] = reinterpret_cast<const dev::u32x4*>(x)[src];
  if (i < 64) dst[256 + i] = dev::u32x4{};
}

// gfx1151, T1, 248080 x 2048, two complete rows per wave, FP32 output without residual.
template <bool Striped>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) TS_FP8_WAVES(8)
head7_gemv(const void* tiles, const void* packets, const uint16_t* overflow, const void* planes,
           const float* row_scale, float* y) {
  const auto* w = static_cast<const Head7Tile*>(tiles);
  const auto* headers = static_cast<const dev::u32x4*>(packets);
  const auto* x = static_cast<const dev::u32x4*>(planes);
  const unsigned lane = ts_lane();
  unsigned row0 = (ts_block_x() * kWarps + ts_warp()) * 2;
#if defined(__HIP_DEVICE_COMPILE__)
  if constexpr (Striped) row0 = __builtin_amdgcn_readfirstlane(row0);
#endif
  const unsigned turn = fp8_turned() ? fp8_first_step(row0, 0, 4) : 0;
  float scales[2];
  [[maybe_unused]] dev::u32x4 stripe{};
  if constexpr (Striped) {
    scales[0] = row_scale[row0];
    scales[1] = row_scale[row0 + 1];
    // A pair of rows has eight adjacent headers. Read them in one wave load.
    stripe = ts_nt_load(headers + row0 * 4 + (lane & 7));
#if defined(__HIP_DEVICE_COMPILE__)
    __asm__ volatile("" ::: "memory");
#endif
  }
  auto load = [&](unsigned step, Head7Chunk (&chunk)[2]) {
#pragma unroll
    for (unsigned r = 0; r < 2; ++r) {
      const unsigned index = r * 4 + step;
      const unsigned tile = row0 * 4 + index;
      dev::u32x4 packet;
#if defined(__HIP_DEVICE_COMPILE__)
      if constexpr (Striped) {
#pragma unroll
        for (int i = 0; i < 4; ++i) packet[i] = __builtin_amdgcn_readlane(stripe[i], index);
      } else
#endif
      {
        packet = headers[tile];
      }
      const auto& p = w[tile];
      chunk[r] = Head7Chunk{packet, ts_nt_load(&p.first[lane]), ts_nt_load(&p.third[lane]),
                            ts_nt_load(&p.last[lane])};
    }
  };
  dev::u32x4 x0 = x[turn * 64 + lane], x1 = x[turn * 64 + lane + 32];
  Head7Chunk current[2];
  load(turn, current);
  float lo[2] = {}, hi[2] = {};
#pragma unroll 1
  for (unsigned it = 0; it < 4; ++it) {
    Head7Chunk next[2];
    const unsigned step = it < 3 ? ((it + turn + 1) & 3) : 4;
    if (it < 3) load(step, next);
    const dev::u32x4 next0 = x[step * 64 + lane], next1 = x[step * 64 + lane + 32];
    dev::u32x4 weights[2];
#pragma unroll
    for (unsigned r = 0; r < 2; ++r) {
      weights[r] = head7_decode(current[r], lane, overflow);
      fp8_issue_before(weights[r]);
    }
    half2_t xh[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      xh[i] = bf16x2_to_h2(x0[i]);
      xh[4 + i] = bf16x2_to_h2(x1[i]);
    }
#pragma unroll
    for (unsigned r = 0; r < 2; ++r) {
      half2_t wh[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) e4m3x4_to_h2(weights[r][i], &wh[2 * i], &wh[2 * i + 1]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        lo[r] = fp8_dot2(xh[i], wh[i], lo[r]);
        hi[r] = fp8_dot2(xh[4 + i], wh[4 + i], hi[r]);
      }
    }
    if (it == 3) break;
    x0 = next0;
    x1 = next1;
    current[0] = next[0];
    current[1] = next[1];
  }
#pragma unroll
  for (unsigned r = 0; r < 2; ++r) {
    const float scale = 256.0f * (Striped ? scales[r] : row_scale[row0 + r]);
    const float sum = ts_warp_sum(lo[r] + hi[r]);
    if (!lane) y[row0 + r] = sum * scale;
  }
}
#endif


// Multi-row-per-warp X-reusing FP8 GEMV (ks_shift == 0, zero LDS, zero barrier).
template <int B, int R, bool USE_NT, bool EarlyX = false, bool EarlyScale = false, int VerifyK = 0>
TS_DEVICE void fp8_gemv_mr_hip(GemvParams p, int block) {
  const int lane = static_cast<int>(ts_lane());
  const int warp = static_cast<int>(ts_warp());
  const int row0 = (block * kWarps + warp) * R;
  if (row0 >= p.n) return;
  // Issue the per-row scale read before the K loop on complete T1 waves.
  float scales[R];
  if constexpr (EarlyScale) {
    static_assert(B == 1);
#pragma unroll
    for (int r = 0; r < R; ++r) scales[r] = p.row_scale[row0 + r];
#if defined(__HIP_DEVICE_COMPILE__)
    __asm__ volatile("" ::: "memory");
#endif
  }
  const int k = VerifyK ? VerifyK : p.k;

  const uint8_t* wrow[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int rr = (row0 + r < p.n) ? row0 + r : p.n - 1;
    wrow[r] = p.w + static_cast<size_t>(rr) * k;
  }

  const uint16_t* xrow[B];
#pragma unroll
  for (int b = 0; b < B; ++b) xrow[b] = p.x + static_cast<size_t>(b < p.nb ? b : p.nb - 1) * p.ldx;

  float acc0[R][B], acc1[R][B];
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int b = 0; b < B; ++b) acc0[r][b] = acc1[r][b] = 0.0f;

  const int total_vec16 = k >> 4;
  const int nfull = total_vec16 >> 5;
  constexpr bool kTurned = fp8_turned();
  const int turn = (kTurned && nfull > 1) ? fp8_first_step(row0, 0, nfull) : 0;
  auto load_wr = [&](int v_idx, dev::u32x4 dst[R]) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if constexpr (USE_NT)
        dst[r] = ts_nt_load(reinterpret_cast<const dev::u32x4*>(wrow[r]) + v_idx);
      else
        dst[r] = reinterpret_cast<const dev::u32x4*>(wrow[r])[v_idx];
    }
  };
  auto step_v = [&](int it) -> int {
    int st = it;
    if constexpr (kTurned) {
      st += turn;
      if (st >= nfull) st -= nfull;
    }
    return (st << 5) + lane;
  };
  auto compute_mr_step = [&](int v_idx, const dev::u32x4 w_vec[R], bool use_early,
                             const dev::u32x4& e0, const dev::u32x4& e1) {
    if constexpr (B <= 4) {
      half2_t xh[B][8];
#pragma unroll
      for (int b = 0; b < B; ++b) {
        const dev::u32x4 x0 = (EarlyX && use_early && b == 0) ? e0 : reinterpret_cast<const dev::u32x4*>(xrow[b])[2 * v_idx];
        const dev::u32x4 x1 = (EarlyX && use_early && b == 0) ? e1 : reinterpret_cast<const dev::u32x4*>(xrow[b])[2 * v_idx + 1];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          xh[b][i] = bf16x2_to_h2(x0[i]);
          xh[b][4 + i] = bf16x2_to_h2(x1[i]);
        }
      }
#pragma unroll
      for (int r = 0; r < R; ++r) {
        half2_t wh[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) e4m3x4_to_h2(w_vec[r][i], &wh[2 * i], &wh[2 * i + 1]);
#pragma unroll
        for (int b = 0; b < B; ++b) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            acc0[r][b] = fp8_dot2(xh[b][i], wh[i], acc0[r][b]);
            acc1[r][b] = fp8_dot2(xh[b][4 + i], wh[4 + i], acc1[r][b]);
          }
        }
      }
    } else {
      // B=5..8: decode each row's weights once and process x in 4-token sub-batches
      // so xh stays at 32 half2 registers (same as B=4) and avoids VGPR spills.
      half2_t wh[R][8];
#pragma unroll
      for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int i = 0; i < 4; ++i) e4m3x4_to_h2(w_vec[r][i], &wh[r][2 * i], &wh[r][2 * i + 1]);
      }
      half2_t xh[4][8];
#pragma unroll
      for (int bs = 0; bs < 4; ++bs) {
        const dev::u32x4 x0 = reinterpret_cast<const dev::u32x4*>(xrow[bs])[2 * v_idx];
        const dev::u32x4 x1 = reinterpret_cast<const dev::u32x4*>(xrow[bs])[2 * v_idx + 1];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          xh[bs][i] = bf16x2_to_h2(x0[i]);
          xh[bs][4 + i] = bf16x2_to_h2(x1[i]);
        }
      }
#pragma unroll
      for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int bs = 0; bs < 4; ++bs) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            acc0[r][bs] = fp8_dot2(xh[bs][i], wh[r][i], acc0[r][bs]);
            acc1[r][bs] = fp8_dot2(xh[bs][4 + i], wh[r][4 + i], acc1[r][bs]);
          }
        }
      }
      constexpr int rem = B - 4;
#pragma unroll
      for (int bs = 0; bs < rem; ++bs) {
        const dev::u32x4 x0 = reinterpret_cast<const dev::u32x4*>(xrow[4 + bs])[2 * v_idx];
        const dev::u32x4 x1 = reinterpret_cast<const dev::u32x4*>(xrow[4 + bs])[2 * v_idx + 1];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          xh[bs][i] = bf16x2_to_h2(x0[i]);
          xh[bs][4 + i] = bf16x2_to_h2(x1[i]);
        }
      }
#pragma unroll
      for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int bs = 0; bs < rem; ++bs) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            acc0[r][4 + bs] = fp8_dot2(xh[bs][i], wh[r][i], acc0[r][4 + bs]);
            acc1[r][4 + bs] = fp8_dot2(xh[bs][4 + i], wh[r][4 + i], acc1[r][4 + bs]);
          }
        }
      }
    }
  };
  if constexpr (VerifyK != 0) {
    static_assert((B == 3 || B == 4) && R == 2 && (VerifyK == 2048 || VerifyK == 4096));
    // Issue two weight tiles together, then consume them in the original rotated K order.
#pragma unroll 1
    for (int first = 0; first < VerifyK / 512; first += 2) {
      dev::u32x4 weights[2][R];
#pragma unroll
      for (int tile = 0; tile < 2; ++tile) load_wr(step_v(first + tile), weights[tile]);
#if defined(__HIP_DEVICE_COMPILE__)
      __asm__ volatile("" ::: "memory");
#endif
#pragma unroll
      for (int tile = 0; tile < 2; ++tile) {
        const int v = step_v(first + tile);
#pragma unroll
        for (int r = 0; r < R; ++r) fp8_issue_before(weights[tile][r]);
        half2_t xh[B][8];
#pragma unroll
        for (int b = 0; b < B; ++b) {
          const auto* ptr = reinterpret_cast<const dev::u32x4*>(xrow[b]) + 2 * v;
          const dev::u32x4 x0 = ptr[0];
          const dev::u32x4 x1 = ptr[1];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            xh[b][i] = bf16x2_to_h2(x0[i]);
            xh[b][4 + i] = bf16x2_to_h2(x1[i]);
          }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
          half2_t wh[8];
#pragma unroll
          for (int i = 0; i < 4; ++i) e4m3x4_to_h2(weights[tile][r][i], &wh[2 * i], &wh[2 * i + 1]);
#pragma unroll
          for (int b = 0; b < B; ++b) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              acc0[r][b] = fp8_dot2(xh[b][i], wh[i], acc0[r][b]);
              acc1[r][b] = fp8_dot2(xh[b][4 + i], wh[4 + i], acc1[r][b]);
            }
          }
        }
      }
    }
  } else if (nfull > 0) {
    int v_cur = step_v(0);
    dev::u32x4 w_cur[R];
    load_wr(v_cur, w_cur);
    // Fully expanding K=2048 more than doubles gfx1201 one-row register use.
#pragma unroll 1
    for (int it = 0; it < nfull; ++it) {
      // On wide gfx1201 projections, issue the activation reads before the next weight tile.
      static_assert(!EarlyX || B == 1);
      dev::u32x4 early0 = {}, early1 = {};
      if constexpr (EarlyX) {
        const auto* x = reinterpret_cast<const dev::u32x4*>(xrow[0]) + 2 * v_cur;
        early0 = x[0];
        early1 = x[1];
#if defined(__HIP_DEVICE_COMPILE__)
        __asm__ volatile("" ::: "memory");
#endif
      }
      int v_nxt = v_cur;
      dev::u32x4 w_nxt[R];
      if (it + 1 < nfull) {
        v_nxt = step_v(it + 1);
        load_wr(v_nxt, w_nxt);
      }
#pragma unroll
      for (int r = 0; r < R; ++r) fp8_issue_before(w_cur[r]);
      compute_mr_step(v_cur, w_cur, EarlyX, early0, early1);
      if (it + 1 == nfull) break;
      v_cur = v_nxt;
#pragma unroll
      for (int r = 0; r < R; ++r) w_cur[r] = w_nxt[r];
    }
  }
  const int v_tail = (nfull << 5) + lane;
  if (v_tail < total_vec16) {
    dev::u32x4 w_cur[R];
    load_wr(v_tail, w_cur);
    const dev::u32x4 dummy = {};
    compute_mr_step(v_tail, w_cur, false, dummy, dummy);
  }

#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int rr = row0 + r;
    if (rr >= p.n) break;
    const float sc = 256.0f * (EarlyScale ? scales[r] :
                               (p.row_scale ? p.row_scale[rr] : nvfp4_detail::segment_scale(p.seg, rr)));
#pragma unroll
    for (int b = 0; b < B; ++b) {
      if (b >= p.nb) break;
      const float vsum = ts_warp_sum(acc0[r][b] + acc1[r][b]);
      if (lane == 0) {
        float val = vsum * sc;
        if (p.residual) val += dev::load_elem(p.y_type, p.residual, static_cast<size_t>(b) * p.ld_residual + rr);
        val = apply_sq_relu_clamp(val, p.sq_relu_clamp);
        dev::store_elem(p.y_type, p.y, static_cast<size_t>(b) * p.ldy + rr, val);
      }
    }
  }
}

template <int B, int R, bool USE_NT, bool EarlyX = false, bool EarlyScale = false>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) TS_FP8_WAVES(B == 1 ? 8 : 6) fp8_gemv_mr_hip_kernel(GemvParams p) {
  fp8_gemv_mr_hip<B, R, USE_NT, EarlyX, EarlyScale>(p, static_cast<int>(ts_block_x()));
}

template <int B, int K>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) TS_FP8_WAVES(6) fp8_verify_pair_kernel(GemvParams p) {
  p.nb = B;
  fp8_gemv_mr_hip<B, 2, true, false, false, K>(p, static_cast<int>(ts_block_x()));
}

template <int B, int K>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) TS_FP8_WAVES(6) fp8_verify_lds_kernel(GemvParams p) {
  static_assert((B == 2 || B == 3 || B == 4) && (K == 2048 || K == 3072 || K == 4096) && TS_WARP_SIZE == 32 &&
                kThreads == 256);
  constexpr int R = 2, steps = K / 512, vec = K / 16;
  const int lane = ts_lane(), row0 = (ts_block_x() * (kThreads / 32) + ts_warp()) * R;
  // The CTA reuses each half-rounded X vector across eight waves. Both
  // 8-element halves are stored as contiguous 16-byte-per-lane stripes.
  TS_SHARED dev::u32x4 planes[2 * B * vec];
#pragma unroll
  for (int i = 0; i < 2 * B * vec; i += kThreads) {
    const int id = i + ts_thread_x();
    if (id < 2 * B * vec) {
      const int b = id / (2 * vec), j = id % (2 * vec);
      const auto q = reinterpret_cast<const dev::u32x4*>(p.x + size_t(b) * p.ldx)[j];
      dev::u32x4 h;
#pragma unroll
      for (int k = 0; k < 4; ++k) h[k] = ts_bit_cast<uint32_t>(bf16x2_to_h2(q[k]));
      planes[(2 * b + (j & 1)) * vec + (j >> 1)] = h;
    }
  }
  ts_barrier();
  if (row0 >= p.n) return;
  const int turn = fp8_turned() ? fp8_first_step(row0, 0, steps) : 0;
  float acc0[R][B]{}, acc1[R][B]{};
  const auto* w = reinterpret_cast<const dev::u32x4*>(p.w) + size_t(row0) * vec;
#pragma unroll 1
  for (int first = 0; first < steps; first += 2) {
    dev::u32x4 weights[2][R];
#pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
      int st = first + tile + turn;
      if (st >= steps) st -= steps;
      const int v = st * 32 + lane;
#pragma unroll
      for (int r = 0; r < R; ++r) weights[tile][r] = ts_nt_load(w + r * vec + v);
    }
#if defined(__HIP_DEVICE_COMPILE__)
    __asm__ volatile("" ::: "memory");
#endif
#pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
      int st = first + tile + turn;
      if (st >= steps) st -= steps;
      const int v = st * 32 + lane;
#pragma unroll
      for (int r = 0; r < R; ++r) fp8_issue_before(weights[tile][r]);
      half2_t xh[B][8];
#pragma unroll
      for (int b = 0; b < B; ++b) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const auto q = planes[(2 * b + j) * vec + v];
#pragma unroll
          for (int i = 0; i < 4; ++i) xh[b][j * 4 + i] = ts_bit_cast<half2_t>(q[i]);
        }
      }
#pragma unroll
      for (int r = 0; r < R; ++r) {
        half2_t wh[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) e4m3x4_to_h2(weights[tile][r][i], &wh[2 * i], &wh[2 * i + 1]);
#pragma unroll
        for (int b = 0; b < B; ++b) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            acc0[r][b] = fp8_dot2(xh[b][i], wh[i], acc0[r][b]);
            acc1[r][b] = fp8_dot2(xh[b][4 + i], wh[4 + i], acc1[r][b]);
          }
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int rr = row0 + r;
    const float sc = 256.0f * p.row_scale[rr];
#pragma unroll
    for (int b = 0; b < B; ++b) {
      const float sum = ts_warp_sum(acc0[r][b] + acc1[r][b]);
      if (!lane) {
        float val = sum * sc;
        if (p.residual) val += dev::load_elem(p.y_type, p.residual, size_t(b) * p.ld_residual + rr);
        val = apply_sq_relu_clamp(val, p.sq_relu_clamp);
        dev::store_elem(p.y_type, p.y, size_t(b) * p.ldy + rr, val);
      }
    }
  }
}

// Issue FP8 weights in pairs. Preserve the rotated K order of fp8_gemv_mr_hip.
template <int R, int Steps = 4, bool Cached = false, bool Even = false>
TS_DEVICE void fp8_pair_rows(GemvParams p, int block) {
  static_assert(kThreads == 256 && TS_WARP_SIZE == 32);
  constexpr int Group = 2;
  const int lane = static_cast<int>(ts_lane());
  const int row0 = (block * kWarps + static_cast<int>(ts_warp())) * R;
  // The generic K=4096 kernel rotates both rows from the even row, even when split across waves.
  const int turn = fp8_turned() ? fp8_first_step((Steps == 8 || Even) ? (row0 & ~1) : row0, 0, Steps) : 0;
  const auto* w = reinterpret_cast<const dev::u32x4*>(p.w);
  float acc0[R] = {}, acc1[R] = {};
  float scales[R];
#pragma unroll
  for (int r = 0; r < R; ++r) scales[r] = p.row_scale[row0 + r];
#pragma unroll 1
  for (int first = 0; first < Steps; first += Group) {
    dev::u32x4 weights[Group][R];
#pragma unroll
    for (int tile = 0; tile < Group; ++tile) {
      const int v = ((turn + first + tile) & (Steps - 1)) * 32 + lane;
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const auto* ptr = w + (row0 + r) * (Steps * 32) + v;
        if constexpr (Cached) weights[tile][r] = *ptr;
        else weights[tile][r] = ts_nt_load(ptr);
      }
    }
#if defined(__HIP_DEVICE_COMPILE__)
    __asm__ volatile("" ::: "memory");
#endif
#pragma unroll
    for (int tile = 0; tile < Group; ++tile) {
      const int v_cur = ((turn + first + tile) & (Steps - 1)) * 32 + lane;
      half2_t xh[8];
      const dev::u32x4 x0 = reinterpret_cast<const dev::u32x4*>(p.x)[2 * v_cur];
      const dev::u32x4 x1 = reinterpret_cast<const dev::u32x4*>(p.x)[2 * v_cur + 1];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        xh[i] = bf16x2_to_h2(x0[i]);
        xh[4 + i] = bf16x2_to_h2(x1[i]);
      }
#pragma unroll
      for (int r = 0; r < R; ++r) {
        half2_t wh[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) e4m3x4_to_h2(weights[tile][r][i], &wh[2 * i], &wh[2 * i + 1]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          acc0[r] = fp8_dot2(xh[i], wh[i], acc0[r]);
          acc1[r] = fp8_dot2(xh[4 + i], wh[4 + i], acc1[r]);
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const float vsum = ts_warp_sum(acc0[r] + acc1[r]);
    if (lane == 0)
      dev::store_elem(dev::DType::kBF16, p.y, row0 + r, vsum * (256.0f * scales[r]));
  }
}

template <bool Prefetched = false>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) TS_FP8_WAVES(8)
fp8_out_pair_kernel(GemvParams p) {
  const int block = static_cast<int>(ts_block_x());
  if (block >= 256) return;  // gfx1201 pads the launch to avoid the 256-block cliff.
  if constexpr (Prefetched) {
    static_assert(kOutputPrefetchRows % kWarps == 0 && kOutputPrefetchRows <= 2048);
    if (block < kOutputPrefetchRows / kWarps) return fp8_pair_rows<1, 8, true>(p, block);
  }
  fp8_pair_rows<1, 8>(p, block);
}

template <int R>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) TS_FP8_WAVES(8)
fp8_qkv_pair_kernel(GemvParams p) {
  fp8_pair_rows<R>(p, static_cast<int>(ts_block_x()));
}

template <int ks>
TS_DEVICE void gdn_ab(GemvParams p, const uint16_t* ab, uint16_t* y_ab, int ab_block) {
  constexpr int chunks = 256 / ks;
  const int warp = static_cast<int>(ts_warp());
  const int lane = static_cast<int>(ts_lane());
  const int slice = warp % ks;
  const int row = ab_block * (kWarps / ks) + warp / ks;
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < chunks; i += TS_WARP_SIZE) {
    const int v = slice * chunks + i + lane;
    const dev::u32x4 w = reinterpret_cast<const dev::u32x4*>(ab)[row * 256 + v];
    const dev::u32x4 x = reinterpret_cast<const dev::u32x4*>(p.x)[v];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      sum = fmaf(dev::from_bf16(w[j]), dev::from_bf16(x[j]), sum);
      sum = fmaf(dev::from_bf16(w[j] >> 16), dev::from_bf16(x[j] >> 16), sum);
    }
  }
  TS_SHARED float partial[kWarps];
  const float total = ts_warp_sum(sum);
  if (lane == 0) partial[warp] = total;
  ts_barrier();
  if (slice == 0 && lane == 0) {
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < ks; ++j) acc += partial[warp + j];
    y_ab[row] = static_cast<uint16_t>(dev::to_bf16(acc));
  }
}

// Keep exactly the per-row lane and K-slice order of gemv_device.h. The FP8
// blocks write QKVZ and the remaining blocks write independent A/B rows.
template <bool SplitRows = false>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) TS_FP8_WAVES(8)
fp8_gdn_proj_kernel(GemvParams p, const uint16_t* ab, uint16_t* y_ab) {
  static_assert(kThreads == 256 && TS_WARP_SIZE == 32);
  constexpr int qkvz_blocks = 12288 / kWarps;
  const int block = static_cast<int>(ts_block_x());
  if (block < qkvz_blocks) {
    fp8_pair_rows<1, 4, false, SplitRows>(p, block);
    return;
  }

  // decode_split.h forces KS=8 on gfx1151. gemv.hip auto-selects KS=4 on gfx1201.
  constexpr int ks = SplitRows ? 8 : 4;
  gdn_ab<ks>(p, ab, y_ab, block - qkvz_blocks);
}

TS_DEVICE void rank_router_top8(const uint16_t* logits, int32_t* ids, float* weights, int norm) {
  static_assert(kThreads == 256 && TS_WARP_SIZE == 32);
  const int tid = static_cast<int>(ts_thread_x());
  const int lane = tid & 31;
  TS_SHARED float prob[256], shortlist[64], selected[8];
  TS_SHARED int expert[64], winner[8];

  // Retain topk_warp's eight strided logits per lane and both reduction orders.
  if (tid < 32) {
    float v[8], mx = -FLT_MAX;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float lv = dev::from_bf16(logits[lane + i * 32]);
      v[i] = lv;
      if (lv > mx) mx = lv;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float o = ts_shfl_xor(mx, off);
      if (o > mx) mx = o;
    }
    float esum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float ev = expf(v[i] - mx);
      v[i] = ev;
      esum += ev;
    }
    const float total = ts_warp_sum(esum);
#pragma unroll
    for (int i = 0; i < 8; ++i) prob[lane + i * 32] = moe_detail::router_probability(v[i], total);
  }
  ts_barrier();

  // Each wave ranks its 32 contiguous experts. A local ninth cannot win globally.
  const float mine = prob[tid];
  int local_rank = 0;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1151__)
  // Finite nonnegative probabilities sort by their bits. Break ties in favor
  // of earlier experts without changing the probability used for weighting.
  const uint32_t key = ts_bit_cast<uint32_t>(mine);
#pragma unroll
  for (int i = 0; i < 32; ++i)
    local_rank += (uint32_t(__builtin_amdgcn_readlane(key, i)) + uint32_t(i < lane)) > key;
#else
#pragma unroll
  for (int mask = 1; mask < 32; ++mask) {
    const float other = ts_shfl_xor(mine, mask);
    local_rank += other > mine || (other == mine && (lane ^ mask) < lane);
  }
#endif
  if (local_rank < 8) {
    const int slot = (tid >> 5) * 8 + local_rank;
    shortlist[slot] = mine;
    expert[slot] = tid;
  }
  ts_barrier();

  // Four lanes per candidate. Ties in the shortlist are already in ascending
  // expert order both within a wave and across consecutive waves.
  const int c = tid >> 2;
  const float value = shortlist[c];
  int rank = 0;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const int i = (tid & 3) + 4 * j;
    const float other = shortlist[i];
    rank += other > value || (other == value && i < c);
  }
  rank += ts_shfl_xor(rank, 2);
  rank += ts_shfl_xor(rank, 1);
  if (!(tid & 3) && rank < 8) {
    selected[rank] = value;
    winner[rank] = expert[c];
  }
  ts_barrier();
  if (tid < 8) {
    float w_tot = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) w_tot += selected[k];
    const float scale = (norm && w_tot > 0.0f) ? (1.0f / w_tot) : 1.0f;
    ids[tid] = winner[tid];
    weights[tid] = dev::from_bf16(static_cast<uint16_t>(dev::to_bf16(selected[tid] * scale)));
  }
}

// K512 has exactly one 16-byte vector per lane. Keep two rows per wave,
// non-temporal loads, packed dot order, and the original FP32 warp sum.
TS_DEVICE void router_down_k512(GemvParams p, int block) {
  const int lane = static_cast<int>(ts_lane());
  const int row = (block * kWarps + static_cast<int>(ts_warp())) * 2;
  const auto* w = reinterpret_cast<const dev::u32x4*>(p.w) + row * 32 + lane;
  dev::u32x4 code[2] = {ts_nt_load(w), ts_nt_load(w + 32)};
  float scale[2];
#pragma unroll
  for (int r = 0; r < 2; ++r)
    scale[r] = 256.0f * (p.row_scale ? p.row_scale[row + r] : nvfp4_detail::segment_scale(p.seg, row + r));
  const auto* x = reinterpret_cast<const dev::u32x4*>(p.x) + lane * 2;
  const dev::u32x4 x0 = x[0], x1 = x[1];
  half2_t xh[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    xh[i] = bf16x2_to_h2(x0[i]);
    xh[i + 4] = bf16x2_to_h2(x1[i]);
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    half2_t wh[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) e4m3x4_to_h2(code[r][i], &wh[2 * i], &wh[2 * i + 1]);
    float lo = 0.0f, hi = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      lo = fp8_dot2(xh[i], wh[i], lo);
      hi = fp8_dot2(xh[i + 4], wh[i + 4], hi);
    }
    const float total = ts_warp_sum(lo + hi);
    if (!lane) dev::store_elem(dev::DType::kBF16, p.y, row + r, total * scale[r]);
  }
}

// Each tile stages B x 512 inputs once and projects 16 shared expert rows.
template <int B>
TS_DEVICE void verify_staged_down_tile(GemvParams p, int tile) {
  const int lane = ts_lane(), row = 2 * (tile * 8 + ts_warp());
  const auto* w = reinterpret_cast<const dev::u32x4*>(p.w) + 32 * row + lane;
  const dev::u32x4 code[2] = {ts_nt_load(w), ts_nt_load(w + 32)};
  const int tid = ts_thread_x();
  TS_SHARED dev::u32x4 planes[2 * B][32];
  if (tid < B * 64) {
    const int b = tid / 64, j = tid % 64;
    const auto x = reinterpret_cast<const dev::u32x4*>(p.x + size_t(b) * p.ldx)[j];
    dev::u32x4 h;
#pragma unroll
    for (int i = 0; i < 4; ++i) h[i] = ts_bit_cast<uint32_t>(bf16x2_to_h2(x[i]));
    planes[b * 2 + (j & 1)][j / 2] = h;
  }
  ts_barrier();
  half2_t wh[2][8];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
#pragma unroll
    for (int i = 0; i < 4; ++i) e4m3x4_to_h2(code[r][i], &wh[r][2 * i], &wh[r][2 * i + 1]);
  }
#pragma unroll
  for (int b = 0; b < B; ++b) {
    const dev::u32x4 x0 = planes[2 * b][lane], x1 = planes[2 * b + 1][lane];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      float lo = 0.0f, hi = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        lo = fp8_dot2(ts_bit_cast<half2_t>(x0[i]), wh[r][i], lo);
        hi = fp8_dot2(ts_bit_cast<half2_t>(x1[i]), wh[r][i + 4], hi);
      }
      const float sum = ts_warp_sum(lo + hi);
      if (!lane) {
        const float sc = 256.0f * (p.row_scale ? p.row_scale[row + r] : nvfp4_detail::segment_scale(p.seg, row + r));
        dev::store_elem(dev::DType::kBF16, p.y, size_t(b) * p.ldy + row + r, sum * sc);
      }
    }
  }
}

// The first B blocks select experts. Each remaining block converts its B x 512
// input once, then eight waves share the half-precision vectors for 16 rows.
template <int B>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) TS_FP8_WAVES(6)
verify_staged_router_down_kernel(GemvParams p, const uint16_t* logits, int ld, int32_t* ids, float* weights, int norm) {
  static_assert(kThreads == 256 && TS_WARP_SIZE == 32 && (B == 3 || B == 4));
  const int block = ts_block_x();
  if (block < B) {
    if (ts_thread_x() < 32) moe_detail::topk_warp<true>(logits, ld, ids, weights, B, 256, 8, norm);
    return;
  }
  verify_staged_down_tile<B>(p, block - B);
}

// Four waves select eight experts each in block zero. The first wave packs
// all 32 routes for the existing small-batch gate and down kernels.
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) TS_FP8_WAVES(6)
verify_packed_router_down_kernel(GemvParams p, const uint16_t* logits, int ld, int32_t* ids, float* weights,
                                 int norm, int32_t* offsets, int32_t* slots) {
  static_assert(kThreads == 256 && TS_WARP_SIZE == 32);
  const int block = ts_block_x();
  if (block == 0) {
    TS_SHARED int32_t route[32];
    if (ts_warp() < 4)
      moe_detail::topk_warp<true, true>(logits, ld, route, weights, 4, 256, 8, norm);
    ts_barrier();
    if (ts_warp() == 0) {
      const int lane = ts_lane(), id = route[lane];
      ids[lane] = id;
      // All 32 slots are valid. Intersect eight bit planes to group matching expert IDs.
      unsigned peers = ~0u;
#pragma unroll
      for (int bit = 0; bit < 8; ++bit) {
        const unsigned value = (id >> bit) & 1u;
        const unsigned ones = ts_ballot(value);
        peers &= value ? ones : ~ones;
      }
      const int first = __ffs(static_cast<int>(peers)) - 1;
      const bool leader = first == lane;
      const unsigned leaders = ts_ballot(leader);
      const unsigned lower = (1u << lane) - 1u;
      // Leaders allocate groups in first-seen order. Peer rank preserves slot order.
      const int count = leader ? __popc(peers) : 0;
      int prefix = count;
#pragma unroll
      for (int d = 1; d < 32; d *= 2) {
        const int left = ts_shfl(prefix, (lane + 32 - d) & 31);
        if (lane >= d) prefix += left;
      }
      const int start = ts_shfl(prefix - count, first);
      slots[start + __popc(peers & lower)] = lane;
      if (leader) offsets[1 + __popc(leaders & lower)] = (id << 16) | (start << 8) | count;
      if (!lane) offsets[0] = __popc(leaders);
    }
    return;
  }
  verify_staged_down_tile<4>(p, block - 1);
}

// Block zero selects experts. The other blocks independently project the shared expert.
template <bool Rank>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) fp8_router_down_kernel(GemvParams p, const uint16_t* logits,
                                                                 int32_t* ids, float* weights, int norm) {
  const int block = static_cast<int>(ts_block_x());
  if (block == 0) {
    if constexpr (Rank) {
      rank_router_top8(logits, ids, weights, norm);
    } else if (ts_thread_x() < 32) {
      moe_detail::topk_warp<true>(logits, 256, ids, weights, 1, 256, 8, norm);
    }
    return;
  }
  if constexpr (Rank) {
    router_down_k512(p, block - 1);
  } else {
    p.n = 2048;
    p.k = 512;
    p.nb = 1;
    fp8_gemv_mr_hip<1, 2, true>(p, block - 1);
  }
}

// One extra group converts the routed input once for all 256 gate workgroups.
// Each group writes independent output, so the next launch only needs stream ordering.
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) router_down_gate_kernel(
    GemvParams p, const uint16_t* logits, int32_t* ids, float* weights, int norm,
    const uint16_t* input, uint16_t* planes) {
  static_assert(kThreads == 256 && kWarps == 8);
  const int block = ts_block_x();
  if (block == 0) {
    rank_router_top8(logits, ids, weights, norm);
  } else if (block == 1) {
    // Vector 4 * tile + j becomes plane j, slot tile.
    const int tid = ts_thread_x();
    const int src = (tid & 63) * 4 + (tid >> 6);
    dev::u32x4 v = reinterpret_cast<const dev::u32x4*>(input)[src];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = ts_bit_cast<uint32_t>(bf16x2_to_h2(v[j]));
    reinterpret_cast<dev::u32x4*>(planes)[tid] = v;
  } else {
    router_down_k512(p, block - 2);
  }
}

// Fused gate+up SwiGLU FP8 GEMV: each warp computes both gate and up for one row, reusing X.
template <int B, int KS_SHIFT, bool USE_NT>
TS_DEVICE void fp8_glu_rows(GemvParams p) {
  TS_SHARED float part_g[kWarps][B];
  TS_SHARED float part_u[kWarps][B];
  const int lane = static_cast<int>(ts_lane());
  const int warp = static_cast<int>(ts_warp());
  constexpr int ks = 1 << KS_SHIFT;
  const int kslice = warp & (ks - 1);
  const int unit = warp >> KS_SHIFT;
  constexpr int units = kWarps >> KS_SHIFT;
  const int row = static_cast<int>(ts_block_x()) * units + unit;
  if constexpr (KS_SHIFT == 0) {
    if (row >= p.n) return;
  }
  const int live_row = row < p.n ? row : p.n - 1;

  const uint8_t* wgr = p.w + static_cast<size_t>(live_row) * p.k;
  const uint8_t* wur = p.w_up + static_cast<size_t>(live_row) * p.k;
  const int total_vec16 = p.k >> 4;
  const int per_slice = (total_vec16 + ks - 1) >> KS_SHIFT;
  const int beg = kslice * per_slice;
  const int end = min(total_vec16, beg + per_slice);

  const uint16_t* xrow[B];
#pragma unroll
  for (int b = 0; b < B; ++b) xrow[b] = p.x + static_cast<size_t>(b < p.nb ? b : p.nb - 1) * p.ldx;

  float acc_g[B], acc_u[B];
#pragma unroll
  for (int b = 0; b < B; ++b) acc_g[b] = acc_u[b] = 0.0f;

  const int span = end - beg;
  const int nfull = span >> 5;
  constexpr bool kTurned = fp8_turned();
  const int turn = (kTurned && nfull > 1) ? fp8_first_step(live_row, kslice, nfull) : 0;
  auto load_glu = [&](int v_idx, dev::u32x4& vg_out, dev::u32x4& vu_out) {
    vg_out = USE_NT ? ts_nt_load(reinterpret_cast<const dev::u32x4*>(wgr) + v_idx)
                    : reinterpret_cast<const dev::u32x4*>(wgr)[v_idx];
    vu_out = USE_NT ? ts_nt_load(reinterpret_cast<const dev::u32x4*>(wur) + v_idx)
                    : reinterpret_cast<const dev::u32x4*>(wur)[v_idx];
  };
  auto step_v = [&](int it) -> int {
    int st = it;
    if constexpr (kTurned) {
      st += turn;
      if (st >= nfull) st -= nfull;
    }
    return beg + (st << 5) + lane;
  };
  if (nfull > 0) {
    int v_cur = step_v(0);
    dev::u32x4 vg_cur, vu_cur;
    load_glu(v_cur, vg_cur, vu_cur);
    for (int it = 0; it < nfull; ++it) {
      int v_nxt = v_cur;
      dev::u32x4 vg_nxt = {}, vu_nxt = {};
      if (it + 1 < nfull) {
        v_nxt = step_v(it + 1);
        load_glu(v_nxt, vg_nxt, vu_nxt);
      }
      fp8_issue_before(vg_cur);
      fp8_issue_before(vu_cur);
      half2_t xh[B][8];
#pragma unroll
      for (int b = 0; b < B; ++b) {
        const dev::u32x4 x0 = reinterpret_cast<const dev::u32x4*>(xrow[b])[2 * v_cur];
        const dev::u32x4 x1 = reinterpret_cast<const dev::u32x4*>(xrow[b])[2 * v_cur + 1];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          xh[b][i] = bf16x2_to_h2(x0[i]);
          xh[b][4 + i] = bf16x2_to_h2(x1[i]);
        }
      }
      half2_t hg[8], hu[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        e4m3x4_to_h2(vg_cur[i], &hg[2 * i], &hg[2 * i + 1]);
        e4m3x4_to_h2(vu_cur[i], &hu[2 * i], &hu[2 * i + 1]);
      }
#pragma unroll
      for (int b = 0; b < B; ++b) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc_g[b] = fp8_dot2(xh[b][i], hg[i], acc_g[b]);
          acc_u[b] = fp8_dot2(xh[b][i], hu[i], acc_u[b]);
        }
      }
      v_cur = v_nxt;
      vg_cur = vg_nxt;
      vu_cur = vu_nxt;
    }
  }
  const int v_tail = beg + (nfull << 5) + lane;
  if (v_tail < end) {
    dev::u32x4 vg, vu;
    load_glu(v_tail, vg, vu);
    half2_t xh[B][8];
#pragma unroll
    for (int b = 0; b < B; ++b) {
      const dev::u32x4 x0 = reinterpret_cast<const dev::u32x4*>(xrow[b])[2 * v_tail];
      const dev::u32x4 x1 = reinterpret_cast<const dev::u32x4*>(xrow[b])[2 * v_tail + 1];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        xh[b][i] = bf16x2_to_h2(x0[i]);
        xh[b][4 + i] = bf16x2_to_h2(x1[i]);
      }
    }
    half2_t hg[8], hu[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      e4m3x4_to_h2(vg[i], &hg[2 * i], &hg[2 * i + 1]);
      e4m3x4_to_h2(vu[i], &hu[2 * i], &hu[2 * i + 1]);
    }
#pragma unroll
    for (int b = 0; b < B; ++b) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        acc_g[b] = fp8_dot2(xh[b][i], hg[i], acc_g[b]);
        acc_u[b] = fp8_dot2(xh[b][i], hu[i], acc_u[b]);
      }
    }
  }

  if constexpr (KS_SHIFT == 0) {
    const float sg = 256.0f * (p.row_scale ? p.row_scale[row] : nvfp4_detail::segment_scale(p.seg, row));
    const float su = 256.0f * (p.row_scale_up ? p.row_scale_up[row] : nvfp4_detail::segment_scale(p.seg_up, row));
#pragma unroll
    for (int b = 0; b < B; ++b) {
      if (b >= p.nb) break;
      const float g = ts_warp_sum(acc_g[b]) * sg;
      const float u = ts_warp_sum(acc_u[b]) * su;
      if (lane == 0) dev::store_elem(p.y_type, p.y, static_cast<size_t>(b) * p.ldy + row, dev::silu(g) * u);
    }
    return;
  }

#pragma unroll
  for (int b = 0; b < B; ++b) {
    const float sg = ts_warp_sum(acc_g[b]);
    const float su = ts_warp_sum(acc_u[b]);
    if (lane == 0) {
      part_g[warp][b] = sg;
      part_u[warp][b] = su;
    }
  }
  ts_barrier();
  if (kslice != 0 || lane != 0 || row >= p.n) return;
  const float sg = 256.0f * (p.row_scale ? p.row_scale[row] : nvfp4_detail::segment_scale(p.seg, row));
  const float su = 256.0f * (p.row_scale_up ? p.row_scale_up[row] : nvfp4_detail::segment_scale(p.seg_up, row));
#pragma unroll
  for (int b = 0; b < B; ++b) {
    if (b >= p.nb) break;
    float g = 0.0f, u = 0.0f;
#pragma unroll
    for (int j = 0; j < ks; ++j) {
      g += part_g[warp + j][b];
      u += part_u[warp + j][b];
    }
    dev::store_elem(p.y_type, p.y, static_cast<size_t>(b) * p.ldy + row, dev::silu(g * sg) * (u * su));
  }
}

template <int B, int KS_SHIFT, bool USE_NT>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) fp8_gemv_glu_fused_hip_kernel(GemvParams p) {
  fp8_glu_rows<B, KS_SHIFT, USE_NT>(p);
}

TS_DEVICE float router_bf16_dot8(dev::u32x4 w, dev::u32x4 x, float a) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    a = fmaf(__uint_as_float(w[i] << 16), __uint_as_float(x[i] << 16), a);
    a = fmaf(__uint_as_float(w[i] & 0xffff0000u), __uint_as_float(x[i] & 0xffff0000u), a);
  }
  return a;
}

// One or two 128-thread groups, each reusing X for two adjacent BF16 router rows.
TS_DEVICE void router_row_pairs(const uint16_t* router, const uint16_t* input, uint16_t* logits, int first_row) {
  const int group = ts_thread_x() >> 7, t = ts_thread_x() & 127;
  const int row = first_row + 2 * group;
  const auto* w = reinterpret_cast<const dev::u32x4*>(router) + row * 256 + t;
  const auto* x = reinterpret_cast<const dev::u32x4*>(input) + t;
  const dev::u32x4 w0 = ts_nt_load(w), w1 = ts_nt_load(w + 256);
  const dev::u32x4 w2 = ts_nt_load(w + 128), w3 = ts_nt_load(w + 384);
  const dev::u32x4 x0 = x[0], x1 = x[128];
  float a = router_bf16_dot8(w0, x0, 0.0f);
  float b = router_bf16_dot8(w1, x0, 0.0f);
  a = ts_warp_sum(router_bf16_dot8(w2, x1, a));
  b = ts_warp_sum(router_bf16_dot8(w3, x1, b));
  TS_SHARED float partial[2][8];
  if (!ts_lane()) {
    partial[0][ts_warp()] = a;
    partial[1][ts_warp()] = b;
  }
  ts_barrier();
  if (t < 2) {
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) sum += partial[t][group * 4 + i];
    logits[row + t] = static_cast<uint16_t>(dev::to_bf16(sum));
  }
}

// Pair only rows whose two K slices start at the same respective steps. Each wave can
// then reuse converted activations without changing either row's accumulation order.
// Assign slots on the first row of each pair to keep nearby rows in nearby blocks.
struct GluRowPairs {
  uint32_t words[256];
};

TS_HOST_DEVICE constexpr GluRowPairs make_glu_row_pairs() {
  GluRowPairs pairs{};
  int pending[4] = {-1, -1, -1, -1};
  int count = 0;
  for (int row = 0; row < 512; ++row) {
    const int turns = fp8_first_step(row, 0, 2) | (fp8_first_step(row, 1, 2) << 1);
    int& slot = pending[turns];
    if (slot < 0) {
      slot = count++;
      pairs.words[slot] = row | (turns << 18);
    } else {
      pairs.words[slot] |= row << 9;
      slot = -1;
    }
  }
  return pairs;
}

// An odd bucket would need more than 256 slots and fail constant evaluation.
__constant__ GluRowPairs glu_row_pairs = make_glu_row_pairs();

TS_DEVICE void glu_pair_dot16(dev::u32x4 gate, dev::u32x4 up, const half2_t (&xh)[8], float& ag, float& au) {
  half2_t hg[8], hu[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    e4m3x4_to_h2(gate[i], &hg[2 * i], &hg[2 * i + 1]);
    e4m3x4_to_h2(up[i], &hu[2 * i], &hu[2 * i + 1]);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    ag = fp8_dot2(xh[i], hg[i], ag);
    au = fp8_dot2(xh[i], hu[i], au);
  }
}

TS_DEVICE void glu_pair_load_x(const uint16_t* input, int v, half2_t (&xh)[8]) {
  const auto* x = reinterpret_cast<const dev::u32x4*>(input);
  const dev::u32x4 a = x[2 * v], b = x[2 * v + 1];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    xh[i] = bf16x2_to_h2(a[i]);
    xh[i + 4] = bf16x2_to_h2(b[i]);
  }
}

TS_DEVICE void glu_pair_store(GemvParams p, int row, float g0, float g1, float u0, float u1) {
  const float sg = 256.0f * p.row_scale[row], su = 256.0f * p.row_scale_up[row];
  float g = 0.0f, u = 0.0f;
  g += g0;
  u += u0;
  g += g1;
  u += u1;
  dev::store_elem(p.y_type, p.y, row, dev::silu(g * sg) * (u * su));
}

TS_DEVICE void glu_row_pairs_block(GemvParams p, int block) {
  TS_SHARED float pg[2][4], pu[2][4];
  const int warp = ts_warp(), lane = ts_lane(), slice = warp & 1;
  const uint32_t pair = glu_row_pairs.words[block * 2 + (warp >> 1)];
  const int row[2] = {int(pair & 511), int((pair >> 9) & 511)};
  const int turn = fp8_turned() ? int((pair >> (18 + slice)) & 1) : 0;
  float g[2] = {}, u[2] = {};
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int v = slice * 64 + (turn ^ j) * 32 + lane;
    dev::u32x4 gate[2], up[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int offset = row[r] * 128 + v;
      gate[r] = ts_nt_load(reinterpret_cast<const dev::u32x4*>(p.w) + offset);
      up[r] = ts_nt_load(reinterpret_cast<const dev::u32x4*>(p.w_up) + offset);
    }
    half2_t xh[8];
    glu_pair_load_x(p.x, v, xh);
#pragma unroll
    for (int r = 0; r < 2; ++r)
      glu_pair_dot16(gate[r], up[r], xh, g[r], u[r]);
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const float a = ts_warp_sum(g[r]), b = ts_warp_sum(u[r]);
    if (!lane) {
      pg[r][warp] = a;
      pu[r][warp] = b;
    }
  }
  ts_barrier();
  if (!slice && lane < 2)
    glu_pair_store(p, lane ? row[1] : row[0], pg[lane][warp], pg[lane][warp + 1], pu[lane][warp],
                   pu[lane][warp + 1]);
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(128) fp8_paired_glu_router_kernel(GemvParams p, const uint16_t* router,
                                                                  uint16_t* logits, int ld_logits) {
  static_assert(TS_WARP_SIZE == 32);
  const int block = ts_block_x();
  if (block < 128) {
    glu_row_pairs_block(p, block);
  } else if (block < 256) {
    // 128 threads select group 0, covering one pair with unchanged dot order.
    router_row_pairs(router, p.x, logits, 2 * (block - 128));
  } else {
    qwen4_detail::router_sgate_rows<1, 1>(router, p.x, p.ldx, logits, ld_logits, 1, 257, 2048, 256);
  }
}

// Both projections read p.x. Preserve the original four GLU rows per block and two waves per row.
template <bool Paired>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) fp8_shared_gate_router_kernel(GemvParams p, const uint16_t* router,
                                                                        uint16_t* logits, int ld_logits) {
  static_assert(kThreads == 256 && TS_WARP_SIZE == 32);
  const int block = static_cast<int>(ts_block_x());
  if (block < 128) {
    fp8_glu_rows<1, 1, true>(p);
    return;
  }
  if constexpr (Paired) {
    if (block < 192) {
      router_row_pairs(router, p.x, logits, 4 * (block - 128));
      return;
    }
  }
  // The last block uses the original odd-row handling for the shared gate.
  const int first_row = Paired ? 256 : 2 * (block - 128);
  qwen4_detail::router_sgate_rows<1, 2>(router, p.x, p.ldx, logits, ld_logits, 1, 257, 2048, first_row);
}

// Preserve the two vectors per lane, K rotation and eight-wave reduction of the generic HC projection.
template <int Rows>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) fp8_verify_hc_kernel(GemvParams p) {
  static_assert(kWarps == 8 && TS_WARP_SIZE == 32);
  const int row = ts_block_x(), warp = ts_warp(), lane = ts_lane();
  const int turn = fp8_turned() ? fp8_first_step(row, warp, 2) : 0;
  const int v[2] = {warp * 64 + turn * 32 + lane, warp * 64 + (1 - turn) * 32 + lane};
  const auto* w = reinterpret_cast<const dev::u32x4*>(p.w) + row * 512;
  const auto* x = reinterpret_cast<const dev::u32x4*>(p.x);
  dev::u32x4 weights[2] = {ts_nt_load(w + v[0]), ts_nt_load(w + v[1])};
  const float scale = 256.0f * p.row_scale[row];
  float a[Rows]{}, b[Rows]{};
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    dev::u32x4 lo[Rows], hi[Rows];
#pragma unroll
    for (int t = 0; t < Rows; ++t) {
      lo[t] = x[t * 1024 + 2 * v[j]];
      hi[t] = x[t * 1024 + 2 * v[j] + 1];
    }
    fp8_issue_before(weights[j]);
    half2_t wh[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) e4m3x4_to_h2(weights[j][i], &wh[2 * i], &wh[2 * i + 1]);
#pragma unroll
    for (int t = 0; t < Rows; ++t) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        a[t] = fp8_dot2(bf16x2_to_h2(lo[t][i]), wh[i], a[t]);
        b[t] = fp8_dot2(bf16x2_to_h2(hi[t][i]), wh[i + 4], b[t]);
      }
    }
  }
  TS_SHARED float part[kWarps][Rows];
#pragma unroll
  for (int t = 0; t < Rows; ++t) {
    const float sum = ts_warp_sum(a[t] + b[t]);
    if (!lane) part[warp][t] = sum;
  }
  ts_barrier();
  if (!warp && lane < Rows) {
    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < kWarps; ++i) total += part[i][lane];
    static_cast<uint16_t*>(p.y)[static_cast<size_t>(lane) * p.ldy + row] = static_cast<uint16_t>(dev::to_bf16(total * scale));
  }
}

// The stacked T3 layout projects all 260 rows with the HC reduction.
// With separate matrices the first four blocks keep the tiny-N injection
// kernel's lane assignment and interleaved accumulation order.
template <int Rows, bool Stacked>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) fp8_verify_join_kernel(GemvParams p, uint16_t* logits, int ld) {
  static_assert(kWarps == 8 && TS_WARP_SIZE == 32 && (Rows == 3 || Rows == 4));
  const int block = ts_block_x(), warp = ts_warp(), lane = ts_lane();
  const auto* x = reinterpret_cast<const dev::u32x4*>(p.x);
  TS_SHARED float part[kWarps][Rows];
  if constexpr (!Stacked) {
    if (block < 4) {
      const auto* w = reinterpret_cast<const dev::u32x4*>(p.w_up) + block * 512;
      float acc[Rows]{};
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int v = ts_thread_x() + kThreads * j;
        const auto weight = ts_nt_load(w + v);
        half2_t wh[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) e4m3x4_to_h2(weight[i], &wh[2 * i], &wh[2 * i + 1]);
#pragma unroll
        for (int t = 0; t < Rows; ++t) {
          const auto lo = x[1024 * t + 2 * v], hi = x[1024 * t + 2 * v + 1];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            acc[t] = fp8_dot2(bf16x2_to_h2(lo[i]), wh[i], acc[t]);
            acc[t] = fp8_dot2(bf16x2_to_h2(hi[i]), wh[4 + i], acc[t]);
          }
        }
      }
#pragma unroll
      for (int t = 0; t < Rows; ++t) {
        const float sum = ts_warp_sum(acc[t]);
        if (!lane) part[warp][t] = sum;
      }
      ts_barrier();
      if (!warp && lane < Rows) {
        float total = 0.0f;
#pragma unroll
        for (int i = 0; i < kWarps; ++i) total += part[i][lane];
        const float sc = p.row_scale_up ? p.row_scale_up[block] : nvfp4_detail::segment_scale(p.seg_up, block);
        dev::store_elem(dev::DType::kBF16, logits, lane * ld + block, total * (256.0f * sc));
      }
      return;
    }
  }

  // Issue both activation tiles before decoding the first weight tile.
  const int row = block - (Stacked ? 0 : 4);
  const int turn = fp8_turned() ? fp8_first_step(row, warp, 2) : 0;
  const int v[2] = {warp * 64 + turn * 32 + lane, warp * 64 + (1 - turn) * 32 + lane};
  const auto* w = reinterpret_cast<const dev::u32x4*>(p.w) + row * 512;
  dev::u32x4 weights[2] = {ts_nt_load(w + v[0]), ts_nt_load(w + v[1])};
  const float scale = 256.0f * p.row_scale[row];
  dev::u32x4 lo[2][Rows], hi[2][Rows];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
#pragma unroll
    for (int t = 0; t < Rows; ++t) {
      lo[j][t] = x[t * 1024 + 2 * v[j]];
      hi[j][t] = x[t * 1024 + 2 * v[j] + 1];
    }
  }
  float a[Rows]{}, b[Rows]{};
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    fp8_issue_before(weights[j]);
    half2_t wh[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) e4m3x4_to_h2(weights[j][i], &wh[2 * i], &wh[2 * i + 1]);
#pragma unroll
    for (int t = 0; t < Rows; ++t) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        a[t] = fp8_dot2(bf16x2_to_h2(lo[j][t][i]), wh[i], a[t]);
        b[t] = fp8_dot2(bf16x2_to_h2(hi[j][t][i]), wh[i + 4], b[t]);
      }
    }
  }
#pragma unroll
  for (int t = 0; t < Rows; ++t) {
    const float sum = ts_warp_sum(a[t] + b[t]);
    if (!lane) part[warp][t] = sum;
  }
  ts_barrier();
  if (!warp && lane < Rows) {
    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < kWarps; ++i) total += part[i][lane];
    static_cast<uint16_t*>(p.y)[lane * p.ldy + row] = static_cast<uint16_t>(dev::to_bf16(total * scale));
  }
}

template <int Rows, bool Stacked>
Status launch_verify_join(backend::Stream& s, GemvParams p, uint16_t* logits, int ld) {
  return TS_LAUNCH((fp8_verify_join_kernel<Rows, Stacked>), dim3(260), dim3(kThreads), 0, s, p, logits, ld);
}

// Stacked 256-row HC down and four injection rows. Read two vectors per lane
// together and keep the generic kernel's K traversal and split reduction order.
template <int KS, bool Packed = false, bool Prefetched = false>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) fp8_hc_down_kernel(GemvParams p) {
  static_assert(kThreads == 256 && TS_WARP_SIZE == 32 && (KS == 8 || KS == 2));
  constexpr int steps = 8192 / (16 * 32 * KS);
  const int lane = ts_lane(), warp = ts_warp(), slice = warp % KS;
  const int row = ts_block_x() * (kWarps / KS) + warp / KS;
  const int turn = fp8_turned() ? fp8_first_step(row, slice, steps) : 0;
  const auto* w = reinterpret_cast<const dev::u32x4*>(p.w) + row * 512;
  const auto* x = reinterpret_cast<const dev::u32x4*>(p.x);
  const float scale = 256.0f * p.row_scale[row];
  float a = 0.0f, b = 0.0f;
#pragma unroll 1
  for (int it = 0; it < steps; it += 2) {
    dev::u32x4 weights[2], lo[2], hi[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int v = (slice * steps + ((it + j + turn) & (steps - 1))) * 32 + lane;
      if constexpr (Prefetched) weights[j] = row < kHcPrefetchRows ? w[v] : ts_nt_load(w + v);
      else weights[j] = ts_nt_load(w + v);
      lo[j] = x[2 * v];
      hi[j] = x[2 * v + 1];
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      fp8_issue_before(weights[j]);
      half2_t wh[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) e4m3x4_to_h2(weights[j][i], &wh[2 * i], &wh[2 * i + 1]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        a = fp8_dot2(bf16x2_to_h2(lo[j][i]), wh[i], a);
        b = fp8_dot2(bf16x2_to_h2(hi[j][i]), wh[4 + i], b);
      }
    }
  }
  TS_SHARED float part[kWarps];
  const float sum = ts_warp_sum(a + b);
  if (lane == 0) part[warp] = sum;
  ts_barrier();
  if (lane == 0 && slice == 0) {
    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < KS; ++i) total += part[warp + i];
    uint16_t value = static_cast<uint16_t>(dev::to_bf16(total * scale));
    if constexpr (Packed) {
      static_assert(KS == 8);
      // Match both BF16 roundings in the mixer. Leave the four injection logits unchanged.
      if (row < 256) {
        const float v = dev::from_bf16(value) * 0.25f;
        const float act = dev::from_bf16(dev::to_bf16(dev::silu(v)));
        value = ts_bit_cast<uint16_t>(ts_float_to_half(act));
      }
    }
    static_cast<uint16_t*>(p.y)[row] = value;
  }
}

Status launch_verify_pair(backend::Stream& s, GemvParams p, unsigned blocks) {
  if (p.k == 2048) {
    if (p.nb == 3)
      return TS_LAUNCH((fp8_verify_pair_kernel<3, 2048>), dim3(blocks), dim3(kThreads), 0, s, p);
    return TS_LAUNCH((fp8_verify_pair_kernel<4, 2048>), dim3(blocks), dim3(kThreads), 0, s, p);
  }
  if (p.nb == 3)
    return TS_LAUNCH((fp8_verify_pair_kernel<3, 4096>), dim3(blocks), dim3(kThreads), 0, s, p);
  return TS_LAUNCH((fp8_verify_pair_kernel<4, 4096>), dim3(blocks), dim3(kThreads), 0, s, p);
}

template <int B>
Status launch_fp8_gemv_hip(backend::Stream& s, GemvParams p, bool is_strix, bool prefetched = false) {
  if constexpr (B == 1) {
    if (p.n == 260 && p.k == 8192 && p.nb == 1 && p.row_scale && !p.glu && !p.residual &&
        p.sq_relu_clamp == 0.0f && p.y_type == dev::DType::kBF16) {
      if (is_strix)
        return TS_LAUNCH(fp8_hc_down_kernel<8>, dim3(260), dim3(kThreads), 0, s, p);
      if (std::strcmp(device_arch(s), "gfx1201") == 0)
        return TS_LAUNCH(fp8_hc_down_kernel<2>, dim3(260 / (kWarps / 2)), dim3(kThreads), 0, s, p);
    }
    if (p.nb == 1 && p.n == 2048 && p.k == 4096 && !p.glu && !p.residual && p.sq_relu_clamp == 0.0f &&
        p.row_scale && p.y_type == dev::DType::kBF16) {
      if (is_strix) {
        if (prefetched)
          return TS_LAUNCH((fp8_out_pair_kernel<true>), dim3(256), dim3(kThreads), 0, s, p);
        return TS_LAUNCH(fp8_out_pair_kernel<>, dim3(256), dim3(kThreads), 0, s, p);
      }
      if (std::strcmp(device_arch(s), "gfx1201") == 0)
        return TS_LAUNCH(fp8_out_pair_kernel<>, dim3(257), dim3(kThreads), 0, s, p);
    }
    if (p.nb == 1 && !p.glu && !p.residual && p.sq_relu_clamp == 0.0f && p.row_scale && p.k == 2048) {
      if (p.n == 9216 && p.y_type == dev::DType::kBF16) {
        if (is_strix)
          return TS_LAUNCH((fp8_qkv_pair_kernel<2>), dim3(p.n / (2 * kWarps)), dim3(kThreads), 0, s, p);
        if (std::strcmp(device_arch(s), "gfx1201") == 0)
          return TS_LAUNCH((fp8_qkv_pair_kernel<1>), dim3(p.n / kWarps), dim3(kThreads), 0, s, p);
      }
      if (std::strcmp(device_arch(s), "gfx1201") == 0) {
        if (p.n == 248080 && p.y_type == dev::DType::kF32)
          return TS_LAUNCH((fp8_gemv_mr_hip_kernel<1, 2, true, false, true>),
                           dim3(p.n / (2 * kWarps)), dim3(kThreads), 0, s, p);
        if (p.n == 12288 && p.y_type == dev::DType::kBF16)
          return TS_LAUNCH((fp8_gemv_mr_hip_kernel<1, 1, true, true, true>),
                           dim3(p.n / kWarps), dim3(kThreads), 0, s, p);
      }
    }
  }
  if (is_strix) {
    // Strix Halo (gfx1151, 40 CUs, LPDDR5X + 32 MB MALL):
    // Non-temporal weight loads preserve MALL for activations/KV/PLE; K-staggered 2-stage prefetch saturates LPDDR5X.
    if (p.glu) {
      if (p.n >= 2048 || p.k < 1024) {
        const unsigned blocks = static_cast<unsigned>(backend::div_up(p.n, kWarps));
        return TS_LAUNCH((fp8_gemv_glu_fused_hip_kernel<B, 0, true>), dim3(blocks), dim3(kThreads), 0, s, p);
      }
      const unsigned blocks = static_cast<unsigned>(backend::div_up(p.n, kWarps >> 1));
      return TS_LAUNCH((fp8_gemv_glu_fused_hip_kernel<B, 1, true>), dim3(blocks), dim3(kThreads), 0, s, p);
    }
    if (p.n <= 64 && p.k >= 1024) {
      return TS_LAUNCH((fp8_gemv_tiny_n_hip_kernel<B, true>), dim3(static_cast<unsigned>(p.n)), dim3(kThreads), 0, s, p);
    }
    if (p.k == 256 && p.n >= 64) {
      const unsigned blocks = static_cast<unsigned>(backend::div_up(p.n, 64));
      return TS_LAUNCH((fp8_gemv_k256_hw_hip_kernel<B, 4, true>), dim3(blocks), dim3(kThreads), 0, s, p);
    }
    if (p.k <= 512 && p.n >= 512) {
      const unsigned blocks = static_cast<unsigned>(backend::div_up(p.n, kWarps * 2));
      return TS_LAUNCH((fp8_gemv_mr_hip_kernel<B, 2, true>), dim3(blocks), dim3(kThreads), 0, s, p);
    }
    if constexpr (B == 2 || B == 4) {
      if ((p.nb == 2 || p.nb == 3 || p.nb == 4) && p.n >= 1024 && (p.k == 2048 || p.k == 3072 || p.k == 4096) &&
          !(p.n % 16) && p.n <= 248080 && p.row_scale && !(p.ldx & 7) &&
          !((reinterpret_cast<uintptr_t>(p.x) | reinterpret_cast<uintptr_t>(p.w)) & 15u) &&
          p.y != p.x && p.y != p.residual) {
        const unsigned blocks = static_cast<unsigned>(backend::div_up(p.n, kWarps * 2));
        if constexpr (B == 2) {
          if (p.nb == 2) {
            if (p.k == 2048)
              return TS_LAUNCH((fp8_verify_lds_kernel<2, 2048>), dim3(blocks), dim3(kThreads), 0, s, p);
            if (p.k == 3072)
              return TS_LAUNCH((fp8_verify_lds_kernel<2, 3072>), dim3(blocks), dim3(kThreads), 0, s, p);
            return TS_LAUNCH((fp8_verify_lds_kernel<2, 4096>), dim3(blocks), dim3(kThreads), 0, s, p);
          }
        } else {
          if (p.k == 2048) {
            if (p.nb == 3)
              return TS_LAUNCH((fp8_verify_lds_kernel<3, 2048>), dim3(blocks), dim3(kThreads), 0, s, p);
            if (p.nb == 4)
              return TS_LAUNCH((fp8_verify_lds_kernel<4, 2048>), dim3(blocks), dim3(kThreads), 0, s, p);
          }
          if (p.k == 3072) {
            if (p.nb == 3)
              return TS_LAUNCH((fp8_verify_lds_kernel<3, 3072>), dim3(blocks), dim3(kThreads), 0, s, p);
            if (p.nb == 4)
              return TS_LAUNCH((fp8_verify_lds_kernel<4, 3072>), dim3(blocks), dim3(kThreads), 0, s, p);
          }
          if (p.nb == 3)
            return TS_LAUNCH((fp8_verify_lds_kernel<3, 4096>), dim3(blocks), dim3(kThreads), 0, s, p);
          if (p.nb == 4)
            return TS_LAUNCH((fp8_verify_lds_kernel<4, 4096>), dim3(blocks), dim3(kThreads), 0, s, p);
        }
      }
    }
    if (p.n >= 2048) {
      const unsigned blocks = static_cast<unsigned>(backend::div_up(p.n, kWarps * 2));
      if constexpr (B == 4) {
        if ((p.nb == 3 || p.nb == 4) && (p.k == 2048 || p.k == 4096)) {
          return launch_verify_pair(s, p, blocks);
        }
      }
      return TS_LAUNCH((fp8_gemv_mr_hip_kernel<B, 2, true>), dim3(blocks), dim3(kThreads), 0, s, p);
    }
    if constexpr (B == 1) {
      if (p.n >= 1024 && (p.n % 8) == 0 && (p.k % 16) == 0) {
        const unsigned blocks = static_cast<unsigned>(backend::div_up(p.n, kWarps));
        return TS_LAUNCH((fp8_gemv_mr_hip_kernel<1, 1, true>), dim3(blocks), dim3(kThreads), 0, s, p);
      }
    }
    if constexpr (B == 4) {
      if ((p.nb == 3 || p.nb == 4) && (p.n == 260 || p.n == 256) && p.k == 8192 && p.ldx == 8192 &&
          !((reinterpret_cast<uintptr_t>(p.x) | reinterpret_cast<uintptr_t>(p.w)) & 15u) &&
          p.y_type == dev::DType::kBF16 && !p.residual && !p.glu && p.sq_relu_clamp == 0.0f && p.row_scale) {
        if (p.nb == 3)
          return TS_LAUNCH((fp8_verify_hc_kernel<3>), dim3(p.n), dim3(kThreads), 0, s, p);
        return TS_LAUNCH((fp8_verify_hc_kernel<4>), dim3(p.n), dim3(kThreads), 0, s, p);
      }
    }
    // K-splitting for smaller N on gfx1151 (e.g. hc.down_inject [260, 8192], routed_down [768, 3072]).
    if (p.n <= 512 && p.k >= 4096) {
      p.ks_shift = 3;
    } else if (p.k >= 1024) {
      p.ks_shift = ((p.k % 1024) == 0 && (p.k % 2048) != 0) ? 1 : 2;
    } else {
      p.ks_shift = 0;
    }
    const int outs = kWarps >> p.ks_shift;
    const unsigned blocks = static_cast<unsigned>(backend::div_up(p.n, outs));
    return TS_LAUNCH((fp8_gemv_kernel<B, true>), dim3(blocks), dim3(kThreads), 0, s, p);
  }

  // R9700 / RDNA4 (gfx1201, 64 CUs, GDDR6 + 64 MB Infinity Cache):
  // Non-temporal weight loads prevent Infinity Cache eviction; avoid gridDim.x in [250..256] (~44 us cliff).
  auto fix_blocks = [&](unsigned blocks) -> unsigned {
    if (blocks >= 250u && blocks <= 256u) return 257u;
    return blocks;
  };
  if (p.glu) {
    if (p.n >= 2048 || p.k < 1024) {
      const unsigned blocks = fix_blocks(static_cast<unsigned>(backend::div_up(p.n, kWarps)));
      return TS_LAUNCH((fp8_gemv_glu_fused_hip_kernel<B, 0, true>), dim3(blocks), dim3(kThreads), 0, s, p);
    }
    const unsigned blocks = fix_blocks(static_cast<unsigned>(backend::div_up(p.n, kWarps >> 1)));
    return TS_LAUNCH((fp8_gemv_glu_fused_hip_kernel<B, 1, true>), dim3(blocks), dim3(kThreads), 0, s, p);
  }
  if (p.n <= 64 && p.k >= 1024) {
    return TS_LAUNCH((fp8_gemv_tiny_n_hip_kernel<B, true>), dim3(static_cast<unsigned>(p.n)), dim3(kThreads), 0, s, p);
  }
  if (p.k == 256 && p.n >= 64) {
    const unsigned blocks = fix_blocks(static_cast<unsigned>(backend::div_up(p.n, 64)));
    return TS_LAUNCH((fp8_gemv_k256_hw_hip_kernel<B, 4, true>), dim3(blocks), dim3(kThreads), 0, s, p);
  }
  if (p.k <= 512 && p.n >= 512) {
    const unsigned blocks = fix_blocks(static_cast<unsigned>(backend::div_up(p.n, kWarps * 2)));
    return TS_LAUNCH((fp8_gemv_mr_hip_kernel<B, 2, true>), dim3(blocks), dim3(kThreads), 0, s, p);
  }
  if (p.n >= 2048) {
    const size_t wbytes = static_cast<size_t>(p.n) * static_cast<size_t>(p.k);
    if constexpr (B == 4) {
      // Keep the native split-K reduction on 4096-row projections.
      if ((p.nb == 3 || p.nb == 4) && (p.k == 2048 || p.k == 4096) && p.n != 4096 &&
          !(p.n % 16) && p.n <= 248080 && p.row_scale && !p.residual && !(p.ldx & 7) &&
          !((reinterpret_cast<uintptr_t>(p.x) | reinterpret_cast<uintptr_t>(p.w)) & 15u) &&
          p.y != p.x && std::strcmp(device_arch(s), "gfx1201") == 0) {
        return launch_verify_pair(s, p, fix_blocks(static_cast<unsigned>(backend::div_up(p.n, kWarps * 2))));
      }
    }
    if (wbytes >= (64ull << 20)) {
      const unsigned blocks = fix_blocks(static_cast<unsigned>(backend::div_up(p.n, kWarps * 2)));
      return TS_LAUNCH((fp8_gemv_mr_hip_kernel<B, 2, true>), dim3(blocks), dim3(kThreads), 0, s, p);
    }
    if (p.n == 4096 && p.k >= 1024) {
      // Avoid 512-block cold-DRAM cliff on gfx1201: ks=2 -> 1024 blocks (428 GB/s vs 140 GB/s).
      p.ks_shift = 1;
      const unsigned blocks = static_cast<unsigned>(backend::div_up(p.n, kWarps >> 1));
      return TS_LAUNCH((fp8_gemv_kernel<B, true>), dim3(blocks), dim3(kThreads), 0, s, p);
    }
    if (p.n == 2048) {
      const unsigned blocks = fix_blocks(static_cast<unsigned>(backend::div_up(p.n, kWarps * 2)));
      return TS_LAUNCH((fp8_gemv_mr_hip_kernel<B, 2, true>), dim3(blocks), dim3(kThreads), 0, s, p);
    }
    if constexpr (B == 1) {
      const unsigned blocks = fix_blocks(static_cast<unsigned>(backend::div_up(p.n, kWarps)));
      return TS_LAUNCH((fp8_gemv_mr_hip_kernel<B, 1, true>), dim3(blocks), dim3(kThreads), 0, s, p);
    } else if constexpr (B <= 4) {
      const unsigned blocks = fix_blocks(static_cast<unsigned>(backend::div_up(p.n, kWarps * 4)));
      return TS_LAUNCH((fp8_gemv_mr_hip_kernel<B, 4, true>), dim3(blocks), dim3(kThreads), 0, s, p);
    } else {
      const unsigned blocks = fix_blocks(static_cast<unsigned>(backend::div_up(p.n, kWarps * 2)));
      return TS_LAUNCH((fp8_gemv_mr_hip_kernel<B, 2, true>), dim3(blocks), dim3(kThreads), 0, s, p);
    }
  }
  // Small-N wide-K (e.g. hc.down [256, 8192], router [512, 2048]): split K across warps in a block.
  p.ks_shift = (p.n <= 256 && p.k >= 2048) ? 2 : ((p.n <= 1024 && p.k >= 1024) ? 1 : 0);
  const int outs = kWarps >> p.ks_shift;
  const unsigned blocks = fix_blocks(static_cast<unsigned>(backend::div_up(p.n, outs)));
  return TS_LAUNCH((fp8_gemv_kernel<B, true>), dim3(blocks), dim3(kThreads), 0, s, p);
}

// Split-K FP8 rows helper parameterized by logical block index for paired dual-format GEMV on HIP.
template <int B, int KS>
TS_DEVICE void fp8_paired_ksplit_hip(GemvParams p, int block) {
  static_assert(kWarps % KS == 0);
  TS_SHARED float part[kWarps][B];
  const int lane = static_cast<int>(ts_lane());
  const int warp = static_cast<int>(ts_warp());
  const int kslice = warp % KS;
  const int unit = warp / KS;
  constexpr int kUnits = kWarps / KS;
  const int row = block * kUnits + unit;
  const int live_row = row < p.n ? row : (p.n - 1);

  const uint8_t* wrow = p.w + static_cast<size_t>(live_row) * p.k;
  const int total_vec16 = p.k >> 4;
  const int per_slice = (total_vec16 + KS - 1) / KS;
  const int beg = kslice * per_slice;
  const int end = min(total_vec16, beg + per_slice);

  const uint16_t* xrow[B];
#pragma unroll
  for (int b = 0; b < B; ++b) xrow[b] = p.x + static_cast<size_t>(b < p.nb ? b : p.nb - 1) * p.ldx;

  float acc0[B] = {}, acc1[B] = {};
  for (int v = beg + lane; v < end; v += TS_WARP_SIZE) {
    const dev::u32x4 w_cur = ts_nt_load(reinterpret_cast<const dev::u32x4*>(wrow) + v);
    half2_t wh[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) e4m3x4_to_h2(w_cur[i], &wh[2 * i], &wh[2 * i + 1]);
#pragma unroll
    for (int b = 0; b < B; ++b) {
      const dev::u32x4 x0 = reinterpret_cast<const dev::u32x4*>(xrow[b])[2 * v];
      const dev::u32x4 x1 = reinterpret_cast<const dev::u32x4*>(xrow[b])[2 * v + 1];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc0[b] = fp8_dot2(bf16x2_to_h2(x0[i]), wh[i], acc0[b]);
        acc1[b] = fp8_dot2(bf16x2_to_h2(x1[i]), wh[4 + i], acc1[b]);
      }
    }
  }
#pragma unroll
  for (int b = 0; b < B; ++b) {
    const float s = ts_warp_sum(acc0[b] + acc1[b]);
    if (lane == 0) part[warp][b] = s;
  }
  ts_barrier();
  if (kslice == 0 && lane == 0 && row < p.n) {
    const float sc = 256.0f * (p.row_scale ? p.row_scale[row] : nvfp4_detail::segment_scale(p.seg, row));
#pragma unroll
    for (int b = 0; b < B; ++b) {
      if (b >= p.nb) break;
      float vsum = 0.0f;
#pragma unroll
      for (int j = 0; j < KS; ++j) vsum += part[warp + j][b];
      dev::store_elem(dev::DType::kBF16, p.y, static_cast<size_t>(b) * p.ldy + row, vsum * sc);
    }
  }
}

template <int B, int BF16_KS, int WARPS>
TS_DEVICE void bf16_paired_rows(const uint16_t* w_bf16, int n, int k, const uint16_t* x, int ldx,
                                int nb, uint16_t* y_bf16, int ld_bf16, int block);

template <int B, int BF16_KS, int FP8_KS, int FP8_ROWS>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) TS_FP8_WAVES(B == 1 ? 8 : 6) fp8_bf16_paired_gemv_hip_kernel(
    GemvParams p, const uint16_t* w_bf16, int n_bf16, uint16_t* y_bf16, int ld_bf16, int bf16_blocks,
    int total_blocks) {
  const int block = static_cast<int>(ts_block_x());
  if (block >= total_blocks) return;
  if (block < bf16_blocks) {
    bf16_paired_rows<B, BF16_KS, kWarps>(w_bf16, n_bf16, p.k, p.x, p.ldx, p.nb, y_bf16, ld_bf16, block);
    return;
  }
  if constexpr (FP8_KS == 1) {
    fp8_gemv_mr_hip<B, FP8_ROWS, true>(p, block - bf16_blocks);
  } else {
    static_assert(FP8_ROWS == 1);
    fp8_paired_ksplit_hip<B, FP8_KS>(p, block - bf16_blocks);
  }
}

template <int B>
Status dispatch_fp8_bf16_paired_hip_b(backend::Stream& s, const GemvParams& p, const uint16_t* w_bf16,
                                      int n_bf16, uint16_t* y_bf16, int ld_bf16, bool is_gfx1201) {
  auto launch_grid = [&](int total) -> unsigned {
    if (is_gfx1201 && total >= 250 && total <= 256) return 257u;
    return static_cast<unsigned>(total);
  };
  if (n_bf16 <= 256) {
    const int bf16_blocks = backend::div_up(n_bf16, kWarps / 4);  // BF16_KS = 4 -> 2 rows/CTA
    if (p.n <= 1024) {
      const int fp8_blocks = backend::div_up(p.n, kWarps / 2);    // FP8_KS = 2 -> 4 rows/CTA
      const int total = bf16_blocks + fp8_blocks;
      return TS_LAUNCH((fp8_bf16_paired_gemv_hip_kernel<B, 4, 2, 1>), dim3(launch_grid(total)), dim3(kThreads), 0,
                       s, p, w_bf16, n_bf16, y_bf16, ld_bf16, bf16_blocks, total);
    }
    const int fp8_blocks = backend::div_up(p.n, kWarps * 2);      // FP8_KS = 1, R = 2 -> 16 rows/CTA
    const int total = bf16_blocks + fp8_blocks;
    return TS_LAUNCH((fp8_bf16_paired_gemv_hip_kernel<B, 4, 1, 2>), dim3(launch_grid(total)), dim3(kThreads), 0, s,
                     p, w_bf16, n_bf16, y_bf16, ld_bf16, bf16_blocks, total);
  }
  const int bf16_blocks = backend::div_up(n_bf16, kWarps / 2);    // BF16_KS = 2 -> 4 rows/CTA
  if (p.n <= 1024) {
    const int fp8_blocks = backend::div_up(p.n, kWarps / 2);      // FP8_KS = 2 -> 4 rows/CTA
    const int total = bf16_blocks + fp8_blocks;
    return TS_LAUNCH((fp8_bf16_paired_gemv_hip_kernel<B, 2, 2, 1>), dim3(launch_grid(total)), dim3(kThreads), 0, s,
                     p, w_bf16, n_bf16, y_bf16, ld_bf16, bf16_blocks, total);
  }
  const int fp8_blocks = backend::div_up(p.n, kWarps * 2);        // FP8_KS = 1, R = 2 -> 16 rows/CTA
  const int total = bf16_blocks + fp8_blocks;
  return TS_LAUNCH((fp8_bf16_paired_gemv_hip_kernel<B, 2, 1, 2>), dim3(launch_grid(total)), dim3(kThreads), 0, s,
                   p, w_bf16, n_bf16, y_bf16, ld_bf16, bf16_blocks, total);
}

inline Status launch_fp8_bf16_paired_hip(backend::Stream& s, const GemvParams& p, const uint16_t* w_bf16,
                                         int n_bf16, uint16_t* y_bf16, int ld_bf16) {
  const bool is_gfx1201 = std::strcmp(device_arch(s), "gfx1201") == 0;
  if (p.nb == 1) return dispatch_fp8_bf16_paired_hip_b<1>(s, p, w_bf16, n_bf16, y_bf16, ld_bf16, is_gfx1201);
  if (p.nb == 2) return dispatch_fp8_bf16_paired_hip_b<2>(s, p, w_bf16, n_bf16, y_bf16, ld_bf16, is_gfx1201);
  if (p.nb <= 4) return dispatch_fp8_bf16_paired_hip_b<4>(s, p, w_bf16, n_bf16, y_bf16, ld_bf16, is_gfx1201);
  return dispatch_fp8_bf16_paired_hip_b<8>(s, p, w_bf16, n_bf16, y_bf16, ld_bf16, is_gfx1201);
}
#endif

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
  float sq_relu_clamp;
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
    const ts_u32x2* src = reinterpret_cast<const ts_u32x2*>(row + kt * T::kKB);
#pragma unroll
    for (int i = 0; i < kWv; ++i) {
      const ts_u32x2 v = src[i];
      lo[i] = v[0];
      hi[i] = v[1];
    }
  }
  TS_DEVICE void put(dev::u32x4* d) const {
#pragma unroll
    for (int i = 0; i < kWv; ++i) d[i] = expand_e4m3_8(lo[i], hi[i]);
  }
  static TS_DEVICE float finish(const P& p, float sum, int n, bool up) {
    const float* rs = up ? p.row_scale_up : p.row_scale;
    float val = sum * (256.0f * (rs ? rs[n] : nvfp4_detail::segment_scale(up ? p.seg_up : p.seg, n)));
    if (!up && !p.glu && p.sq_relu_clamp > 0.0f) val = apply_sq_relu_clamp(val, p.sq_relu_clamp);
    return val;
  }
};

#if defined(TS_DEVICE_HIP)
// Each 128-row weight tile covers 32 features from each of the four streams.
struct HcUpMix : Fp8Source<gemm_detail::BigTile> {
  struct P : GemmParams {
    const uint16_t* norm;
  };
  static_assert(gemm_detail::BigTile::kBN == 128);
  template <bool GLU>
  TS_DEVICE void init(const P& p, int t, int n0) {
    static_assert(!GLU);
    wr = t * kWv / kVec;
    wc = t * kWv % kVec * 8;
    const int n = n0 + wr % 32 + (wr / 32) * 2048;
    row = p.w + static_cast<size_t>(n) * p.k + wc;
  }
  template <int Stride = 32>
  static TS_DEVICE float mix(const P& p, const float* sums, int m, int n) {
    float acc = 0.0f;
#pragma unroll
    for (int stream = 0; stream < 4; ++stream) {
      const int channel = n + stream * 2048;
      const float up = finish(p, sums[stream * Stride], channel, false);
      const float logit = dev::from_bf16(dev::to_bf16(up));
      const float h = dev::from_bf16(p.norm[static_cast<size_t>(m) * 8192 + channel]);
      acc = fmaf(1.0f / (1.0f + expf(-logit)), h, acc);
    }
    return acc * 0.25f;
  }
};
#endif

#if defined(TS_DEVICE_HIP)
struct HcDownShape {
  static TS_DEVICE void apply(GemmParams& p) {
    p.m = 4096;
    p.n = p.ldy = 256;
    p.k = p.ldx = 8192;
    p.m_first = 0;
  }
};

// 32 x 128 HC down plus 32 x 4 injection in the first N tile.
// The 64-wide steps and 512-wide runs visit the same 16-wide WMMA
// tiles as the 128-wide steps of the original narrow injection.
TS_GLOBAL void TS_LAUNCH_BOUNDS(320) hc_down_inject_kernel(GemmParams p, uint16_t* logits, int ld) {
  using T = gemm_detail::Tile<1, 2, 2, 4, 64, 1>;
  using Src = Fp8Source<T>;
  static_assert(TS_WARP_SIZE == 32 && Src::kWv == 4);
  constexpr int pitch = 72;
  TS_SHARED __attribute__((aligned(16))) uint16_t lds[(32 + 128 + 4) * pitch];
  const int t = ts_thread_x(), lane = t & 31, wave = t >> 5;
  const int m0 = ts_block_y() * 32, n0 = ts_block_x() * 128;
  const int wm = (wave >> 2) * 16, wn = (wave & 3) * 32;
  const bool down_wave = t < 256;
  const bool inject_wave = n0 == 0 && !down_wave;
  const int im = (wave & 1) * 16;
  const bool inject_load = n0 == 0 && t < 32;

  HcDownShape::apply(p);
  // Eight waves cover the down tile. The last two share X and compute
  // injection for 16 tokens each. Keep their unused down pointers in bounds.
  const int u = t & 255;
  Src w;
  w.init<false>(p, u, n0);
  const auto* x = reinterpret_cast<const dev::u32x4*>(p.x + size_t(m0 + u / 8) * 8192) + u % 8;
  dev::u32x4 sx{};
  ts_u32x2 iw{};
  const auto fetch = [&](int kt) {
    if (down_wave) {
      sx = x[kt * 8];
      w.fetch(kt);
    }
    if (inject_load) {
      const auto* src = reinterpret_cast<const ts_u32x2*>(p.w_up + (t / 8) * 8192);
      iw = src[kt * 8 + t % 8];
    }
  };
  const auto put = [&] {
    if (down_wave) {
      *reinterpret_cast<dev::u32x4*>(lds + (u / 8) * pitch + u % 8 * 8) = sx;
      w.put(reinterpret_cast<dev::u32x4*>(lds + (32 + w.wr) * pitch + w.wc));
    }
    if (inject_load)
      *reinterpret_cast<dev::u32x4*>(lds + (160 + t / 8) * pitch + t % 8 * 8) =
          expand_e4m3_8(iw[0], iw[1]);
  };

  tile::float8 acc[2]{}, total[2]{}, inj_acc{}, inj_total{};
  fetch(0);
  put();
  ts_barrier();
  for (int kt = 0; kt < 128; ++kt) {
    const bool more = kt + 1 < 128;
    if (more) fetch(kt + 1);
#pragma unroll
    for (int ks = 0; ks < 64; ks += 16) {
      // Every active wave uses a single 16-row X fragment.
      const auto a = tile::load_a(lds + (down_wave ? wm : im) * pitch + ks, pitch, lane);
      if (down_wave) {
        const auto b0 = tile::load_b(lds + (32 + wn) * pitch + ks, pitch, lane);
        const auto b1 = tile::load_b(lds + (48 + wn) * pitch + ks, pitch, lane);
        acc[0] = tile::mul_add(a, b0, acc[0]);
        acc[1] = tile::mul_add(a, b1, acc[1]);
        tile::pin(acc[0]);
        tile::pin(acc[1]);
      }
      if (inject_wave) {
        // Replicate the four physical rows across the 16 operand columns.
        const auto bi = tile::load(lds + (160 + (lane & 3)) * pitch + ks, lane);
        inj_acc = tile::mul_add(a, bi, inj_acc);
        tile::pin(inj_acc);
      }
    }
    if ((kt + 1) % (gemm_detail::kFlush / 64) == 0 || !more) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        total[j] += acc[j];
        acc[j] = tile::float8{};
      }
      inj_total += inj_acc;
      inj_acc = tile::float8{};
    }
    if (more) {
      ts_barrier();
      put();
      ts_barrier();
    }
  }
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int r = tile::result_row(lane, e), c = tile::result_col(lane, e);
    if (down_wave) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int n = n0 + wn + j * 16 + c;
        const float v = Src::finish(p, total[j][e], n, false);
        dev::store_elem(dev::DType::kBF16, p.y, size_t(m0 + wm + r) * 256 + n, v);
      }
    }
    if (inject_wave && c < 4) {
      const float v = Src::finish(p, inj_total[e], c, true);
      dev::store_elem(dev::DType::kBF16, logits, size_t(m0 + im + r) * ld + c, v);
    }
  }
}

#endif

#if defined(TS_DEVICE_HIP)
// Match Fp8Source::put exactly, but expand once for the whole projection.
// Layout [padded_n/128, k/64, 128, 8 vectors] makes a weight tile contiguous.
// Rows with n >= n_rows are zero-filled so runtime N does not need to be a multiple of 128.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256)
pack_prefill_weights(const uint8_t* w, dev::u32x4* tiles, int n_rows, int k) {
  const size_t i = static_cast<size_t>(ts_block_x()) * 256u + ts_thread_x();
  const size_t k8 = static_cast<size_t>(k >> 3);
  const size_t k_steps = static_cast<size_t>(k >> 6);
  const size_t n = i / k8;
  const size_t rem = i - n * k8;
  const size_t step = rem >> 3;
  const size_t dst = (((n >> 7) * k_steps + step) * 128u + (n & 127u)) * 8u + (rem & 7u);
  if (n < static_cast<size_t>(n_rows)) {
    const auto v = reinterpret_cast<const ts_u32x2*>(w)[i];
    tiles[dst] = expand_e4m3_8(v[0], v[1]);
  } else {
    tiles[dst] = dev::u32x4{0u, 0u, 0u, 0u};
  }
}

struct PackedPrefillSource {
  using P = GemmParams;
  int wr, wc;
  const dev::u32x4* row;
  dev::u32x4 data[4];
  template <bool GLU>
  TS_DEVICE void init(const P& p, int t, int n0) {
    static_assert(!GLU);
    wr = t / 2;
    wc = (t & 1) * 32;
    row = reinterpret_cast<const dev::u32x4*>(p.w) + static_cast<size_t>(n0) * static_cast<size_t>(p.k >> 3) +
          wr * 8 + (wc >> 3);
  }
  TS_DEVICE void fetch(int kt) {
#pragma unroll
    for (int i = 0; i < 4; ++i) data[i] = row[static_cast<size_t>(kt) * 1024u + i];
  }
  TS_DEVICE void put(dev::u32x4* dst) const {
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] = data[i];
  }
  static TS_DEVICE float finish(const P& p, float sum, int n, bool up) {
    return Fp8Source<gemm_detail::BigTile>::finish(p, sum, n, up);
  }
};

bool try_grouped_prefill(backend::Stream& s, const GemmParams& p, backend::Buffer* scratch, Status* out_status) {
  using T = gemm_detail::Tile<4, 2, 2, 4, 64, 1>;
  static_assert(T::kBM == 128 && T::kBN == 128 && T::kKB == 64);
  if (!scratch || !scratch->valid() || scratch->kind() != backend::MemoryKind::kDevice) return false;
  const int padded_n = (p.n + 127) & ~127;
  const size_t need_bytes = static_cast<size_t>(padded_n) * static_cast<size_t>(p.k) * sizeof(uint16_t);
  if (scratch->size() < need_bytes) return false;
  if ((reinterpret_cast<uintptr_t>(p.w) | reinterpret_cast<uintptr_t>(scratch->data())) & 15u) return false;

  const unsigned pack_blocks =
      static_cast<unsigned>((static_cast<size_t>(padded_n) * static_cast<size_t>(p.k)) / 2048u);
  Status st = TS_LAUNCH(pack_prefill_weights, dim3(pack_blocks), dim3(256), 0, s, p.w,
                        scratch->as<dev::u32x4>(), p.n, p.k);
  if (!st.is_ok()) {
    *out_status = st;
    return true;
  }
  GemmParams q = p;
  q.w = scratch->as<uint8_t>();
  const unsigned gn = static_cast<unsigned>(padded_n / T::kBN);
  const unsigned gm = static_cast<unsigned>(backend::div_up(p.m, T::kBM));
  const unsigned group = (gm % 4u == 0u) ? 4u : ((gm % 2u == 0u) ? 2u : 1u);
  const dim3 packed_grid(group, gn, gm / group);
  *out_status = TS_LAUNCH((gemm_detail::gemm_kernel<T, PackedPrefillSource, gemm_detail::Epi::kNone, false,
                                                    dev::RuntimeShape, true>),
                          packed_grid, dim3(256), 0, s, q);
  return true;
}

#endif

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
  if (a.residual && a.sq_relu_clamp > 0.0f) return invalid_argument("fp8: no residual with sq_relu_clamp");
  if (!a.x || !a.y || a.tokens <= 0 || reinterpret_cast<uintptr_t>(a.x) % 16 != 0 || a.ldx < a.w.k || a.ldx % 8 != 0 || a.ldy < a.w.n)
    return invalid_argument("fp8: bad arguments");
  if (a.y_type != DType::kBF16 && a.y_type != DType::kF32) return invalid_argument("fp8: output must be bf16 or f32");
  if (a.residual && a.ld_residual < a.w.n) return invalid_argument("fp8: ld_residual %d < %d", a.ld_residual, a.w.n);
  return Status::ok();
}

#if defined(TS_DEVICE_CUDA)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#define TS_BLOCKS_FP8_MMA 1
#else
#define TS_BLOCKS_FP8_MMA 0
#endif

#if TS_BLOCKS_FP8_MMA
TS_DEVICE uint32_t cvt_f32x4_to_e4m3x4(float v0, float v1, float v2, float v3, float inv_sc) {
  uint16_t h0, h1;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(h0) : "f"(v0 * inv_sc), "f"(v1 * inv_sc));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(h1) : "f"(v2 * inv_sc), "f"(v3 * inv_sc));
  return static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
}
#endif

// Pre-quantize activation matrix X [m, k] (bf16) once into step-major FP8 (E4M3) codes
// [steps][m_pad][4] (u32x4) + per-row-per-step scale [steps][m_pad] (float).
// Step-major layout lets every warp load 8 rows x 64 E4M3 values in one coalesced u32x4 read.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256)
fp8_quant_x_kernel(const uint16_t* x, int ldx, int m, int m_pad, int steps, dev::u32x4* x_fp8, float* x_sc) {
#if TS_BLOCKS_FP8_MMA
  const int tid = static_cast<int>(ts_block_x() * 256 + ts_thread_x());
  const int t4 = tid & 3;
  const int rs = tid >> 2;
  const int st = rs / m_pad;
  const int r = rs - st * m_pad;

  float f[16];
  float amax = 0.0f;
  if (st < steps && r < m) {
    const uint16_t* xp = x + static_cast<size_t>(r) * ldx + st * 64 + t4 * 16;
    const dev::u32x4 v0 = *reinterpret_cast<const dev::u32x4*>(xp);
    const dev::u32x4 v1 = *reinterpret_cast<const dev::u32x4*>(xp + 8);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      f[2 * i] = __uint_as_float(v0[i] << 16);
      f[2 * i + 1] = __uint_as_float(v0[i] & 0xffff0000u);
      f[8 + 2 * i] = __uint_as_float(v1[i] << 16);
      f[8 + 2 * i + 1] = __uint_as_float(v1[i] & 0xffff0000u);
      amax = fmaxf(amax, fmaxf(fabsf(f[2 * i]), fabsf(f[2 * i + 1])));
      amax = fmaxf(amax, fmaxf(fabsf(f[8 + 2 * i]), fabsf(f[8 + 2 * i + 1])));
    }
  } else {
#pragma unroll
    for (int i = 0; i < 16; ++i) f[i] = 0.0f;
  }
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  if (st < steps) {
    const float sc = amax * (1.0f / 448.0f);
    const float inv = amax > 0.0f ? (448.0f / amax) : 0.0f;
    dev::u32x4 q;
    q[0] = cvt_f32x4_to_e4m3x4(f[0], f[1], f[2], f[3], inv);
    q[1] = cvt_f32x4_to_e4m3x4(f[4], f[5], f[6], f[7], inv);
    q[2] = cvt_f32x4_to_e4m3x4(f[8], f[9], f[10], f[11], inv);
    q[3] = cvt_f32x4_to_e4m3x4(f[12], f[13], f[14], f[15], inv);
    x_fp8[(static_cast<size_t>(st) * m_pad + r) * 4 + t4] = q;
    if (t4 == 0) x_sc[static_cast<size_t>(st) * m_pad + r] = sc;
  }
#else
  (void)x;
  (void)ldx;
  (void)m;
  (void)m_pad;
  (void)steps;
  (void)x_fp8;
  (void)x_sc;
#endif
}

struct Fp8QuantScratch {
  static constexpr size_t kCapBytes = 128u * 1024u * 1024u;
  std::atomic<uint8_t*> ptr{nullptr};
};

uint8_t* get_fp8_quant_scratch(backend::Stream& s, size_t need_bytes) {
  (void)s;
  static std::mutex mu;
  static Fp8QuantScratch slots[16];
  if (need_bytes > Fp8QuantScratch::kCapBytes) return nullptr;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return nullptr;
  uint8_t* cur = slots[dev].ptr.load(std::memory_order_acquire);
  if (cur) return cur;
  std::lock_guard<std::mutex> lock(mu);
  cur = slots[dev].ptr.load(std::memory_order_relaxed);
  if (cur) return cur;
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  const cudaError_t ex_err = cudaThreadExchangeStreamCaptureMode(&mode);
  if (ex_err != cudaSuccess) {
    TS_LOG_WARN("get_fp8_quant_scratch: cudaThreadExchangeStreamCaptureMode enter failed: %s",
                cudaGetErrorString(ex_err));
  }
  void* p = nullptr;
  const cudaError_t alloc_err = cudaMalloc(&p, Fp8QuantScratch::kCapBytes);
  if (alloc_err == cudaSuccess) {
    cur = static_cast<uint8_t*>(p);
    slots[dev].ptr.store(cur, std::memory_order_release);
  } else {
    TS_LOG_WARN("get_fp8_quant_scratch: cudaMalloc(%zu) failed: %s",
                Fp8QuantScratch::kCapBytes, cudaGetErrorString(alloc_err));
  }
  if (ex_err == cudaSuccess) {
    const cudaError_t res_err = cudaThreadExchangeStreamCaptureMode(&mode);
    if (res_err != cudaSuccess) {
      TS_LOG_WARN("get_fp8_quant_scratch: cudaThreadExchangeStreamCaptureMode restore failed: %s",
                  cudaGetErrorString(res_err));
    }
  }
  return cur;
}

// Native sm_89+ / Blackwell FP8 Tensor Core GEMM (mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32).
// Zero shared memory in the K-loop: WARPS warps independently split K (kBK=64 per step with 16-byte uint4
// coalesced loads for both pre-quantized step-major A and B).
template <bool RES, bool YF32, int MTILES, int NTILES, int WARPS>
TS_GLOBAL void TS_LAUNCH_BOUNDS(WARPS * 32)
fp8_mma_small_kernel(GemmParams p, const dev::u32x4* x_fp8, const float* x_sc) {
#if TS_BLOCKS_FP8_MMA
  constexpr int kBM = MTILES * 16;
  constexpr int kBN = NTILES * 8;
  constexpr int kBK = 64;
  TS_SHARED float red[WARPS - 1][kBM][kBN];

  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_lane = lane >> 2;  // 0..7
  const int t4_lane = lane & 3;  // 0..3

  const int m0 = static_cast<int>(p.m_first ? ts_block_x() : ts_block_y()) * kBM;
  const int n0 = static_cast<int>(p.m_first ? ts_block_y() : ts_block_x()) * kBN;

  const uint8_t* wptr[NTILES];
#pragma unroll
  for (int nt = 0; nt < NTILES; ++nt) {
    const int wr = n0 + nt * 8 + g_lane;
    wptr[nt] = p.w + static_cast<size_t>(wr < p.n ? wr : (p.n - 1)) * p.k;
  }

  float acc[MTILES][NTILES * 4];
#pragma unroll
  for (int mt = 0; mt < MTILES; ++mt)
#pragma unroll
    for (int i = 0; i < NTILES * 4; ++i) acc[mt][i] = 0.0f;

  const int steps = p.k / kBK;
  const int m_pad = (p.m + 15) & ~15;
  const int k_off = t4_lane * 16;

  if (warp < steps) {
    auto load_b = [&](int s_idx, dev::u32x4 b_out[NTILES]) {
      const int k0 = s_idx * kBK;
#pragma unroll
      for (int nt = 0; nt < NTILES; ++nt) {
        const uint4 v = __ldcs(reinterpret_cast<const uint4*>(wptr[nt] + k0 + k_off));
        b_out[nt][0] = v.x;
        b_out[nt][1] = v.y;
        b_out[nt][2] = v.z;
        b_out[nt][3] = v.w;
      }
    };
    dev::u32x4 b[NTILES];
    load_b(warp, b);

    for (int st = warp; st < steps; st += WARPS) {
      dev::u32x4 nb[NTILES];
      if (st + WARPS < steps) load_b(st + WARPS, nb);

      const dev::u32x4* x_step = x_fp8 + (static_cast<size_t>(st) * m_pad + m0) * 4;
      const float* sc_step = x_sc + static_cast<size_t>(st) * m_pad + m0 + g_lane;
#pragma unroll
      for (int mt = 0; mt < MTILES; ++mt) {
        const dev::u32x4 a0 = x_step[mt * 64 + lane];
        const dev::u32x4 a1 = x_step[mt * 64 + 32 + lane];
        const float sc0 = sc_step[mt * 16];
        const float sc1 = sc_step[mt * 16 + 8];

#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
          float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
          asm volatile(
              "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
              "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
              : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
              : "r"(a0[0]), "r"(a1[0]), "r"(a0[1]), "r"(a1[1]), "r"(b[nt][0]), "r"(b[nt][1]));
          asm volatile(
              "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
              "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
              : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
              : "r"(a0[2]), "r"(a1[2]), "r"(a0[3]), "r"(a1[3]), "r"(b[nt][2]), "r"(b[nt][3]));
          acc[mt][nt * 4 + 0] = fmaf(d0, sc0, acc[mt][nt * 4 + 0]);
          acc[mt][nt * 4 + 1] = fmaf(d1, sc0, acc[mt][nt * 4 + 1]);
          acc[mt][nt * 4 + 2] = fmaf(d2, sc1, acc[mt][nt * 4 + 2]);
          acc[mt][nt * 4 + 3] = fmaf(d3, sc1, acc[mt][nt * 4 + 3]);
        }
      }
#pragma unroll
      for (int nt = 0; nt < NTILES; ++nt) b[nt] = nb[nt];
    }
  }

  if (warp > 0) {
#pragma unroll
    for (int mt = 0; mt < MTILES; ++mt) {
      const int r0 = mt * 16 + g_lane;
      const int r1 = r0 + 8;
#pragma unroll
      for (int nt = 0; nt < NTILES; ++nt) {
        const int c = nt * 8 + 2 * t4_lane;
        red[warp - 1][r0][c] = acc[mt][nt * 4 + 0];
        red[warp - 1][r0][c + 1] = acc[mt][nt * 4 + 1];
        red[warp - 1][r1][c] = acc[mt][nt * 4 + 2];
        red[warp - 1][r1][c + 1] = acc[mt][nt * 4 + 3];
      }
    }
  }
  ts_barrier();
  if (warp != 0) return;

  auto scale_col = [&](int col) -> float {
    if (col >= p.n) return 0.0f;
    return p.row_scale ? p.row_scale[col] : nvfp4_detail::segment_scale(p.seg, col);
  };
  auto store_one = [&](int row, int col, float v, float sg) {
    if (row >= p.m || col >= p.n) return;
    float out_v = v * sg;
    if constexpr (RES) {
      const size_t roff = static_cast<size_t>(row) * p.ld_residual + col;
      if constexpr (YF32) {
        out_v += reinterpret_cast<const float*>(p.residual)[roff];
      } else {
        out_v += __uint_as_float(static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(p.residual)[roff]) << 16);
      }
    }
    out_v = apply_sq_relu_clamp(out_v, p.sq_relu_clamp);
    const size_t yoff = static_cast<size_t>(row) * p.ldy + col;
    if constexpr (YF32) {
      reinterpret_cast<float*>(p.y)[yoff] = out_v;
    } else {
      reinterpret_cast<uint16_t*>(p.y)[yoff] = ts_bit_cast<uint16_t>(__float2bfloat16_rn(out_v));
    }
  };

#pragma unroll
  for (int nt = 0; nt < NTILES; ++nt) {
    const int c = nt * 8 + 2 * t4_lane;
    const int col = n0 + c;
    const float sg0 = scale_col(col);
    const float sg1 = scale_col(col + 1);
#pragma unroll
    for (int mt = 0; mt < MTILES; ++mt) {
      const int r0 = mt * 16 + g_lane;
      const int r1 = r0 + 8;
      float v0 = acc[mt][nt * 4 + 0];
      float v1 = acc[mt][nt * 4 + 1];
      float v2 = acc[mt][nt * 4 + 2];
      float v3 = acc[mt][nt * 4 + 3];
#pragma unroll
      for (int w = 0; w < WARPS - 1; ++w) {
        v0 += red[w][r0][c];
        v1 += red[w][r0][c + 1];
        v2 += red[w][r1][c];
        v3 += red[w][r1][c + 1];
      }
      if constexpr (YF32 && !RES) {
        if (col + 1 < p.n && (p.ldy & 1) == 0 && p.sq_relu_clamp == 0.0f) {
          if (m0 + r0 < p.m) {
            *reinterpret_cast<float2*>(reinterpret_cast<float*>(p.y) + static_cast<size_t>(m0 + r0) * p.ldy + col) =
                make_float2(v0 * sg0, v1 * sg1);
          }
          if (m0 + r1 < p.m) {
            *reinterpret_cast<float2*>(reinterpret_cast<float*>(p.y) + static_cast<size_t>(m0 + r1) * p.ldy + col) =
                make_float2(v2 * sg0, v3 * sg1);
          }
        } else {
          store_one(m0 + r0, col, v0, sg0);
          store_one(m0 + r0, col + 1, v1, sg1);
          store_one(m0 + r1, col, v2, sg0);
          store_one(m0 + r1, col + 1, v3, sg1);
        }
      } else {
        store_one(m0 + r0, col, v0, sg0);
        store_one(m0 + r0, col + 1, v1, sg1);
        store_one(m0 + r1, col, v2, sg0);
        store_one(m0 + r1, col + 1, v3, sg1);
      }
    }
  }
#else
  (void)p;
#endif
}

// Per-row dynamic FP8 quantization for large-tile prefill GEMM (M > 64):
// 1 block (BLOCK_THREADS) per row r -> 1 scale x_sc[r] for the entire K dimension,
// enabling zero-fmaf back-to-back FP8 Tensor Core accumulation in cuBLASLt / fp8_mma_gemm_kernel.
// Single-pass register caching for K <= 2 * 16 * BLOCK_THREADS (up to K=8192) eliminates
// the redundant second global memory read of X.
template <int BLOCK_THREADS>
TS_GLOBAL void TS_LAUNCH_BOUNDS(BLOCK_THREADS)
fp8_quant_x_row_kernel(const uint16_t* x, int ldx, int m, int k, dev::u32x4* x_fp8, float* x_sc) {
#if TS_BLOCKS_FP8_MMA
  constexpr int kWarps = BLOCK_THREADS / 32;
  TS_SHARED float red[kWarps];
  const int r = static_cast<int>(ts_block_x());
  const int tid = static_cast<int>(ts_thread_x());
  const int k16 = k >> 4;
  dev::u32x4* dst = x_fp8 + static_cast<size_t>(r) * k16;
  if (r >= m) {
    const dev::u32x4 z{0, 0, 0, 0};
    for (int c = tid; c < k16; c += BLOCK_THREADS) dst[c] = z;
    if (tid == 0) x_sc[r] = 0.0f;
    return;
  }
  const uint16_t* xp = x + static_cast<size_t>(r) * ldx;

  auto vec_amax = [](const dev::u32x4& v0, const dev::u32x4& v1) -> float {
    __nv_bfloat162 m0 = ts_bit_cast<__nv_bfloat162>(v0[0] & 0x7fff7fffu);
    __nv_bfloat162 m1 = ts_bit_cast<__nv_bfloat162>(v1[0] & 0x7fff7fffu);
#pragma unroll
    for (int i = 1; i < 4; ++i) {
      m0 = __hmax2(m0, ts_bit_cast<__nv_bfloat162>(v0[i] & 0x7fff7fffu));
      m1 = __hmax2(m1, ts_bit_cast<__nv_bfloat162>(v1[i] & 0x7fff7fffu));
    }
    const uint32_t m_u32 = ts_bit_cast<uint32_t>(__hmax2(m0, m1));
    return fmaxf(__uint_as_float(m_u32 << 16), __uint_as_float(m_u32 & 0xffff0000u));
  };

  auto quant_store = [&](int c, const dev::u32x4& v0, const dev::u32x4& v1, float inv) {
    dev::u32x4 q;
    q[0] = cvt_f32x4_to_e4m3x4(__uint_as_float(v0[0] << 16), __uint_as_float(v0[0] & 0xffff0000u),
                               __uint_as_float(v0[1] << 16), __uint_as_float(v0[1] & 0xffff0000u), inv);
    q[1] = cvt_f32x4_to_e4m3x4(__uint_as_float(v0[2] << 16), __uint_as_float(v0[2] & 0xffff0000u),
                               __uint_as_float(v0[3] << 16), __uint_as_float(v0[3] & 0xffff0000u), inv);
    q[2] = cvt_f32x4_to_e4m3x4(__uint_as_float(v1[0] << 16), __uint_as_float(v1[0] & 0xffff0000u),
                               __uint_as_float(v1[1] << 16), __uint_as_float(v1[1] & 0xffff0000u), inv);
    q[3] = cvt_f32x4_to_e4m3x4(__uint_as_float(v1[2] << 16), __uint_as_float(v1[2] & 0xffff0000u),
                               __uint_as_float(v1[3] << 16), __uint_as_float(v1[3] & 0xffff0000u), inv);
    dst[c] = q;
  };

  auto reduce_block = [&](float amax) -> float {
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    if ((tid & 31) == 0) red[tid >> 5] = amax;
    ts_barrier();
    if (tid < kWarps) {
      float v = red[tid];
      if constexpr (kWarps >= 8) v = fmaxf(v, __shfl_xor_sync((1u << kWarps) - 1u, v, 4));
      if constexpr (kWarps >= 4) v = fmaxf(v, __shfl_xor_sync((1u << kWarps) - 1u, v, 2));
      if constexpr (kWarps >= 2) v = fmaxf(v, __shfl_xor_sync((1u << kWarps) - 1u, v, 1));
      if (tid == 0) red[0] = v;
    }
    ts_barrier();
    return red[0];
  };

  if (k16 <= BLOCK_THREADS) {
    dev::u32x4 v0{0, 0, 0, 0}, v1{0, 0, 0, 0};
    float amax = 0.0f;
    if (tid < k16) {
      v0 = *reinterpret_cast<const dev::u32x4*>(xp + tid * 16);
      v1 = *reinterpret_cast<const dev::u32x4*>(xp + tid * 16 + 8);
      amax = vec_amax(v0, v1);
    }
    const float row_amax = reduce_block(amax);
    const float inv = row_amax > 0.0f ? (448.0f / row_amax) : 0.0f;
    if (tid == 0) x_sc[r] = row_amax * (1.0f / 448.0f);
    if (tid < k16) quant_store(tid, v0, v1, inv);
    return;
  }

  if (k16 <= 2 * BLOCK_THREADS) {
    const int c0 = tid;
    const int c1 = tid + BLOCK_THREADS;
    dev::u32x4 a0 = *reinterpret_cast<const dev::u32x4*>(xp + c0 * 16);
    dev::u32x4 a1 = *reinterpret_cast<const dev::u32x4*>(xp + c0 * 16 + 8);
    float amax = vec_amax(a0, a1);
    dev::u32x4 b0{0, 0, 0, 0}, b1{0, 0, 0, 0};
    if (c1 < k16) {
      b0 = *reinterpret_cast<const dev::u32x4*>(xp + c1 * 16);
      b1 = *reinterpret_cast<const dev::u32x4*>(xp + c1 * 16 + 8);
      amax = fmaxf(amax, vec_amax(b0, b1));
    }
    const float row_amax = reduce_block(amax);
    const float inv = row_amax > 0.0f ? (448.0f / row_amax) : 0.0f;
    if (tid == 0) x_sc[r] = row_amax * (1.0f / 448.0f);
    quant_store(c0, a0, a1, inv);
    if (c1 < k16) quant_store(c1, b0, b1, inv);
    return;
  }

  float amax = 0.0f;
  for (int c = tid; c < k16; c += BLOCK_THREADS) {
    const dev::u32x4 v0 = *reinterpret_cast<const dev::u32x4*>(xp + c * 16);
    const dev::u32x4 v1 = *reinterpret_cast<const dev::u32x4*>(xp + c * 16 + 8);
    amax = fmaxf(amax, vec_amax(v0, v1));
  }
  const float row_amax = reduce_block(amax);
  const float inv = row_amax > 0.0f ? (448.0f / row_amax) : 0.0f;
  if (tid == 0) x_sc[r] = row_amax * (1.0f / 448.0f);
  for (int c = tid; c < k16; c += BLOCK_THREADS) {
    const dev::u32x4 v0 = *reinterpret_cast<const dev::u32x4*>(xp + c * 16);
    const dev::u32x4 v1 = *reinterpret_cast<const dev::u32x4*>(xp + c * 16 + 8);
    quant_store(c, v0, v1, inv);
  }
#else
  (void)x; (void)ldx; (void)m; (void)k; (void)x_fp8; (void)x_sc;
#endif
}

// Native sm_89+ / Blackwell FP8 Tensor Core large-tile GEMM (128x128x64, 2-stage cp.async, 8 warps, 32 KB smem).
// Uses per-row dynamic FP8 quantization + 0-bank-conflict XOR-swizzled smem + back-to-back m16n8k32 MMAs.
template <bool RES, bool YF32>
TS_GLOBAL void TS_LAUNCH_BOUNDS(256)
fp8_mma_gemm_kernel(GemmParams p, const dev::u32x4* x_fp8, const float* x_sc, int m_pad) {
#if TS_BLOCKS_FP8_MMA
  constexpr int kBM = 128;
  constexpr int kBN = 128;
  constexpr int kBK = 64;

  TS_SHARED alignas(16) uint32_t xs_fp8[2][kBM][16];  // XOR-swizzled 16B chunks -> cp.async + 0 bank conflicts
  TS_SHARED alignas(16) uint32_t bs_fp8[2][kBN][16];  // XOR-swizzled 16B chunks -> cp.async + 0 bank conflicts

  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid >> 5;   // 0..7
  const int lane = tid & 31;
  const int g_lane = lane >> 2;  // 0..7
  const int t4_lane = lane & 3;  // 0..3

  const int m0 = static_cast<int>(p.m_first ? ts_block_x() : ts_block_y()) * kBM;
  const int n0 = static_cast<int>(p.m_first ? ts_block_y() : ts_block_x()) * kBN;

  const int rw = tid >> 1;    // 0..127
  const int half = tid & 1;   // 0..1 (2 chunks of 16B each)
  const int rw_sw = (rw >> 1) & 3;
  const int ch0 = ((half * 2 + 0) ^ rw_sw) * 4;
  const int ch1 = ((half * 2 + 1) ^ rw_sw) * 4;
  const bool a_live = (m0 + rw < m_pad);
  const dev::u32x4* xsrc = x_fp8 + static_cast<size_t>(a_live ? (m0 + rw) : 0) * (p.k >> 4) + half * 2;
  const uint8_t* bsrc = p.w + static_cast<size_t>(n0 + rw < p.n ? (n0 + rw) : (p.n - 1)) * p.k + half * 32;

  auto issue_stage = [&](int buf, int st) {
    const uint32_t xa0 = static_cast<uint32_t>(__cvta_generic_to_shared(&xs_fp8[buf][rw][ch0]));
    const uint32_t xa1 = static_cast<uint32_t>(__cvta_generic_to_shared(&xs_fp8[buf][rw][ch1]));
    if (a_live) {
      const dev::u32x4* xp = xsrc + static_cast<size_t>(st) * 4;
      asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], 16;\n" : : "r"(xa0), "l"(xp) : "memory");
      asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], 16;\n" : : "r"(xa1), "l"(xp + 1) : "memory");
    } else {
      *reinterpret_cast<uint4*>(&xs_fp8[buf][rw][ch0]) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&xs_fp8[buf][rw][ch1]) = make_uint4(0u, 0u, 0u, 0u);
    }
    const uint32_t ba0 = static_cast<uint32_t>(__cvta_generic_to_shared(&bs_fp8[buf][rw][ch0]));
    const uint32_t ba1 = static_cast<uint32_t>(__cvta_generic_to_shared(&bs_fp8[buf][rw][ch1]));
    const uint8_t* bp = bsrc + static_cast<size_t>(st) * kBK;
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" : : "r"(ba0), "l"(bp) : "memory");
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" : : "r"(ba1), "l"(bp + 16) : "memory");
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  // 2x4 warp grid: warp_m in 0..1 (64 M-rows = 4 tiles of 16), warp_n in 0..3 (32 N-cols = 4 tiles of 8).
  const int warp_m = warp >> 2;
  const int warp_n = warp & 3;
  const int ld_r = lane & 15;
  const int ld_h = lane >> 4;
  const int ld_sw = (ld_r >> 1) & 3;
  const int ld_ch0 = ((0 + ld_h) ^ ld_sw) * 4;
  const int ld_ch1 = ((2 + ld_h) ^ ld_sw) * 4;

  float acc[4][4][4];
#pragma unroll
  for (int mt = 0; mt < 4; ++mt)
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[mt][nt][e] = 0.0f;

  const int steps = p.k / kBK;
  if (steps > 0) {
    issue_stage(0, 0);
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    ts_barrier();
  }

  for (int st = 0; st < steps; ++st) {
    const int buf = st & 1;
    if (st + 1 < steps) issue_stage(buf ^ 1, st + 1);

    uint32_t b0[4][2], b1[4][2];
#pragma unroll
    for (int p2 = 0; p2 < 2; ++p2) {
      const int br = warp_n * 32 + p2 * 16 + ld_r;
      const uint32_t addr0 = static_cast<uint32_t>(__cvta_generic_to_shared(&bs_fp8[buf][br][ld_ch0]));
      const uint32_t addr1 = static_cast<uint32_t>(__cvta_generic_to_shared(&bs_fp8[buf][br][ld_ch1]));
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                   : "=r"(b0[p2 * 2][0]), "=r"(b0[p2 * 2 + 1][0]), "=r"(b0[p2 * 2][1]), "=r"(b0[p2 * 2 + 1][1])
                   : "r"(addr0));
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                   : "=r"(b1[p2 * 2][0]), "=r"(b1[p2 * 2 + 1][0]), "=r"(b1[p2 * 2][1]), "=r"(b1[p2 * 2 + 1][1])
                   : "r"(addr1));
    }

    // Half 0 (k=0..31): 16 back-to-back MMAs directly into acc[mt][nt]
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      uint32_t a0, a1, a2, a3;
      const uint32_t a_addr =
          static_cast<uint32_t>(__cvta_generic_to_shared(&xs_fp8[buf][warp_m * 64 + mt * 16 + ld_r][ld_ch0]));
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                   : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                   : "r"(a_addr));
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(acc[mt][nt][0]), "+f"(acc[mt][nt][1]), "+f"(acc[mt][nt][2]), "+f"(acc[mt][nt][3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[nt][0]), "r"(b0[nt][1]));
      }
    }
    // Half 1 (k=32..63): 16 back-to-back MMAs directly into acc[mt][nt]
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      uint32_t a0, a1, a2, a3;
      const uint32_t a_addr =
          static_cast<uint32_t>(__cvta_generic_to_shared(&xs_fp8[buf][warp_m * 64 + mt * 16 + ld_r][ld_ch1]));
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                   : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                   : "r"(a_addr));
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(acc[mt][nt][0]), "+f"(acc[mt][nt][1]), "+f"(acc[mt][nt][2]), "+f"(acc[mt][nt][3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b1[nt][0]), "r"(b1[nt][1]));
      }
    }

    if (st + 1 < steps) {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
      ts_barrier();
    }
  }

  auto scale_col = [&](int col) -> float {
    if (col >= p.n) return 0.0f;
    return p.row_scale ? p.row_scale[col] : nvfp4_detail::segment_scale(p.seg, col);
  };
  auto store_one = [&](int row, int col, float v, float sg) {
    if (row >= p.m || col >= p.n) return;
    float out_v = v * sg;
    if constexpr (RES) {
      const size_t roff = static_cast<size_t>(row) * p.ld_residual + col;
      if constexpr (YF32) {
        out_v += reinterpret_cast<const float*>(p.residual)[roff];
      } else {
        out_v += __uint_as_float(static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(p.residual)[roff]) << 16);
      }
    }
    out_v = apply_sq_relu_clamp(out_v, p.sq_relu_clamp);
    const size_t yoff = static_cast<size_t>(row) * p.ldy + col;
    if constexpr (YF32) {
      reinterpret_cast<float*>(p.y)[yoff] = out_v;
    } else {
      reinterpret_cast<uint16_t*>(p.y)[yoff] = ts_bit_cast<uint16_t>(__float2bfloat16_rn(out_v));
    }
  };

  float rsc0[4], rsc1[4];
#pragma unroll
  for (int mt = 0; mt < 4; ++mt) {
    const int r0 = m0 + warp_m * 64 + mt * 16 + g_lane;
    const int r1 = r0 + 8;
    rsc0[mt] = r0 < p.m ? x_sc[r0] : 0.0f;
    rsc1[mt] = r1 < p.m ? x_sc[r1] : 0.0f;
  }

#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int col = n0 + warp_n * 32 + nt * 8 + 2 * t4_lane;
    const float sg0 = scale_col(col);
    const float sg1 = scale_col(col + 1);
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      const int r0 = m0 + warp_m * 64 + mt * 16 + g_lane;
      const int r1 = r0 + 8;
      store_one(r0, col, acc[mt][nt][0] * rsc0[mt], sg0);
      store_one(r0, col + 1, acc[mt][nt][1] * rsc0[mt], sg1);
      store_one(r1, col, acc[mt][nt][2] * rsc1[mt], sg0);
      store_one(r1, col + 1, acc[mt][nt][3] * rsc1[mt], sg1);
    }
  }
#else
  (void)p; (void)x_fp8; (void)x_sc; (void)m_pad;
#endif
}

#if defined(TS_HAVE_CUBLASLT)
template <bool RES, int ROWS_PER_THREAD>
TS_GLOBAL void TS_LAUNCH_BOUNDS(256)
fp8_lt_epilogue_bf16_kernel(const uint16_t* raw, uint16_t* y, const uint16_t* residual, const float* x_sc,
                            const float* row_scale, nvfp4_detail::Segments seg, int m, int n, int ld_raw, int ldy,
                            int ld_res, float sq_relu_clamp) {
  const int r0 = static_cast<int>(ts_block_y() * ts_block_dim_y() + ts_thread_y()) * ROWS_PER_THREAD;
  const int c8 = static_cast<int>(ts_block_x() * ts_block_dim_x() + ts_thread_x());
  const int n8 = n >> 3;
  if (r0 >= m || c8 >= n8) return;
  const int c = c8 << 3;

  float wsc[8];
  if (row_scale) {
    if ((reinterpret_cast<uintptr_t>(row_scale) & 15u) == 0u) {
      const float4 s0 = *reinterpret_cast<const float4*>(row_scale + c);
      const float4 s1 = *reinterpret_cast<const float4*>(row_scale + c + 4);
      wsc[0] = s0.x;
      wsc[1] = s0.y;
      wsc[2] = s0.z;
      wsc[3] = s0.w;
      wsc[4] = s1.x;
      wsc[5] = s1.y;
      wsc[6] = s1.z;
      wsc[7] = s1.w;
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) wsc[i] = row_scale[c + i];
    }
  } else if (c + 7 < seg.end[0]) {
    const float sc = seg.scale[0];
#pragma unroll
    for (int i = 0; i < 8; ++i) wsc[i] = sc;
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) wsc[i] = nvfp4_detail::segment_scale(seg, c + i);
  }

#pragma unroll
  for (int dr = 0; dr < ROWS_PER_THREAD; ++dr) {
    const int r = r0 + dr;
    if (r >= m) break;
    const float xsc = x_sc[r];
    const dev::u32x4 yv = *reinterpret_cast<const dev::u32x4*>(raw + static_cast<size_t>(r) * ld_raw + c);
    dev::u32x4 rv{0, 0, 0, 0};
    if constexpr (RES) rv = *reinterpret_cast<const dev::u32x4*>(residual + static_cast<size_t>(r) * ld_res + c);

    dev::u32x4 ov;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float v0 = __uint_as_float(yv[i] << 16) * (xsc * wsc[2 * i]);
      float v1 = __uint_as_float(yv[i] & 0xffff0000u) * (xsc * wsc[2 * i + 1]);
      if constexpr (RES) {
        v0 += __uint_as_float(rv[i] << 16);
        v1 += __uint_as_float(rv[i] & 0xffff0000u);
      }
      if (sq_relu_clamp > 0.0f) {
        v0 = apply_sq_relu_clamp(v0, sq_relu_clamp);
        v1 = apply_sq_relu_clamp(v1, sq_relu_clamp);
      }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      ov[i] = ts_bit_cast<uint32_t>(__floats2bfloat162_rn(v0, v1));
#else
      const uint16_t b0 = ts_bit_cast<uint16_t>(__float2bfloat16_rn(v0));
      const uint16_t b1 = ts_bit_cast<uint16_t>(__float2bfloat16_rn(v1));
      ov[i] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
#endif
    }
    *reinterpret_cast<dev::u32x4*>(y + static_cast<size_t>(r) * ldy + c) = ov;
  }
}

struct Fp8LtKey {
  int m, n, k, ldc, ldd, ld_raw;
  bool res;
  bool allow_outer_vec;
  bool operator==(const Fp8LtKey& o) const {
    return m == o.m && n == o.n && k == o.k && ldc == o.ldc && ldd == o.ldd && ld_raw == o.ld_raw && res == o.res &&
           allow_outer_vec == o.allow_outer_vec;
  }
};
struct Fp8LtKeyHash {
  size_t operator()(const Fp8LtKey& k) const {
    size_t h = static_cast<size_t>(k.m);
    h = h * 1000003u ^ static_cast<size_t>(k.n);
    h = h * 1000003u ^ static_cast<size_t>(k.k);
    h = h * 1000003u ^ static_cast<size_t>(k.ldc);
    h = h * 1000003u ^ static_cast<size_t>(k.ldd);
    h = h * 1000003u ^ static_cast<size_t>(k.ld_raw);
    h = h * 1000003u ^ (static_cast<size_t>(k.res) | (static_cast<size_t>(k.allow_outer_vec) << 1));
    return h;
  }
};

struct Fp8LtPlan {
  cublasLtMatmulAlgo_t algo{};
  bool outer_vec = false;
  bool fast_accum = false;
  bool valid = false;
};

struct CublasLtFp8Ctx {
  static constexpr size_t kWsBytes = 32u * 1024u * 1024u;
  static constexpr size_t kTmpYBytes = 128u * 1024u * 1024u;
  cublasLtHandle_t handle = nullptr;
  uint8_t* ws = nullptr;
  uint16_t* tmp_y = nullptr;
  bool init_failed = false;
  std::mutex algo_mu;
  std::unordered_map<Fp8LtKey, Fp8LtPlan, Fp8LtKeyHash> plans;
};

CublasLtFp8Ctx* get_cublaslt_fp8_ctx() {
  static std::mutex mu;
  static CublasLtFp8Ctx slots[16];
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return nullptr;
  CublasLtFp8Ctx& ctx = slots[dev];
  if (ctx.handle) return &ctx;
  if (ctx.init_failed) return nullptr;
  std::lock_guard<std::mutex> lock(mu);
  if (!ctx.handle && !ctx.init_failed) {
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    const cudaError_t ex_err = cudaThreadExchangeStreamCaptureMode(&mode);
    if (ex_err != cudaSuccess) {
      TS_LOG_WARN("get_cublaslt_fp8_ctx: cudaThreadExchangeStreamCaptureMode enter failed: %s",
                  cudaGetErrorString(ex_err));
    }
    void* p_ws = nullptr;
    void* p_ty = nullptr;
    cublasLtHandle_t h = nullptr;
    if (cublasLtCreate(&h) == CUBLAS_STATUS_SUCCESS &&
        cudaMalloc(&p_ws, CublasLtFp8Ctx::kWsBytes) == cudaSuccess &&
        cudaMalloc(&p_ty, CublasLtFp8Ctx::kTmpYBytes) == cudaSuccess) {
      ctx.ws = static_cast<uint8_t*>(p_ws);
      ctx.tmp_y = static_cast<uint16_t*>(p_ty);
      ctx.handle = h;
    } else {
      if (p_ws) {
        const cudaError_t f_err = cudaFree(p_ws);
        if (f_err != cudaSuccess) TS_LOG_WARN("get_cublaslt_fp8_ctx: cudaFree(ws) failed: %s", cudaGetErrorString(f_err));
      }
      if (p_ty) {
        const cudaError_t f_err = cudaFree(p_ty);
        if (f_err != cudaSuccess) TS_LOG_WARN("get_cublaslt_fp8_ctx: cudaFree(tmp_y) failed: %s", cudaGetErrorString(f_err));
      }
      if (h) {
        const cublasStatus_t d_err = cublasLtDestroy(h);
        if (d_err != CUBLAS_STATUS_SUCCESS) TS_LOG_WARN("get_cublaslt_fp8_ctx: cublasLtDestroy failed (%d)", static_cast<int>(d_err));
      }
      ctx.init_failed = true;
    }
    if (ex_err == cudaSuccess) {
      const cudaError_t res_err = cudaThreadExchangeStreamCaptureMode(&mode);
      if (res_err != cudaSuccess) {
        TS_LOG_WARN("get_cublaslt_fp8_ctx: cudaThreadExchangeStreamCaptureMode restore failed: %s",
                    cudaGetErrorString(res_err));
      }
    }
  }
  return ctx.handle ? &ctx : nullptr;
}

template <bool RES>
bool try_launch_fp8_cublaslt(backend::Stream& s, const GemmParams& p, const dev::u32x4* d_fp8, const float* d_sc,
                             Status* out_status) {
  if (p.m < 256 || (p.n & 15) != 0 || (p.k & 63) != 0 || p.y_type != dev::DType::kBF16) return false;
  CublasLtFp8Ctx* ctx = get_cublaslt_fp8_ctx();
  if (!ctx) return false;

  const bool alias_res = RES && (p.residual == p.y);
  const int ld_raw = alias_res ? p.n : p.ldy;
  const int ldc_ov = RES ? p.ld_residual : p.ldy;
  if ((ld_raw & 7) != 0 || (p.ldy & 7) != 0 || (RES && (p.ld_residual & 7) != 0)) return false;

#if defined(TS_HAVE_CUBLASLT) && defined(CUBLAS_VER_MAJOR) && \
    (CUBLAS_VER_MAJOR > 12 || (CUBLAS_VER_MAJOR == 12 && CUBLAS_VER_MINOR >= 9))
  const bool allow_outer_vec =
      p.row_scale != nullptr && p.sq_relu_clamp == 0.0f &&
      ((reinterpret_cast<uintptr_t>(p.row_scale) | reinterpret_cast<uintptr_t>(d_sc)) & 15u) == 0u &&
      (!alias_res || p.ld_residual == p.ldy);
#else
  const bool allow_outer_vec = false;
#endif

  cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layD = nullptr, layC = nullptr, layD_raw = nullptr;
  cublasLtMatmulDesc_t run_desc = nullptr;
  struct LtCleanup {
    cublasLtMatrixLayout_t *layA, *layB, *layD, *layC, *layD_raw;
    cublasLtMatmulDesc_t* desc;
    ~LtCleanup() {
      if (*desc) cublasLtMatmulDescDestroy(*desc);
      if (*layD_raw) cublasLtMatrixLayoutDestroy(*layD_raw);
      if (*layC) cublasLtMatrixLayoutDestroy(*layC);
      if (*layD) cublasLtMatrixLayoutDestroy(*layD);
      if (*layB) cublasLtMatrixLayoutDestroy(*layB);
      if (*layA) cublasLtMatrixLayoutDestroy(*layA);
    }
  } cleanup{&layA, &layB, &layD, &layC, &layD_raw, &run_desc};

  if (cublasLtMatrixLayoutCreate(&layA, CUDA_R_8F_E4M3, p.k, p.n, p.k) != CUBLAS_STATUS_SUCCESS) return false;
  if (cublasLtMatrixLayoutCreate(&layB, CUDA_R_8F_E4M3, p.k, p.m, p.k) != CUBLAS_STATUS_SUCCESS) return false;
  if (cublasLtMatrixLayoutCreate(&layD, CUDA_R_16BF, p.n, p.m, p.ldy) != CUBLAS_STATUS_SUCCESS) return false;

  cublasLtMatrixLayout_t layC_ov = layD;
  if (RES && allow_outer_vec && p.ld_residual != p.ldy) {
    if (cublasLtMatrixLayoutCreate(&layC, CUDA_R_16BF, p.n, p.m, p.ld_residual) != CUBLAS_STATUS_SUCCESS) return false;
    layC_ov = layC;
  }
  cublasLtMatrixLayout_t layD_fb = layD;
  if (ld_raw != p.ldy) {
    if (cublasLtMatrixLayoutCreate(&layD_raw, CUDA_R_16BF, p.n, p.m, ld_raw) != CUBLAS_STATUS_SUCCESS) return false;
    layD_fb = layD_raw;
  }

  auto make_desc = [&](bool outer_vec, bool fast_accum) -> cublasLtMatmulDesc_t {
    cublasLtMatmulDesc_t d = nullptr;
    if (cublasLtMatmulDescCreate(&d, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return nullptr;
    const cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    const int8_t fa = fast_accum ? 1 : 0;
    bool ok =
        cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fa, sizeof(fa)) == CUBLAS_STATUS_SUCCESS;
#if defined(TS_HAVE_CUBLASLT) && defined(CUBLAS_VER_MAJOR) && \
    (CUBLAS_VER_MAJOR > 12 || (CUBLAS_VER_MAJOR == 12 && CUBLAS_VER_MINOR >= 9))
    if (ok && outer_vec) {
      const cublasLtMatmulMatrixScale_t sc_mode = CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
      const void* a_sc_ptr = p.row_scale;
      const void* b_sc_ptr = d_sc;
      ok = cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sc_mode, sizeof(sc_mode)) ==
               CUBLAS_STATUS_SUCCESS &&
           cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sc_mode, sizeof(sc_mode)) ==
               CUBLAS_STATUS_SUCCESS &&
           cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sc_ptr, sizeof(a_sc_ptr)) ==
               CUBLAS_STATUS_SUCCESS &&
           cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sc_ptr, sizeof(b_sc_ptr)) ==
               CUBLAS_STATUS_SUCCESS;
    }
#else
    (void)outer_vec;
#endif
    if (!ok) {
      cublasLtMatmulDescDestroy(d);
      return nullptr;
    }
    return d;
  };

  const Fp8LtKey key{p.m, p.n, p.k, ldc_ov, p.ldy, ld_raw, RES, allow_outer_vec};
  Fp8LtPlan plan{};
  bool cached = false;
  {
    std::lock_guard<std::mutex> lock(ctx->algo_mu);
    auto it = ctx->plans.find(key);
    if (it != ctx->plans.end()) {
      plan = it->second;
      cached = true;
    }
  }
  if (!cached) {
    Fp8LtPlan built{};
    do {
      cublasLtMatmulPreference_t pref = nullptr;
      if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) break;
      size_t ws_sz = CublasLtFp8Ctx::kWsBytes;
      const cublasStatus_t pref_err =
          cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz));
      if (pref_err != CUBLAS_STATUS_SUCCESS) {
        TS_LOG_WARN("try_launch_fp8_cublaslt: cublasLtMatmulPreferenceSetAttribute failed (%d)",
                    static_cast<int>(pref_err));
        const cublasStatus_t d_err = cublasLtMatmulPreferenceDestroy(pref);
        if (d_err != CUBLAS_STATUS_SUCCESS) {
          TS_LOG_WARN("try_launch_fp8_cublaslt: cublasLtMatmulPreferenceDestroy failed (%d)", static_cast<int>(d_err));
        }
        break;
      }

      constexpr int kReqAlgos = 8;
      cublasLtMatmulHeuristicResult_t results[kReqAlgos]{};
      int found = 0;

      // 4-tier probe: (outer_vec=1, fast_accum=1) -> (1, 0) -> (0, 1) -> (0, 0).
      auto try_heuristic = [&](bool outer_vec, bool fast_accum) -> bool {
        cublasLtMatmulDesc_t probe_desc = make_desc(outer_vec, fast_accum);
        if (!probe_desc) return false;
        cublasLtMatrixLayout_t c_lay = outer_vec ? layC_ov : layD_fb;
        cublasLtMatrixLayout_t d_lay = outer_vec ? layD : layD_fb;
        found = 0;
        const cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(ctx->handle, probe_desc, layA, layB, c_lay, d_lay,
                                                                 pref, kReqAlgos, results, &found);
        cublasLtMatmulDescDestroy(probe_desc);
        if (st != CUBLAS_STATUS_SUCCESS || found <= 0) return false;
        for (int i = 0; i < found; ++i) {
          if (results[i].state == CUBLAS_STATUS_SUCCESS && results[i].workspaceSize <= CublasLtFp8Ctx::kWsBytes) {
            built.algo = results[i].algo;
            built.outer_vec = outer_vec;
            built.fast_accum = fast_accum;
            return true;
          }
        }
        return false;
      };

      if ((allow_outer_vec && (try_heuristic(true, true) || try_heuristic(true, false))) ||
          try_heuristic(false, true) || try_heuristic(false, false)) {
        built.valid = true;
      }
      const cublasStatus_t d_err = cublasLtMatmulPreferenceDestroy(pref);
      if (d_err != CUBLAS_STATUS_SUCCESS) {
        TS_LOG_WARN("try_launch_fp8_cublaslt: cublasLtMatmulPreferenceDestroy failed (%d)", static_cast<int>(d_err));
      }
    } while (false);

    std::lock_guard<std::mutex> lock(ctx->algo_mu);
    auto [it, inserted] = ctx->plans.emplace(key, built);
    (void)inserted;
    plan = it->second;
  }

  if (!plan.valid) return false;

  cudaStream_t cu_stream = static_cast<cudaStream_t>(s.native_handle());
  run_desc = make_desc(plan.outer_vec, plan.fast_accum);
  if (!run_desc) return false;

  if (plan.outer_vec) {
    const float one = 1.0f;
    const float beta = RES ? 1.0f : 0.0f;
    const void* c_ptr = RES ? static_cast<const void*>(p.residual) : static_cast<const void*>(p.y);
    if (cublasLtMatmul(ctx->handle, run_desc, &one, p.w, layA, d_fp8, layB, &beta, c_ptr, layC_ov, p.y, layD,
                       &plan.algo, ctx->ws, CublasLtFp8Ctx::kWsBytes, cu_stream) != CUBLAS_STATUS_SUCCESS) {
      return false;
    }
    *out_status = Status::ok();
    return true;
  }

  if (alias_res && static_cast<size_t>(p.m) * static_cast<size_t>(p.n) * 2u > CublasLtFp8Ctx::kTmpYBytes) return false;
  uint16_t* d_raw = alias_res ? ctx->tmp_y : static_cast<uint16_t*>(p.y);

  const float one = 1.0f, zero = 0.0f;
  if (cublasLtMatmul(ctx->handle, run_desc, &one, p.w, layA, d_fp8, layB, &zero, d_raw, layD_fb, d_raw, layD_fb,
                     &plan.algo, ctx->ws, CublasLtFp8Ctx::kWsBytes, cu_stream) != CUBLAS_STATUS_SUCCESS) {
    return false;
  }

  const int n8 = p.n >> 3;
  if (n8 <= 32) {
    // Narrow N (e.g. hc.down N=256 -> n8=32): pack 4 rows per 128-thread CTA (100% active lanes, 4x fewer CTAs).
    const dim3 block(32u, 4u);
    const dim3 grid(1u, static_cast<uint32_t>(backend::div_up(p.m, 4)));
    *out_status = TS_LAUNCH((fp8_lt_epilogue_bf16_kernel<RES, 1>), grid, block, 0, s, d_raw,
                            static_cast<uint16_t*>(p.y), static_cast<const uint16_t*>(p.residual), d_sc, p.row_scale,
                            p.seg, p.m, p.n, ld_raw, p.ldy, p.ld_residual, p.sq_relu_clamp);
  } else {
    // 4 rows/thread -> 4x row_scale reuse and 4x fewer CTAs across wide N (e.g. in_proj N=12288, o_proj N=2048).
    const uint32_t bx = n8 <= 64 ? 64u : (n8 <= 128 ? 128u : 256u);
    const dim3 grid(static_cast<uint32_t>((static_cast<uint32_t>(n8) + bx - 1u) / bx),
                    static_cast<uint32_t>(backend::div_up(p.m, 4)));
    *out_status = TS_LAUNCH((fp8_lt_epilogue_bf16_kernel<RES, 4>), grid, dim3(bx), 0, s, d_raw,
                            static_cast<uint16_t*>(p.y), static_cast<const uint16_t*>(p.residual), d_sc, p.row_scale,
                            p.seg, p.m, p.n, ld_raw, p.ldy, p.ld_residual, p.sq_relu_clamp);
  }
  return true;
}
#endif

template <bool RES>
Status launch_fp8_mma_res(backend::Stream& s, const GemmParams& p, int mtiles) {
  const int steps = p.k / 64;
  const int m_pad = (p.m + 15) & ~15;
  const size_t fp8_bytes = ((static_cast<size_t>(m_pad) * steps * 64 + 255) & ~size_t(255));
  const size_t sc_bytes = static_cast<size_t>(m_pad) * (mtiles == 0 ? 1 : steps) * 4;
  uint8_t* scratch = get_fp8_quant_scratch(s, fp8_bytes + sc_bytes);
  if (!scratch) {
    return invalid_argument("fp8: pre-quant scratch exceeded (%zu bytes)", fp8_bytes + sc_bytes);
  }
  dev::u32x4* d_fp8 = reinterpret_cast<dev::u32x4*>(scratch);
  float* d_sc = reinterpret_cast<float*>(scratch + fp8_bytes);
  if (mtiles == 0) {
    if (p.k <= 2048) {
      TS_RETURN_IF_ERROR(TS_LAUNCH((fp8_quant_x_row_kernel<128>), dim3(m_pad), dim3(128), 0, s, p.x, p.ldx, p.m, p.k,
                                   d_fp8, d_sc));
    } else {
      TS_RETURN_IF_ERROR(TS_LAUNCH((fp8_quant_x_row_kernel<256>), dim3(m_pad), dim3(256), 0, s, p.x, p.ldx, p.m, p.k,
                                   d_fp8, d_sc));
    }
#if defined(TS_HAVE_CUBLASLT)
    {
      Status lt_st;
      if (try_launch_fp8_cublaslt<RES>(s, p, d_fp8, d_sc, &lt_st)) return lt_st;
    }
#endif
    const int gm = backend::div_up(p.m, 128);
    const int gn = backend::div_up(p.n, 128);
    const dim3 grid(p.m_first ? gm : gn, p.m_first ? gn : gm);
    if (p.y_type == dev::DType::kF32)
      return TS_LAUNCH((fp8_mma_gemm_kernel<RES, true>), grid, dim3(256), 0, s, p, d_fp8, d_sc, m_pad);
    return TS_LAUNCH((fp8_mma_gemm_kernel<RES, false>), grid, dim3(256), 0, s, p, d_fp8, d_sc, m_pad);
  }
  const int qthreads = m_pad * steps * 4;
  TS_RETURN_IF_ERROR(TS_LAUNCH(fp8_quant_x_kernel, dim3(backend::div_up(qthreads, 256)), dim3(256), 0, s, p.x, p.ldx,
                               p.m, m_pad, steps, d_fp8, d_sc));

  const bool ultra_narrow = (p.n <= 6144);
  const int bn = ultra_narrow ? 8 : 16;
  const int gm = backend::div_up(p.m, 16 * mtiles);
  const int gn = backend::div_up(p.n, bn);
  const dim3 grid(p.m_first ? gm : gn, p.m_first ? gn : gm);
  if (ultra_narrow) {
    if (mtiles == 1) {
      if (p.y_type == dev::DType::kF32)
        return TS_LAUNCH((fp8_mma_small_kernel<RES, true, 1, 1, 8>), grid, dim3(256), 0, s, p, d_fp8, d_sc);
      return TS_LAUNCH((fp8_mma_small_kernel<RES, false, 1, 1, 8>), grid, dim3(256), 0, s, p, d_fp8, d_sc);
    }
    if (mtiles == 2) {
      if (p.y_type == dev::DType::kF32)
        return TS_LAUNCH((fp8_mma_small_kernel<RES, true, 2, 1, 8>), grid, dim3(256), 0, s, p, d_fp8, d_sc);
      return TS_LAUNCH((fp8_mma_small_kernel<RES, false, 2, 1, 8>), grid, dim3(256), 0, s, p, d_fp8, d_sc);
    }
    if (p.y_type == dev::DType::kF32)
      return TS_LAUNCH((fp8_mma_small_kernel<RES, true, 3, 1, 8>), grid, dim3(256), 0, s, p, d_fp8, d_sc);
    return TS_LAUNCH((fp8_mma_small_kernel<RES, false, 3, 1, 8>), grid, dim3(256), 0, s, p, d_fp8, d_sc);
  }
  if (mtiles == 1) {
    if (p.y_type == dev::DType::kF32)
      return TS_LAUNCH((fp8_mma_small_kernel<RES, true, 1, 2, 8>), grid, dim3(256), 0, s, p, d_fp8, d_sc);
    return TS_LAUNCH((fp8_mma_small_kernel<RES, false, 1, 2, 8>), grid, dim3(256), 0, s, p, d_fp8, d_sc);
  }
  if (mtiles == 2) {
    if (p.y_type == dev::DType::kF32)
      return TS_LAUNCH((fp8_mma_small_kernel<RES, true, 2, 2, 8>), grid, dim3(256), 0, s, p, d_fp8, d_sc);
    return TS_LAUNCH((fp8_mma_small_kernel<RES, false, 2, 2, 8>), grid, dim3(256), 0, s, p, d_fp8, d_sc);
  }
  if (p.y_type == dev::DType::kF32)
    return TS_LAUNCH((fp8_mma_small_kernel<RES, true, 3, 2, 8>), grid, dim3(256), 0, s, p, d_fp8, d_sc);
  return TS_LAUNCH((fp8_mma_small_kernel<RES, false, 3, 2, 8>), grid, dim3(256), 0, s, p, d_fp8, d_sc);
}
#else  // !defined(TS_DEVICE_CUDA)
// ---- Native RDNA4 (gfx1201) FP8 WMMA Prefill GEMM (128x128x64, 2-stage double-buffered LDS) ----

struct HipFp8QuantScratch {
  static constexpr size_t kCapBytes = 64u * 1024u * 1024u;
  uint8_t* ptr = nullptr;
};

uint8_t* get_hip_fp8_quant_scratch() {
  static std::mutex mu;
  static HipFp8QuantScratch slots[16];
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) return nullptr;
  if (slots[dev].ptr) return slots[dev].ptr;
  std::lock_guard<std::mutex> lock(mu);
  if (!slots[dev].ptr) {
    hipStreamCaptureMode mode = hipStreamCaptureModeRelaxed;
    const hipError_t ex_err = hipThreadExchangeStreamCaptureMode(&mode);
    if (ex_err != hipSuccess) {
      TS_LOG_WARN("get_hip_fp8_quant_scratch: hipThreadExchangeStreamCaptureMode enter failed: %s",
                  hipGetErrorString(ex_err));
    }
    void* p = nullptr;
    const hipError_t alloc_err = hipMalloc(&p, HipFp8QuantScratch::kCapBytes);
    if (alloc_err == hipSuccess) {
      slots[dev].ptr = static_cast<uint8_t*>(p);
    } else {
      TS_LOG_WARN("get_hip_fp8_quant_scratch: hipMalloc(%zu) failed: %s",
                  HipFp8QuantScratch::kCapBytes, hipGetErrorString(alloc_err));
    }
    if (ex_err == hipSuccess) {
      const hipError_t res_err = hipThreadExchangeStreamCaptureMode(&mode);
      if (res_err != hipSuccess) {
        TS_LOG_WARN("get_hip_fp8_quant_scratch: hipThreadExchangeStreamCaptureMode restore failed: %s",
                    hipGetErrorString(res_err));
      }
    }
  }
  return slots[dev].ptr;
}

// Per-row BF16 -> E4M3FN activation quantization using gfx12 hardware v_cvt_pk_fp8_f32.
// Grid: (m), Block: 256.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256)
fp8_quant_x_row_gfx12_kernel(const uint16_t* x, int ldx, int m, int k, dev::u32x4* x_fp8, float* x_sc) {
#if defined(__gfx1201__) || defined(__gfx1200__)
  const int r = static_cast<int>(ts_block_x());
  if (r >= m) return;
  const int tid = static_cast<int>(ts_thread_x());
  const int lane = static_cast<int>(ts_lane());
  const int warp = static_cast<int>(ts_warp());

  const dev::u32x4* xp4 = reinterpret_cast<const dev::u32x4*>(x + static_cast<size_t>(r) * ldx);
  const int k8 = k >> 3;
  float amax = 0.0f;
  for (int i = tid; i < k8; i += 256) {
    const dev::u32x4 v = xp4[i];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      amax = fmaxf(amax, fabsf(__uint_as_float(v[j] << 16)));
      amax = fmaxf(amax, fabsf(__uint_as_float(v[j] & 0xffff0000u)));
    }
  }
  amax = ts_warp_max(amax);
  TS_SHARED float red[8];
  if (lane == 0) red[warp] = amax;
  ts_barrier();
  float rmax = red[0];
#pragma unroll
  for (int w = 1; w < 8; ++w) rmax = fmaxf(rmax, red[w]);

  const float sc = rmax > 0.0f ? (rmax * (1.0f / 440.0f)) : 0.0f;
  const float inv_sc = rmax > 0.0f ? (440.0f / rmax) : 0.0f;
  if (tid == 0) x_sc[r] = sc;

  dev::u32x4* dst = x_fp8 + static_cast<size_t>(r) * (k >> 4);
  const int k16 = k >> 4;
  for (int i = tid; i < k16; i += 256) {
    const dev::u32x4 v0 = xp4[2 * i];
    const dev::u32x4 v1 = xp4[2 * i + 1];
    dev::u32x4 out;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float a0 = __uint_as_float(v0[2 * j] << 16) * inv_sc;
      const float a1 = __uint_as_float(v0[2 * j] & 0xffff0000u) * inv_sc;
      const float a2 = __uint_as_float(v0[2 * j + 1] << 16) * inv_sc;
      const float a3 = __uint_as_float(v0[2 * j + 1] & 0xffff0000u) * inv_sc;
      uint32_t u = __builtin_amdgcn_cvt_pk_fp8_f32(a0, a1, 0u, false);
      out[j] = __builtin_amdgcn_cvt_pk_fp8_f32(a2, a3, u, true);

      const float b0 = __uint_as_float(v1[2 * j] << 16) * inv_sc;
      const float b1 = __uint_as_float(v1[2 * j] & 0xffff0000u) * inv_sc;
      const float b2 = __uint_as_float(v1[2 * j + 1] << 16) * inv_sc;
      const float b3 = __uint_as_float(v1[2 * j + 1] & 0xffff0000u) * inv_sc;
      uint32_t w = __builtin_amdgcn_cvt_pk_fp8_f32(b0, b1, 0u, false);
      out[2 + j] = __builtin_amdgcn_cvt_pk_fp8_f32(b2, b3, w, true);
    }
    dst[i] = out;
  }
#else
  (void)x; (void)ldx; (void)m; (void)k; (void)x_fp8; (void)x_sc;
#endif
}

template <gemm_detail::Epi EPI, bool YF32>
TS_GLOBAL void TS_LAUNCH_BOUNDS(256)
fp8_wmma_gemm_gfx12_kernel(GemmParams p, const uint8_t* x_fp8, const float* x_sc) {
#if defined(__gfx1201__) || defined(__gfx1200__)
  using int2_v = int __attribute__((ext_vector_type(2)));
  constexpr bool kGlu = (EPI == gemm_detail::Epi::kSwiglu);
  constexpr bool kRes = (EPI == gemm_detail::Epi::kResidual);
  constexpr dev::DType kY = YF32 ? dev::DType::kF32 : dev::DType::kBF16;
  constexpr int kBM = 128;
  constexpr int kBN = 128;
  constexpr int kBK = 64;
  constexpr int kStride = 80;  // 64 + 16 bytes bank-conflict padding
  constexpr int kNOut = kGlu ? (kBN / 2) : kBN;

  TS_SHARED __attribute__((aligned(16))) union {
    struct {
      uint8_t x[2][kBM][kStride];
      uint8_t w[2][kBN][kStride];
    } ab;
    float out[64 * kBN];
  } smem;

  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int m0 = static_cast<int>(p.m_first ? ts_block_x() : ts_block_y()) * kBM;
  const int n0 = static_cast<int>(p.m_first ? ts_block_y() : ts_block_x()) * kNOut;
  const int wm = (warp >> 2) * 64;
  const int wn = (warp & 3) * 32;

  const int lr = tid >> 1;          // 0..127
  const int lc = (tid & 1) << 5;    // 0 or 32
  const int xr_live = (m0 + lr < p.m) ? (m0 + lr) : m0;
  const uint8_t* xrow = x_fp8 + static_cast<size_t>(xr_live) * p.k + lc;

  const int w_rel = kGlu ? (lr & 63) : lr;
  const bool w_is_up = kGlu && (lr >= 64);
  const int wr_live = (n0 + w_rel < p.n) ? (n0 + w_rel) : n0;
  const uint8_t* wrow = (w_is_up ? p.w_up : p.w) + static_cast<size_t>(wr_live) * p.k + lc;

  const int steps = p.k / kBK;
  auto fetch = [&](int st, dev::u32x4& x0, dev::u32x4& x1, dev::u32x4& w0, dev::u32x4& w1) {
    const dev::u32x4* xp = reinterpret_cast<const dev::u32x4*>(xrow + static_cast<size_t>(st) * kBK);
    const dev::u32x4* wp = reinterpret_cast<const dev::u32x4*>(wrow + static_cast<size_t>(st) * kBK);
    x0 = xp[0];
    x1 = xp[1];
    w0 = wp[0];
    w1 = wp[1];
  };
  auto put = [&](int buf, const dev::u32x4& x0, const dev::u32x4& x1, const dev::u32x4& w0, const dev::u32x4& w1) {
    dev::u32x4* xd = reinterpret_cast<dev::u32x4*>(&smem.ab.x[buf][lr][lc]);
    dev::u32x4* wd = reinterpret_cast<dev::u32x4*>(&smem.ab.w[buf][lr][lc]);
    xd[0] = x0;
    xd[1] = x1;
    wd[0] = w0;
    wd[1] = w1;
  };

  tile::float8 acc[4][2];
  const tile::float8 zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 2; ++j) acc[i][j] = zero8;

  dev::u32x4 rx0, rx1, rw0, rw1;
  if (steps > 0) {
    fetch(0, rx0, rx1, rw0, rw1);
    put(0, rx0, rx1, rw0, rw1);
    ts_barrier();
  }

  const int lrow = lane & 15;
  const int lk = (lane >> 4) * 8;
  for (int st = 0; st < steps; ++st) {
    const int cur = st & 1;
    const int nxt = cur ^ 1;
    const bool more = (st + 1 < steps);
    if (more) fetch(st + 1, rx0, rx1, rw0, rw1);

#pragma unroll
    for (int ks = 0; ks < kBK; ks += 16) {
      int2_v a[4], b[2];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        a[i] = *reinterpret_cast<const int2_v*>(&smem.ab.x[cur][wm + i * 16 + lrow][ks + lk]);
#pragma unroll
      for (int j = 0; j < 2; ++j)
        b[j] = *reinterpret_cast<const int2_v*>(&smem.ab.w[cur][wn + j * 16 + lrow][ks + lk]);
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a[i], b[j], acc[i][j]);
          tile::pin(acc[i][j]);
        }
    }
    if (more) {
      put(nxt, rx0, rx1, rw0, rw1);
      ts_barrier();
    }
  }

  if constexpr (!kGlu) {
    const int r_base = 8 * (lane >> 4);
    const int c_off = lane & 15;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int n = n0 + wn + j * 16 + c_off;
      if (n >= p.n) continue;
      const float wsc = p.row_scale ? p.row_scale[n] : nvfp4_detail::segment_scale(p.seg, n);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int m = m0 + wm + i * 16 + r_base + e;
          if (m < p.m) {
            float v = acc[i][j][e] * x_sc[m] * wsc;
            if constexpr (kRes) v += dev::load_elem(kY, p.residual, static_cast<size_t>(m) * p.ld_residual + n);
            v = apply_sq_relu_clamp(v, p.sq_relu_clamp);
            dev::store_elem(kY, p.y, static_cast<size_t>(m) * p.ldy + n, v);
          }
        }
      }
    }
  } else {
    ts_barrier();
    float* out = smem.out;
    for (int h = 0; h < 2; ++h) {
      if ((warp >> 2) == h) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
          for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e)
              out[(i * 16 + 8 * (lane >> 4) + e) * kBN + wn + j * 16 + (lane & 15)] = acc[i][j][e];
      }
      ts_barrier();
      for (int idx = tid; idx < 64 * kNOut; idx += 256) {
        const int r_loc = idx >> 6;
        const int c_loc = idx & 63;
        const int m = m0 + h * 64 + r_loc;
        const int n = n0 + c_loc;
        if (m < p.m && n < p.n) {
          const float xs = x_sc[m];
          const float sg = p.row_scale ? p.row_scale[n] : nvfp4_detail::segment_scale(p.seg, n);
          const float su = p.row_scale_up ? p.row_scale_up[n] : nvfp4_detail::segment_scale(p.seg_up, n);
          const float g = out[r_loc * kBN + c_loc] * xs * sg;
          const float u = out[r_loc * kBN + 64 + c_loc] * xs * su;
          dev::store_elem(kY, p.y, static_cast<size_t>(m) * p.ldy + n, dev::silu(g) * u);
        }
      }
      ts_barrier();
    }
  }
#else
  (void)p; (void)x_fp8; (void)x_sc;
#endif
}

bool try_launch_fp8_wmma_gfx12(backend::Stream& s, const GemmParams& p, Status* out_status) {
  if (p.m < 32 || (p.k % 64) != 0 || (p.k & 15) != 0) return false;
  uint8_t* scratch = get_hip_fp8_quant_scratch();
  const size_t fp8_bytes = (static_cast<size_t>(p.m) * static_cast<size_t>(p.k) + 255u) & ~size_t(255u);
  const size_t sc_bytes = static_cast<size_t>(p.m) * sizeof(float);
  if (!scratch || fp8_bytes + sc_bytes > HipFp8QuantScratch::kCapBytes) return false;

  dev::u32x4* d_fp8 = reinterpret_cast<dev::u32x4*>(scratch);
  float* d_sc = reinterpret_cast<float*>(scratch + fp8_bytes);
  Status st = TS_LAUNCH(fp8_quant_x_row_gfx12_kernel, dim3(static_cast<unsigned>(p.m)), dim3(256), 0, s, p.x, p.ldx,
                        p.m, p.k, d_fp8, d_sc);
  if (!st.is_ok()) {
    *out_status = st;
    return true;
  }
  const unsigned gm = static_cast<unsigned>(backend::div_up(p.m, 128));
  const unsigned gn = static_cast<unsigned>(backend::div_up(p.n, p.glu ? 64 : 128));
  const dim3 grid(p.m_first ? gm : gn, p.m_first ? gn : gm);
  const bool f32 = (p.y_type == dev::DType::kF32);
  if (p.glu) {
    *out_status = f32 ? TS_LAUNCH((fp8_wmma_gemm_gfx12_kernel<gemm_detail::Epi::kSwiglu, true>), grid, dim3(256), 0, s,
                                  p, scratch, d_sc)
                      : TS_LAUNCH((fp8_wmma_gemm_gfx12_kernel<gemm_detail::Epi::kSwiglu, false>), grid, dim3(256), 0, s,
                                  p, scratch, d_sc);
  } else if (p.residual) {
    *out_status = f32 ? TS_LAUNCH((fp8_wmma_gemm_gfx12_kernel<gemm_detail::Epi::kResidual, true>), grid, dim3(256), 0,
                                  s, p, scratch, d_sc)
                      : TS_LAUNCH((fp8_wmma_gemm_gfx12_kernel<gemm_detail::Epi::kResidual, false>), grid, dim3(256), 0,
                                  s, p, scratch, d_sc);
  } else {
    *out_status = f32 ? TS_LAUNCH((fp8_wmma_gemm_gfx12_kernel<gemm_detail::Epi::kNone, true>), grid, dim3(256), 0, s, p,
                                  scratch, d_sc)
                      : TS_LAUNCH((fp8_wmma_gemm_gfx12_kernel<gemm_detail::Epi::kNone, false>), grid, dim3(256), 0, s,
                                  p, scratch, d_sc);
  }
  return true;
}
#endif

// Portable BF16 GEMV partition shared by CUDA and HIP dual-format paired GEMV kernels.
// Streams BF16 weights with non-temporal loads while reading shared activations from L2.
template <int B, int BF16_KS, int WARPS>
TS_DEVICE void bf16_paired_rows(const uint16_t* w_bf16, int n, int k, const uint16_t* x, int ldx,
                                int nb, uint16_t* y_bf16, int ld_bf16, int block) {
  static_assert(WARPS % BF16_KS == 0 && TS_WARP_SIZE == 32);
  const int lane = static_cast<int>(ts_lane());
  const int warp = static_cast<int>(ts_warp());
  const int kslice = warp % BF16_KS;
  const int unit = warp / BF16_KS;
  constexpr int kUnits = WARPS / BF16_KS;
  const int row = block * kUnits + unit;
  const int live_row = row < n ? row : (n - 1);

  const int total_vec8 = k >> 3;  // k % 64 == 0
  const int per_slice = (total_vec8 + BF16_KS - 1) / BF16_KS;
  const int beg = kslice * per_slice;
  const int end = min(total_vec8, beg + per_slice);

  const dev::u32x4* wrow = reinterpret_cast<const dev::u32x4*>(w_bf16 + static_cast<size_t>(live_row) * k);
  const uint16_t* xrow[B];
#pragma unroll
  for (int b = 0; b < B; ++b) xrow[b] = x + static_cast<size_t>(b < nb ? b : nb - 1) * ldx;

  float acc[B] = {};
  for (int v = beg + lane; v < end; v += TS_WARP_SIZE) {
    const dev::u32x4 wv = ts_nt_load(wrow + v);
    float wf[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      wf[2 * j] = dev::from_bf16(wv[j]);
      wf[2 * j + 1] = dev::from_bf16(wv[j] >> 16);
    }
#pragma unroll
    for (int b = 0; b < B; ++b) {
      const dev::u32x4 xv = reinterpret_cast<const dev::u32x4*>(xrow[b])[v];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        acc[b] = fmaf(wf[2 * j], dev::from_bf16(xv[j]), acc[b]);
        acc[b] = fmaf(wf[2 * j + 1], dev::from_bf16(xv[j] >> 16), acc[b]);
      }
    }
  }
  if constexpr (BF16_KS == 1) {
    if (row >= n) return;
#pragma unroll
    for (int b = 0; b < B; ++b) {
      if (b >= nb) break;
      const float sum = ts_warp_sum(acc[b]);
      if (lane == 0) y_bf16[static_cast<size_t>(b) * ld_bf16 + row] = static_cast<uint16_t>(dev::to_bf16(sum));
    }
    return;
  } else {
    TS_SHARED float part[WARPS][B];
#pragma unroll
    for (int b = 0; b < B; ++b) {
      const float sum = ts_warp_sum(acc[b]);
      if (lane == 0) part[warp][b] = sum;
    }
    ts_barrier();
    if (kslice == 0 && lane == 0 && row < n) {
#pragma unroll
      for (int b = 0; b < B; ++b) {
        if (b >= nb) break;
        float total = 0.0f;
#pragma unroll
        for (int j = 0; j < BF16_KS; ++j) total += part[warp + j][b];
        y_bf16[static_cast<size_t>(b) * ld_bf16 + row] = static_cast<uint16_t>(dev::to_bf16(total));
      }
    }
  }
}

}  // namespace fp8_detail

#if defined(TS_DEVICE_CUDA)
#include "blocks/fp8_cuda.cuh"
namespace {
bool is_blackwell_cuda_arch(const char* arch) {
  return arch && (std::strncmp(arch, "sm_10", 5) == 0 || std::strncmp(arch, "sm_11", 5) == 0 ||
                  std::strncmp(arch, "sm_12", 5) == 0);
}
}  // namespace
#endif

#if defined(TS_DEVICE_HIP) || defined(TS_DEVICE_CUDA)
namespace fp8_col_sparse_detail {

// CUDA e4m3x4_to_h2x2 produces unscaled E4M3FN values (scale 1.0f).
// HIP fp8_detail::e4m3x4_to_h2 produces values scaled by 2^-8 (caller multiplies by 256.0f).
#if defined(TS_DEVICE_CUDA)
constexpr float kColSparseWScale = 1.0f;
#else
constexpr float kColSparseWScale = 256.0f;
#endif

struct Scratch {
  float* acc = nullptr;          // [max_tokens, max_n] zero-initialized
  uint32_t* done_cnt = nullptr;  // [max_n / 512] zero-initialized
  int max_tokens = 0;
  int max_n = 0;
};

static std::mutex g_mu;
static std::unordered_map<int, Scratch> g_per_dev;

inline bool stream_is_capturing(backend::Stream& s) {
#if defined(TS_DEVICE_CUDA)
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  return cudaStreamIsCapturing(static_cast<cudaStream_t>(s.native_handle()), &cap) != cudaSuccess ||
         cap != cudaStreamCaptureStatusNone;
#else
  hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
  return hipStreamIsCapturing(static_cast<hipStream_t>(s.native_handle()), &cap) != hipSuccess ||
         cap != hipStreamCaptureStatusNone;
#endif
}

inline int current_device_id() {
  int dev = -1;
#if defined(TS_DEVICE_CUDA)
  if (cudaGetDevice(&dev) != cudaSuccess) return -1;
#else
  if (hipGetDevice(&dev) != hipSuccess) return -1;
#endif
  return dev;
}

inline void free_dev_ptr(void* p) {
  if (!p) return;
#if defined(TS_DEVICE_CUDA)
  (void)cudaFree(p);
#else
  (void)hipFree(p);
#endif
}

TS_DEVICE uint32_t ld_col_u32(const uint32_t* ptr) {
#if defined(TS_DEVICE_CUDA)
  return __ldcs(ptr);
#else
  return ts_nt_load(ptr);
#endif
}

// Lossless ReLU^2 activation-sparse GEMV over column-major FP8 [K, N] + per-row FP32 scales[N].
// 128 threads/CTA (4 warps), 4 contiguous output columns per thread (512 B coalesced burst per active k).
// Double-buffered SMEM compaction avoids a trailing barrier between 128-element chunks.
// Self-resetting last-CTA epilogue makes the kernel safe for graph capture replay with no memset launch.
template <int B>
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) colmajor_sparse_gemv_kernel(
    const uint16_t* TS_RESTRICT x, int ldx, const uint8_t* TS_RESTRICT w_col,
    const float* TS_RESTRICT row_scales, uint16_t* TS_RESTRICT y, int ldy,
    float* TS_RESTRICT scratch, uint32_t* TS_RESTRICT done_cnt, int n, int k, int k_splits) {
  static_assert(B >= 1 && B <= 4 && TS_WARP_SIZE == 32);
  TS_SHARED uint32_t s_warp_cnt[2][4];
  TS_SHARED uint16_t s_k[2][128];
  TS_SHARED float s_x[2][B][128];
  TS_SHARED uint32_t s_is_last;

  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const uint32_t lane_mask = (1u << lane) - 1u;

  const uint32_t n_tile = ts_block_x();
  const int k_split = static_cast<int>(ts_block_y());
  const uint32_t col4 = n_tile * 512u + static_cast<uint32_t>(tid) * 4u;

  const int n_chunks = k >> 7;
  const size_t n_u32 = static_cast<size_t>(n >> 2);
  const uint32_t* w_col_u32 = reinterpret_cast<const uint32_t*>(w_col) + static_cast<size_t>(col4 >> 2);

  float acc[B][4] = {};
  int step = 0;
  for (int c_idx = k_split; c_idx < n_chunks; c_idx += k_splits, ++step) {
    const int buf = step & 1;
    const int k0 = c_idx << 7;
    uint16_t bits_b[B];
    bool nz = false;
#pragma unroll
    for (int b = 0; b < B; ++b) {
      bits_b[b] = x[static_cast<size_t>(b) * ldx + k0 + tid];
      if ((bits_b[b] & 0x7fffu) != 0u) nz = true;
    }

    const uint32_t mask = ts_ballot(nz ? 1 : 0);
    const uint32_t w_cnt = static_cast<uint32_t>(__popc(mask));
    const uint32_t w_rank = static_cast<uint32_t>(__popc(mask & lane_mask));
    if (lane == 0) s_warp_cnt[buf][warp] = w_cnt;
    ts_barrier();

    uint32_t w_base = 0u;
    if (warp > 0) w_base += s_warp_cnt[buf][0];
    if (warp > 1) w_base += s_warp_cnt[buf][1];
    if (warp > 2) w_base += s_warp_cnt[buf][2];
    const uint32_t nz_cnt =
        s_warp_cnt[buf][0] + s_warp_cnt[buf][1] + s_warp_cnt[buf][2] + s_warp_cnt[buf][3];
    if (nz_cnt == 0u) continue;

    if (nz) {
      const uint32_t pos = w_base + w_rank;
      s_k[buf][pos] = static_cast<uint16_t>(tid);
#pragma unroll
      for (int b = 0; b < B; ++b) s_x[buf][b][pos] = dev::from_bf16(bits_b[b]);
    }
    ts_barrier();

    const uint32_t* w_base_ptr = w_col_u32 + static_cast<size_t>(k0) * n_u32;
    for (uint32_t i = 0; i < nz_cnt; ++i) {
      const uint32_t kl = s_k[buf][i];
      const uint32_t w32 = ld_col_u32(w_base_ptr + static_cast<size_t>(kl) * n_u32);
      float wf[4];
#if defined(TS_DEVICE_CUDA)
      __half2 h0, h1;
      fp8_cuda_detail::e4m3x4_to_h2x2(w32, h0, h1);
      const float2 f0 = __half22float2(h0);
      const float2 f1 = __half22float2(h1);
      wf[0] = f0.x;
      wf[1] = f0.y;
      wf[2] = f1.x;
      wf[3] = f1.y;
#else
      fp8_detail::half2_t h0, h1;
      fp8_detail::e4m3x4_to_h2(w32, &h0, &h1);
      wf[0] = static_cast<float>(h0[0]);
      wf[1] = static_cast<float>(h0[1]);
      wf[2] = static_cast<float>(h1[0]);
      wf[3] = static_cast<float>(h1[1]);
#endif
#pragma unroll
      for (int b = 0; b < B; ++b) {
        const float xv = s_x[buf][b][i];
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[b][c] = fmaf(wf[c], xv, acc[b][c]);
      }
    }
  }

#pragma unroll
  for (int b = 0; b < B; ++b) {
    float* dst = scratch + static_cast<size_t>(b) * n + col4;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      if (acc[b][c] != 0.0f) atomicAdd(dst + c, acc[b][c]);
    }
  }
  ts_barrier();

  if (tid == 0) {
    ts_fence_device();
    const uint32_t ticket = ts_atomic_fetch_add_acq_rel(&done_cnt[n_tile], 1u);
    s_is_last = (ticket == static_cast<uint32_t>(k_splits - 1)) ? 1u : 0u;
  }
  ts_barrier();

  if (s_is_last) {
    if (tid == 0) ts_atomic_store_release(&done_cnt[n_tile], 0u);
    float rs[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) rs[c] = row_scales[col4 + c] * kColSparseWScale;
#pragma unroll
    for (int b = 0; b < B; ++b) {
      float* src = scratch + static_cast<size_t>(b) * n + col4;
      uint16_t* out = y + static_cast<size_t>(b) * ldy + col4;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const uint32_t bits = static_cast<uint32_t>(atomicExch(reinterpret_cast<unsigned int*>(src + c), 0u));
        out[c] = static_cast<uint16_t>(dev::to_bf16(__uint_as_float(bits) * rs[c]));
      }
    }
  }
}

}  // namespace fp8_col_sparse_detail
#endif

#if defined(TS_DEVICE_HIP)
Status try_fp8_hc_down_inject_4096(backend::Stream& s, const MatrixDesc& down, const MatrixDesc& inject,
                                    const uint16_t* x, uint16_t* y, uint16_t* logits, int ld, bool& launched) {
  launched = false;
  if (down.format != MatrixFormat::kFP8 || inject.format != MatrixFormat::kFP8 ||
      down.k != 8192 || inject.k != 8192 || down.n != 256 || inject.n != 4 || !x || !y || !logits || ld < 4 ||
      ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(down.data) |
        reinterpret_cast<uintptr_t>(inject.data)) & 15u) || std::strcmp(device_arch(s), "gfx1151") != 0)
    return Status::ok();
  TS_RETURN_IF_ERROR(check_matrix(down, "HC down"));
  TS_RETURN_IF_ERROR(check_matrix(inject, "HC inject"));
  const auto overlaps = [](const uint16_t* a, size_t na, const uint16_t* b, size_t nb) {
    const auto aa = reinterpret_cast<uintptr_t>(a), bb = reinterpret_cast<uintptr_t>(b);
    return aa <= bb ? bb - aa < na * 2 : aa - bb < nb * 2;
  };
  const size_t ni = size_t(4095) * ld + 4;
  if (overlaps(x, 4096 * 8192, y, 4096 * 256) || overlaps(x, 4096 * 8192, logits, ni) ||
      overlaps(y, 4096 * 256, logits, ni))
    return invalid_argument("HC down and inject: overlapping buffers");
  fp8_detail::GemmParams p{};
  p.x = x;
  p.y = y;
  p.w = static_cast<const uint8_t*>(down.data);
  p.w_up = static_cast<const uint8_t*>(inject.data);
  p.seg = nvfp4_detail::segments_of(down);
  p.seg_up = nvfp4_detail::segments_of(inject);
  p.row_scale = static_cast<const float*>(down.scales);
  p.row_scale_up = static_cast<const float*>(inject.scales);
  TS_RETURN_IF_ERROR(TS_LAUNCH(fp8_detail::hc_down_inject_kernel, dim3(2, 128), dim3(320), 0, s, p, logits, ld));
  launched = true;
  return Status::ok();
}

Status fp8_hc_up_mix_4096(backend::Stream& s, const MatrixDesc& up, const uint16_t* x,
                     const uint16_t* norm, uint16_t* out, int ld_out) {
  TS_RETURN_IF_ERROR(check_matrix(up, "fp8_hc_up_mix_4096"));
  if (up.format != MatrixFormat::kFP8 || up.n != 8192 || up.k != 256 || !x || !norm || !out ||
      ld_out < 2048 || (reinterpret_cast<uintptr_t>(x) & 15u))
    return invalid_argument("fp8_hc_up_mix_4096: invalid shape or buffers");
  fp8_detail::HcUpMix::P p{};
  p.m = 4096;
  p.n = 8192;  // launch grid spans all four streams, 128 physical columns per block
  p.k = p.ldx = 256;
  p.x = x;
  p.norm = norm;
  p.w = static_cast<const uint8_t*>(up.data);
  p.row_scale = static_cast<const float*>(up.scales);
  p.seg = nvfp4_detail::segments_of(up);
  p.y = out;
  p.ldy = ld_out;
  p.y_type = dev::DType::kBF16;
  p.m_first = 0;
  if (std::strcmp(device_arch(s), "gfx1151") == 0) {
    using T = gemm_detail::Tile<1, 4, 4, 2, 64, 1>;
    return gemm_detail::launch_one<T, fp8_detail::HcUpMix, gemm_detail::Epi::kHcMixDirect,
                                   false, dev::RuntimeShape>(s, p);
  }
  return gemm_detail::launch_one<gemm_detail::BigTile, fp8_detail::HcUpMix, gemm_detail::Epi::kHcMix,
                                 false, dev::RuntimeShape>(s, p);
}

Status fp8_head7(backend::Stream& s, const uint16_t* x, void* planes, const void* tiles, const void* packets,
                 const uint16_t* overflow, const float* scales, float* y, bool striped) {
  TS_RETURN_IF_ERROR(TS_LAUNCH(fp8_detail::head7_prepare, dim3(1), dim3(256), 0, s, x, planes));
  if (striped)
    return TS_LAUNCH(fp8_detail::head7_gemv<true>, dim3(248080 / 16), dim3(256), 0, s, tiles, packets, overflow,
                     planes, scales, y);
  return TS_LAUNCH(fp8_detail::head7_gemv<false>, dim3(248080 / 16), dim3(256), 0, s, tiles, packets, overflow,
                   planes, scales, y);
}
#endif

static fp8_detail::GemvParams make_gemv_params(const Fp8Args& a) {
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
  p.sq_relu_clamp = a.sq_relu_clamp;
  return p;
}

#if defined(TS_DEVICE_HIP)
Status try_fp8_verify_hc_join(backend::Stream& s, const Fp8Args& down, const MatrixDesc& inject,
                               uint16_t* logits, int ld, bool& launched) {
  launched = false;
  const bool stacked = down.w.n == 260;
  if ((down.tokens != 3 && down.tokens != 4) || (stacked && down.tokens != 3) ||
      down.w.format != MatrixFormat::kFP8 || !down.w.scales || down.w.k != 8192 || (!stacked && down.w.n != 256) ||
      down.glu || down.residual || down.y_type != kernels::dense::DType::kBF16 || !down.x || !down.y ||
      down.ldx != 8192 || down.ldy != (stacked ? 320 : 256) || !logits || ld != 64 ||
      inject.format != MatrixFormat::kFP8 || inject.k != 8192 || inject.n != 4 ||
      ((reinterpret_cast<uintptr_t>(down.x) | reinterpret_cast<uintptr_t>(down.w.data) |
        reinterpret_cast<uintptr_t>(inject.data)) & 15u) || std::strcmp(device_arch(s), "gfx1151") != 0)
    return Status::ok();
  TS_RETURN_IF_ERROR(fp8_detail::check_call(down));
  TS_RETURN_IF_ERROR(check_matrix(inject, "HC inject"));
  auto p = make_gemv_params(down);
  p.w_up = static_cast<const uint8_t*>(inject.data);
  p.row_scale_up = static_cast<const float*>(inject.scales);
  p.seg_up = nvfp4_detail::segments_of(inject);
  if (stacked) {
    TS_RETURN_IF_ERROR((fp8_detail::launch_verify_join<3, true>(s, p, logits, ld)));
  } else if (down.tokens == 3) {
    TS_RETURN_IF_ERROR((fp8_detail::launch_verify_join<3, false>(s, p, logits, ld)));
  } else {
    TS_RETURN_IF_ERROR((fp8_detail::launch_verify_join<4, false>(s, p, logits, ld)));
  }
  launched = true;
  return Status::ok();
}
#endif

#if defined(TS_DEVICE_HIP)
namespace moe_detail {
Status prepare_router_gate(backend::Stream& s, const Fp8Args& a, const uint16_t* logits, int32_t* ids,
                           float* weights, bool norm, const uint16_t* input, uint16_t* planes, bool& launched) {
  if (std::strcmp(device_arch(s), "gfx1151") != 0) return Status::ok();
  TS_RETURN_IF_ERROR(fp8_detail::check_call(a));
  TS_RETURN_IF_ERROR(TS_LAUNCH(fp8_detail::router_down_gate_kernel, dim3(130), dim3(256), 0, s,
                               make_gemv_params(a), logits, ids, weights, norm ? 1 : 0, input, planes));
  launched = true;
  return Status::ok();
}

Status prepare_verify_router_gate(backend::Stream& s, const Fp8Args& a, const uint16_t* logits, int ld,
                                  int32_t* ids, float* weights, bool norm, int32_t* offsets, int32_t* slots) {
  TS_RETURN_IF_ERROR(fp8_detail::check_call(a));
  return TS_LAUNCH(fp8_detail::verify_packed_router_down_kernel, dim3(129), dim3(256), 0, s, make_gemv_params(a),
                   logits, ld, ids, weights, norm ? 1 : 0, offsets, slots);
}
}  // namespace moe_detail
#endif

#if defined(TS_DEVICE_HIP)
bool fp8_router_down_tokens(int tokens, const char* arch) {
  if (tokens == 1) return true;
  return (tokens == 3 || tokens == 4) && arch && std::strcmp(arch, "gfx1151") == 0;
}
#endif

#if defined(TS_DEVICE_HIP) || defined(TS_DEVICE_CUDA)
Status fp8_router_down(backend::Stream& s, const Fp8Args& a, const uint16_t* logits, int ld_logits,
                       int32_t* ids, float* weights, bool norm, float* clear_accum) {
  TS_RETURN_IF_ERROR(fp8_detail::check_call(a));
#if defined(TS_DEVICE_HIP)
  if (clear_accum) return invalid_argument("fp8_router_down: clear requires CUDA");
  const char* arch = a.tokens == 1 ? nullptr : device_arch(s);
#else
  constexpr const char* arch = nullptr;
#endif
  if ((clear_accum && (a.tokens != 3 || (reinterpret_cast<uintptr_t>(clear_accum) & 15u))) ||
      !fp8_router_down_tokens(a.tokens, arch) || ld_logits < 256 || a.w.n != 2048 || a.w.k != 512 || a.glu || a.residual ||
      a.y_type != kernels::dense::DType::kBF16 || !logits || !ids || !weights)
    return invalid_argument("fp8_router_down: invalid projection or router buffers");
  const auto p = make_gemv_params(a);
#if defined(TS_DEVICE_CUDA)
  if (clear_accum)
    return TS_LAUNCH(fp8_cuda_detail::fp8_router_down_t3_kernel<true>, dim3(265), dim3(256), 0, s,
                     p, logits, ld_logits, ids, weights, norm ? 1 : 0, clear_accum);
  if (a.tokens == 3)
    return TS_LAUNCH(fp8_cuda_detail::fp8_router_down_t3_kernel<false>, dim3(259), dim3(256), 0, s,
                     p, logits, ld_logits, ids, weights, norm ? 1 : 0, nullptr);
  return TS_LAUNCH(fp8_cuda_detail::fp8_router_down_kernel, dim3(257), dim3(256), 0, s,
                   p, logits, ids, weights, norm ? 1 : 0);
#else
  if (a.tokens > 1) {
    // fp8_router_down_tokens already requires gfx1151 and T3/T4.
    if (a.tokens == 3)
      return TS_LAUNCH(fp8_detail::verify_staged_router_down_kernel<3>, dim3(131), dim3(256), 0, s,
                       p, logits, ld_logits, ids, weights, norm ? 1 : 0);
    return TS_LAUNCH(fp8_detail::verify_staged_router_down_kernel<4>, dim3(132), dim3(256), 0, s,
                     p, logits, ld_logits, ids, weights, norm ? 1 : 0);
  }
  constexpr unsigned blocks = 1 + 2048 / (2 * fp8_detail::kWarps);
  if (a.tokens == 1 && std::strcmp(device_arch(s), "gfx1151") == 0) {
    return TS_LAUNCH((fp8_detail::fp8_router_down_kernel<true>), dim3(blocks),
                     dim3(fp8_detail::kThreads), 0, s, p, logits, ids, weights, norm ? 1 : 0);
  }
  return TS_LAUNCH((fp8_detail::fp8_router_down_kernel<false>), dim3(blocks), dim3(fp8_detail::kThreads), 0, s,
                   p, logits, ids, weights, norm ? 1 : 0);
#endif
}
#endif

#if defined(TS_DEVICE_HIP) || defined(TS_DEVICE_CUDA)
Status fp8_shared_gate_router(backend::Stream& s, const Fp8Args& a, const uint16_t* router, uint16_t* logits,
                              int ld_logits) {
  TS_RETURN_IF_ERROR(fp8_detail::check_call(a));
#if defined(TS_DEVICE_CUDA)
  const bool supported = a.tokens == 1 || a.tokens == 3;
#else
  const bool supported = a.tokens == 1;
#endif
  if (!a.glu || a.residual || !supported || a.w.n != 512 || a.w.k != 2048 ||
      a.y_type != kernels::dense::DType::kBF16 ||
      !router || !logits || ld_logits < 257 || reinterpret_cast<uintptr_t>(router) % 16 != 0)
    return invalid_argument("fp8_shared_gate_router: invalid projection or router buffers");
#if defined(TS_DEVICE_CUDA)
  if (std::strcmp(device_arch(s), "sm_120") != 0) return unimplemented("fp8_shared_gate_router requires sm_120");
  const auto p = make_gemv_params(a);
  constexpr unsigned blocks = 512 + (257 + 1) / 2;
  if (a.tokens == 3)
    return TS_LAUNCH((fp8_cuda_detail::fp8_shared_gate_router_kernel<3>), dim3(blocks), dim3(256), 0, s,
                     p, router, logits, ld_logits);
  return TS_LAUNCH((fp8_cuda_detail::fp8_shared_gate_router_kernel<1>), dim3(blocks), dim3(256), 0, s,
                   p, router, logits, ld_logits);
#else
  if (std::strcmp(device_arch(s), "gfx1151") != 0) return unimplemented("fp8_shared_gate_router requires gfx1151");
  const auto p = make_gemv_params(a);
  if (!((reinterpret_cast<uintptr_t>(p.w) | reinterpret_cast<uintptr_t>(p.w_up)) & 15u) &&
      p.y != logits && p.y != p.x && p.y != router && logits != p.x && logits != router) {
    if (p.row_scale && p.row_scale_up)
      return TS_LAUNCH(fp8_detail::fp8_paired_glu_router_kernel, dim3(128 + 128 + 1), dim3(128), 0, s,
                       p, router, logits, ld_logits);
    return TS_LAUNCH(fp8_detail::fp8_shared_gate_router_kernel<true>, dim3(128 + 64 + 1),
                     dim3(fp8_detail::kThreads), 0, s, p, router, logits, ld_logits);
  }
  constexpr unsigned blocks = 512 / 4 + (257 + 1) / 2;
  return TS_LAUNCH(fp8_detail::fp8_shared_gate_router_kernel<false>, dim3(blocks), dim3(fp8_detail::kThreads), 0, s,
                   p, router, logits, ld_logits);
#endif
}
#endif

#if defined(TS_DEVICE_HIP) || defined(TS_DEVICE_CUDA)
Status try_fp8_gdn_proj(backend::Stream& s, const Fp8Args& a, const MatrixDesc& ab, uint16_t* y_ab,
                        int ld_ab, bool& launched) {
  using kernels::dense::DType;
  launched = false;
  if (a.glu || a.residual || a.w.format != MatrixFormat::kFP8 || !a.w.scales ||
      a.w.n != 12288 || a.w.k != 2048 || a.y_type != DType::kBF16 ||
      ab.format != MatrixFormat::kBF16 || ab.n != 64 || ab.k != 2048)
    return Status::ok();
  const char* arch = device_arch(s);
#if defined(TS_DEVICE_CUDA)
  if ((a.tokens != 1 && a.tokens != 3) || std::strcmp(arch, "sm_120") != 0) return Status::ok();
  const bool eight_slices = a.tokens == 1;
  const int expected_blocks = eight_slices ? 64 : 16;
#else
  if (a.tokens != 1) return Status::ok();
  const bool strix = std::strcmp(arch, "gfx1151") == 0;
  if (!strix && std::strcmp(arch, "gfx1201") != 0) return Status::ok();
  const bool eight_slices = strix;
  const int expected_blocks = strix ? 16 : 8;
#endif
  TS_RETURN_IF_ERROR(fp8_detail::check_call(a));
  TS_RETURN_IF_ERROR(check_matrix(ab, "GDN AB"));
  if (!y_ab || ld_ab < ab.n) return invalid_argument("GDN AB: bad output buffer");

  // Only fuse when the standalone BF16 planner uses the same lane and K reduction order.
  kernels::dense::GemvArgs g;
  g.w.type = kernels::dense::WeightType::kBF16;
  g.w.n = ab.n;
  g.w.k = ab.k;
  g.w.data = ab.data;
  g.x = a.x;
  g.x_type = DType::kBF16;
  g.ldx = a.ldx;
  g.batch = a.tokens;
  g.y = y_ab;
  g.y_type = DType::kBF16;
  g.ldy = ld_ab;
  const auto cfg = decode_config(s, g);
  if (cfg.path != kernels::dense::GemvPath::kAuto || has_decode_copy(g) || has_split_copy(g, cfg))
    return Status::ok();
  kernels::dense::gemv_detail::ScalarPlan plan;
  TS_RETURN_IF_ERROR(kernels::dense::gemv_detail::plan_scalar(g, cfg, &plan));
  if (plan.bt != a.tokens || plan.p.lpr_shift != 5 || plan.p.ks_shift != (eight_slices ? 3 : 2) ||
      plan.blocks != expected_blocks)
    return Status::ok();

  const auto p = make_gemv_params(a);
  const auto* w = static_cast<const uint16_t*>(ab.data);
  launched = true;
#if defined(TS_DEVICE_CUDA)
  const dim3 grid(ab.n + a.w.n / 4);
  if (a.tokens == 1)
    return TS_LAUNCH((fp8_cuda_detail::fp8_gdn_proj_kernel<1>), grid, dim3(128), 0, s, p, w, y_ab, ld_ab);
  return TS_LAUNCH((fp8_cuda_detail::fp8_gdn_proj_kernel<3>), grid, dim3(128), 0, s, p, w, y_ab, ld_ab);
#else
  const dim3 threads(fp8_detail::kThreads);
  if (strix)
    return TS_LAUNCH((fp8_detail::fp8_gdn_proj_kernel<true>),
                     dim3(a.w.n / 8 + ab.n), threads, 0, s, p, w, y_ab);
  return TS_LAUNCH((fp8_detail::fp8_gdn_proj_kernel<false>),
                   dim3(a.w.n / 8 + ab.n / 2), threads, 0, s, p, w, y_ab);
#endif
}
#endif

#if defined(TS_DEVICE_CUDA) || defined(TS_DEVICE_HIP)
namespace qwen4_detail {
Status hc_mix_packed(backend::Stream& s, const uint16_t* norm, const uint16_t* packed, int ld_down,
                     const MatrixDesc& up, uint16_t* out, int ld_out, int tokens);
}  // namespace qwen4_detail

Status try_fp8_hc_packed_mix(backend::Stream& s, const Fp8Args& down, const MatrixDesc& up, uint16_t* out,
                             int ld_out, bool& launched, const void* prefetched) {
  launched = false;
  if (down.glu || down.residual || down.y_type != dev::DType::kBF16 ||
      down.w.format != MatrixFormat::kFP8 || down.w.n != 260 || down.w.k != 8192 ||
      up.format != MatrixFormat::kFP8 || up.n != 8192 || up.k != 256)
    return Status::ok();
#if defined(TS_DEVICE_HIP)
  if (down.tokens != 1 || !down.w.scales || std::strcmp(device_arch(s), "gfx1151") != 0) return Status::ok();
#else
  // The mixer indexes norm as contiguous [tokens, 4, 2048] and reads packed rows with uint4 loads.
  if (down.tokens != 1 && (down.tokens != 3 || down.ldx != 8192 || (down.ldy & 7))) return Status::ok();
  if (std::strcmp(device_arch(s), "sm_120") != 0) return Status::ok();
#endif
  TS_RETURN_IF_ERROR(fp8_detail::check_call(down));
  TS_RETURN_IF_ERROR(check_matrix(up, "HC up"));
  if (!out || ld_out < 2048 || out == down.y || out == down.x || down.y == down.x)
    return invalid_argument("packed HC: invalid or aliased buffers");
  if ((reinterpret_cast<uintptr_t>(down.y) | reinterpret_cast<uintptr_t>(up.data) |
       reinterpret_cast<uintptr_t>(down.w.data)) & 15u)
    return Status::ok();

  const auto p = make_gemv_params(down);
#if defined(TS_DEVICE_HIP)
  if (prefetched && prefetched == down.w.data) {
    TS_RETURN_IF_ERROR(TS_LAUNCH((fp8_detail::fp8_hc_down_kernel<8, true, true>), dim3(260), dim3(256), 0, s, p));
  } else {
    TS_RETURN_IF_ERROR(TS_LAUNCH((fp8_detail::fp8_hc_down_kernel<8, true>), dim3(260), dim3(256), 0, s, p));
  }
#else
  (void)prefetched;
  if (down.tokens == 3) {
    TS_RETURN_IF_ERROR(TS_LAUNCH((fp8_cuda_detail::fp8_gemv_ksplit_cuda_kernel<3, 1, 8, 8, false, true, true>),
                                 dim3(260), dim3(256), 0, s, p));
  } else {
    TS_RETURN_IF_ERROR(TS_LAUNCH((fp8_cuda_detail::fp8_gemv_ksplit_cuda_kernel<1, 1, 8, 8, false, true, true>),
                                 dim3(260), dim3(256), 0, s, p));
  }
#endif
  TS_RETURN_IF_ERROR(qwen4_detail::hc_mix_packed(s, down.x, static_cast<const uint16_t*>(down.y), down.ldy,
                                                  up, out, ld_out, down.tokens));
  launched = true;
  return Status::ok();
}
#endif

#if defined(TS_DEVICE_HIP) || defined(TS_DEVICE_CUDA)
Status fp8_colmajor_sparse_prealloc(backend::Stream& s, int max_tokens, int n) {
  if (max_tokens < 1 || n <= 0 || (n % 512) != 0)
    return invalid_argument("fp8_colmajor_sparse_prealloc: need max_tokens >= 1 and n %% 512 == 0");
  TS_RETURN_IF_ERROR(s.make_current());
  if (fp8_col_sparse_detail::stream_is_capturing(s))
    return invalid_argument("fp8_colmajor_sparse_prealloc: cannot allocate during graph capture");
  const int dev = fp8_col_sparse_detail::current_device_id();
  if (dev < 0) return device_error("fp8_colmajor_sparse_prealloc: failed to query active device");

  std::lock_guard<std::mutex> lk(fp8_col_sparse_detail::g_mu);
  auto& sc = fp8_col_sparse_detail::g_per_dev[dev];
  if (sc.acc && sc.done_cnt && sc.max_tokens >= max_tokens && sc.max_n >= n) return Status::ok();

  const int new_max_tokens = sc.max_tokens > max_tokens ? sc.max_tokens : max_tokens;
  const int new_max_n = sc.max_n > n ? sc.max_n : n;
  const size_t acc_bytes = static_cast<size_t>(new_max_tokens) * static_cast<size_t>(new_max_n) * sizeof(float);
  const size_t done_bytes = static_cast<size_t>(new_max_n / 512) * sizeof(uint32_t);

  void* new_acc = nullptr;
  void* new_done = nullptr;
#if defined(TS_DEVICE_CUDA)
  const cudaStream_t native_s = static_cast<cudaStream_t>(s.native_handle());
  cudaError_t err = cudaMalloc(&new_acc, acc_bytes);
  if (err != cudaSuccess) return device_error("fp8_colmajor_sparse_prealloc: cudaMalloc(acc) failed: %s", cudaGetErrorString(err));
  err = cudaMalloc(&new_done, done_bytes);
  if (err != cudaSuccess) {
    (void)cudaFree(new_acc);
    return device_error("fp8_colmajor_sparse_prealloc: cudaMalloc(done_cnt) failed: %s", cudaGetErrorString(err));
  }
  err = cudaMemsetAsync(new_acc, 0, acc_bytes, native_s);
  if (err == cudaSuccess) err = cudaMemsetAsync(new_done, 0, done_bytes, native_s);
  if (err != cudaSuccess) {
    (void)cudaFree(new_acc);
    (void)cudaFree(new_done);
    return device_error("fp8_colmajor_sparse_prealloc: cudaMemsetAsync failed: %s", cudaGetErrorString(err));
  }
  if (sc.acc || sc.done_cnt) (void)cudaStreamSynchronize(native_s);
#else
  const hipStream_t native_s = static_cast<hipStream_t>(s.native_handle());
  hipError_t err = hipMalloc(&new_acc, acc_bytes);
  if (err != hipSuccess) return device_error("fp8_colmajor_sparse_prealloc: hipMalloc(acc) failed: %s", hipGetErrorString(err));
  err = hipMalloc(&new_done, done_bytes);
  if (err != hipSuccess) {
    (void)hipFree(new_acc);
    return device_error("fp8_colmajor_sparse_prealloc: hipMalloc(done_cnt) failed: %s", hipGetErrorString(err));
  }
  err = hipMemsetAsync(new_acc, 0, acc_bytes, native_s);
  if (err == hipSuccess) err = hipMemsetAsync(new_done, 0, done_bytes, native_s);
  if (err != hipSuccess) {
    (void)hipFree(new_acc);
    (void)hipFree(new_done);
    return device_error("fp8_colmajor_sparse_prealloc: hipMemsetAsync failed: %s", hipGetErrorString(err));
  }
  if (sc.acc || sc.done_cnt) (void)hipStreamSynchronize(native_s);
#endif
  fp8_col_sparse_detail::free_dev_ptr(sc.acc);
  fp8_col_sparse_detail::free_dev_ptr(sc.done_cnt);
  sc.acc = static_cast<float*>(new_acc);
  sc.done_cnt = static_cast<uint32_t*>(new_done);
  sc.max_tokens = new_max_tokens;
  sc.max_n = new_max_n;
  return Status::ok();
}

Status try_fp8_colmajor_sparse_gemv(backend::Stream& s, const uint16_t* x, int ldx, const uint8_t* w_col,
                                    const float* row_scales, uint16_t* y, int ldy, int tokens, int n, int k,
                                    bool& launched) {
  launched = false;
  if (tokens < 1 || tokens > 4 || n <= 0 || k <= 0 || (n % 512) != 0 || (k % 128) != 0 ||
      !w_col || !row_scales || !x || !y || ldx < k || ldy < n ||
      static_cast<const void*>(x) == static_cast<const void*>(y) ||
      ((reinterpret_cast<uintptr_t>(w_col) | reinterpret_cast<uintptr_t>(row_scales)) & 3u) != 0)
    return Status::ok();

  TS_RETURN_IF_ERROR(s.make_current());
  const int dev = fp8_col_sparse_detail::current_device_id();
  if (dev < 0) return Status::ok();

  float* scratch = nullptr;
  uint32_t* done_cnt = nullptr;
  {
    std::lock_guard<std::mutex> lk(fp8_col_sparse_detail::g_mu);
    auto it = fp8_col_sparse_detail::g_per_dev.find(dev);
    if (it != fp8_col_sparse_detail::g_per_dev.end() && it->second.acc && it->second.done_cnt &&
        it->second.max_tokens >= tokens && it->second.max_n >= n) {
      scratch = it->second.acc;
      done_cnt = it->second.done_cnt;
    }
  }
  if (!scratch || !done_cnt) {
    if (fp8_col_sparse_detail::stream_is_capturing(s)) return Status::ok();
    const Status alloc_st = fp8_colmajor_sparse_prealloc(s, 4, n);
    if (!alloc_st.is_ok()) {
      TS_LOG_WARN("try_fp8_colmajor_sparse_gemv: scratch alloc failed: %s", alloc_st.message().c_str());
      return Status::ok();
    }
    std::lock_guard<std::mutex> lk(fp8_col_sparse_detail::g_mu);
    auto it = fp8_col_sparse_detail::g_per_dev.find(dev);
    if (it == fp8_col_sparse_detail::g_per_dev.end() || !it->second.acc || !it->second.done_cnt ||
        it->second.max_tokens < tokens || it->second.max_n < n)
      return Status::ok();
    scratch = it->second.acc;
    done_cnt = it->second.done_cnt;
  }

  const unsigned n_tiles = static_cast<unsigned>(n / 512);
  const int k_splits = (k >= 8192) ? 32 : 16;
  const dim3 grid(n_tiles, static_cast<unsigned>(k_splits));
  const dim3 block(128);
  Status st;
  if (tokens == 1)
    st = TS_LAUNCH((fp8_col_sparse_detail::colmajor_sparse_gemv_kernel<1>), grid, block, 0, s,
                   x, ldx, w_col, row_scales, y, ldy, scratch, done_cnt, n, k, k_splits);
  else if (tokens == 2)
    st = TS_LAUNCH((fp8_col_sparse_detail::colmajor_sparse_gemv_kernel<2>), grid, block, 0, s,
                   x, ldx, w_col, row_scales, y, ldy, scratch, done_cnt, n, k, k_splits);
  else if (tokens == 3)
    st = TS_LAUNCH((fp8_col_sparse_detail::colmajor_sparse_gemv_kernel<3>), grid, block, 0, s,
                   x, ldx, w_col, row_scales, y, ldy, scratch, done_cnt, n, k, k_splits);
  else
    st = TS_LAUNCH((fp8_col_sparse_detail::colmajor_sparse_gemv_kernel<4>), grid, block, 0, s,
                   x, ldx, w_col, row_scales, y, ldy, scratch, done_cnt, n, k, k_splits);
  TS_RETURN_IF_ERROR(st);
  launched = true;
  return Status::ok();
}

Status try_fp8_bf16_paired_gemv(backend::Stream& s, const Fp8Args& a, const MatrixDesc& bf16, uint16_t* y_bf16,
                                int ld_bf16, bool& launched) {
  launched = false;
  if (a.tokens < 1 || a.tokens > 8 || a.glu || a.residual || a.sq_relu_clamp != 0.0f ||
      a.y_type != kernels::dense::DType::kBF16 ||
      a.w.format != MatrixFormat::kFP8 || !a.w.scales ||
      bf16.format != MatrixFormat::kBF16 || (bf16.ld != 0 && bf16.ld != bf16.k) ||
      a.w.k != bf16.k || a.w.k <= 0 || (a.w.k % 64) != 0 ||
      a.w.n <= 0 || bf16.n <= 0 || !a.w.data || !bf16.data || !a.x || !a.y || !y_bf16 ||
      static_cast<const void*>(a.y) == static_cast<const void*>(y_bf16) ||
      static_cast<const void*>(a.y) == static_cast<const void*>(a.x) ||
      static_cast<const void*>(y_bf16) == static_cast<const void*>(a.x) ||
      a.ldx < a.w.k || (a.ldx % 8) != 0 || a.ldy < a.w.n || ld_bf16 < bf16.n ||
      ((reinterpret_cast<uintptr_t>(a.x) | reinterpret_cast<uintptr_t>(a.w.data) |
        reinterpret_cast<uintptr_t>(bf16.data)) & 15u) != 0)
    return Status::ok();

  TS_RETURN_IF_ERROR(fp8_detail::check_call(a));
  TS_RETURN_IF_ERROR(check_matrix(bf16, "paired bf16"));
  const auto p = make_gemv_params(a);
  const auto* w_bf16 = static_cast<const uint16_t*>(bf16.data);
#if defined(TS_DEVICE_CUDA)
  if (!is_blackwell_cuda_arch(device_arch(s))) return Status::ok();
  TS_RETURN_IF_ERROR(fp8_cuda_detail::launch_fp8_bf16_paired_cuda(s, p, w_bf16, bf16.n, y_bf16, ld_bf16));
#else
  TS_RETURN_IF_ERROR(fp8_detail::launch_fp8_bf16_paired_hip(s, p, w_bf16, bf16.n, y_bf16, ld_bf16));
#endif
  launched = true;
  return Status::ok();
}
#endif

Status fp8_gemv(backend::Stream& s, const Fp8Args& a) {
  TS_RETURN_IF_ERROR(fp8_detail::check_call(a));
  if (a.tokens > kFp8GemvMax) return invalid_argument("fp8: %d rows on decode kernel (max %d)", a.tokens, kFp8GemvMax);
  auto p = make_gemv_params(a);
#if !defined(TS_DEVICE_CUDA)
  const bool is_strix = std::strcmp(device_arch(s), "gfx1151") == 0;
  if (a.tokens == 1) return fp8_detail::launch_fp8_gemv_hip<1>(s, p, is_strix, a.output_prefetched);
  if (a.tokens == 2) return fp8_detail::launch_fp8_gemv_hip<2>(s, p, is_strix);
  if (a.tokens <= 4) return fp8_detail::launch_fp8_gemv_hip<4>(s, p, is_strix);
  return fp8_detail::launch_fp8_gemv_hip<8>(s, p, is_strix);
#else
  if ((a.w.k & 15) == 0 && is_blackwell_cuda_arch(device_arch(s))) {
    return fp8_cuda_detail::launch_fp8_gemv_cuda(s, p);
  }
  if (!a.glu && a.w.n <= fp8_detail::kSplitKMaxN && a.w.k >= 2048) {
    if (float* scratch = fp8_detail::get_fp8_splitk_scratch()) {
      const int total = a.tokens * a.w.n;
      const unsigned fblocks = static_cast<unsigned>(backend::div_up(total, 256));
      TS_RETURN_IF_ERROR(TS_LAUNCH(fp8_detail::fp8_gemv_splitk_zero_kernel, dim3(fblocks), dim3(256), 0, s, scratch, total));
      const int k_splits = fp8_detail::kSplitKSlices;
      const dim3 grid(static_cast<unsigned>(a.w.n), static_cast<unsigned>(k_splits));
      if (a.tokens == 1)
        TS_RETURN_IF_ERROR(TS_LAUNCH((fp8_detail::fp8_gemv_splitk_kernel<1>), grid, dim3(fp8_detail::kThreads), 0, s, p, scratch, k_splits));
      else if (a.tokens == 2)
        TS_RETURN_IF_ERROR(TS_LAUNCH((fp8_detail::fp8_gemv_splitk_kernel<2>), grid, dim3(fp8_detail::kThreads), 0, s, p, scratch, k_splits));
      else if (a.tokens <= 4)
        TS_RETURN_IF_ERROR(TS_LAUNCH((fp8_detail::fp8_gemv_splitk_kernel<4>), grid, dim3(fp8_detail::kThreads), 0, s, p, scratch, k_splits));
      else
        TS_RETURN_IF_ERROR(TS_LAUNCH((fp8_detail::fp8_gemv_splitk_kernel<8>), grid, dim3(fp8_detail::kThreads), 0, s, p, scratch, k_splits));
      return TS_LAUNCH(fp8_detail::fp8_gemv_splitk_finish_kernel, dim3(fblocks), dim3(256), 0, s, p, scratch);
    }
  }
  const bool is_strix = std::strcmp(device_arch(s), "gfx1151") == 0;
  p.ks_shift = a.glu ? 1 : (a.w.n >= 4096 ? 0 : ((is_strix || a.w.n <= 512) ? 3 : 2));
  const int outs = (fp8_detail::kWarps >> p.ks_shift) / (a.glu ? 2 : 1);
  const unsigned blocks = static_cast<unsigned>(backend::div_up(a.w.n, outs));
  if (a.tokens == 1) return TS_LAUNCH((fp8_detail::fp8_gemv_kernel<1>), dim3(blocks), dim3(fp8_detail::kThreads), 0, s, p);
  if (a.tokens == 2) return TS_LAUNCH((fp8_detail::fp8_gemv_kernel<2>), dim3(blocks), dim3(fp8_detail::kThreads), 0, s, p);
  if (a.tokens <= 4) return TS_LAUNCH((fp8_detail::fp8_gemv_kernel<4>), dim3(blocks), dim3(fp8_detail::kThreads), 0, s, p);
  return TS_LAUNCH((fp8_detail::fp8_gemv_kernel<8>), dim3(blocks), dim3(fp8_detail::kThreads), 0, s, p);
#endif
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
  p.sq_relu_clamp = a.sq_relu_clamp;
  if (a.glu) {
    p.seg_up = nvfp4_detail::segments_of(a.w_up);
    p.row_scale_up = static_cast<const float*>(a.w_up.scales);
  }
#if defined(TS_DEVICE_CUDA)
  if (!a.glu && (a.w.k % 64 == 0) && is_blackwell_cuda_arch(device_arch(s))) {
    Status small_st;
    if (fp8_cuda_detail::try_launch_fp8_small_n_gemm_cuda(s, p, &small_st)) return small_st;
    const int mtiles = p.m <= 16 ? 1 : (p.m <= 32 ? 2 : (p.m <= 48 ? 3 : (p.m <= 64 ? 2 : 0)));
    return p.residual ? fp8_detail::launch_fp8_mma_res<true>(s, p, mtiles)
                      : fp8_detail::launch_fp8_mma_res<false>(s, p, mtiles);
  }
#else
  if (std::strncmp(device_arch(s), "gfx12", 5) == 0) {
    Status gfx12_st;
    if (fp8_detail::try_launch_fp8_wmma_gfx12(s, p, &gfx12_st)) return gfx12_st;
  }
#endif
#if defined(TS_DEVICE_HIP)
  if (p.m == 4096 && p.n == 256 && p.k == 8192 && p.ldx == 8192 && p.ldy == 256 &&
      !p.glu && !p.residual && p.row_scale && !p.m_first && p.y_type == dev::DType::kBF16 &&
      std::strcmp(device_arch(s), "gfx1151") == 0) {
    // At 256 columns the usual 128-row tile gives only 64 blocks. Use 256
    // blocks here while keeping the same K steps and WMMA flush interval.
    using T = gemm_detail::Tile<1, 2, 2, 4, 64, 1>;
    return gemm_detail::launch_one<T, fp8_detail::Fp8Source<T>, gemm_detail::Epi::kNone, false,
                                   fp8_detail::HcDownShape>(s, p);
  }
  if (p.m == 4096 && p.n == 4 && p.k == 8192 && gemm_detail::use_narrow_tile(s, p)) {
    using T = gemm_detail::NarrowTile;
    return gemm_detail::launch_one<T, fp8_detail::Fp8Source<T>, gemm_detail::Epi::kNone, false,
                                   dev::RuntimeShape>(s, p);
  }
  if (a.fp8_prefill_scratch && p.m >= 512 && (p.k % 64) == 0 &&
      p.y_type == dev::DType::kBF16 && !p.glu && !p.residual &&
      std::strcmp(device_arch(s), "gfx1151") == 0) {
    Status grouped_st;
    if (fp8_detail::try_grouped_prefill(s, p, a.fp8_prefill_scratch, &grouped_st)) return grouped_st;
  }
#endif
  if (p.m <= gemm_detail::SmallTile::kBM && p.k % gemm_detail::SmallTile::kKB == 0)
    return gemm_detail::launch<gemm_detail::SmallTile, dev::RuntimeShape, fp8_detail::Fp8Source<gemm_detail::SmallTile>>(s, p);
  return gemm_detail::launch<gemm_detail::BigTile, dev::RuntimeShape, fp8_detail::Fp8Source<gemm_detail::BigTile>>(s, p);
}

void fp8_warm_cublaslt() {
#if defined(TS_DEVICE_CUDA) && defined(TS_HAVE_CUBLASLT)
  if (auto* ctx = fp8_detail::get_cublaslt_fp8_ctx()) {
    // Trigger tiny E4M3 cuBLASLt matmuls (OUTER_VEC_32F and fallback) so FP8 cubin init finishes during model load.
    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layD = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    const size_t ws_sz = fp8_detail::CublasLtFp8Ctx::kWsBytes;
    if (cublasLtMatrixLayoutCreate(&layA, CUDA_R_8F_E4M3, 256, 256, 256) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&layB, CUDA_R_8F_E4M3, 256, 256, 256) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&layD, CUDA_R_16BF, 256, 256, 256) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz)) ==
            CUBLAS_STATUS_SUCCESS) {
      const cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
      const int8_t fast_accum = 1;
      const float alpha = 1.0f, beta = 0.0f;
      uint8_t* base_ptr = reinterpret_cast<uint8_t*>(ctx->tmp_y);
      const uint8_t* a_ptr = base_ptr;
      const uint8_t* b_ptr = base_ptr + 65536;
      uint16_t* d_ptr = ctx->tmp_y + 65536;
      bool launched = false;

      auto run_warm = [&](bool outer_vec) {
        cublasLtMatmulDesc_t desc = nullptr;
        if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return;
        bool attrs_ok =
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) ==
                CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) ==
                CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum)) ==
                CUBLAS_STATUS_SUCCESS;
#if defined(TS_HAVE_CUBLASLT) && defined(CUBLAS_VER_MAJOR) && \
    (CUBLAS_VER_MAJOR > 12 || (CUBLAS_VER_MAJOR == 12 && CUBLAS_VER_MINOR >= 9))
        if (attrs_ok && outer_vec) {
          uint8_t* sc_base = base_ptr + 262144;
          const void* a_sc_ptr = sc_base;
          const void* b_sc_ptr = sc_base + 1024;
          const cudaError_t z_err = cudaMemsetAsync(sc_base, 0, 2048, nullptr);
          if (z_err != cudaSuccess) {
            TS_LOG_WARN("fp8_warm_cublaslt: cudaMemsetAsync failed: %s", cudaGetErrorString(z_err));
          }
          const cublasLtMatmulMatrixScale_t sc_mode = CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
          attrs_ok =
              cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sc_mode, sizeof(sc_mode)) ==
                  CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sc_mode, sizeof(sc_mode)) ==
                  CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sc_ptr, sizeof(a_sc_ptr)) ==
                  CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sc_ptr, sizeof(b_sc_ptr)) ==
                  CUBLAS_STATUS_SUCCESS;
        }
#else
        (void)outer_vec;
#endif
        if (attrs_ok) {
          cublasLtMatmulHeuristicResult_t res{};
          int returned = 0;
          if (cublasLtMatmulAlgoGetHeuristic(ctx->handle, desc, layA, layB, layD, layD, pref, 1, &res, &returned) ==
                  CUBLAS_STATUS_SUCCESS &&
              returned > 0 && res.state == CUBLAS_STATUS_SUCCESS && res.workspaceSize <= ws_sz) {
            const cublasStatus_t mm_err =
                cublasLtMatmul(ctx->handle, desc, &alpha, a_ptr, layA, b_ptr, layB, &beta, d_ptr, layD, d_ptr, layD,
                               &res.algo, ctx->ws, ws_sz, nullptr);
            if (mm_err != CUBLAS_STATUS_SUCCESS) {
              TS_LOG_WARN("fp8_warm_cublaslt: cublasLtMatmul(outer_vec=%d) failed (%d)", outer_vec ? 1 : 0,
                          static_cast<int>(mm_err));
            } else {
              launched = true;
            }
          }
        }
        cublasLtMatmulDescDestroy(desc);
      };

#if defined(TS_HAVE_CUBLASLT) && defined(CUBLAS_VER_MAJOR) && \
    (CUBLAS_VER_MAJOR > 12 || (CUBLAS_VER_MAJOR == 12 && CUBLAS_VER_MINOR >= 9))
      run_warm(true);
#endif
      run_warm(false);

      if (launched) {
        const cudaError_t sync_err = cudaStreamSynchronize(nullptr);
        if (sync_err != cudaSuccess) {
          TS_LOG_WARN("fp8_warm_cublaslt: cudaStreamSynchronize failed: %s", cudaGetErrorString(sync_err));
        }
      }
    }
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (layD) cublasLtMatrixLayoutDestroy(layD);
    if (layB) cublasLtMatrixLayoutDestroy(layB);
    if (layA) cublasLtMatrixLayoutDestroy(layA);
  }
#endif
}

}  // namespace blocks
}  // namespace ts
