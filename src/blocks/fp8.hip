// Static-scale FP8 (E4M3FN) decode GEMV and prefill GEMM kernels.
#include "blocks/fp8.h"

#include <atomic>
#include <climits>
#include <cstring>
#include <mutex>
#include <unordered_map>

#include "blocks/decode_copies.h"
#include "blocks/gemm_bf16_device.h"
#include "blocks/nvfp4_device.h"
#include "core/log.h"

#if defined(TS_DEVICE_CUDA) && defined(TS_HAVE_CUBLASLT)
#include <cublasLt.h>
#endif

namespace ts {
namespace blocks {
namespace fp8_detail {

using half2_t = ts_half2_v;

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

TS_DEVICE int fp8_first_step(int row_id, int kslice, int nsteps) {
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
          acc0[b] = ts_fdot2(bf16x2_to_h2(x0[i]), wh[i], acc0[b]);
          acc1[b] = ts_fdot2(bf16x2_to_h2(x1[i]), wh[4 + i], acc1[b]);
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
        acc0[b] = ts_fdot2(bf16x2_to_h2(x0[i]), wh[i], acc0[b]);
        acc1[b] = ts_fdot2(bf16x2_to_h2(x1[i]), wh[4 + i], acc1[b]);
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
        acc0[b] = ts_fdot2(bf16x2_to_h2(x0[i]), wh[i], acc0[b]);
        acc1[b] = ts_fdot2(bf16x2_to_h2(x1[i]), wh[4 + i], acc1[b]);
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
        acc[b] = ts_fdot2(bf16x2_to_h2(x0[i]), wh[i], acc[b]);
        acc[b] = ts_fdot2(bf16x2_to_h2(x1[i]), wh[4 + i], acc[b]);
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
        acc0 = ts_fdot2(xh[b][i], wh[i], acc0);
        acc1 = ts_fdot2(xh[b][4 + i], wh[4 + i], acc1);
      }
      const float vsum = fp8_halfwarp_sum(acc0 + acc1);
      if (hlane == 0) {
        float val = vsum * sc;
        if (p.residual) val += dev::load_elem(p.y_type, p.residual, static_cast<size_t>(b) * p.ld_residual + rr);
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

// Multi-row-per-warp X-reusing FP8 GEMV (ks_shift == 0, zero LDS, zero barrier).
template <int B, int R, bool USE_NT>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) TS_FP8_WAVES(B == 1 ? 8 : 6) fp8_gemv_mr_hip_kernel(GemvParams p) {
  const int lane = static_cast<int>(ts_lane());
  const int warp = static_cast<int>(ts_warp());
  const int row0 = (static_cast<int>(ts_block_x()) * kWarps + warp) * R;
  if (row0 >= p.n) return;

  const uint8_t* wrow[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int rr = row0 + r < p.n ? row0 + r : p.n - 1;
    wrow[r] = p.w + static_cast<size_t>(rr) * p.k;
  }

  const uint16_t* xrow[B];
#pragma unroll
  for (int b = 0; b < B; ++b) xrow[b] = p.x + static_cast<size_t>(b < p.nb ? b : p.nb - 1) * p.ldx;

  float acc0[R][B], acc1[R][B];
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int b = 0; b < B; ++b) acc0[r][b] = acc1[r][b] = 0.0f;

  const int total_vec16 = p.k >> 4;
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
  if (nfull > 0) {
    int v_cur = step_v(0);
    dev::u32x4 w_cur[R];
    load_wr(v_cur, w_cur);
    for (int it = 0; it < nfull; ++it) {
      int v_nxt = v_cur;
      dev::u32x4 w_nxt[R];
      if (it + 1 < nfull) {
        v_nxt = step_v(it + 1);
        load_wr(v_nxt, w_nxt);
      }
#pragma unroll
      for (int r = 0; r < R; ++r) fp8_issue_before(w_cur[r]);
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
#pragma unroll
      for (int r = 0; r < R; ++r) {
        half2_t wh[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) e4m3x4_to_h2(w_cur[r][i], &wh[2 * i], &wh[2 * i + 1]);
#pragma unroll
        for (int b = 0; b < B; ++b) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            acc0[r][b] = ts_fdot2(xh[b][i], wh[i], acc0[r][b]);
            acc1[r][b] = ts_fdot2(xh[b][4 + i], wh[4 + i], acc1[r][b]);
          }
        }
      }
      v_cur = v_nxt;
#pragma unroll
      for (int r = 0; r < R; ++r) w_cur[r] = w_nxt[r];
    }
  }
  const int v_tail = (nfull << 5) + lane;
  if (v_tail < total_vec16) {
    dev::u32x4 w_cur[R];
    load_wr(v_tail, w_cur);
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
#pragma unroll
    for (int r = 0; r < R; ++r) {
      half2_t wh[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) e4m3x4_to_h2(w_cur[r][i], &wh[2 * i], &wh[2 * i + 1]);
#pragma unroll
      for (int b = 0; b < B; ++b) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          acc0[r][b] = ts_fdot2(xh[b][i], wh[i], acc0[r][b]);
          acc1[r][b] = ts_fdot2(xh[b][4 + i], wh[4 + i], acc1[r][b]);
        }
      }
    }
  }

#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int rr = row0 + r;
    if (rr >= p.n) break;
    const float sc = 256.0f * (p.row_scale ? p.row_scale[rr] : nvfp4_detail::segment_scale(p.seg, rr));
#pragma unroll
    for (int b = 0; b < B; ++b) {
      if (b >= p.nb) break;
      const float vsum = ts_warp_sum(acc0[r][b] + acc1[r][b]);
      if (lane == 0) {
        float val = vsum * sc;
        if (p.residual) val += dev::load_elem(p.y_type, p.residual, static_cast<size_t>(b) * p.ld_residual + rr);
        dev::store_elem(p.y_type, p.y, static_cast<size_t>(b) * p.ldy + rr, val);
      }
    }
  }
}

// Fused gate+up SwiGLU FP8 GEMV: each warp computes both gate and up for one row, reusing X.
template <int B, int KS_SHIFT, bool USE_NT>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) fp8_gemv_glu_fused_hip_kernel(GemvParams p) {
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
          acc_g[b] = ts_fdot2(xh[b][i], hg[i], acc_g[b]);
          acc_u[b] = ts_fdot2(xh[b][i], hu[i], acc_u[b]);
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
        acc_g[b] = ts_fdot2(xh[b][i], hg[i], acc_g[b]);
        acc_u[b] = ts_fdot2(xh[b][i], hu[i], acc_u[b]);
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

template <int B>
Status launch_fp8_gemv_hip(backend::Stream& s, GemvParams p, bool is_strix) {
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
    if (p.n >= 2048) {
      const unsigned blocks = static_cast<unsigned>(backend::div_up(p.n, kWarps * 2));
      return TS_LAUNCH((fp8_gemv_mr_hip_kernel<B, 2, true>), dim3(blocks), dim3(kThreads), 0, s, p);
    }
    // K-splitting for smaller N on gfx1151 (e.g. hc.down_inject [260, 8192]).
    p.ks_shift = (p.n <= 512 && p.k >= 4096) ? 3 : ((p.k >= 1024) ? 2 : 0);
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
    } else {
      const unsigned blocks = fix_blocks(static_cast<unsigned>(backend::div_up(p.n, kWarps * 4)));
      return TS_LAUNCH((fp8_gemv_mr_hip_kernel<B, 4, true>), dim3(blocks), dim3(kThreads), 0, s, p);
    }
  }
  // Small-N wide-K (e.g. hc.down [256, 8192], router [512, 2048]): split K across warps in a block.
  p.ks_shift = (p.n <= 256 && p.k >= 2048) ? 2 : ((p.n <= 1024 && p.k >= 1024) ? 1 : 0);
  const int outs = kWarps >> p.ks_shift;
  const unsigned blocks = fix_blocks(static_cast<unsigned>(backend::div_up(p.n, outs)));
  return TS_LAUNCH((fp8_gemv_kernel<B, true>), dim3(blocks), dim3(kThreads), 0, s, p);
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
    return sum * (256.0f * (rs ? rs[n] : nvfp4_detail::segment_scale(up ? p.seg_up : p.seg, n)));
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
        if (col + 1 < p.n && (p.ldy & 1) == 0) {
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
                            int ld_res) {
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
  int m, n, k, ldd;
  bool operator==(const Fp8LtKey& o) const { return m == o.m && n == o.n && k == o.k && ldd == o.ldd; }
};
struct Fp8LtKeyHash {
  size_t operator()(const Fp8LtKey& k) const {
    return ((static_cast<size_t>(k.m) * 1000003u ^ static_cast<size_t>(k.n)) * 1000003u ^ static_cast<size_t>(k.k)) *
               1000003u ^
           static_cast<size_t>(k.ldd);
  }
};

struct Fp8LtPlan {
  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t layA = nullptr;
  cublasLtMatrixLayout_t layB = nullptr;
  cublasLtMatrixLayout_t layD = nullptr;
  cublasLtMatmulAlgo_t algo{};
  bool valid = false;
};

inline void destroy_fp8_lt_plan(Fp8LtPlan& pl) {
  if (pl.layD) cublasLtMatrixLayoutDestroy(pl.layD);
  if (pl.layB) cublasLtMatrixLayoutDestroy(pl.layB);
  if (pl.layA) cublasLtMatrixLayoutDestroy(pl.layA);
  if (pl.desc) cublasLtMatmulDescDestroy(pl.desc);
  pl.layD = pl.layB = pl.layA = nullptr;
  pl.desc = nullptr;
  pl.valid = false;
}

struct CublasLtFp8Ctx {
  static constexpr size_t kWsBytes = 32u * 1024u * 1024u;
  static constexpr size_t kTmpYBytes = 128u * 1024u * 1024u;
  cublasLtHandle_t handle = nullptr;
  uint8_t* ws = nullptr;
  uint16_t* tmp_y = nullptr;
  bool init_failed = false;
  std::mutex algo_mu;
  std::unordered_map<Fp8LtKey, Fp8LtPlan, Fp8LtKeyHash> plans;

  ~CublasLtFp8Ctx() {
    for (auto& kv : plans) destroy_fp8_lt_plan(kv.second);
    plans.clear();
  }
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
  if (alias_res && static_cast<size_t>(p.m) * static_cast<size_t>(p.n) * 2u > CublasLtFp8Ctx::kTmpYBytes) return false;
  uint16_t* d_raw = alias_res ? ctx->tmp_y : static_cast<uint16_t*>(p.y);
  const int ld_raw = alias_res ? p.n : p.ldy;
  if ((ld_raw & 7) != 0 || (p.ldy & 7) != 0 || (RES && (p.ld_residual & 7) != 0)) return false;

  const Fp8LtKey key{p.m, p.n, p.k, ld_raw};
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
      if (cublasLtMatmulDescCreate(&built.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) break;
      cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
      if (cublasLtMatmulDescSetAttribute(built.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) != CUBLAS_STATUS_SUCCESS)
        break;
      if (cublasLtMatmulDescSetAttribute(built.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) != CUBLAS_STATUS_SUCCESS)
        break;
      if (cublasLtMatrixLayoutCreate(&built.layA, CUDA_R_8F_E4M3, p.k, p.n, p.k) != CUBLAS_STATUS_SUCCESS) break;
      if (cublasLtMatrixLayoutCreate(&built.layB, CUDA_R_8F_E4M3, p.k, p.m, p.k) != CUBLAS_STATUS_SUCCESS) break;
      if (cublasLtMatrixLayoutCreate(&built.layD, CUDA_R_16BF, p.n, p.m, ld_raw) != CUBLAS_STATUS_SUCCESS) break;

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

      // Enable FP8 fast accumulation first so Ada/Hopper/Blackwell Tensor Cores can select high-throughput tiles.
      auto try_heuristic = [&](int8_t fast_accum) -> bool {
        if (cublasLtMatmulDescSetAttribute(built.desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum,
                                           sizeof(fast_accum)) != CUBLAS_STATUS_SUCCESS) {
          return false;
        }
        found = 0;
        const cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(ctx->handle, built.desc, built.layA, built.layB,
                                                                 built.layD, built.layD, pref, kReqAlgos, results, &found);
        if (st != CUBLAS_STATUS_SUCCESS || found <= 0) return false;
        for (int i = 0; i < found; ++i) {
          if (results[i].state == CUBLAS_STATUS_SUCCESS && results[i].workspaceSize <= CublasLtFp8Ctx::kWsBytes) {
            built.algo = results[i].algo;
            return true;
          }
        }
        return false;
      };

      if (try_heuristic(1) || try_heuristic(0)) {
        built.valid = true;
      }
      const cublasStatus_t d_err = cublasLtMatmulPreferenceDestroy(pref);
      if (d_err != CUBLAS_STATUS_SUCCESS) {
        TS_LOG_WARN("try_launch_fp8_cublaslt: cublasLtMatmulPreferenceDestroy failed (%d)", static_cast<int>(d_err));
      }
    } while (false);

    if (!built.valid) destroy_fp8_lt_plan(built);
    std::lock_guard<std::mutex> lock(ctx->algo_mu);
    auto [it, inserted] = ctx->plans.emplace(key, built);
    if (!inserted) {
      destroy_fp8_lt_plan(built);
    }
    plan = it->second;
  }

  if (!plan.valid) return false;

  float one = 1.0f, zero = 0.0f;
  cudaStream_t cu_stream = static_cast<cudaStream_t>(s.native_handle());
  if (cublasLtMatmul(ctx->handle, plan.desc, &one, p.w, plan.layA, d_fp8, plan.layB, &zero, d_raw, plan.layD, d_raw,
                     plan.layD, &plan.algo, ctx->ws, CublasLtFp8Ctx::kWsBytes, cu_stream) != CUBLAS_STATUS_SUCCESS) {
    return false;
  }

  const int n8 = p.n >> 3;
  if (n8 <= 32) {
    // Narrow N (e.g. hc.down N=256 -> n8=32): pack 4 rows per 128-thread CTA (100% active lanes, 4x fewer CTAs).
    const dim3 block(32u, 4u);
    const dim3 grid(1u, static_cast<uint32_t>(backend::div_up(p.m, 4)));
    *out_status = TS_LAUNCH((fp8_lt_epilogue_bf16_kernel<RES, 1>), grid, block, 0, s, d_raw,
                            static_cast<uint16_t*>(p.y), static_cast<const uint16_t*>(p.residual), d_sc, p.row_scale,
                            p.seg, p.m, p.n, ld_raw, p.ldy, p.ld_residual);
  } else {
    // 4 rows/thread -> 4x row_scale reuse and 4x fewer CTAs across wide N (e.g. in_proj N=12288, o_proj N=2048).
    const uint32_t bx = n8 <= 64 ? 64u : (n8 <= 128 ? 128u : 256u);
    const dim3 grid(static_cast<uint32_t>((static_cast<uint32_t>(n8) + bx - 1u) / bx),
                    static_cast<uint32_t>(backend::div_up(p.m, 4)));
    *out_status = TS_LAUNCH((fp8_lt_epilogue_bf16_kernel<RES, 4>), grid, dim3(bx), 0, s, d_raw,
                            static_cast<uint16_t*>(p.y), static_cast<const uint16_t*>(p.residual), d_sc, p.row_scale,
                            p.seg, p.m, p.n, ld_raw, p.ldy, p.ld_residual);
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

Status fp8_gemv(backend::Stream& s, const Fp8Args& a) {
  TS_RETURN_IF_ERROR(fp8_detail::check_call(a));
  if (a.tokens > kFp8GemvMax) return invalid_argument("fp8: %d rows on decode kernel (max %d)", a.tokens, kFp8GemvMax);
#if defined(TS_DEVICE_CUDA)
  if (!a.glu && a.tokens >= 4 && (a.w.k % 64 == 0) && is_blackwell_cuda_arch(device_arch(s))) {
    return fp8_gemm(s, a);
  }
#endif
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
#if !defined(TS_DEVICE_CUDA)
  const bool is_strix = std::strcmp(device_arch(s), "gfx1151") == 0;
  if (a.tokens == 1) return fp8_detail::launch_fp8_gemv_hip<1>(s, p, is_strix);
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
  if (p.m <= gemm_detail::SmallTile::kBM && p.k % gemm_detail::SmallTile::kKB == 0)
    return gemm_detail::launch<gemm_detail::SmallTile, dev::RuntimeShape, fp8_detail::Fp8Source<gemm_detail::SmallTile>>(s, p);
  return gemm_detail::launch<gemm_detail::BigTile, dev::RuntimeShape, fp8_detail::Fp8Source<gemm_detail::BigTile>>(s, p);
}

void fp8_warm_cublaslt() {
#if defined(TS_DEVICE_CUDA) && defined(TS_HAVE_CUBLASLT)
  if (auto* ctx = fp8_detail::get_cublaslt_fp8_ctx()) {
    // Trigger one tiny E4M3 cuBLASLt matmul so handle/workspace/FP8 module load finishes during model load.
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layD = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS) {
      const cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
      const int8_t fast_accum = 1;
      const bool attrs_ok =
          cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum)) ==
              CUBLAS_STATUS_SUCCESS;
      const size_t ws_sz = fp8_detail::CublasLtFp8Ctx::kWsBytes;
      if (attrs_ok &&
          cublasLtMatrixLayoutCreate(&layA, CUDA_R_8F_E4M3, 256, 256, 256) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatrixLayoutCreate(&layB, CUDA_R_8F_E4M3, 256, 256, 256) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatrixLayoutCreate(&layD, CUDA_R_16BF, 256, 256, 256) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz)) ==
              CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulHeuristicResult_t res{};
        int returned = 0;
        if (cublasLtMatmulAlgoGetHeuristic(ctx->handle, desc, layA, layB, layD, layD, pref, 1, &res, &returned) ==
                CUBLAS_STATUS_SUCCESS &&
            returned > 0) {
          const float alpha = 1.0f, beta = 0.0f;
          const uint8_t* a_ptr = reinterpret_cast<const uint8_t*>(ctx->tmp_y);
          const uint8_t* b_ptr = a_ptr + 65536;
          uint16_t* d_ptr = ctx->tmp_y + 65536;
          const cublasStatus_t mm_err =
              cublasLtMatmul(ctx->handle, desc, &alpha, a_ptr, layA, b_ptr, layB, &beta, d_ptr, layD, d_ptr, layD,
                             &res.algo, ctx->ws, ws_sz, nullptr);
          if (mm_err != CUBLAS_STATUS_SUCCESS) {
            TS_LOG_WARN("fp8_warm_cublaslt: cublasLtMatmul failed (%d)", static_cast<int>(mm_err));
          }
          const cudaError_t sync_err = cudaStreamSynchronize(nullptr);
          if (sync_err != cudaSuccess) {
            TS_LOG_WARN("fp8_warm_cublaslt: cudaStreamSynchronize failed: %s", cudaGetErrorString(sync_err));
          }
        }
      }
    }
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (layD) cublasLtMatrixLayoutDestroy(layD);
    if (layB) cublasLtMatrixLayoutDestroy(layB);
    if (layA) cublasLtMatrixLayoutDestroy(layA);
    if (desc) cublasLtMatmulDescDestroy(desc);
  }
#endif
}

}  // namespace blocks
}  // namespace ts
