// Q8_0 (block-32 INT8) dense linear kernels for HIP and CUDA.
// Supports both high-bandwidth split layout (int8 [N, K] + FP16 scales [N, K/32], 16B uint4 coalesced loads)
// and packed layout ([N, K/32, 34] fallback when scales == nullptr).
// GEMV + SwiGLU GEMV (graph-capture safe for T <= 32) and dequant-BF16 GEMM for prefill (T > 32).
#include "blocks/q8_0.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#if defined(TS_DEVICE_HIP)
#include <cstdlib>
#include <cstring>
#endif
#include <mutex>
#include <unordered_map>

#include "blocks/block_device.h"
#if defined(TS_DEVICE_HIP)
#include "blocks/decode_copies.h"
#include "blocks/wmma_f16.h"
#endif
#include "blocks/gemm_bf16.h"
#include "blocks/weight_unpack.h"

namespace ts {
namespace blocks {
namespace q8_detail {

using dev::DType;
using unpack::apply_sq_relu_clamp;
using unpack::bf16x2_to_h2;
using unpack::dot2_f32_f16;
using unpack::f16_to_f32;
using unpack::half2_t;
using unpack::i8x4_to_h2;
using unpack::pack_bf16x2_rne;

constexpr int kSplitThreads = 256;
constexpr int kSplitWarps = kSplitThreads / TS_WARP_SIZE;

TS_DEVICE dev::u32x4 q8_ld_evict_u4(const dev::u32x4* ptr) {
#if defined(TS_DEVICE_CUDA)
  uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm("ld.global.L1::evict_first.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
#else
  v = __ldcs(reinterpret_cast<const uint4*>(ptr));
#endif
  return dev::u32x4{v.x, v.y, v.z, v.w};
#else
  return ts_nt_load(ptr);
#endif
}

TS_DEVICE void q8_issue_before(dev::u32x4& q) {
#if defined(__HIP_DEVICE_COMPILE__)
  __asm__ volatile("" : "+v"(q) : : "memory");
#else
  (void)q;
#endif
}

TS_DEVICE uint32_t q8_pack_h2_scaled_bf16x2(half2_t h, float sc) {
#if defined(TS_DEVICE_HIP)
  const float f0 = static_cast<float>(h[0]) * sc;
  const float f1 = static_cast<float>(h[1]) * sc;
#else
  const float f0 = __half2float(h.x) * sc;
  const float f1 = __half2float(h.y) * sc;
#endif
  return pack_bf16x2_rne(f0, f1);
}

// Read 4 consecutive int8 values from a 2-byte aligned pointer (bp + 2 + 4*sub) via two uint16_t loads.
TS_DEVICE void q8_load4_i8(const uint8_t* p, float& w0, float& w1, float& w2, float& w3) {
  const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
  const uint16_t a = p16[0];
  const uint16_t b = p16[1];
  w0 = static_cast<float>(static_cast<int8_t>(a & 0xffu));
  w1 = static_cast<float>(static_cast<int8_t>(a >> 8));
  w2 = static_cast<float>(static_cast<int8_t>(b & 0xffu));
  w3 = static_cast<float>(static_cast<int8_t>(b >> 8));
}

TS_DEVICE float q8_warp_sum_dyn(float v) {
#if defined(TS_DEVICE_HIP)
  for (int off = warpSize >> 1; off > 0; off >>= 1) v += __shfl_down(v, off);
#else
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
#endif
  return v;
}

int cached_warp_size(int dev_id) {
#if defined(TS_DEVICE_HIP)
  static std::atomic<int> cache[16] = {};
  if (dev_id >= 0 && dev_id < 16) {
    int w = cache[dev_id].load(std::memory_order_relaxed);
    if (w > 0) return w;
    hipDeviceProp_t prop{};
    w = (hipGetDeviceProperties(&prop, dev_id) == hipSuccess && prop.warpSize > 0) ? prop.warpSize : TS_WARP_SIZE;
    cache[dev_id].store(w, std::memory_order_relaxed);
    return w;
  }
  hipDeviceProp_t prop{};
  return (hipGetDeviceProperties(&prop, dev_id) == hipSuccess && prop.warpSize > 0) ? prop.warpSize : TS_WARP_SIZE;
#else
  (void)dev_id;
  return TS_WARP_SIZE;
#endif
}

int choose_split_ks_shift(int n, int k, bool glu, bool is_gfx1151 = false) {
  int ks = 0;
  if (n <= 256 && k >= 2048) {
    ks = 3;
  } else if (n <= 512 && k >= 4096) {
    ks = 3;
  } else if (n <= 512 && k >= 2048) {
    ks = 2;
  } else if (n < 1024 && k >= 1024) {
    ks = 1;
  } else if (is_gfx1151 && !glu && n <= 2048 && k >= 2048) {
    ks = 1;
  }
  if (glu && ks > 2) ks = 2;
  return ks;
}

struct SplitGemvParams {
  const uint8_t* w_i8;
  const uint16_t* w_sc;
  const uint8_t* w_up_i8;
  const uint16_t* w_up_sc;
  const uint16_t* x;
  int ldx;
  int nb;
  void* y;
  DType y_type;
  int ldy;
  const void* residual;
  int ld_residual;
  int n;
  int k;
  int ks_shift;
  int glu;
  float sq_relu_clamp;
};

// High-bandwidth split-layout Q8_0 GEMV and SwiGLU GEMV:
// Weights are int8 [N, K] (16B non-temporal uint4 coalesced loads) + FP16 scales [N, K/32].
// 256 threads/WG (8 warps on wave32), ks_shift K-splitting with LDS partial reduction,
// 2-stage software prefetch, single weight unpack shared across all B tokens, target <= 56 VGPRs.
template <int B>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kSplitThreads) q8_0_split_gemv_kernel(SplitGemvParams p) {
  TS_SHARED float part[kSplitWarps][B];
  const int lane = static_cast<int>(ts_lane());
  const int warp = static_cast<int>(ts_warp());
  const int ks = 1 << p.ks_shift;
  const int kslice = warp & (ks - 1);
  const int unit = warp >> p.ks_shift;
  const int units = kSplitWarps >> p.ks_shift;
  const int mat = p.glu ? (unit & 1) : 0;
  const int outs = p.glu ? (units >> 1) : units;
  const int row = static_cast<int>(ts_block_x()) * outs + (p.glu ? (unit >> 1) : unit);
  if (p.ks_shift == 0 && !p.glu && row >= p.n) return;
  const int live_row = row < p.n ? row : p.n - 1;

  const int nblk = p.k >> 5;
  const int total_vec16 = p.k >> 4;
  const uint8_t* w_row = (mat ? p.w_up_i8 : p.w_i8) + static_cast<size_t>(live_row) * static_cast<size_t>(p.k);
  const uint16_t* sc_row = (mat ? p.w_up_sc : p.w_sc) + static_cast<size_t>(live_row) * static_cast<size_t>(nblk);
  const auto* w4_row = reinterpret_cast<const dev::u32x4*>(w_row);

  const int per_slice = (total_vec16 + ks - 1) >> p.ks_shift;
  const int beg = kslice * per_slice;
  const int end = min(total_vec16, beg + per_slice);

  const uint16_t* xrow[B];
#pragma unroll
  for (int b = 0; b < B; ++b) {
    xrow[b] = p.x + static_cast<size_t>(b < p.nb ? b : p.nb - 1) * p.ldx;
  }

  float acc[B];
#pragma unroll
  for (int b = 0; b < B; ++b) acc[b] = 0.0f;

  const int span = end - beg;
  const int nfull = span > 0 ? (span >> 5) : 0;
  if (nfull > 0) {
    int v_cur = beg + lane;
    dev::u32x4 w_cur = q8_ld_evict_u4(w4_row + v_cur);
    uint16_t sc_cur = sc_row[v_cur >> 1];
    for (int it = 0; it < nfull; ++it) {
      int v_nxt = v_cur;
      dev::u32x4 w_nxt = {};
      uint16_t sc_nxt = 0;
      if (it + 1 < nfull) {
        v_nxt = beg + ((it + 1) << 5) + lane;
        w_nxt = q8_ld_evict_u4(w4_row + v_nxt);
        sc_nxt = sc_row[v_nxt >> 1];
      }
      q8_issue_before(w_cur);
      const float sc = f16_to_f32(sc_cur);
      half2_t wh[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) i8x4_to_h2(w_cur[i], &wh[2 * i], &wh[2 * i + 1]);
#pragma unroll
      for (int b = 0; b < B; ++b) {
        const dev::u32x4 x0 = reinterpret_cast<const dev::u32x4*>(xrow[b])[2 * v_cur];
        const dev::u32x4 x1 = reinterpret_cast<const dev::u32x4*>(xrow[b])[2 * v_cur + 1];
        float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          d0 = dot2_f32_f16(bf16x2_to_h2(x0[i]), wh[i], d0);
          d1 = dot2_f32_f16(bf16x2_to_h2(x1[i]), wh[4 + i], d1);
        }
        acc[b] = fmaf(d0 + d1, sc, acc[b]);
      }
      v_cur = v_nxt;
      w_cur = w_nxt;
      sc_cur = sc_nxt;
    }
  }

  const int v_tail = beg + (nfull << 5) + lane;
  if (v_tail < end) {
    const dev::u32x4 w_cur = q8_ld_evict_u4(w4_row + v_tail);
    const float sc = f16_to_f32(sc_row[v_tail >> 1]);
    half2_t wh[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) i8x4_to_h2(w_cur[i], &wh[2 * i], &wh[2 * i + 1]);
#pragma unroll
    for (int b = 0; b < B; ++b) {
      const dev::u32x4 x0 = reinterpret_cast<const dev::u32x4*>(xrow[b])[2 * v_tail];
      const dev::u32x4 x1 = reinterpret_cast<const dev::u32x4*>(xrow[b])[2 * v_tail + 1];
      float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        d0 = dot2_f32_f16(bf16x2_to_h2(x0[i]), wh[i], d0);
        d1 = dot2_f32_f16(bf16x2_to_h2(x1[i]), wh[4 + i], d1);
      }
      acc[b] = fmaf(d0 + d1, sc, acc[b]);
    }
  }

  if (p.ks_shift == 0 && !p.glu) {
#pragma unroll
    for (int b = 0; b < B; ++b) {
      if (b >= p.nb) break;
      float val = ts_warp_sum(acc[b]);
      if (lane == 0) {
        if (p.residual) val += dev::load_elem(p.y_type, p.residual, static_cast<size_t>(b) * p.ld_residual + row);
        val = apply_sq_relu_clamp(val, p.sq_relu_clamp);
        dev::store_elem(p.y_type, p.y, static_cast<size_t>(b) * p.ldy + row, val);
      }
    }
    return;
  }

#pragma unroll
  for (int b = 0; b < B; ++b) {
    const float s = ts_warp_sum(acc[b]);
    if (lane == 0) part[warp][b] = s;
  }
  ts_barrier();

  if (kslice != 0 || mat != 0 || lane != 0 || row >= p.n) return;
#pragma unroll
  for (int b = 0; b < B; ++b) {
    if (b >= p.nb) break;
    float val = 0.0f;
    for (int j = 0; j < ks; ++j) val += part[warp + j][b];
    if (p.glu) {
      float u = 0.0f;
      for (int j = 0; j < ks; ++j) u += part[warp + ks + j][b];
      val = dev::silu(val) * u;
    }
    if (p.residual) val += dev::load_elem(p.y_type, p.residual, static_cast<size_t>(b) * p.ld_residual + row);
    if (!p.glu) val = apply_sq_relu_clamp(val, p.sq_relu_clamp);
    dev::store_elem(p.y_type, p.y, static_cast<size_t>(b) * p.ldy + row, val);
  }
}

// High-bandwidth split-layout Q8_0 -> BF16 dequantization:
// 1 thread per 16-elem uint4 vector -> 1 non-temporal 16B load + 2 coalesced 16B stores (32B/thread).
TS_GLOBAL void TS_LAUNCH_BOUNDS(256)
q8_0_split_dequant_bf16_kernel(const uint8_t* TS_RESTRICT w_i8, const uint16_t* TS_RESTRICT w_sc,
                               uint16_t* TS_RESTRICT dst, int n, int k) {
  const size_t total_vec = static_cast<size_t>(n) * static_cast<size_t>(k >> 4);
  const size_t vec_idx = static_cast<size_t>(ts_global_x());
  if (vec_idx >= total_vec) return;

  const dev::u32x4 wv = q8_ld_evict_u4(reinterpret_cast<const dev::u32x4*>(w_i8) + vec_idx);
  const float sc = f16_to_f32(w_sc[vec_idx >> 1]);

  dev::u32x4 out0, out1;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    half2_t h0, h1;
    i8x4_to_h2(wv[i], &h0, &h1);
    out0[2 * i] = q8_pack_h2_scaled_bf16x2(h0, sc);
    out0[2 * i + 1] = q8_pack_h2_scaled_bf16x2(h1, sc);
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    half2_t h0, h1;
    i8x4_to_h2(wv[2 + i], &h0, &h1);
    out1[2 * i] = q8_pack_h2_scaled_bf16x2(h0, sc);
    out1[2 * i + 1] = q8_pack_h2_scaled_bf16x2(h1, sc);
  }

  dev::u32x4* dst4 = reinterpret_cast<dev::u32x4*>(dst) + (vec_idx << 1);
  dst4[0] = out0;
  dst4[1] = out1;
}

#if defined(TS_DEVICE_HIP)

constexpr int kGfx11MaxLdsScales = 256;

bool q8_gfx11_gemv_v2() {
  static const bool val = []() {
    if (const char* v = std::getenv("TS_Q8_GFX11_GEMV_V2"); v && *v) {
      return std::atoi(v) != 0;
    }
    return true;
  }();
  return val;
}

bool q8_gfx11_nt() {
  static const bool val = []() {
    if (const char* v = std::getenv("TS_Q8_GFX11_NT"); v && *v) {
      return std::atoi(v) != 0;
    }
    return true;
  }();
  return val;
}

template <bool USE_NT>
TS_DEVICE dev::u32x4 q8_ld_u4(const dev::u32x4* ptr) {
  if constexpr (USE_NT) {
    return q8_ld_evict_u4(ptr);
  } else {
    return *ptr;
  }
}

// Strix Halo (gfx1151) B=1 split-layout Q8_0 GEMV:
// - Cooperatively stages CTA scale rows in LDS when nblk <= 256 (K <= 8192, <= 4 KB LDS).
// - Processes 32 B/lane (2 x u32x4 = 1 KB contiguous per warp-iter) with 2-stage VGPR software prefetch.
// - Strictly FP32 accumulation via dot2_f32_f16 + fmaf (zero KL drift).
template <bool USE_NT>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kSplitThreads) q8_0_split_gemv_b1_gfx11_kernel(SplitGemvParams p) {
  TS_SHARED uint16_t s_sc[kSplitWarps][kGfx11MaxLdsScales];
  TS_SHARED float part[kSplitWarps];

  const int lane = static_cast<int>(ts_lane());
  const int warp = static_cast<int>(ts_warp());
  const int ks = 1 << p.ks_shift;
  const int kslice = warp & (ks - 1);
  const int unit = warp >> p.ks_shift;
  const int outs = kSplitWarps >> p.ks_shift;
  const int row = static_cast<int>(ts_block_x()) * outs + unit;
  const int live_row = row < p.n ? row : p.n - 1;

  const int nblk = p.k >> 5;
  const int total_vec16 = p.k >> 4;
  const uint8_t* w_row = p.w_i8 + static_cast<size_t>(live_row) * static_cast<size_t>(p.k);
  const uint16_t* sc_row = p.w_sc + static_cast<size_t>(live_row) * static_cast<size_t>(nblk);
  const auto* w4_row = reinterpret_cast<const dev::u32x4*>(w_row);
  const auto* x4 = reinterpret_cast<const dev::u32x4*>(p.x);

  const bool use_lds_sc = (nblk <= kGfx11MaxLdsScales);
  if (use_lds_sc) {
    if (row < p.n) {
      const int u_tid = (kslice << 5) + lane;
      const int u_stride = ks << 5;
      for (int idx = u_tid; idx < nblk; idx += u_stride) {
        s_sc[unit][idx] = sc_row[idx];
      }
    }
    ts_barrier();
  }

  if (p.ks_shift == 0 && row >= p.n) return;

  float acc = 0.0f;
  if (row < p.n) {
    const int per_slice = (total_vec16 + ks - 1) >> p.ks_shift;
    const int beg = kslice * per_slice;
    const int end = min(total_vec16, beg + per_slice);
    const int span = end - beg;
    const int nfull = span > 0 ? (span >> 6) : 0;

    auto accum_vec16 = [&](const dev::u32x4& wv, uint16_t sc_bits, int v) {
      const float sc = f16_to_f32(sc_bits);
      half2_t wh[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) i8x4_to_h2(wv[i], &wh[2 * i], &wh[2 * i + 1]);
      const dev::u32x4 x0 = x4[2 * v];
      const dev::u32x4 x1 = x4[2 * v + 1];
      float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        d0 = dot2_f32_f16(bf16x2_to_h2(x0[i]), wh[i], d0);
        d1 = dot2_f32_f16(bf16x2_to_h2(x1[i]), wh[4 + i], d1);
      }
      acc = fmaf(d0 + d1, sc, acc);
    };

    if (nfull > 0) {
      int v0_cur = beg + lane;
      int v1_cur = beg + 32 + lane;
      dev::u32x4 w0_cur = q8_ld_u4<USE_NT>(w4_row + v0_cur);
      dev::u32x4 w1_cur = q8_ld_u4<USE_NT>(w4_row + v1_cur);
      uint16_t sc0_cur = use_lds_sc ? s_sc[unit][v0_cur >> 1] : sc_row[v0_cur >> 1];
      uint16_t sc1_cur = use_lds_sc ? s_sc[unit][v1_cur >> 1] : sc_row[v1_cur >> 1];
      for (int it = 0; it < nfull; ++it) {
        int v0_nxt = v0_cur;
        int v1_nxt = v1_cur;
        dev::u32x4 w0_nxt = {};
        dev::u32x4 w1_nxt = {};
        uint16_t sc0_nxt = 0;
        uint16_t sc1_nxt = 0;
        if (it + 1 < nfull) {
          const int next_base = beg + ((it + 1) << 6);
          v0_nxt = next_base + lane;
          v1_nxt = next_base + 32 + lane;
          w0_nxt = q8_ld_u4<USE_NT>(w4_row + v0_nxt);
          w1_nxt = q8_ld_u4<USE_NT>(w4_row + v1_nxt);
          sc0_nxt = use_lds_sc ? s_sc[unit][v0_nxt >> 1] : sc_row[v0_nxt >> 1];
          sc1_nxt = use_lds_sc ? s_sc[unit][v1_nxt >> 1] : sc_row[v1_nxt >> 1];
        }
        q8_issue_before(w0_cur);
        accum_vec16(w0_cur, sc0_cur, v0_cur);
        q8_issue_before(w1_cur);
        accum_vec16(w1_cur, sc1_cur, v1_cur);
        v0_cur = v0_nxt;
        v1_cur = v1_nxt;
        w0_cur = w0_nxt;
        w1_cur = w1_nxt;
        sc0_cur = sc0_nxt;
        sc1_cur = sc1_nxt;
      }
    }

    const int rem_beg = beg + (nfull << 6);
    const int v_t0 = rem_beg + lane;
    if (v_t0 < end) {
      const dev::u32x4 wv = q8_ld_u4<USE_NT>(w4_row + v_t0);
      const uint16_t sc = use_lds_sc ? s_sc[unit][v_t0 >> 1] : sc_row[v_t0 >> 1];
      accum_vec16(wv, sc, v_t0);
    }
    const int v_t1 = rem_beg + 32 + lane;
    if (v_t1 < end) {
      const dev::u32x4 wv = q8_ld_u4<USE_NT>(w4_row + v_t1);
      const uint16_t sc = use_lds_sc ? s_sc[unit][v_t1 >> 1] : sc_row[v_t1 >> 1];
      accum_vec16(wv, sc, v_t1);
    }
  }

  if (p.ks_shift == 0) {
    float val = ts_warp_sum(acc);
    if (lane == 0) {
      if (p.residual) val += dev::load_elem(p.y_type, p.residual, row);
      val = apply_sq_relu_clamp(val, p.sq_relu_clamp);
      dev::store_elem(p.y_type, p.y, row, val);
    }
    return;
  }

  const float s = ts_warp_sum(acc);
  if (lane == 0) part[warp] = s;
  ts_barrier();

  if (kslice != 0 || lane != 0 || row >= p.n) return;
  float val = 0.0f;
  for (int j = 0; j < ks; ++j) val += part[warp + j];
  if (p.residual) val += dev::load_elem(p.y_type, p.residual, row);
  val = apply_sq_relu_clamp(val, p.sq_relu_clamp);
  dev::store_elem(p.y_type, p.y, row, val);
}

constexpr int kWmmaThreads = 256;
constexpr int kWmmaGM = 2;
constexpr int kWmmaGN = 4;
constexpr int kWmmaTN = 2;
constexpr int kWmmaBN = kWmmaGN * kWmmaTN * 16;  // 128
[[maybe_unused]] constexpr int kWmmaBK = 32;

struct SplitWmmaParams {
  const uint8_t* w_i8;
  const uint16_t* w_sc;
  const uint8_t* w_up_i8;
  const uint16_t* w_up_sc;
  const uint16_t* x;
  int ldx;
  int m;
  int n;
  int k;
  void* y;
  int ldy;
  const void* residual;
  int ld_residual;
  float sq_relu_clamp;
  int m_first;
};

enum class SplitWmmaEpi : int { kNone, kResidual, kSwiglu };

int q8_gfx11_wmma_max_t() {
  static const int val = []() {
    if (const char* v = std::getenv("TS_Q8_GFX11_WMMA_MAX_T"); v && *v) {
      return std::atoi(v);
    }
    return 1024;
  }();
  return val;
}

int q8_gfx11_wmma_bm_override() {
  static const int val = []() {
    if (const char* v = std::getenv("TS_Q8_GFX11_WMMA_BM"); v && *v) {
      return std::atoi(v);
    }
    return 0;
  }();
  return val;
}

// Fused split-Q8_0 FP16 WMMA prefill GEMM (and fused SwiGLU GEMM) for gfx11 (Strix Halo gfx1151).
// Eliminates global BF16 dequant scratch (3x LPDDR5X traffic + MALL thrashing):
// - Stages BF16 X -> FP16 via v_cvt_pkrtz_f16_f32 and dequantizes int8 W * fp16 scale directly in packed FP16
//   via i8x4_to_h2 + v_pk_mul_f16 (10-bit mantissa > 8-bit int8, ~2.5x fewer VALU ops than BF16 RNE packing).
// - Accumulates directly in FP32 via __builtin_amdgcn_wmma_f32_16x16x16_f16_w32 with no redundant total[] flush
//   array (halves accumulator VGPRs for high wave occupancy) and streams A tiles to keep operand VGPRs at 24.
// - Supports two tiles: TM=2, NBUF=2 (64x128x32, 30,720 B LDS) for M <= 256 and TM=4, NBUF=1 (128x128x32,
//   20,480 B LDS, 2x weight reuse) for M > 256; both <= 32 KB LDS for >= 2 CTAs/CU.
template <SplitWmmaEpi EPI, bool YF32, int TM, int NBUF>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kWmmaThreads) q8_0_split_wmma_gemm_gfx11_kernel(SplitWmmaParams p) {
#if defined(TS_TILE_GFX11)
  constexpr bool kGlu = (EPI == SplitWmmaEpi::kSwiglu);
  constexpr dev::DType kY = YF32 ? dev::DType::kF32 : dev::DType::kBF16;
  constexpr int kBM = kWmmaGM * TM * 16;          // 64 (TM=2) or 128 (TM=4)
  constexpr int kWarpM = TM * 16;                 // 32 (TM=2) or 64 (TM=4)
  constexpr int kStride = kWmmaBK + 8;            // 40 f16 (80 B) per row: bank-conflict-free LDS reads
  constexpr int kVec = kWmmaBK / 8;               // 4x 16B vectors per row
  constexpr int kXv = kBM * kVec / kWmmaThreads;  // 1 (BM=64) or 2 (BM=128)
  static_assert(kXv >= 1 && kVec % kXv == 0, "a thread's X vectors lie in one row");
  static_assert(TM % 2 == 0, "epilogue flushes 32 M-rows per sub-pass");
  constexpr int kOneBuf = (kBM + kWmmaBN) * kStride;  // 7,680 (15,360 B) or 10,240 (20,480 B)
  constexpr int kEpiM = 32;
  constexpr int kOut = kEpiM * kWmmaBN * 2;  // 8,192 ts_f16 (16,384 B) for 32x128 epilogue floats
  static_assert(NBUF * kOneBuf >= kOut, "epilogue scratch fits inside LDS");

  TS_SHARED __attribute__((aligned(16))) ts_f16 lds[NBUF * kOneBuf];

  const int t = static_cast<int>(ts_thread_x());
  const int lane = t & 31;
  const int warp = t >> 5;
  constexpr int nout = kGlu ? (kWmmaBN / 2) : kWmmaBN;

  const int m0 = static_cast<int>(p.m_first ? ts_block_x() : ts_block_y()) * kBM;
  const int n0 = static_cast<int>(p.m_first ? ts_block_y() : ts_block_x()) * nout;
  const int wm = (warp / kWmmaGN) * kWarpM;
  const int wn = (warp % kWmmaGN) * (kWmmaTN * 16);

  // Cooperative A (BF16 X [kBM, 32]): 256 threads -> kXv x 16B u32x4 loads per thread.
  const int xr = (t * kXv) / kVec;
  const int xc = ((t * kXv) % kVec) * 8;
  const int mr = m0 + xr;
  const uint16_t* xrow = p.x + static_cast<size_t>(mr < p.m ? mr : m0) * p.ldx + xc;

  // Cooperative B (int8 W [128, 32] + FP16 scale [128, 1]): 256 threads -> 1x 16B u32x4 load per thread (2 threads/row).
  const int wr = t >> 1;
  const int wc = (t & 1) * 16;
  const int n_local = kGlu ? (wr & (kWmmaBN / 2 - 1)) : wr;
  const int nr = n0 + n_local;
  const int live_nr = (nr < p.n) ? nr : n0;
  const bool is_up = kGlu && (wr >= kWmmaBN / 2);
  const int nblk = p.k >> 5;
  const uint8_t* w_row = (is_up ? p.w_up_i8 : p.w_i8) + static_cast<size_t>(live_nr) * static_cast<size_t>(p.k) + wc;
  const uint16_t* sc_row = (is_up ? p.w_up_sc : p.w_sc) + static_cast<size_t>(live_nr) * static_cast<size_t>(nblk);

  dev::u32x4 sx[kXv];
  dev::u32x4 wv = {};
  uint16_t wsc = 0;

  const auto fetch = [&](int kt) {
    const auto* xp = reinterpret_cast<const dev::u32x4*>(xrow + static_cast<size_t>(kt) * kWmmaBK);
#pragma unroll
    for (int v = 0; v < kXv; ++v) sx[v] = xp[v];
    wv = *reinterpret_cast<const dev::u32x4*>(w_row + static_cast<size_t>(kt) * kWmmaBK);
    wsc = sc_row[kt];
  };

  const auto put = [&](int buf) {
    auto* xd = reinterpret_cast<dev::u32x4*>(lds + buf * kOneBuf + xr * kStride + xc);
#pragma unroll
    for (int v = 0; v < kXv; ++v) {
      dev::u32x4 xh;
#pragma unroll
      for (int i = 0; i < 4; ++i) xh[i] = ts_bit_cast<uint32_t>(bf16x2_to_h2(sx[v][i]));
      xd[v] = xh;
    }
    const uint32_t sc_pk = static_cast<uint32_t>(wsc) | (static_cast<uint32_t>(wsc) << 16);
    const half2_t sc2 = ts_bit_cast<half2_t>(sc_pk);
    dev::u32x4 b0, b1;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      half2_t h0, h1;
      i8x4_to_h2(wv[i], &h0, &h1);
      b0[2 * i] = ts_bit_cast<uint32_t>(h0 * sc2);
      b0[2 * i + 1] = ts_bit_cast<uint32_t>(h1 * sc2);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      half2_t h0, h1;
      i8x4_to_h2(wv[2 + i], &h0, &h1);
      b1[2 * i] = ts_bit_cast<uint32_t>(h0 * sc2);
      b1[2 * i + 1] = ts_bit_cast<uint32_t>(h1 * sc2);
    }
    dev::u32x4* bd = reinterpret_cast<dev::u32x4*>(lds + buf * kOneBuf + (kBM + wr) * kStride + wc);
    bd[0] = b0;
    bd[1] = b1;
  };

  wmma16::float8 acc[TM * kWmmaTN];
  const wmma16::float8 zero8 = wmma16::zero8();
#pragma unroll
  for (int i = 0; i < TM * kWmmaTN; ++i) acc[i] = zero8;

  const int steps = nblk;
  fetch(0);
  put(0);
  ts_barrier();

  for (int kt = 0; kt < steps; ++kt) {
    const int buf = (NBUF == 2) ? (kt & 1) : 0;
    const bool more = kt + 1 < steps;
    if (more) fetch(kt + 1);

    const ts_f16* xb = lds + buf * kOneBuf;
    const ts_f16* wb = lds + buf * kOneBuf + kBM * kStride;
#pragma unroll
    for (int ks = 0; ks < kWmmaBK; ks += 16) {
      wmma16::Operand b[kWmmaTN];
#pragma unroll
      for (int j = 0; j < kWmmaTN; ++j) b[j] = wmma16::load_b(wb + (wn + j * 16) * kStride + ks, kStride, lane);
#pragma unroll
      for (int i = 0; i < TM; ++i) {
        const wmma16::Operand ai = wmma16::load_a(xb + (wm + i * 16) * kStride + ks, kStride, lane);
#pragma unroll
        for (int j = 0; j < kWmmaTN; ++j)
          acc[i * kWmmaTN + j] = wmma16::mul_add(ai, b[j], acc[i * kWmmaTN + j]);
      }
#pragma unroll
      for (int i = 0; i < TM * kWmmaTN; ++i) wmma16::pin(acc[i]);
    }

    if (more) {
      if constexpr (NBUF == 1) ts_barrier();
      put((NBUF == 2) ? (buf ^ 1) : 0);
    }
    ts_barrier();
  }

  // Epilogue: 32 M-rows x 128 N-cols at a time through LDS (16,384 B) for coalesced global stores.
  float* out = reinterpret_cast<float*>(lds);
  for (int h = 0; h < kWmmaGM; ++h) {
    for (int sub = 0; sub < TM; sub += 2) {
      if (warp / kWmmaGN == h) {
#pragma unroll
        for (int ii = 0; ii < 2; ++ii) {
          const int i = sub + ii;
#pragma unroll
          for (int j = 0; j < kWmmaTN; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e)
              out[(ii * 16 + wmma16::result_row(lane, e)) * kWmmaBN + wn + j * 16 + wmma16::result_col(lane, e)] =
                  acc[i * kWmmaTN + j][e];
        }
      }
      ts_barrier();
      for (int idx = t; idx < kEpiM * nout; idx += kWmmaThreads) {
        const int lr = idx / nout, c = idx % nout;
        const int m = m0 + h * kWarpM + sub * 16 + lr;
        const int n = n0 + c;
        if (m < p.m && n < p.n) {
          float v = out[lr * kWmmaBN + c];
          if constexpr (kGlu) {
            v = dev::silu(v) * out[lr * kWmmaBN + kWmmaBN / 2 + c];
          } else {
            if constexpr (EPI == SplitWmmaEpi::kResidual) {
              v += dev::load_elem(kY, p.residual, static_cast<size_t>(m) * p.ld_residual + n);
            }
            v = apply_sq_relu_clamp(v, p.sq_relu_clamp);
          }
          dev::store_elem(kY, p.y, static_cast<size_t>(m) * p.ldy + n, v);
        }
      }
      ts_barrier();
    }
  }
#else
  (void)p;
#endif
}

template <int TM, int NBUF>
Status launch_split_wmma_gfx11_tile(backend::Stream& s, const SplitWmmaParams& p, bool y_is_f32, bool glu) {
  constexpr int kBM = kWmmaGM * TM * 16;
  const int nout = glu ? (kWmmaBN / 2) : kWmmaBN;
  const unsigned gm = static_cast<unsigned>((p.m + kBM - 1) / kBM);
  const unsigned gn = static_cast<unsigned>((p.n + nout - 1) / nout);
  const dim3 grid = p.m_first ? dim3(gm, gn) : dim3(gn, gm);
  if (glu) {
    return TS_LAUNCH((q8_0_split_wmma_gemm_gfx11_kernel<SplitWmmaEpi::kSwiglu, false, TM, NBUF>), grid,
                     dim3(kWmmaThreads), 0, s, p);
  }
  if (p.residual) {
    if (y_is_f32) {
      return TS_LAUNCH((q8_0_split_wmma_gemm_gfx11_kernel<SplitWmmaEpi::kResidual, true, TM, NBUF>), grid,
                       dim3(kWmmaThreads), 0, s, p);
    }
    return TS_LAUNCH((q8_0_split_wmma_gemm_gfx11_kernel<SplitWmmaEpi::kResidual, false, TM, NBUF>), grid,
                     dim3(kWmmaThreads), 0, s, p);
  }
  if (y_is_f32) {
    return TS_LAUNCH((q8_0_split_wmma_gemm_gfx11_kernel<SplitWmmaEpi::kNone, true, TM, NBUF>), grid,
                     dim3(kWmmaThreads), 0, s, p);
  }
  return TS_LAUNCH((q8_0_split_wmma_gemm_gfx11_kernel<SplitWmmaEpi::kNone, false, TM, NBUF>), grid,
                   dim3(kWmmaThreads), 0, s, p);
}

Status launch_split_wmma_gfx11(backend::Stream& s, const SplitWmmaParams& p, bool y_is_f32, bool glu) {
  const int bm_ov = q8_gfx11_wmma_bm_override();
  const bool use_big = (bm_ov == 128) || (bm_ov == 0 && p.m > 1024);
  if (use_big) {
    return launch_split_wmma_gfx11_tile<4, 1>(s, p, y_is_f32, glu);
  }
  return launch_split_wmma_gfx11_tile<2, 2>(s, p, y_is_f32, glu);
}

#endif  // TS_DEVICE_HIP

// Coalesced 8-lanes-per-block packed Q8_0 GEMV fallback ([N, K/32, 34] layout):
// Each 32-element block (34 bytes: 2B fp16 scale + 32B int8) is processed by 8 consecutive lanes,
// each lane reading 4 consecutive int8 weights and 4 consecutive BF16 activations (64-bit uint2 load).
template <int MAX_T>
TS_GLOBAL void TS_LAUNCH_BOUNDS(256)
q8_0_gemv_kernel(const uint8_t* TS_RESTRICT w, const uint16_t* TS_RESTRICT x, int ldx,
                 void* TS_RESTRICT y, DType y_type, int ldy,
                 const void* TS_RESTRICT residual, int ld_res,
                 float sq_relu_clamp, int T, int N, int K) {
  const int lane = threadIdx.x & (warpSize - 1);
  const int warp_in_blk = threadIdx.x / warpSize;
  const int warps_per_blk = blockDim.x / warpSize;
  const int row = blockIdx.x * warps_per_blk + warp_in_blk;
  if (row >= N) return;

  const int nblk = K >> 5;
  const uint8_t* w_row = w + static_cast<size_t>(row) * static_cast<size_t>(nblk) * 34u;

  const int sub = lane & 7;
  const int blk_in_warp = lane >> 3;
  const int blk_stride = warpSize >> 3;

  float acc[MAX_T];
#pragma unroll
  for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

  for (int blk = blk_in_warp; blk < nblk; blk += blk_stride) {
    const uint8_t* bp = w_row + static_cast<size_t>(blk) * 34u;
    const float sc = f16_to_f32(*reinterpret_cast<const uint16_t*>(bp));
    float w0, w1, w2, w3;
    q8_load4_i8(bp + 2 + (sub << 2), w0, w1, w2, w3);
    const int k_off = (blk << 5) + (sub << 2);

    if constexpr (MAX_T == 1) {
      const uint2 xv = *reinterpret_cast<const uint2*>(x + k_off);
      const float x0 = dev::from_bf16(xv.x & 0xffffu);
      const float x1 = dev::from_bf16(xv.x >> 16);
      const float x2 = dev::from_bf16(xv.y & 0xffffu);
      const float x3 = dev::from_bf16(xv.y >> 16);
      const float dot = fmaf(x0, w0, fmaf(x1, w1, fmaf(x2, w2, x3 * w3)));
      acc[0] = fmaf(dot, sc, acc[0]);
    } else {
      for (int t = 0; t < T; ++t) {
        const uint2 xv = *reinterpret_cast<const uint2*>(x + static_cast<size_t>(t) * ldx + k_off);
        const float x0 = dev::from_bf16(xv.x & 0xffffu);
        const float x1 = dev::from_bf16(xv.x >> 16);
        const float x2 = dev::from_bf16(xv.y & 0xffffu);
        const float x3 = dev::from_bf16(xv.y >> 16);
        const float dot = fmaf(x0, w0, fmaf(x1, w1, fmaf(x2, w2, x3 * w3)));
        acc[t] = fmaf(dot, sc, acc[t]);
      }
    }
  }

  for (int t = 0; t < T; ++t) {
    float v = q8_warp_sum_dyn(acc[t]);
    if (lane == 0) {
      if (residual) v += dev::load_elem(y_type, residual, static_cast<size_t>(t) * ld_res + row);
      v = apply_sq_relu_clamp(v, sq_relu_clamp);
      dev::store_elem(y_type, y, static_cast<size_t>(t) * ldy + row, v);
    }
  }
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256)
q8_0_dequant_bf16_kernel(const uint8_t* TS_RESTRICT w, uint16_t* TS_RESTRICT dst, int N, int K) {
  const int nblk = K >> 5;
  const size_t total_blk = static_cast<size_t>(N) * static_cast<size_t>(nblk);
  // 8 threads per block (each converts 4 elements -> coalesced 64-bit BF16 stores).
  const size_t tid = static_cast<size_t>(ts_global_x());
  const size_t blk_idx = tid >> 3;
  const int sub = static_cast<int>(tid & 7u);
  if (blk_idx >= total_blk) return;

  const uint8_t* bp = w + blk_idx * 34u;
  const float sc = f16_to_f32(*reinterpret_cast<const uint16_t*>(bp));
  float w0, w1, w2, w3;
  q8_load4_i8(bp + 2 + (sub << 2), w0, w1, w2, w3);

  const uint32_t p0 = pack_bf16x2_rne(w0 * sc, w1 * sc);
  const uint32_t p1 = pack_bf16x2_rne(w2 * sc, w3 * sc);
  *reinterpret_cast<uint2*>(dst + blk_idx * 32u + (sub << 2)) = make_uint2(p0, p1);
}

template <int MAX_T>
TS_GLOBAL void TS_LAUNCH_BOUNDS(256)
q8_0_swiglu_gemv_kernel(const uint8_t* TS_RESTRICT wg, const uint8_t* TS_RESTRICT wu,
                        const uint16_t* TS_RESTRICT x, int ldx,
                        uint16_t* TS_RESTRICT y, int ldy, int T, int N, int K) {
  const int lane = threadIdx.x & (warpSize - 1);
  const int warp_in_blk = threadIdx.x / warpSize;
  const int warps_per_blk = blockDim.x / warpSize;
  const int row = blockIdx.x * warps_per_blk + warp_in_blk;
  if (row >= N) return;

  const int nblk = K >> 5;
  const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(nblk) * 34u;
  const uint8_t* wg_row = wg + row_off;
  const uint8_t* wu_row = wu + row_off;

  const int sub = lane & 7;
  const int blk_in_warp = lane >> 3;
  const int blk_stride = warpSize >> 3;

  float acc_g[MAX_T], acc_u[MAX_T];
#pragma unroll
  for (int t = 0; t < MAX_T; ++t) {
    acc_g[t] = 0.0f;
    acc_u[t] = 0.0f;
  }

  for (int blk = blk_in_warp; blk < nblk; blk += blk_stride) {
    const uint8_t* bpg = wg_row + static_cast<size_t>(blk) * 34u;
    const uint8_t* bpu = wu_row + static_cast<size_t>(blk) * 34u;
    const float scg = f16_to_f32(*reinterpret_cast<const uint16_t*>(bpg));
    const float scu = f16_to_f32(*reinterpret_cast<const uint16_t*>(bpu));
    float g0, g1, g2, g3, u0, u1, u2, u3;
    q8_load4_i8(bpg + 2 + (sub << 2), g0, g1, g2, g3);
    q8_load4_i8(bpu + 2 + (sub << 2), u0, u1, u2, u3);
    const int k_off = (blk << 5) + (sub << 2);

    if constexpr (MAX_T == 1) {
      const uint2 xv = *reinterpret_cast<const uint2*>(x + k_off);
      const float x0 = dev::from_bf16(xv.x & 0xffffu);
      const float x1 = dev::from_bf16(xv.x >> 16);
      const float x2 = dev::from_bf16(xv.y & 0xffffu);
      const float x3 = dev::from_bf16(xv.y >> 16);
      const float dg = fmaf(x0, g0, fmaf(x1, g1, fmaf(x2, g2, x3 * g3)));
      const float du = fmaf(x0, u0, fmaf(x1, u1, fmaf(x2, u2, x3 * u3)));
      acc_g[0] = fmaf(dg, scg, acc_g[0]);
      acc_u[0] = fmaf(du, scu, acc_u[0]);
    } else {
      for (int t = 0; t < T; ++t) {
        const uint2 xv = *reinterpret_cast<const uint2*>(x + static_cast<size_t>(t) * ldx + k_off);
        const float x0 = dev::from_bf16(xv.x & 0xffffu);
        const float x1 = dev::from_bf16(xv.x >> 16);
        const float x2 = dev::from_bf16(xv.y & 0xffffu);
        const float x3 = dev::from_bf16(xv.y >> 16);
        const float dg = fmaf(x0, g0, fmaf(x1, g1, fmaf(x2, g2, x3 * g3)));
        const float du = fmaf(x0, u0, fmaf(x1, u1, fmaf(x2, u2, x3 * u3)));
        acc_g[t] = fmaf(dg, scg, acc_g[t]);
        acc_u[t] = fmaf(du, scu, acc_u[t]);
      }
    }
  }

  for (int t = 0; t < T; ++t) {
    const float vg = q8_warp_sum_dyn(acc_g[t]);
    const float vu = q8_warp_sum_dyn(acc_u[t]);
    if (lane == 0) {
      y[static_cast<size_t>(t) * ldy + row] = static_cast<uint16_t>(dev::to_bf16(dev::silu(vg) * vu));
    }
  }
}

struct ScratchPool {
  std::mutex mu;
  std::unordered_map<int, std::pair<void*, size_t>> bufs;
  Status get(int dev_id, size_t need, void** out) {
    std::lock_guard<std::mutex> lock(mu);
    auto& e = bufs[dev_id];
    if (e.second < need) {
      if (e.first) {
#if defined(TS_DEVICE_HIP)
        (void)hipFree(e.first);
#else
        (void)cudaFree(e.first);
#endif
        e.first = nullptr;
        e.second = 0;
      }
      size_t cap = std::max(need, size_t{64} << 20);
#if defined(TS_DEVICE_HIP)
      if (hipMalloc(&e.first, cap) != hipSuccess)
        return resource_exhausted("q8_0: failed to allocate %zu B dequant scratch", cap);
#else
      if (cudaMalloc(&e.first, cap) != cudaSuccess)
        return resource_exhausted("q8_0: failed to allocate %zu B dequant scratch", cap);
#endif
      e.second = cap;
    }
    *out = e.first;
    return Status::ok();
  }
};

ScratchPool& scratch_pool() {
  static ScratchPool pool;
  return pool;
}

Status launch_split_gemv(backend::Stream& s, const SplitGemvParams& p, bool use_gfx11_b1 = false) {
  const int units = kSplitWarps >> p.ks_shift;
  const int outs = p.glu ? (units >> 1) : units;
  const int grid = (p.n + outs - 1) / outs;
#if defined(TS_DEVICE_HIP)
  if (use_gfx11_b1 && p.nb == 1 && !p.glu) {
    if (q8_gfx11_nt()) {
      return TS_LAUNCH(q8_0_split_gemv_b1_gfx11_kernel<true>, dim3(grid), dim3(kSplitThreads), 0, s, p);
    }
    return TS_LAUNCH(q8_0_split_gemv_b1_gfx11_kernel<false>, dim3(grid), dim3(kSplitThreads), 0, s, p);
  }
#else
  (void)use_gfx11_b1;
#endif
  if (p.nb == 1) {
    return TS_LAUNCH(q8_0_split_gemv_kernel<1>, dim3(grid), dim3(kSplitThreads), 0, s, p);
  } else if (p.nb == 2) {
    return TS_LAUNCH(q8_0_split_gemv_kernel<2>, dim3(grid), dim3(kSplitThreads), 0, s, p);
  } else if (p.nb <= 4) {
    return TS_LAUNCH(q8_0_split_gemv_kernel<4>, dim3(grid), dim3(kSplitThreads), 0, s, p);
  } else {
    return TS_LAUNCH(q8_0_split_gemv_kernel<8>, dim3(grid), dim3(kSplitThreads), 0, s, p);
  }
}

}  // namespace q8_detail

Status q8_0_linear(backend::Stream& s, const LinearArgs& a) {
  if (a.w.k % 32 != 0) return invalid_argument("q8_0_linear: k=%d must be a multiple of 32", a.w.k);
  const int T = a.tokens;
  const int N = a.w.n;
  const int K = a.w.k;
  if (T <= 0 || N <= 0) return Status::ok();
  const int y_is_f32 = (a.y_type == kernels::dense::DType::kF32) ? 1 : 0;
  const bool is_split = (a.w.scales != nullptr);

  if (a.path == LinearPath::kGemv || (a.path == LinearPath::kAuto && T <= 32)) {
    const size_t y_elem = y_is_f32 ? 4u : 2u;
    if (is_split) {
      q8_detail::SplitGemvParams p{};
      p.w_i8 = static_cast<const uint8_t*>(a.w.data);
      p.w_sc = static_cast<const uint16_t*>(a.w.scales);
      p.w_up_i8 = nullptr;
      p.w_up_sc = nullptr;
      p.ldx = a.ldx;
      p.y_type = a.y_type;
      p.ldy = a.ldy;
      p.ld_residual = a.ld_residual;
      p.n = N;
      p.k = K;
      p.glu = 0;
      p.sq_relu_clamp = a.sq_relu_clamp;
#if defined(TS_DEVICE_HIP)
      const bool is_gfx1151_v2 =
          q8_detail::q8_gfx11_gemv_v2() && (std::strncmp(device_arch(s), "gfx1151", 7) == 0);
#else
      const bool is_gfx1151_v2 = false;
#endif
      for (int off = 0; off < T; off += 8) {
        const int cur = std::min(8, T - off);
        const bool use_b1_v2 = is_gfx1151_v2 && (cur == 1);
        p.ks_shift = q8_detail::choose_split_ks_shift(N, K, false, use_b1_v2);
        p.x = a.x + static_cast<size_t>(off) * a.ldx;
        p.nb = cur;
        p.y = static_cast<uint8_t*>(a.y) + static_cast<size_t>(off) * a.ldy * y_elem;
        p.residual = a.residual
                         ? (static_cast<const uint8_t*>(a.residual) + static_cast<size_t>(off) * a.ld_residual * y_elem)
                         : nullptr;
        TS_RETURN_IF_ERROR(q8_detail::launch_split_gemv(s, p, use_b1_v2));
      }
      return Status::ok();
    }

    int dev_id = 0;
#if defined(TS_DEVICE_HIP)
    (void)hipGetDevice(&dev_id);
#else
    (void)cudaGetDevice(&dev_id);
#endif
    const int warp = q8_detail::cached_warp_size(dev_id);
    const int threads = 256;
    const int warps_per_blk = threads / warp;
    const int grid = (N + warps_per_blk - 1) / warps_per_blk;
    for (int off = 0; off < T; off += 8) {
      const int cur = std::min(8, T - off);
      const uint16_t* x_ptr = a.x + static_cast<size_t>(off) * a.ldx;
      void* y_ptr = static_cast<uint8_t*>(a.y) + static_cast<size_t>(off) * a.ldy * y_elem;
      const void* r_ptr = a.residual
                              ? (static_cast<const uint8_t*>(a.residual) + static_cast<size_t>(off) * a.ld_residual * y_elem)
                              : nullptr;
      if (cur == 1) {
        TS_RETURN_IF_ERROR(TS_LAUNCH(q8_detail::q8_0_gemv_kernel<1>, dim3(grid), dim3(threads), 0, s,
                                     static_cast<const uint8_t*>(a.w.data), x_ptr, a.ldx, y_ptr, a.y_type, a.ldy,
                                     r_ptr, a.ld_residual, a.sq_relu_clamp, 1, N, K));
      } else if (cur <= 4) {
        TS_RETURN_IF_ERROR(TS_LAUNCH(q8_detail::q8_0_gemv_kernel<4>, dim3(grid), dim3(threads), 0, s,
                                     static_cast<const uint8_t*>(a.w.data), x_ptr, a.ldx, y_ptr, a.y_type, a.ldy,
                                     r_ptr, a.ld_residual, a.sq_relu_clamp, cur, N, K));
      } else {
        TS_RETURN_IF_ERROR(TS_LAUNCH(q8_detail::q8_0_gemv_kernel<8>, dim3(grid), dim3(threads), 0, s,
                                     static_cast<const uint8_t*>(a.w.data), x_ptr, a.ldx, y_ptr, a.y_type, a.ldy,
                                     r_ptr, a.ld_residual, a.sq_relu_clamp, cur, N, K));
      }
    }
    return Status::ok();
  }

#if defined(TS_DEVICE_HIP)
  if (is_split && K > 0 && T <= q8_detail::q8_gfx11_wmma_max_t() && std::strncmp(device_arch(s), "gfx11", 5) == 0 &&
      a.ldx >= K && (a.ldx % 8 == 0) &&
      (reinterpret_cast<uintptr_t>(a.x) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(a.w.data) % 16 == 0) &&
      a.ldy >= N && (!a.residual || a.ld_residual >= N)) {
    q8_detail::SplitWmmaParams p{};
    p.w_i8 = static_cast<const uint8_t*>(a.w.data);
    p.w_sc = static_cast<const uint16_t*>(a.w.scales);
    p.w_up_i8 = nullptr;
    p.w_up_sc = nullptr;
    p.x = a.x;
    p.ldx = a.ldx;
    p.m = T;
    p.n = N;
    p.k = K;
    p.y = a.y;
    p.ldy = a.ldy;
    p.residual = a.residual;
    p.ld_residual = a.ld_residual;
    p.sq_relu_clamp = a.sq_relu_clamp;
    p.m_first = (T < N) ? 1 : 0;
    return q8_detail::launch_split_wmma_gfx11(s, p, y_is_f32 != 0, false);
  }
#endif

  int dev_id = 0;
#if defined(TS_DEVICE_HIP)
  (void)hipGetDevice(&dev_id);
#else
  (void)cudaGetDevice(&dev_id);
#endif
  const size_t bf16_bytes = static_cast<size_t>(N) * static_cast<size_t>(K) * sizeof(uint16_t);
  void* scratch = nullptr;
  TS_RETURN_IF_ERROR(q8_detail::scratch_pool().get(dev_id, bf16_bytes, &scratch));

  const int threads = 256;
  if (is_split) {
    const size_t total_vec = static_cast<size_t>(N) * static_cast<size_t>(K >> 4);
    const int grid = static_cast<int>((total_vec + threads - 1) / threads);
    TS_RETURN_IF_ERROR(TS_LAUNCH(q8_detail::q8_0_split_dequant_bf16_kernel, dim3(grid), dim3(threads), 0, s,
                                 static_cast<const uint8_t*>(a.w.data), static_cast<const uint16_t*>(a.w.scales),
                                 static_cast<uint16_t*>(scratch), N, K));
  } else {
    const size_t total_threads = static_cast<size_t>(N) * static_cast<size_t>(K >> 5) * 8u;
    const int grid = static_cast<int>((total_threads + threads - 1) / threads);
    TS_RETURN_IF_ERROR(TS_LAUNCH(q8_detail::q8_0_dequant_bf16_kernel, dim3(grid), dim3(threads), 0, s,
                                 static_cast<const uint8_t*>(a.w.data), static_cast<uint16_t*>(scratch), N, K));
  }

  LinearArgs bf = a;
  bf.w.format = MatrixFormat::kBF16;
  bf.w.data = scratch;
  bf.w.scales = nullptr;
  bf.w.num_segments = 0;
  bf.path = LinearPath::kGemm;
  return linear(s, bf);
}

Status q8_0_swiglu(backend::Stream& s, const SwigluArgs& a) {
  if (a.gate.k % 32 != 0) return invalid_argument("q8_0_swiglu: k=%d must be a multiple of 32", a.gate.k);
  const int T = a.tokens;
  const int N = a.gate.n;
  const int K = a.gate.k;
  if (T <= 0 || N <= 0) return Status::ok();
  const bool gate_split = (a.gate.scales != nullptr);
  const bool up_split = (a.up.scales != nullptr);
  if (gate_split != up_split) {
    return invalid_argument("q8_0_swiglu: gate and up must both be split or both packed");
  }
  const bool is_split = gate_split;

  if (a.path == LinearPath::kGemv || (a.path == LinearPath::kAuto && T <= 32)) {
    if (is_split) {
      q8_detail::SplitGemvParams p{};
      p.w_i8 = static_cast<const uint8_t*>(a.gate.data);
      p.w_sc = static_cast<const uint16_t*>(a.gate.scales);
      p.w_up_i8 = static_cast<const uint8_t*>(a.up.data);
      p.w_up_sc = static_cast<const uint16_t*>(a.up.scales);
      p.ldx = a.ldh;
      p.y_type = kernels::dense::DType::kBF16;
      p.ldy = a.ldy;
      p.residual = nullptr;
      p.ld_residual = 0;
      p.n = N;
      p.k = K;
      p.ks_shift = q8_detail::choose_split_ks_shift(N, K, true);
      p.glu = 1;
      p.sq_relu_clamp = 0.0f;
      for (int off = 0; off < T; off += 8) {
        const int cur = std::min(8, T - off);
        p.x = a.h + static_cast<size_t>(off) * a.ldh;
        p.nb = cur;
        p.y = a.y + static_cast<size_t>(off) * a.ldy;
        TS_RETURN_IF_ERROR(q8_detail::launch_split_gemv(s, p));
      }
      return Status::ok();
    }

    int dev_id = 0;
#if defined(TS_DEVICE_HIP)
    (void)hipGetDevice(&dev_id);
#else
    (void)cudaGetDevice(&dev_id);
#endif
    const int warp = q8_detail::cached_warp_size(dev_id);
    const int threads = 256;
    const int warps_per_blk = threads / warp;
    const int grid = (N + warps_per_blk - 1) / warps_per_blk;
    for (int off = 0; off < T; off += 8) {
      const int cur = std::min(8, T - off);
      const uint16_t* x_ptr = a.h + static_cast<size_t>(off) * a.ldh;
      uint16_t* y_ptr = a.y + static_cast<size_t>(off) * a.ldy;
      if (cur == 1) {
        TS_RETURN_IF_ERROR(TS_LAUNCH(q8_detail::q8_0_swiglu_gemv_kernel<1>, dim3(grid), dim3(threads), 0, s,
                                     static_cast<const uint8_t*>(a.gate.data), static_cast<const uint8_t*>(a.up.data),
                                     x_ptr, a.ldh, y_ptr, a.ldy, 1, N, K));
      } else if (cur <= 4) {
        TS_RETURN_IF_ERROR(TS_LAUNCH(q8_detail::q8_0_swiglu_gemv_kernel<4>, dim3(grid), dim3(threads), 0, s,
                                     static_cast<const uint8_t*>(a.gate.data), static_cast<const uint8_t*>(a.up.data),
                                     x_ptr, a.ldh, y_ptr, a.ldy, cur, N, K));
      } else {
        TS_RETURN_IF_ERROR(TS_LAUNCH(q8_detail::q8_0_swiglu_gemv_kernel<8>, dim3(grid), dim3(threads), 0, s,
                                     static_cast<const uint8_t*>(a.gate.data), static_cast<const uint8_t*>(a.up.data),
                                     x_ptr, a.ldh, y_ptr, a.ldy, cur, N, K));
      }
    }
    return Status::ok();
  }

#if defined(TS_DEVICE_HIP)
  if (is_split && K > 0 && a.tokens <= q8_detail::q8_gfx11_wmma_max_t() && std::strncmp(device_arch(s), "gfx11", 5) == 0 &&
      a.ldh >= K && (a.ldh % 8 == 0) &&
      (reinterpret_cast<uintptr_t>(a.h) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(a.gate.data) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(a.up.data) % 16 == 0) &&
      a.ldy >= N) {
    q8_detail::SplitWmmaParams p{};
    p.w_i8 = static_cast<const uint8_t*>(a.gate.data);
    p.w_sc = static_cast<const uint16_t*>(a.gate.scales);
    p.w_up_i8 = static_cast<const uint8_t*>(a.up.data);
    p.w_up_sc = static_cast<const uint16_t*>(a.up.scales);
    p.x = a.h;
    p.ldx = a.ldh;
    p.m = T;
    p.n = N;
    p.k = K;
    p.y = a.y;
    p.ldy = a.ldy;
    p.residual = nullptr;
    p.ld_residual = 0;
    p.sq_relu_clamp = 0.0f;
    p.m_first = (T < N * 2) ? 1 : 0;
    return q8_detail::launch_split_wmma_gfx11(s, p, false, true);
  }
#endif

  int dev_id = 0;
#if defined(TS_DEVICE_HIP)
  (void)hipGetDevice(&dev_id);
#else
  (void)cudaGetDevice(&dev_id);
#endif
  const size_t one_bytes = (static_cast<size_t>(N) * static_cast<size_t>(K) * sizeof(uint16_t) + 255u) & ~size_t(255u);
  void* scratch = nullptr;
  TS_RETURN_IF_ERROR(q8_detail::scratch_pool().get(dev_id, one_bytes * 2u, &scratch));
  auto* wg_bf16 = static_cast<uint16_t*>(scratch);
  auto* wu_bf16 = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(scratch) + one_bytes);

  const int threads = 256;
  if (is_split) {
    const size_t total_vec = static_cast<size_t>(N) * static_cast<size_t>(K >> 4);
    const int grid = static_cast<int>((total_vec + threads - 1) / threads);
    TS_RETURN_IF_ERROR(TS_LAUNCH(q8_detail::q8_0_split_dequant_bf16_kernel, dim3(grid), dim3(threads), 0, s,
                                 static_cast<const uint8_t*>(a.gate.data), static_cast<const uint16_t*>(a.gate.scales),
                                 wg_bf16, N, K));
    TS_RETURN_IF_ERROR(TS_LAUNCH(q8_detail::q8_0_split_dequant_bf16_kernel, dim3(grid), dim3(threads), 0, s,
                                 static_cast<const uint8_t*>(a.up.data), static_cast<const uint16_t*>(a.up.scales),
                                 wu_bf16, N, K));
  } else {
    const size_t total_threads = static_cast<size_t>(N) * static_cast<size_t>(K >> 5) * 8u;
    const int grid = static_cast<int>((total_threads + threads - 1) / threads);
    TS_RETURN_IF_ERROR(TS_LAUNCH(q8_detail::q8_0_dequant_bf16_kernel, dim3(grid), dim3(threads), 0, s,
                                 static_cast<const uint8_t*>(a.gate.data), wg_bf16, N, K));
    TS_RETURN_IF_ERROR(TS_LAUNCH(q8_detail::q8_0_dequant_bf16_kernel, dim3(grid), dim3(threads), 0, s,
                                 static_cast<const uint8_t*>(a.up.data), wu_bf16, N, K));
  }

  SwigluArgs bf = a;
  bf.gate.format = MatrixFormat::kBF16;
  bf.gate.data = wg_bf16;
  bf.gate.scales = nullptr;
  bf.gate.num_segments = 0;
  bf.up.format = MatrixFormat::kBF16;
  bf.up.data = wu_bf16;
  bf.up.scales = nullptr;
  bf.up.num_segments = 0;
  bf.path = LinearPath::kGemm;
  return swiglu(s, bf);
}

}  // namespace blocks
}  // namespace ts
