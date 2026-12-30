// Apple Metal Q8_0 (block-32 INT8: split [N,K]+[N,K/32] FP16 scales or packed 34B/block) dense linear kernels.
#include "blocks/q8_0.h"

#include <algorithm>
#include <cstdint>
#include <mutex>

#include "backend/metal/metal_backend.h"
#include "blocks/gemm_bf16.h"

namespace ts {
namespace blocks {
namespace {

namespace mtl = backend::metal;

constexpr const char* kQ8Lib = "q8_0_v1";

constexpr const char* kQ8Msl = R"msl(
#include <metal_stdlib>
using namespace metal;

inline float bf16_to_f32(uint16_t u) {
  return as_type<float>(uint32_t(u) << 16);
}

inline float4 bf16x4_to_f32x4(ushort4 u) {
  return as_type<float4>(uint4(u) << 16);
}

inline float4 bf16x4_to_f32x4_u2(uint2 v) {
  return as_type<float4>(uint4(v.x << 16, v.x & 0xffff0000u, v.y << 16, v.y & 0xffff0000u));
}

inline half4 bf16x4_to_h4(uint2 v) {
  return half4(as_type<float4>(uint4(v.x << 16, v.x & 0xffff0000u, v.y << 16, v.y & 0xffff0000u)));
}

inline half4 q8x4_to_h4_fast(uint32_t q, half sc) {
  return half4(as_type<char4>(q)) * sc;
}

inline uint16_t f32_to_bf16(float f) {
  uint32_t u = as_type<uint32_t>(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x0040u);
  uint32_t r = 0x7fffu + ((u >> 16) & 1u);
  return uint16_t((u + r) >> 16);
}

inline float apply_sq_relu_clamp(float val, float clamp) {
  if (clamp > 0.0f) {
    const float v = val > 0.0f ? (clamp * tanh(val / clamp)) : 0.0f;
    return v * v;
  }
  return val;
}

struct Q8GemvParams {
  int T, N, K, ldx, ldy, ld_res, y_is_f32, has_res;
  float sq_relu_clamp;
};

kernel void q8_0_gemv(
    device const uchar* w          [[buffer(0)]],
    device const uint16_t* x       [[buffer(1)]],
    device uchar* y                [[buffer(2)]],
    device const uchar* residual   [[buffer(3)]],
    constant Q8GemvParams& p       [[buffer(4)]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint tgid                      [[threadgroup_position_in_grid]]) {
  const uint lane = tid & 31u;
  const uint warp = tid >> 5;
  const int row = int(tgid * 8u + warp);
  if (row >= p.N) return;

  const int nblk = p.K >> 5;
  device const uchar* w_row = w + ulong(row) * ulong(nblk) * 34ul;

  for (int t = 0; t < p.T; ++t) {
    float acc = 0.0f;
    for (int blk = int(lane); blk < nblk; blk += 32) {
      device const uchar* bp = w_row + ulong(blk) * 34ul;
      const uint16_t sh = uint16_t(bp[0]) | (uint16_t(bp[1]) << 8);
      const float sc = float(as_type<half>(sh));
      device const char* qs = reinterpret_cast<device const char*>(bp + 2);
      const int k0 = blk << 5;
      float dot = 0.0f;
      for (int j = 0; j < 32; ++j) {
        dot = fma(bf16_to_f32(x[ulong(t) * ulong(p.ldx) + ulong(k0 + j)]), float(qs[j]), dot);
      }
      acc = fma(dot, sc, acc);
    }
    float v = simd_sum(acc);
    if (lane == 0u) {
      if (p.has_res != 0) {
        if (p.y_is_f32 != 0) {
          v += reinterpret_cast<device const float*>(residual)[ulong(t) * ulong(p.ld_res) + ulong(row)];
        } else {
          v += bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[ulong(t) * ulong(p.ld_res) + ulong(row)]);
        }
      }
      v = apply_sq_relu_clamp(v, p.sq_relu_clamp);
      if (p.y_is_f32 != 0) {
        reinterpret_cast<device float*>(y)[ulong(t) * ulong(p.ldy) + ulong(row)] = v;
      } else {
        reinterpret_cast<device uint16_t*>(y)[ulong(t) * ulong(p.ldy) + ulong(row)] = f32_to_bf16(v);
      }
    }
  }
}

struct Q8DequantParams {
  int N, K;
};

kernel void q8_0_dequant_bf16(
    device const uchar* w          [[buffer(0)]],
    device uint16_t* dst           [[buffer(1)]],
    constant Q8DequantParams& p    [[buffer(2)]],
    uint gid                       [[thread_position_in_grid]]) {
  const uint nblk = uint(p.K >> 5);
  const uint total = uint(p.N) * nblk;
  if (gid >= total) return;
  device const uchar* bp = w + ulong(gid) * 34ul;
  const uint16_t sh = uint16_t(bp[0]) | (uint16_t(bp[1]) << 8);
  const float sc = float(as_type<half>(sh));
  device const char* qs = reinterpret_cast<device const char*>(bp + 2);
  device uint16_t* out = dst + ulong(gid) * 32ul;
  for (int j = 0; j < 32; ++j) {
    out[j] = f32_to_bf16(float(qs[j]) * sc);
  }
}

struct Q8SwigluParams {
  int T, N, K, ldx, ldy;
};

kernel void q8_0_swiglu_gemv(
    device const uchar* wg         [[buffer(0)]],
    device const uchar* wu         [[buffer(1)]],
    device const uint16_t* x       [[buffer(2)]],
    device uint16_t* y             [[buffer(3)]],
    constant Q8SwigluParams& p     [[buffer(4)]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint tgid                      [[threadgroup_position_in_grid]]) {
  const uint lane = tid & 31u;
  const uint warp = tid >> 5;
  const int row = int(tgid * 8u + warp);
  if (row >= p.N) return;
  const int nblk = p.K >> 5;
  const ulong row_off = ulong(row) * ulong(nblk) * 34ul;
  device const uchar* wg_row = wg + row_off;
  device const uchar* wu_row = wu + row_off;
  for (int t = 0; t < p.T; ++t) {
    float ag = 0.0f, au = 0.0f;
    for (int blk = int(lane); blk < nblk; blk += 32) {
      device const uchar* bpg = wg_row + ulong(blk) * 34ul;
      device const uchar* bpu = wu_row + ulong(blk) * 34ul;
      const float scg = float(as_type<half>(uint16_t(uint16_t(bpg[0]) | (uint16_t(bpg[1]) << 8))));
      const float scu = float(as_type<half>(uint16_t(uint16_t(bpu[0]) | (uint16_t(bpu[1]) << 8))));
      device const char* qsg = reinterpret_cast<device const char*>(bpg + 2);
      device const char* qsu = reinterpret_cast<device const char*>(bpu + 2);
      const int k0 = blk << 5;
      float dg = 0.0f, du = 0.0f;
      for (int j = 0; j < 32; ++j) {
        const float xv = bf16_to_f32(x[ulong(t) * ulong(p.ldx) + ulong(k0 + j)]);
        dg = fma(xv, float(qsg[j]), dg);
        du = fma(xv, float(qsu[j]), du);
      }
      ag = fma(dg, scg, ag);
      au = fma(du, scu, au);
    }
    const float vg = simd_sum(ag);
    const float vu = simd_sum(au);
    if (lane == 0u) {
      const float silu = vg / (1.0f + exp(-vg));
      y[ulong(t) * ulong(p.ldy) + ulong(row)] = f32_to_bf16(silu * vu);
    }
  }
}

template <int kTok>
inline void q8_0_split_gemv_impl(
    device const char* w,
    device const half* w_sc,
    device const uint16_t* x,
    device uchar* y,
    device const uchar* residual,
    constant Q8GemvParams& p,
    uint tid,
    uint tgid) {
  const uint lane = tid & 31u;
  const uint warp = tid >> 5;
  const int row = int(tgid * 4u + warp);
  if (row >= p.N) return;

  const int nvec = p.K >> 4;
  const int nblk = p.K >> 5;
  device const uint4* w_row = reinterpret_cast<device const uint4*>(w + ulong(row) * ulong(p.K));
  device const half* sc_row = w_sc + ulong(row) * ulong(nblk);

  constexpr int kChunk = (kTok > 0) ? kTok : 4;
  for (int t0 = 0; t0 < p.T; t0 += kChunk) {
    const int tn = (kTok > 0) ? kTok : min(4, p.T - t0);
    float acc[kChunk];
    #pragma unroll
    for (int ti = 0; ti < kChunk; ++ti) acc[ti] = 0.0f;

    for (int v = int(lane); v < nvec; v += 32) {
      const float sc = float(sc_row[v >> 1]);
      const uint4 wv = w_row[v];
      const float4 q0 = float4(as_type<char4>(wv.x));
      const float4 q1 = float4(as_type<char4>(wv.y));
      const float4 q2 = float4(as_type<char4>(wv.z));
      const float4 q3 = float4(as_type<char4>(wv.w));
      const ulong k_off = ulong(v << 4);
      #pragma unroll
      for (int ti = 0; ti < kChunk; ++ti) {
        if (kTok == 0 && ti >= tn) break;
        device const ushort4* xv = reinterpret_cast<device const ushort4*>(x + ulong(t0 + ti) * ulong(p.ldx) + k_off);
        const float d = (dot(bf16x4_to_f32x4(xv[0]), q0) + dot(bf16x4_to_f32x4(xv[1]), q1))
                      + (dot(bf16x4_to_f32x4(xv[2]), q2) + dot(bf16x4_to_f32x4(xv[3]), q3));
        acc[ti] = fma(d, sc, acc[ti]);
      }
    }

    #pragma unroll
    for (int ti = 0; ti < kChunk; ++ti) {
      if (kTok == 0 && ti >= tn) break;
      float val = simd_sum(acc[ti]);
      if (lane == 0u) {
        const int t = t0 + ti;
        if (p.has_res != 0) {
          if (p.y_is_f32 != 0) {
            val += reinterpret_cast<device const float*>(residual)[ulong(t) * ulong(p.ld_res) + ulong(row)];
          } else {
            val += bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[ulong(t) * ulong(p.ld_res) + ulong(row)]);
          }
        }
        val = apply_sq_relu_clamp(val, p.sq_relu_clamp);
        if (p.y_is_f32 != 0) {
          reinterpret_cast<device float*>(y)[ulong(t) * ulong(p.ldy) + ulong(row)] = val;
        } else {
          reinterpret_cast<device uint16_t*>(y)[ulong(t) * ulong(p.ldy) + ulong(row)] = f32_to_bf16(val);
        }
      }
    }
    if (kTok > 0) break;
  }
}

#define DEF_Q8_SPLIT_GEMV(NAME, TOK)                                    \
  kernel void NAME(                                                     \
      device const char* w           [[buffer(0)]],                     \
      device const half* w_sc        [[buffer(1)]],                     \
      device const uint16_t* x       [[buffer(2)]],                     \
      device uchar* y                [[buffer(3)]],                     \
      device const uchar* residual   [[buffer(4)]],                     \
      constant Q8GemvParams& p       [[buffer(5)]],                     \
      uint tid                       [[thread_index_in_threadgroup]],   \
      uint tgid                      [[threadgroup_position_in_grid]]) {\
    q8_0_split_gemv_impl<TOK>(w, w_sc, x, y, residual, p, tid, tgid);   \
  }
DEF_Q8_SPLIT_GEMV(q8_0_split_gemv_t1, 1)
DEF_Q8_SPLIT_GEMV(q8_0_split_gemv_t2, 2)
DEF_Q8_SPLIT_GEMV(q8_0_split_gemv_t3, 3)
DEF_Q8_SPLIT_GEMV(q8_0_split_gemv_t4, 4)
DEF_Q8_SPLIT_GEMV(q8_0_split_gemv, 0)
#undef DEF_Q8_SPLIT_GEMV

template <int kTok>
inline void q8_0_split_gemv_2r_impl(
    device const char* w,
    device const half* w_sc,
    device const uint16_t* x,
    device uchar* y,
    device const uchar* residual,
    constant Q8GemvParams& p,
    uint tid,
    uint tgid) {
  const uint lane = tid & 31u;
  const uint warp = tid >> 5;
  const int row0 = int(tgid * 8u + warp * 2u);
  const int row1 = row0 + 1;
  if (row0 >= p.N) return;

  const int nblk = p.K >> 5;
  device const char* wr0 = w + ulong(row0) * ulong(p.K);
  device const char* wr1 = w + ulong(row1) * ulong(p.K);
  device const half* sr0 = w_sc + ulong(row0) * ulong(nblk);
  device const half* sr1 = w_sc + ulong(row1) * ulong(nblk);

  float a0[kTok], a1[kTok];
  #pragma unroll
  for (int t = 0; t < kTok; ++t) {
    a0[t] = 0.0f;
    a1[t] = 0.0f;
  }

  for (int k = int(lane * 16u); k < p.K; k += 512) {
    const float sc0 = float(sr0[k >> 5]);
    const float sc1 = float(sr1[k >> 5]);
    const uint4 q0 = *reinterpret_cast<device const uint4*>(wr0 + k);
    const uint4 q1 = *reinterpret_cast<device const uint4*>(wr1 + k);
    #pragma unroll
    for (int t = 0; t < kTok; ++t) {
      device const uint4* xp = reinterpret_cast<device const uint4*>(x + ulong(t) * ulong(p.ldx) + ulong(k));
      const uint4 xv0 = xp[0];
      const uint4 xv1 = xp[1];
      const float4 x0 = bf16x4_to_f32x4_u2(uint2(xv0.x, xv0.y));
      const float4 x1 = bf16x4_to_f32x4_u2(uint2(xv0.z, xv0.w));
      const float4 x2 = bf16x4_to_f32x4_u2(uint2(xv1.x, xv1.y));
      const float4 x3 = bf16x4_to_f32x4_u2(uint2(xv1.z, xv1.w));
      a0[t] += (dot(float4(as_type<char4>(q0.x)), x0) + dot(float4(as_type<char4>(q0.y)), x1)
              + dot(float4(as_type<char4>(q0.z)), x2) + dot(float4(as_type<char4>(q0.w)), x3)) * sc0;
      a1[t] += (dot(float4(as_type<char4>(q1.x)), x0) + dot(float4(as_type<char4>(q1.y)), x1)
              + dot(float4(as_type<char4>(q1.z)), x2) + dot(float4(as_type<char4>(q1.w)), x3)) * sc1;
    }
  }

  #pragma unroll
  for (int ti = 0; ti < kTok; ++ti) {
    float v0 = simd_sum(a0[ti]);
    float v1 = simd_sum(a1[ti]);
    if (lane == 0u) {
      if (p.has_res != 0) {
        if (p.y_is_f32 != 0) {
          v0 += reinterpret_cast<device const float*>(residual)[ulong(ti) * ulong(p.ld_res) + ulong(row0)];
          v1 += reinterpret_cast<device const float*>(residual)[ulong(ti) * ulong(p.ld_res) + ulong(row1)];
        } else {
          v0 += bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[ulong(ti) * ulong(p.ld_res) + ulong(row0)]);
          v1 += bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[ulong(ti) * ulong(p.ld_res) + ulong(row1)]);
        }
      }
      v0 = apply_sq_relu_clamp(v0, p.sq_relu_clamp);
      v1 = apply_sq_relu_clamp(v1, p.sq_relu_clamp);
      if (p.y_is_f32 != 0) {
        reinterpret_cast<device float*>(y)[ulong(ti) * ulong(p.ldy) + ulong(row0)] = v0;
        reinterpret_cast<device float*>(y)[ulong(ti) * ulong(p.ldy) + ulong(row1)] = v1;
      } else {
        reinterpret_cast<device uint16_t*>(y)[ulong(ti) * ulong(p.ldy) + ulong(row0)] = f32_to_bf16(v0);
        reinterpret_cast<device uint16_t*>(y)[ulong(ti) * ulong(p.ldy) + ulong(row1)] = f32_to_bf16(v1);
      }
    }
  }
}

#define DEF_Q8_SPLIT_GEMV_2R(NAME, TOK)                                    \
  kernel void NAME(                                                        \
      device const char* w           [[buffer(0)]],                        \
      device const half* w_sc        [[buffer(1)]],                        \
      device const uint16_t* x       [[buffer(2)]],                        \
      device uchar* y                [[buffer(3)]],                        \
      device const uchar* residual   [[buffer(4)]],                        \
      constant Q8GemvParams& p       [[buffer(5)]],                        \
      uint tid                       [[thread_index_in_threadgroup]],      \
      uint tgid                      [[threadgroup_position_in_grid]]) {   \
    q8_0_split_gemv_2r_impl<TOK>(w, w_sc, x, y, residual, p, tid, tgid);   \
  }
DEF_Q8_SPLIT_GEMV_2R(q8_0_split_gemv_2r_t1, 1)
DEF_Q8_SPLIT_GEMV_2R(q8_0_split_gemv_2r_t2, 2)
#undef DEF_Q8_SPLIT_GEMV_2R

// High-occupancy 2-row/warp T=3..4 split Q8_0 GEMV (4 rows/TG, tg=64, hoisted half4*sc dequant, strict FP32 acc).
template <int kTok>
inline void q8_0_split_gemv_2r_h4_impl(
    device const char* w,
    device const half* w_sc,
    device const uint16_t* x,
    device uchar* y,
    device const uchar* residual,
    constant Q8GemvParams& p,
    uint tid,
    uint tgid) {
  const uint lane = tid & 31u;
  const uint warp = tid >> 5;
  const int row0 = int(tgid * 4u + warp * 2u);
  const int row1 = row0 + 1;
  if (row0 >= p.N) return;

  const int nblk = p.K >> 5;
  device const char* wr0 = w + ulong(row0) * ulong(p.K);
  device const char* wr1 = w + ulong(row1) * ulong(p.K);
  device const half* sr0 = w_sc + ulong(row0) * ulong(nblk);
  device const half* sr1 = w_sc + ulong(row1) * ulong(nblk);

  float a0[kTok], a1[kTok];
  #pragma unroll
  for (int t = 0; t < kTok; ++t) {
    a0[t] = 0.0f;
    a1[t] = 0.0f;
  }

  for (int k = int(lane * 16u); k < p.K; k += 512) {
    const half sc0 = sr0[k >> 5];
    const half sc1 = sr1[k >> 5];
    const uint4 q0 = *reinterpret_cast<device const uint4*>(wr0 + k);
    const uint4 q1 = *reinterpret_cast<device const uint4*>(wr1 + k);
    const half4 h00 = q8x4_to_h4_fast(q0.x, sc0);
    const half4 h01 = q8x4_to_h4_fast(q0.y, sc0);
    const half4 h02 = q8x4_to_h4_fast(q0.z, sc0);
    const half4 h03 = q8x4_to_h4_fast(q0.w, sc0);
    const half4 h10 = q8x4_to_h4_fast(q1.x, sc1);
    const half4 h11 = q8x4_to_h4_fast(q1.y, sc1);
    const half4 h12 = q8x4_to_h4_fast(q1.z, sc1);
    const half4 h13 = q8x4_to_h4_fast(q1.w, sc1);
    #pragma unroll
    for (int t = 0; t < kTok; ++t) {
      device const uint4* xp = reinterpret_cast<device const uint4*>(x + ulong(t) * ulong(p.ldx) + ulong(k));
      const uint4 xv0 = xp[0];
      const uint4 xv1 = xp[1];
      const float4 x0 = bf16x4_to_f32x4_u2(uint2(xv0.x, xv0.y));
      const float4 x1 = bf16x4_to_f32x4_u2(uint2(xv0.z, xv0.w));
      const float4 x2 = bf16x4_to_f32x4_u2(uint2(xv1.x, xv1.y));
      const float4 x3 = bf16x4_to_f32x4_u2(uint2(xv1.z, xv1.w));
      a0[t] += dot(float4(h00), x0) + dot(float4(h01), x1)
             + dot(float4(h02), x2) + dot(float4(h03), x3);
      a1[t] += dot(float4(h10), x0) + dot(float4(h11), x1)
             + dot(float4(h12), x2) + dot(float4(h13), x3);
    }
  }

  #pragma unroll
  for (int ti = 0; ti < kTok; ++ti) {
    float v0 = simd_sum(a0[ti]);
    float v1 = simd_sum(a1[ti]);
    if (lane == 0u) {
      if (p.has_res != 0) {
        if (p.y_is_f32 != 0) {
          v0 += reinterpret_cast<device const float*>(residual)[ulong(ti) * ulong(p.ld_res) + ulong(row0)];
          v1 += reinterpret_cast<device const float*>(residual)[ulong(ti) * ulong(p.ld_res) + ulong(row1)];
        } else {
          v0 += bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[ulong(ti) * ulong(p.ld_res) + ulong(row0)]);
          v1 += bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[ulong(ti) * ulong(p.ld_res) + ulong(row1)]);
        }
      }
      v0 = apply_sq_relu_clamp(v0, p.sq_relu_clamp);
      v1 = apply_sq_relu_clamp(v1, p.sq_relu_clamp);
      if (p.y_is_f32 != 0) {
        reinterpret_cast<device float*>(y)[ulong(ti) * ulong(p.ldy) + ulong(row0)] = v0;
        reinterpret_cast<device float*>(y)[ulong(ti) * ulong(p.ldy) + ulong(row1)] = v1;
      } else {
        reinterpret_cast<device uint16_t*>(y)[ulong(ti) * ulong(p.ldy) + ulong(row0)] = f32_to_bf16(v0);
        reinterpret_cast<device uint16_t*>(y)[ulong(ti) * ulong(p.ldy) + ulong(row1)] = f32_to_bf16(v1);
      }
    }
  }
}

#define DEF_Q8_SPLIT_GEMV_2R_H4(NAME, TOK)                                    \
  kernel void NAME(                                                           \
      device const char* w           [[buffer(0)]],                           \
      device const half* w_sc        [[buffer(1)]],                           \
      device const uint16_t* x       [[buffer(2)]],                           \
      device uchar* y                [[buffer(3)]],                           \
      device const uchar* residual   [[buffer(4)]],                           \
      constant Q8GemvParams& p       [[buffer(5)]],                           \
      uint tid                       [[thread_index_in_threadgroup]],         \
      uint tgid                      [[threadgroup_position_in_grid]]) {      \
    q8_0_split_gemv_2r_h4_impl<TOK>(w, w_sc, x, y, residual, p, tid, tgid);   \
  }
DEF_Q8_SPLIT_GEMV_2R_H4(q8_0_split_gemv_2r_t3, 3)
DEF_Q8_SPLIT_GEMV_2R_H4(q8_0_split_gemv_2r_t4, 4)
#undef DEF_Q8_SPLIT_GEMV_2R_H4

// High-occupancy 1-row/warp T=1 split Q8_0 GEMV (4 rows/TG, tg=128, 2x K-unrolled uint4 loads) for N <= 2048.
kernel void q8_0_split_gemv_1r_t1(
    device const char* w           [[buffer(0)]],
    device const half* w_sc        [[buffer(1)]],
    device const uint16_t* x       [[buffer(2)]],
    device uchar* y                [[buffer(3)]],
    device const uchar* residual   [[buffer(4)]],
    constant Q8GemvParams& p       [[buffer(5)]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint tgid                      [[threadgroup_position_in_grid]]) {
  const uint lane = tid & 31u;
  const uint warp = tid >> 5;
  const int row = int(tgid * 4u + warp);
  if (row >= p.N) return;

  const int nblk = p.K >> 5;
  device const char* wr = w + ulong(row) * ulong(p.K);
  device const half* sr = w_sc + ulong(row) * ulong(nblk);

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  int k = int(lane * 16u);
  for (; k + 512 < p.K; k += 1024) {
    const float sc0 = float(sr[k >> 5]);
    const float sc1 = float(sr[(k + 512) >> 5]);
    const uint4 q0 = *reinterpret_cast<device const uint4*>(wr + k);
    const uint4 q1 = *reinterpret_cast<device const uint4*>(wr + k + 512);
    {
      device const uint4* xp = reinterpret_cast<device const uint4*>(x + ulong(k));
      const uint4 xv0 = xp[0];
      const uint4 xv1 = xp[1];
      const float4 x0 = bf16x4_to_f32x4_u2(uint2(xv0.x, xv0.y));
      const float4 x1 = bf16x4_to_f32x4_u2(uint2(xv0.z, xv0.w));
      const float4 x2 = bf16x4_to_f32x4_u2(uint2(xv1.x, xv1.y));
      const float4 x3 = bf16x4_to_f32x4_u2(uint2(xv1.z, xv1.w));
      acc0 = fma(dot(float4(as_type<char4>(q0.x)), x0) + dot(float4(as_type<char4>(q0.y)), x1)
               + dot(float4(as_type<char4>(q0.z)), x2) + dot(float4(as_type<char4>(q0.w)), x3), sc0, acc0);
    }
    {
      device const uint4* xp = reinterpret_cast<device const uint4*>(x + ulong(k + 512));
      const uint4 xv0 = xp[0];
      const uint4 xv1 = xp[1];
      const float4 x0 = bf16x4_to_f32x4_u2(uint2(xv0.x, xv0.y));
      const float4 x1 = bf16x4_to_f32x4_u2(uint2(xv0.z, xv0.w));
      const float4 x2 = bf16x4_to_f32x4_u2(uint2(xv1.x, xv1.y));
      const float4 x3 = bf16x4_to_f32x4_u2(uint2(xv1.z, xv1.w));
      acc1 = fma(dot(float4(as_type<char4>(q1.x)), x0) + dot(float4(as_type<char4>(q1.y)), x1)
               + dot(float4(as_type<char4>(q1.z)), x2) + dot(float4(as_type<char4>(q1.w)), x3), sc1, acc1);
    }
  }
  if (k < p.K) {
    const float sc = float(sr[k >> 5]);
    const uint4 q = *reinterpret_cast<device const uint4*>(wr + k);
    device const uint4* xp = reinterpret_cast<device const uint4*>(x + ulong(k));
    const uint4 xv0 = xp[0];
    const uint4 xv1 = xp[1];
    const float4 x0 = bf16x4_to_f32x4_u2(uint2(xv0.x, xv0.y));
    const float4 x1 = bf16x4_to_f32x4_u2(uint2(xv0.z, xv0.w));
    const float4 x2 = bf16x4_to_f32x4_u2(uint2(xv1.x, xv1.y));
    const float4 x3 = bf16x4_to_f32x4_u2(uint2(xv1.z, xv1.w));
    acc0 = fma(dot(float4(as_type<char4>(q.x)), x0) + dot(float4(as_type<char4>(q.y)), x1)
             + dot(float4(as_type<char4>(q.z)), x2) + dot(float4(as_type<char4>(q.w)), x3), sc, acc0);
  }

  float val = simd_sum(acc0 + acc1);
  if (lane == 0u) {
    if (p.has_res != 0) {
      if (p.y_is_f32 != 0) {
        val += reinterpret_cast<device const float*>(residual)[ulong(row)];
      } else {
        val += bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[ulong(row)]);
      }
    }
    val = apply_sq_relu_clamp(val, p.sq_relu_clamp);
    if (p.y_is_f32 != 0) {
      reinterpret_cast<device float*>(y)[ulong(row)] = val;
    } else {
      reinterpret_cast<device uint16_t*>(y)[ulong(row)] = f32_to_bf16(val);
    }
  }
}

template <int kTok, int kWarps>
inline void q8_0_split_gemv_ksplit_impl(
    device const char* w,
    device const half* w_sc,
    device const uint16_t* x,
    device uchar* y,
    device const uchar* residual,
    constant Q8GemvParams& p,
    uint tid,
    uint tgid,
    threadgroup float (*part)[kWarps]) {
  const int row = int(tgid);
  if (row >= p.N) return;

  const uint lane = tid & 31u;
  const uint warp = tid >> 5;
  const int nblk = p.K >> 5;
  device const char* w_row = w + ulong(row) * ulong(p.K);
  device const half* sc_row = w_sc + ulong(row) * ulong(nblk);

  float acc[kTok];
  #pragma unroll
  for (int ti = 0; ti < kTok; ++ti) acc[ti] = 0.0f;

  constexpr int kStride = kWarps * 32 * 16;
  for (int k = int(tid * 16u); k < p.K; k += kStride) {
    const float sc = float(sc_row[k >> 5]);
    const uint4 q = *reinterpret_cast<device const uint4*>(w_row + k);
    #pragma unroll
    for (int ti = 0; ti < kTok; ++ti) {
      device const uint4* xp = reinterpret_cast<device const uint4*>(x + ulong(ti) * ulong(p.ldx) + ulong(k));
      const uint4 xv0 = xp[0];
      const uint4 xv1 = xp[1];
      const float4 x0 = bf16x4_to_f32x4_u2(uint2(xv0.x, xv0.y));
      const float4 x1 = bf16x4_to_f32x4_u2(uint2(xv0.z, xv0.w));
      const float4 x2 = bf16x4_to_f32x4_u2(uint2(xv1.x, xv1.y));
      const float4 x3 = bf16x4_to_f32x4_u2(uint2(xv1.z, xv1.w));
      acc[ti] += (dot(float4(as_type<char4>(q.x)), x0) + dot(float4(as_type<char4>(q.y)), x1)
                + dot(float4(as_type<char4>(q.z)), x2) + dot(float4(as_type<char4>(q.w)), x3)) * sc;
    }
  }

  #pragma unroll
  for (int ti = 0; ti < kTok; ++ti) {
    const float wsum = simd_sum(acc[ti]);
    if (lane == 0u) {
      part[ti][warp] = wsum;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < uint(kTok)) {
    const int ti = int(tid);
    float val = (part[ti][0] + part[ti][1]) + (part[ti][2] + part[ti][3]);
    if (kWarps == 8) {
      val += (part[ti][4] + part[ti][5]) + (part[ti][6] + part[ti][7]);
    }
    if (p.has_res != 0) {
      if (p.y_is_f32 != 0) {
        val += reinterpret_cast<device const float*>(residual)[ulong(ti) * ulong(p.ld_res) + ulong(row)];
      } else {
        val += bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[ulong(ti) * ulong(p.ld_res) + ulong(row)]);
      }
    }
    val = apply_sq_relu_clamp(val, p.sq_relu_clamp);
    if (p.y_is_f32 != 0) {
      reinterpret_cast<device float*>(y)[ulong(ti) * ulong(p.ldy) + ulong(row)] = val;
    } else {
      reinterpret_cast<device uint16_t*>(y)[ulong(ti) * ulong(p.ldy) + ulong(row)] = f32_to_bf16(val);
    }
  }
}

#define DEF_Q8_SPLIT_GEMV_KSPLIT(NAME, TOK, WARPS)                             \
  kernel void NAME(                                                            \
      device const char* w           [[buffer(0)]],                            \
      device const half* w_sc        [[buffer(1)]],                            \
      device const uint16_t* x       [[buffer(2)]],                            \
      device uchar* y                [[buffer(3)]],                            \
      device const uchar* residual   [[buffer(4)]],                            \
      constant Q8GemvParams& p       [[buffer(5)]],                            \
      uint tid                       [[thread_index_in_threadgroup]],          \
      uint tgid                      [[threadgroup_position_in_grid]]) {       \
    threadgroup float part[TOK][WARPS];                                        \
    q8_0_split_gemv_ksplit_impl<TOK, WARPS>(w, w_sc, x, y, residual, p, tid, tgid, part); \
  }
DEF_Q8_SPLIT_GEMV_KSPLIT(q8_0_split_gemv_ksplit_t1, 1, 4)
DEF_Q8_SPLIT_GEMV_KSPLIT(q8_0_split_gemv_ksplit_t2, 2, 4)
DEF_Q8_SPLIT_GEMV_KSPLIT(q8_0_split_gemv_ksplit_t3, 3, 4)
DEF_Q8_SPLIT_GEMV_KSPLIT(q8_0_split_gemv_ksplit_t4, 4, 4)
DEF_Q8_SPLIT_GEMV_KSPLIT(q8_0_split_gemv_ksplit256_t1, 1, 8)
DEF_Q8_SPLIT_GEMV_KSPLIT(q8_0_split_gemv_ksplit256_t2, 2, 8)
DEF_Q8_SPLIT_GEMV_KSPLIT(q8_0_split_gemv_ksplit256_t3, 3, 8)
DEF_Q8_SPLIT_GEMV_KSPLIT(q8_0_split_gemv_ksplit256_t4, 4, 8)
#undef DEF_Q8_SPLIT_GEMV_KSPLIT

// High-occupancy 2-row/TG K-split T=1 split Q8_0 GEMV (tg=256, 8 warps/TG, 2x x reuse + 2x weight MLP).
kernel void q8_0_split_gemv_ksplit256_2r_t1(
    device const char* w           [[buffer(0)]],
    device const half* w_sc        [[buffer(1)]],
    device const uint16_t* x       [[buffer(2)]],
    device uchar* y                [[buffer(3)]],
    device const uchar* residual   [[buffer(4)]],
    constant Q8GemvParams& p       [[buffer(5)]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint tgid                      [[threadgroup_position_in_grid]]) {
  threadgroup float part[2][8];
  const int row0 = int(tgid * 2u);
  const int row1 = row0 + 1;
  if (row0 >= p.N) return;

  const uint lane = tid & 31u;
  const uint warp = tid >> 5;
  const int nblk = p.K >> 5;
  device const char* wr0 = w + ulong(row0) * ulong(p.K);
  device const char* wr1 = w + ulong(row1) * ulong(p.K);
  device const half* sr0 = w_sc + ulong(row0) * ulong(nblk);
  device const half* sr1 = w_sc + ulong(row1) * ulong(nblk);

  float a0 = 0.0f;
  float a1 = 0.0f;
  for (int k = int(tid * 16u); k < p.K; k += 4096) {
    const float sc0 = float(sr0[k >> 5]);
    const float sc1 = float(sr1[k >> 5]);
    const uint4 q0 = *reinterpret_cast<device const uint4*>(wr0 + k);
    const uint4 q1 = *reinterpret_cast<device const uint4*>(wr1 + k);
    device const uint4* xp = reinterpret_cast<device const uint4*>(x + ulong(k));
    const uint4 xv0 = xp[0];
    const uint4 xv1 = xp[1];
    const float4 x0 = bf16x4_to_f32x4_u2(uint2(xv0.x, xv0.y));
    const float4 x1 = bf16x4_to_f32x4_u2(uint2(xv0.z, xv0.w));
    const float4 x2 = bf16x4_to_f32x4_u2(uint2(xv1.x, xv1.y));
    const float4 x3 = bf16x4_to_f32x4_u2(uint2(xv1.z, xv1.w));
    a0 = fma(dot(float4(as_type<char4>(q0.x)), x0) + dot(float4(as_type<char4>(q0.y)), x1)
           + dot(float4(as_type<char4>(q0.z)), x2) + dot(float4(as_type<char4>(q0.w)), x3), sc0, a0);
    a1 = fma(dot(float4(as_type<char4>(q1.x)), x0) + dot(float4(as_type<char4>(q1.y)), x1)
           + dot(float4(as_type<char4>(q1.z)), x2) + dot(float4(as_type<char4>(q1.w)), x3), sc1, a1);
  }

  const float w0 = simd_sum(a0);
  const float w1 = simd_sum(a1);
  if (lane == 0u) {
    part[0][warp] = w0;
    part[1][warp] = w1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < 2u) {
    const int r = (tid == 0u) ? row0 : row1;
    float val = (part[tid][0] + part[tid][1]) + (part[tid][2] + part[tid][3])
              + (part[tid][4] + part[tid][5]) + (part[tid][6] + part[tid][7]);
    if (p.has_res != 0) {
      if (p.y_is_f32 != 0) {
        val += reinterpret_cast<device const float*>(residual)[ulong(r)];
      } else {
        val += bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[ulong(r)]);
      }
    }
    val = apply_sq_relu_clamp(val, p.sq_relu_clamp);
    if (p.y_is_f32 != 0) {
      reinterpret_cast<device float*>(y)[ulong(r)] = val;
    } else {
      reinterpret_cast<device uint16_t*>(y)[ulong(r)] = f32_to_bf16(val);
    }
  }
}

template <int kTok>
inline void q8_0_split_swiglu_gemv_impl(
    device const char* wg,
    device const half* w_sc_g,
    device const char* wu,
    device const half* w_sc_u,
    device const uint16_t* x,
    device uint16_t* y,
    constant Q8SwigluParams& p,
    uint tid,
    uint tgid) {
  const uint lane = tid & 31u;
  const uint warp = tid >> 5;
  const int row = int(tgid * 4u + warp);
  if (row >= p.N) return;

  const int nvec = p.K >> 4;
  const int nblk = p.K >> 5;
  const ulong row_q = ulong(row) * ulong(p.K);
  const ulong row_sc = ulong(row) * ulong(nblk);
  device const uint4* wg_row = reinterpret_cast<device const uint4*>(wg + row_q);
  device const uint4* wu_row = reinterpret_cast<device const uint4*>(wu + row_q);
  device const half* scg_row = w_sc_g + row_sc;
  device const half* scu_row = w_sc_u + row_sc;

  constexpr int kChunk = (kTok > 0) ? kTok : 4;
  for (int t0 = 0; t0 < p.T; t0 += kChunk) {
    const int tn = (kTok > 0) ? kTok : min(4, p.T - t0);
    float ag[kChunk], au[kChunk];
    #pragma unroll
    for (int ti = 0; ti < kChunk; ++ti) {
      ag[ti] = 0.0f;
      au[ti] = 0.0f;
    }

    for (int v = int(lane); v < nvec; v += 32) {
      const float scg = float(scg_row[v >> 1]);
      const float scu = float(scu_row[v >> 1]);
      const uint4 wgv = wg_row[v];
      const uint4 wuv = wu_row[v];
      const float4 qg0 = float4(as_type<char4>(wgv.x));
      const float4 qg1 = float4(as_type<char4>(wgv.y));
      const float4 qg2 = float4(as_type<char4>(wgv.z));
      const float4 qg3 = float4(as_type<char4>(wgv.w));
      const float4 qu0 = float4(as_type<char4>(wuv.x));
      const float4 qu1 = float4(as_type<char4>(wuv.y));
      const float4 qu2 = float4(as_type<char4>(wuv.z));
      const float4 qu3 = float4(as_type<char4>(wuv.w));
      const ulong k_off = ulong(v << 4);
      #pragma unroll
      for (int ti = 0; ti < kChunk; ++ti) {
        if (kTok == 0 && ti >= tn) break;
        device const ushort4* xv = reinterpret_cast<device const ushort4*>(x + ulong(t0 + ti) * ulong(p.ldx) + k_off);
        const float4 x0 = bf16x4_to_f32x4(xv[0]);
        float dg = dot(x0, qg0);
        float du = dot(x0, qu0);
        const float4 x1 = bf16x4_to_f32x4(xv[1]);
        dg += dot(x1, qg1);
        du += dot(x1, qu1);
        const float4 x2 = bf16x4_to_f32x4(xv[2]);
        dg += dot(x2, qg2);
        du += dot(x2, qu2);
        const float4 x3 = bf16x4_to_f32x4(xv[3]);
        dg += dot(x3, qg3);
        du += dot(x3, qu3);
        ag[ti] = fma(dg, scg, ag[ti]);
        au[ti] = fma(du, scu, au[ti]);
      }
    }

    #pragma unroll
    for (int ti = 0; ti < kChunk; ++ti) {
      if (kTok == 0 && ti >= tn) break;
      const float vg = simd_sum(ag[ti]);
      const float vu = simd_sum(au[ti]);
      if (lane == 0u) {
        const float silu = vg / (1.0f + exp(-vg));
        y[ulong(t0 + ti) * ulong(p.ldy) + ulong(row)] = f32_to_bf16(silu * vu);
      }
    }
    if (kTok > 0) break;
  }
}

#define DEF_Q8_SPLIT_SWIGLU(NAME, TOK)                                      \
  kernel void NAME(                                                         \
      device const char* wg          [[buffer(0)]],                         \
      device const half* w_sc_g      [[buffer(1)]],                         \
      device const char* wu          [[buffer(2)]],                         \
      device const half* w_sc_u      [[buffer(3)]],                         \
      device const uint16_t* x       [[buffer(4)]],                         \
      device uint16_t* y             [[buffer(5)]],                         \
      constant Q8SwigluParams& p     [[buffer(6)]],                         \
      uint tid                       [[thread_index_in_threadgroup]],       \
      uint tgid                      [[threadgroup_position_in_grid]]) {    \
    q8_0_split_swiglu_gemv_impl<TOK>(wg, w_sc_g, wu, w_sc_u, x, y, p, tid, tgid); \
  }
DEF_Q8_SPLIT_SWIGLU(q8_0_split_swiglu_gemv_t1, 1)
DEF_Q8_SPLIT_SWIGLU(q8_0_split_swiglu_gemv_t2, 2)
DEF_Q8_SPLIT_SWIGLU(q8_0_split_swiglu_gemv_t3, 3)
DEF_Q8_SPLIT_SWIGLU(q8_0_split_swiglu_gemv_t4, 4)
DEF_Q8_SPLIT_SWIGLU(q8_0_split_swiglu_gemv, 0)
#undef DEF_Q8_SPLIT_SWIGLU

template <int kTok>
inline void q8_0_split_swiglu_ksplit_impl(
    device const char* wg,
    device const half* w_sc_g,
    device const char* wu,
    device const half* w_sc_u,
    device const uint16_t* x,
    device uint16_t* y,
    constant Q8SwigluParams& p,
    uint tid,
    uint tgid,
    threadgroup float (*part_g)[4],
    threadgroup float (*part_u)[4]) {
  const int row = int(tgid);
  if (row >= p.N) return;

  const uint lane = tid & 31u;
  const uint warp = tid >> 5;
  const int nblk = p.K >> 5;
  const ulong row_q = ulong(row) * ulong(p.K);
  const ulong row_sc = ulong(row) * ulong(nblk);
  device const char* wg_row = wg + row_q;
  device const char* wu_row = wu + row_q;
  device const half* scg_row = w_sc_g + row_sc;
  device const half* scu_row = w_sc_u + row_sc;

  float ag[kTok], au[kTok];
  #pragma unroll
  for (int ti = 0; ti < kTok; ++ti) {
    ag[ti] = 0.0f;
    au[ti] = 0.0f;
  }

  for (int k = int(tid * 16u); k < p.K; k += 2048) {
    const float scg = float(scg_row[k >> 5]);
    const float scu = float(scu_row[k >> 5]);
    const uint4 qg = *reinterpret_cast<device const uint4*>(wg_row + k);
    const uint4 qu = *reinterpret_cast<device const uint4*>(wu_row + k);
    #pragma unroll
    for (int ti = 0; ti < kTok; ++ti) {
      device const uint4* xp = reinterpret_cast<device const uint4*>(x + ulong(ti) * ulong(p.ldx) + ulong(k));
      const uint4 xv0 = xp[0];
      const uint4 xv1 = xp[1];
      const float4 x0 = bf16x4_to_f32x4_u2(uint2(xv0.x, xv0.y));
      const float4 x1 = bf16x4_to_f32x4_u2(uint2(xv0.z, xv0.w));
      const float4 x2 = bf16x4_to_f32x4_u2(uint2(xv1.x, xv1.y));
      const float4 x3 = bf16x4_to_f32x4_u2(uint2(xv1.z, xv1.w));
      ag[ti] += (dot(float4(as_type<char4>(qg.x)), x0) + dot(float4(as_type<char4>(qg.y)), x1)
               + dot(float4(as_type<char4>(qg.z)), x2) + dot(float4(as_type<char4>(qg.w)), x3)) * scg;
      au[ti] += (dot(float4(as_type<char4>(qu.x)), x0) + dot(float4(as_type<char4>(qu.y)), x1)
               + dot(float4(as_type<char4>(qu.z)), x2) + dot(float4(as_type<char4>(qu.w)), x3)) * scu;
    }
  }

  #pragma unroll
  for (int ti = 0; ti < kTok; ++ti) {
    const float wg_sum = simd_sum(ag[ti]);
    const float wu_sum = simd_sum(au[ti]);
    if (lane == 0u) {
      part_g[ti][warp] = wg_sum;
      part_u[ti][warp] = wu_sum;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < uint(kTok)) {
    const int ti = int(tid);
    const float vg = (part_g[ti][0] + part_g[ti][1]) + (part_g[ti][2] + part_g[ti][3]);
    const float vu = (part_u[ti][0] + part_u[ti][1]) + (part_u[ti][2] + part_u[ti][3]);
    const float silu = vg / (1.0f + exp(-vg));
    y[ulong(ti) * ulong(p.ldy) + ulong(row)] = f32_to_bf16(silu * vu);
  }
}

#define DEF_Q8_SPLIT_SWIGLU_KSPLIT(NAME, TOK)                               \
  kernel void NAME(                                                         \
      device const char* wg          [[buffer(0)]],                         \
      device const half* w_sc_g      [[buffer(1)]],                         \
      device const char* wu          [[buffer(2)]],                         \
      device const half* w_sc_u      [[buffer(3)]],                         \
      device const uint16_t* x       [[buffer(4)]],                         \
      device uint16_t* y             [[buffer(5)]],                         \
      constant Q8SwigluParams& p     [[buffer(6)]],                         \
      uint tid                       [[thread_index_in_threadgroup]],       \
      uint tgid                      [[threadgroup_position_in_grid]]) {    \
    threadgroup float part_g[TOK][4];                                       \
    threadgroup float part_u[TOK][4];                                       \
    q8_0_split_swiglu_ksplit_impl<TOK>(                                     \
        wg, w_sc_g, wu, w_sc_u, x, y, p, tid, tgid, part_g, part_u);        \
  }
DEF_Q8_SPLIT_SWIGLU_KSPLIT(q8_0_split_swiglu_ksplit_t1, 1)
DEF_Q8_SPLIT_SWIGLU_KSPLIT(q8_0_split_swiglu_ksplit_t2, 2)
DEF_Q8_SPLIT_SWIGLU_KSPLIT(q8_0_split_swiglu_ksplit_t3, 3)
DEF_Q8_SPLIT_SWIGLU_KSPLIT(q8_0_split_swiglu_ksplit_t4, 4)
#undef DEF_Q8_SPLIT_SWIGLU_KSPLIT

// Fused split Q8_0 32x64x32 simdgroup_matrix prefill GEMM (4 simdgroups = 128 threads, 7.5 KB SRAM -> 4 TGs/core, register-prefetched K-loop).
// Grid: (ceil(N / 64), ceil(T / 32)), TG: 128.
template <bool kSqRelu>
inline void q8_0_split_gemm_sg32x64_lin_impl(
    device const char* w,
    device const half* w_sc,
    device const uint16_t* x,
    device uchar* y,
    device const uchar* residual,
    constant Q8GemvParams& p,
    uint tid,
    uint2 bid,
    threadgroup half (*xs)[40],
    threadgroup half (*ws)[40],
    threadgroup float (*out_s)[64]) {
  const int warp = int(tid >> 5);   // 0..3
  const int wm = warp >> 1;         // 0..1 (16 M-rows each -> 32)
  const int wn = warp & 1;          // 0..1 (32 N-cols each -> 64)
  const int m0 = int(bid.y) * 32;
  const int n0 = int(bid.x) * 64;
  const int nblk = p.K >> 5;

  simdgroup_float8x8 acc[2][4];
  #pragma unroll
  for (int i = 0; i < 2; ++i)
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const int xr = int(tid >> 2);       // 0..31
  const int xc = int(tid & 3u) * 8;   // 0, 8, 16, 24
  const int wr = int(tid >> 1);       // 0..63
  const int wc = int(tid & 1u) * 16;  // 0, 16
  const bool valid_x = (m0 + xr < p.T);
  const bool valid_w = (n0 + wr < p.N);
  device const uint16_t* xp = x + ulong(m0 + xr) * ulong(p.ldx) + ulong(xc);
  device const char* wp = w + ulong(n0 + wr) * ulong(p.K) + ulong(wc);
  device const half* scp = w_sc + ulong(n0 + wr) * ulong(nblk);
  threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(&xs[xr][xc]);
  threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(&ws[wr][wc]);

  if (p.K > 0) {
    uint4 xv = valid_x ? *reinterpret_cast<device const uint4*>(xp) : uint4(0u);
    half sc = valid_w ? scp[0] : half(0.0h);
    uint4 q = valid_w ? *reinterpret_cast<device const uint4*>(wp) : uint4(0u);

    for (int k0 = 0; k0 < p.K; k0 += 32) {
      xdst[0] = bf16x4_to_h4(uint2(xv.x, xv.y));
      xdst[1] = bf16x4_to_h4(uint2(xv.z, xv.w));
      wdst[0] = q8x4_to_h4_fast(q.x, sc);
      wdst[1] = q8x4_to_h4_fast(q.y, sc);
      wdst[2] = q8x4_to_h4_fast(q.z, sc);
      wdst[3] = q8x4_to_h4_fast(q.w, sc);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const int kn = k0 + 32;
      if (kn < p.K) {
        if (valid_x) xv = *reinterpret_cast<device const uint4*>(xp + kn);
        if (valid_w) {
          sc = scp[kn >> 5];
          q = *reinterpret_cast<device const uint4*>(wp + kn);
        }
      }

      #pragma unroll
      for (int kk = 0; kk < 32; kk += 8) {
        simdgroup_half8x8 a0, a1;
        simdgroup_load(a0, &xs[wm * 16 + 0][kk], 40);
        simdgroup_load(a1, &xs[wm * 16 + 8][kk], 40);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          simdgroup_half8x8 b;
          simdgroup_load(b, &ws[wn * 32 + j * 8][kk], 40, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(acc[0][j], a0, b, acc[0][j]);
          simdgroup_multiply_accumulate(acc[1][j], a1, b, acc[1][j]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  #pragma unroll
  for (int i = 0; i < 2; ++i)
    #pragma unroll
    for (int j = 0; j < 4; ++j) simdgroup_store(acc[i][j], &out_s[wm * 16 + i * 8][wn * 32 + j * 8], 64);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int nc_fixed = int(tid & 63u);
  const int col_fixed = n0 + nc_fixed;
  if (col_fixed < p.N) {
    for (int idx = int(tid); idx < 32 * 64; idx += 128) {
      const int mr = idx >> 6;
      const int row = m0 + mr;
      if (row >= p.T) continue;
      float v = out_s[mr][nc_fixed];
      const ulong yoff = ulong(row) * ulong(p.ldy) + ulong(col_fixed);
      if (p.has_res != 0) {
        const ulong roff = ulong(row) * ulong(p.ld_res) + ulong(col_fixed);
        v += (p.y_is_f32 != 0) ? reinterpret_cast<device const float*>(residual)[roff]
                               : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[roff]);
      }
      if (kSqRelu) v = apply_sq_relu_clamp(v, p.sq_relu_clamp);
      if (p.y_is_f32 != 0) reinterpret_cast<device float*>(y)[yoff] = v;
      else reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(v);
    }
  }
}

kernel void q8_0_split_gemm_sg32x64_lin_k(
    device const char* w           [[buffer(0)]],
    device const half* w_sc        [[buffer(1)]],
    device const uint16_t* x       [[buffer(2)]],
    device uchar* y                [[buffer(3)]],
    device const uchar* residual   [[buffer(4)]],
    constant Q8GemvParams& p       [[buffer(5)]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint2 bid                      [[threadgroup_position_in_grid]]) {
  threadgroup union {
    struct {
      half xs[32][40];
      half ws[64][40];
    } ld;
    float out_s[32][64];
  } sm;
  q8_0_split_gemm_sg32x64_lin_impl<false>(w, w_sc, x, y, residual, p, tid, bid, sm.ld.xs, sm.ld.ws, sm.out_s);
}

kernel void q8_0_split_gemm_sg32x64_sqrelu_k(
    device const char* w           [[buffer(0)]],
    device const half* w_sc        [[buffer(1)]],
    device const uint16_t* x       [[buffer(2)]],
    device uchar* y                [[buffer(3)]],
    device const uchar* residual   [[buffer(4)]],
    constant Q8GemvParams& p       [[buffer(5)]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint2 bid                      [[threadgroup_position_in_grid]]) {
  threadgroup union {
    struct {
      half xs[32][40];
      half ws[64][40];
    } ld;
    float out_s[32][64];
  } sm;
  q8_0_split_gemm_sg32x64_lin_impl<true>(w, w_sc, x, y, residual, p, tid, bid, sm.ld.xs, sm.ld.ws, sm.out_s);
}

// Fused split Q8_0 64x64x32 simdgroup_matrix prefill GEMM (4 simdgroups = 128 threads, 10 KB padded SRAM union, register-prefetched K-loop).
// Grid: (ceil(N / 64), ceil(T / 64)), TG: 128.
template <bool kSqRelu>
inline void q8_0_split_gemm_sg64_lin_impl(
    device const char* w,
    device const half* w_sc,
    device const uint16_t* x,
    device uchar* y,
    device const uchar* residual,
    constant Q8GemvParams& p,
    uint tid,
    uint2 bid,
    threadgroup half (*xs)[40],
    threadgroup half (*ws)[40],
    threadgroup float (*out_s)[64]) {
  const int warp = int(tid >> 5);   // 0..3
  const int wm = warp >> 1;         // 0..1 (32 M-rows each -> 64)
  const int wn = warp & 1;          // 0..1 (32 N-cols each -> 64)
  const int m0 = int(bid.y) * 64;
  const int n0 = int(bid.x) * 64;
  const int nblk = p.K >> 5;

  simdgroup_float8x8 acc[4][4];
  #pragma unroll
  for (int i = 0; i < 4; ++i)
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const int xr0 = int(tid >> 2);      // 0..31
  const int xc = int(tid & 3u) * 8;   // 0, 8, 16, 24
  const int wr = int(tid >> 1);       // 0..63
  const int wc = int(tid & 1u) * 16;  // 0, 16
  const bool valid_x0 = (m0 + xr0 < p.T);
  const bool valid_x1 = (m0 + xr0 + 32 < p.T);
  const bool valid_w = (n0 + wr < p.N);
  device const uint16_t* xp0 = x + ulong(m0 + xr0) * ulong(p.ldx) + ulong(xc);
  device const uint16_t* xp1 = x + ulong(m0 + xr0 + 32) * ulong(p.ldx) + ulong(xc);
  device const char* wp = w + ulong(n0 + wr) * ulong(p.K) + ulong(wc);
  device const half* scp = w_sc + ulong(n0 + wr) * ulong(nblk);
  threadgroup half4* xdst0 = reinterpret_cast<threadgroup half4*>(&xs[xr0][xc]);
  threadgroup half4* xdst1 = reinterpret_cast<threadgroup half4*>(&xs[xr0 + 32][xc]);
  threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(&ws[wr][wc]);

  if (p.K > 0) {
    uint4 xv0 = valid_x0 ? *reinterpret_cast<device const uint4*>(xp0) : uint4(0u);
    uint4 xv1 = valid_x1 ? *reinterpret_cast<device const uint4*>(xp1) : uint4(0u);
    half sc = valid_w ? scp[0] : half(0.0h);
    uint4 q = valid_w ? *reinterpret_cast<device const uint4*>(wp) : uint4(0u);

    for (int k0 = 0; k0 < p.K; k0 += 32) {
      xdst0[0] = bf16x4_to_h4(uint2(xv0.x, xv0.y));
      xdst0[1] = bf16x4_to_h4(uint2(xv0.z, xv0.w));
      xdst1[0] = bf16x4_to_h4(uint2(xv1.x, xv1.y));
      xdst1[1] = bf16x4_to_h4(uint2(xv1.z, xv1.w));
      wdst[0] = q8x4_to_h4_fast(q.x, sc);
      wdst[1] = q8x4_to_h4_fast(q.y, sc);
      wdst[2] = q8x4_to_h4_fast(q.z, sc);
      wdst[3] = q8x4_to_h4_fast(q.w, sc);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const int kn = k0 + 32;
      if (kn < p.K) {
        if (valid_x0) xv0 = *reinterpret_cast<device const uint4*>(xp0 + kn);
        if (valid_x1) xv1 = *reinterpret_cast<device const uint4*>(xp1 + kn);
        if (valid_w) {
          sc = scp[kn >> 5];
          q = *reinterpret_cast<device const uint4*>(wp + kn);
        }
      }

      #pragma unroll
      for (int kk = 0; kk < 32; kk += 8) {
        simdgroup_half8x8 a0, a1, a2, a3;
        simdgroup_load(a0, &xs[wm * 32 + 0][kk], 40);
        simdgroup_load(a1, &xs[wm * 32 + 8][kk], 40);
        simdgroup_load(a2, &xs[wm * 32 + 16][kk], 40);
        simdgroup_load(a3, &xs[wm * 32 + 24][kk], 40);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          simdgroup_half8x8 b;
          simdgroup_load(b, &ws[wn * 32 + j * 8][kk], 40, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(acc[0][j], a0, b, acc[0][j]);
          simdgroup_multiply_accumulate(acc[1][j], a1, b, acc[1][j]);
          simdgroup_multiply_accumulate(acc[2][j], a2, b, acc[2][j]);
          simdgroup_multiply_accumulate(acc[3][j], a3, b, acc[3][j]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  const int nc_fixed = int(tid & 63u);
  const int col_fixed = n0 + nc_fixed;

  for (int half_m = 0; half_m < 2; ++half_m) {
    if (wm == half_m) {
      #pragma unroll
      for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) simdgroup_store(acc[i][j], &out_s[i * 8][wn * 32 + j * 8], 64);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (col_fixed < p.N) {
      const int m_off = m0 + half_m * 32;
      for (int idx = int(tid); idx < 32 * 64; idx += 128) {
        const int mr = idx >> 6;
        const int row = m_off + mr;
        if (row >= p.T) continue;
        float v = out_s[mr][nc_fixed];
        const ulong yoff = ulong(row) * ulong(p.ldy) + ulong(col_fixed);
        if (p.has_res != 0) {
          const ulong roff = ulong(row) * ulong(p.ld_res) + ulong(col_fixed);
          v += (p.y_is_f32 != 0) ? reinterpret_cast<device const float*>(residual)[roff]
                                 : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[roff]);
        }
        if (kSqRelu) v = apply_sq_relu_clamp(v, p.sq_relu_clamp);
        if (p.y_is_f32 != 0) reinterpret_cast<device float*>(y)[yoff] = v;
        else reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(v);
      }
    }
    if (half_m == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void q8_0_split_gemm_sg64_lin_k(
    device const char* w           [[buffer(0)]],
    device const half* w_sc        [[buffer(1)]],
    device const uint16_t* x       [[buffer(2)]],
    device uchar* y                [[buffer(3)]],
    device const uchar* residual   [[buffer(4)]],
    constant Q8GemvParams& p       [[buffer(5)]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint2 bid                      [[threadgroup_position_in_grid]]) {
  threadgroup union {
    struct {
      half xs[64][40];
      half ws[64][40];
    } ld;
    float out_s[32][64];
  } sm;
  q8_0_split_gemm_sg64_lin_impl<false>(w, w_sc, x, y, residual, p, tid, bid, sm.ld.xs, sm.ld.ws, sm.out_s);
}

kernel void q8_0_split_gemm_sg64_sqrelu_k(
    device const char* w           [[buffer(0)]],
    device const half* w_sc        [[buffer(1)]],
    device const uint16_t* x       [[buffer(2)]],
    device uchar* y                [[buffer(3)]],
    device const uchar* residual   [[buffer(4)]],
    constant Q8GemvParams& p       [[buffer(5)]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint2 bid                      [[threadgroup_position_in_grid]]) {
  threadgroup union {
    struct {
      half xs[64][40];
      half ws[64][40];
    } ld;
    float out_s[32][64];
  } sm;
  q8_0_split_gemm_sg64_lin_impl<true>(w, w_sc, x, y, residual, p, tid, bid, sm.ld.xs, sm.ld.ws, sm.out_s);
}

// Fused split Q8_0 64x128x32 simdgroup_matrix prefill GEMM (8 simdgroups = 256 threads, 15 KB single-buffered SRAM -> 2 TGs/core, register-prefetched K-loop).
// Grid: (ceil(N / 128), ceil(T / 64)), TG: 256.
template <bool kSqRelu>
inline void q8_0_split_gemm_sg64x128_lin_impl(
    device const char* w,
    device const half* w_sc,
    device const uint16_t* x,
    device uchar* y,
    device const uchar* residual,
    constant Q8GemvParams& p,
    uint tid,
    uint2 bid,
    threadgroup half (*xs)[40],
    threadgroup half (*ws)[40],
    threadgroup float (*out_s)[128]) {
  const int warp = int(tid >> 5);   // 0..7
  const int wm = warp >> 2;         // 0..1 (32 M-rows each -> 64)
  const int wn = warp & 3;          // 0..3 (32 N-cols each -> 128)
  const int m0 = int(bid.y) * 64;
  const int n0 = int(bid.x) * 128;
  const int nblk = p.K >> 5;

  simdgroup_float8x8 acc[4][4];
  #pragma unroll
  for (int i = 0; i < 4; ++i)
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const int xr = int(tid >> 2);       // 0..63
  const int xc = int(tid & 3u) * 8;   // 0, 8, 16, 24
  const int wr = int(tid >> 1);       // 0..127
  const int wc = int(tid & 1u) * 16;  // 0, 16
  const bool valid_x = (m0 + xr < p.T);
  const bool valid_w = (n0 + wr < p.N);
  device const uint16_t* xp = x + ulong(m0 + xr) * ulong(p.ldx) + ulong(xc);
  device const char* wp = w + ulong(n0 + wr) * ulong(p.K) + ulong(wc);
  device const half* scp = w_sc + ulong(n0 + wr) * ulong(nblk);
  threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(&xs[xr][xc]);
  threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(&ws[wr][wc]);

  if (p.K > 0) {
    uint4 xv = valid_x ? *reinterpret_cast<device const uint4*>(xp) : uint4(0u);
    half sc = valid_w ? scp[0] : half(0.0h);
    uint4 q = valid_w ? *reinterpret_cast<device const uint4*>(wp) : uint4(0u);

    for (int k0 = 0; k0 < p.K; k0 += 32) {
      xdst[0] = bf16x4_to_h4(uint2(xv.x, xv.y));
      xdst[1] = bf16x4_to_h4(uint2(xv.z, xv.w));
      wdst[0] = q8x4_to_h4_fast(q.x, sc);
      wdst[1] = q8x4_to_h4_fast(q.y, sc);
      wdst[2] = q8x4_to_h4_fast(q.z, sc);
      wdst[3] = q8x4_to_h4_fast(q.w, sc);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const int kn = k0 + 32;
      if (kn < p.K) {
        if (valid_x) xv = *reinterpret_cast<device const uint4*>(xp + kn);
        if (valid_w) {
          sc = scp[kn >> 5];
          q = *reinterpret_cast<device const uint4*>(wp + kn);
        }
      }

      #pragma unroll
      for (int kk = 0; kk < 32; kk += 8) {
        simdgroup_half8x8 a0, a1, a2, a3;
        simdgroup_load(a0, &xs[wm * 32 + 0][kk], 40);
        simdgroup_load(a1, &xs[wm * 32 + 8][kk], 40);
        simdgroup_load(a2, &xs[wm * 32 + 16][kk], 40);
        simdgroup_load(a3, &xs[wm * 32 + 24][kk], 40);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          simdgroup_half8x8 b;
          simdgroup_load(b, &ws[wn * 32 + j * 8][kk], 40, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(acc[0][j], a0, b, acc[0][j]);
          simdgroup_multiply_accumulate(acc[1][j], a1, b, acc[1][j]);
          simdgroup_multiply_accumulate(acc[2][j], a2, b, acc[2][j]);
          simdgroup_multiply_accumulate(acc[3][j], a3, b, acc[3][j]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  const int mr_base = int(tid >> 7);
  const int nc_fixed = int(tid & 127u);
  const int col_fixed = n0 + nc_fixed;

  #pragma unroll
  for (int m_blk = 0; m_blk < 4; ++m_blk) {
    const int half_m = m_blk >> 1;
    if (wm == half_m) {
      if ((m_blk & 1) == 0) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          simdgroup_store(acc[0][j], &out_s[0][wn * 32 + j * 8], 128);
          simdgroup_store(acc[1][j], &out_s[8][wn * 32 + j * 8], 128);
        }
      } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          simdgroup_store(acc[2][j], &out_s[0][wn * 32 + j * 8], 128);
          simdgroup_store(acc[3][j], &out_s[8][wn * 32 + j * 8], 128);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (col_fixed < p.N) {
      const int m_off = m0 + m_blk * 16;
      for (int mr = mr_base; mr < 16; mr += 2) {
        const int row = m_off + mr;
        if (row >= p.T) continue;
        float v = out_s[mr][nc_fixed];
        const ulong yoff = ulong(row) * ulong(p.ldy) + ulong(col_fixed);
        if (p.has_res != 0) {
          const ulong roff = ulong(row) * ulong(p.ld_res) + ulong(col_fixed);
          v += (p.y_is_f32 != 0) ? reinterpret_cast<device const float*>(residual)[roff]
                                 : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[roff]);
        }
        if (kSqRelu) v = apply_sq_relu_clamp(v, p.sq_relu_clamp);
        if (p.y_is_f32 != 0) reinterpret_cast<device float*>(y)[yoff] = v;
        else reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(v);
      }
    }
    if (m_blk < 3) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void q8_0_split_gemm_sg64x128_lin_k(
    device const char* w           [[buffer(0)]],
    device const half* w_sc        [[buffer(1)]],
    device const uint16_t* x       [[buffer(2)]],
    device uchar* y                [[buffer(3)]],
    device const uchar* residual   [[buffer(4)]],
    constant Q8GemvParams& p       [[buffer(5)]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint2 bid                      [[threadgroup_position_in_grid]]) {
  threadgroup union {
    struct {
      half xs[64][40];
      half ws[128][40];
    } ld;
    float out_s[16][128];
  } sm;
  q8_0_split_gemm_sg64x128_lin_impl<false>(w, w_sc, x, y, residual, p, tid, bid, sm.ld.xs, sm.ld.ws, sm.out_s);
}

kernel void q8_0_split_gemm_sg64x128_sqrelu_k(
    device const char* w           [[buffer(0)]],
    device const half* w_sc        [[buffer(1)]],
    device const uint16_t* x       [[buffer(2)]],
    device uchar* y                [[buffer(3)]],
    device const uchar* residual   [[buffer(4)]],
    constant Q8GemvParams& p       [[buffer(5)]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint2 bid                      [[threadgroup_position_in_grid]]) {
  threadgroup union {
    struct {
      half xs[64][40];
      half ws[128][40];
    } ld;
    float out_s[16][128];
  } sm;
  q8_0_split_gemm_sg64x128_lin_impl<true>(w, w_sc, x, y, residual, p, tid, bid, sm.ld.xs, sm.ld.ws, sm.out_s);
}

// High-occupancy 16x32x32 split Q8_0 prefill GEMM (4 simdgroups = 128 threads, 7.5 KB ping-pong padded SRAM).
// Grid: (ceil(N / 32), ceil(T / 16)), TG: 128.
kernel void q8_0_split_gemm_sg16x32_lin_k(
    device const char* w           [[buffer(0)]],
    device const half* w_sc        [[buffer(1)]],
    device const uint16_t* x       [[buffer(2)]],
    device uchar* y                [[buffer(3)]],
    device const uchar* residual   [[buffer(4)]],
    constant Q8GemvParams& p       [[buffer(5)]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint2 bid                      [[threadgroup_position_in_grid]]) {
  threadgroup union {
    struct {
      half xs[2][16][40];
      half ws[2][32][40];
    } ld;
    float out_s[16][32];
  } sm;
  const int warp = int(tid >> 5);  // 0..3 (8 N-cols each -> 32)
  const int m0 = int(bid.y) * 16;
  const int n0 = int(bid.x) * 32;
  const int nblk = p.K >> 5;

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const bool is_w = (tid >= 64u);
  const int t64 = int(tid & 63u);
  const int xr = t64 >> 2;
  const int xc = (t64 & 3) * 8;
  const int wr = t64 >> 1;
  const int wc = (t64 & 1) * 16;
  const bool valid_x = (!is_w) && (m0 + xr < p.T);
  const bool valid_w = is_w && (n0 + wr < p.N);

  for (int k0 = 0; k0 < p.K; k0 += 32) {
    const int buf = (k0 >> 5) & 1;
    if (!is_w) {
      threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(&sm.ld.xs[buf][xr][xc]);
      if (valid_x) {
        const uint4 xv = *reinterpret_cast<device const uint4*>(x + ulong(m0 + xr) * ulong(p.ldx) + ulong(k0 + xc));
        xdst[0] = bf16x4_to_h4(uint2(xv.x, xv.y));
        xdst[1] = bf16x4_to_h4(uint2(xv.z, xv.w));
      } else {
        xdst[0] = half4(0.0h); xdst[1] = half4(0.0h);
      }
    } else {
      threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(&sm.ld.ws[buf][wr][wc]);
      if (valid_w) {
        const half sc = w_sc[ulong(n0 + wr) * ulong(nblk) + ulong(k0 >> 5)];
        const uint4 q = *reinterpret_cast<device const uint4*>(w + ulong(n0 + wr) * ulong(p.K) + ulong(k0 + wc));
        wdst[0] = q8x4_to_h4_fast(q.x, sc);
        wdst[1] = q8x4_to_h4_fast(q.y, sc);
        wdst[2] = q8x4_to_h4_fast(q.z, sc);
        wdst[3] = q8x4_to_h4_fast(q.w, sc);
      } else {
        wdst[0] = half4(0.0h); wdst[1] = half4(0.0h); wdst[2] = half4(0.0h); wdst[3] = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int kk = 0; kk < 32; kk += 8) {
      simdgroup_half8x8 a0, a1, b;
      simdgroup_load(a0, &sm.ld.xs[buf][0][kk], 40);
      simdgroup_load(a1, &sm.ld.xs[buf][8][kk], 40);
      simdgroup_load(b, &sm.ld.ws[buf][warp * 8][kk], 40, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc0, a0, b, acc0);
      simdgroup_multiply_accumulate(acc1, a1, b, acc1);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_store(acc0, &sm.out_s[0][warp * 8], 32);
  simdgroup_store(acc1, &sm.out_s[8][warp * 8], 32);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int idx = int(tid); idx < 16 * 32; idx += 128) {
    const int mr = idx >> 5, nc = idx & 31;
    const int row = m0 + mr, col = n0 + nc;
    if (row >= p.T || col >= p.N) continue;
    float v = sm.out_s[mr][nc];
    const ulong yoff = ulong(row) * ulong(p.ldy) + ulong(col);
    if (p.has_res != 0) {
      const ulong roff = ulong(row) * ulong(p.ld_res) + ulong(col);
      v += (p.y_is_f32 != 0) ? reinterpret_cast<device const float*>(residual)[roff]
                             : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[roff]);
    }
    v = apply_sq_relu_clamp(v, p.sq_relu_clamp);
    if (p.y_is_f32 != 0) reinterpret_cast<device float*>(y)[yoff] = v;
    else reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(v);
  }
}

// Skinny-M split Q8_0 K-split hardware MMA GEMM (8 M x 16 N x 32 K, kWarps=4 or 8).
// Register-prefetched K-loop, zero-once OOB tiles, zero cross-warp barriers in K loop, padded 40-half stride.
template <int kWarps>
inline void q8_0_split_gemm8x16_ks_pf_impl(
    device const char* w,
    device const half* w_sc,
    device const uint16_t* x,
    device uchar* y,
    device const uchar* residual,
    constant Q8GemvParams& p,
    uint tid,
    uint2 bid,
    threadgroup half (*xs)[8][40],
    threadgroup half (*ws)[16][40],
    threadgroup float (*part)[8][16]) {
  const int warp = int(tid >> 5);   // 0..kWarps-1 K-slice
  const int lane = int(tid & 31u);  // 0..31
  const int m0 = int(bid.y) * 8;
  const int n0 = int(bid.x) * 16;
  if (n0 >= p.N) return;
  const int nblk = p.K >> 5;

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const int xr = lane >> 2;         // 0..7
  const int xc = (lane & 3) * 8;    // 0, 8, 16, 24
  const bool valid_x = (m0 + xr) < p.T;
  const int wr = lane >> 1;         // 0..15
  const int wc = (lane & 1) * 16;   // 0 or 16
  const bool valid_w = (n0 + wr) < p.N;

  device const uint16_t* xp = x + ulong(m0 + xr) * ulong(p.ldx) + ulong(xc);
  device const char* wp = w + ulong(n0 + wr) * ulong(p.K) + ulong(wc);
  device const half* scp = w_sc + ulong(n0 + wr) * ulong(nblk);
  threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(&xs[warp][xr][xc]);
  threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(&ws[warp][wr][wc]);

  if (!valid_x) {
    xdst[0] = half4(0.0h);
    xdst[1] = half4(0.0h);
  }
  if (!valid_w) {
    wdst[0] = half4(0.0h);
    wdst[1] = half4(0.0h);
    wdst[2] = half4(0.0h);
    wdst[3] = half4(0.0h);
  }

  int k0 = warp * 32;
  constexpr int kStep = kWarps * 32;
  if (k0 < p.K) {
    uint4 xv = valid_x ? *reinterpret_cast<device const uint4*>(xp + k0) : uint4(0u);
    half sc = valid_w ? scp[k0 >> 5] : half(0.0h);
    uint4 q = valid_w ? *reinterpret_cast<device const uint4*>(wp + k0) : uint4(0u);

    for (; k0 < p.K; k0 += kStep) {
      if (valid_x) {
        xdst[0] = bf16x4_to_h4(uint2(xv.x, xv.y));
        xdst[1] = bf16x4_to_h4(uint2(xv.z, xv.w));
      }
      if (valid_w) {
        wdst[0] = q8x4_to_h4_fast(q.x, sc);
        wdst[1] = q8x4_to_h4_fast(q.y, sc);
        wdst[2] = q8x4_to_h4_fast(q.z, sc);
        wdst[3] = q8x4_to_h4_fast(q.w, sc);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      const int kn = k0 + kStep;
      if (kn < p.K) {
        if (valid_x) xv = *reinterpret_cast<device const uint4*>(xp + kn);
        if (valid_w) {
          sc = scp[kn >> 5];
          q = *reinterpret_cast<device const uint4*>(wp + kn);
        }
      }

      #pragma unroll
      for (int kk = 0; kk < 32; kk += 8) {
        simdgroup_half8x8 a, b0, b1;
        simdgroup_load(a, &xs[warp][0][kk], 40);
        simdgroup_load(b0, &ws[warp][0][kk], 40, ulong2(0, 0), true);
        simdgroup_load(b1, &ws[warp][8][kk], 40, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc0, a, b0, acc0);
        simdgroup_multiply_accumulate(acc1, a, b1, acc1);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_store(acc0, &part[warp][0][0], 16);
  simdgroup_store(acc1, &part[warp][0][8], 16);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < 128u) {
    const int mr = int(tid >> 4);   // 0..7
    const int nc = int(tid & 15u);  // 0..15
    const int row = m0 + mr;
    const int col = n0 + nc;
    if (row < p.T && col < p.N) {
      float v = (part[0][mr][nc] + part[1][mr][nc]) + (part[2][mr][nc] + part[3][mr][nc]);
      if (kWarps == 8) {
        v += (part[4][mr][nc] + part[5][mr][nc]) + (part[6][mr][nc] + part[7][mr][nc]);
      }
      const ulong yoff = ulong(row) * ulong(p.ldy) + ulong(col);
      if (p.has_res != 0) {
        const ulong roff = ulong(row) * ulong(p.ld_res) + ulong(col);
        v += (p.y_is_f32 != 0) ? reinterpret_cast<device const float*>(residual)[roff]
                               : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[roff]);
      }
      v = apply_sq_relu_clamp(v, p.sq_relu_clamp);
      if (p.y_is_f32 != 0) reinterpret_cast<device float*>(y)[yoff] = v;
      else reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(v);
    }
  }
}

// Grid: (ceil(N / 16), 1), TG: 128 (7.5 KB SRAM -> 4 TGs/core).
kernel void q8_0_split_gemm8x16_ks4_lin_k(
    device const char* w           [[buffer(0)]],
    device const half* w_sc        [[buffer(1)]],
    device const uint16_t* x       [[buffer(2)]],
    device uchar* y                [[buffer(3)]],
    device const uchar* residual   [[buffer(4)]],
    constant Q8GemvParams& p       [[buffer(5)]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint2 bid                      [[threadgroup_position_in_grid]]) {
  threadgroup union {
    struct {
      half xs[4][8][40];
      half ws[4][16][40];
    } ld;
    float part[4][8][16];
  } sm;
  q8_0_split_gemm8x16_ks_pf_impl<4>(w, w_sc, x, y, residual, p, tid, bid, sm.ld.xs, sm.ld.ws, sm.part);
}

// Grid: (ceil(N / 16), 1), TG: 256 (15 KB SRAM -> 2 TGs/core, 8 K-splits for N <= 8192).
kernel void q8_0_split_gemm8x16_ks8_lin_k(
    device const char* w           [[buffer(0)]],
    device const half* w_sc        [[buffer(1)]],
    device const uint16_t* x       [[buffer(2)]],
    device uchar* y                [[buffer(3)]],
    device const uchar* residual   [[buffer(4)]],
    constant Q8GemvParams& p       [[buffer(5)]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint2 bid                      [[threadgroup_position_in_grid]]) {
  threadgroup union {
    struct {
      half xs[8][8][40];
      half ws[8][16][40];
    } ld;
    float part[8][8][16];
  } sm;
  q8_0_split_gemm8x16_ks_pf_impl<8>(w, w_sc, x, y, residual, p, tid, bid, sm.ld.xs, sm.ld.ws, sm.part);
}

// Fused split Q8_0 32x64x32 simdgroup_matrix SwiGLU prefill GEMM (4 simdgroups = 128 threads).
// Grid: (ceil(N / 64), ceil(T / 32)), TG: 128.
kernel void q8_0_split_gemm_sg_glu_k(
    device const char* wg          [[buffer(0)]],
    device const half* w_sc_g      [[buffer(1)]],
    device const char* wu          [[buffer(2)]],
    device const half* w_sc_u      [[buffer(3)]],
    device const uint16_t* x       [[buffer(4)]],
    device uint16_t* y             [[buffer(5)]],
    constant Q8SwigluParams& p     [[buffer(6)]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint2 bid                      [[threadgroup_position_in_grid]]) {
  threadgroup union {
    struct {
      half xs[32][40];
      half ws_g[64][40];
      half ws_u[64][40];
    } ld;
    float out_s[32][64];
  } sm;
  const int warp = int(tid >> 5);
  const int wm = warp >> 1;
  const int wn = warp & 1;
  const int m0 = int(bid.y) * 32;
  const int n0 = int(bid.x) * 64;
  const int nblk = p.K >> 5;

  simdgroup_float8x8 acc_g[2][4];
  simdgroup_float8x8 acc_u[2][4];
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      acc_g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      acc_u[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  const int xr = int(tid >> 2);
  const int xc = int(tid & 3u) * 8;
  const int wr = int(tid >> 1);
  const int wc = int(tid & 1u) * 16;
  const bool valid_x = (m0 + xr < p.T);
  const bool valid_w = (n0 + wr < p.N);
  device const uint16_t* xp = x + ulong(m0 + xr) * ulong(p.ldx) + ulong(xc);
  device const char* wgp = wg + ulong(n0 + wr) * ulong(p.K) + ulong(wc);
  device const char* wup = wu + ulong(n0 + wr) * ulong(p.K) + ulong(wc);
  device const half* scgp = w_sc_g + ulong(n0 + wr) * ulong(nblk);
  device const half* scup = w_sc_u + ulong(n0 + wr) * ulong(nblk);
  threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(&sm.ld.xs[xr][xc]);
  threadgroup half4* gdst = reinterpret_cast<threadgroup half4*>(&sm.ld.ws_g[wr][wc]);
  threadgroup half4* udst = reinterpret_cast<threadgroup half4*>(&sm.ld.ws_u[wr][wc]);

  if (p.K > 0) {
    uint4 xv = valid_x ? *reinterpret_cast<device const uint4*>(xp) : uint4(0u);
    half scg = valid_w ? scgp[0] : half(0.0h);
    half scu = valid_w ? scup[0] : half(0.0h);
    uint4 qg = valid_w ? *reinterpret_cast<device const uint4*>(wgp) : uint4(0u);
    uint4 qu = valid_w ? *reinterpret_cast<device const uint4*>(wup) : uint4(0u);

    for (int k0 = 0; k0 < p.K; k0 += 32) {
      xdst[0] = bf16x4_to_h4(uint2(xv.x, xv.y));
      xdst[1] = bf16x4_to_h4(uint2(xv.z, xv.w));
      gdst[0] = q8x4_to_h4_fast(qg.x, scg);
      gdst[1] = q8x4_to_h4_fast(qg.y, scg);
      gdst[2] = q8x4_to_h4_fast(qg.z, scg);
      gdst[3] = q8x4_to_h4_fast(qg.w, scg);
      udst[0] = q8x4_to_h4_fast(qu.x, scu);
      udst[1] = q8x4_to_h4_fast(qu.y, scu);
      udst[2] = q8x4_to_h4_fast(qu.z, scu);
      udst[3] = q8x4_to_h4_fast(qu.w, scu);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const int kn = k0 + 32;
      if (kn < p.K) {
        if (valid_x) xv = *reinterpret_cast<device const uint4*>(xp + kn);
        if (valid_w) {
          scg = scgp[kn >> 5];
          scu = scup[kn >> 5];
          qg = *reinterpret_cast<device const uint4*>(wgp + kn);
          qu = *reinterpret_cast<device const uint4*>(wup + kn);
        }
      }

      #pragma unroll
      for (int kk = 0; kk < 32; kk += 8) {
        simdgroup_half8x8 a0, a1;
        simdgroup_load(a0, &sm.ld.xs[wm * 16 + 0][kk], 40);
        simdgroup_load(a1, &sm.ld.xs[wm * 16 + 8][kk], 40);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          simdgroup_half8x8 b;
          simdgroup_load(b, &sm.ld.ws_g[wn * 32 + j * 8][kk], 40, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(acc_g[0][j], a0, b, acc_g[0][j]);
          simdgroup_multiply_accumulate(acc_g[1][j], a1, b, acc_g[1][j]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          simdgroup_half8x8 b;
          simdgroup_load(b, &sm.ld.ws_u[wn * 32 + j * 8][kk], 40, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(acc_u[0][j], a0, b, acc_u[0][j]);
          simdgroup_multiply_accumulate(acc_u[1][j], a1, b, acc_u[1][j]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  #pragma unroll
  for (int i = 0; i < 2; ++i)
    #pragma unroll
    for (int j = 0; j < 4; ++j) simdgroup_store(acc_g[i][j], &sm.out_s[wm * 16 + i * 8][wn * 32 + j * 8], 64);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float g_reg[16];
  for (int k = 0; k < 16; ++k) {
    const int idx = int(tid) + k * 128;
    const int mr = idx >> 6, nc = idx & 63;
    const float g = sm.out_s[mr][nc];
    g_reg[k] = g / (1.0f + exp(-g));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  #pragma unroll
  for (int i = 0; i < 2; ++i)
    #pragma unroll
    for (int j = 0; j < 4; ++j) simdgroup_store(acc_u[i][j], &sm.out_s[wm * 16 + i * 8][wn * 32 + j * 8], 64);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int k = 0; k < 16; ++k) {
    const int idx = int(tid) + k * 128;
    const int mr = idx >> 6, nc = idx & 63;
    const int row = m0 + mr, col = n0 + nc;
    if (row >= p.T || col >= p.N) continue;
    const float v = g_reg[k] * sm.out_s[mr][nc];
    y[ulong(row) * ulong(p.ldy) + ulong(col)] = f32_to_bf16(v);
  }
}

kernel void q8_0_split_dequant_bf16(
    device const char* w           [[buffer(0)]],
    device const half* w_sc        [[buffer(1)]],
    device uint16_t* dst           [[buffer(2)]],
    constant Q8DequantParams& p    [[buffer(3)]],
    uint gid                       [[thread_position_in_grid]]) {
  const ulong total_vec = ulong(p.N) * ulong(p.K >> 4);
  if (ulong(gid) >= total_vec) return;
  const float sc = float(w_sc[ulong(gid) >> 1]);
  const uint4 wv = reinterpret_cast<device const uint4*>(w)[ulong(gid)];
  const uint wparts[4] = {wv.x, wv.y, wv.z, wv.w};
  device ushort4* out4 = reinterpret_cast<device ushort4*>(dst) + ulong(gid) * 4ul;
  for (int c = 0; c < 4; ++c) {
    const char4 q = as_type<char4>(wparts[c]);
    out4[c] = ushort4(
        f32_to_bf16(float(q.x) * sc),
        f32_to_bf16(float(q.y) * sc),
        f32_to_bf16(float(q.z) * sc),
        f32_to_bf16(float(q.w) * sc));
  }
}
)msl";

struct Q8GemvParamsHost {
  int T, N, K, ldx, ldy, ld_res, y_is_f32, has_res;
  float sq_relu_clamp;
};

struct Q8DequantParamsHost {
  int N, K;
};

Status dispatch_dequant_bf16(backend::Stream& s, const MatrixDesc& m, void* dst) {
  Q8DequantParamsHost p{m.n, m.k};
  mtl::Dispatch d;
  d.library_name = kQ8Lib;
  d.msl_source = kQ8Msl;
  d.tg[0] = 256;
  if (m.scales != nullptr) {
    mtl::BufferArg bufs[3] = {{0, m.data}, {1, m.scales}, {2, dst}};
    mtl::BytesArg bytes[1] = {{3, &p, sizeof(p)}};
    const uint32_t total_vec = static_cast<uint32_t>(static_cast<size_t>(m.n) * static_cast<size_t>(m.k >> 4));
    d.kernel_name = "q8_0_split_dequant_bf16";
    d.grid[0] = (total_vec + 255u) / 256u;
    d.bufs = bufs;
    d.num_bufs = 3;
    d.bytes = bytes;
    d.num_bytes = 1;
    return mtl::dispatch(s, d);
  }
  mtl::BufferArg bufs[2] = {{0, m.data}, {1, dst}};
  mtl::BytesArg bytes[1] = {{2, &p, sizeof(p)}};
  const uint32_t total_blk = static_cast<uint32_t>(static_cast<size_t>(m.n) * static_cast<size_t>(m.k >> 5));
  d.kernel_name = "q8_0_dequant_bf16";
  d.grid[0] = (total_blk + 255u) / 256u;
  d.bufs = bufs;
  d.num_bufs = 2;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

}  // namespace

Status q8_0_linear(backend::Stream& s, const LinearArgs& a) {
  if (a.w.k % 32 != 0) return invalid_argument("q8_0_linear: k=%d must be a multiple of 32", a.w.k);
  const int T = a.tokens;
  const int N = a.w.n;
  const int K = a.w.k;
  if (T <= 0 || N <= 0) return Status::ok();

  const bool is_split = (a.w.scales != nullptr);
  const bool ldx8 = (a.ldx & 7) == 0;

  // Fused split Q8_0 simdgroup_matrix prefill GEMM (T >= 16 or explicit kGemm): zero BF16 scratch.
  if (is_split && ldx8 && (a.path == LinearPath::kGemm || (a.path == LinearPath::kAuto && T >= 16))) {
    Q8GemvParamsHost p{T, N, K, a.ldx, a.ldy, a.ld_residual,
                       a.y_type == kernels::dense::DType::kF32 ? 1 : 0,
                       a.residual != nullptr ? 1 : 0, a.sq_relu_clamp};
    mtl::BufferArg bufs[5] = {
        {0, a.w.data},
        {1, a.w.scales},
        {2, a.x},
        {3, a.y},
        {4, a.residual ? a.residual : a.y},
    };
    mtl::BytesArg bytes[1] = {{5, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kQ8Lib;
    d.msl_source = kQ8Msl;
    d.bufs = bufs;
    d.num_bufs = 5;
    d.bytes = bytes;
    d.num_bytes = 1;

    const bool use_sqrelu = (a.sq_relu_clamp > 0.0f);
    const uint32_t g64_x = static_cast<uint32_t>((N + 63) / 64);
    const uint32_t g64_y = static_cast<uint32_t>((T + 63) / 64);
    const uint32_t g32_y = static_cast<uint32_t>((T + 31) / 32);
    if (T >= 1024 && N > 2048) {
      d.kernel_name = use_sqrelu ? "q8_0_split_gemm_sg64_sqrelu_k" : "q8_0_split_gemm_sg64_lin_k";
      d.grid[0] = g64_x;
      d.grid[1] = g64_y;
      d.tg[0] = 128;
    } else if (T >= 32 && N >= 256 && (g64_x * g32_y) >= 64u) {
      d.kernel_name = use_sqrelu ? "q8_0_split_gemm_sg32x64_sqrelu_k" : "q8_0_split_gemm_sg32x64_lin_k";
      d.grid[0] = g64_x;
      d.grid[1] = g32_y;
      d.tg[0] = 128;
    } else {
      d.kernel_name = "q8_0_split_gemm_sg16x32_lin_k";
      d.grid[0] = static_cast<uint32_t>((N + 31) / 32);
      d.grid[1] = static_cast<uint32_t>((T + 15) / 16);
      d.tg[0] = 128;
    }
    return mtl::dispatch(s, d);
  }

  if (a.path == LinearPath::kGemv || (a.path == LinearPath::kAuto && T <= 32)) {
    Q8GemvParamsHost p{T, N, K, a.ldx, a.ldy, a.ld_residual,
                       a.y_type == kernels::dense::DType::kF32 ? 1 : 0,
                       a.residual != nullptr ? 1 : 0, a.sq_relu_clamp};
    mtl::Dispatch d;
    d.library_name = kQ8Lib;
    d.msl_source = kQ8Msl;
    if (is_split) {
      mtl::BufferArg bufs[5] = {
          {0, a.w.data},
          {1, a.w.scales},
          {2, a.x},
          {3, a.y},
          {4, a.residual ? a.residual : a.y},
      };
      mtl::BytesArg bytes[1] = {{5, &p, sizeof(p)}};
      static constexpr const char* kKsplit256Names[4] = {
          "q8_0_split_gemv_ksplit256_t1",
          "q8_0_split_gemv_ksplit256_t2",
          "q8_0_split_gemv_ksplit256_t3",
          "q8_0_split_gemv_ksplit256_t4",
      };
      static constexpr const char* kKsplitNames[4] = {
          "q8_0_split_gemv_ksplit_t1",
          "q8_0_split_gemv_ksplit_t2",
          "q8_0_split_gemv_ksplit_t3",
          "q8_0_split_gemv_ksplit_t4",
      };
      static constexpr const char* kGemv2rNames[4] = {
          "q8_0_split_gemv_2r_t1",
          "q8_0_split_gemv_2r_t2",
          "q8_0_split_gemv_2r_t3",
          "q8_0_split_gemv_2r_t4",
      };
      static constexpr const char* kGemvNames[4] = {
          "q8_0_split_gemv_t1",
          "q8_0_split_gemv_t2",
          "q8_0_split_gemv_t3",
          "q8_0_split_gemv_t4",
      };
      if (T >= 9 && T < 16 && ldx8) {
        d.kernel_name = "q8_0_split_gemm_sg16x32_lin_k";
        d.grid[0] = static_cast<uint32_t>((N + 31) / 32);
        d.grid[1] = 1;
        d.tg[0] = 128;
      } else if (T >= 5 && T <= 8 && ldx8) {
        if (N <= 8192 && K >= 256) {
          d.kernel_name = "q8_0_split_gemm8x16_ks8_lin_k";
          d.grid[0] = static_cast<uint32_t>((N + 15) / 16);
          d.grid[1] = 1;
          d.tg[0] = 256;
        } else {
          d.kernel_name = "q8_0_split_gemm8x16_ks4_lin_k";
          d.grid[0] = static_cast<uint32_t>((N + 15) / 16);
          d.grid[1] = 1;
          d.tg[0] = 128;
        }
      } else if (T == 1 && ldx8 && N >= 256 && N <= 512 && (N & 1) == 0 && K >= 4096) {
        d.kernel_name = "q8_0_split_gemv_ksplit256_2r_t1";
        d.grid[0] = static_cast<uint32_t>(N / 2);
        d.tg[0] = 256;
      } else if (T >= 1 && T <= 4 && ldx8 && N <= 512 && K >= 4096) {
        d.kernel_name = kKsplit256Names[T - 1];
        d.grid[0] = static_cast<uint32_t>(N);
        d.tg[0] = 256;
      } else if (T >= 1 && T <= 4 && ldx8 && N <= 512 && K >= 2048) {
        d.kernel_name = kKsplitNames[T - 1];
        d.grid[0] = static_cast<uint32_t>(N);
        d.tg[0] = 128;
      } else if (T == 1 && ldx8 && N > 512 && N <= 2048) {
        d.kernel_name = "q8_0_split_gemv_1r_t1";
        d.grid[0] = static_cast<uint32_t>((N + 3) / 4);
        d.tg[0] = 128;
      } else if (T >= 3 && T <= 4 && ldx8 && N >= 1024 && (N & 1) == 0) {
        d.kernel_name = kGemv2rNames[T - 1];
        d.grid[0] = static_cast<uint32_t>((N + 3) / 4);
        d.tg[0] = 64;
      } else if (T >= 1 && T <= 2 && ldx8 && N >= 1024 && (N & 1) == 0) {
        d.kernel_name = kGemv2rNames[T - 1];
        d.grid[0] = static_cast<uint32_t>((N + 7) / 8);
        d.tg[0] = 128;
      } else {
        d.kernel_name = (T >= 1 && T <= 4) ? kGemvNames[T - 1] : "q8_0_split_gemv";
        d.grid[0] = static_cast<uint32_t>((N + 3) / 4);
        d.tg[0] = 128;
      }
      d.bufs = bufs;
      d.num_bufs = 5;
      d.bytes = bytes;
      d.num_bytes = 1;
      return mtl::dispatch(s, d);
    }
    mtl::BufferArg bufs[4] = {
        {0, a.w.data},
        {1, a.x},
        {2, a.y},
        {3, a.residual ? a.residual : a.y},
    };
    mtl::BytesArg bytes[1] = {{4, &p, sizeof(p)}};
    d.kernel_name = "q8_0_gemv";
    d.grid[0] = static_cast<uint32_t>((N + 7) / 8);
    d.tg[0] = 256;
    d.bufs = bufs;
    d.num_bufs = 4;
    d.bytes = bytes;
    d.num_bytes = 1;
    return mtl::dispatch(s, d);
  }

  // Fallback prefill (packed Q8_0 or unaligned ldx): dequantize Q8_0 -> BF16 scratch, then call linear(BF16).
  const size_t bf16_bytes = static_cast<size_t>(N) * static_cast<size_t>(K) * sizeof(uint16_t);
  void* scratch = mtl::scratch_buffer(s, "q8_0_prefill_scratch", std::max(bf16_bytes, size_t{64} << 20));
  if (!scratch) return resource_exhausted("q8_0 metal: failed to allocate prefill scratch");

  TS_RETURN_IF_ERROR(dispatch_dequant_bf16(s, a.w, scratch));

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

  const bool ldh8 = (a.ldh & 7) == 0;
  if (gate_split && ldh8 && (a.path == LinearPath::kGemm || (a.path == LinearPath::kAuto && T >= 16))) {
    struct { int T, N, K, ldx, ldy; } p{T, N, K, a.ldh, a.ldy};
    mtl::BufferArg bufs[6] = {
        {0, a.gate.data},
        {1, a.gate.scales},
        {2, a.up.data},
        {3, a.up.scales},
        {4, a.h},
        {5, a.y},
    };
    mtl::BytesArg bytes[1] = {{6, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kQ8Lib;
    d.msl_source = kQ8Msl;
    d.kernel_name = "q8_0_split_gemm_sg_glu_k";
    d.grid[0] = static_cast<uint32_t>((N + 63) / 64);
    d.grid[1] = static_cast<uint32_t>((T + 31) / 32);
    d.tg[0] = 128;
    d.bufs = bufs;
    d.num_bufs = 6;
    d.bytes = bytes;
    d.num_bytes = 1;
    return mtl::dispatch(s, d);
  }

  if (a.path == LinearPath::kGemv || (a.path == LinearPath::kAuto && T <= 32)) {
    struct { int T, N, K, ldx, ldy; } p{T, N, K, a.ldh, a.ldy};
    mtl::Dispatch d;
    d.library_name = kQ8Lib;
    d.msl_source = kQ8Msl;
    if (gate_split) {
      mtl::BufferArg bufs[6] = {
          {0, a.gate.data},
          {1, a.gate.scales},
          {2, a.up.data},
          {3, a.up.scales},
          {4, a.h},
          {5, a.y},
      };
      mtl::BytesArg bytes[1] = {{6, &p, sizeof(p)}};
      static constexpr const char* kSwigluKsplitNames[4] = {
          "q8_0_split_swiglu_ksplit_t1",
          "q8_0_split_swiglu_ksplit_t2",
          "q8_0_split_swiglu_ksplit_t3",
          "q8_0_split_swiglu_ksplit_t4",
      };
      static constexpr const char* kSwigluNames[4] = {
          "q8_0_split_swiglu_gemv_t1",
          "q8_0_split_swiglu_gemv_t2",
          "q8_0_split_swiglu_gemv_t3",
          "q8_0_split_swiglu_gemv_t4",
      };
      if (T >= 1 && T <= 4 && ldh8 && N <= 512 && K >= 2048) {
        d.kernel_name = kSwigluKsplitNames[T - 1];
        d.grid[0] = static_cast<uint32_t>(N);
        d.tg[0] = 128;
      } else {
        d.kernel_name = (T >= 1 && T <= 4) ? kSwigluNames[T - 1] : "q8_0_split_swiglu_gemv";
        d.grid[0] = static_cast<uint32_t>((N + 3) / 4);
        d.tg[0] = 128;
      }
      d.bufs = bufs;
      d.num_bufs = 6;
      d.bytes = bytes;
      d.num_bytes = 1;
      return mtl::dispatch(s, d);
    }
    mtl::BufferArg bufs[4] = {{0, a.gate.data}, {1, a.up.data}, {2, a.h}, {3, a.y}};
    mtl::BytesArg bytes[1] = {{4, &p, sizeof(p)}};
    d.kernel_name = "q8_0_swiglu_gemv";
    d.grid[0] = static_cast<uint32_t>((N + 7) / 8);
    d.tg[0] = 256;
    d.bufs = bufs;
    d.num_bufs = 4;
    d.bytes = bytes;
    d.num_bytes = 1;
    return mtl::dispatch(s, d);
  }

  const size_t one_bytes = (static_cast<size_t>(N) * static_cast<size_t>(K) * sizeof(uint16_t) + 255u) & ~size_t(255u);
  void* scratch = mtl::scratch_buffer(s, "q8_0_swiglu_scratch", std::max(one_bytes * 2u, size_t{64} << 20));
  if (!scratch) return resource_exhausted("q8_0 metal: failed to allocate swiglu scratch");
  auto* wg_bf16 = static_cast<uint16_t*>(scratch);
  auto* wu_bf16 = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(scratch) + one_bytes);

  TS_RETURN_IF_ERROR(dispatch_dequant_bf16(s, a.gate, wg_bf16));
  TS_RETURN_IF_ERROR(dispatch_dequant_bf16(s, a.up, wu_bf16));

  SwigluArgs bf = a;
  bf.gate.format = MatrixFormat::kBF16; bf.gate.data = wg_bf16; bf.gate.scales = nullptr; bf.gate.num_segments = 0;
  bf.up.format = MatrixFormat::kBF16; bf.up.data = wu_bf16; bf.up.scales = nullptr; bf.up.num_segments = 0;
  bf.path = LinearPath::kGemm;
  return swiglu(s, bf);
}

}  // namespace blocks
}  // namespace ts
