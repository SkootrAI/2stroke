// Apple Metal implementations of NVFP4, FP8, and BF16 linear/SwiGLU kernels.
#include <algorithm>
#include <climits>
#include <cstring>

#include "backend/metal/metal_backend.h"
#include "blocks/decode_copies.h"
#include "blocks/fp8.h"
#include "blocks/gemm_bf16.h"
#include "blocks/nvfp4.h"

namespace ts {
namespace blocks {
namespace {

namespace mtl = backend::metal;

constexpr const char* kLinearMsl = R"msl(
#include <metal_stdlib>
using namespace metal;

constant float kE2M1[16] = {
  0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
  -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

constant half kE2M1_h[16] = {
  0.0h, 0.5h, 1.0h, 1.5h, 2.0h, 3.0h, 4.0h, 6.0h,
  -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h
};

inline half4 decode_e2m1_4(uint16_t b2) {
  return half4(kE2M1_h[b2 & 15u], kE2M1_h[(b2 >> 4) & 15u],
               kE2M1_h[(b2 >> 8) & 15u], kE2M1_h[(b2 >> 12) & 15u]);
}

// Direct pure-half E4M3FN -> half (scaled by 2^-8; fold *256.0f into epilogue scale).
inline half e4m3_to_h_raw(uint32_t b) {
  return as_type<half>(uint16_t(((b & 0x7fu) << 7) | ((b & 0x80u) << 8)));
}

inline float dot_nvfp4_u2(uint2 q2, half4 h0, half4 h1, half4 h2, half4 h3) {
  return (float(dot(decode_e2m1_4(uint16_t(q2.x & 0xffffu)), h0)) +
          float(dot(decode_e2m1_4(uint16_t(q2.x >> 16)), h1))) +
         (float(dot(decode_e2m1_4(uint16_t(q2.y & 0xffffu)), h2)) +
          float(dot(decode_e2m1_4(uint16_t(q2.y >> 16)), h3)));
}

inline float bf16_to_f32(uint16_t u) {
  return as_type<float>(uint32_t(u) << 16);
}

inline float4 bf16x4_to_f32x4(ushort4 u) {
  return as_type<float4>(uint4(u) << 16);
}

inline float4 bf16x4_to_f32x4_u2(uint2 v) {
  return as_type<float4>(uint4(v.x << 16, v.x & 0xffff0000u, v.y << 16, v.y & 0xffff0000u));
}

inline uint16_t f32_to_bf16(float f) {
  uint32_t u = as_type<uint32_t>(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x0040u);
  uint32_t r = 0x7fffu + ((u >> 16) & 1u);
  return uint16_t((u + r) >> 16);
}

inline float e4m3_to_f32(uint32_t b) {
  uint16_t h = uint16_t(((b & 0x7fu) << 7) | ((b & 0x80u) << 8));
  return float(as_type<half>(h)) * 256.0f;
}

// SWAR bit-shift E4M3FN -> half4 (scaled by 2^-8; multiply epilogue by 256.0f).
// Converts even and odd bytes in parallel, then restores original half4 order.
inline half4 e4m3x4_to_h4_raw(uint32_t w) {
  const uint2 v = uint2(w, w >> 8);
  return as_type<half4>(((v & 0x007f007fu) << 7) | ((v & 0x00800080u) << 8)).xzyw;
}

inline half4 bf16x4_to_h4(uint2 v) {
  return half4(as_type<float4>(uint4(v.x << 16, v.x & 0xffff0000u, v.y << 16, v.y & 0xffff0000u)));
}

inline float seg_scale(int row, int4 end_v, float4 sc_v) {
  float s = sc_v.w;
  if (row < end_v.z) s = sc_v.z;
  if (row < end_v.y) s = sc_v.y;
  if (row < end_v.x) s = sc_v.x;
  return s;
}

inline float apply_sq_relu_clamp(float v, float c) {
  if (c > 0.0f) {
    if (v <= 0.0f) return 0.0f;
    const float t = c * tanh(v / c);
    return t * t;
  }
  return v;
}

// ---- NVFP4 T16 batched GEMV/GEMM (up to 4 tokens per tile; grid.y tiles over tokens) ----
struct Nvfp4Params {
  int32_t n;
  int32_t k;
  int32_t ldx;
  int32_t ldy;
  int32_t ld_res;
  int32_t tokens;
  int32_t y_f32;
  int32_t has_res;
  int32_t glu;
  int32_t ks_shift;
  float sq_relu_clamp;
  int32_t pad1;
  int4 seg_end;
  float4 seg_sc;
  int4 seg_up_end;
  float4 seg_up_sc;
};

kernel void nvfp4_k(device const uint8_t* codes [[buffer(0)]],
                    device const uint8_t* scales [[buffer(1)]],
                    device const uint8_t* codes_up [[buffer(2)]],
                    device const uint8_t* scales_up [[buffer(3)]],
                    device const uint16_t* x [[buffer(4)]],
                    device uint8_t* y [[buffer(5)]],
                    device const uint8_t* residual [[buffer(6)]],
                    constant Nvfp4Params& p [[buffer(7)]],
                    uint2 tid2 [[thread_position_in_threadgroup]],
                    uint2 bid [[threadgroup_position_in_grid]]) {
  const uint tid = tid2.x;
  constexpr uint kWarps = 8;
  threadgroup half2 lut_s[256];       // 1 KB byte->half2 E2M1 LUT (497 GB/s!)
  threadgroup float part[kWarps][16][4];
  lut_s[tid] = half2(half(kE2M1[tid & 15u]), half(kE2M1[(tid >> 4) & 15u]));
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int lane = int(tid & 31);
  const int warp = int(tid >> 5);
  const int r = lane & 15;
  const int h = lane >> 4;
  const int ks = 1 << p.ks_shift;
  const int kslice = warp & (ks - 1);
  const int unit = warp >> p.ks_shift;
  const int units = int(kWarps) >> p.ks_shift;
  const int mat = p.glu ? (unit & 1) : 0;
  const int outs = p.glu ? (units >> 1) : units;
  const int band = int(bid.x) * outs + (p.glu ? (unit >> 1) : unit);
  const int live_band = (band + 1) * 16 <= p.n ? band : (p.n / 16 - 1);

  const int t0 = int(bid.y) * 4;
  const int nb = min(4, p.tokens - t0);
  if (nb <= 0) return;

  device const uint8_t* cband = (mat ? codes_up : codes) + size_t(live_band) * 8 * p.k + lane * 16;
  device const uint8_t* sband = (mat ? scales_up : scales) + size_t(live_band) * p.k + r * 4;

  const int words = p.k / 64;
  const int per = (words + ks - 1) >> p.ks_shift;
  const int beg = kslice * per;
  const int end = min(words, beg + per);

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int it = beg; it < end; ++it) {
    const uint4 q = *reinterpret_cast<device const uint4*>(cband + size_t(it) * 512);
    const uint32_t sw = (*reinterpret_cast<device const uint32_t*>(sband + size_t(it) * 64)) >> (16 * h);
    const float s0 = e4m3_to_f32(sw & 0xffu);
    const float s1 = e4m3_to_f32((sw >> 8) & 0xffu);

    for (int blk = 0; blk < 2; ++blk) {
      const uint32_t cwa = q[2 * blk + 0];
      const uint32_t cwb = q[2 * blk + 1];
      const half4 w0(lut_s[cwa & 255u], lut_s[(cwa >> 8) & 255u]);
      const half4 w1(lut_s[(cwa >> 16) & 255u], lut_s[(cwa >> 24) & 255u]);
      const half4 w2(lut_s[cwb & 255u], lut_s[(cwb >> 8) & 255u]);
      const half4 w3(lut_s[(cwb >> 16) & 255u], lut_s[(cwb >> 24) & 255u]);
      const size_t xoff = size_t(it) * 64 + h * 32 + size_t(blk) * 16;
      const float sc = blk ? s1 : s0;
      for (int b = 0; b < nb; ++b) {
        const uint4 x0 = *reinterpret_cast<device const uint4*>(x + size_t(t0 + b) * p.ldx + xoff);
        const uint4 x1 = *reinterpret_cast<device const uint4*>(x + size_t(t0 + b) * p.ldx + xoff + 8);
        const half4 h0(half(as_type<float>(x0.x << 16)), half(as_type<float>(x0.x & 0xffff0000u)),
                       half(as_type<float>(x0.y << 16)), half(as_type<float>(x0.y & 0xffff0000u)));
        const half4 h1(half(as_type<float>(x0.z << 16)), half(as_type<float>(x0.z & 0xffff0000u)),
                       half(as_type<float>(x0.w << 16)), half(as_type<float>(x0.w & 0xffff0000u)));
        const half4 h2(half(as_type<float>(x1.x << 16)), half(as_type<float>(x1.x & 0xffff0000u)),
                       half(as_type<float>(x1.y << 16)), half(as_type<float>(x1.y & 0xffff0000u)));
        const half4 h3(half(as_type<float>(x1.z << 16)), half(as_type<float>(x1.z & 0xffff0000u)),
                       half(as_type<float>(x1.w << 16)), half(as_type<float>(x1.w & 0xffff0000u)));
        const float ps = (float(dot(w0, h0)) + float(dot(w1, h1))) + (float(dot(w2, h2)) + float(dot(w3, h3)));
        acc[b] = fma(sc, ps, acc[b]);
      }
    }
  }

  for (int b = 0; b < nb; ++b) {
    acc[b] += simd_shuffle_xor(acc[b], 16);
    if (lane < 16) part[warp][lane][b] = acc[b];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (kslice != 0 || mat != 0 || lane >= 16) return;
  const int row = band * 16 + lane;
  if (row >= p.n) return;
  const float sg = seg_scale(row, p.seg_end, p.seg_sc);
  const float su = p.glu ? seg_scale(row, p.seg_up_end, p.seg_up_sc) : 1.0f;

  for (int b = 0; b < nb; ++b) {
    float v = 0.0f;
    for (int j = 0; j < ks; ++j) v += part[warp + j][lane][b];
    v *= sg;
    if (p.glu) {
      float u = 0.0f;
      for (int j = 0; j < ks; ++j) u += part[warp + ks + j][lane][b];
      v = (v / (1.0f + exp(-v))) * (u * su);
    }
    const size_t yoff = size_t(t0 + b) * p.ldy + row;
    if (p.has_res) {
      const size_t roff = size_t(t0 + b) * p.ld_res + row;
      v += p.y_f32 ? reinterpret_cast<device const float*>(residual)[roff]
                   : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[roff]);
    }
    if (!p.glu) v = apply_sq_relu_clamp(v, p.sq_relu_clamp);
    if (p.y_f32) {
      reinterpret_cast<device float*>(y)[yoff] = v;
    } else {
      reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(v);
    }
  }
}

// ---- Specialized 1-token NVFP4 T16 GEMV (4 warps = 4 bands = 64 rows/TG, ZERO TG memory, ZERO barriers) ----
// For GLU, each warp computes BOTH gate and up for the same band, reusing BF16->half4 x conversion 2x with zero barriers!
template <bool kGlu, bool kSqRelu = false>
inline void nvfp4_1tok_impl(device const uint8_t* codes,
                            device const uint8_t* scales,
                            device const uint8_t* codes_up,
                            device const uint8_t* scales_up,
                            device const uint16_t* x,
                            device uint8_t* y,
                            device const uint8_t* residual,
                            constant Nvfp4Params& p,
                            uint tid,
                            uint bid) {
  const int warp = int(tid >> 5);   // 0..3
  const int lane = int(tid & 31u);  // 0..31
  const int r = lane & 15;          // 0..15 contiguous rows in T16 band
  const int h = lane >> 4;          // 0 or 1 (2 K-halves per 64-elem step -> simd_shuffle_xor(16))
  const int band = int(bid) * 4 + warp;
  const int row = band * 16 + r;
  if (band * 16 >= p.n) return;

  const int words = p.k / 64;
  device const uint8_t* cband = codes + size_t(band) * 8u * size_t(p.k) + size_t(lane) * 16u;
  device const uint8_t* sband = scales + size_t(band) * size_t(p.k) + size_t(r) * 4u;
  device const uint8_t* cuband = kGlu ? (codes_up + size_t(band) * 8u * size_t(p.k) + size_t(lane) * 16u) : cband;
  device const uint8_t* suband = kGlu ? (scales_up + size_t(band) * size_t(p.k) + size_t(r) * 4u) : sband;

  float acc = 0.0f;
  float accu = 0.0f;
  for (int it = 0; it < words; ++it) {
    const size_t xbase = size_t(it) * 64u + size_t(h) * 32u;
    const uint4 x0 = *reinterpret_cast<device const uint4*>(x + xbase + 0);
    const uint4 x1 = *reinterpret_cast<device const uint4*>(x + xbase + 8);
    const uint4 x2 = *reinterpret_cast<device const uint4*>(x + xbase + 16);
    const uint4 x3 = *reinterpret_cast<device const uint4*>(x + xbase + 24);
    const half4 h0 = bf16x4_to_h4(uint2(x0.x, x0.y));
    const half4 h1 = bf16x4_to_h4(uint2(x0.z, x0.w));
    const half4 h2 = bf16x4_to_h4(uint2(x1.x, x1.y));
    const half4 h3 = bf16x4_to_h4(uint2(x1.z, x1.w));
    const half4 h4 = bf16x4_to_h4(uint2(x2.x, x2.y));
    const half4 h5 = bf16x4_to_h4(uint2(x2.z, x2.w));
    const half4 h6 = bf16x4_to_h4(uint2(x3.x, x3.y));
    const half4 h7 = bf16x4_to_h4(uint2(x3.z, x3.w));

    {
      const uint4 q = *reinterpret_cast<device const uint4*>(cband + size_t(it) * 512u);
      const uint32_t sw = (*reinterpret_cast<device const uint32_t*>(sband + size_t(it) * 64u)) >> (16 * h);
      const float s0 = float(e4m3_to_h_raw(sw & 0xffu));
      const float s1 = float(e4m3_to_h_raw((sw >> 8) & 0xffu));
      const float p0 = dot_nvfp4_u2(uint2(q.x, q.y), h0, h1, h2, h3);
      const float p1 = dot_nvfp4_u2(uint2(q.z, q.w), h4, h5, h6, h7);
      acc = fma(s0, p0, fma(s1, p1, acc));
    }
    if (kGlu) {
      const uint4 q = *reinterpret_cast<device const uint4*>(cuband + size_t(it) * 512u);
      const uint32_t sw = (*reinterpret_cast<device const uint32_t*>(suband + size_t(it) * 64u)) >> (16 * h);
      const float s0 = float(e4m3_to_h_raw(sw & 0xffu));
      const float s1 = float(e4m3_to_h_raw((sw >> 8) & 0xffu));
      const float p0 = dot_nvfp4_u2(uint2(q.x, q.y), h0, h1, h2, h3);
      const float p1 = dot_nvfp4_u2(uint2(q.z, q.w), h4, h5, h6, h7);
      accu = fma(s0, p0, fma(s1, p1, accu));
    }
  }

  acc += simd_shuffle_xor(acc, 16);
  if (kGlu) accu += simd_shuffle_xor(accu, 16);
  if (h != 0 || row >= p.n) return;

  float v = acc * (seg_scale(row, p.seg_end, p.seg_sc) * 256.0f);
  if (kGlu) {
    const float u = accu * (seg_scale(row, p.seg_up_end, p.seg_up_sc) * 256.0f);
    v = (v / (1.0f + exp(-v))) * u;
  }
  if (p.has_res) {
    v += p.y_f32 ? reinterpret_cast<device const float*>(residual)[row]
                 : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[row]);
  }
  if (!kGlu && kSqRelu) v = apply_sq_relu_clamp(v, p.sq_relu_clamp);
  if (p.y_f32) reinterpret_cast<device float*>(y)[row] = v;
  else reinterpret_cast<device uint16_t*>(y)[row] = f32_to_bf16(v);
}

kernel void nvfp4_1tok_lin_k(device const uint8_t* codes [[buffer(0)]],
                             device const uint8_t* scales [[buffer(1)]],
                             device const uint8_t* codes_up [[buffer(2)]],
                             device const uint8_t* scales_up [[buffer(3)]],
                             device const uint16_t* x [[buffer(4)]],
                             device uint8_t* y [[buffer(5)]],
                             device const uint8_t* residual [[buffer(6)]],
                             constant Nvfp4Params& p [[buffer(7)]],
                             uint tid [[thread_position_in_threadgroup]],
                             uint bid [[threadgroup_position_in_grid]]) {
  nvfp4_1tok_impl<false, false>(codes, scales, codes_up, scales_up, x, y, residual, p, tid, bid);
}

kernel void nvfp4_1tok_sqrelu_k(device const uint8_t* codes [[buffer(0)]],
                                device const uint8_t* scales [[buffer(1)]],
                                device const uint8_t* codes_up [[buffer(2)]],
                                device const uint8_t* scales_up [[buffer(3)]],
                                device const uint16_t* x [[buffer(4)]],
                                device uint8_t* y [[buffer(5)]],
                                device const uint8_t* residual [[buffer(6)]],
                                constant Nvfp4Params& p [[buffer(7)]],
                                uint tid [[thread_position_in_threadgroup]],
                                uint bid [[threadgroup_position_in_grid]]) {
  nvfp4_1tok_impl<false, true>(codes, scales, codes_up, scales_up, x, y, residual, p, tid, bid);
}

kernel void nvfp4_1tok_glu_k(device const uint8_t* codes [[buffer(0)]],
                             device const uint8_t* scales [[buffer(1)]],
                             device const uint8_t* codes_up [[buffer(2)]],
                             device const uint8_t* scales_up [[buffer(3)]],
                             device const uint16_t* x [[buffer(4)]],
                             device uint8_t* y [[buffer(5)]],
                             device const uint8_t* residual [[buffer(6)]],
                             constant Nvfp4Params& p [[buffer(7)]],
                             uint tid [[thread_position_in_threadgroup]],
                             uint bid [[threadgroup_position_in_grid]]) {
  nvfp4_1tok_impl<true, false>(codes, scales, codes_up, scales_up, x, y, residual, p, tid, bid);
}

// Specialized 1-token K-split NVFP4 T16 GEMV (1 band/TG, 8 warps = 8 K-slices, 512/1024 B part, zero LUT SRAM).
// Used for N <= 8192 to saturate all 64 cores on M1 Ultra.
template <bool kGlu, bool kSqRelu = false>
inline void nvfp4_1tok_ks_impl(device const uint8_t* codes,
                               device const uint8_t* scales,
                               device const uint8_t* codes_up,
                               device const uint8_t* scales_up,
                               device const uint16_t* x,
                               device uint8_t* y,
                               device const uint8_t* residual,
                               constant Nvfp4Params& p,
                               uint tid,
                               uint bid,
                               threadgroup float (*part)[16],
                               threadgroup float (*partu)[16]) {
  const int warp = int(tid >> 5);   // 0..7 K-slice
  const int lane = int(tid & 31u);
  const int r = lane & 15;
  const int h = lane >> 4;
  const int band = int(bid);
  const int row = band * 16 + r;
  if (band * 16 >= p.n) return;

  const int words = p.k / 64;
  device const uint8_t* cband = codes + size_t(band) * 8u * size_t(p.k) + size_t(lane) * 16u;
  device const uint8_t* sband = scales + size_t(band) * size_t(p.k) + size_t(r) * 4u;
  device const uint8_t* cuband = kGlu ? (codes_up + size_t(band) * 8u * size_t(p.k) + size_t(lane) * 16u) : cband;
  device const uint8_t* suband = kGlu ? (scales_up + size_t(band) * size_t(p.k) + size_t(r) * 4u) : sband;

  float acc = 0.0f;
  float accu = 0.0f;
  for (int it = warp; it < words; it += 8) {
    const size_t xbase = size_t(it) * 64u + size_t(h) * 32u;
    const uint4 x0 = *reinterpret_cast<device const uint4*>(x + xbase + 0);
    const uint4 x1 = *reinterpret_cast<device const uint4*>(x + xbase + 8);
    const uint4 x2 = *reinterpret_cast<device const uint4*>(x + xbase + 16);
    const uint4 x3 = *reinterpret_cast<device const uint4*>(x + xbase + 24);
    const half4 h0 = bf16x4_to_h4(uint2(x0.x, x0.y));
    const half4 h1 = bf16x4_to_h4(uint2(x0.z, x0.w));
    const half4 h2 = bf16x4_to_h4(uint2(x1.x, x1.y));
    const half4 h3 = bf16x4_to_h4(uint2(x1.z, x1.w));
    const half4 h4 = bf16x4_to_h4(uint2(x2.x, x2.y));
    const half4 h5 = bf16x4_to_h4(uint2(x2.z, x2.w));
    const half4 h6 = bf16x4_to_h4(uint2(x3.x, x3.y));
    const half4 h7 = bf16x4_to_h4(uint2(x3.z, x3.w));
    {
      const uint4 q = *reinterpret_cast<device const uint4*>(cband + size_t(it) * 512u);
      const uint32_t sw = (*reinterpret_cast<device const uint32_t*>(sband + size_t(it) * 64u)) >> (16 * h);
      const float s0 = float(e4m3_to_h_raw(sw & 0xffu));
      const float s1 = float(e4m3_to_h_raw((sw >> 8) & 0xffu));
      const float p0 = dot_nvfp4_u2(uint2(q.x, q.y), h0, h1, h2, h3);
      const float p1 = dot_nvfp4_u2(uint2(q.z, q.w), h4, h5, h6, h7);
      acc = fma(s0, p0, fma(s1, p1, acc));
    }
    if (kGlu) {
      const uint4 q = *reinterpret_cast<device const uint4*>(cuband + size_t(it) * 512u);
      const uint32_t sw = (*reinterpret_cast<device const uint32_t*>(suband + size_t(it) * 64u)) >> (16 * h);
      const float s0 = float(e4m3_to_h_raw(sw & 0xffu));
      const float s1 = float(e4m3_to_h_raw((sw >> 8) & 0xffu));
      const float p0 = dot_nvfp4_u2(uint2(q.x, q.y), h0, h1, h2, h3);
      const float p1 = dot_nvfp4_u2(uint2(q.z, q.w), h4, h5, h6, h7);
      accu = fma(s0, p0, fma(s1, p1, accu));
    }
  }
  acc += simd_shuffle_xor(acc, 16);
  if (kGlu) accu += simd_shuffle_xor(accu, 16);
  if (h == 0) {
    part[warp][r] = acc;
    if (kGlu) partu[warp][r] = accu;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (warp != 0 || h != 0 || row >= p.n) return;
  float v = ((part[0][r] + part[1][r]) + (part[2][r] + part[3][r]) +
             (part[4][r] + part[5][r]) + (part[6][r] + part[7][r])) *
            (seg_scale(row, p.seg_end, p.seg_sc) * 256.0f);
  if (kGlu) {
    const float u = ((partu[0][r] + partu[1][r]) + (partu[2][r] + partu[3][r]) +
                     (partu[4][r] + partu[5][r]) + (partu[6][r] + partu[7][r])) *
                    (seg_scale(row, p.seg_up_end, p.seg_up_sc) * 256.0f);
    v = (v / (1.0f + exp(-v))) * u;
  }
  if (p.has_res) {
    v += p.y_f32 ? reinterpret_cast<device const float*>(residual)[row]
                 : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[row]);
  }
  if (!kGlu && kSqRelu) v = apply_sq_relu_clamp(v, p.sq_relu_clamp);
  if (p.y_f32) reinterpret_cast<device float*>(y)[row] = v;
  else reinterpret_cast<device uint16_t*>(y)[row] = f32_to_bf16(v);
}

kernel void nvfp4_1tok_ks_k(device const uint8_t* codes [[buffer(0)]],
                            device const uint8_t* scales [[buffer(1)]],
                            device const uint8_t* codes_up [[buffer(2)]],
                            device const uint8_t* scales_up [[buffer(3)]],
                            device const uint16_t* x [[buffer(4)]],
                            device uint8_t* y [[buffer(5)]],
                            device const uint8_t* residual [[buffer(6)]],
                            constant Nvfp4Params& p [[buffer(7)]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint bid [[threadgroup_position_in_grid]]) {
  threadgroup float part[8][16];
  nvfp4_1tok_ks_impl<false, false>(codes, scales, codes_up, scales_up, x, y, residual, p, tid, bid, part, part);
}

kernel void nvfp4_1tok_ks_sqrelu_k(device const uint8_t* codes [[buffer(0)]],
                                   device const uint8_t* scales [[buffer(1)]],
                                   device const uint8_t* codes_up [[buffer(2)]],
                                   device const uint8_t* scales_up [[buffer(3)]],
                                   device const uint16_t* x [[buffer(4)]],
                                   device uint8_t* y [[buffer(5)]],
                                   device const uint8_t* residual [[buffer(6)]],
                                   constant Nvfp4Params& p [[buffer(7)]],
                                   uint tid [[thread_position_in_threadgroup]],
                                   uint bid [[threadgroup_position_in_grid]]) {
  threadgroup float part[8][16];
  nvfp4_1tok_ks_impl<false, true>(codes, scales, codes_up, scales_up, x, y, residual, p, tid, bid, part, part);
}

kernel void nvfp4_1tok_ks_glu_k(device const uint8_t* codes [[buffer(0)]],
                                device const uint8_t* scales [[buffer(1)]],
                                device const uint8_t* codes_up [[buffer(2)]],
                                device const uint8_t* scales_up [[buffer(3)]],
                                device const uint16_t* x [[buffer(4)]],
                                device uint8_t* y [[buffer(5)]],
                                device const uint8_t* residual [[buffer(6)]],
                                constant Nvfp4Params& p [[buffer(7)]],
                                uint tid [[thread_position_in_threadgroup]],
                                uint bid [[threadgroup_position_in_grid]]) {
  threadgroup float part[8][16];
  threadgroup float partu[8][16];
  nvfp4_1tok_ks_impl<true, false>(codes, scales, codes_up, scales_up, x, y, residual, p, tid, bid, part, partu);
}

// Specialized small-M (tokens = 2, 3, 4) 8-warp K-split NVFP4 T16 GEMV.
// 1 band/TG (16 rows), 8 warps = 8 K-slices (256 threads); cooperatively stages x into per-warp TG half buffer
// (zero cross-warp barriers), pure ALU E2M1 decode, and half4 FMA accumulation.
template <bool kGlu, int kNb, bool kSqRelu = false>
inline void nvfp4_sm_ks_impl(device const uint8_t* codes,
                             device const uint8_t* scales,
                             device const uint8_t* codes_up,
                             device const uint8_t* scales_up,
                             device const uint16_t* x,
                             device uint8_t* y,
                             device const uint8_t* residual,
                             constant Nvfp4Params& p,
                             uint tid,
                             uint bid,
                             threadgroup half (*xs)[kNb][64],
                             threadgroup float (*part)[16][kNb],
                             threadgroup float (*partu)[16][kNb]) {
  const int warp = int(tid >> 5);   // 0..7 K-slice
  const int lane = int(tid & 31u);
  const int r = lane & 15;
  const int h = lane >> 4;
  const int band = int(bid);
  const int row = band * 16 + r;
  if (band * 16 >= p.n) return;

  const int words = p.k / 64;
  device const uint8_t* cband = codes + size_t(band) * 8u * size_t(p.k) + size_t(lane) * 16u;
  device const uint8_t* sband = scales + size_t(band) * size_t(p.k) + size_t(r) * 4u;
  device const uint8_t* cuband = kGlu ? (codes_up + size_t(band) * 8u * size_t(p.k) + size_t(lane) * 16u) : cband;
  device const uint8_t* suband = kGlu ? (scales_up + size_t(band) * size_t(p.k) + size_t(r) * 4u) : sband;

  const int lb = lane >> 3;       // 0..3
  const int lc = (lane & 7) * 8;  // 0, 8, ..., 56

  float acc[kNb];
  float accu[kGlu ? kNb : 1];
  #pragma unroll
  for (int b = 0; b < kNb; ++b) {
    acc[b] = 0.0f;
    if (kGlu) accu[b] = 0.0f;
  }

  for (int it = warp; it < words; it += 8) {
    if (lb < kNb) {
      const uint4 xv = *reinterpret_cast<device const uint4*>(
          x + size_t(lb) * size_t(p.ldx) + size_t(it) * 64u + size_t(lc));
      threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(&xs[warp][lb][lc]);
      xdst[0] = bf16x4_to_h4(uint2(xv.x, xv.y));
      xdst[1] = bf16x4_to_h4(uint2(xv.z, xv.w));
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    {
      const uint4 q = *reinterpret_cast<device const uint4*>(cband + size_t(it) * 512u);
      const uint32_t sw = (*reinterpret_cast<device const uint32_t*>(sband + size_t(it) * 64u)) >> (16 * h);
      const float s0 = float(e4m3_to_h_raw(sw & 0xffu));
      const half4 w0 = decode_e2m1_4(uint16_t(q.x & 0xffffu));
      const half4 w1 = decode_e2m1_4(uint16_t(q.x >> 16));
      const half4 w2 = decode_e2m1_4(uint16_t(q.y & 0xffffu));
      const half4 w3 = decode_e2m1_4(uint16_t(q.y >> 16));
      #pragma unroll
      for (int b = 0; b < kNb; ++b) {
        threadgroup const half4* xb = reinterpret_cast<threadgroup const half4*>(&xs[warp][b][h * 32]);
        const half4 pr = fma(w0, xb[0], fma(w1, xb[1], fma(w2, xb[2], w3 * xb[3])));
        acc[b] = fma(s0, float(pr.x + pr.y) + float(pr.z + pr.w), acc[b]);
      }
      const float s1 = float(e4m3_to_h_raw((sw >> 8) & 0xffu));
      const half4 w4 = decode_e2m1_4(uint16_t(q.z & 0xffffu));
      const half4 w5 = decode_e2m1_4(uint16_t(q.z >> 16));
      const half4 w6 = decode_e2m1_4(uint16_t(q.w & 0xffffu));
      const half4 w7 = decode_e2m1_4(uint16_t(q.w >> 16));
      #pragma unroll
      for (int b = 0; b < kNb; ++b) {
        threadgroup const half4* xb = reinterpret_cast<threadgroup const half4*>(&xs[warp][b][h * 32 + 16]);
        const half4 pr = fma(w4, xb[0], fma(w5, xb[1], fma(w6, xb[2], w7 * xb[3])));
        acc[b] = fma(s1, float(pr.x + pr.y) + float(pr.z + pr.w), acc[b]);
      }
    }

    if (kGlu) {
      const uint4 qu = *reinterpret_cast<device const uint4*>(cuband + size_t(it) * 512u);
      const uint32_t swu = (*reinterpret_cast<device const uint32_t*>(suband + size_t(it) * 64u)) >> (16 * h);
      const float su0 = float(e4m3_to_h_raw(swu & 0xffu));
      const half4 wu0 = decode_e2m1_4(uint16_t(qu.x & 0xffffu));
      const half4 wu1 = decode_e2m1_4(uint16_t(qu.x >> 16));
      const half4 wu2 = decode_e2m1_4(uint16_t(qu.y & 0xffffu));
      const half4 wu3 = decode_e2m1_4(uint16_t(qu.y >> 16));
      #pragma unroll
      for (int b = 0; b < kNb; ++b) {
        threadgroup const half4* xb = reinterpret_cast<threadgroup const half4*>(&xs[warp][b][h * 32]);
        const half4 pr = fma(wu0, xb[0], fma(wu1, xb[1], fma(wu2, xb[2], wu3 * xb[3])));
        accu[b] = fma(su0, float(pr.x + pr.y) + float(pr.z + pr.w), accu[b]);
      }
      const float su1 = float(e4m3_to_h_raw((swu >> 8) & 0xffu));
      const half4 wu4 = decode_e2m1_4(uint16_t(qu.z & 0xffffu));
      const half4 wu5 = decode_e2m1_4(uint16_t(qu.z >> 16));
      const half4 wu6 = decode_e2m1_4(uint16_t(qu.w & 0xffffu));
      const half4 wu7 = decode_e2m1_4(uint16_t(qu.w >> 16));
      #pragma unroll
      for (int b = 0; b < kNb; ++b) {
        threadgroup const half4* xb = reinterpret_cast<threadgroup const half4*>(&xs[warp][b][h * 32 + 16]);
        const half4 pr = fma(wu4, xb[0], fma(wu5, xb[1], fma(wu6, xb[2], wu7 * xb[3])));
        accu[b] = fma(su1, float(pr.x + pr.y) + float(pr.z + pr.w), accu[b]);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  #pragma unroll
  for (int b = 0; b < kNb; ++b) {
    acc[b] += simd_shuffle_xor(acc[b], 16);
    if (kGlu) accu[b] += simd_shuffle_xor(accu[b], 16);
    if (h == 0) {
      part[warp][r][b] = acc[b];
      if (kGlu) partu[warp][r][b] = accu[b];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (warp != 0 || h != 0 || row >= p.n) return;
  const float sg = seg_scale(row, p.seg_end, p.seg_sc) * 256.0f;
  const float su = kGlu ? (seg_scale(row, p.seg_up_end, p.seg_up_sc) * 256.0f) : 1.0f;
  #pragma unroll
  for (int b = 0; b < kNb; ++b) {
    float v = ((part[0][r][b] + part[1][r][b]) + (part[2][r][b] + part[3][r][b]) +
               (part[4][r][b] + part[5][r][b]) + (part[6][r][b] + part[7][r][b])) * sg;
    if (kGlu) {
      const float u = ((partu[0][r][b] + partu[1][r][b]) + (partu[2][r][b] + partu[3][r][b]) +
                       (partu[4][r][b] + partu[5][r][b]) + (partu[6][r][b] + partu[7][r][b])) * su;
      v = (v / (1.0f + exp(-v))) * u;
    }
    const size_t yoff = size_t(b) * size_t(p.ldy) + size_t(row);
    if (p.has_res) {
      const size_t roff = size_t(b) * size_t(p.ld_res) + size_t(row);
      v += p.y_f32 ? reinterpret_cast<device const float*>(residual)[roff]
                   : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[roff]);
    }
    if (!kGlu && kSqRelu) v = apply_sq_relu_clamp(v, p.sq_relu_clamp);
    if (p.y_f32) reinterpret_cast<device float*>(y)[yoff] = v;
    else reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(v);
  }
}

#define DEF_NVFP4_SM(NAME, GLU, NB, SQRELU) \
kernel void NAME(device const uint8_t* codes [[buffer(0)]], \
                 device const uint8_t* scales [[buffer(1)]], \
                 device const uint8_t* codes_up [[buffer(2)]], \
                 device const uint8_t* scales_up [[buffer(3)]], \
                 device const uint16_t* x [[buffer(4)]], \
                 device uint8_t* y [[buffer(5)]], \
                 device const uint8_t* residual [[buffer(6)]], \
                 constant Nvfp4Params& p [[buffer(7)]], \
                 uint tid [[thread_position_in_threadgroup]], \
                 uint bid [[threadgroup_position_in_grid]]) { \
  threadgroup half xs[8][NB][64]; \
  threadgroup float part[8][16][NB]; \
  threadgroup float partu[GLU ? 8 : 1][16][NB]; \
  nvfp4_sm_ks_impl<GLU, NB, SQRELU>(codes, scales, codes_up, scales_up, x, y, residual, p, tid, bid, xs, part, partu); \
}
DEF_NVFP4_SM(nvfp4_t2_lin_k, false, 2, false)
DEF_NVFP4_SM(nvfp4_t3_lin_k, false, 3, false)
DEF_NVFP4_SM(nvfp4_t4_lin_k, false, 4, false)
DEF_NVFP4_SM(nvfp4_t2_sqrelu_k, false, 2, true)
DEF_NVFP4_SM(nvfp4_t3_sqrelu_k, false, 3, true)
DEF_NVFP4_SM(nvfp4_t4_sqrelu_k, false, 4, true)
DEF_NVFP4_SM(nvfp4_t2_glu_k, true, 2, false)
DEF_NVFP4_SM(nvfp4_t3_glu_k, true, 3, false)
DEF_NVFP4_SM(nvfp4_t4_glu_k, true, 4, false)
#undef DEF_NVFP4_SM

// ---- NVFP4 T16 simdgroup_half8x8 -> float8x8 tiled prefill GEMM (M >= 16, split linear / SwiGLU) ----
// Tile: 32 M x 64 N x 32 K, 128 threads (4 SIMD groups: 16 M x 32 N per SIMD group).
// Threadgroup memory union keeps SRAM <= 8 KB (linear) / 10 KB (GLU) for 3-4 TGs/core occupancy.
template <bool kGlu, bool kSqRelu = false>
inline void nvfp4_gemm_sg_impl(device const uint8_t* codes,
                               device const uint8_t* scales,
                               device const uint8_t* codes_up,
                               device const uint8_t* scales_up,
                               device const uint16_t* x,
                               device uint8_t* y,
                               device const uint8_t* residual,
                               constant Nvfp4Params& p,
                               uint tid,
                               uint2 bid,
                               threadgroup half (*xs)[32],
                               threadgroup half (*ws)[32],
                               threadgroup half (*ws_up)[32],
                               threadgroup float (*out_s)[64]) {
  const int warp = int(tid >> 5);   // 0..3
  const int wm = warp >> 1;         // 0..1 (16 M-rows each)
  const int wn = warp & 1;          // 0..1 (32 N-cols each)

  const int m0 = int(bid.y) * 32;
  const int n0 = int(bid.x) * 64;
  const int band0 = n0 >> 4;        // 4 T16 bands of 16 rows = 64 N-rows

  simdgroup_float8x8 acc[2][4];
  simdgroup_float8x8 accu[kGlu ? 2 : 1][kGlu ? 4 : 1];
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 4; ++j) {
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      if (kGlu) accu[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

  const int steps = p.k / 64;  // T16 packs 64 K-elements per 512B chunk -> 2 sub-steps of kBK=32
  for (int st = 0; st < steps; ++st) {
    for (int h = 0; h < 2; ++h) {
      const int k0 = st * 64 + h * 32;
      {
        const int xr = int(tid >> 2);         // 0..31
        const int xc = int(tid & 3) * 8;      // 0, 8, 16, 24
        threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(&xs[xr][xc]);
        if (m0 + xr < p.tokens) {
          const uint4 xv = *reinterpret_cast<device const uint4*>(x + size_t(m0 + xr) * p.ldx + k0 + xc);
          xdst[0] = bf16x4_to_h4(uint2(xv.x, xv.y));
          xdst[1] = bf16x4_to_h4(uint2(xv.z, xv.w));
        } else {
          xdst[0] = half4(0.0h);
          xdst[1] = half4(0.0h);
        }
      }

      if (kGlu) {
        const bool load_up = (tid >= 64u);
        const int local_r = int(tid & 63u);    // 0..63
        const int b_rel = local_r >> 4;        // 0..3
        const int r = local_r & 15;            // 0..15
        const int band = band0 + b_rel;
        const int live_band = (band + 1) * 16 <= p.n ? band : (p.n / 16 - 1);
        device const uint8_t* cb = (load_up ? codes_up : codes) + size_t(live_band) * 8 * p.k + size_t(st) * 512 +
                                   size_t(h * 16 + r) * 16;
        device const uint8_t* sb = (load_up ? scales_up : scales) + size_t(live_band) * p.k + size_t(st) * 64 + r * 4;
        const uint4 q = *reinterpret_cast<device const uint4*>(cb);
        const uint32_t sw = (*reinterpret_cast<device const uint32_t*>(sb)) >> (16 * h);
        const half sh0 = e4m3_to_h_raw(sw & 0xffu);
        const half sh1 = e4m3_to_h_raw((sw >> 8) & 0xffu);
        threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(load_up ? &ws_up[local_r][0] : &ws[local_r][0]);
        dst4[0] = decode_e2m1_4(uint16_t(q.x & 0xffffu)) * sh0;
        dst4[1] = decode_e2m1_4(uint16_t(q.x >> 16)) * sh0;
        dst4[2] = decode_e2m1_4(uint16_t(q.y & 0xffffu)) * sh0;
        dst4[3] = decode_e2m1_4(uint16_t(q.y >> 16)) * sh0;
        dst4[4] = decode_e2m1_4(uint16_t(q.z & 0xffffu)) * sh1;
        dst4[5] = decode_e2m1_4(uint16_t(q.z >> 16)) * sh1;
        dst4[6] = decode_e2m1_4(uint16_t(q.w & 0xffffu)) * sh1;
        dst4[7] = decode_e2m1_4(uint16_t(q.w >> 16)) * sh1;
      } else {
        // All 128 threads dequantize 16 weights each (64 rows x 2 sub-blocks of 16).
        const int local_r = int(tid >> 1);     // 0..63
        const int sub = int(tid & 1u);         // 0 or 1
        const int b_rel = local_r >> 4;        // 0..3
        const int r = local_r & 15;            // 0..15
        const int band = band0 + b_rel;
        const int live_band = (band + 1) * 16 <= p.n ? band : (p.n / 16 - 1);
        device const uint8_t* cb = codes + size_t(live_band) * 8 * p.k + size_t(st) * 512 +
                                   size_t(h * 16 + r) * 16 + size_t(sub) * 8;
        device const uint8_t* sb = scales + size_t(live_band) * p.k + size_t(st) * 64 + r * 4 + h * 2 + sub;
        const uint2 q = *reinterpret_cast<device const uint2*>(cb);
        const half sh = e4m3_to_h_raw(*sb);
        threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(&ws[local_r][sub * 16]);
        dst4[0] = decode_e2m1_4(uint16_t(q.x & 0xffffu)) * sh;
        dst4[1] = decode_e2m1_4(uint16_t(q.x >> 16)) * sh;
        dst4[2] = decode_e2m1_4(uint16_t(q.y & 0xffffu)) * sh;
        dst4[3] = decode_e2m1_4(uint16_t(q.y >> 16)) * sh;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      #pragma unroll
      for (int kk = 0; kk < 32; kk += 8) {
        simdgroup_half8x8 a0, a1;
        simdgroup_load(a0, &xs[wm * 16 + 0][kk], 32);
        simdgroup_load(a1, &xs[wm * 16 + 8][kk], 32);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          simdgroup_half8x8 b;
          simdgroup_load(b, &ws[wn * 32 + j * 8][kk], 32, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(acc[0][j], a0, b, acc[0][j]);
          simdgroup_multiply_accumulate(acc[1][j], a1, b, acc[1][j]);
        }
        if (kGlu) {
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            simdgroup_half8x8 b;
            simdgroup_load(b, &ws_up[wn * 32 + j * 8][kk], 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(accu[0][j], a0, b, accu[0][j]);
            simdgroup_multiply_accumulate(accu[1][j], a1, b, accu[1][j]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 4; ++j) simdgroup_store(acc[i][j], &out_s[wm * 16 + i * 8][wn * 32 + j * 8], 64);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (kGlu) {
    float g_reg[16];
    for (int k = 0; k < 16; ++k) {
      const int idx = int(tid) + k * 128;
      const int mr = idx >> 6, nc = idx & 63;
      const float g = out_s[mr][nc] * (seg_scale(n0 + nc, p.seg_end, p.seg_sc) * 256.0f);
      g_reg[k] = g / (1.0f + exp(-g));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 4; ++j) simdgroup_store(accu[i][j], &out_s[wm * 16 + i * 8][wn * 32 + j * 8], 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = 0; k < 16; ++k) {
      const int idx = int(tid) + k * 128;
      const int mr = idx >> 6, nc = idx & 63;
      const int row = m0 + mr, col = n0 + nc;
      if (row >= p.tokens || col >= p.n) continue;
      float v = g_reg[k] * (out_s[mr][nc] * (seg_scale(col, p.seg_up_end, p.seg_up_sc) * 256.0f));
      const size_t yoff = size_t(row) * p.ldy + col;
      if (p.has_res) {
        const size_t roff = size_t(row) * p.ld_res + col;
        v += p.y_f32 ? reinterpret_cast<device const float*>(residual)[roff]
                     : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[roff]);
      }
      if (p.y_f32) reinterpret_cast<device float*>(y)[yoff] = v;
      else reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(v);
    }
  } else {
    for (int idx = int(tid); idx < 32 * 64; idx += 128) {
      const int mr = idx >> 6, nc = idx & 63;
      const int row = m0 + mr, col = n0 + nc;
      if (row >= p.tokens || col >= p.n) continue;
      float v = out_s[mr][nc] * (seg_scale(col, p.seg_end, p.seg_sc) * 256.0f);
      const size_t yoff = size_t(row) * p.ldy + col;
      if (p.has_res) {
        const size_t roff = size_t(row) * p.ld_res + col;
        v += p.y_f32 ? reinterpret_cast<device const float*>(residual)[roff]
                     : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[roff]);
      }
      if (kSqRelu) v = apply_sq_relu_clamp(v, p.sq_relu_clamp);
      if (p.y_f32) reinterpret_cast<device float*>(y)[yoff] = v;
      else reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(v);
    }
  }
}

kernel void nvfp4_gemm_sg_lin_k(device const uint8_t* codes [[buffer(0)]],
                                device const uint8_t* scales [[buffer(1)]],
                                device const uint8_t* codes_up [[buffer(2)]],
                                device const uint8_t* scales_up [[buffer(3)]],
                                device const uint16_t* x [[buffer(4)]],
                                device uint8_t* y [[buffer(5)]],
                                device const uint8_t* residual [[buffer(6)]],
                                constant Nvfp4Params& p [[buffer(7)]],
                                uint2 tid2 [[thread_position_in_threadgroup]],
                                uint2 bid [[threadgroup_position_in_grid]]) {
  threadgroup union {
    struct {
      half xs[32][32];
      half ws[64][32];
    } ld;
    float out_s[32][64];
  } sm;
  nvfp4_gemm_sg_impl<false, false>(codes, scales, codes_up, scales_up, x, y, residual, p, tid2.x, bid,
                                   sm.ld.xs, sm.ld.ws, sm.ld.ws, sm.out_s);
}

kernel void nvfp4_gemm_sg_sqrelu_k(device const uint8_t* codes [[buffer(0)]],
                                   device const uint8_t* scales [[buffer(1)]],
                                   device const uint8_t* codes_up [[buffer(2)]],
                                   device const uint8_t* scales_up [[buffer(3)]],
                                   device const uint16_t* x [[buffer(4)]],
                                   device uint8_t* y [[buffer(5)]],
                                   device const uint8_t* residual [[buffer(6)]],
                                   constant Nvfp4Params& p [[buffer(7)]],
                                   uint2 tid2 [[thread_position_in_threadgroup]],
                                   uint2 bid [[threadgroup_position_in_grid]]) {
  threadgroup union {
    struct {
      half xs[32][32];
      half ws[64][32];
    } ld;
    float out_s[32][64];
  } sm;
  nvfp4_gemm_sg_impl<false, true>(codes, scales, codes_up, scales_up, x, y, residual, p, tid2.x, bid,
                                  sm.ld.xs, sm.ld.ws, sm.ld.ws, sm.out_s);
}

kernel void nvfp4_gemm_sg_glu_k(device const uint8_t* codes [[buffer(0)]],
                                device const uint8_t* scales [[buffer(1)]],
                                device const uint8_t* codes_up [[buffer(2)]],
                                device const uint8_t* scales_up [[buffer(3)]],
                                device const uint16_t* x [[buffer(4)]],
                                device uint8_t* y [[buffer(5)]],
                                device const uint8_t* residual [[buffer(6)]],
                                constant Nvfp4Params& p [[buffer(7)]],
                                uint2 tid2 [[thread_position_in_threadgroup]],
                                uint2 bid [[threadgroup_position_in_grid]]) {
  threadgroup union {
    struct {
      half xs[32][32];
      half ws[64][32];
      half ws_up[64][32];
    } ld;
    float out_s[32][64];
  } sm;
  nvfp4_gemm_sg_impl<true, false>(codes, scales, codes_up, scales_up, x, y, residual, p, tid2.x, bid,
                                  sm.ld.xs, sm.ld.ws, sm.ld.ws_up, sm.out_s);
}

// High-throughput 64x128x32 NVFP4 T16 prefill GEMM (8 simdgroups = 256 threads, 2x4 grid, 32x32/simdgroup).
// Threadgroup memory: 15 KB padded union (5 KB xs[64][40] + 10 KB ws[128][40], or 8 KB out_s) -> 2 TGs/core,
// zero 32-bank TG conflicts, pure-ALU decode, and K-tile register prefetch overlapping global loads with MMA.
// Grid: (ceil(n / 128), ceil(tokens / 64)), TG: 256.
template <bool kSqRelu>
inline void nvfp4_gemm_sg64x128_lin_impl(device const uint8_t* codes,
                                         device const uint8_t* scales,
                                         device const uint16_t* x,
                                         device uint8_t* y,
                                         constant Nvfp4Params& p,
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
  const int band0 = n0 >> 4;        // 8 T16 bands of 16 rows = 128 N-rows

  simdgroup_float8x8 acc[4][4];
  #pragma unroll
  for (int i = 0; i < 4; ++i)
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  // 256 threads load 64x32 BF16 X (1 uint4/thread) and dequantize 128x32 NVFP4 W (1 uint2 = 16 weights/thread).
  const int xr = int(tid >> 2);       // 0..63
  const int xc = int(tid & 3) * 8;    // 0, 8, 16, 24
  const bool valid_x = (m0 + xr < p.tokens);
  device const uint16_t* xp = x + size_t(m0 + xr) * size_t(p.ldx) + size_t(xc);
  threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(&xs[xr][xc]);

  const int local_r = int(tid >> 1);  // 0..127
  const int sub = int(tid & 1u);      // 0 or 1 (16-elem sub-block within kBK=32)
  const int b_rel = local_r >> 4;     // 0..7
  const int r = local_r & 15;         // 0..15
  const int band = band0 + b_rel;
  const bool valid_w = ((band + 1) * 16 <= p.n);
  device const uint8_t* cb_base = codes + size_t(band) * 8u * size_t(p.k) + size_t(r) * 16u + size_t(sub) * 8u;
  device const uint8_t* sb_base = scales + size_t(band) * size_t(p.k) + size_t(r) * 4u + size_t(sub);
  threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(&ws[local_r][sub * 16]);

  const int k_steps = p.k / 32;  // 2 sub-steps of kBK=32 per 512B T16 chunk
  uint4 px = uint4(0u);
  uint2 pq = uint2(0u);
  uint8_t ps = 0u;
  if (k_steps > 0) {
    if (valid_x) px = *reinterpret_cast<device const uint4*>(xp);
    if (valid_w) {
      pq = *reinterpret_cast<device const uint2*>(cb_base);
      ps = *sb_base;
    }
  }

  for (int step = 0; step < k_steps; ++step) {
    if (valid_x) {
      xdst[0] = bf16x4_to_h4(uint2(px.x, px.y));
      xdst[1] = bf16x4_to_h4(uint2(px.z, px.w));
    } else {
      xdst[0] = half4(0.0h);
      xdst[1] = half4(0.0h);
    }
    if (valid_w) {
      const half sh = e4m3_to_h_raw(ps);
      dst4[0] = decode_e2m1_4(uint16_t(pq.x & 0xffffu)) * sh;
      dst4[1] = decode_e2m1_4(uint16_t(pq.x >> 16)) * sh;
      dst4[2] = decode_e2m1_4(uint16_t(pq.y & 0xffffu)) * sh;
      dst4[3] = decode_e2m1_4(uint16_t(pq.y >> 16)) * sh;
    } else {
      dst4[0] = half4(0.0h);
      dst4[1] = half4(0.0h);
      dst4[2] = half4(0.0h);
      dst4[3] = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int next_step = step + 1;
    if (next_step < k_steps) {
      if (valid_x) px = *reinterpret_cast<device const uint4*>(xp + size_t(next_step) * 32u);
      if (valid_w) {
        pq = *reinterpret_cast<device const uint2*>(cb_base + size_t(next_step) * 256u);
        ps = *(sb_base + size_t(next_step >> 1) * 64u + size_t(next_step & 1) * 2u);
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

  // Four 16x128 epilogue phases (8 KB out_s fits inside the 12 KB xs/ws union).
  const int mr_base = int(tid >> 7);
  const int nc_fixed = int(tid & 127u);
  const int col_fixed = n0 + nc_fixed;
  const float sg_fixed = (col_fixed < p.n) ? (seg_scale(col_fixed, p.seg_end, p.seg_sc) * 256.0f) : 0.0f;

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

    if (col_fixed < p.n) {
      const int m_off = m0 + m_blk * 16;
      for (int mr = mr_base; mr < 16; mr += 2) {
        const int row = m_off + mr;
        if (row >= p.tokens) continue;
        float v = out_s[mr][nc_fixed] * sg_fixed;
        if (kSqRelu) v = apply_sq_relu_clamp(v, p.sq_relu_clamp);
        reinterpret_cast<device uint16_t*>(y)[size_t(row) * p.ldy + col_fixed] = f32_to_bf16(v);
      }
    }
    if (m_blk < 3) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void nvfp4_gemm_sg64x128_lin_k(device const uint8_t* codes [[buffer(0)]],
                                      device const uint8_t* scales [[buffer(1)]],
                                      device const uint8_t* codes_up [[buffer(2)]],
                                      device const uint8_t* scales_up [[buffer(3)]],
                                      device const uint16_t* x [[buffer(4)]],
                                      device uint8_t* y [[buffer(5)]],
                                      device const uint8_t* residual [[buffer(6)]],
                                      constant Nvfp4Params& p [[buffer(7)]],
                                      uint2 tid2 [[thread_position_in_threadgroup]],
                                      uint2 bid [[threadgroup_position_in_grid]]) {
  (void)codes_up; (void)scales_up; (void)residual;
  threadgroup union {
    struct {
      half xs[64][40];
      half ws[128][40];
    } ld;
    float out_s[16][128];
  } sm;
  nvfp4_gemm_sg64x128_lin_impl<false>(codes, scales, x, y, p, tid2.x, bid, sm.ld.xs, sm.ld.ws, sm.out_s);
}

kernel void nvfp4_gemm_sg64x128_sqrelu_k(device const uint8_t* codes [[buffer(0)]],
                                         device const uint8_t* scales [[buffer(1)]],
                                         device const uint8_t* codes_up [[buffer(2)]],
                                         device const uint8_t* scales_up [[buffer(3)]],
                                         device const uint16_t* x [[buffer(4)]],
                                         device uint8_t* y [[buffer(5)]],
                                         device const uint8_t* residual [[buffer(6)]],
                                         constant Nvfp4Params& p [[buffer(7)]],
                                         uint2 tid2 [[thread_position_in_threadgroup]],
                                         uint2 bid [[threadgroup_position_in_grid]]) {
  (void)codes_up; (void)scales_up; (void)residual;
  threadgroup union {
    struct {
      half xs[64][40];
      half ws[128][40];
    } ld;
    float out_s[16][128];
  } sm;
  nvfp4_gemm_sg64x128_lin_impl<true>(codes, scales, x, y, p, tid2.x, bid, sm.ld.xs, sm.ld.ws, sm.out_s);
}

// Skinny-M NVFP4 x BF16 4-warp K-split hardware MMA GEMM (8 M x 16 N x 32 K, 128 threads = 4 warps, 7.5 KB SRAM).
// Zero cross-warp barriers in the K loop, padded 40-half stride (zero 32-bank conflicts), constant-cache decode_e2m1_4.
template <bool kGlu, bool kSqRelu = false>
inline void nvfp4_gemm8x16_ks4_impl(device const uint8_t* codes,
                                    device const uint8_t* scales,
                                    device const uint8_t* codes_up,
                                    device const uint8_t* scales_up,
                                    device const uint16_t* x,
                                    device uint8_t* y,
                                    device const uint8_t* residual,
                                    constant Nvfp4Params& p,
                                    uint tid,
                                    uint2 bid,
                                    threadgroup half (*xs)[8][32],
                                    threadgroup half (*ws)[16][32],
                                    threadgroup float (*part)[8][16]) {
  const int warp = int(tid >> 5);   // 0..3 K-slice
  const int lane = int(tid & 31u);  // 0..31
  const int m0 = int(bid.y) * 8;
  const int n0 = int(bid.x) * 16;
  const int band = n0 >> 4;
  if (n0 >= p.n) return;

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 accu0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 accu1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const int xr = lane >> 2;         // 0..7
  const int xc = (lane & 3) * 8;    // 0, 8, 16, 24
  const bool valid_x = (m0 + xr) < p.tokens;
  threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(&xs[warp][xr][xc]);

  const int r = lane >> 1;          // 0..15
  const int sub = lane & 1;         // 0 or 1
  threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(&ws[warp][r][sub * 16]);

  const int steps = p.k / 64;
  const size_t c_band_base = size_t(band) * 8u * size_t(p.k);
  const size_t s_band_base = size_t(band) * size_t(p.k);
  for (int st = warp; st < steps; st += 4) {
    for (int h = 0; h < 2; ++h) {
      const int k0 = st * 64 + h * 32;
      if (valid_x) {
        const uint4 xv = *reinterpret_cast<device const uint4*>(x + size_t(m0 + xr) * size_t(p.ldx) + size_t(k0 + xc));
        xdst[0] = half4(half(as_type<float>(xv.x << 16)), half(as_type<float>(xv.x & 0xffff0000u)),
                        half(as_type<float>(xv.y << 16)), half(as_type<float>(xv.y & 0xffff0000u)));
        xdst[1] = half4(half(as_type<float>(xv.z << 16)), half(as_type<float>(xv.z & 0xffff0000u)),
                        half(as_type<float>(xv.w << 16)), half(as_type<float>(xv.w & 0xffff0000u)));
      } else {
        xdst[0] = half4(0.0h);
        xdst[1] = half4(0.0h);
      }

      const size_t c_off = c_band_base + size_t(st) * 512u + size_t(h * 16 + r) * 16u + size_t(sub) * 8u;
      const size_t s_off = s_band_base + size_t(st) * 64u + size_t(r) * 4u + size_t(h * 2 + sub);
      {
        const uint2 q = *reinterpret_cast<device const uint2*>(codes + c_off);
        const half sh = e4m3_to_h_raw(scales[s_off]);
        wdst[0] = decode_e2m1_4(uint16_t(q.x & 0xffffu)) * sh;
        wdst[1] = decode_e2m1_4(uint16_t(q.x >> 16)) * sh;
        wdst[2] = decode_e2m1_4(uint16_t(q.y & 0xffffu)) * sh;
        wdst[3] = decode_e2m1_4(uint16_t(q.y >> 16)) * sh;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      #pragma unroll
      for (int kk = 0; kk < 32; kk += 8) {
        simdgroup_half8x8 a, b0, b1;
        simdgroup_load(a, &xs[warp][0][kk], 32);
        simdgroup_load(b0, &ws[warp][0][kk], 32, ulong2(0, 0), true);
        simdgroup_load(b1, &ws[warp][8][kk], 32, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc0, a, b0, acc0);
        simdgroup_multiply_accumulate(acc1, a, b1, acc1);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      if (kGlu) {
        const uint2 qu = *reinterpret_cast<device const uint2*>(codes_up + c_off);
        const half shu = e4m3_to_h_raw(scales_up[s_off]);
        wdst[0] = decode_e2m1_4(uint16_t(qu.x & 0xffffu)) * shu;
        wdst[1] = decode_e2m1_4(uint16_t(qu.x >> 16)) * shu;
        wdst[2] = decode_e2m1_4(uint16_t(qu.y & 0xffffu)) * shu;
        wdst[3] = decode_e2m1_4(uint16_t(qu.y >> 16)) * shu;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
          simdgroup_half8x8 a, b0, b1;
          simdgroup_load(a, &xs[warp][0][kk], 32);
          simdgroup_load(b0, &ws[warp][0][kk], 32, ulong2(0, 0), true);
          simdgroup_load(b1, &ws[warp][8][kk], 32, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(accu0, a, b0, accu0);
          simdgroup_multiply_accumulate(accu1, a, b1, accu1);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_store(acc0, &part[warp][0][0], 16);
  simdgroup_store(acc1, &part[warp][0][8], 16);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int mr = int(tid >> 4);   // 0..7
  const int nc = int(tid & 15u);  // 0..15
  const int row = m0 + mr;
  const int col = n0 + nc;
  const float g_sum = (part[0][mr][nc] + part[1][mr][nc]) + (part[2][mr][nc] + part[3][mr][nc]);

  if (kGlu) {
    const float g = g_sum * (seg_scale(col, p.seg_end, p.seg_sc) * 256.0f);
    const float g_silu = g / (1.0f + exp(-g));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(accu0, &part[warp][0][0], 16);
    simdgroup_store(accu1, &part[warp][0][8], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row < p.tokens && col < p.n) {
      const float u_sum = (part[0][mr][nc] + part[1][mr][nc]) + (part[2][mr][nc] + part[3][mr][nc]);
      float v = g_silu * (u_sum * (seg_scale(col, p.seg_up_end, p.seg_up_sc) * 256.0f));
      const size_t yoff = size_t(row) * size_t(p.ldy) + size_t(col);
      if (p.has_res) {
        const size_t roff = size_t(row) * size_t(p.ld_res) + size_t(col);
        v += p.y_f32 ? reinterpret_cast<device const float*>(residual)[roff]
                     : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[roff]);
      }
      if (p.y_f32) reinterpret_cast<device float*>(y)[yoff] = v;
      else reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(v);
    }
  } else {
    if (row < p.tokens && col < p.n) {
      float v = g_sum * (seg_scale(col, p.seg_end, p.seg_sc) * 256.0f);
      const size_t yoff = size_t(row) * size_t(p.ldy) + size_t(col);
      if (p.has_res) {
        const size_t roff = size_t(row) * size_t(p.ld_res) + size_t(col);
        v += p.y_f32 ? reinterpret_cast<device const float*>(residual)[roff]
                     : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[roff]);
      }
      if (kSqRelu) v = apply_sq_relu_clamp(v, p.sq_relu_clamp);
      if (p.y_f32) reinterpret_cast<device float*>(y)[yoff] = v;
      else reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(v);
    }
  }
}

kernel void nvfp4_gemm8x16_ks4_lin_k(device const uint8_t* codes [[buffer(0)]],
                                 device const uint8_t* scales [[buffer(1)]],
                                 device const uint8_t* codes_up [[buffer(2)]],
                                 device const uint8_t* scales_up [[buffer(3)]],
                                 device const uint16_t* x [[buffer(4)]],
                                 device uint8_t* y [[buffer(5)]],
                                 device const uint8_t* residual [[buffer(6)]],
                                 constant Nvfp4Params& p [[buffer(7)]],
                                 uint2 tid2 [[thread_position_in_threadgroup]],
                                 uint2 bid [[threadgroup_position_in_grid]]) {
  threadgroup union {
    struct {
      half xs[4][8][32];
      half ws[4][16][32];
    } ld;
    float part[4][8][16];
  } sm;
  nvfp4_gemm8x16_ks4_impl<false, false>(codes, scales, codes_up, scales_up, x, y, residual, p, tid2.x, bid,
                                        sm.ld.xs, sm.ld.ws, sm.part);
}

kernel void nvfp4_gemm8x16_ks4_sqrelu_k(device const uint8_t* codes [[buffer(0)]],
                                        device const uint8_t* scales [[buffer(1)]],
                                        device const uint8_t* codes_up [[buffer(2)]],
                                        device const uint8_t* scales_up [[buffer(3)]],
                                        device const uint16_t* x [[buffer(4)]],
                                        device uint8_t* y [[buffer(5)]],
                                        device const uint8_t* residual [[buffer(6)]],
                                        constant Nvfp4Params& p [[buffer(7)]],
                                        uint2 tid2 [[thread_position_in_threadgroup]],
                                        uint2 bid [[threadgroup_position_in_grid]]) {
  threadgroup union {
    struct {
      half xs[4][8][32];
      half ws[4][16][32];
    } ld;
    float part[4][8][16];
  } sm;
  nvfp4_gemm8x16_ks4_impl<false, true>(codes, scales, codes_up, scales_up, x, y, residual, p, tid2.x, bid,
                                       sm.ld.xs, sm.ld.ws, sm.part);
}

kernel void nvfp4_gemm8x16_ks4_glu_k(device const uint8_t* codes [[buffer(0)]],
                                 device const uint8_t* scales [[buffer(1)]],
                                 device const uint8_t* codes_up [[buffer(2)]],
                                 device const uint8_t* scales_up [[buffer(3)]],
                                 device const uint16_t* x [[buffer(4)]],
                                 device uint8_t* y [[buffer(5)]],
                                 device const uint8_t* residual [[buffer(6)]],
                                 constant Nvfp4Params& p [[buffer(7)]],
                                 uint2 tid2 [[thread_position_in_threadgroup]],
                                 uint2 bid [[threadgroup_position_in_grid]]) {
  threadgroup union {
    struct {
      half xs[4][8][32];
      half ws[4][16][32];
    } ld;
    float part[4][8][16];
  } sm;
  nvfp4_gemm8x16_ks4_impl<true, false>(codes, scales, codes_up, scales_up, x, y, residual, p, tid2.x, bid,
                                       sm.ld.xs, sm.ld.ws, sm.part);
}

// ---- FP8 E4M3FN batched GEMV/GEMM ----
struct Fp8Params {
  int32_t n;
  int32_t k;
  int32_t ldx;
  int32_t ldy;
  int32_t ld_res;
  int32_t tokens;
  int32_t y_f32;
  int32_t has_res;
  int32_t glu;
  int32_t has_row_scale;
  float sq_relu_clamp;
  int32_t pad1;
  int4 seg_end;
  float4 seg_sc;
  int4 seg_up_end;
  float4 seg_up_sc;
};

// Fast 4-rows/warp FP8 E4M3 x BF16 decode GEMV for 1..4 tokens (zero SRAM, register bit-shift E4M3 -> half4,
// uint4 16B loads, weight reuse across tokens in spec verify, * 256.0f folded at epilogue).
// Grid: (ceil(n / 16), ceil(tokens / 4)), TG: 128 (4 SIMD groups = 16 rows/TG).
template <int kTok>
inline void fp8_4r_impl(device const uint8_t* w,
                        device const float* row_sc,
                        device const uint16_t* x,
                        device uint8_t* y,
                        device const uint8_t* residual,
                        constant Fp8Params& p,
                        uint tid,
                        uint2 bid) {
  const int warp = int(tid >> 5);
  const int lane = int(tid & 31u);
  const int row0 = (int(bid.x) * 4 + warp) * 4;
  const int t0 = (kTok == 1 || kTok == 2) ? 0 : int(bid.y) * 4;
  const int nb = (kTok == 1) ? 1 : ((kTok == 2) ? 2 : min(4, p.tokens - t0));
  if (row0 >= p.n || nb <= 0) return;
  const int nrows = min(4, p.n - row0);

  const int n16 = p.k >> 4;
  device const uint4* w0 = reinterpret_cast<device const uint4*>(w + size_t(row0) * size_t(p.k));
  const size_t rstride = size_t(n16);
  const int kMaxB = (kTok == 1) ? 1 : ((kTok == 2) ? 2 : 4);
  const size_t o1 = (nrows > 1) ? rstride : 0u;
  const size_t o2 = (nrows > 2) ? (rstride * 2u) : 0u;
  const size_t o3 = (nrows > 3) ? (rstride * 3u) : 0u;
  float acc[4][kMaxB];
  #pragma unroll
  for (int r = 0; r < 4; ++r)
    #pragma unroll
    for (int b = 0; b < kMaxB; ++b) acc[r][b] = 0.0f;

  for (int v = lane; v < n16; v += 32) {
    const int c0 = v << 4;
    half4 vx0[kMaxB], vx1[kMaxB], vx2[kMaxB], vx3[kMaxB];
    #pragma unroll
    for (int b = 0; b < kMaxB; ++b) {
      if (kTok == 0 && b >= nb) break;
      device const uint16_t* xb = x + size_t(t0 + b) * size_t(p.ldx) + c0;
      const uint4 x0 = *reinterpret_cast<device const uint4*>(xb);
      const uint4 x1 = *reinterpret_cast<device const uint4*>(xb + 8);
      vx0[b] = bf16x4_to_h4(uint2(x0.x, x0.y));
      vx1[b] = bf16x4_to_h4(uint2(x0.z, x0.w));
      vx2[b] = bf16x4_to_h4(uint2(x1.x, x1.y));
      vx3[b] = bf16x4_to_h4(uint2(x1.z, x1.w));
    }
    const uint4 q0 = w0[v];
    const uint4 q1 = w0[o1 + v];
    const uint4 q2 = w0[o2 + v];
    const uint4 q3 = w0[o3 + v];
    const uint4 qs[4] = {q0, q1, q2, q3};
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const uint4 q = qs[r];
      const half4 d0 = e4m3x4_to_h4_raw(q.x);
      const half4 d1 = e4m3x4_to_h4_raw(q.y);
      const half4 d2 = e4m3x4_to_h4_raw(q.z);
      const half4 d3 = e4m3x4_to_h4_raw(q.w);
      #pragma unroll
      for (int b = 0; b < kMaxB; ++b) {
        if (kTok == 0 && b >= nb) break;
        const half4 pr = fma(d0, vx0[b], fma(d1, vx1[b], fma(d2, vx2[b], d3 * vx3[b])));
        acc[r][b] += float(pr.x + pr.y) + float(pr.z + pr.w);
      }
    }
  }
  for (int r = 0; r < 4; ++r) {
    if (r >= nrows) break;
    const int row = row0 + r;
    const float sg = (p.has_row_scale ? row_sc[row] : seg_scale(row, p.seg_end, p.seg_sc)) * 256.0f;
    for (int b = 0; b < kMaxB; ++b) {
      if (kTok == 0 && b >= nb) break;
      const float s = simd_sum(acc[r][b]);
      if (lane == 0) {
        float val = s * sg;
        const size_t yoff = size_t(t0 + b) * size_t(p.ldy) + size_t(row);
        if (p.has_res) {
          const size_t roff = size_t(t0 + b) * size_t(p.ld_res) + size_t(row);
          val += p.y_f32 ? reinterpret_cast<device const float*>(residual)[roff]
                         : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[roff]);
        }
        val = apply_sq_relu_clamp(val, p.sq_relu_clamp);
        if (p.y_f32) reinterpret_cast<device float*>(y)[yoff] = val;
        else reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(val);
      }
    }
  }
}

kernel void fp8_4r_t1_k(device const uint8_t* w [[buffer(0)]],
                        device const uint8_t* w_up [[buffer(1)]],
                        device const float* row_sc [[buffer(2)]],
                        device const float* row_sc_up [[buffer(3)]],
                        device const uint16_t* x [[buffer(4)]],
                        device uint8_t* y [[buffer(5)]],
                        device const uint8_t* residual [[buffer(6)]],
                        constant Fp8Params& p [[buffer(7)]],
                        uint2 tid2 [[thread_position_in_threadgroup]],
                        uint2 bid [[threadgroup_position_in_grid]]) {
  (void)w_up; (void)row_sc_up;
  fp8_4r_impl<1>(w, row_sc, x, y, residual, p, tid2.x, bid);
}

kernel void fp8_4r_t2_k(device const uint8_t* w [[buffer(0)]],
                        device const uint8_t* w_up [[buffer(1)]],
                        device const float* row_sc [[buffer(2)]],
                        device const float* row_sc_up [[buffer(3)]],
                        device const uint16_t* x [[buffer(4)]],
                        device uint8_t* y [[buffer(5)]],
                        device const uint8_t* residual [[buffer(6)]],
                        constant Fp8Params& p [[buffer(7)]],
                        uint2 tid2 [[thread_position_in_threadgroup]],
                        uint2 bid [[threadgroup_position_in_grid]]) {
  (void)w_up; (void)row_sc_up;
  fp8_4r_impl<2>(w, row_sc, x, y, residual, p, tid2.x, bid);
}

kernel void fp8_4r_tn_k(device const uint8_t* w [[buffer(0)]],
                        device const uint8_t* w_up [[buffer(1)]],
                        device const float* row_sc [[buffer(2)]],
                        device const float* row_sc_up [[buffer(3)]],
                        device const uint16_t* x [[buffer(4)]],
                        device uint8_t* y [[buffer(5)]],
                        device const uint8_t* residual [[buffer(6)]],
                        constant Fp8Params& p [[buffer(7)]],
                        uint2 tid2 [[thread_position_in_threadgroup]],
                        uint2 bid [[threadgroup_position_in_grid]]) {
  (void)w_up; (void)row_sc_up;
  fp8_4r_impl<0>(w, row_sc, x, y, residual, p, tid2.x, bid);
}

// Fast 2-rows/warp FP8 E4M3 x BF16 decode GEMV for medium N (512 < N <= 4096) to saturate 64 GPU cores.
// Grid: (ceil(n / 8), 1), TG: 128 (4 SIMD groups = 8 rows/TG -> 2x more TGs/core, half the register pressure).
template <int kTok>
inline void fp8_2r_impl(device const uint8_t* w,
                        device const float* row_sc,
                        device const uint16_t* x,
                        device uint8_t* y,
                        device const uint8_t* residual,
                        constant Fp8Params& p,
                        uint tid,
                        uint2 bid) {
  const int warp = int(tid >> 5);
  const int lane = int(tid & 31u);
  const int row0 = (int(bid.x) * 4 + warp) * 2;
  if (row0 >= p.n) return;
  const int nrows = min(2, p.n - row0);

  const int n16 = p.k >> 4;
  device const uint4* w0 = reinterpret_cast<device const uint4*>(w + size_t(row0) * size_t(p.k));
  const size_t o1 = (nrows > 1) ? size_t(n16) : 0u;
  float acc[2][kTok];
  #pragma unroll
  for (int r = 0; r < 2; ++r)
    #pragma unroll
    for (int b = 0; b < kTok; ++b) acc[r][b] = 0.0f;

  for (int v = lane; v < n16; v += 32) {
    const int c0 = v << 4;
    half4 vx0[kTok], vx1[kTok], vx2[kTok], vx3[kTok];
    #pragma unroll
    for (int b = 0; b < kTok; ++b) {
      device const uint16_t* xb = x + size_t(b) * size_t(p.ldx) + c0;
      const uint4 x0 = *reinterpret_cast<device const uint4*>(xb);
      const uint4 x1 = *reinterpret_cast<device const uint4*>(xb + 8);
      vx0[b] = bf16x4_to_h4(uint2(x0.x, x0.y));
      vx1[b] = bf16x4_to_h4(uint2(x0.z, x0.w));
      vx2[b] = bf16x4_to_h4(uint2(x1.x, x1.y));
      vx3[b] = bf16x4_to_h4(uint2(x1.z, x1.w));
    }
    const uint4 q0 = w0[v];
    const uint4 q1 = w0[o1 + v];
    const uint4 qs[2] = {q0, q1};
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint4 q = qs[r];
      const half4 d0 = e4m3x4_to_h4_raw(q.x);
      const half4 d1 = e4m3x4_to_h4_raw(q.y);
      const half4 d2 = e4m3x4_to_h4_raw(q.z);
      const half4 d3 = e4m3x4_to_h4_raw(q.w);
      #pragma unroll
      for (int b = 0; b < kTok; ++b) {
        const half4 pr = fma(d0, vx0[b], fma(d1, vx1[b], fma(d2, vx2[b], d3 * vx3[b])));
        acc[r][b] += float(pr.x + pr.y) + float(pr.z + pr.w);
      }
    }
  }
  for (int r = 0; r < nrows; ++r) {
    const int row = row0 + r;
    const float sg = (p.has_row_scale ? row_sc[row] : seg_scale(row, p.seg_end, p.seg_sc)) * 256.0f;
    #pragma unroll
    for (int b = 0; b < kTok; ++b) {
      const float s = simd_sum(acc[r][b]);
      if (lane == 0) {
        float val = s * sg;
        const size_t yoff = size_t(b) * size_t(p.ldy) + size_t(row);
        if (p.has_res) {
          const size_t roff = size_t(b) * size_t(p.ld_res) + size_t(row);
          val += p.y_f32 ? reinterpret_cast<device const float*>(residual)[roff]
                         : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[roff]);
        }
        val = apply_sq_relu_clamp(val, p.sq_relu_clamp);
        if (p.y_f32) reinterpret_cast<device float*>(y)[yoff] = val;
        else reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(val);
      }
    }
  }
}

kernel void fp8_2r_t1_k(device const uint8_t* w [[buffer(0)]],
                        device const uint8_t* w_up [[buffer(1)]],
                        device const float* row_sc [[buffer(2)]],
                        device const float* row_sc_up [[buffer(3)]],
                        device const uint16_t* x [[buffer(4)]],
                        device uint8_t* y [[buffer(5)]],
                        device const uint8_t* residual [[buffer(6)]],
                        constant Fp8Params& p [[buffer(7)]],
                        uint2 tid2 [[thread_position_in_threadgroup]],
                        uint2 bid [[threadgroup_position_in_grid]]) {
  (void)w_up; (void)row_sc_up;
  fp8_2r_impl<1>(w, row_sc, x, y, residual, p, tid2.x, bid);
}

kernel void fp8_2r_t2_k(device const uint8_t* w [[buffer(0)]],
                        device const uint8_t* w_up [[buffer(1)]],
                        device const float* row_sc [[buffer(2)]],
                        device const float* row_sc_up [[buffer(3)]],
                        device const uint16_t* x [[buffer(4)]],
                        device uint8_t* y [[buffer(5)]],
                        device const uint8_t* residual [[buffer(6)]],
                        constant Fp8Params& p [[buffer(7)]],
                        uint2 tid2 [[thread_position_in_threadgroup]],
                        uint2 bid [[threadgroup_position_in_grid]]) {
  (void)w_up; (void)row_sc_up;
  fp8_2r_impl<2>(w, row_sc, x, y, residual, p, tid2.x, bid);
}

// Full groups of four SIMD groups with per-row scales and no residual.
template <int K, int kTok, bool F32, int Rows>
kernel void fp8_fixed_impl(device const uint8_t* w [[buffer(0)]],
                               device const uint8_t* w_up [[buffer(1)]],
                               device const float* row_sc [[buffer(2)]],
                               device const float* row_sc_up [[buffer(3)]],
                               device const uint16_t* x [[buffer(4)]],
                               device uint8_t* y [[buffer(5)]],
                               device const uint8_t* residual [[buffer(6)]],
                               constant Fp8Params& p [[buffer(7)]],
                               uint2 tid2 [[thread_position_in_threadgroup]],
                               uint2 bid [[threadgroup_position_in_grid]]) {
  (void)w_up; (void)row_sc_up; (void)residual;
  const uint tid = tid2.x;
  const int warp = int(tid >> 5);
  const int lane = int(tid & 31u);
  const int row0 = (int(bid.x) * 4 + warp) * Rows;
  constexpr int n16 = K / 16;
  device const uint4* w0 = reinterpret_cast<device const uint4*>(w) + size_t(row0) * n16;
  float acc[Rows][kTok];
  #pragma unroll
  for (int r = 0; r < Rows; ++r)
    #pragma unroll
    for (int b = 0; b < kTok; ++b) acc[r][b] = 0.0f;

  #pragma unroll
  for (int v = lane; v < n16; v += 32) {
    const int c0 = v << 4;
    half4 vx0[kTok], vx1[kTok], vx2[kTok], vx3[kTok];
    #pragma unroll
    for (int b = 0; b < kTok; ++b) {
      device const uint16_t* xb = x + size_t(b) * size_t(p.ldx) + c0;
      const uint4 x0 = *reinterpret_cast<device const uint4*>(xb);
      const uint4 x1 = *reinterpret_cast<device const uint4*>(xb + 8);
      vx0[b] = bf16x4_to_h4(uint2(x0.x, x0.y));
      vx1[b] = bf16x4_to_h4(uint2(x0.z, x0.w));
      vx2[b] = bf16x4_to_h4(uint2(x1.x, x1.y));
      vx3[b] = bf16x4_to_h4(uint2(x1.z, x1.w));
    }
    uint4 qs[Rows];
    #pragma unroll
    for (int r = 0; r < Rows; ++r) qs[r] = w0[r * n16 + v];
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
      const uint4 q = qs[r];
      const half4 d0 = e4m3x4_to_h4_raw(q.x);
      const half4 d1 = e4m3x4_to_h4_raw(q.y);
      const half4 d2 = e4m3x4_to_h4_raw(q.z);
      const half4 d3 = e4m3x4_to_h4_raw(q.w);
      #pragma unroll
      for (int b = 0; b < kTok; ++b) {
        const half4 pr = fma(d0, vx0[b], fma(d1, vx1[b], fma(d2, vx2[b], d3 * vx3[b])));
        acc[r][b] += float(pr.x + pr.y) + float(pr.z + pr.w);
      }
    }
  }
  #pragma unroll
  for (int r = 0; r < Rows; ++r) {
    const int row = row0 + r;
    const float sg = row_sc[row] * 256.0f;
    #pragma unroll
    for (int b = 0; b < kTok; ++b) {
      const float s = simd_sum(acc[r][b]);
      if (lane == 0) {
        const float val = apply_sq_relu_clamp(s * sg, p.sq_relu_clamp);
        if (F32) reinterpret_cast<device float*>(y)[size_t(b) * p.ldy + row] = val;
        else reinterpret_cast<device uint16_t*>(y)[size_t(b) * p.ldy + row] = f32_to_bf16(val);
      }
    }
  }
}

#define DEF_FP8_FIXED(NAME, WIDTH, TOKENS, F32, ROWS) \
template [[host_name(NAME)]] \
kernel void fp8_fixed_impl<WIDTH, TOKENS, F32, ROWS>( \
    device const uint8_t*, device const uint8_t*, device const float*, device const float*, \
    device const uint16_t*, device uint8_t*, device const uint8_t*, constant Fp8Params&, uint2, uint2);
DEF_FP8_FIXED("fp8_packed_t3_k", 2048, 3, false, 2)
DEF_FP8_FIXED("fp8_packed_3r_t3_k", 2048, 3, false, 3)
DEF_FP8_FIXED("fp8_packed_head_t1_k", 2048, 1, true, 2)
DEF_FP8_FIXED("fp8_packed_head_t3_k", 2048, 3, true, 2)
DEF_FP8_FIXED("fp8_packed_out_4096_t1_k", 4096, 1, false, 2)
DEF_FP8_FIXED("fp8_packed_out_4096_t3_k", 4096, 3, false, 2)
DEF_FP8_FIXED("fp8_packed_out_512_t1_k", 512, 1, false, 2)
DEF_FP8_FIXED("fp8_packed_out_512_t3_k", 512, 3, false, 2)
DEF_FP8_FIXED("fp8_k3072_1r_t1_k", 3072, 1, false, 1)
DEF_FP8_FIXED("fp8_k3072_2r_t1_k", 3072, 1, false, 2)
DEF_FP8_FIXED("fp8_k3072_2r_t4_k", 3072, 4, false, 2)
#undef DEF_FP8_FIXED

kernel void fp8_2r_t3_k(device const uint8_t* w [[buffer(0)]],
                        device const uint8_t* w_up [[buffer(1)]],
                        device const float* row_sc [[buffer(2)]],
                        device const float* row_sc_up [[buffer(3)]],
                        device const uint16_t* x [[buffer(4)]],
                        device uint8_t* y [[buffer(5)]],
                        device const uint8_t* residual [[buffer(6)]],
                        constant Fp8Params& p [[buffer(7)]],
                        uint2 tid2 [[thread_position_in_threadgroup]],
                        uint2 bid [[threadgroup_position_in_grid]]) {
  (void)w_up; (void)row_sc_up;
  fp8_2r_impl<3>(w, row_sc, x, y, residual, p, tid2.x, bid);
}

kernel void fp8_2r_t4_k(device const uint8_t* w [[buffer(0)]],
                        device const uint8_t* w_up [[buffer(1)]],
                        device const float* row_sc [[buffer(2)]],
                        device const float* row_sc_up [[buffer(3)]],
                        device const uint16_t* x [[buffer(4)]],
                        device uint8_t* y [[buffer(5)]],
                        device const uint8_t* residual [[buffer(6)]],
                        constant Fp8Params& p [[buffer(7)]],
                        uint2 tid2 [[thread_position_in_threadgroup]],
                        uint2 bid [[threadgroup_position_in_grid]]) {
  (void)w_up; (void)row_sc_up;
  fp8_2r_impl<4>(w, row_sc, x, y, residual, p, tid2.x, bid);
}

// Fast 16-lane sub-warp FP8 decode GEMV for small K <= 256 (e.g. hc.up N=8192, K=256: 100% SIMD lane utilization!).
// Grid: (ceil(n / 16), 1), TG: 128 (8 half-warps x 2 rows = 16 rows/TG).
template <int kTok>
inline void fp8_sub16_impl(device const uint8_t* w,
                           device const float* row_sc,
                           device const uint16_t* x,
                           device uint8_t* y,
                           device const uint8_t* residual,
                           constant Fp8Params& p,
                           uint tid,
                           uint2 bid) {
  const int sub_id = int(tid >> 4);
  const int sub_lane = int(tid & 15u);
  const int row0 = (int(bid.x) * 8 + sub_id) * 2;
  if (row0 >= p.n) return;
  const int nrows = min(2, p.n - row0);

  const int n16 = p.k >> 4;
  device const uint4* w0 = reinterpret_cast<device const uint4*>(w + size_t(row0) * size_t(p.k));
  const size_t o1 = (nrows > 1) ? size_t(n16) : 0u;
  float acc[2][kTok];
  #pragma unroll
  for (int r = 0; r < 2; ++r)
    #pragma unroll
    for (int b = 0; b < kTok; ++b) acc[r][b] = 0.0f;

  for (int v = sub_lane; v < n16; v += 16) {
    const int c0 = v << 4;
    half4 vx0[kTok], vx1[kTok], vx2[kTok], vx3[kTok];
    #pragma unroll
    for (int b = 0; b < kTok; ++b) {
      device const uint16_t* xb = x + size_t(b) * size_t(p.ldx) + c0;
      const uint4 x0 = *reinterpret_cast<device const uint4*>(xb);
      const uint4 x1 = *reinterpret_cast<device const uint4*>(xb + 8);
      vx0[b] = bf16x4_to_h4(uint2(x0.x, x0.y));
      vx1[b] = bf16x4_to_h4(uint2(x0.z, x0.w));
      vx2[b] = bf16x4_to_h4(uint2(x1.x, x1.y));
      vx3[b] = bf16x4_to_h4(uint2(x1.z, x1.w));
    }
    const uint4 q0 = w0[v];
    const uint4 q1 = w0[o1 + v];
    const uint4 qs[2] = {q0, q1};
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint4 q = qs[r];
      const half4 d0 = e4m3x4_to_h4_raw(q.x);
      const half4 d1 = e4m3x4_to_h4_raw(q.y);
      const half4 d2 = e4m3x4_to_h4_raw(q.z);
      const half4 d3 = e4m3x4_to_h4_raw(q.w);
      #pragma unroll
      for (int b = 0; b < kTok; ++b) {
        const half4 pr = fma(d0, vx0[b], fma(d1, vx1[b], fma(d2, vx2[b], d3 * vx3[b])));
        acc[r][b] += float(pr.x + pr.y) + float(pr.z + pr.w);
      }
    }
  }
  for (int r = 0; r < nrows; ++r) {
    const int row = row0 + r;
    const float sg = (p.has_row_scale ? row_sc[row] : seg_scale(row, p.seg_end, p.seg_sc)) * 256.0f;
    #pragma unroll
    for (int b = 0; b < kTok; ++b) {
      float s = acc[r][b];
      s += simd_shuffle_xor(s, 8);
      s += simd_shuffle_xor(s, 4);
      s += simd_shuffle_xor(s, 2);
      s += simd_shuffle_xor(s, 1);
      if (sub_lane == 0) {
        float val = s * sg;
        const size_t yoff = size_t(b) * size_t(p.ldy) + size_t(row);
        if (p.has_res) {
          const size_t roff = size_t(b) * size_t(p.ld_res) + size_t(row);
          val += p.y_f32 ? reinterpret_cast<device const float*>(residual)[roff]
                         : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[roff]);
        }
        val = apply_sq_relu_clamp(val, p.sq_relu_clamp);
        if (p.y_f32) reinterpret_cast<device float*>(y)[yoff] = val;
        else reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(val);
      }
    }
  }
}

#define DEF_FP8_SUB16(NAME, NB) \
kernel void NAME(device const uint8_t* w [[buffer(0)]], \
                 device const uint8_t* w_up [[buffer(1)]], \
                 device const float* row_sc [[buffer(2)]], \
                 device const float* row_sc_up [[buffer(3)]], \
                 device const uint16_t* x [[buffer(4)]], \
                 device uint8_t* y [[buffer(5)]], \
                 device const uint8_t* residual [[buffer(6)]], \
                 constant Fp8Params& p [[buffer(7)]], \
                 uint2 tid2 [[thread_position_in_threadgroup]], \
                 uint2 bid [[threadgroup_position_in_grid]]) { \
  (void)w_up; (void)row_sc_up; \
  fp8_sub16_impl<NB>(w, row_sc, x, y, residual, p, tid2.x, bid); \
}
DEF_FP8_SUB16(fp8_sub16_t1_k, 1)
DEF_FP8_SUB16(fp8_sub16_t2_k, 2)
DEF_FP8_SUB16(fp8_sub16_t3_k, 3)
DEF_FP8_SUB16(fp8_sub16_t4_k, 4)
#undef DEF_FP8_SUB16

// Fast fused FP8 SwiGLU decode GEMV (2 output rows/warp = 4 weight rows/warp, zero SRAM, register bit-shift E4M3).
// Grid: (ceil(n / 8), ceil(tokens / 4)), TG: 128 (4 SIMD groups = 8 output rows/TG).
template <int kTok>
inline void fp8_glu_impl(device const uint8_t* w,
                         device const uint8_t* w_up,
                         device const float* row_sc,
                         device const float* row_sc_up,
                         device const uint16_t* x,
                         device uint8_t* y,
                         device const uint8_t* residual,
                         constant Fp8Params& p,
                         uint tid,
                         uint2 bid) {
  const int warp = int(tid >> 5);
  const int lane = int(tid & 31u);
  const int row0 = (int(bid.x) * 4 + warp) * 2;
  const int t0 = (kTok == 1 || kTok == 2) ? 0 : int(bid.y) * 4;
  const int nb = (kTok == 1) ? 1 : ((kTok == 2) ? 2 : min(4, p.tokens - t0));
  if (row0 >= p.n || nb <= 0) return;
  const int nrows = min(2, p.n - row0);

  const int n16 = p.k >> 4;
  device const uint4* wg0 = reinterpret_cast<device const uint4*>(w + size_t(row0) * size_t(p.k));
  device const uint4* wu0 = reinterpret_cast<device const uint4*>(w_up + size_t(row0) * size_t(p.k));
  const size_t rstride = size_t(n16);
  const int kMaxB = (kTok == 1) ? 1 : ((kTok == 2) ? 2 : 4);
  float ag[2][kMaxB], au[2][kMaxB];
  for (int r = 0; r < 2; ++r)
    for (int b = 0; b < kMaxB; ++b) { ag[r][b] = 0.0f; au[r][b] = 0.0f; }

  for (int v = lane; v < n16; v += 32) {
    const int c0 = v << 4;
    half4 vx0[kMaxB], vx1[kMaxB], vx2[kMaxB], vx3[kMaxB];
    for (int b = 0; b < kMaxB; ++b) {
      if (kTok == 0 && b >= nb) break;
      device const uint16_t* xb = x + size_t(t0 + b) * size_t(p.ldx) + c0;
      const uint4 x0 = *reinterpret_cast<device const uint4*>(xb);
      const uint4 x1 = *reinterpret_cast<device const uint4*>(xb + 8);
      vx0[b] = half4(half(as_type<float>(x0.x << 16)), half(as_type<float>(x0.x & 0xffff0000u)),
                     half(as_type<float>(x0.y << 16)), half(as_type<float>(x0.y & 0xffff0000u)));
      vx1[b] = half4(half(as_type<float>(x0.z << 16)), half(as_type<float>(x0.z & 0xffff0000u)),
                     half(as_type<float>(x0.w << 16)), half(as_type<float>(x0.w & 0xffff0000u)));
      vx2[b] = half4(half(as_type<float>(x1.x << 16)), half(as_type<float>(x1.x & 0xffff0000u)),
                     half(as_type<float>(x1.y << 16)), half(as_type<float>(x1.y & 0xffff0000u)));
      vx3[b] = half4(half(as_type<float>(x1.z << 16)), half(as_type<float>(x1.z & 0xffff0000u)),
                     half(as_type<float>(x1.w << 16)), half(as_type<float>(x1.w & 0xffff0000u)));
    }
    for (int r = 0; r < 2; ++r) {
      if (r >= nrows) break;
      const uint4 qg = wg0[size_t(r) * rstride + v];
      const half4 dg0 = e4m3x4_to_h4_raw(qg.x), dg1 = e4m3x4_to_h4_raw(qg.y);
      const half4 dg2 = e4m3x4_to_h4_raw(qg.z), dg3 = e4m3x4_to_h4_raw(qg.w);
      const uint4 qu = wu0[size_t(r) * rstride + v];
      const half4 du0 = e4m3x4_to_h4_raw(qu.x), du1 = e4m3x4_to_h4_raw(qu.y);
      const half4 du2 = e4m3x4_to_h4_raw(qu.z), du3 = e4m3x4_to_h4_raw(qu.w);
      for (int b = 0; b < kMaxB; ++b) {
        if (kTok == 0 && b >= nb) break;
        ag[r][b] += (float(dot(dg0, vx0[b])) + float(dot(dg1, vx1[b]))) +
                    (float(dot(dg2, vx2[b])) + float(dot(dg3, vx3[b])));
        au[r][b] += (float(dot(du0, vx0[b])) + float(dot(du1, vx1[b]))) +
                    (float(dot(du2, vx2[b])) + float(dot(du3, vx3[b])));
      }
    }
  }
  for (int r = 0; r < 2; ++r) {
    if (r >= nrows) break;
    const int row = row0 + r;
    const float sg = (p.has_row_scale ? row_sc[row] : seg_scale(row, p.seg_end, p.seg_sc)) * 256.0f;
    const float su = (p.has_row_scale ? row_sc_up[row] : seg_scale(row, p.seg_up_end, p.seg_up_sc)) * 256.0f;
    for (int b = 0; b < kMaxB; ++b) {
      if (kTok == 0 && b >= nb) break;
      const float g = simd_sum(ag[r][b]) * sg;
      const float u = simd_sum(au[r][b]) * su;
      if (lane == 0) {
        float val = (g / (1.0f + exp(-g))) * u;
        const size_t yoff = size_t(t0 + b) * size_t(p.ldy) + size_t(row);
        if (p.has_res) {
          const size_t roff = size_t(t0 + b) * size_t(p.ld_res) + size_t(row);
          val += p.y_f32 ? reinterpret_cast<device const float*>(residual)[roff]
                         : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[roff]);
        }
        if (p.y_f32) reinterpret_cast<device float*>(y)[yoff] = val;
        else reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(val);
      }
    }
  }
}

kernel void fp8_glu_t1_k(device const uint8_t* w [[buffer(0)]],
                         device const uint8_t* w_up [[buffer(1)]],
                         device const float* row_sc [[buffer(2)]],
                         device const float* row_sc_up [[buffer(3)]],
                         device const uint16_t* x [[buffer(4)]],
                         device uint8_t* y [[buffer(5)]],
                         device const uint8_t* residual [[buffer(6)]],
                         constant Fp8Params& p [[buffer(7)]],
                         uint2 tid2 [[thread_position_in_threadgroup]],
                         uint2 bid [[threadgroup_position_in_grid]]) {
  fp8_glu_impl<1>(w, w_up, row_sc, row_sc_up, x, y, residual, p, tid2.x, bid);
}

kernel void fp8_glu_t2_k(device const uint8_t* w [[buffer(0)]],
                         device const uint8_t* w_up [[buffer(1)]],
                         device const float* row_sc [[buffer(2)]],
                         device const float* row_sc_up [[buffer(3)]],
                         device const uint16_t* x [[buffer(4)]],
                         device uint8_t* y [[buffer(5)]],
                         device const uint8_t* residual [[buffer(6)]],
                         constant Fp8Params& p [[buffer(7)]],
                         uint2 tid2 [[thread_position_in_threadgroup]],
                         uint2 bid [[threadgroup_position_in_grid]]) {
  fp8_glu_impl<2>(w, w_up, row_sc, row_sc_up, x, y, residual, p, tid2.x, bid);
}

kernel void fp8_glu_t8_k(device const uint8_t* w [[buffer(0)]],
                         device const uint8_t* w_up [[buffer(1)]],
                         device const float* row_sc [[buffer(2)]],
                         device const float* row_sc_up [[buffer(3)]],
                         device const uint16_t* x [[buffer(4)]],
                         device uint8_t* y [[buffer(5)]],
                         device const uint8_t* residual [[buffer(6)]],
                         constant Fp8Params& p [[buffer(7)]],
                         uint2 tid2 [[thread_position_in_threadgroup]],
                         uint2 bid [[threadgroup_position_in_grid]]) {
  fp8_glu_impl<8>(w, w_up, row_sc, row_sc_up, x, y, residual, p, tid2.x, bid);
}

kernel void fp8_glu_tn_k(device const uint8_t* w [[buffer(0)]],
                         device const uint8_t* w_up [[buffer(1)]],
                         device const float* row_sc [[buffer(2)]],
                         device const float* row_sc_up [[buffer(3)]],
                         device const uint16_t* x [[buffer(4)]],
                         device uint8_t* y [[buffer(5)]],
                         device const uint8_t* residual [[buffer(6)]],
                         constant Fp8Params& p [[buffer(7)]],
                         uint2 tid2 [[thread_position_in_threadgroup]],
                         uint2 bid [[threadgroup_position_in_grid]]) {
  fp8_glu_impl<0>(w, w_up, row_sc, row_sc_up, x, y, residual, p, tid2.x, bid);
}

// Shared-expert SwiGLU, one or three tokens. Each of 128 threads consumes one 16-column pack.
template<int nb>
inline void fp8_glu_fixed_row(device const uint8_t* w, device const uint8_t* w_up,
                              device const float* row_sc, device const float* row_sc_up,
                              device const uint16_t* x, device uint8_t* y, int ldx, int ldy, int row,
                              uint tid, uint simd_lane, uint simd_id,
                              threadgroup float (*red_g)[4], threadgroup float (*red_u)[4]) {
  device const uint4* wg = reinterpret_cast<device const uint4*>(w) + row * 128;
  device const uint4* wu = reinterpret_cast<device const uint4*>(w_up) + row * 128;
  float ag[nb] = {}, au[nb] = {};
  const int v = int(tid);
  const uint4 qg = wg[v];
  const half4 dg0 = e4m3x4_to_h4_raw(qg.x), dg1 = e4m3x4_to_h4_raw(qg.y);
  const half4 dg2 = e4m3x4_to_h4_raw(qg.z), dg3 = e4m3x4_to_h4_raw(qg.w);
  const uint4 qu = wu[v];
  const half4 du0 = e4m3x4_to_h4_raw(qu.x), du1 = e4m3x4_to_h4_raw(qu.y);
  const half4 du2 = e4m3x4_to_h4_raw(qu.z), du3 = e4m3x4_to_h4_raw(qu.w);
  const int c0 = v << 4;
  for (int b = 0; b < nb; ++b) {
    device const uint16_t* xb = x + size_t(b) * size_t(ldx) + c0;
    const uint4 x0 = *reinterpret_cast<device const uint4*>(xb);
    const uint4 x1 = *reinterpret_cast<device const uint4*>(xb + 8);
    const half4 v0(half(as_type<float>(x0.x << 16)), half(as_type<float>(x0.x & 0xffff0000u)),
                   half(as_type<float>(x0.y << 16)), half(as_type<float>(x0.y & 0xffff0000u)));
    const half4 v1(half(as_type<float>(x0.z << 16)), half(as_type<float>(x0.z & 0xffff0000u)),
                   half(as_type<float>(x0.w << 16)), half(as_type<float>(x0.w & 0xffff0000u)));
    const half4 v2(half(as_type<float>(x1.x << 16)), half(as_type<float>(x1.x & 0xffff0000u)),
                   half(as_type<float>(x1.y << 16)), half(as_type<float>(x1.y & 0xffff0000u)));
    const half4 v3(half(as_type<float>(x1.z << 16)), half(as_type<float>(x1.z & 0xffff0000u)),
                   half(as_type<float>(x1.w << 16)), half(as_type<float>(x1.w & 0xffff0000u)));
    ag[b] += (float(dot(dg0, v0)) + float(dot(dg1, v1))) + (float(dot(dg2, v2)) + float(dot(dg3, v3)));
    au[b] += (float(dot(du0, v0)) + float(dot(du1, v1))) + (float(dot(du2, v2)) + float(dot(du3, v3)));
  }
  for (int b = 0; b < nb; ++b) {
    const float wsg = simd_sum(ag[b]);
    const float wsu = simd_sum(au[b]);
    if (simd_lane == 0) { red_g[b][simd_id] = wsg; red_u[b][simd_id] = wsu; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < uint(nb)) {
    const int b = int(tid);
    const float sg = row_sc[row] * 256.0f;
    const float su = row_sc_up[row] * 256.0f;
    // Groups 4..7 in the generic kernel have no packs at K=2048.
    const float g = ((red_g[b][0] + red_g[b][1]) + (red_g[b][2] + red_g[b][3]) + 0.0f + 0.0f) * sg;
    const float u = ((red_u[b][0] + red_u[b][1]) + (red_u[b][2] + red_u[b][3]) + 0.0f + 0.0f) * su;
    float val = (g / (1.0f + exp(-g))) * u;
    const size_t yoff = size_t(b) * size_t(ldy) + size_t(row);
    reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(val);
  }
}

template<int nb>
kernel void fp8_glu_fixed_impl(device const uint8_t* w [[buffer(0)]],
                               device const uint8_t* w_up [[buffer(1)]],
                               device const float* row_sc [[buffer(2)]],
                               device const float* row_sc_up [[buffer(3)]],
                               device const uint16_t* x [[buffer(4)]],
                               device uint8_t* y [[buffer(5)]],
                               device const uint8_t* residual [[buffer(6)]],
                               constant Fp8Params& p [[buffer(7)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint2 bid [[threadgroup_position_in_grid]],
                               uint simd_lane [[thread_index_in_simdgroup]],
                               uint simd_id [[simdgroup_index_in_threadgroup]]) {
  (void)residual;
  const int row = int(bid.x);

  threadgroup float red_g[nb][4];
  threadgroup float red_u[nb][4];
  fp8_glu_fixed_row<nb>(w, w_up, row_sc, row_sc_up, x, y, p.ldx, p.ldy, row, tid, simd_lane, simd_id,
                         red_g, red_u);
}

#define DEF_FP8_GLU_FIXED(NAME, TOKENS) \
template [[host_name(NAME)]] \
kernel void fp8_glu_fixed_impl<TOKENS>( \
    device const uint8_t*, device const uint8_t*, device const float*, device const float*, \
    device const uint16_t*, device uint8_t*, device const uint8_t*, constant Fp8Params&, uint, uint2, uint, uint);
DEF_FP8_GLU_FIXED("fp8_glu_fixed_t1_k", 1)
DEF_FP8_GLU_FIXED("fp8_glu_fixed_t3_k", 3)
#undef DEF_FP8_GLU_FIXED

struct SharedGateRouterP { int32_t ldx, ldy, ld_logits; };
kernel void fp8_shared_gate_router_t3_k(device const uint8_t* w [[buffer(0)]],
                                       device const uint8_t* w_up [[buffer(1)]],
                                       device const float* row_sc [[buffer(2)]],
                                       device const float* row_sc_up [[buffer(3)]],
                                       device const uint16_t* x [[buffer(4)]],
                                       device uint8_t* y [[buffer(5)]],
                                       device const uint16_t* router [[buffer(6)]],
                                       device uint16_t* logits [[buffer(7)]],
                                       constant SharedGateRouterP& p [[buffer(8)]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint bid [[threadgroup_position_in_grid]],
                                       uint simd_lane [[thread_index_in_simdgroup]],
                                       uint simd_id [[simdgroup_index_in_threadgroup]]) {
  constexpr int nb = 3;
  threadgroup float red_g[nb][4];
  threadgroup float red_u[nb][4];
  threadgroup float red[4][8];
  // One row per group in both projections. The router uses the same
  // 128-thread reduction order as router_sgate_bf16_k.
  if (bid < 512u) {
    const int row = int(bid);
    fp8_glu_fixed_row<nb>(w, w_up, row_sc, row_sc_up, x, y, p.ldx, p.ldy, row, tid, simd_lane, simd_id,
                           red_g, red_u);
  } else {
    const int row = int(bid) - 512;
    constexpr int k8 = 2048 / 8;
    device const uint4* wr4 = reinterpret_cast<device const uint4*>(router + size_t(row) * size_t(2048));
    float acc[8];
    for (int b = 0; b < nb; ++b) acc[b] = 0.0f;
    for (int i = int(tid); i < k8; i += 128) {
      const uint4 wv = wr4[i];
      const float f0 = as_type<float>(wv.x << 16);
      const float f1 = as_type<float>(wv.x & 0xffff0000u);
      const float f2 = as_type<float>(wv.y << 16);
      const float f3 = as_type<float>(wv.y & 0xffff0000u);
      const float f4 = as_type<float>(wv.z << 16);
      const float f5 = as_type<float>(wv.z & 0xffff0000u);
      const float f6 = as_type<float>(wv.w << 16);
      const float f7 = as_type<float>(wv.w & 0xffff0000u);
      for (int b = 0; b < nb; ++b) {
        const uint4 xv = reinterpret_cast<device const uint4*>(x + size_t(b) * p.ldx)[i];
        float a = acc[b];
        a = fma(f0, as_type<float>(xv.x << 16), a);
        a = fma(f1, as_type<float>(xv.x & 0xffff0000u), a);
        a = fma(f2, as_type<float>(xv.y << 16), a);
        a = fma(f3, as_type<float>(xv.y & 0xffff0000u), a);
        a = fma(f4, as_type<float>(xv.z << 16), a);
        a = fma(f5, as_type<float>(xv.z & 0xffff0000u), a);
        a = fma(f6, as_type<float>(xv.w << 16), a);
        a = fma(f7, as_type<float>(xv.w & 0xffff0000u), a);
        acc[b] = a;
      }
    }
    for (int b = 0; b < nb; ++b) {
      const float ws = simd_sum(acc[b]);
      if (simd_lane == 0) red[simd_id][b] = ws;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < nb) {
      const float tot = (red[0][tid] + red[1][tid]) + (red[2][tid] + red[3][tid]);
      logits[size_t(tid) * p.ld_logits + row] = f32_to_bf16(tot);
    }
  }
}

// Split Q8_0 (int8 weights + block-32 half scales) fused shared-expert SwiGLU + BF16 router for T=3.
// Strictly FP32 accumulation throughout.
kernel void q8_0_shared_gate_router_t3_k(device const char4* w [[buffer(0)]],
                                         device const char4* w_up [[buffer(1)]],
                                         device const half* w_sc [[buffer(2)]],
                                         device const half* w_sc_up [[buffer(3)]],
                                         device const uint16_t* x [[buffer(4)]],
                                         device uint8_t* y [[buffer(5)]],
                                         device const uint16_t* router [[buffer(6)]],
                                         device uint16_t* logits [[buffer(7)]],
                                         constant SharedGateRouterP& p [[buffer(8)]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint bid [[threadgroup_position_in_grid]],
                                         uint simd_lane [[thread_index_in_simdgroup]],
                                         uint simd_id [[simdgroup_index_in_threadgroup]]) {
  constexpr int nb = 3;
  threadgroup float red_g[nb][4];
  threadgroup float red_u[nb][4];
  threadgroup float red[4][8];
  if (bid < 512u) {
    const int row = int(bid);
    const int v = int(tid);
    const int k0 = v << 4;
    const int sc_idx = row * 64 + (k0 >> 5);
    const float scg = float(w_sc[sc_idx]);
    const float scu = float(w_sc_up[sc_idx]);
    device const char4* wg4 = w + size_t(row) * 512u + size_t(v) * 4u;
    device const char4* wu4 = w_up + size_t(row) * 512u + size_t(v) * 4u;
    const float4 qg0 = float4(wg4[0]);
    const float4 qg1 = float4(wg4[1]);
    const float4 qg2 = float4(wg4[2]);
    const float4 qg3 = float4(wg4[3]);
    const float4 qu0 = float4(wu4[0]);
    const float4 qu1 = float4(wu4[1]);
    const float4 qu2 = float4(wu4[2]);
    const float4 qu3 = float4(wu4[3]);
    float ag[nb];
    float au[nb];
    #pragma unroll
    for (int b = 0; b < nb; ++b) {
      device const ushort4* xv = reinterpret_cast<device const ushort4*>(x + size_t(b) * size_t(p.ldx) + size_t(k0));
      const float4 x0 = bf16x4_to_f32x4(xv[0]);
      const float4 x1 = bf16x4_to_f32x4(xv[1]);
      const float4 x2 = bf16x4_to_f32x4(xv[2]);
      const float4 x3 = bf16x4_to_f32x4(xv[3]);
      const float dg = (dot(x0, qg0) + dot(x1, qg1)) + (dot(x2, qg2) + dot(x3, qg3));
      const float du = (dot(x0, qu0) + dot(x1, qu1)) + (dot(x2, qu2) + dot(x3, qu3));
      ag[b] = dg * scg;
      au[b] = du * scu;
    }
    #pragma unroll
    for (int b = 0; b < nb; ++b) {
      const float wsg = simd_sum(ag[b]);
      const float wsu = simd_sum(au[b]);
      if (simd_lane == 0u) {
        red_g[b][simd_id] = wsg;
        red_u[b][simd_id] = wsu;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < uint(nb)) {
      const int b = int(tid);
      const float g = (red_g[b][0] + red_g[b][1]) + (red_g[b][2] + red_g[b][3]);
      const float u = (red_u[b][0] + red_u[b][1]) + (red_u[b][2] + red_u[b][3]);
      const float val = (g / (1.0f + exp(-g))) * u;
      reinterpret_cast<device uint16_t*>(y)[size_t(b) * size_t(p.ldy) + size_t(row)] = f32_to_bf16(val);
    }
  } else {
    const int row = int(bid) - 512;
    constexpr int k8 = 2048 / 8;
    device const uint4* wr4 = reinterpret_cast<device const uint4*>(router + size_t(row) * size_t(2048));
    float acc[8];
    for (int b = 0; b < nb; ++b) acc[b] = 0.0f;
    for (int i = int(tid); i < k8; i += 128) {
      const uint4 wv = wr4[i];
      const float f0 = as_type<float>(wv.x << 16);
      const float f1 = as_type<float>(wv.x & 0xffff0000u);
      const float f2 = as_type<float>(wv.y << 16);
      const float f3 = as_type<float>(wv.y & 0xffff0000u);
      const float f4 = as_type<float>(wv.z << 16);
      const float f5 = as_type<float>(wv.z & 0xffff0000u);
      const float f6 = as_type<float>(wv.w << 16);
      const float f7 = as_type<float>(wv.w & 0xffff0000u);
      for (int b = 0; b < nb; ++b) {
        const uint4 xv = reinterpret_cast<device const uint4*>(x + size_t(b) * p.ldx)[i];
        float a = acc[b];
        a = fma(f0, as_type<float>(xv.x << 16), a);
        a = fma(f1, as_type<float>(xv.x & 0xffff0000u), a);
        a = fma(f2, as_type<float>(xv.y << 16), a);
        a = fma(f3, as_type<float>(xv.y & 0xffff0000u), a);
        a = fma(f4, as_type<float>(xv.z << 16), a);
        a = fma(f5, as_type<float>(xv.z & 0xffff0000u), a);
        a = fma(f6, as_type<float>(xv.w << 16), a);
        a = fma(f7, as_type<float>(xv.w & 0xffff0000u), a);
        acc[b] = a;
      }
    }
    for (int b = 0; b < nb; ++b) {
      const float ws = simd_sum(acc[b]);
      if (simd_lane == 0u) red[simd_id][b] = ws;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < nb) {
      const float tot = (red[0][tid] + red[1][tid]) + (red[2][tid] + red[3][tid]);
      logits[size_t(tid) * p.ld_logits + row] = f32_to_bf16(tot);
    }
  }
}

// Fast 1-row/TG FP8 fused SwiGLU decode GEMV for small/medium N (e.g. shared_expert N=512, K=2048).
// 256 threads/row, 4-token weight reuse, zero fp8_lut SRAM.
kernel void fp8_1r_glu_k(device const uint8_t* w [[buffer(0)]],
                         device const uint8_t* w_up [[buffer(1)]],
                         device const float* row_sc [[buffer(2)]],
                         device const float* row_sc_up [[buffer(3)]],
                         device const uint16_t* x [[buffer(4)]],
                         device uint8_t* y [[buffer(5)]],
                         device const uint8_t* residual [[buffer(6)]],
                         constant Fp8Params& p [[buffer(7)]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint2 bid [[threadgroup_position_in_grid]],
                         uint simd_lane [[thread_index_in_simdgroup]],
                         uint simd_id [[simdgroup_index_in_threadgroup]]) {
  const int row = int(bid.x);
  const int t0 = int(bid.y) * 4;
  const int nb = min(4, p.tokens - t0);
  if (row >= p.n || nb <= 0) return;

  const int n16 = p.k >> 4;
  device const uint4* wg = reinterpret_cast<device const uint4*>(w + size_t(row) * size_t(p.k));
  device const uint4* wu = reinterpret_cast<device const uint4*>(w_up + size_t(row) * size_t(p.k));
  float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int v = int(tid); v < n16; v += 256) {
    const uint4 qg = wg[v];
    const half4 dg0 = e4m3x4_to_h4_raw(qg.x), dg1 = e4m3x4_to_h4_raw(qg.y);
    const half4 dg2 = e4m3x4_to_h4_raw(qg.z), dg3 = e4m3x4_to_h4_raw(qg.w);
    const uint4 qu = wu[v];
    const half4 du0 = e4m3x4_to_h4_raw(qu.x), du1 = e4m3x4_to_h4_raw(qu.y);
    const half4 du2 = e4m3x4_to_h4_raw(qu.z), du3 = e4m3x4_to_h4_raw(qu.w);
    const int c0 = v << 4;
    for (int b = 0; b < nb; ++b) {
      device const uint16_t* xb = x + size_t(t0 + b) * size_t(p.ldx) + c0;
      const uint4 x0 = *reinterpret_cast<device const uint4*>(xb);
      const uint4 x1 = *reinterpret_cast<device const uint4*>(xb + 8);
      const half4 v0(half(as_type<float>(x0.x << 16)), half(as_type<float>(x0.x & 0xffff0000u)),
                     half(as_type<float>(x0.y << 16)), half(as_type<float>(x0.y & 0xffff0000u)));
      const half4 v1(half(as_type<float>(x0.z << 16)), half(as_type<float>(x0.z & 0xffff0000u)),
                     half(as_type<float>(x0.w << 16)), half(as_type<float>(x0.w & 0xffff0000u)));
      const half4 v2(half(as_type<float>(x1.x << 16)), half(as_type<float>(x1.x & 0xffff0000u)),
                     half(as_type<float>(x1.y << 16)), half(as_type<float>(x1.y & 0xffff0000u)));
      const half4 v3(half(as_type<float>(x1.z << 16)), half(as_type<float>(x1.z & 0xffff0000u)),
                     half(as_type<float>(x1.w << 16)), half(as_type<float>(x1.w & 0xffff0000u)));
      ag[b] += (float(dot(dg0, v0)) + float(dot(dg1, v1))) + (float(dot(dg2, v2)) + float(dot(dg3, v3)));
      au[b] += (float(dot(du0, v0)) + float(dot(du1, v1))) + (float(dot(du2, v2)) + float(dot(du3, v3)));
    }
  }
  threadgroup float red_g[4][8];
  threadgroup float red_u[4][8];
  for (int b = 0; b < nb; ++b) {
    const float wsg = simd_sum(ag[b]);
    const float wsu = simd_sum(au[b]);
    if (simd_lane == 0) { red_g[b][simd_id] = wsg; red_u[b][simd_id] = wsu; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < uint(nb)) {
    const int b = int(tid);
    const float sg = (p.has_row_scale ? row_sc[row] : seg_scale(row, p.seg_end, p.seg_sc)) * 256.0f;
    const float su = (p.has_row_scale ? row_sc_up[row] : seg_scale(row, p.seg_up_end, p.seg_up_sc)) * 256.0f;
    const float g = ((red_g[b][0] + red_g[b][1]) + (red_g[b][2] + red_g[b][3]) +
                     (red_g[b][4] + red_g[b][5]) + (red_g[b][6] + red_g[b][7])) * sg;
    const float u = ((red_u[b][0] + red_u[b][1]) + (red_u[b][2] + red_u[b][3]) +
                     (red_u[b][4] + red_u[b][5]) + (red_u[b][6] + red_u[b][7])) * su;
    float val = (g / (1.0f + exp(-g))) * u;
    const size_t yoff = size_t(t0 + b) * size_t(p.ldy) + size_t(row);
    if (p.has_res) {
      const size_t roff = size_t(t0 + b) * size_t(p.ld_res) + size_t(row);
      val += p.y_f32 ? reinterpret_cast<device const float*>(residual)[roff]
                     : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[roff]);
    }
    if (p.y_f32) reinterpret_cast<device float*>(y)[yoff] = val;
    else reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(val);
  }
}

kernel void fp8_k(device const uint8_t* w [[buffer(0)]],
                  device const uint8_t* w_up [[buffer(1)]],
                  device const float* row_sc [[buffer(2)]],
                  device const float* row_sc_up [[buffer(3)]],
                  device const uint16_t* x [[buffer(4)]],
                  device uint8_t* y [[buffer(5)]],
                  device const uint8_t* residual [[buffer(6)]],
                  constant Fp8Params& p [[buffer(7)]],
                  uint2 tid2 [[thread_position_in_threadgroup]],
                  uint2 bid [[threadgroup_position_in_grid]]) {
  const uint tid = tid2.x;
  const int warp = int(tid >> 5);
  const int lane = int(tid & 31);
  const int row = int(bid.x) * 8 + warp;
  if (row >= p.n) return;
  const int t0 = int(bid.y) * 4;
  const int nb = min(4, p.tokens - t0);
  if (nb <= 0) return;

  device const uint8_t* wr = w + size_t(row) * p.k;
  device const uint8_t* wur = p.glu ? (w_up + size_t(row) * p.k) : wr;

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float accu[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const int nvec = p.k >> 3;  // 8 bytes = 2 uint32
  for (int v = lane; v < nvec; v += 32) {
    const uint2 w2 = reinterpret_cast<device const uint2*>(wr)[v];
    const half4 wf0 = e4m3x4_to_h4_raw(w2.x);
    const half4 wf1 = e4m3x4_to_h4_raw(w2.y);
    half4 wuf0 = half4(0.0h), wuf1 = half4(0.0h);
    if (p.glu) {
      const uint2 wu2 = reinterpret_cast<device const uint2*>(wur)[v];
      wuf0 = e4m3x4_to_h4_raw(wu2.x);
      wuf1 = e4m3x4_to_h4_raw(wu2.y);
    }
    const size_t xoff = size_t(v) * 8;
    for (int b = 0; b < nb; ++b) {
      const uint4 xv = *reinterpret_cast<device const uint4*>(x + size_t(t0 + b) * p.ldx + xoff);
      const half4 xh0(half(as_type<float>(xv.x << 16)), half(as_type<float>(xv.x & 0xffff0000u)),
                      half(as_type<float>(xv.y << 16)), half(as_type<float>(xv.y & 0xffff0000u)));
      const half4 xh1(half(as_type<float>(xv.z << 16)), half(as_type<float>(xv.z & 0xffff0000u)),
                      half(as_type<float>(xv.w << 16)), half(as_type<float>(xv.w & 0xffff0000u)));
      acc[b] += float(dot(wf0, xh0)) + float(dot(wf1, xh1));
      if (p.glu) {
        accu[b] += float(dot(wuf0, xh0)) + float(dot(wuf1, xh1));
      }
    }
  }
  const float sg = (p.has_row_scale ? row_sc[row] : seg_scale(row, p.seg_end, p.seg_sc)) * 256.0f;
  const float su = p.glu ? ((p.has_row_scale ? row_sc_up[row] : seg_scale(row, p.seg_up_end, p.seg_up_sc)) * 256.0f) : 1.0f;
  for (int b = 0; b < nb; ++b) {
    float s = simd_sum(acc[b]);
    float u = p.glu ? simd_sum(accu[b]) : 0.0f;
    if (lane == 0) {
      float val = s * sg;
      if (p.glu) val = (val / (1.0f + exp(-val))) * (u * su);
      const size_t yoff = size_t(t0 + b) * p.ldy + row;
      if (p.has_res) {
        const size_t roff = size_t(t0 + b) * p.ld_res + row;
        val += p.y_f32 ? reinterpret_cast<device const float*>(residual)[roff]
                       : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[roff]);
      }
      if (!p.glu) val = apply_sq_relu_clamp(val, p.sq_relu_clamp);
      if (p.y_f32) {
        reinterpret_cast<device float*>(y)[yoff] = val;
      } else {
        reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(val);
      }
    }
  }
}

// ---- BF16 batched GEMV/GEMM ----
struct Bf16Params {
  int32_t n;
  int32_t k;
  int32_t ldx;
  int32_t ldy;
  int32_t ld_res;
  int32_t tokens;
  int32_t y_f32;
  int32_t has_res;
  int32_t glu;
};

kernel void bf16_k(device const uint16_t* w [[buffer(0)]],
                   device const uint16_t* w_up [[buffer(1)]],
                   device const uint16_t* x [[buffer(2)]],
                   device uint8_t* y [[buffer(3)]],
                   device const uint8_t* residual [[buffer(4)]],
                   constant Bf16Params& p [[buffer(5)]],
                   uint2 tid2 [[thread_position_in_threadgroup]],
                   uint2 bid [[threadgroup_position_in_grid]]) {
  const uint tid = tid2.x;
  const int warp = int(tid >> 5);
  const int lane = int(tid & 31);
  const int row = int(bid.x) * 8 + warp;
  if (row >= p.n) return;
  const int t0 = int(bid.y) * 4;
  const int nb = min(4, p.tokens - t0);
  if (nb <= 0) return;

  device const uint16_t* wr = w + size_t(row) * p.k;
  device const uint16_t* wur = p.glu ? (w_up + size_t(row) * p.k) : wr;

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float accu[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const int nvec = p.k >> 3;
  for (int v = lane; v < nvec; v += 32) {
    const uint4 wv = reinterpret_cast<device const uint4*>(wr)[v];
    const float4 wf0(as_type<float>(wv.x << 16), as_type<float>(wv.x & 0xffff0000u),
                     as_type<float>(wv.y << 16), as_type<float>(wv.y & 0xffff0000u));
    const float4 wf1(as_type<float>(wv.z << 16), as_type<float>(wv.z & 0xffff0000u),
                     as_type<float>(wv.w << 16), as_type<float>(wv.w & 0xffff0000u));
    float4 wuf0(0.0f), wuf1(0.0f);
    if (p.glu) {
      const uint4 wuv = reinterpret_cast<device const uint4*>(wur)[v];
      wuf0 = float4(as_type<float>(wuv.x << 16), as_type<float>(wuv.x & 0xffff0000u),
                    as_type<float>(wuv.y << 16), as_type<float>(wuv.y & 0xffff0000u));
      wuf1 = float4(as_type<float>(wuv.z << 16), as_type<float>(wuv.z & 0xffff0000u),
                    as_type<float>(wuv.w << 16), as_type<float>(wuv.w & 0xffff0000u));
    }
    const size_t xoff = size_t(v) * 8;
    for (int b = 0; b < nb; ++b) {
      const uint4 xv = *reinterpret_cast<device const uint4*>(x + size_t(t0 + b) * p.ldx + xoff);
      const float4 xf0(as_type<float>(xv.x << 16), as_type<float>(xv.x & 0xffff0000u),
                       as_type<float>(xv.y << 16), as_type<float>(xv.y & 0xffff0000u));
      const float4 xf1(as_type<float>(xv.z << 16), as_type<float>(xv.z & 0xffff0000u),
                       as_type<float>(xv.w << 16), as_type<float>(xv.w & 0xffff0000u));
      acc[b] += dot(wf0, xf0) + dot(wf1, xf1);
      if (p.glu) accu[b] += dot(wuf0, xf0) + dot(wuf1, xf1);
    }
  }
  for (int b = 0; b < nb; ++b) {
    float s = simd_sum(acc[b]);
    float u = p.glu ? simd_sum(accu[b]) : 0.0f;
    if (lane == 0) {
      float val = p.glu ? ((s / (1.0f + exp(-s))) * u) : s;
      const size_t yoff = size_t(t0 + b) * p.ldy + row;
      if (p.has_res) {
        const size_t roff = size_t(t0 + b) * p.ld_res + row;
        val += p.y_f32 ? reinterpret_cast<device const float*>(residual)[roff]
                       : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[roff]);
      }
      if (p.y_f32) {
        reinterpret_cast<device float*>(y)[yoff] = val;
      } else {
        reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(val);
      }
    }
  }
}

// Fast multi-warp-per-row BF16 decode GEMV for small/medium N (<= 1024) with large K (>= 512).
// 1 row/TG, 256 threads (8 warps) splitting K, reusing weights across up to 4 tokens (spec decode verify!).
// Grid: (n, ceil(tokens / 4)), TG: 256.
kernel void bf16_1r_k(device const uint16_t* w [[buffer(0)]],
                      device const uint16_t* w_up [[buffer(1)]],
                      device const uint16_t* x [[buffer(2)]],
                      device uint8_t* y [[buffer(3)]],
                      device const uint8_t* residual [[buffer(4)]],
                      constant Bf16Params& p [[buffer(5)]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint2 bid [[threadgroup_position_in_grid]],
                      uint simd_lane [[thread_index_in_simdgroup]],
                      uint simd_id [[simdgroup_index_in_threadgroup]]) {
  (void)w_up;
  const int row = int(bid.x);
  const int t0 = int(bid.y) * 4;
  const int nb = min(4, p.tokens - t0);
  if (row >= p.n || nb <= 0) return;
  const int nvec = p.k >> 3;
  device const uint4* wr = reinterpret_cast<device const uint4*>(w + size_t(row) * size_t(p.k));
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int v = int(tid); v < nvec; v += 256) {
    const uint4 wv = wr[v];
    const float4 f0(as_type<float>(wv.x << 16), as_type<float>(wv.x & 0xffff0000u),
                    as_type<float>(wv.y << 16), as_type<float>(wv.y & 0xffff0000u));
    const float4 f1(as_type<float>(wv.z << 16), as_type<float>(wv.z & 0xffff0000u),
                    as_type<float>(wv.w << 16), as_type<float>(wv.w & 0xffff0000u));
    for (int b = 0; b < nb; ++b) {
      const uint4 xv = *reinterpret_cast<device const uint4*>(x + size_t(t0 + b) * size_t(p.ldx) + size_t(v) * 8u);
      const float4 x0(as_type<float>(xv.x << 16), as_type<float>(xv.x & 0xffff0000u),
                      as_type<float>(xv.y << 16), as_type<float>(xv.y & 0xffff0000u));
      const float4 x1(as_type<float>(xv.z << 16), as_type<float>(xv.z & 0xffff0000u),
                      as_type<float>(xv.w << 16), as_type<float>(xv.w & 0xffff0000u));
      acc[b] += dot(f0, x0) + dot(f1, x1);
    }
  }
  threadgroup float red[4][8];
  for (int b = 0; b < nb; ++b) {
    const float ws = simd_sum(acc[b]);
    if (simd_lane == 0) red[b][simd_id] = ws;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < uint(nb)) {
    const int b = int(tid);
    float val = (red[b][0] + red[b][1]) + (red[b][2] + red[b][3]) + (red[b][4] + red[b][5]) + (red[b][6] + red[b][7]);
    const size_t yoff = size_t(t0 + b) * size_t(p.ldy) + size_t(row);
    if (p.has_res) {
      const size_t roff = size_t(t0 + b) * size_t(p.ld_res) + size_t(row);
      val += p.y_f32 ? reinterpret_cast<device const float*>(residual)[roff]
                     : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[roff]);
    }
    if (p.y_f32) reinterpret_cast<device float*>(y)[yoff] = val;
    else reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(val);
  }
}

// Single-pass 1-row/TG BF16 decode GEMV for B=5..8, small/medium N (<= 1024), large K (>= 512).
// Reads BF16 weights once across all 5..8 tokens. Grid: (n, 1), TG: 128 (4 warps).
kernel void bf16_1r_128_t8_k(device const uint16_t* w [[buffer(0)]],
                             device const uint16_t* w_up [[buffer(1)]],
                             device const uint16_t* x [[buffer(2)]],
                             device uint8_t* y [[buffer(3)]],
                             device const uint8_t* residual [[buffer(4)]],
                             constant Bf16Params& p [[buffer(5)]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint2 bid [[threadgroup_position_in_grid]],
                             uint simd_lane [[thread_index_in_simdgroup]],
                             uint simd_id [[simdgroup_index_in_threadgroup]]) {
  (void)w_up;
  const int row = int(bid.x);
  const int nb = min(8, p.tokens);
  if (row >= p.n || nb <= 0) return;
  const int nvec = p.k >> 3;
  device const uint4* wr = reinterpret_cast<device const uint4*>(w + size_t(row) * size_t(p.k));
  float acc[8];
  #pragma unroll
  for (int b = 0; b < 8; ++b) acc[b] = 0.0f;
  for (int v = int(tid); v < nvec; v += 128) {
    const uint4 wv = wr[v];
    const float4 f0(as_type<float>(wv.x << 16), as_type<float>(wv.x & 0xffff0000u),
                    as_type<float>(wv.y << 16), as_type<float>(wv.y & 0xffff0000u));
    const float4 f1(as_type<float>(wv.z << 16), as_type<float>(wv.z & 0xffff0000u),
                    as_type<float>(wv.w << 16), as_type<float>(wv.w & 0xffff0000u));
    const size_t xoff = size_t(v) * 8u;
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
      if (b >= nb) break;
      const uint4 xv = *reinterpret_cast<device const uint4*>(x + size_t(b) * size_t(p.ldx) + xoff);
      const float4 x0(as_type<float>(xv.x << 16), as_type<float>(xv.x & 0xffff0000u),
                      as_type<float>(xv.y << 16), as_type<float>(xv.y & 0xffff0000u));
      const float4 x1(as_type<float>(xv.z << 16), as_type<float>(xv.z & 0xffff0000u),
                      as_type<float>(xv.w << 16), as_type<float>(xv.w & 0xffff0000u));
      acc[b] += dot(f0, x0) + dot(f1, x1);
    }
  }
  threadgroup float red[8][4];
  #pragma unroll
  for (int b = 0; b < 8; ++b) {
    if (b >= nb) break;
    const float ws = simd_sum(acc[b]);
    if (simd_lane == 0u) red[b][simd_id] = ws;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < uint(nb)) {
    const int b = int(tid);
    float val = (red[b][0] + red[b][1]) + (red[b][2] + red[b][3]);
    const size_t yoff = size_t(b) * size_t(p.ldy) + size_t(row);
    if (p.has_res) {
      const size_t roff = size_t(b) * size_t(p.ld_res) + size_t(row);
      val += p.y_f32 ? reinterpret_cast<device const float*>(residual)[roff]
                     : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[roff]);
    }
    if (p.y_f32) reinterpret_cast<device float*>(y)[yoff] = val;
    else reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(val);
  }
}

// Specialized compile-time-T 1-row/TG BF16 decode GEMV with strict FP32 accumulation.
// Uses float4 FMA accumulators for T <= 3 (higher ILP, maxTG=1024) and scalar FP32 accumulators for T >= 4
// (avoids register pressure at T=4/8 while eliminating dynamic token-loop branches).
template <int kTg, int kNb>
inline void bf16_1r_spec_impl(device const uint16_t* w,
                              device const uint16_t* x,
                              device uint8_t* y,
                              device const uint8_t* residual,
                              constant Bf16Params& p,
                              uint tid,
                              uint bid,
                              uint simd_lane,
                              uint simd_id,
                              threadgroup float (*red)[kTg / 32]) {
  const int row = int(bid);
  if (row >= p.n) return;
  const int nvec = p.k >> 3;
  device const uint4* wr = reinterpret_cast<device const uint4*>(w + size_t(row) * size_t(p.k));
  constexpr int kWarps = kTg / 32;

  if (kNb <= 3) {
    float4 acc[kNb];
    #pragma unroll
    for (int b = 0; b < kNb; ++b) acc[b] = float4(0.0f);
    for (int v = int(tid); v < nvec; v += kTg) {
      const uint4 wv = wr[v];
      const float4 f0 = bf16x4_to_f32x4_u2(uint2(wv.x, wv.y));
      const float4 f1 = bf16x4_to_f32x4_u2(uint2(wv.z, wv.w));
      const size_t xoff = size_t(v) * 8u;
      #pragma unroll
      for (int b = 0; b < kNb; ++b) {
        const uint4 xv = *reinterpret_cast<device const uint4*>(x + size_t(b) * size_t(p.ldx) + xoff);
        acc[b] = fma(f0, bf16x4_to_f32x4_u2(uint2(xv.x, xv.y)), acc[b]);
        acc[b] = fma(f1, bf16x4_to_f32x4_u2(uint2(xv.z, xv.w)), acc[b]);
      }
    }
    #pragma unroll
    for (int b = 0; b < kNb; ++b) {
      const float4 a = acc[b];
      const float ws = simd_sum((a.x + a.y) + (a.z + a.w));
      if (simd_lane == 0u) red[b][simd_id] = ws;
    }
  } else {
    float acc[kNb];
    #pragma unroll
    for (int b = 0; b < kNb; ++b) acc[b] = 0.0f;
    for (int v = int(tid); v < nvec; v += kTg) {
      const uint4 wv = wr[v];
      const float4 f0 = bf16x4_to_f32x4_u2(uint2(wv.x, wv.y));
      const float4 f1 = bf16x4_to_f32x4_u2(uint2(wv.z, wv.w));
      const size_t xoff = size_t(v) * 8u;
      #pragma unroll
      for (int b = 0; b < kNb; ++b) {
        const uint4 xv = *reinterpret_cast<device const uint4*>(x + size_t(b) * size_t(p.ldx) + xoff);
        acc[b] += dot(f0, bf16x4_to_f32x4_u2(uint2(xv.x, xv.y))) + dot(f1, bf16x4_to_f32x4_u2(uint2(xv.z, xv.w)));
      }
    }
    #pragma unroll
    for (int b = 0; b < kNb; ++b) {
      const float ws = simd_sum(acc[b]);
      if (simd_lane == 0u) red[b][simd_id] = ws;
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < uint(kNb)) {
    const int b = int(tid);
    float val = 0.0f;
    #pragma unroll
    for (int j = 0; j < kWarps; ++j) val += red[b][j];
    const size_t yoff = size_t(b) * size_t(p.ldy) + size_t(row);
    if (p.has_res) {
      const size_t roff = size_t(b) * size_t(p.ld_res) + size_t(row);
      val += p.y_f32 ? reinterpret_cast<device const float*>(residual)[roff]
                     : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[roff]);
    }
    if (p.y_f32) reinterpret_cast<device float*>(y)[yoff] = val;
    else reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(val);
  }
}

#define DEF_BF16_1R_SPEC(TG, NB) \
kernel void bf16_1r_##TG##_t##NB##_k(device const uint16_t* w [[buffer(0)]], \
                                     device const uint16_t* w_up [[buffer(1)]], \
                                     device const uint16_t* x [[buffer(2)]], \
                                     device uint8_t* y [[buffer(3)]], \
                                     device const uint8_t* residual [[buffer(4)]], \
                                     constant Bf16Params& p [[buffer(5)]], \
                                     uint tid [[thread_index_in_threadgroup]], \
                                     uint2 bid [[threadgroup_position_in_grid]], \
                                     uint simd_lane [[thread_index_in_simdgroup]], \
                                     uint simd_id [[simdgroup_index_in_threadgroup]]) { \
  (void)w_up; \
  threadgroup float red[NB][TG / 32]; \
  bf16_1r_spec_impl<TG, NB>(w, x, y, residual, p, tid, bid.x, simd_lane, simd_id, red); \
}
DEF_BF16_1R_SPEC(256, 1)
DEF_BF16_1R_SPEC(256, 2)
DEF_BF16_1R_SPEC(256, 3)
DEF_BF16_1R_SPEC(256, 4)
DEF_BF16_1R_SPEC(256, 8)
DEF_BF16_1R_SPEC(128, 1)
DEF_BF16_1R_SPEC(128, 2)
DEF_BF16_1R_SPEC(128, 3)
DEF_BF16_1R_SPEC(128, 4)
DEF_BF16_1R_SPEC(64, 8)
#undef DEF_BF16_1R_SPEC

// Fast 4-rows/warp BF16 decode GEMV (zero SRAM, 4x register reuse of x, parallel float4 dots -> ~550+ GB/s!).
// Grid: (ceil(n / 16), tokens), TG: 128 (4 SIMD groups = 16 rows/TG).
kernel void bf16_4r_k(device const uint16_t* w [[buffer(0)]],
                      device const uint16_t* w_up [[buffer(1)]],
                      device const uint16_t* x [[buffer(2)]],
                      device uint8_t* y [[buffer(3)]],
                      device const uint8_t* residual [[buffer(4)]],
                      constant Bf16Params& p [[buffer(5)]],
                      uint2 tid2 [[thread_position_in_threadgroup]],
                      uint2 bid [[threadgroup_position_in_grid]]) {
  (void)w_up;
  const uint tid = tid2.x;
  const int warp = int(tid >> 5);
  const int lane = int(tid & 31);
  const int row0 = (int(bid.x) * 4 + warp) * 4;
  const int t = int(bid.y);
  if (row0 >= p.n || t >= p.tokens) return;
  const int nrows = min(4, p.n - row0);
  const int nvec = p.k >> 3;
  device const uint4* w0 = reinterpret_cast<device const uint4*>(w + size_t(row0) * size_t(p.k));
  device const uint4* xb = reinterpret_cast<device const uint4*>(x + size_t(t) * size_t(p.ldx));

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (int v = lane; v < nvec; v += 32) {
    const uint4 xv = xb[v];
    const float4 x0(as_type<float>(xv.x << 16), as_type<float>(xv.x & 0xffff0000u),
                    as_type<float>(xv.y << 16), as_type<float>(xv.y & 0xffff0000u));
    const float4 x1(as_type<float>(xv.z << 16), as_type<float>(xv.z & 0xffff0000u),
                    as_type<float>(xv.w << 16), as_type<float>(xv.w & 0xffff0000u));
    {
      const uint4 wv = w0[v];
      const float4 f0(as_type<float>(wv.x << 16), as_type<float>(wv.x & 0xffff0000u),
                      as_type<float>(wv.y << 16), as_type<float>(wv.y & 0xffff0000u));
      const float4 f1(as_type<float>(wv.z << 16), as_type<float>(wv.z & 0xffff0000u),
                      as_type<float>(wv.w << 16), as_type<float>(wv.w & 0xffff0000u));
      a0 += dot(f0, x0) + dot(f1, x1);
    }
    if (nrows > 1) {
      const uint4 wv = w0[size_t(nvec) + v];
      const float4 f0(as_type<float>(wv.x << 16), as_type<float>(wv.x & 0xffff0000u),
                      as_type<float>(wv.y << 16), as_type<float>(wv.y & 0xffff0000u));
      const float4 f1(as_type<float>(wv.z << 16), as_type<float>(wv.z & 0xffff0000u),
                      as_type<float>(wv.w << 16), as_type<float>(wv.w & 0xffff0000u));
      a1 += dot(f0, x0) + dot(f1, x1);
    }
    if (nrows > 2) {
      const uint4 wv = w0[size_t(2 * nvec) + v];
      const float4 f0(as_type<float>(wv.x << 16), as_type<float>(wv.x & 0xffff0000u),
                      as_type<float>(wv.y << 16), as_type<float>(wv.y & 0xffff0000u));
      const float4 f1(as_type<float>(wv.z << 16), as_type<float>(wv.z & 0xffff0000u),
                      as_type<float>(wv.w << 16), as_type<float>(wv.w & 0xffff0000u));
      a2 += dot(f0, x0) + dot(f1, x1);
    }
    if (nrows > 3) {
      const uint4 wv = w0[size_t(3 * nvec) + v];
      const float4 f0(as_type<float>(wv.x << 16), as_type<float>(wv.x & 0xffff0000u),
                      as_type<float>(wv.y << 16), as_type<float>(wv.y & 0xffff0000u));
      const float4 f1(as_type<float>(wv.z << 16), as_type<float>(wv.z & 0xffff0000u),
                      as_type<float>(wv.w << 16), as_type<float>(wv.w & 0xffff0000u));
      a3 += dot(f0, x0) + dot(f1, x1);
    }
  }
  a0 = simd_sum(a0);
  if (nrows > 1) a1 = simd_sum(a1);
  if (nrows > 2) a2 = simd_sum(a2);
  if (nrows > 3) a3 = simd_sum(a3);
  if (lane == 0) {
    float vals[4] = {a0, a1, a2, a3};
    for (int i = 0; i < nrows; ++i) {
      float val = vals[i];
      const int row = row0 + i;
      const size_t yoff = size_t(t) * size_t(p.ldy) + size_t(row);
      if (p.has_res) {
        const size_t roff = size_t(t) * size_t(p.ld_res) + size_t(row);
        val += p.y_f32 ? reinterpret_cast<device const float*>(residual)[roff]
                       : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[roff]);
      }
      if (p.y_f32) reinterpret_cast<device float*>(y)[yoff] = val;
      else reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(val);
    }
  }
}

// Fast 2-rows/warp BF16 small-M (tokens = 2, 3, 4) GEMV for speculative verify (lm_head + large BF16 projections).
// Zero SRAM, shares BF16 weight loads across all kNb tokens and x loads across 2 rows/warp.
// Grid: (ceil(n / 8), 1), TG: 128 (4 SIMD groups = 8 rows/TG).
template <int kNb>
inline void bf16_2r_sm_impl(device const uint16_t* w,
                            device const uint16_t* x,
                            device uint8_t* y,
                            device const uint8_t* residual,
                            constant Bf16Params& p,
                            uint tid,
                            uint bid) {
  const int warp = int(tid >> 5);
  const int lane = int(tid & 31u);
  const int row0 = (int(bid) * 4 + warp) * 2;
  if (row0 >= p.n) return;
  const bool has_r1 = (row0 + 1) < p.n;
  const int nvec = p.k >> 3;
  device const uint4* w0 = reinterpret_cast<device const uint4*>(w + size_t(row0) * size_t(p.k));

  float a0[kNb], a1[kNb];
  #pragma unroll
  for (int b = 0; b < kNb; ++b) { a0[b] = 0.0f; a1[b] = 0.0f; }

  for (int v = lane; v < nvec; v += 32) {
    const uint4 wv0 = w0[v];
    const float4 f00(as_type<float>(wv0.x << 16), as_type<float>(wv0.x & 0xffff0000u),
                     as_type<float>(wv0.y << 16), as_type<float>(wv0.y & 0xffff0000u));
    const float4 f01(as_type<float>(wv0.z << 16), as_type<float>(wv0.z & 0xffff0000u),
                     as_type<float>(wv0.w << 16), as_type<float>(wv0.w & 0xffff0000u));
    float4 f10(0.0f), f11(0.0f);
    if (has_r1) {
      const uint4 wv1 = w0[size_t(nvec) + v];
      f10 = float4(as_type<float>(wv1.x << 16), as_type<float>(wv1.x & 0xffff0000u),
                   as_type<float>(wv1.y << 16), as_type<float>(wv1.y & 0xffff0000u));
      f11 = float4(as_type<float>(wv1.z << 16), as_type<float>(wv1.z & 0xffff0000u),
                   as_type<float>(wv1.w << 16), as_type<float>(wv1.w & 0xffff0000u));
    }
    const size_t xoff = size_t(v) * 8u;
    #pragma unroll
    for (int b = 0; b < kNb; ++b) {
      const uint4 xv = *reinterpret_cast<device const uint4*>(x + size_t(b) * size_t(p.ldx) + xoff);
      const float4 x0(as_type<float>(xv.x << 16), as_type<float>(xv.x & 0xffff0000u),
                      as_type<float>(xv.y << 16), as_type<float>(xv.y & 0xffff0000u));
      const float4 x1(as_type<float>(xv.z << 16), as_type<float>(xv.z & 0xffff0000u),
                      as_type<float>(xv.w << 16), as_type<float>(xv.w & 0xffff0000u));
      a0[b] += dot(f00, x0) + dot(f01, x1);
      if (has_r1) a1[b] += dot(f10, x0) + dot(f11, x1);
    }
  }
  #pragma unroll
  for (int b = 0; b < kNb; ++b) {
    float s0 = simd_sum(a0[b]);
    float s1 = has_r1 ? simd_sum(a1[b]) : 0.0f;
    if (lane == 0) {
      const size_t y0 = size_t(b) * size_t(p.ldy) + size_t(row0);
      if (p.has_res) {
        const size_t r0 = size_t(b) * size_t(p.ld_res) + size_t(row0);
        s0 += p.y_f32 ? reinterpret_cast<device const float*>(residual)[r0]
                      : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[r0]);
      }
      if (p.y_f32) reinterpret_cast<device float*>(y)[y0] = s0;
      else reinterpret_cast<device uint16_t*>(y)[y0] = f32_to_bf16(s0);
      if (has_r1) {
        const size_t y1 = y0 + 1u;
        if (p.has_res) {
          const size_t r1 = size_t(b) * size_t(p.ld_res) + size_t(row0 + 1);
          s1 += p.y_f32 ? reinterpret_cast<device const float*>(residual)[r1]
                        : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[r1]);
        }
        if (p.y_f32) reinterpret_cast<device float*>(y)[y1] = s1;
        else reinterpret_cast<device uint16_t*>(y)[y1] = f32_to_bf16(s1);
      }
    }
  }
}

#define DEF_BF16_SM(NAME, NB) \
kernel void NAME(device const uint16_t* w [[buffer(0)]], \
                 device const uint16_t* w_up [[buffer(1)]], \
                 device const uint16_t* x [[buffer(2)]], \
                 device uint8_t* y [[buffer(3)]], \
                 device const uint8_t* residual [[buffer(4)]], \
                 constant Bf16Params& p [[buffer(5)]], \
                 uint tid [[thread_position_in_threadgroup]], \
                 uint bid [[threadgroup_position_in_grid]]) { \
  (void)w_up; \
  bf16_2r_sm_impl<NB>(w, x, y, residual, p, tid, bid); \
}
DEF_BF16_SM(bf16_2r_t2_k, 2)
DEF_BF16_SM(bf16_2r_t3_k, 3)
DEF_BF16_SM(bf16_2r_t4_k, 4)
DEF_BF16_SM(bf16_2r_t8_k, 8)
#undef DEF_BF16_SM
// ---- BF16 simdgroup_half8x8 -> float8x8 tiled prefill GEMM (M >= 16, split linear / SwiGLU) ----
template <bool kGlu>
inline void bf16_gemm_sg_impl(device const uint16_t* w,
                              device const uint16_t* w_up,
                              device const uint16_t* x,
                              device uint8_t* y,
                              device const uint8_t* residual,
                              constant Bf16Params& p,
                              uint tid,
                              uint2 bid,
                              threadgroup half (*xs)[40],
                              threadgroup half (*ws)[40],
                              threadgroup half (*ws_up)[40],
                              threadgroup float (*out_s)[64]) {
  const int warp = int(tid >> 5);
  const int wm = warp >> 1;
  const int wn = warp & 1;
  const int m0 = int(bid.y) * 32;
  const int n0 = int(bid.x) * 64;

  simdgroup_float8x8 acc[2][4];
  simdgroup_float8x8 accu[kGlu ? 2 : 1][kGlu ? 4 : 1];
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 4; ++j) {
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      if (kGlu) accu[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

  for (int k0 = 0; k0 < p.k; k0 += 32) {
    {
      const int xr = int(tid >> 2);
      const int xc = int(tid & 3) * 8;
      threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(&xs[xr][xc]);
      if (m0 + xr < p.tokens) {
        const uint4 xv = *reinterpret_cast<device const uint4*>(x + size_t(m0 + xr) * p.ldx + k0 + xc);
        xdst[0] = bf16x4_to_h4(uint2(xv.x, xv.y));
        xdst[1] = bf16x4_to_h4(uint2(xv.z, xv.w));
      } else {
        xdst[0] = half4(0.0h);
        xdst[1] = half4(0.0h);
      }
    }
    // Load 64 rows x 32 K of W (256 uint4s -> 2 uint4s per thread across 128 threads)
    for (int p2 = 0; p2 < 2; ++p2) {
      const int idx = int(tid) + p2 * 128;
      const int wr = idx >> 2;
      const int wc = (idx & 3) * 8;
      threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(&ws[wr][wc]);
      if (n0 + wr < p.n) {
        const uint4 wv = *reinterpret_cast<device const uint4*>(w + size_t(n0 + wr) * p.k + k0 + wc);
        wdst[0] = bf16x4_to_h4(uint2(wv.x, wv.y));
        wdst[1] = bf16x4_to_h4(uint2(wv.z, wv.w));
        if (kGlu) {
          threadgroup half4* udst = reinterpret_cast<threadgroup half4*>(&ws_up[wr][wc]);
          const uint4 wuv = *reinterpret_cast<device const uint4*>(w_up + size_t(n0 + wr) * p.k + k0 + wc);
          udst[0] = bf16x4_to_h4(uint2(wuv.x, wuv.y));
          udst[1] = bf16x4_to_h4(uint2(wuv.z, wuv.w));
        }
      } else {
        wdst[0] = half4(0.0h); wdst[1] = half4(0.0h);
        if (kGlu) {
          threadgroup half4* udst = reinterpret_cast<threadgroup half4*>(&ws_up[wr][wc]);
          udst[0] = half4(0.0h); udst[1] = half4(0.0h);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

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
      if (kGlu) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          simdgroup_half8x8 b;
          simdgroup_load(b, &ws_up[wn * 32 + j * 8][kk], 40, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(accu[0][j], a0, b, accu[0][j]);
          simdgroup_multiply_accumulate(accu[1][j], a1, b, accu[1][j]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 4; ++j) simdgroup_store(acc[i][j], &out_s[wm * 16 + i * 8][wn * 32 + j * 8], 64);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (kGlu) {
    float g_reg[16];
    for (int k = 0; k < 16; ++k) {
      const int idx = int(tid) + k * 128;
      const int mr = idx >> 6, nc = idx & 63;
      const float g = out_s[mr][nc];
      g_reg[k] = g / (1.0f + exp(-g));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 4; ++j) simdgroup_store(accu[i][j], &out_s[wm * 16 + i * 8][wn * 32 + j * 8], 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = 0; k < 16; ++k) {
      const int idx = int(tid) + k * 128;
      const int mr = idx >> 6, nc = idx & 63;
      const int row = m0 + mr, col = n0 + nc;
      if (row >= p.tokens || col >= p.n) continue;
      float v = g_reg[k] * out_s[mr][nc];
      const size_t yoff = size_t(row) * p.ldy + col;
      if (p.has_res) {
        const size_t roff = size_t(row) * p.ld_res + col;
        v += p.y_f32 ? reinterpret_cast<device const float*>(residual)[roff]
                     : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[roff]);
      }
      if (p.y_f32) reinterpret_cast<device float*>(y)[yoff] = v;
      else reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(v);
    }
  } else {
    for (int idx = int(tid); idx < 32 * 64; idx += 128) {
      const int mr = idx >> 6, nc = idx & 63;
      const int row = m0 + mr, col = n0 + nc;
      if (row >= p.tokens || col >= p.n) continue;
      float v = out_s[mr][nc];
      const size_t yoff = size_t(row) * p.ldy + col;
      if (p.has_res) {
        const size_t roff = size_t(row) * p.ld_res + col;
        v += p.y_f32 ? reinterpret_cast<device const float*>(residual)[roff]
                     : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[roff]);
      }
      if (p.y_f32) reinterpret_cast<device float*>(y)[yoff] = v;
      else reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(v);
    }
  }
}

kernel void bf16_gemm_sg_lin_k(device const uint16_t* w [[buffer(0)]],
                               device const uint16_t* w_up [[buffer(1)]],
                               device const uint16_t* x [[buffer(2)]],
                               device uint8_t* y [[buffer(3)]],
                               device const uint8_t* residual [[buffer(4)]],
                               constant Bf16Params& p [[buffer(5)]],
                               uint2 tid2 [[thread_position_in_threadgroup]],
                               uint2 bid [[threadgroup_position_in_grid]]) {
  threadgroup union {
    struct {
      half xs[32][40];
      half ws[64][40];
    } ld;
    float out_s[32][64];
  } sm;
  bf16_gemm_sg_impl<false>(w, w_up, x, y, residual, p, tid2.x, bid, sm.ld.xs, sm.ld.ws, sm.ld.ws, sm.out_s);
}

kernel void bf16_gemm_sg64_lin_k(device const uint16_t* w [[buffer(0)]],
                                 device const uint16_t* w_up [[buffer(1)]],
                                 device const uint16_t* x [[buffer(2)]],
                                 device uint8_t* y [[buffer(3)]],
                                 device const uint8_t* residual [[buffer(4)]],
                                 constant Bf16Params& p [[buffer(5)]],
                                 uint2 tid2 [[thread_position_in_threadgroup]],
                                 uint2 bid [[threadgroup_position_in_grid]]) {
  (void)w_up;
  threadgroup union {
    struct {
      half xs[64][32];
      half ws[64][32];
    } ld;
    float out_s[32][64];
  } sm;
  const uint tid = tid2.x;
  const int warp = int(tid >> 5);
  const int wm = warp >> 1;
  const int wn = warp & 1;
  const int m0 = int(bid.y) * 64;
  const int n0 = int(bid.x) * 64;

  simdgroup_float8x8 acc[4][4];
  #pragma unroll
  for (int i = 0; i < 4; ++i)
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const int xr0 = int(tid >> 2);
  const int xc = int(tid & 3) * 8;
  const bool valid_x0 = (m0 + xr0 < p.tokens);
  const bool valid_x1 = (m0 + xr0 + 32 < p.tokens);
  const bool valid_w0 = (n0 + xr0 < p.n);
  const bool valid_w1 = (n0 + xr0 + 32 < p.n);
  device const uint16_t* xp0 = x + size_t(m0 + xr0) * p.ldx + xc;
  device const uint16_t* xp1 = x + size_t(m0 + xr0 + 32) * p.ldx + xc;
  device const uint16_t* wp0 = w + size_t(n0 + xr0) * p.k + xc;
  device const uint16_t* wp1 = w + size_t(n0 + xr0 + 32) * p.k + xc;

  for (int k0 = 0; k0 < p.k; k0 += 32) {
    {
      threadgroup half4* xdst0 = reinterpret_cast<threadgroup half4*>(&sm.ld.xs[xr0][xc]);
      if (valid_x0) {
        const uint4 xv = *reinterpret_cast<device const uint4*>(xp0 + k0);
        xdst0[0] = bf16x4_to_h4(uint2(xv.x, xv.y));
        xdst0[1] = bf16x4_to_h4(uint2(xv.z, xv.w));
      } else {
        xdst0[0] = half4(0.0h); xdst0[1] = half4(0.0h);
      }
      threadgroup half4* xdst1 = reinterpret_cast<threadgroup half4*>(&sm.ld.xs[xr0 + 32][xc]);
      if (valid_x1) {
        const uint4 xv = *reinterpret_cast<device const uint4*>(xp1 + k0);
        xdst1[0] = bf16x4_to_h4(uint2(xv.x, xv.y));
        xdst1[1] = bf16x4_to_h4(uint2(xv.z, xv.w));
      } else {
        xdst1[0] = half4(0.0h); xdst1[1] = half4(0.0h);
      }
    }
    {
      threadgroup half4* wdst0 = reinterpret_cast<threadgroup half4*>(&sm.ld.ws[xr0][xc]);
      if (valid_w0) {
        const uint4 wv = *reinterpret_cast<device const uint4*>(wp0 + k0);
        wdst0[0] = bf16x4_to_h4(uint2(wv.x, wv.y));
        wdst0[1] = bf16x4_to_h4(uint2(wv.z, wv.w));
      } else {
        wdst0[0] = half4(0.0h); wdst0[1] = half4(0.0h);
      }
      threadgroup half4* wdst1 = reinterpret_cast<threadgroup half4*>(&sm.ld.ws[xr0 + 32][xc]);
      if (valid_w1) {
        const uint4 wv = *reinterpret_cast<device const uint4*>(wp1 + k0);
        wdst1[0] = bf16x4_to_h4(uint2(wv.x, wv.y));
        wdst1[1] = bf16x4_to_h4(uint2(wv.z, wv.w));
      } else {
        wdst1[0] = half4(0.0h); wdst1[1] = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int kk = 0; kk < 32; kk += 8) {
      simdgroup_half8x8 a0, a1, a2, a3;
      simdgroup_load(a0, &sm.ld.xs[wm * 32 + 0][kk], 32);
      simdgroup_load(a1, &sm.ld.xs[wm * 32 + 8][kk], 32);
      simdgroup_load(a2, &sm.ld.xs[wm * 32 + 16][kk], 32);
      simdgroup_load(a3, &sm.ld.xs[wm * 32 + 24][kk], 32);
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        simdgroup_half8x8 b;
        simdgroup_load(b, &sm.ld.ws[wn * 32 + j * 8][kk], 32, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][j], a0, b, acc[0][j]);
        simdgroup_multiply_accumulate(acc[1][j], a1, b, acc[1][j]);
        simdgroup_multiply_accumulate(acc[2][j], a2, b, acc[2][j]);
        simdgroup_multiply_accumulate(acc[3][j], a3, b, acc[3][j]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const int nc_fixed = int(tid & 63u);
  const int col_fixed = n0 + nc_fixed;

  for (int half_m = 0; half_m < 2; ++half_m) {
    if (wm == half_m) {
      #pragma unroll
      for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) simdgroup_store(acc[i][j], &sm.out_s[i * 8][wn * 32 + j * 8], 64);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (col_fixed < p.n) {
      const int m_off = m0 + half_m * 32;
      for (int idx = int(tid); idx < 32 * 64; idx += 128) {
        const int mr = idx >> 6;
        const int row = m_off + mr;
        if (row >= p.tokens) continue;
        float v = sm.out_s[mr][nc_fixed];
        const size_t yoff = size_t(row) * p.ldy + col_fixed;
        if (p.has_res) {
          const size_t roff = size_t(row) * p.ld_res + col_fixed;
          v += p.y_f32 ? reinterpret_cast<device const float*>(residual)[roff]
                       : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[roff]);
        }
        if (p.y_f32) reinterpret_cast<device float*>(y)[yoff] = v;
        else reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(v);
      }
    }
    if (half_m == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void bf16_gemm_sg_glu_k(device const uint16_t* w [[buffer(0)]],
                               device const uint16_t* w_up [[buffer(1)]],
                               device const uint16_t* x [[buffer(2)]],
                               device uint8_t* y [[buffer(3)]],
                               device const uint8_t* residual [[buffer(4)]],
                               constant Bf16Params& p [[buffer(5)]],
                               uint2 tid2 [[thread_position_in_threadgroup]],
                               uint2 bid [[threadgroup_position_in_grid]]) {
  threadgroup union {
    struct {
      half xs[32][40];
      half ws[64][40];
      half ws_up[64][40];
    } ld;
    float out_s[32][64];
  } sm;
  bf16_gemm_sg_impl<true>(w, w_up, x, y, residual, p, tid2.x, bid, sm.ld.xs, sm.ld.ws, sm.ld.ws_up, sm.out_s);
}

// High-occupancy 16x32x32 BF16 linear prefill GEMM for small N (<= 512) or low-grid M.
// Grid: (ceil(n / 32), ceil(tokens / 16)), TG: 128 (4 warps = 16x8 each, 3.8 KB SRAM).
kernel void bf16_gemm_sg16x32_lin_k(device const uint16_t* w [[buffer(0)]],
                                    device const uint16_t* w_up [[buffer(1)]],
                                    device const uint16_t* x [[buffer(2)]],
                                    device uint8_t* y [[buffer(3)]],
                                    device const uint8_t* residual [[buffer(4)]],
                                    constant Bf16Params& p [[buffer(5)]],
                                    uint2 tid2 [[thread_position_in_threadgroup]],
                                    uint2 bid [[threadgroup_position_in_grid]]) {
  (void)w_up;
  threadgroup union {
    struct {
      half xs[16][40];
      half ws[32][40];
    } ld;
    float out_s[16][32];
  } sm;
  const uint tid = tid2.x;
  const int warp = int(tid >> 5);  // 0..3 (8 N-cols each -> 32)
  const int m0 = int(bid.y) * 16;
  const int n0 = int(bid.x) * 32;

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const int xr = int(tid >> 2);      // 0..15 for tid<64
  const int xc = int(tid & 3u) * 8;  // 0, 8, 16, 24
  const bool valid_x = (tid < 64u) && (m0 + xr < p.tokens);
  const int wr = int(tid >> 2);      // 0..31 for tid<128
  const int wc = int(tid & 3u) * 8;
  const bool valid_w = (n0 + wr < p.n);

  device const uint16_t* xp = x + size_t(m0 + xr) * size_t(p.ldx) + size_t(xc);
  device const uint16_t* wp = w + size_t(n0 + wr) * size_t(p.k) + size_t(wc);
  threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(&sm.ld.xs[xr & 15][xc]);
  threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(&sm.ld.ws[wr][wc]);

  for (int k0 = 0; k0 < p.k; k0 += 32) {
    if (tid < 64u) {
      if (valid_x) {
        const uint4 xv = *reinterpret_cast<device const uint4*>(xp + k0);
        xdst[0] = bf16x4_to_h4(uint2(xv.x, xv.y));
        xdst[1] = bf16x4_to_h4(uint2(xv.z, xv.w));
      } else {
        xdst[0] = half4(0.0h);
        xdst[1] = half4(0.0h);
      }
    }
    if (valid_w) {
      const uint4 wv = *reinterpret_cast<device const uint4*>(wp + k0);
      wdst[0] = bf16x4_to_h4(uint2(wv.x, wv.y));
      wdst[1] = bf16x4_to_h4(uint2(wv.z, wv.w));
    } else {
      wdst[0] = half4(0.0h);
      wdst[1] = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int kk = 0; kk < 32; kk += 8) {
      simdgroup_half8x8 a0, a1, b;
      simdgroup_load(a0, &sm.ld.xs[0][kk], 40);
      simdgroup_load(a1, &sm.ld.xs[8][kk], 40);
      simdgroup_load(b, &sm.ld.ws[warp * 8][kk], 40, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc0, a0, b, acc0);
      simdgroup_multiply_accumulate(acc1, a1, b, acc1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  simdgroup_store(acc0, &sm.out_s[0][warp * 8], 32);
  simdgroup_store(acc1, &sm.out_s[8][warp * 8], 32);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int idx = int(tid); idx < 16 * 32; idx += 128) {
    const int mr = idx >> 5, nc = idx & 31;
    const int row = m0 + mr, col = n0 + nc;
    if (row >= p.tokens || col >= p.n) continue;
    float v = sm.out_s[mr][nc];
    const size_t yoff = size_t(row) * size_t(p.ldy) + size_t(col);
    if (p.has_res) {
      const size_t roff = size_t(row) * size_t(p.ld_res) + size_t(col);
      v += p.y_f32 ? reinterpret_cast<device const float*>(residual)[roff]
                   : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[roff]);
    }
    if (p.y_f32) reinterpret_cast<device float*>(y)[yoff] = v;
    else reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(v);
  }
}

// Skinny-M/N 8x16x32 4-warp K-split BF16 linear GEMM (zero cross-warp barriers in K loop, 7.5 KB SRAM).
// Grid: (ceil(n / 16), ceil(tokens / 8)), TG: 128.
kernel void bf16_gemm8x16_ks4_lin_k(device const uint16_t* w [[buffer(0)]],
                                    device const uint16_t* w_up [[buffer(1)]],
                                    device const uint16_t* x [[buffer(2)]],
                                    device uint8_t* y [[buffer(3)]],
                                    device const uint8_t* residual [[buffer(4)]],
                                    constant Bf16Params& p [[buffer(5)]],
                                    uint2 tid2 [[thread_position_in_threadgroup]],
                                    uint2 bid [[threadgroup_position_in_grid]]) {
  (void)w_up;
  threadgroup union {
    struct {
      half xs[4][8][40];
      half ws[4][16][40];
    } ld;
    float part[4][8][16];
  } sm;
  const uint tid = tid2.x;
  const int warp = int(tid >> 5);   // 0..3 K-slice
  const int lane = int(tid & 31u);  // 0..31
  const int m0 = int(bid.y) * 8;
  const int n0 = int(bid.x) * 16;
  if (n0 >= p.n) return;

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const int xr = lane >> 2;         // 0..7
  const int xc = (lane & 3) * 8;    // 0, 8, 16, 24
  const bool valid_x = (m0 + xr) < p.tokens;
  const bool valid_w0 = (n0 + xr) < p.n;
  const bool valid_w1 = (n0 + xr + 8) < p.n;

  device const uint16_t* xp = x + size_t(m0 + xr) * size_t(p.ldx) + size_t(xc);
  device const uint16_t* wp0 = w + size_t(n0 + xr) * size_t(p.k) + size_t(xc);
  device const uint16_t* wp1 = w + size_t(n0 + xr + 8) * size_t(p.k) + size_t(xc);
  threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(&sm.ld.xs[warp][xr][xc]);
  threadgroup half4* wdst0 = reinterpret_cast<threadgroup half4*>(&sm.ld.ws[warp][xr][xc]);
  threadgroup half4* wdst1 = reinterpret_cast<threadgroup half4*>(&sm.ld.ws[warp][xr + 8][xc]);

  for (int k0 = warp * 32; k0 < p.k; k0 += 128) {
    if (valid_x) {
      const uint4 xv = *reinterpret_cast<device const uint4*>(xp + k0);
      xdst[0] = bf16x4_to_h4(uint2(xv.x, xv.y));
      xdst[1] = bf16x4_to_h4(uint2(xv.z, xv.w));
    } else {
      xdst[0] = half4(0.0h);
      xdst[1] = half4(0.0h);
    }
    if (valid_w0) {
      const uint4 wv = *reinterpret_cast<device const uint4*>(wp0 + k0);
      wdst0[0] = bf16x4_to_h4(uint2(wv.x, wv.y));
      wdst0[1] = bf16x4_to_h4(uint2(wv.z, wv.w));
    } else {
      wdst0[0] = half4(0.0h);
      wdst0[1] = half4(0.0h);
    }
    if (valid_w1) {
      const uint4 wv = *reinterpret_cast<device const uint4*>(wp1 + k0);
      wdst1[0] = bf16x4_to_h4(uint2(wv.x, wv.y));
      wdst1[1] = bf16x4_to_h4(uint2(wv.z, wv.w));
    } else {
      wdst1[0] = half4(0.0h);
      wdst1[1] = half4(0.0h);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int kk = 0; kk < 32; kk += 8) {
      simdgroup_half8x8 a, b0, b1;
      simdgroup_load(a, &sm.ld.xs[warp][0][kk], 40);
      simdgroup_load(b0, &sm.ld.ws[warp][0][kk], 40, ulong2(0, 0), true);
      simdgroup_load(b1, &sm.ld.ws[warp][8][kk], 40, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc0, a, b0, acc0);
      simdgroup_multiply_accumulate(acc1, a, b1, acc1);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_store(acc0, &sm.part[warp][0][0], 16);
  simdgroup_store(acc1, &sm.part[warp][0][8], 16);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int mr = int(tid >> 4);   // 0..7
  const int nc = int(tid & 15u);  // 0..15
  const int row = m0 + mr;
  const int col = n0 + nc;
  if (row < p.tokens && col < p.n) {
    float v = (sm.part[0][mr][nc] + sm.part[1][mr][nc]) + (sm.part[2][mr][nc] + sm.part[3][mr][nc]);
    const size_t yoff = size_t(row) * size_t(p.ldy) + size_t(col);
    if (p.has_res) {
      const size_t roff = size_t(row) * size_t(p.ld_res) + size_t(col);
      v += p.y_f32 ? reinterpret_cast<device const float*>(residual)[roff]
                   : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[roff]);
    }
    if (p.y_f32) reinterpret_cast<device float*>(y)[yoff] = v;
    else reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(v);
  }
}

// Stacked HC down + inject, one token. Keep fp8_1r_k's 256-thread reduction order.
kernel void fp8_down_t1_k(device const uint8_t* w [[buffer(0)]],
                          device const uint8_t* w_up [[buffer(1)]],
                          device const float* row_sc [[buffer(2)]],
                          device const float* row_sc_up [[buffer(3)]],
                          device const uint16_t* x [[buffer(4)]],
                          device uint8_t* y [[buffer(5)]],
                          device const uint8_t* residual [[buffer(6)]],
                          constant Fp8Params& p [[buffer(7)]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint2 bid [[threadgroup_position_in_grid]],
                          uint simd_lane [[thread_index_in_simdgroup]],
                          uint simd_id [[simdgroup_index_in_threadgroup]]) {
  (void)w_up; (void)row_sc_up; (void)residual; (void)p;
  const int row = int(bid.x);
  device const uint4* wr = reinterpret_cast<device const uint4*>(w + size_t(row) * 8192);
  float acc = 0.0f;
  #pragma unroll
  for (int v = int(tid); v < 512; v += 256) {
    const uint4 q = wr[v];
    const half4 d0 = e4m3x4_to_h4_raw(q.x);
    const half4 d1 = e4m3x4_to_h4_raw(q.y);
    const half4 d2 = e4m3x4_to_h4_raw(q.z);
    const half4 d3 = e4m3x4_to_h4_raw(q.w);
    const int c0 = v << 4;
    device const uint16_t* xb = x + c0;
    const uint4 x0 = *reinterpret_cast<device const uint4*>(xb);
    const uint4 x1 = *reinterpret_cast<device const uint4*>(xb + 8);
    const half4 v0(half(as_type<float>(x0.x << 16)), half(as_type<float>(x0.x & 0xffff0000u)),
                   half(as_type<float>(x0.y << 16)), half(as_type<float>(x0.y & 0xffff0000u)));
    const half4 v1(half(as_type<float>(x0.z << 16)), half(as_type<float>(x0.z & 0xffff0000u)),
                   half(as_type<float>(x0.w << 16)), half(as_type<float>(x0.w & 0xffff0000u)));
    const half4 v2(half(as_type<float>(x1.x << 16)), half(as_type<float>(x1.x & 0xffff0000u)),
                   half(as_type<float>(x1.y << 16)), half(as_type<float>(x1.y & 0xffff0000u)));
    const half4 v3(half(as_type<float>(x1.z << 16)), half(as_type<float>(x1.z & 0xffff0000u)),
                   half(as_type<float>(x1.w << 16)), half(as_type<float>(x1.w & 0xffff0000u)));
    acc += (float(dot(d0, v0)) + float(dot(d1, v1))) + (float(dot(d2, v2)) + float(dot(d3, v3)));
  }

  threadgroup float red[8];
  const float ws = simd_sum(acc);
  if (simd_lane == 0) red[simd_id] = ws;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    const float sg = row_sc[row] * 256.0f;
    float val = ((red[0] + red[1]) + (red[2] + red[3]) + (red[4] + red[5]) + (red[6] + red[7])) * sg;
    reinterpret_cast<device uint16_t*>(y)[row] = f32_to_bf16(val);
  }
}

// Three-token HC verification shares each decoded weight pack across all three inputs.
kernel void fp8_down_t3_k(device const uint8_t* w [[buffer(0)]],
                          device const uint8_t* w_up [[buffer(1)]],
                          device const float* row_sc [[buffer(2)]],
                          device const float* row_sc_up [[buffer(3)]],
                          device const uint16_t* x [[buffer(4)]],
                          device uint8_t* y [[buffer(5)]],
                          device const uint8_t* residual [[buffer(6)]],
                          constant Fp8Params& p [[buffer(7)]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint2 bid [[threadgroup_position_in_grid]],
                          uint simd_lane [[thread_index_in_simdgroup]],
                          uint simd_id [[simdgroup_index_in_threadgroup]]) {
  (void)w_up; (void)row_sc_up; (void)residual; (void)p;
  constexpr int rows = 2;
  const int first = int(bid.x) * rows;
  device const uint4* wr = reinterpret_cast<device const uint4*>(w + size_t(first) * 8192);
  float acc[rows][3] = {};
  #pragma unroll
  for (int v = int(tid); v < 512; v += 256) {
    half4 d0[rows], d1[rows], d2[rows], d3[rows];
    #pragma unroll
    for (int r = 0; r < rows; ++r) {
      const uint4 q = wr[r * 512 + v];
      d0[r] = e4m3x4_to_h4_raw(q.x);
      d1[r] = e4m3x4_to_h4_raw(q.y);
      d2[r] = e4m3x4_to_h4_raw(q.z);
      d3[r] = e4m3x4_to_h4_raw(q.w);
    }
    const int c0 = v << 4;
    for (int b = 0; b < 3; ++b) {
      device const uint16_t* xb = x + size_t(b) * 8192 + c0;
      const uint4 x0 = *reinterpret_cast<device const uint4*>(xb);
      const uint4 x1 = *reinterpret_cast<device const uint4*>(xb + 8);
      const half4 v0(half(as_type<float>(x0.x << 16)), half(as_type<float>(x0.x & 0xffff0000u)),
                     half(as_type<float>(x0.y << 16)), half(as_type<float>(x0.y & 0xffff0000u)));
      const half4 v1(half(as_type<float>(x0.z << 16)), half(as_type<float>(x0.z & 0xffff0000u)),
                     half(as_type<float>(x0.w << 16)), half(as_type<float>(x0.w & 0xffff0000u)));
      const half4 v2(half(as_type<float>(x1.x << 16)), half(as_type<float>(x1.x & 0xffff0000u)),
                     half(as_type<float>(x1.y << 16)), half(as_type<float>(x1.y & 0xffff0000u)));
      const half4 v3(half(as_type<float>(x1.z << 16)), half(as_type<float>(x1.z & 0xffff0000u)),
                     half(as_type<float>(x1.w << 16)), half(as_type<float>(x1.w & 0xffff0000u)));
      #pragma unroll
      for (int r = 0; r < rows; ++r)
        acc[r][b] += (float(dot(d0[r], v0)) + float(dot(d1[r], v1))) + (float(dot(d2[r], v2)) + float(dot(d3[r], v3)));
    }
  }
  threadgroup float red[rows][3][8];
  #pragma unroll
  for (int r = 0; r < rows; ++r) {
    for (int b = 0; b < 3; ++b) {
      const float ws = simd_sum(acc[r][b]);
      if (simd_lane == 0) red[r][b][simd_id] = ws;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < uint(rows * 3)) {
    const int r = int(tid) / 3;
    const int b = int(tid) % 3;
    const int row = first + r;
    const float sg = row_sc[row] * 256.0f;
    float val = ((red[r][b][0] + red[r][b][1]) + (red[r][b][2] + red[r][b][3]) +
                 (red[r][b][4] + red[r][b][5]) + (red[r][b][6] + red[r][b][7])) * sg;
    const size_t yoff = size_t(b) * 320 + size_t(row);
    reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(val);
  }
}

// Fast 1-row/TG FP8 E4M3 x BF16 decode GEMV for small/medium N (128 or 256 threads/row, 4-token weight reuse).
// Grid: (n, ceil(tokens / 4)), TG: kThreads.
template <int kThreads, int kTok>
inline void fp8_1r_impl(device const uint8_t* w,
                        device const float* row_sc,
                        device const uint16_t* x,
                        device uint8_t* y,
                        device const uint8_t* residual,
                        constant Fp8Params& p,
                        uint tid,
                        uint2 bid,
                        uint simd_lane,
                        uint simd_id,
                        threadgroup float (*red)[kThreads >> 5]) {
  constexpr int kWarps = kThreads >> 5;
  constexpr int kMaxB = (kTok == 1) ? 1 : ((kTok == 8) ? 8 : 4);
  const int row = int(bid.x);
  const int t0 = (kTok == 1 || kTok == 8) ? 0 : int(bid.y) * 4;
  const int nb = (kTok == 1) ? 1 : ((kTok == 8) ? min(8, p.tokens) : min(4, p.tokens - t0));
  if (row >= p.n || nb <= 0) return;

  const int n16 = p.k >> 4;
  device const uint4* wr = reinterpret_cast<device const uint4*>(w + size_t(row) * size_t(p.k));
  float acc[kMaxB];
  #pragma unroll
  for (int b = 0; b < kMaxB; ++b) acc[b] = 0.0f;
  for (int v = int(tid); v < n16; v += kThreads) {
    const uint4 q = wr[v];
    const half4 d0 = e4m3x4_to_h4_raw(q.x);
    const half4 d1 = e4m3x4_to_h4_raw(q.y);
    const half4 d2 = e4m3x4_to_h4_raw(q.z);
    const half4 d3 = e4m3x4_to_h4_raw(q.w);
    const int c0 = v << 4;
    #pragma unroll
    for (int b = 0; b < kMaxB; ++b) {
      if (kTok != 1 && b >= nb) break;
      device const uint16_t* xb = x + size_t(t0 + b) * size_t(p.ldx) + c0;
      const uint4 x0 = *reinterpret_cast<device const uint4*>(xb);
      const uint4 x1 = *reinterpret_cast<device const uint4*>(xb + 8);
      const half4 v0 = bf16x4_to_h4(uint2(x0.x, x0.y));
      const half4 v1 = bf16x4_to_h4(uint2(x0.z, x0.w));
      const half4 v2 = bf16x4_to_h4(uint2(x1.x, x1.y));
      const half4 v3 = bf16x4_to_h4(uint2(x1.z, x1.w));
      const half4 pr = fma(d0, v0, fma(d1, v1, fma(d2, v2, d3 * v3)));
      acc[b] += float(pr.x + pr.y) + float(pr.z + pr.w);
    }
  }
  #pragma unroll
  for (int b = 0; b < kMaxB; ++b) {
    if (kTok != 1 && b >= nb) break;
    const float ws = simd_sum(acc[b]);
    if (simd_lane == 0) red[b][simd_id] = ws;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < uint(nb)) {
    const int b = int(tid);
    const float sg = (p.has_row_scale ? row_sc[row] : seg_scale(row, p.seg_end, p.seg_sc)) * 256.0f;
    float sum = 0.0f;
    #pragma unroll
    for (int w_i = 0; w_i < kWarps; ++w_i) sum += red[b][w_i];
    float val = sum * sg;
    const size_t yoff = size_t(t0 + b) * size_t(p.ldy) + size_t(row);
    if (p.has_res) {
      const size_t roff = size_t(t0 + b) * size_t(p.ld_res) + size_t(row);
      val += p.y_f32 ? reinterpret_cast<device const float*>(residual)[roff]
                     : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[roff]);
    }
    val = apply_sq_relu_clamp(val, p.sq_relu_clamp);
    if (p.y_f32) reinterpret_cast<device float*>(y)[yoff] = val;
    else reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(val);
  }
}

kernel void fp8_1r_k(device const uint8_t* w [[buffer(0)]],
                     device const uint8_t* w_up [[buffer(1)]],
                     device const float* row_sc [[buffer(2)]],
                     device const float* row_sc_up [[buffer(3)]],
                     device const uint16_t* x [[buffer(4)]],
                     device uint8_t* y [[buffer(5)]],
                     device const uint8_t* residual [[buffer(6)]],
                     constant Fp8Params& p [[buffer(7)]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint2 bid [[threadgroup_position_in_grid]],
                     uint simd_lane [[thread_index_in_simdgroup]],
                     uint simd_id [[simdgroup_index_in_threadgroup]]) {
  (void)w_up; (void)row_sc_up;
  threadgroup float red[4][8];
  fp8_1r_impl<256, 0>(w, row_sc, x, y, residual, p, tid, bid, simd_lane, simd_id, red);
}

kernel void fp8_1r_128_t1_k(device const uint8_t* w [[buffer(0)]],
                            device const uint8_t* w_up [[buffer(1)]],
                            device const float* row_sc [[buffer(2)]],
                            device const float* row_sc_up [[buffer(3)]],
                            device const uint16_t* x [[buffer(4)]],
                            device uint8_t* y [[buffer(5)]],
                            device const uint8_t* residual [[buffer(6)]],
                            constant Fp8Params& p [[buffer(7)]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint2 bid [[threadgroup_position_in_grid]],
                            uint simd_lane [[thread_index_in_simdgroup]],
                            uint simd_id [[simdgroup_index_in_threadgroup]]) {
  (void)w_up; (void)row_sc_up;
  threadgroup float red[1][4];
  fp8_1r_impl<128, 1>(w, row_sc, x, y, residual, p, tid, bid, simd_lane, simd_id, red);
}

kernel void fp8_1r_128_k(device const uint8_t* w [[buffer(0)]],
                         device const uint8_t* w_up [[buffer(1)]],
                         device const float* row_sc [[buffer(2)]],
                         device const float* row_sc_up [[buffer(3)]],
                         device const uint16_t* x [[buffer(4)]],
                         device uint8_t* y [[buffer(5)]],
                         device const uint8_t* residual [[buffer(6)]],
                         constant Fp8Params& p [[buffer(7)]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint2 bid [[threadgroup_position_in_grid]],
                         uint simd_lane [[thread_index_in_simdgroup]],
                         uint simd_id [[simdgroup_index_in_threadgroup]]) {
  (void)w_up; (void)row_sc_up;
  threadgroup float red[4][4];
  fp8_1r_impl<128, 0>(w, row_sc, x, y, residual, p, tid, bid, simd_lane, simd_id, red);
}

// Single-pass 1-row/TG FP8 decode GEMV for 5..8 tokens (avoids reading weights twice at by=1).
// Grid: (n, 1), TG: 128.
kernel void fp8_1r_128_t8_k(device const uint8_t* w [[buffer(0)]],
                            device const uint8_t* w_up [[buffer(1)]],
                            device const float* row_sc [[buffer(2)]],
                            device const float* row_sc_up [[buffer(3)]],
                            device const uint16_t* x [[buffer(4)]],
                            device uint8_t* y [[buffer(5)]],
                            device const uint8_t* residual [[buffer(6)]],
                            constant Fp8Params& p [[buffer(7)]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint2 bid [[threadgroup_position_in_grid]],
                            uint simd_lane [[thread_index_in_simdgroup]],
                            uint simd_id [[simdgroup_index_in_threadgroup]]) {
  (void)w_up; (void)row_sc_up;
  threadgroup float red[8][4];
  fp8_1r_impl<128, 8>(w, row_sc, x, y, residual, p, tid, bid, simd_lane, simd_id, red);
}

// ---- FP8 simdgroup_half8x8 -> float8x8 tiled prefill GEMM (M >= 16, split linear / SwiGLU) ----
// Uses register bit-shift E4M3 -> half4 (zero fp8_lut SRAM, zero LUT barrier), half4 vectorized stores,
// padded threadgroup stride (40 halves) to avoid bank conflicts, and * 256.0f folded once at epilogue.
template <bool kGlu>
inline void fp8_gemm_sg_impl(device const uint8_t* w,
                             device const uint8_t* w_up,
                             device const float* row_sc,
                             device const float* row_sc_up,
                             device const uint16_t* x,
                             device uint8_t* y,
                             device const uint8_t* residual,
                             constant Fp8Params& p,
                             uint tid,
                             uint2 bid,
                             threadgroup half (*xs)[40],
                             threadgroup half (*ws)[40],
                             threadgroup half (*ws_up)[40],
                             threadgroup float (*out_s)[64]) {
  const int warp = int(tid >> 5);
  const int wm = warp >> 1;
  const int wn = warp & 1;
  const int m0 = int(bid.y) * 32;
  const int n0 = int(bid.x) * 64;

  simdgroup_float8x8 acc[2][4];
  simdgroup_float8x8 accu[kGlu ? 2 : 1][kGlu ? 4 : 1];
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 4; ++j) {
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      if (kGlu) accu[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

  for (int k0 = 0; k0 < p.k; k0 += 32) {
    {
      const int xr = int(tid >> 2);
      const int xc = int(tid & 3) * 8;
      threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(&xs[xr][xc]);
      if (m0 + xr < p.tokens) {
        const uint4 xv = *reinterpret_cast<device const uint4*>(x + size_t(m0 + xr) * p.ldx + k0 + xc);
        xdst[0] = half4(half(as_type<float>(xv.x << 16)), half(as_type<float>(xv.x & 0xffff0000u)),
                        half(as_type<float>(xv.y << 16)), half(as_type<float>(xv.y & 0xffff0000u)));
        xdst[1] = half4(half(as_type<float>(xv.z << 16)), half(as_type<float>(xv.z & 0xffff0000u)),
                        half(as_type<float>(xv.w << 16)), half(as_type<float>(xv.w & 0xffff0000u)));
      } else {
        xdst[0] = half4(0.0h);
        xdst[1] = half4(0.0h);
      }
    }
    // Load 64 rows x 32 K of FP8 W (128 uint4s = 1 uint4 per thread across 128 threads -> 16 bytes each)
    {
      const int wr = int(tid >> 1);
      const int wc = int(tid & 1) * 16;
      threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(&ws[wr][wc]);
      if (n0 + wr < p.n) {
        const uint4 q = *reinterpret_cast<device const uint4*>(w + size_t(n0 + wr) * p.k + k0 + wc);
        wdst[0] = e4m3x4_to_h4_raw(q.x);
        wdst[1] = e4m3x4_to_h4_raw(q.y);
        wdst[2] = e4m3x4_to_h4_raw(q.z);
        wdst[3] = e4m3x4_to_h4_raw(q.w);
        if (kGlu) {
          threadgroup half4* udst = reinterpret_cast<threadgroup half4*>(&ws_up[wr][wc]);
          const uint4 qu = *reinterpret_cast<device const uint4*>(w_up + size_t(n0 + wr) * p.k + k0 + wc);
          udst[0] = e4m3x4_to_h4_raw(qu.x);
          udst[1] = e4m3x4_to_h4_raw(qu.y);
          udst[2] = e4m3x4_to_h4_raw(qu.z);
          udst[3] = e4m3x4_to_h4_raw(qu.w);
        }
      } else {
        wdst[0] = half4(0.0h); wdst[1] = half4(0.0h); wdst[2] = half4(0.0h); wdst[3] = half4(0.0h);
        if (kGlu) {
          threadgroup half4* udst = reinterpret_cast<threadgroup half4*>(&ws_up[wr][wc]);
          udst[0] = half4(0.0h); udst[1] = half4(0.0h); udst[2] = half4(0.0h); udst[3] = half4(0.0h);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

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
      if (kGlu) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          simdgroup_half8x8 b;
          simdgroup_load(b, &ws_up[wn * 32 + j * 8][kk], 40, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(accu[0][j], a0, b, accu[0][j]);
          simdgroup_multiply_accumulate(accu[1][j], a1, b, accu[1][j]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 4; ++j) simdgroup_store(acc[i][j], &out_s[wm * 16 + i * 8][wn * 32 + j * 8], 64);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (kGlu) {
    float g_reg[16];
    for (int k = 0; k < 16; ++k) {
      const int idx = int(tid) + k * 128;
      const int mr = idx >> 6, nc = idx & 63;
      const int col = n0 + nc;
      const float sg = (col < p.n) ? ((p.has_row_scale ? row_sc[col] : seg_scale(col, p.seg_end, p.seg_sc)) * 256.0f) : 0.0f;
      const float g = out_s[mr][nc] * sg;
      g_reg[k] = g / (1.0f + exp(-g));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 4; ++j) simdgroup_store(accu[i][j], &out_s[wm * 16 + i * 8][wn * 32 + j * 8], 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = 0; k < 16; ++k) {
      const int idx = int(tid) + k * 128;
      const int mr = idx >> 6, nc = idx & 63;
      const int row = m0 + mr, col = n0 + nc;
      if (row >= p.tokens || col >= p.n) continue;
      const float su = (p.has_row_scale ? row_sc_up[col] : seg_scale(col, p.seg_up_end, p.seg_up_sc)) * 256.0f;
      float v = g_reg[k] * (out_s[mr][nc] * su);
      const size_t yoff = size_t(row) * p.ldy + col;
      if (p.has_res) {
        const size_t roff = size_t(row) * p.ld_res + col;
        v += p.y_f32 ? reinterpret_cast<device const float*>(residual)[roff]
                     : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[roff]);
      }
      if (p.y_f32) reinterpret_cast<device float*>(y)[yoff] = v;
      else reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(v);
    }
  } else {
    for (int idx = int(tid); idx < 32 * 64; idx += 128) {
      const int mr = idx >> 6, nc = idx & 63;
      const int row = m0 + mr, col = n0 + nc;
      if (row >= p.tokens || col >= p.n) continue;
      const float sg = (p.has_row_scale ? row_sc[col] : seg_scale(col, p.seg_end, p.seg_sc)) * 256.0f;
      float v = out_s[mr][nc] * sg;
      const size_t yoff = size_t(row) * p.ldy + col;
      if (p.has_res) {
        const size_t roff = size_t(row) * p.ld_res + col;
        v += p.y_f32 ? reinterpret_cast<device const float*>(residual)[roff]
                     : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[roff]);
      }
      v = apply_sq_relu_clamp(v, p.sq_relu_clamp);
      if (p.y_f32) reinterpret_cast<device float*>(y)[yoff] = v;
      else reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(v);
    }
  }
}

kernel void fp8_gemm_sg_lin_k(device const uint8_t* w [[buffer(0)]],
                              device const uint8_t* w_up [[buffer(1)]],
                              device const float* row_sc [[buffer(2)]],
                              device const float* row_sc_up [[buffer(3)]],
                              device const uint16_t* x [[buffer(4)]],
                              device uint8_t* y [[buffer(5)]],
                              device const uint8_t* residual [[buffer(6)]],
                              constant Fp8Params& p [[buffer(7)]],
                              uint2 tid2 [[thread_position_in_threadgroup]],
                              uint2 bid [[threadgroup_position_in_grid]]) {
  threadgroup union {
    struct {
      half xs[32][40];
      half ws[64][40];
    } ld;
    float out_s[32][64];
  } sm;
  fp8_gemm_sg_impl<false>(w, w_up, row_sc, row_sc_up, x, y, residual, p, tid2.x, bid,
                          sm.ld.xs, sm.ld.ws, sm.ld.ws, sm.out_s);
}

// High-throughput 64x64x32 FP8 prefill GEMM (4 simdgroups = 128 threads, 32x32/simdgroup -> 2.0 MMA/load,
// single-buffered 8 KB SRAM union with two-phase 32x64 epilogue -> 4 TGs/core, SWAR E4M3 unpack).
// Specializes <kSqRelu> so linear projections drop dead tanh() code and save registers.
// Grid: (ceil(n / 64), ceil(tokens / 64)), TG: 128.
template <bool kSqRelu>
inline void fp8_gemm_sg64_lin_impl(device const uint8_t* w,
                                   device const float* row_sc,
                                   device const uint16_t* x,
                                   device uint8_t* y,
                                   device const uint8_t* residual,
                                   constant Fp8Params& p,
                                   uint tid,
                                   uint2 bid,
                                   threadgroup half (*xs)[32],
                                   threadgroup half (*ws)[32],
                                   threadgroup float (*out_s)[64]) {
  const int warp = int(tid >> 5);   // 0..3
  const int wm = warp >> 1;         // 0..1 (32 M-rows each -> 64)
  const int wn = warp & 1;          // 0..1 (32 N-cols each -> 64)
  const int m0 = int(bid.y) * 64;
  const int n0 = int(bid.x) * 64;

  simdgroup_float8x8 acc[4][4];
  #pragma unroll
  for (int i = 0; i < 4; ++i)
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const int xr0 = int(tid >> 2);      // 0..31
  const int xc = int(tid & 3) * 8;    // 0, 8, 16, 24
  const int wr = int(tid >> 1);       // 0..63
  const int wc = int(tid & 1) * 16;   // 0, 16
  const bool valid_x0 = (m0 + xr0 < p.tokens);
  const bool valid_x1 = (m0 + xr0 + 32 < p.tokens);
  const bool valid_w = (n0 + wr < p.n);
  device const uint16_t* xp0 = x + size_t(m0 + xr0) * p.ldx + xc;
  device const uint16_t* xp1 = x + size_t(m0 + xr0 + 32) * p.ldx + xc;
  device const uint8_t* wp = w + size_t(n0 + wr) * p.k + wc;

  for (int k0 = 0; k0 < p.k; k0 += 32) {
    {
      threadgroup half4* xdst0 = reinterpret_cast<threadgroup half4*>(&xs[xr0][xc]);
      if (valid_x0) {
        const uint4 xv = *reinterpret_cast<device const uint4*>(xp0 + k0);
        xdst0[0] = bf16x4_to_h4(uint2(xv.x, xv.y));
        xdst0[1] = bf16x4_to_h4(uint2(xv.z, xv.w));
      } else {
        xdst0[0] = half4(0.0h); xdst0[1] = half4(0.0h);
      }
      threadgroup half4* xdst1 = reinterpret_cast<threadgroup half4*>(&xs[xr0 + 32][xc]);
      if (valid_x1) {
        const uint4 xv = *reinterpret_cast<device const uint4*>(xp1 + k0);
        xdst1[0] = bf16x4_to_h4(uint2(xv.x, xv.y));
        xdst1[1] = bf16x4_to_h4(uint2(xv.z, xv.w));
      } else {
        xdst1[0] = half4(0.0h); xdst1[1] = half4(0.0h);
      }
    }
    {
      threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(&ws[wr][wc]);
      if (valid_w) {
        const uint4 q = *reinterpret_cast<device const uint4*>(wp + k0);
        wdst[0] = e4m3x4_to_h4_raw(q.x);
        wdst[1] = e4m3x4_to_h4_raw(q.y);
        wdst[2] = e4m3x4_to_h4_raw(q.z);
        wdst[3] = e4m3x4_to_h4_raw(q.w);
      } else {
        wdst[0] = half4(0.0h); wdst[1] = half4(0.0h); wdst[2] = half4(0.0h); wdst[3] = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int kk = 0; kk < 32; kk += 8) {
      simdgroup_half8x8 a0, a1, a2, a3;
      simdgroup_load(a0, &xs[wm * 32 + 0][kk], 32);
      simdgroup_load(a1, &xs[wm * 32 + 8][kk], 32);
      simdgroup_load(a2, &xs[wm * 32 + 16][kk], 32);
      simdgroup_load(a3, &xs[wm * 32 + 24][kk], 32);
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        simdgroup_half8x8 b;
        simdgroup_load(b, &ws[wn * 32 + j * 8][kk], 32, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][j], a0, b, acc[0][j]);
        simdgroup_multiply_accumulate(acc[1][j], a1, b, acc[1][j]);
        simdgroup_multiply_accumulate(acc[2][j], a2, b, acc[2][j]);
        simdgroup_multiply_accumulate(acc[3][j], a3, b, acc[3][j]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Each thread maps to a single column nc = tid & 63 across all 32 epilogue rows.
  const int nc_fixed = int(tid & 63u);
  const int col_fixed = n0 + nc_fixed;
  const float sg_fixed = (col_fixed < p.n)
                             ? ((p.has_row_scale ? row_sc[col_fixed] : seg_scale(col_fixed, p.seg_end, p.seg_sc)) * 256.0f)
                             : 0.0f;

  for (int half_m = 0; half_m < 2; ++half_m) {
    if (wm == half_m) {
      #pragma unroll
      for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) simdgroup_store(acc[i][j], &out_s[i * 8][wn * 32 + j * 8], 64);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (col_fixed < p.n) {
      const int m_off = m0 + half_m * 32;
      for (int idx = int(tid); idx < 32 * 64; idx += 128) {
        const int mr = idx >> 6;
        const int row = m_off + mr;
        if (row >= p.tokens) continue;
        float v = out_s[mr][nc_fixed] * sg_fixed;
        const size_t yoff = size_t(row) * p.ldy + col_fixed;
        if (p.has_res) {
          const size_t roff = size_t(row) * p.ld_res + col_fixed;
          v += p.y_f32 ? reinterpret_cast<device const float*>(residual)[roff]
                       : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[roff]);
        }
        if (kSqRelu) v = apply_sq_relu_clamp(v, p.sq_relu_clamp);
        if (p.y_f32) reinterpret_cast<device float*>(y)[yoff] = v;
        else reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(v);
      }
    }
    if (half_m == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void fp8_gemm_sg64_lin_k(device const uint8_t* w [[buffer(0)]],
                                device const uint8_t* w_up [[buffer(1)]],
                                device const float* row_sc [[buffer(2)]],
                                device const float* row_sc_up [[buffer(3)]],
                                device const uint16_t* x [[buffer(4)]],
                                device uint8_t* y [[buffer(5)]],
                                device const uint8_t* residual [[buffer(6)]],
                                constant Fp8Params& p [[buffer(7)]],
                                uint2 tid2 [[thread_position_in_threadgroup]],
                                uint2 bid [[threadgroup_position_in_grid]]) {
  (void)w_up; (void)row_sc_up;
  threadgroup union {
    struct {
      half xs[64][32];
      half ws[64][32];
    } ld;
    float out_s[32][64];
  } sm;
  fp8_gemm_sg64_lin_impl<false>(w, row_sc, x, y, residual, p, tid2.x, bid, sm.ld.xs, sm.ld.ws, sm.out_s);
}

kernel void fp8_gemm_sg64_sqrelu_k(device const uint8_t* w [[buffer(0)]],
                                   device const uint8_t* w_up [[buffer(1)]],
                                   device const float* row_sc [[buffer(2)]],
                                   device const float* row_sc_up [[buffer(3)]],
                                   device const uint16_t* x [[buffer(4)]],
                                   device uint8_t* y [[buffer(5)]],
                                   device const uint8_t* residual [[buffer(6)]],
                                   constant Fp8Params& p [[buffer(7)]],
                                   uint2 tid2 [[thread_position_in_threadgroup]],
                                   uint2 bid [[threadgroup_position_in_grid]]) {
  (void)w_up; (void)row_sc_up;
  threadgroup union {
    struct {
      half xs[64][32];
      half ws[64][32];
    } ld;
    float out_s[32][64];
  } sm;
  fp8_gemm_sg64_lin_impl<true>(w, row_sc, x, y, residual, p, tid2.x, bid, sm.ld.xs, sm.ld.ws, sm.out_s);
}

// High-throughput 64x128x32 FP8 prefill GEMM (8 simdgroups = 256 threads, 2x4 grid, 32x32/simdgroup -> 2.0 MMA/load,
// 12 KB SRAM union -> 2 TGs/core, 64 FLOPs/byte arithmetic intensity via 4x X reuse and 2x W reuse).
// Grid: (ceil(n / 128), ceil(tokens / 64)), TG: 256.
template <bool kSqRelu>
inline void fp8_gemm_sg64x128_lin_impl(device const uint8_t* w,
                                       device const float* row_sc,
                                       device const uint16_t* x,
                                       device uint8_t* y,
                                       device const uint8_t* residual,
                                       constant Fp8Params& p,
                                       uint tid,
                                       uint2 bid,
                                       threadgroup half (*xs)[32],
                                       threadgroup half (*ws)[32],
                                       threadgroup float (*out_s)[128]) {
  const int warp = int(tid >> 5);   // 0..7
  const int wm = warp >> 2;         // 0..1 (32 M-rows each -> 64)
  const int wn = warp & 3;          // 0..3 (32 N-cols each -> 128)
  const int m0 = int(bid.y) * 64;
  const int n0 = int(bid.x) * 128;

  simdgroup_float8x8 acc[4][4];
  #pragma unroll
  for (int i = 0; i < 4; ++i)
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  // 256 threads load 64x32 BF16 X (1 uint4/thread) and 128x32 FP8 W (1 uint4/thread).
  const int xr = int(tid >> 2);       // 0..63
  const int xc = int(tid & 3) * 8;    // 0, 8, 16, 24
  const int wr = int(tid >> 1);       // 0..127
  const int wc = int(tid & 1) * 16;   // 0, 16
  const bool valid_x = (m0 + xr < p.tokens);
  const bool valid_w = (n0 + wr < p.n);
  device const uint16_t* xp = x + size_t(m0 + xr) * p.ldx + xc;
  device const uint8_t* wp = w + size_t(n0 + wr) * p.k + wc;

  for (int k0 = 0; k0 < p.k; k0 += 32) {
    {
      threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(&xs[xr][xc]);
      if (valid_x) {
        const uint4 xv = *reinterpret_cast<device const uint4*>(xp + k0);
        xdst[0] = bf16x4_to_h4(uint2(xv.x, xv.y));
        xdst[1] = bf16x4_to_h4(uint2(xv.z, xv.w));
      } else {
        xdst[0] = half4(0.0h); xdst[1] = half4(0.0h);
      }
    }
    {
      threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(&ws[wr][wc]);
      if (valid_w) {
        const uint4 q = *reinterpret_cast<device const uint4*>(wp + k0);
        wdst[0] = e4m3x4_to_h4_raw(q.x);
        wdst[1] = e4m3x4_to_h4_raw(q.y);
        wdst[2] = e4m3x4_to_h4_raw(q.z);
        wdst[3] = e4m3x4_to_h4_raw(q.w);
      } else {
        wdst[0] = half4(0.0h); wdst[1] = half4(0.0h); wdst[2] = half4(0.0h); wdst[3] = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int kk = 0; kk < 32; kk += 8) {
      simdgroup_half8x8 a0, a1, a2, a3;
      simdgroup_load(a0, &xs[wm * 32 + 0][kk], 32);
      simdgroup_load(a1, &xs[wm * 32 + 8][kk], 32);
      simdgroup_load(a2, &xs[wm * 32 + 16][kk], 32);
      simdgroup_load(a3, &xs[wm * 32 + 24][kk], 32);
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        simdgroup_half8x8 b;
        simdgroup_load(b, &ws[wn * 32 + j * 8][kk], 32, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][j], a0, b, acc[0][j]);
        simdgroup_multiply_accumulate(acc[1][j], a1, b, acc[1][j]);
        simdgroup_multiply_accumulate(acc[2][j], a2, b, acc[2][j]);
        simdgroup_multiply_accumulate(acc[3][j], a3, b, acc[3][j]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Four 16x128 epilogue phases (8 KB out_s fits inside the 12 KB union).
  // Each thread maps to a single column nc = tid & 127 across all epilogue rows.
  const int mr_base = int(tid >> 7);
  const int nc_fixed = int(tid & 127u);
  const int col_fixed = n0 + nc_fixed;
  const float sg_fixed = (col_fixed < p.n)
                             ? ((p.has_row_scale ? row_sc[col_fixed] : seg_scale(col_fixed, p.seg_end, p.seg_sc)) * 256.0f)
                             : 0.0f;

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

    if (col_fixed < p.n) {
      const int m_off = m0 + m_blk * 16;
      for (int mr = mr_base; mr < 16; mr += 2) {
        const int row = m_off + mr;
        if (row >= p.tokens) continue;
        float v = out_s[mr][nc_fixed] * sg_fixed;
        const size_t yoff = size_t(row) * p.ldy + col_fixed;
        if (p.has_res) {
          const size_t roff = size_t(row) * p.ld_res + col_fixed;
          v += p.y_f32 ? reinterpret_cast<device const float*>(residual)[roff]
                       : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[roff]);
        }
        if (kSqRelu) v = apply_sq_relu_clamp(v, p.sq_relu_clamp);
        if (p.y_f32) reinterpret_cast<device float*>(y)[yoff] = v;
        else reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(v);
      }
    }
    if (m_blk < 3) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void fp8_gemm_sg64x128_lin_k(device const uint8_t* w [[buffer(0)]],
                                    device const uint8_t* w_up [[buffer(1)]],
                                    device const float* row_sc [[buffer(2)]],
                                    device const float* row_sc_up [[buffer(3)]],
                                    device const uint16_t* x [[buffer(4)]],
                                    device uint8_t* y [[buffer(5)]],
                                    device const uint8_t* residual [[buffer(6)]],
                                    constant Fp8Params& p [[buffer(7)]],
                                    uint2 tid2 [[thread_position_in_threadgroup]],
                                    uint2 bid [[threadgroup_position_in_grid]]) {
  (void)w_up; (void)row_sc_up;
  threadgroup union {
    struct {
      half xs[64][32];
      half ws[128][32];
    } ld;
    float out_s[16][128];
  } sm;
  fp8_gemm_sg64x128_lin_impl<false>(w, row_sc, x, y, residual, p, tid2.x, bid, sm.ld.xs, sm.ld.ws, sm.out_s);
}

kernel void fp8_gemm_sg64x128_sqrelu_k(device const uint8_t* w [[buffer(0)]],
                                       device const uint8_t* w_up [[buffer(1)]],
                                       device const float* row_sc [[buffer(2)]],
                                       device const float* row_sc_up [[buffer(3)]],
                                       device const uint16_t* x [[buffer(4)]],
                                       device uint8_t* y [[buffer(5)]],
                                       device const uint8_t* residual [[buffer(6)]],
                                       constant Fp8Params& p [[buffer(7)]],
                                       uint2 tid2 [[thread_position_in_threadgroup]],
                                       uint2 bid [[threadgroup_position_in_grid]]) {
  (void)w_up; (void)row_sc_up;
  threadgroup union {
    struct {
      half xs[64][32];
      half ws[128][32];
    } ld;
    float out_s[16][128];
  } sm;
  fp8_gemm_sg64x128_lin_impl<true>(w, row_sc, x, y, residual, p, tid2.x, bid, sm.ld.xs, sm.ld.ws, sm.out_s);
}

// High-occupancy 16x32x32 FP8 prefill GEMM for small N (<= 512, e.g. hc.down N=256 K=8192, router N=256, in_proj_ab N=96).
// 4x more threadgroups than 32x64 -> saturates all 64 cores; 3.8 KB SRAM; threads 0..63 load X and 64..127 load W in parallel.
// Skinny-M FP8 x BF16 4-warp K-split hardware MMA GEMM (8 M x 16 N x 32 K, 128 threads = 4 warps, 7.5 KB SRAM).
// Zero cross-warp barriers in the K loop, padded 40-half stride (zero 32-bank conflicts).
// Grid: (ceil(n / 16), 1), TG: 128.
kernel void fp8_gemm8x16_ks4_lin_k(device const uint8_t* w [[buffer(0)]],
                                   device const uint8_t* w_up [[buffer(1)]],
                                   device const float* row_sc [[buffer(2)]],
                                   device const float* row_sc_up [[buffer(3)]],
                                   device const uint16_t* x [[buffer(4)]],
                                   device uint8_t* y [[buffer(5)]],
                                   device const uint8_t* residual [[buffer(6)]],
                                   constant Fp8Params& p [[buffer(7)]],
                                   uint2 tid2 [[thread_position_in_threadgroup]],
                                   uint2 bid [[threadgroup_position_in_grid]]) {
  (void)w_up; (void)row_sc_up;
  threadgroup union {
    struct {
      half xs[4][8][40];
      half ws[4][16][40];
    } ld;
    float part[4][8][16];
  } sm;
  const uint tid = tid2.x;
  const int warp = int(tid >> 5);   // 0..3 K-slice
  const int lane = int(tid & 31u);  // 0..31
  const int m0 = int(bid.y) * 8;
  const int n0 = int(bid.x) * 16;
  if (n0 >= p.n) return;

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const int xr = lane >> 2;         // 0..7
  const int xc = (lane & 3) * 8;    // 0, 8, 16, 24
  const bool valid_x = (m0 + xr) < p.tokens;
  threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(&sm.ld.xs[warp][xr][xc]);

  const int wr = lane >> 1;         // 0..15
  const int wc = (lane & 1) * 16;   // 0 or 16
  const bool valid_w = (n0 + wr) < p.n;
  threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(&sm.ld.ws[warp][wr][wc]);

  for (int k0 = warp * 32; k0 < p.k; k0 += 128) {
    if (valid_x) {
      const uint4 xv = *reinterpret_cast<device const uint4*>(x + size_t(m0 + xr) * size_t(p.ldx) + size_t(k0 + xc));
      xdst[0] = bf16x4_to_h4(uint2(xv.x, xv.y));
      xdst[1] = bf16x4_to_h4(uint2(xv.z, xv.w));
    } else {
      xdst[0] = half4(0.0h);
      xdst[1] = half4(0.0h);
    }
    if (valid_w) {
      const uint4 q = *reinterpret_cast<device const uint4*>(w + size_t(n0 + wr) * size_t(p.k) + size_t(k0 + wc));
      wdst[0] = e4m3x4_to_h4_raw(q.x);
      wdst[1] = e4m3x4_to_h4_raw(q.y);
      wdst[2] = e4m3x4_to_h4_raw(q.z);
      wdst[3] = e4m3x4_to_h4_raw(q.w);
    } else {
      wdst[0] = half4(0.0h);
      wdst[1] = half4(0.0h);
      wdst[2] = half4(0.0h);
      wdst[3] = half4(0.0h);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int kk = 0; kk < 32; kk += 8) {
      simdgroup_half8x8 a, b0, b1;
      simdgroup_load(a, &sm.ld.xs[warp][0][kk], 40);
      simdgroup_load(b0, &sm.ld.ws[warp][0][kk], 40, ulong2(0, 0), true);
      simdgroup_load(b1, &sm.ld.ws[warp][8][kk], 40, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc0, a, b0, acc0);
      simdgroup_multiply_accumulate(acc1, a, b1, acc1);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_store(acc0, &sm.part[warp][0][0], 16);
  simdgroup_store(acc1, &sm.part[warp][0][8], 16);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int mr = int(tid >> 4);   // 0..7
  const int nc = int(tid & 15u);  // 0..15
  const int row = m0 + mr;
  const int col = n0 + nc;
  if (row < p.tokens && col < p.n) {
    const float sum = (sm.part[0][mr][nc] + sm.part[1][mr][nc]) + (sm.part[2][mr][nc] + sm.part[3][mr][nc]);
    const float sg = (p.has_row_scale ? row_sc[col] : seg_scale(col, p.seg_end, p.seg_sc)) * 256.0f;
    float v = sum * sg;
    const size_t yoff = size_t(row) * size_t(p.ldy) + size_t(col);
    if (p.has_res) {
      const size_t roff = size_t(row) * size_t(p.ld_res) + size_t(col);
      v += p.y_f32 ? reinterpret_cast<device const float*>(residual)[roff]
                   : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[roff]);
    }
    v = apply_sq_relu_clamp(v, p.sq_relu_clamp);
    if (p.y_f32) reinterpret_cast<device float*>(y)[yoff] = v;
    else reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(v);
  }
}

// Grid: (ceil(n / 32), ceil(tokens / 16)), TG: 128.
kernel void fp8_gemm_sg16x32_lin_k(device const uint8_t* w [[buffer(0)]],
                                   device const uint8_t* w_up [[buffer(1)]],
                                   device const float* row_sc [[buffer(2)]],
                                   device const float* row_sc_up [[buffer(3)]],
                                   device const uint16_t* x [[buffer(4)]],
                                   device uint8_t* y [[buffer(5)]],
                                   device const uint8_t* residual [[buffer(6)]],
                                   constant Fp8Params& p [[buffer(7)]],
                                   uint2 tid2 [[thread_position_in_threadgroup]],
                                   uint2 bid [[threadgroup_position_in_grid]]) {
  (void)w_up; (void)row_sc_up;
  threadgroup union {
    struct {
      half xs[16][40];
      half ws[32][40];
    } ld;
    float out_s[16][32];
  } sm;
  const uint tid = tid2.x;
  const int warp = int(tid >> 5);  // 0..3 (8 N-cols each -> 32)
  const int m0 = int(bid.y) * 16;
  const int n0 = int(bid.x) * 32;

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const bool is_w = (tid >= 64u);
  const int t64 = int(tid & 63u);
  const int xr = t64 >> 2;
  const int xc = (t64 & 3) * 8;
  const int wr = t64 >> 1;
  const int wc = (t64 & 1) * 16;
  const bool valid_x = (!is_w) && (m0 + xr < p.tokens);
  const bool valid_w = is_w && (n0 + wr < p.n);

  for (int k0 = 0; k0 < p.k; k0 += 32) {
    if (!is_w) {
      threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(&sm.ld.xs[xr][xc]);
      if (valid_x) {
        const uint4 xv = *reinterpret_cast<device const uint4*>(x + size_t(m0 + xr) * p.ldx + k0 + xc);
        xdst[0] = bf16x4_to_h4(uint2(xv.x, xv.y));
        xdst[1] = bf16x4_to_h4(uint2(xv.z, xv.w));
      } else {
        xdst[0] = half4(0.0h); xdst[1] = half4(0.0h);
      }
    } else {
      threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(&sm.ld.ws[wr][wc]);
      if (valid_w) {
        const uint4 q = *reinterpret_cast<device const uint4*>(w + size_t(n0 + wr) * p.k + k0 + wc);
        wdst[0] = e4m3x4_to_h4_raw(q.x);
        wdst[1] = e4m3x4_to_h4_raw(q.y);
        wdst[2] = e4m3x4_to_h4_raw(q.z);
        wdst[3] = e4m3x4_to_h4_raw(q.w);
      } else {
        wdst[0] = half4(0.0h); wdst[1] = half4(0.0h); wdst[2] = half4(0.0h); wdst[3] = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int kk = 0; kk < 32; kk += 8) {
      simdgroup_half8x8 a0, a1, b;
      simdgroup_load(a0, &sm.ld.xs[0][kk], 40);
      simdgroup_load(a1, &sm.ld.xs[8][kk], 40);
      simdgroup_load(b, &sm.ld.ws[warp * 8][kk], 40, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc0, a0, b, acc0);
      simdgroup_multiply_accumulate(acc1, a1, b, acc1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_store(acc0, &sm.out_s[0][warp * 8], 32);
  simdgroup_store(acc1, &sm.out_s[8][warp * 8], 32);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int idx = int(tid); idx < 16 * 32; idx += 128) {
    const int mr = idx >> 5, nc = idx & 31;
    const int row = m0 + mr, col = n0 + nc;
    if (row >= p.tokens || col >= p.n) continue;
    const float sg = (p.has_row_scale ? row_sc[col] : seg_scale(col, p.seg_end, p.seg_sc)) * 256.0f;
    float v = sm.out_s[mr][nc] * sg;
    const size_t yoff = size_t(row) * p.ldy + col;
    if (p.has_res) {
      const size_t roff = size_t(row) * p.ld_res + col;
      v += p.y_f32 ? reinterpret_cast<device const float*>(residual)[roff]
                   : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[roff]);
    }
    v = apply_sq_relu_clamp(v, p.sq_relu_clamp);
    if (p.y_f32) reinterpret_cast<device float*>(y)[yoff] = v;
    else reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(v);
  }
}

kernel void fp8_gemm_sg_glu_k(device const uint8_t* w [[buffer(0)]],
                              device const uint8_t* w_up [[buffer(1)]],
                              device const float* row_sc [[buffer(2)]],
                              device const float* row_sc_up [[buffer(3)]],
                              device const uint16_t* x [[buffer(4)]],
                              device uint8_t* y [[buffer(5)]],
                              device const uint8_t* residual [[buffer(6)]],
                              constant Fp8Params& p [[buffer(7)]],
                              uint2 tid2 [[thread_position_in_threadgroup]],
                              uint2 bid [[threadgroup_position_in_grid]]) {
  threadgroup union {
    struct {
      half xs[32][40];
      half ws[64][40];
      half ws_up[64][40];
    } ld;
    float out_s[32][64];
  } sm;
  fp8_gemm_sg_impl<true>(w, w_up, row_sc, row_sc_up, x, y, residual, p, tid2.x, bid,
                         sm.ld.xs, sm.ld.ws, sm.ld.ws_up, sm.out_s);
}

// ---- Lossless column-major FP8 [K, N] ReLU^2 activation-sparse GEMV (B = 1..4) ----
// Non-atomic partial[k_splits, tokens, n] reduced by a 2-pass fp8_colmajor_sparse_reduce_k kernel avoids float CAS contention on M1.
// Grid: (n / 512, k_splits), TG: 128 (4 simdgroups, 1 uint = 4 E4M3 bytes/thread = 512 B/active k).
struct Fp8ColmajorSparseParams {
  int32_t n;
  int32_t k;
  int32_t ldx;
  int32_t ldy;
  int32_t tokens;
  int32_t k_splits;
  int32_t pad0;
  int32_t pad1;
};

template <int kTok>
inline void fp8_colmajor_sparse_impl(device const uint16_t* x,
                                     device const uint8_t* w_col,
                                     device const float* row_scales,
                                     device uint16_t* y,
                                     device float* partial,
                                     constant Fp8ColmajorSparseParams& p,
                                     uint tid,
                                     uint2 bid,
                                     uint simd_lane,
                                     uint simd_id,
                                     threadgroup uint32_t* s_sg_cnt,
                                     threadgroup uint16_t* s_idx,
                                     threadgroup float (*s_x)[128]) {
  const int n_tile = int(bid.x);
  const int split_id = int(bid.y);
  const int col4 = n_tile * 512 + int(tid) * 4;
  const int k_chunks = p.k >> 7;
  const int base = k_chunks / p.k_splits;
  const int rem = k_chunks % p.k_splits;
  const int c_begin = split_id * base + min(split_id, rem);
  const int c_end = c_begin + base + (split_id < rem ? 1 : 0);

  float4 acc[kTok];
  #pragma unroll
  for (int b = 0; b < kTok; ++b) acc[b] = float4(0.0f);

  const uint32_t lane_mask = (1u << simd_lane) - 1u;
  for (int ch = c_begin; ch < c_end; ++ch) {
    const int k_base = ch << 7;
    const int k_idx = k_base + int(tid);
    bool nz = false;
    float xv[kTok];
    #pragma unroll
    for (int b = 0; b < kTok; ++b) {
      const uint16_t raw = x[size_t(b) * size_t(p.ldx) + size_t(k_idx)];
      nz = nz || ((raw & 0x7fffu) != 0u);
      xv[b] = bf16_to_f32(raw);
    }

    const uint32_t mask = uint32_t(simd_vote::vote_t(simd_ballot(nz)));
    const uint32_t rank_in_sg = popcount(mask & lane_mask);
    if (simd_lane == 0u) s_sg_cnt[simd_id] = popcount(mask);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t c0 = s_sg_cnt[0];
    const uint32_t c1 = s_sg_cnt[1];
    const uint32_t c2 = s_sg_cnt[2];
    const uint32_t total = c0 + c1 + c2 + s_sg_cnt[3];
    if (total == 0u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      continue;
    }

    const uint32_t sg_off = (simd_id == 0u) ? 0u
                          : (simd_id == 1u) ? c0
                          : (simd_id == 2u) ? (c0 + c1)
                                            : (c0 + c1 + c2);
    if (nz) {
      const uint32_t dst = sg_off + rank_in_sg;
      s_idx[dst] = uint16_t(tid);
      #pragma unroll
      for (int b = 0; b < kTok; ++b) s_x[b][dst] = xv[b];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uint8_t* w_base = w_col + size_t(k_base) * size_t(p.n) + size_t(col4);
    for (uint32_t j = 0; j < total; ++j) {
      const uint32_t q = *reinterpret_cast<device const uint32_t*>(
          w_base + size_t(s_idx[j]) * size_t(p.n));
      const float4 wf = float4(e4m3x4_to_h4_raw(q));
      #pragma unroll
      for (int b = 0; b < kTok; ++b) {
        acc[b] = fma(wf, float4(s_x[b][j]), acc[b]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (p.k_splits == 1) {
    const float4 sc = float4(row_scales[col4 + 0], row_scales[col4 + 1],
                             row_scales[col4 + 2], row_scales[col4 + 3]) * 256.0f;
    #pragma unroll
    for (int b = 0; b < kTok; ++b) {
      const float4 v = acc[b] * sc;
      device uint16_t* yp = y + size_t(b) * size_t(p.ldy) + size_t(col4);
      yp[0] = f32_to_bf16(v.x);
      yp[1] = f32_to_bf16(v.y);
      yp[2] = f32_to_bf16(v.z);
      yp[3] = f32_to_bf16(v.w);
    }
    return;
  }

  const size_t step = size_t(kTok) * size_t(p.n);
  #pragma unroll
  for (int b = 0; b < kTok; ++b) {
    const size_t poff = size_t(split_id) * step + size_t(b) * size_t(p.n) + size_t(col4);
    *reinterpret_cast<device float4*>(partial + poff) = acc[b];
  }
}

kernel void fp8_colmajor_sparse_reduce_k(device const float* partial [[buffer(0)]],
                                         device const float* row_scales [[buffer(1)]],
                                         device uint16_t* y [[buffer(2)]],
                                         constant Fp8ColmajorSparseParams& p [[buffer(3)]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint bid [[threadgroup_position_in_grid]]) {
  const int col4 = int(bid) * 512 + int(tid) * 4;
  if (col4 >= p.n) return;
  const float4 sc = float4(row_scales[col4 + 0], row_scales[col4 + 1],
                           row_scales[col4 + 2], row_scales[col4 + 3]) * 256.0f;
  const size_t step = size_t(p.tokens) * size_t(p.n);
  for (int b = 0; b < p.tokens; ++b) {
    float4 sum = float4(0.0f);
    const size_t b_off = size_t(b) * size_t(p.n) + size_t(col4);
    for (int sp = 0; sp < p.k_splits; ++sp) {
      sum += *reinterpret_cast<device const float4*>(partial + size_t(sp) * step + b_off);
    }
    const float4 v = sum * sc;
    device uint16_t* yp = y + size_t(b) * size_t(p.ldy) + size_t(col4);
    yp[0] = f32_to_bf16(v.x);
    yp[1] = f32_to_bf16(v.y);
    yp[2] = f32_to_bf16(v.z);
    yp[3] = f32_to_bf16(v.w);
  }
}

#define DEF_FP8_COLMAJOR_SPARSE(NAME, TOK)                                      \
  kernel void NAME(device const uint16_t* x [[buffer(0)]],                      \
                   device const uint8_t* w_col [[buffer(1)]],                   \
                   device const float* row_scales [[buffer(2)]],                \
                   device uint16_t* y [[buffer(3)]],                            \
                   device float* partial [[buffer(4)]],                         \
                   constant Fp8ColmajorSparseParams& p [[buffer(5)]],           \
                   uint tid [[thread_index_in_threadgroup]],                    \
                   uint2 bid [[threadgroup_position_in_grid]],                  \
                   uint simd_lane [[thread_index_in_simdgroup]],                \
                   uint simd_id [[simdgroup_index_in_threadgroup]]) {           \
    threadgroup uint32_t s_sg_cnt[4];                                           \
    threadgroup uint16_t s_idx[128];                                            \
    threadgroup float s_x[TOK][128];                                            \
    fp8_colmajor_sparse_impl<TOK>(x, w_col, row_scales, y, partial, p,          \
                                  tid, bid, simd_lane, simd_id,                 \
                                  s_sg_cnt, s_idx, s_x);                        \
  }
DEF_FP8_COLMAJOR_SPARSE(fp8_colmajor_sparse_t1_k, 1)
DEF_FP8_COLMAJOR_SPARSE(fp8_colmajor_sparse_t2_k, 2)
DEF_FP8_COLMAJOR_SPARSE(fp8_colmajor_sparse_t3_k, 3)
DEF_FP8_COLMAJOR_SPARSE(fp8_colmajor_sparse_t4_k, 4)
#undef DEF_FP8_COLMAJOR_SPARSE

// ---- Generic dual-format paired GEMV: BF16 + FP8 sharing input x (B = 1..8) ----
// Grid: (bf16_tgs + fp8_tgs, 1), TG: 128 (4 simdgroups).
// tg_id < bf16_tgs computes BF16 rows into y_bf16; tg_id >= bf16_tgs computes FP8 rows into y_fp8.
struct Fp8Bf16PairedParams {
  int32_t fp8_n;
  int32_t bf16_n;
  int32_t k;
  int32_t ldx;
  int32_t ldy_fp8;
  int32_t ldy_bf16;
  int32_t tokens;
  int32_t y_f32;
  int32_t has_row_scale;
  int32_t bf16_rpg;
  int32_t fp8_rpg;
  int32_t bf16_tgs;
  int4 seg_end;
  float4 seg_sc;
};

template <int kTok>
inline void fp8_bf16_paired_impl(device const uint8_t* w_fp8,
                                 device const float* row_sc,
                                 device const uint16_t* w_bf16,
                                 device const uint16_t* x,
                                 device uint8_t* y_fp8,
                                 device uint16_t* y_bf16,
                                 constant Fp8Bf16PairedParams& p,
                                 uint tid,
                                 uint bid,
                                 uint simd_lane,
                                 uint simd_id,
                                 threadgroup float (*red)[4]) {
  constexpr int kMaxB = kTok;
  const int nb = (kTok == 8) ? min(8, p.tokens) : kTok;

  if (int(bid) < p.bf16_tgs) {
    const int k8 = p.k >> 3;
    float acc[kMaxB];
    #pragma unroll
    for (int b = 0; b < kMaxB; ++b) acc[b] = 0.0f;

    if (p.bf16_rpg == 1) {
      const int row = int(bid);
      device const uint4* wr4 = reinterpret_cast<device const uint4*>(w_bf16 + size_t(row) * size_t(p.k));
      for (int v = int(tid); v < k8; v += 128) {
        const uint4 wv = wr4[v];
        const float f0 = as_type<float>(wv.x << 16);
        const float f1 = as_type<float>(wv.x & 0xffff0000u);
        const float f2 = as_type<float>(wv.y << 16);
        const float f3 = as_type<float>(wv.y & 0xffff0000u);
        const float f4 = as_type<float>(wv.z << 16);
        const float f5 = as_type<float>(wv.z & 0xffff0000u);
        const float f6 = as_type<float>(wv.w << 16);
        const float f7 = as_type<float>(wv.w & 0xffff0000u);
        #pragma unroll
        for (int b = 0; b < kMaxB; ++b) {
          if (kTok == 8 && b >= nb) break;
          const uint4 xv = reinterpret_cast<device const uint4*>(x + size_t(b) * size_t(p.ldx))[v];
          float ac = acc[b];
          ac = fma(f0, as_type<float>(xv.x << 16), ac);
          ac = fma(f1, as_type<float>(xv.x & 0xffff0000u), ac);
          ac = fma(f2, as_type<float>(xv.y << 16), ac);
          ac = fma(f3, as_type<float>(xv.y & 0xffff0000u), ac);
          ac = fma(f4, as_type<float>(xv.z << 16), ac);
          ac = fma(f5, as_type<float>(xv.z & 0xffff0000u), ac);
          ac = fma(f6, as_type<float>(xv.w << 16), ac);
          ac = fma(f7, as_type<float>(xv.w & 0xffff0000u), ac);
          acc[b] = ac;
        }
      }
      #pragma unroll
      for (int b = 0; b < kMaxB; ++b) {
        if (kTok == 8 && b >= nb) break;
        const float ws = simd_sum(acc[b]);
        if (simd_lane == 0u) red[b][simd_id] = ws;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid < uint(nb)) {
        const int b = int(tid);
        const float tot = (red[b][0] + red[b][1]) + (red[b][2] + red[b][3]);
        y_bf16[size_t(b) * size_t(p.ldy_bf16) + size_t(row)] = f32_to_bf16(tot);
      }
    } else {
      const int row = (int(bid) << 2) + int(simd_id);
      if (row >= p.bf16_n) return;
      device const uint4* wr4 = reinterpret_cast<device const uint4*>(w_bf16 + size_t(row) * size_t(p.k));
      for (int v = int(simd_lane); v < k8; v += 32) {
        const uint4 wv = wr4[v];
        const float f0 = as_type<float>(wv.x << 16);
        const float f1 = as_type<float>(wv.x & 0xffff0000u);
        const float f2 = as_type<float>(wv.y << 16);
        const float f3 = as_type<float>(wv.y & 0xffff0000u);
        const float f4 = as_type<float>(wv.z << 16);
        const float f5 = as_type<float>(wv.z & 0xffff0000u);
        const float f6 = as_type<float>(wv.w << 16);
        const float f7 = as_type<float>(wv.w & 0xffff0000u);
        #pragma unroll
        for (int b = 0; b < kMaxB; ++b) {
          if (kTok == 8 && b >= nb) break;
          const uint4 xv = reinterpret_cast<device const uint4*>(x + size_t(b) * size_t(p.ldx))[v];
          float ac = acc[b];
          ac = fma(f0, as_type<float>(xv.x << 16), ac);
          ac = fma(f1, as_type<float>(xv.x & 0xffff0000u), ac);
          ac = fma(f2, as_type<float>(xv.y << 16), ac);
          ac = fma(f3, as_type<float>(xv.y & 0xffff0000u), ac);
          ac = fma(f4, as_type<float>(xv.z << 16), ac);
          ac = fma(f5, as_type<float>(xv.z & 0xffff0000u), ac);
          ac = fma(f6, as_type<float>(xv.w << 16), ac);
          ac = fma(f7, as_type<float>(xv.w & 0xffff0000u), ac);
          acc[b] = ac;
        }
      }
      #pragma unroll
      for (int b = 0; b < kMaxB; ++b) {
        if (kTok == 8 && b >= nb) break;
        const float ws = simd_sum(acc[b]);
        if (simd_lane == 0u) y_bf16[size_t(b) * size_t(p.ldy_bf16) + size_t(row)] = f32_to_bf16(ws);
      }
    }
    return;
  }

  const int fp8_bid = int(bid) - p.bf16_tgs;
  const int k16 = p.k >> 4;
  float acc[kMaxB];
  #pragma unroll
  for (int b = 0; b < kMaxB; ++b) acc[b] = 0.0f;

  if (p.fp8_rpg == 1) {
    const int row = fp8_bid;
    device const uint4* wr = reinterpret_cast<device const uint4*>(w_fp8 + size_t(row) * size_t(p.k));
    for (int v = int(tid); v < k16; v += 128) {
      const uint4 q = wr[v];
      const half4 d0 = e4m3x4_to_h4_raw(q.x);
      const half4 d1 = e4m3x4_to_h4_raw(q.y);
      const half4 d2 = e4m3x4_to_h4_raw(q.z);
      const half4 d3 = e4m3x4_to_h4_raw(q.w);
      const int c0 = v << 4;
      #pragma unroll
      for (int b = 0; b < kMaxB; ++b) {
        if (kTok == 8 && b >= nb) break;
        device const uint16_t* xb = x + size_t(b) * size_t(p.ldx) + c0;
        const uint4 x0 = *reinterpret_cast<device const uint4*>(xb);
        const uint4 x1 = *reinterpret_cast<device const uint4*>(xb + 8);
        const half4 v0 = bf16x4_to_h4(uint2(x0.x, x0.y));
        const half4 v1 = bf16x4_to_h4(uint2(x0.z, x0.w));
        const half4 v2 = bf16x4_to_h4(uint2(x1.x, x1.y));
        const half4 v3 = bf16x4_to_h4(uint2(x1.z, x1.w));
        const half4 pr = fma(d0, v0, fma(d1, v1, fma(d2, v2, d3 * v3)));
        acc[b] += float(pr.x + pr.y) + float(pr.z + pr.w);
      }
    }
    #pragma unroll
    for (int b = 0; b < kMaxB; ++b) {
      if (kTok == 8 && b >= nb) break;
      const float ws = simd_sum(acc[b]);
      if (simd_lane == 0u) red[b][simd_id] = ws;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < uint(nb)) {
      const int b = int(tid);
      const float sg = (p.has_row_scale ? row_sc[row] : seg_scale(row, p.seg_end, p.seg_sc)) * 256.0f;
      const float tot = ((red[b][0] + red[b][1]) + (red[b][2] + red[b][3])) * sg;
      const size_t yoff = size_t(b) * size_t(p.ldy_fp8) + size_t(row);
      if (p.y_f32) reinterpret_cast<device float*>(y_fp8)[yoff] = tot;
      else reinterpret_cast<device uint16_t*>(y_fp8)[yoff] = f32_to_bf16(tot);
    }
  } else if (p.fp8_rpg == 8) {
    const int row0 = (fp8_bid * 4 + int(simd_id)) * 2;
    if (row0 >= p.fp8_n) return;
    const int nrows = min(2, p.fp8_n - row0);
    device const uint4* w0 = reinterpret_cast<device const uint4*>(w_fp8 + size_t(row0) * size_t(p.k));
    const size_t o1 = (nrows > 1) ? size_t(k16) : 0u;
    float acc2[2][kMaxB];
    #pragma unroll
    for (int r = 0; r < 2; ++r)
      #pragma unroll
      for (int b = 0; b < kMaxB; ++b) acc2[r][b] = 0.0f;
    for (int v = int(simd_lane); v < k16; v += 32) {
      const int c0 = v << 4;
      half4 vx0[kMaxB], vx1[kMaxB], vx2[kMaxB], vx3[kMaxB];
      #pragma unroll
      for (int b = 0; b < kMaxB; ++b) {
        if (kTok == 8 && b >= nb) break;
        device const uint16_t* xb = x + size_t(b) * size_t(p.ldx) + c0;
        const uint4 x0 = *reinterpret_cast<device const uint4*>(xb);
        const uint4 x1 = *reinterpret_cast<device const uint4*>(xb + 8);
        vx0[b] = bf16x4_to_h4(uint2(x0.x, x0.y));
        vx1[b] = bf16x4_to_h4(uint2(x0.z, x0.w));
        vx2[b] = bf16x4_to_h4(uint2(x1.x, x1.y));
        vx3[b] = bf16x4_to_h4(uint2(x1.z, x1.w));
      }
      const uint4 qs[2] = {w0[v], w0[o1 + v]};
      #pragma unroll
      for (int r = 0; r < 2; ++r) {
        const uint4 q = qs[r];
        const half4 d0 = e4m3x4_to_h4_raw(q.x);
        const half4 d1 = e4m3x4_to_h4_raw(q.y);
        const half4 d2 = e4m3x4_to_h4_raw(q.z);
        const half4 d3 = e4m3x4_to_h4_raw(q.w);
        #pragma unroll
        for (int b = 0; b < kMaxB; ++b) {
          if (kTok == 8 && b >= nb) break;
          const half4 pr = fma(d0, vx0[b], fma(d1, vx1[b], fma(d2, vx2[b], d3 * vx3[b])));
          acc2[r][b] += float(pr.x + pr.y) + float(pr.z + pr.w);
        }
      }
    }
    for (int r = 0; r < nrows; ++r) {
      const int row = row0 + r;
      const float sg = (simd_lane == 0u)
                           ? ((p.has_row_scale ? row_sc[row] : seg_scale(row, p.seg_end, p.seg_sc)) * 256.0f)
                           : 0.0f;
      #pragma unroll
      for (int b = 0; b < kMaxB; ++b) {
        if (kTok == 8 && b >= nb) break;
        const float ws = simd_sum(acc2[r][b]);
        if (simd_lane == 0u) {
          const float val = ws * sg;
          const size_t yoff = size_t(b) * size_t(p.ldy_fp8) + size_t(row);
          if (p.y_f32) reinterpret_cast<device float*>(y_fp8)[yoff] = val;
          else reinterpret_cast<device uint16_t*>(y_fp8)[yoff] = f32_to_bf16(val);
        }
      }
    }
  } else {
    const int row = (fp8_bid << 2) + int(simd_id);
    if (row >= p.fp8_n) return;
    device const uint4* wr = reinterpret_cast<device const uint4*>(w_fp8 + size_t(row) * size_t(p.k));
    for (int v = int(simd_lane); v < k16; v += 32) {
      const uint4 q = wr[v];
      const half4 d0 = e4m3x4_to_h4_raw(q.x);
      const half4 d1 = e4m3x4_to_h4_raw(q.y);
      const half4 d2 = e4m3x4_to_h4_raw(q.z);
      const half4 d3 = e4m3x4_to_h4_raw(q.w);
      const int c0 = v << 4;
      #pragma unroll
      for (int b = 0; b < kMaxB; ++b) {
        if (kTok == 8 && b >= nb) break;
        device const uint16_t* xb = x + size_t(b) * size_t(p.ldx) + c0;
        const uint4 x0 = *reinterpret_cast<device const uint4*>(xb);
        const uint4 x1 = *reinterpret_cast<device const uint4*>(xb + 8);
        const half4 v0 = bf16x4_to_h4(uint2(x0.x, x0.y));
        const half4 v1 = bf16x4_to_h4(uint2(x0.z, x0.w));
        const half4 v2 = bf16x4_to_h4(uint2(x1.x, x1.y));
        const half4 v3 = bf16x4_to_h4(uint2(x1.z, x1.w));
        const half4 pr = fma(d0, v0, fma(d1, v1, fma(d2, v2, d3 * v3)));
        acc[b] += float(pr.x + pr.y) + float(pr.z + pr.w);
      }
    }
    const float sg = (simd_lane == 0u)
                         ? ((p.has_row_scale ? row_sc[row] : seg_scale(row, p.seg_end, p.seg_sc)) * 256.0f)
                         : 0.0f;
    #pragma unroll
    for (int b = 0; b < kMaxB; ++b) {
      if (kTok == 8 && b >= nb) break;
      const float ws = simd_sum(acc[b]);
      if (simd_lane == 0u) {
        const float val = ws * sg;
        const size_t yoff = size_t(b) * size_t(p.ldy_fp8) + size_t(row);
        if (p.y_f32) reinterpret_cast<device float*>(y_fp8)[yoff] = val;
        else reinterpret_cast<device uint16_t*>(y_fp8)[yoff] = f32_to_bf16(val);
      }
    }
  }
}

#define DEF_FP8_BF16_PAIRED(NAME, TOK)                                          \
  kernel void NAME(device const uint8_t* w_fp8 [[buffer(0)]],                   \
                   device const float* row_sc [[buffer(1)]],                    \
                   device const uint16_t* w_bf16 [[buffer(2)]],                 \
                   device const uint16_t* x [[buffer(3)]],                      \
                   device uint8_t* y_fp8 [[buffer(4)]],                         \
                   device uint16_t* y_bf16 [[buffer(5)]],                       \
                   constant Fp8Bf16PairedParams& p [[buffer(6)]],               \
                   uint tid [[thread_index_in_threadgroup]],                    \
                   uint bid [[threadgroup_position_in_grid]],                   \
                   uint simd_lane [[thread_index_in_simdgroup]],                \
                   uint simd_id [[simdgroup_index_in_threadgroup]]) {           \
    threadgroup float red[TOK][4];                                              \
    fp8_bf16_paired_impl<TOK>(w_fp8, row_sc, w_bf16, x, y_fp8, y_bf16, p,       \
                              tid, bid, simd_lane, simd_id, red);               \
  }
DEF_FP8_BF16_PAIRED(fp8_bf16_paired_t1_k, 1)
DEF_FP8_BF16_PAIRED(fp8_bf16_paired_t2_k, 2)
DEF_FP8_BF16_PAIRED(fp8_bf16_paired_t3_k, 3)
DEF_FP8_BF16_PAIRED(fp8_bf16_paired_t4_k, 4)
#undef DEF_FP8_BF16_PAIRED

// Paired FP8 (4-warp K-split 8x16 simdgroup_matrix MMA) + BF16 GEMV sharing input x (B = 5..8).
// TG: 128 (4 warps), 7.5 KB TG union; bid < p.bf16_tgs runs BF16, bid >= p.bf16_tgs runs 16 FP8 rows/TG.
kernel void fp8_bf16_paired_t8_k(device const uint8_t* w_fp8 [[buffer(0)]],
                                 device const float* row_sc [[buffer(1)]],
                                 device const uint16_t* w_bf16 [[buffer(2)]],
                                 device const uint16_t* x [[buffer(3)]],
                                 device uint8_t* y_fp8 [[buffer(4)]],
                                 device uint16_t* y_bf16 [[buffer(5)]],
                                 constant Fp8Bf16PairedParams& p [[buffer(6)]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint bid [[threadgroup_position_in_grid]],
                                 uint simd_lane [[thread_index_in_simdgroup]],
                                 uint simd_id [[simdgroup_index_in_threadgroup]]) {
  threadgroup union {
    struct {
      half xs[4][8][40];
      half ws[4][16][40];
    } ld;
    float part[4][8][16];
  } sm;
  const int nb = min(8, p.tokens);

  if (int(bid) < p.bf16_tgs) {
    const int k8 = p.k >> 3;
    float acc[8];
    #pragma unroll
    for (int b = 0; b < 8; ++b) acc[b] = 0.0f;

    if (p.bf16_rpg == 1) {
      const int row = int(bid);
      device const uint4* wr4 = reinterpret_cast<device const uint4*>(w_bf16 + size_t(row) * size_t(p.k));
      for (int v = int(tid); v < k8; v += 128) {
        const uint4 wv = wr4[v];
        const float f0 = as_type<float>(wv.x << 16);
        const float f1 = as_type<float>(wv.x & 0xffff0000u);
        const float f2 = as_type<float>(wv.y << 16);
        const float f3 = as_type<float>(wv.y & 0xffff0000u);
        const float f4 = as_type<float>(wv.z << 16);
        const float f5 = as_type<float>(wv.z & 0xffff0000u);
        const float f6 = as_type<float>(wv.w << 16);
        const float f7 = as_type<float>(wv.w & 0xffff0000u);
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
          if (b >= nb) break;
          const uint4 xv = reinterpret_cast<device const uint4*>(x + size_t(b) * size_t(p.ldx))[v];
          float ac = acc[b];
          ac = fma(f0, as_type<float>(xv.x << 16), ac);
          ac = fma(f1, as_type<float>(xv.x & 0xffff0000u), ac);
          ac = fma(f2, as_type<float>(xv.y << 16), ac);
          ac = fma(f3, as_type<float>(xv.y & 0xffff0000u), ac);
          ac = fma(f4, as_type<float>(xv.z << 16), ac);
          ac = fma(f5, as_type<float>(xv.z & 0xffff0000u), ac);
          ac = fma(f6, as_type<float>(xv.w << 16), ac);
          ac = fma(f7, as_type<float>(xv.w & 0xffff0000u), ac);
          acc[b] = ac;
        }
      }
      #pragma unroll
      for (int b = 0; b < 8; ++b) {
        if (b >= nb) break;
        const float ws = simd_sum(acc[b]);
        if (simd_lane == 0u) sm.part[simd_id][0][b] = ws;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid < uint(nb)) {
        const int b = int(tid);
        const float tot = (sm.part[0][0][b] + sm.part[1][0][b]) + (sm.part[2][0][b] + sm.part[3][0][b]);
        y_bf16[size_t(b) * size_t(p.ldy_bf16) + size_t(row)] = f32_to_bf16(tot);
      }
    } else {
      const int row = (int(bid) << 2) + int(simd_id);
      if (row >= p.bf16_n) return;
      device const uint4* wr4 = reinterpret_cast<device const uint4*>(w_bf16 + size_t(row) * size_t(p.k));
      for (int v = int(simd_lane); v < k8; v += 32) {
        const uint4 wv = wr4[v];
        const float f0 = as_type<float>(wv.x << 16);
        const float f1 = as_type<float>(wv.x & 0xffff0000u);
        const float f2 = as_type<float>(wv.y << 16);
        const float f3 = as_type<float>(wv.y & 0xffff0000u);
        const float f4 = as_type<float>(wv.z << 16);
        const float f5 = as_type<float>(wv.z & 0xffff0000u);
        const float f6 = as_type<float>(wv.w << 16);
        const float f7 = as_type<float>(wv.w & 0xffff0000u);
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
          if (b >= nb) break;
          const uint4 xv = reinterpret_cast<device const uint4*>(x + size_t(b) * size_t(p.ldx))[v];
          float ac = acc[b];
          ac = fma(f0, as_type<float>(xv.x << 16), ac);
          ac = fma(f1, as_type<float>(xv.x & 0xffff0000u), ac);
          ac = fma(f2, as_type<float>(xv.y << 16), ac);
          ac = fma(f3, as_type<float>(xv.y & 0xffff0000u), ac);
          ac = fma(f4, as_type<float>(xv.z << 16), ac);
          ac = fma(f5, as_type<float>(xv.z & 0xffff0000u), ac);
          ac = fma(f6, as_type<float>(xv.w << 16), ac);
          ac = fma(f7, as_type<float>(xv.w & 0xffff0000u), ac);
          acc[b] = ac;
        }
      }
      #pragma unroll
      for (int b = 0; b < 8; ++b) {
        if (b >= nb) break;
        const float ws = simd_sum(acc[b]);
        if (simd_lane == 0u) y_bf16[size_t(b) * size_t(p.ldy_bf16) + size_t(row)] = f32_to_bf16(ws);
      }
    }
    return;
  }

  const int fp8_bid = int(bid) - p.bf16_tgs;
  const int n0 = fp8_bid * 16;
  if (n0 >= p.fp8_n) return;
  const int warp = int(simd_id);
  const int lane = int(simd_lane);

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const int xr = lane >> 2;         // 0..7
  const int xc = (lane & 3) * 8;    // 0, 8, 16, 24
  const bool valid_x = (xr < nb);
  threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(&sm.ld.xs[warp][xr][xc]);

  const int wr = lane >> 1;         // 0..15
  const int wc = (lane & 1) * 16;   // 0 or 16
  const bool valid_w = (n0 + wr) < p.fp8_n;
  threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(&sm.ld.ws[warp][wr][wc]);

  for (int k0 = warp * 32; k0 < p.k; k0 += 128) {
    if (valid_x) {
      const uint4 xv = *reinterpret_cast<device const uint4*>(x + size_t(xr) * size_t(p.ldx) + size_t(k0 + xc));
      xdst[0] = bf16x4_to_h4(uint2(xv.x, xv.y));
      xdst[1] = bf16x4_to_h4(uint2(xv.z, xv.w));
    } else {
      xdst[0] = half4(0.0h);
      xdst[1] = half4(0.0h);
    }
    if (valid_w) {
      const uint4 q = *reinterpret_cast<device const uint4*>(w_fp8 + size_t(n0 + wr) * size_t(p.k) + size_t(k0 + wc));
      wdst[0] = e4m3x4_to_h4_raw(q.x);
      wdst[1] = e4m3x4_to_h4_raw(q.y);
      wdst[2] = e4m3x4_to_h4_raw(q.z);
      wdst[3] = e4m3x4_to_h4_raw(q.w);
    } else {
      wdst[0] = half4(0.0h);
      wdst[1] = half4(0.0h);
      wdst[2] = half4(0.0h);
      wdst[3] = half4(0.0h);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int kk = 0; kk < 32; kk += 8) {
      simdgroup_half8x8 a, b0, b1;
      simdgroup_load(a, &sm.ld.xs[warp][0][kk], 40);
      simdgroup_load(b0, &sm.ld.ws[warp][0][kk], 40, ulong2(0, 0), true);
      simdgroup_load(b1, &sm.ld.ws[warp][8][kk], 40, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc0, a, b0, acc0);
      simdgroup_multiply_accumulate(acc1, a, b1, acc1);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_store(acc0, &sm.part[warp][0][0], 16);
  simdgroup_store(acc1, &sm.part[warp][0][8], 16);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int mr = int(tid >> 4);   // 0..7
  const int nc = int(tid & 15u);  // 0..15
  const int col = n0 + nc;
  if (mr < nb && col < p.fp8_n) {
    const float sum = (sm.part[0][mr][nc] + sm.part[1][mr][nc]) + (sm.part[2][mr][nc] + sm.part[3][mr][nc]);
    const float sg = (p.has_row_scale ? row_sc[col] : seg_scale(col, p.seg_end, p.seg_sc)) * 256.0f;
    const float v = sum * sg;
    const size_t yoff = size_t(mr) * size_t(p.ldy_fp8) + size_t(col);
    if (p.y_f32) reinterpret_cast<device float*>(y_fp8)[yoff] = v;
    else reinterpret_cast<device uint16_t*>(y_fp8)[yoff] = f32_to_bf16(v);
  }
}

// ---- Paired split Q8_0 (char4 + block-32 half scales) + BF16 GEMV sharing input x (B = 1..8) ----
// Strictly FP32 accumulation throughout (chunked by 4 tokens for B = 5..8).
template <int kTok>
inline void q8_0_bf16_paired_impl(device const char4* w_q8,
                                  device const half* w_sc,
                                  device const uint16_t* w_bf16,
                                  device const uint16_t* x,
                                  device uint8_t* y_q8,
                                  device uint16_t* y_bf16,
                                  constant Fp8Bf16PairedParams& p,
                                  uint tid,
                                  uint bid,
                                  uint simd_lane,
                                  uint simd_id,
                                  threadgroup float (*red)[4]) {
  constexpr int kChunk = (kTok > 0) ? kTok : 4;

  if (int(bid) < p.bf16_tgs) {
    const int k8 = p.k >> 3;
    if (p.bf16_rpg == 1) {
      const int row = int(bid);
      device const uint4* wr4 = reinterpret_cast<device const uint4*>(w_bf16 + size_t(row) * size_t(p.k));
      for (int t0 = 0; t0 < p.tokens; t0 += kChunk) {
        const int nb = (kTok > 0) ? kTok : min(4, p.tokens - t0);
        float acc[kChunk];
        #pragma unroll
        for (int b = 0; b < kChunk; ++b) acc[b] = 0.0f;
        for (int v = int(tid); v < k8; v += 128) {
          const uint4 wv = wr4[v];
          const float f0 = as_type<float>(wv.x << 16);
          const float f1 = as_type<float>(wv.x & 0xffff0000u);
          const float f2 = as_type<float>(wv.y << 16);
          const float f3 = as_type<float>(wv.y & 0xffff0000u);
          const float f4 = as_type<float>(wv.z << 16);
          const float f5 = as_type<float>(wv.z & 0xffff0000u);
          const float f6 = as_type<float>(wv.w << 16);
          const float f7 = as_type<float>(wv.w & 0xffff0000u);
          #pragma unroll
          for (int b = 0; b < kChunk; ++b) {
            if (kTok == 0 && b >= nb) break;
            const uint4 xv = reinterpret_cast<device const uint4*>(x + size_t(t0 + b) * size_t(p.ldx))[v];
            float ac = acc[b];
            ac = fma(f0, as_type<float>(xv.x << 16), ac);
            ac = fma(f1, as_type<float>(xv.x & 0xffff0000u), ac);
            ac = fma(f2, as_type<float>(xv.y << 16), ac);
            ac = fma(f3, as_type<float>(xv.y & 0xffff0000u), ac);
            ac = fma(f4, as_type<float>(xv.z << 16), ac);
            ac = fma(f5, as_type<float>(xv.z & 0xffff0000u), ac);
            ac = fma(f6, as_type<float>(xv.w << 16), ac);
            ac = fma(f7, as_type<float>(xv.w & 0xffff0000u), ac);
            acc[b] = ac;
          }
        }
        #pragma unroll
        for (int b = 0; b < kChunk; ++b) {
          if (kTok == 0 && b >= nb) break;
          const float ws = simd_sum(acc[b]);
          if (simd_lane == 0u) red[b][simd_id] = ws;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < uint(nb)) {
          const int b = int(tid);
          const float tot = (red[b][0] + red[b][1]) + (red[b][2] + red[b][3]);
          y_bf16[size_t(t0 + b) * size_t(p.ldy_bf16) + size_t(row)] = f32_to_bf16(tot);
        }
        if (kTok > 0) break;
        if (t0 + kChunk < p.tokens) threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    } else {
      const int row = (int(bid) << 2) + int(simd_id);
      if (row >= p.bf16_n) return;
      device const uint4* wr4 = reinterpret_cast<device const uint4*>(w_bf16 + size_t(row) * size_t(p.k));
      for (int t0 = 0; t0 < p.tokens; t0 += kChunk) {
        const int nb = (kTok > 0) ? kTok : min(4, p.tokens - t0);
        float acc[kChunk];
        #pragma unroll
        for (int b = 0; b < kChunk; ++b) acc[b] = 0.0f;
        for (int v = int(simd_lane); v < k8; v += 32) {
          const uint4 wv = wr4[v];
          const float f0 = as_type<float>(wv.x << 16);
          const float f1 = as_type<float>(wv.x & 0xffff0000u);
          const float f2 = as_type<float>(wv.y << 16);
          const float f3 = as_type<float>(wv.y & 0xffff0000u);
          const float f4 = as_type<float>(wv.z << 16);
          const float f5 = as_type<float>(wv.z & 0xffff0000u);
          const float f6 = as_type<float>(wv.w << 16);
          const float f7 = as_type<float>(wv.w & 0xffff0000u);
          #pragma unroll
          for (int b = 0; b < kChunk; ++b) {
            if (kTok == 0 && b >= nb) break;
            const uint4 xv = reinterpret_cast<device const uint4*>(x + size_t(t0 + b) * size_t(p.ldx))[v];
            float ac = acc[b];
            ac = fma(f0, as_type<float>(xv.x << 16), ac);
            ac = fma(f1, as_type<float>(xv.x & 0xffff0000u), ac);
            ac = fma(f2, as_type<float>(xv.y << 16), ac);
            ac = fma(f3, as_type<float>(xv.y & 0xffff0000u), ac);
            ac = fma(f4, as_type<float>(xv.z << 16), ac);
            ac = fma(f5, as_type<float>(xv.z & 0xffff0000u), ac);
            ac = fma(f6, as_type<float>(xv.w << 16), ac);
            ac = fma(f7, as_type<float>(xv.w & 0xffff0000u), ac);
            acc[b] = ac;
          }
        }
        #pragma unroll
        for (int b = 0; b < kChunk; ++b) {
          if (kTok == 0 && b >= nb) break;
          const float ws = simd_sum(acc[b]);
          if (simd_lane == 0u) y_bf16[size_t(t0 + b) * size_t(p.ldy_bf16) + size_t(row)] = f32_to_bf16(ws);
        }
        if (kTok > 0) break;
      }
    }
    return;
  }

  const int q8_bid = int(bid) - p.bf16_tgs;
  const int k16 = p.k >> 4;
  const int nblk = p.k >> 5;
  const size_t k4 = size_t(p.k >> 2);

  if (p.fp8_rpg == 1) {
    const int row = q8_bid;
    device const char4* wr4 = w_q8 + size_t(row) * k4;
    device const half* sc_row = w_sc + size_t(row) * size_t(nblk);
    for (int t0 = 0; t0 < p.tokens; t0 += kChunk) {
      const int nb = (kTok > 0) ? kTok : min(4, p.tokens - t0);
      float acc[kChunk];
      #pragma unroll
      for (int b = 0; b < kChunk; ++b) acc[b] = 0.0f;
      for (int v = int(tid); v < k16; v += 128) {
        const int k0 = v << 4;
        const float sc = float(sc_row[k0 >> 5]);
        device const char4* wv = wr4 + size_t(v) * 4u;
        const float4 q0 = float4(wv[0]);
        const float4 q1 = float4(wv[1]);
        const float4 q2 = float4(wv[2]);
        const float4 q3 = float4(wv[3]);
        #pragma unroll
        for (int b = 0; b < kChunk; ++b) {
          if (kTok == 0 && b >= nb) break;
          device const ushort4* xv = reinterpret_cast<device const ushort4*>(x + size_t(t0 + b) * size_t(p.ldx) + size_t(k0));
          const float d = (dot(bf16x4_to_f32x4(xv[0]), q0) + dot(bf16x4_to_f32x4(xv[1]), q1))
                        + (dot(bf16x4_to_f32x4(xv[2]), q2) + dot(bf16x4_to_f32x4(xv[3]), q3));
          acc[b] = fma(d, sc, acc[b]);
        }
      }
      #pragma unroll
      for (int b = 0; b < kChunk; ++b) {
        if (kTok == 0 && b >= nb) break;
        const float ws = simd_sum(acc[b]);
        if (simd_lane == 0u) red[b][simd_id] = ws;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid < uint(nb)) {
        const int b = int(tid);
        const float tot = (red[b][0] + red[b][1]) + (red[b][2] + red[b][3]);
        const size_t yoff = size_t(t0 + b) * size_t(p.ldy_fp8) + size_t(row);
        if (p.y_f32) reinterpret_cast<device float*>(y_q8)[yoff] = tot;
        else reinterpret_cast<device uint16_t*>(y_q8)[yoff] = f32_to_bf16(tot);
      }
      if (kTok > 0) break;
      if (t0 + kChunk < p.tokens) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  } else {
    const int row = (q8_bid << 2) + int(simd_id);
    if (row >= p.fp8_n) return;
    device const char4* wr4 = w_q8 + size_t(row) * k4;
    device const half* sc_row = w_sc + size_t(row) * size_t(nblk);
    for (int t0 = 0; t0 < p.tokens; t0 += kChunk) {
      const int nb = (kTok > 0) ? kTok : min(4, p.tokens - t0);
      float acc[kChunk];
      #pragma unroll
      for (int b = 0; b < kChunk; ++b) acc[b] = 0.0f;
      for (int v = int(simd_lane); v < k16; v += 32) {
        const int k0 = v << 4;
        const float sc = float(sc_row[k0 >> 5]);
        device const char4* wv = wr4 + size_t(v) * 4u;
        const float4 q0 = float4(wv[0]);
        const float4 q1 = float4(wv[1]);
        const float4 q2 = float4(wv[2]);
        const float4 q3 = float4(wv[3]);
        #pragma unroll
        for (int b = 0; b < kChunk; ++b) {
          if (kTok == 0 && b >= nb) break;
          device const ushort4* xv = reinterpret_cast<device const ushort4*>(x + size_t(t0 + b) * size_t(p.ldx) + size_t(k0));
          const float d = (dot(bf16x4_to_f32x4(xv[0]), q0) + dot(bf16x4_to_f32x4(xv[1]), q1))
                        + (dot(bf16x4_to_f32x4(xv[2]), q2) + dot(bf16x4_to_f32x4(xv[3]), q3));
          acc[b] = fma(d, sc, acc[b]);
        }
      }
      #pragma unroll
      for (int b = 0; b < kChunk; ++b) {
        if (kTok == 0 && b >= nb) break;
        const float ws = simd_sum(acc[b]);
        if (simd_lane == 0u) {
          const size_t yoff = size_t(t0 + b) * size_t(p.ldy_fp8) + size_t(row);
          if (p.y_f32) reinterpret_cast<device float*>(y_q8)[yoff] = ws;
          else reinterpret_cast<device uint16_t*>(y_q8)[yoff] = f32_to_bf16(ws);
        }
      }
      if (kTok > 0) break;
    }
  }
}

#define DEF_Q8_BF16_PAIRED(NAME, TOK, RED_ROWS)                                 \
  kernel void NAME(device const char4* w_q8 [[buffer(0)]],                      \
                   device const half* w_sc [[buffer(1)]],                       \
                   device const uint16_t* w_bf16 [[buffer(2)]],                 \
                   device const uint16_t* x [[buffer(3)]],                      \
                   device uint8_t* y_q8 [[buffer(4)]],                          \
                   device uint16_t* y_bf16 [[buffer(5)]],                       \
                   constant Fp8Bf16PairedParams& p [[buffer(6)]],               \
                   uint tid [[thread_index_in_threadgroup]],                    \
                   uint bid [[threadgroup_position_in_grid]],                   \
                   uint simd_lane [[thread_index_in_simdgroup]],                \
                   uint simd_id [[simdgroup_index_in_threadgroup]]) {           \
    threadgroup float red[RED_ROWS][4];                                         \
    q8_0_bf16_paired_impl<TOK>(w_q8, w_sc, w_bf16, x, y_q8, y_bf16, p,          \
                               tid, bid, simd_lane, simd_id, red);              \
  }
DEF_Q8_BF16_PAIRED(q8_0_bf16_paired_t1_k, 1, 1)
DEF_Q8_BF16_PAIRED(q8_0_bf16_paired_t2_k, 2, 2)
DEF_Q8_BF16_PAIRED(q8_0_bf16_paired_t3_k, 3, 3)
DEF_Q8_BF16_PAIRED(q8_0_bf16_paired_t4_k, 4, 4)
DEF_Q8_BF16_PAIRED(q8_0_bf16_paired_t8_k, 0, 4)
#undef DEF_Q8_BF16_PAIRED

// ---- Paired NVFP4 T16 + BF16 GEMV sharing input x (B = 1..8) ----
struct Nvfp4Bf16PairedParams {
  int32_t nvfp4_n;
  int32_t bf16_n;
  int32_t k;
  int32_t ldx;
  int32_t ldy_nvfp4;
  int32_t ldy_bf16;
  int32_t tokens;
  int32_t y_f32;
  int32_t bf16_rpg;
  int32_t bf16_tgs;
  int32_t pad0;
  int32_t pad1;
  int4 seg_end;
  float4 seg_sc;
};

template <int kTok>
inline void nvfp4_bf16_paired_impl(device const uint8_t* codes,
                                   device const uint8_t* scales,
                                   device const uint16_t* w_bf16,
                                   device const uint16_t* x,
                                   device uint8_t* y_nvfp4,
                                   device uint16_t* y_bf16,
                                   constant Nvfp4Bf16PairedParams& p,
                                   uint tid,
                                   uint bid,
                                   uint simd_lane,
                                   uint simd_id,
                                   threadgroup half (*xs)[kTok][64],
                                   threadgroup float (*part)[16][kTok]) {
  constexpr int kMaxB = kTok;
  const int nb = (kTok == 8) ? min(8, p.tokens) : kTok;

  if (int(bid) < p.bf16_tgs) {
    const int k8 = p.k >> 3;
    float acc[kMaxB];
    #pragma unroll
    for (int b = 0; b < kMaxB; ++b) acc[b] = 0.0f;

    if (p.bf16_rpg == 1) {
      const int row = int(bid);
      device const uint4* wr4 = reinterpret_cast<device const uint4*>(w_bf16 + size_t(row) * size_t(p.k));
      for (int v = int(tid); v < k8; v += 256) {
        const uint4 wv = wr4[v];
        const float f0 = as_type<float>(wv.x << 16);
        const float f1 = as_type<float>(wv.x & 0xffff0000u);
        const float f2 = as_type<float>(wv.y << 16);
        const float f3 = as_type<float>(wv.y & 0xffff0000u);
        const float f4 = as_type<float>(wv.z << 16);
        const float f5 = as_type<float>(wv.z & 0xffff0000u);
        const float f6 = as_type<float>(wv.w << 16);
        const float f7 = as_type<float>(wv.w & 0xffff0000u);
        #pragma unroll
        for (int b = 0; b < kMaxB; ++b) {
          if (kTok == 8 && b >= nb) break;
          const uint4 xv = reinterpret_cast<device const uint4*>(x + size_t(b) * size_t(p.ldx))[v];
          float ac = acc[b];
          ac = fma(f0, as_type<float>(xv.x << 16), ac);
          ac = fma(f1, as_type<float>(xv.x & 0xffff0000u), ac);
          ac = fma(f2, as_type<float>(xv.y << 16), ac);
          ac = fma(f3, as_type<float>(xv.y & 0xffff0000u), ac);
          ac = fma(f4, as_type<float>(xv.z << 16), ac);
          ac = fma(f5, as_type<float>(xv.z & 0xffff0000u), ac);
          ac = fma(f6, as_type<float>(xv.w << 16), ac);
          ac = fma(f7, as_type<float>(xv.w & 0xffff0000u), ac);
          acc[b] = ac;
        }
      }
      #pragma unroll
      for (int b = 0; b < kMaxB; ++b) {
        if (kTok == 8 && b >= nb) break;
        const float ws = simd_sum(acc[b]);
        if (simd_lane == 0u) part[simd_id][0][b] = ws;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid < uint(nb)) {
        const int b = int(tid);
        const float tot = (part[0][0][b] + part[1][0][b]) + (part[2][0][b] + part[3][0][b]) +
                          (part[4][0][b] + part[5][0][b]) + (part[6][0][b] + part[7][0][b]);
        y_bf16[size_t(b) * size_t(p.ldy_bf16) + size_t(row)] = f32_to_bf16(tot);
      }
    } else {
      const int row = (int(bid) << 3) + int(simd_id);
      if (row >= p.bf16_n) return;
      device const uint4* wr4 = reinterpret_cast<device const uint4*>(w_bf16 + size_t(row) * size_t(p.k));
      for (int v = int(simd_lane); v < k8; v += 32) {
        const uint4 wv = wr4[v];
        const float f0 = as_type<float>(wv.x << 16);
        const float f1 = as_type<float>(wv.x & 0xffff0000u);
        const float f2 = as_type<float>(wv.y << 16);
        const float f3 = as_type<float>(wv.y & 0xffff0000u);
        const float f4 = as_type<float>(wv.z << 16);
        const float f5 = as_type<float>(wv.z & 0xffff0000u);
        const float f6 = as_type<float>(wv.w << 16);
        const float f7 = as_type<float>(wv.w & 0xffff0000u);
        #pragma unroll
        for (int b = 0; b < kMaxB; ++b) {
          if (kTok == 8 && b >= nb) break;
          const uint4 xv = reinterpret_cast<device const uint4*>(x + size_t(b) * size_t(p.ldx))[v];
          float ac = acc[b];
          ac = fma(f0, as_type<float>(xv.x << 16), ac);
          ac = fma(f1, as_type<float>(xv.x & 0xffff0000u), ac);
          ac = fma(f2, as_type<float>(xv.y << 16), ac);
          ac = fma(f3, as_type<float>(xv.y & 0xffff0000u), ac);
          ac = fma(f4, as_type<float>(xv.z << 16), ac);
          ac = fma(f5, as_type<float>(xv.z & 0xffff0000u), ac);
          ac = fma(f6, as_type<float>(xv.w << 16), ac);
          ac = fma(f7, as_type<float>(xv.w & 0xffff0000u), ac);
          acc[b] = ac;
        }
      }
      #pragma unroll
      for (int b = 0; b < kMaxB; ++b) {
        if (kTok == 8 && b >= nb) break;
        const float ws = simd_sum(acc[b]);
        if (simd_lane == 0u) y_bf16[size_t(b) * size_t(p.ldy_bf16) + size_t(row)] = f32_to_bf16(ws);
      }
    }
    return;
  }

  const int band = int(bid) - p.bf16_tgs;
  const int warp = int(simd_id);
  const int lane = int(simd_lane);
  const int r = lane & 15;
  const int h = lane >> 4;
  const int row = band * 16 + r;
  if (band * 16 >= p.nvfp4_n) return;

  const int words = p.k / 64;
  device const uint8_t* cband = codes + size_t(band) * 8u * size_t(p.k) + size_t(lane) * 16u;
  device const uint8_t* sband = scales + size_t(band) * size_t(p.k) + size_t(r) * 4u;
  const int lb = lane >> 3;       // 0..3
  const int lc = (lane & 7) * 8;  // 0, 8, ..., 56

  float acc[kMaxB];
  #pragma unroll
  for (int b = 0; b < kMaxB; ++b) acc[b] = 0.0f;

  for (int it = warp; it < words; it += 8) {
    #pragma unroll
    for (int b0 = 0; b0 < kMaxB; b0 += 4) {
      const int b = b0 + lb;
      if (b < nb) {
        const uint4 xv = *reinterpret_cast<device const uint4*>(
            x + size_t(b) * size_t(p.ldx) + size_t(it) * 64u + size_t(lc));
        threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(&xs[warp][b][lc]);
        xdst[0] = bf16x4_to_h4(uint2(xv.x, xv.y));
        xdst[1] = bf16x4_to_h4(uint2(xv.z, xv.w));
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint4 q = *reinterpret_cast<device const uint4*>(cband + size_t(it) * 512u);
    const uint32_t sw = (*reinterpret_cast<device const uint32_t*>(sband + size_t(it) * 64u)) >> (16 * h);
    const float s0 = float(e4m3_to_h_raw(sw & 0xffu));
    const half4 w0 = decode_e2m1_4(uint16_t(q.x & 0xffffu));
    const half4 w1 = decode_e2m1_4(uint16_t(q.x >> 16));
    const half4 w2 = decode_e2m1_4(uint16_t(q.y & 0xffffu));
    const half4 w3 = decode_e2m1_4(uint16_t(q.y >> 16));
    #pragma unroll
    for (int b = 0; b < kMaxB; ++b) {
      if (kTok == 8 && b >= nb) break;
      threadgroup const half4* xb = reinterpret_cast<threadgroup const half4*>(&xs[warp][b][h * 32]);
      const half4 pr = fma(w0, xb[0], fma(w1, xb[1], fma(w2, xb[2], w3 * xb[3])));
      acc[b] = fma(s0, float(pr.x + pr.y) + float(pr.z + pr.w), acc[b]);
    }
    const float s1 = float(e4m3_to_h_raw((sw >> 8) & 0xffu));
    const half4 w4 = decode_e2m1_4(uint16_t(q.z & 0xffffu));
    const half4 w5 = decode_e2m1_4(uint16_t(q.z >> 16));
    const half4 w6 = decode_e2m1_4(uint16_t(q.w & 0xffffu));
    const half4 w7 = decode_e2m1_4(uint16_t(q.w >> 16));
    #pragma unroll
    for (int b = 0; b < kMaxB; ++b) {
      if (kTok == 8 && b >= nb) break;
      threadgroup const half4* xb = reinterpret_cast<threadgroup const half4*>(&xs[warp][b][h * 32 + 16]);
      const half4 pr = fma(w4, xb[0], fma(w5, xb[1], fma(w6, xb[2], w7 * xb[3])));
      acc[b] = fma(s1, float(pr.x + pr.y) + float(pr.z + pr.w), acc[b]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  #pragma unroll
  for (int b = 0; b < kMaxB; ++b) {
    if (kTok == 8 && b >= nb) break;
    acc[b] += simd_shuffle_xor(acc[b], 16);
    if (h == 0) part[warp][r][b] = acc[b];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (warp != 0 || h != 0 || row >= p.nvfp4_n) return;
  const float sg = seg_scale(row, p.seg_end, p.seg_sc) * 256.0f;
  #pragma unroll
  for (int b = 0; b < kMaxB; ++b) {
    if (kTok == 8 && b >= nb) break;
    const float v = ((part[0][r][b] + part[1][r][b]) + (part[2][r][b] + part[3][r][b]) +
                     (part[4][r][b] + part[5][r][b]) + (part[6][r][b] + part[7][r][b])) * sg;
    const size_t yoff = size_t(b) * size_t(p.ldy_nvfp4) + size_t(row);
    if (p.y_f32) reinterpret_cast<device float*>(y_nvfp4)[yoff] = v;
    else reinterpret_cast<device uint16_t*>(y_nvfp4)[yoff] = f32_to_bf16(v);
  }
}

#define DEF_NVFP4_BF16_PAIRED(NAME, TOK)                                          \
  kernel void NAME(device const uint8_t* codes [[buffer(0)]],                     \
                   device const uint8_t* scales [[buffer(1)]],                    \
                   device const uint16_t* w_bf16 [[buffer(2)]],                   \
                   device const uint16_t* x [[buffer(3)]],                        \
                   device uint8_t* y_nvfp4 [[buffer(4)]],                         \
                   device uint16_t* y_bf16 [[buffer(5)]],                         \
                   constant Nvfp4Bf16PairedParams& p [[buffer(6)]],               \
                   uint tid [[thread_index_in_threadgroup]],                      \
                   uint bid [[threadgroup_position_in_grid]],                     \
                   uint simd_lane [[thread_index_in_simdgroup]],                  \
                   uint simd_id [[simdgroup_index_in_threadgroup]]) {             \
    threadgroup half xs[8][TOK][64];                                              \
    threadgroup float part[8][16][TOK];                                           \
    nvfp4_bf16_paired_impl<TOK>(codes, scales, w_bf16, x, y_nvfp4, y_bf16, p,     \
                                tid, bid, simd_lane, simd_id, xs, part);          \
  }
DEF_NVFP4_BF16_PAIRED(nvfp4_bf16_paired_t1_k, 1)
DEF_NVFP4_BF16_PAIRED(nvfp4_bf16_paired_t2_k, 2)
DEF_NVFP4_BF16_PAIRED(nvfp4_bf16_paired_t3_k, 3)
DEF_NVFP4_BF16_PAIRED(nvfp4_bf16_paired_t4_k, 4)
#undef DEF_NVFP4_BF16_PAIRED

// Paired NVFP4 T16 (4-warp K-split 8x16 simdgroup_matrix MMA) + BF16 GEMV sharing input x (B = 5..8).
// TG: 128 (4 warps), 7.5 KB TG union; bid < p.bf16_tgs runs BF16, bid >= p.bf16_tgs runs 1 T16 band (16 rows)/TG.
kernel void nvfp4_bf16_paired_t8_k(device const uint8_t* codes [[buffer(0)]],
                                   device const uint8_t* scales [[buffer(1)]],
                                   device const uint16_t* w_bf16 [[buffer(2)]],
                                   device const uint16_t* x [[buffer(3)]],
                                   device uint8_t* y_nvfp4 [[buffer(4)]],
                                   device uint16_t* y_bf16 [[buffer(5)]],
                                   constant Nvfp4Bf16PairedParams& p [[buffer(6)]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint bid [[threadgroup_position_in_grid]],
                                   uint simd_lane [[thread_index_in_simdgroup]],
                                   uint simd_id [[simdgroup_index_in_threadgroup]]) {
  threadgroup union {
    struct {
      half xs[4][8][40];
      half ws[4][16][40];
    } ld;
    float part[4][8][16];
  } sm;
  const int nb = min(8, p.tokens);

  if (int(bid) < p.bf16_tgs) {
    const int k8 = p.k >> 3;
    float acc[8];
    #pragma unroll
    for (int b = 0; b < 8; ++b) acc[b] = 0.0f;

    if (p.bf16_rpg == 1) {
      const int row = int(bid);
      device const uint4* wr4 = reinterpret_cast<device const uint4*>(w_bf16 + size_t(row) * size_t(p.k));
      for (int v = int(tid); v < k8; v += 128) {
        const uint4 wv = wr4[v];
        const float f0 = as_type<float>(wv.x << 16);
        const float f1 = as_type<float>(wv.x & 0xffff0000u);
        const float f2 = as_type<float>(wv.y << 16);
        const float f3 = as_type<float>(wv.y & 0xffff0000u);
        const float f4 = as_type<float>(wv.z << 16);
        const float f5 = as_type<float>(wv.z & 0xffff0000u);
        const float f6 = as_type<float>(wv.w << 16);
        const float f7 = as_type<float>(wv.w & 0xffff0000u);
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
          if (b >= nb) break;
          const uint4 xv = reinterpret_cast<device const uint4*>(x + size_t(b) * size_t(p.ldx))[v];
          float ac = acc[b];
          ac = fma(f0, as_type<float>(xv.x << 16), ac);
          ac = fma(f1, as_type<float>(xv.x & 0xffff0000u), ac);
          ac = fma(f2, as_type<float>(xv.y << 16), ac);
          ac = fma(f3, as_type<float>(xv.y & 0xffff0000u), ac);
          ac = fma(f4, as_type<float>(xv.z << 16), ac);
          ac = fma(f5, as_type<float>(xv.z & 0xffff0000u), ac);
          ac = fma(f6, as_type<float>(xv.w << 16), ac);
          ac = fma(f7, as_type<float>(xv.w & 0xffff0000u), ac);
          acc[b] = ac;
        }
      }
      #pragma unroll
      for (int b = 0; b < 8; ++b) {
        if (b >= nb) break;
        const float ws = simd_sum(acc[b]);
        if (simd_lane == 0u) sm.part[simd_id][0][b] = ws;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid < uint(nb)) {
        const int b = int(tid);
        const float tot = (sm.part[0][0][b] + sm.part[1][0][b]) + (sm.part[2][0][b] + sm.part[3][0][b]);
        y_bf16[size_t(b) * size_t(p.ldy_bf16) + size_t(row)] = f32_to_bf16(tot);
      }
    } else {
      const int row = (int(bid) << 2) + int(simd_id);
      if (row >= p.bf16_n) return;
      device const uint4* wr4 = reinterpret_cast<device const uint4*>(w_bf16 + size_t(row) * size_t(p.k));
      for (int v = int(simd_lane); v < k8; v += 32) {
        const uint4 wv = wr4[v];
        const float f0 = as_type<float>(wv.x << 16);
        const float f1 = as_type<float>(wv.x & 0xffff0000u);
        const float f2 = as_type<float>(wv.y << 16);
        const float f3 = as_type<float>(wv.y & 0xffff0000u);
        const float f4 = as_type<float>(wv.z << 16);
        const float f5 = as_type<float>(wv.z & 0xffff0000u);
        const float f6 = as_type<float>(wv.w << 16);
        const float f7 = as_type<float>(wv.w & 0xffff0000u);
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
          if (b >= nb) break;
          const uint4 xv = reinterpret_cast<device const uint4*>(x + size_t(b) * size_t(p.ldx))[v];
          float ac = acc[b];
          ac = fma(f0, as_type<float>(xv.x << 16), ac);
          ac = fma(f1, as_type<float>(xv.x & 0xffff0000u), ac);
          ac = fma(f2, as_type<float>(xv.y << 16), ac);
          ac = fma(f3, as_type<float>(xv.y & 0xffff0000u), ac);
          ac = fma(f4, as_type<float>(xv.z << 16), ac);
          ac = fma(f5, as_type<float>(xv.z & 0xffff0000u), ac);
          ac = fma(f6, as_type<float>(xv.w << 16), ac);
          ac = fma(f7, as_type<float>(xv.w & 0xffff0000u), ac);
          acc[b] = ac;
        }
      }
      #pragma unroll
      for (int b = 0; b < 8; ++b) {
        if (b >= nb) break;
        const float ws = simd_sum(acc[b]);
        if (simd_lane == 0u) y_bf16[size_t(b) * size_t(p.ldy_bf16) + size_t(row)] = f32_to_bf16(ws);
      }
    }
    return;
  }

  const int band = int(bid) - p.bf16_tgs;
  const int n0 = band * 16;
  if (n0 >= p.nvfp4_n) return;
  const int warp = int(simd_id);
  const int lane = int(simd_lane);

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const int xr = lane >> 2;         // 0..7
  const int xc = (lane & 3) * 8;    // 0, 8, 16, 24
  const bool valid_x = (xr < nb);
  threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(&sm.ld.xs[warp][xr][xc]);

  const int r = lane >> 1;          // 0..15
  const int sub = lane & 1;         // 0 or 1
  threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(&sm.ld.ws[warp][r][sub * 16]);

  const int steps = p.k / 64;
  const size_t c_band_base = size_t(band) * 8u * size_t(p.k);
  const size_t s_band_base = size_t(band) * size_t(p.k);
  for (int st = warp; st < steps; st += 4) {
    for (int h = 0; h < 2; ++h) {
      const int k0 = st * 64 + h * 32;
      if (valid_x) {
        const uint4 xv = *reinterpret_cast<device const uint4*>(x + size_t(xr) * size_t(p.ldx) + size_t(k0 + xc));
        xdst[0] = bf16x4_to_h4(uint2(xv.x, xv.y));
        xdst[1] = bf16x4_to_h4(uint2(xv.z, xv.w));
      } else {
        xdst[0] = half4(0.0h);
        xdst[1] = half4(0.0h);
      }

      const size_t c_off = c_band_base + size_t(st) * 512u + size_t(h * 16 + r) * 16u + size_t(sub) * 8u;
      const size_t s_off = s_band_base + size_t(st) * 64u + size_t(r) * 4u + size_t(h * 2 + sub);
      {
        const uint2 q = *reinterpret_cast<device const uint2*>(codes + c_off);
        const half sh = e4m3_to_h_raw(scales[s_off]);
        wdst[0] = decode_e2m1_4(uint16_t(q.x & 0xffffu)) * sh;
        wdst[1] = decode_e2m1_4(uint16_t(q.x >> 16)) * sh;
        wdst[2] = decode_e2m1_4(uint16_t(q.y & 0xffffu)) * sh;
        wdst[3] = decode_e2m1_4(uint16_t(q.y >> 16)) * sh;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      #pragma unroll
      for (int kk = 0; kk < 32; kk += 8) {
        simdgroup_half8x8 a, b0, b1;
        simdgroup_load(a, &sm.ld.xs[warp][0][kk], 40);
        simdgroup_load(b0, &sm.ld.ws[warp][0][kk], 40, ulong2(0, 0), true);
        simdgroup_load(b1, &sm.ld.ws[warp][8][kk], 40, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc0, a, b0, acc0);
        simdgroup_multiply_accumulate(acc1, a, b1, acc1);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_store(acc0, &sm.part[warp][0][0], 16);
  simdgroup_store(acc1, &sm.part[warp][0][8], 16);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int mr = int(tid >> 4);   // 0..7
  const int nc = int(tid & 15u);  // 0..15
  const int col = n0 + nc;
  if (mr < nb && col < p.nvfp4_n) {
    const float g_sum = (sm.part[0][mr][nc] + sm.part[1][mr][nc]) + (sm.part[2][mr][nc] + sm.part[3][mr][nc]);
    const float v = g_sum * (seg_scale(col, p.seg_end, p.seg_sc) * 256.0f);
    const size_t yoff = size_t(mr) * size_t(p.ldy_nvfp4) + size_t(col);
    if (p.y_f32) reinterpret_cast<device float*>(y_nvfp4)[yoff] = v;
    else reinterpret_cast<device uint16_t*>(y_nvfp4)[yoff] = f32_to_bf16(v);
  }
}
)msl";

constexpr const char* kLib = "metal_linear";

void fill_segs(const MatrixDesc& m, int32_t end_out[4], float sc_out[4]) {
  for (int i = 0; i < 4; ++i) {
    const int j = i < m.num_segments ? i : std::max(0, m.num_segments - 1);
    end_out[i] = (i < m.num_segments - 1) ? m.segments[i].row_end : INT_MAX;
    sc_out[i] = m.num_segments > 0 ? m.segments[j].scale : 1.0f;
  }
}

Status run_nvfp4(backend::Stream& s, const Nvfp4Args& a) {
  TS_RETURN_IF_ERROR(check_matrix(a.w, "metal nvfp4"));
  if (a.tokens <= 0 || !a.x || !a.y) return invalid_argument("metal nvfp4: bad args");
  if ((a.residual || a.glu) && a.sq_relu_clamp > 0.0f) {
    return invalid_argument("metal nvfp4: sq_relu_clamp is not supported with residual or glu");
  }
  struct alignas(16) Params {
    int32_t n, k, ldx, ldy, ld_res, tokens, y_f32, has_res, glu, ks_shift;
    float sq_relu_clamp;
    int32_t pad1;
    int32_t seg_end[4];
    float seg_sc[4];
    int32_t seg_up_end[4];
    float seg_up_sc[4];
  } p{};
  static_assert(sizeof(Params) == 112, "Nvfp4Params must match 112-byte 16B-aligned MSL layout");
  p.n = a.w.n;
  p.k = a.w.k;
  p.ldx = a.ldx;
  p.ldy = a.ldy;
  p.ld_res = a.ld_residual;
  p.tokens = a.tokens;
  p.y_f32 = a.y_type == kernels::dense::DType::kF32 ? 1 : 0;
  p.has_res = a.residual ? 1 : 0;
  p.glu = a.glu ? 1 : 0;
  p.sq_relu_clamp = a.sq_relu_clamp;
  fill_segs(a.w, p.seg_end, p.seg_sc);
  if (a.glu) fill_segs(a.w_up, p.seg_up_end, p.seg_up_sc);

  const int bands = a.w.n / 16;
  const int most = a.glu ? 2 : 3;
  int sh = 0;
  auto blocks_at = [&](int shift) { return backend::div_up(bands, (8 >> shift) / (a.glu ? 2 : 1)); };
  while (sh < most && blocks_at(sh) * 8 < 2048 && (a.w.k / 64) >> (sh + 1) >= 4) ++sh;
  p.ks_shift = sh;
  const int gx = blocks_at(sh);
  const int gy = backend::div_up(a.tokens, 4);

  const void* dummy = a.y;
  mtl::BufferArg bufs[7] = {
      {0, a.w.data},
      {1, a.w.scales},
      {2, a.glu ? a.w_up.data : a.w.data},
      {3, a.glu ? a.w_up.scales : a.w.scales},
      {4, a.x},
      {5, a.y},
      {6, a.residual ? a.residual : dummy},
  };
  mtl::BytesArg bytes[1] = {{7, &p, sizeof(p)}};
  const bool use_sqrelu = (a.sq_relu_clamp > 0.0f);
  const uint32_t g128_x = backend::div_up<uint32_t>(static_cast<uint32_t>(a.w.n), 128);
  const uint32_t g64_y = backend::div_up<uint32_t>(static_cast<uint32_t>(a.tokens), 64);
  const bool use_sg64x128 = (!a.glu && !a.residual && a.y_type == kernels::dense::DType::kBF16 &&
                             a.tokens >= 128 && a.w.n >= 128 && (a.w.k % 64) == 0 && (a.ldx & 7) == 0 &&
                             (g128_x * g64_y) >= 64u);
  const bool use_sg = (a.tokens >= 16 && (a.w.n % 64 == 0) && (a.w.k % 64 == 0));
  const bool use_sg8 = (a.tokens >= 5 && a.tokens <= 15 && (a.w.n % 16 == 0) && (a.w.k % 64 == 0) && (a.ldx & 7) == 0);
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kLinearMsl;
  if (use_sg64x128) {
    d.kernel_name = use_sqrelu ? "nvfp4_gemm_sg64x128_sqrelu_k" : "nvfp4_gemm_sg64x128_lin_k";
    d.grid[0] = g128_x;
    d.grid[1] = g64_y;
    d.tg[0] = 256;
  } else if (use_sg) {
    d.kernel_name = a.glu ? "nvfp4_gemm_sg_glu_k" : (use_sqrelu ? "nvfp4_gemm_sg_sqrelu_k" : "nvfp4_gemm_sg_lin_k");
    d.grid[0] = static_cast<uint32_t>(a.w.n / 64);
    d.grid[1] = static_cast<uint32_t>(backend::div_up(a.tokens, 32));
    d.tg[0] = 128;
  } else if (use_sg8) {
    d.kernel_name = a.glu ? "nvfp4_gemm8x16_ks4_glu_k"
                          : (use_sqrelu ? "nvfp4_gemm8x16_ks4_sqrelu_k" : "nvfp4_gemm8x16_ks4_lin_k");
    d.grid[0] = static_cast<uint32_t>(a.w.n / 16);
    d.grid[1] = static_cast<uint32_t>(backend::div_up(a.tokens, 8));
    d.tg[0] = 128;
  } else if (a.tokens == 1 && (a.w.n > 8192) && (a.w.n % 16 == 0) && (a.w.k % 64 == 0)) {
    d.kernel_name = a.glu ? "nvfp4_1tok_glu_k" : (use_sqrelu ? "nvfp4_1tok_sqrelu_k" : "nvfp4_1tok_lin_k");
    d.grid[0] = static_cast<uint32_t>(backend::div_up(a.w.n / 16, 4));
    d.grid[1] = 1;
    d.tg[0] = 128;
  } else if (a.tokens == 1 && (a.w.n % 16 == 0) && (a.w.k % 64 == 0)) {
    d.kernel_name = a.glu ? "nvfp4_1tok_ks_glu_k" : (use_sqrelu ? "nvfp4_1tok_ks_sqrelu_k" : "nvfp4_1tok_ks_k");
    d.grid[0] = static_cast<uint32_t>(a.w.n / 16);
    d.grid[1] = 1;
    d.tg[0] = 256;
  } else if ((a.tokens >= 2 && a.tokens <= 4) && (a.w.n % 16 == 0) && (a.w.k % 64 == 0) && (a.ldx & 7) == 0) {
    static constexpr const char* kLinNames[3] = {"nvfp4_t2_lin_k", "nvfp4_t3_lin_k", "nvfp4_t4_lin_k"};
    static constexpr const char* kSqReluNames[3] = {"nvfp4_t2_sqrelu_k", "nvfp4_t3_sqrelu_k", "nvfp4_t4_sqrelu_k"};
    static constexpr const char* kGluNames[3] = {"nvfp4_t2_glu_k", "nvfp4_t3_glu_k", "nvfp4_t4_glu_k"};
    d.kernel_name = a.glu ? kGluNames[a.tokens - 2]
                          : (use_sqrelu ? kSqReluNames[a.tokens - 2] : kLinNames[a.tokens - 2]);
    d.grid[0] = static_cast<uint32_t>(a.w.n / 16);
    d.grid[1] = 1;
    d.tg[0] = 256;
  } else {
    d.kernel_name = "nvfp4_k";
    d.grid[0] = static_cast<uint32_t>(gx);
    d.grid[1] = static_cast<uint32_t>(gy);
    d.tg[0] = 256;
  }
  d.bufs = bufs;
  d.num_bufs = 7;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status run_fp8(backend::Stream& s, const Fp8Args& a) {
  TS_RETURN_IF_ERROR(check_matrix(a.w, "metal fp8"));
  if (a.tokens <= 0 || !a.x || !a.y) return invalid_argument("metal fp8: bad args");
  struct alignas(16) Params {
    int32_t n, k, ldx, ldy, ld_res, tokens, y_f32, has_res, glu, has_row_scale;
    float sq_relu_clamp;
    int32_t pad1;
    int32_t seg_end[4];
    float seg_sc[4];
    int32_t seg_up_end[4];
    float seg_up_sc[4];
  } p{};
  p.n = a.w.n;
  p.k = a.w.k;
  p.ldx = a.ldx;
  p.ldy = a.ldy;
  p.ld_res = a.ld_residual;
  p.tokens = a.tokens;
  p.y_f32 = a.y_type == kernels::dense::DType::kF32 ? 1 : 0;
  p.has_res = a.residual ? 1 : 0;
  p.glu = a.glu ? 1 : 0;
  p.has_row_scale = a.w.scales ? 1 : 0;
  p.sq_relu_clamp = a.sq_relu_clamp;
  fill_segs(a.w, p.seg_end, p.seg_sc);
  if (a.glu) fill_segs(a.w_up, p.seg_up_end, p.seg_up_sc);

  const void* dummy = a.y;
  mtl::BufferArg bufs[7] = {
      {0, a.w.data},
      {1, a.glu ? a.w_up.data : a.w.data},
      {2, a.w.scales ? a.w.scales : dummy},
      {3, (a.glu && a.w_up.scales) ? a.w_up.scales : dummy},
      {4, a.x},
      {5, a.y},
      {6, a.residual ? a.residual : dummy},
  };
  mtl::BytesArg bytes[1] = {{7, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kLinearMsl;
  const bool use_sqrelu = (a.sq_relu_clamp > 0.0f);
  const uint32_t g128_x = backend::div_up<uint32_t>(static_cast<uint32_t>(a.w.n), 128);
  const uint32_t g64_x = backend::div_up<uint32_t>(static_cast<uint32_t>(a.w.n), 64);
  const uint32_t g64_y = backend::div_up<uint32_t>(static_cast<uint32_t>(a.tokens), 64);
  if (!a.glu && a.tokens >= 128 && a.w.n >= 128 && (a.w.k % 32) == 0 && (a.ldx & 7) == 0 && (g128_x * g64_y) >= 64u) {
    d.kernel_name = use_sqrelu ? "fp8_gemm_sg64x128_sqrelu_k" : "fp8_gemm_sg64x128_lin_k";
    d.grid[0] = g128_x;
    d.grid[1] = g64_y;
    d.tg[0] = 256;
  } else if (!a.glu && a.tokens >= 64 && (a.w.k % 32) == 0 && (a.ldx & 7) == 0 && (g64_x * g64_y) >= 64u) {
    d.kernel_name = use_sqrelu ? "fp8_gemm_sg64_sqrelu_k" : "fp8_gemm_sg64_lin_k";
    d.grid[0] = g64_x;
    d.grid[1] = g64_y;
    d.tg[0] = 128;
  } else if (!a.glu && a.tokens >= 16 && a.w.n <= 512 && (a.w.k % 32) == 0 && (a.ldx & 7) == 0) {
    d.kernel_name = "fp8_gemm_sg16x32_lin_k";
    d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.w.n), 32);
    d.grid[1] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.tokens), 16);
    d.tg[0] = 128;
  } else if (a.tokens >= 16 && (a.w.k % 32) == 0 && (a.ldx & 7) == 0) {
    d.kernel_name = a.glu ? "fp8_gemm_sg_glu_k" : "fp8_gemm_sg_lin_k";
    d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.w.n), 64);
    d.grid[1] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.tokens), 32);
    d.tg[0] = 128;
  } else if (a.glu && a.w.n <= 512 && a.w.k >= 2048 && (a.w.k & 15) == 0 && (a.ldx & 15) == 0) {
    const bool use_fixed = ((p.tokens == 1 && p.ldx == 2048 && p.ldy == 512) ||
                            (p.tokens == 3 && p.ldx >= 2048 && p.ldy >= 512)) &&
                           p.n == 512 && p.k == 2048 && a.w_up.n == 512 && a.w_up.k == 2048 &&
                           a.w.scales && a.w_up.scales && !a.residual && a.y_type == kernels::dense::DType::kBF16;
    d.kernel_name = use_fixed ? (p.tokens == 1 ? "fp8_glu_fixed_t1_k" : "fp8_glu_fixed_t3_k") : "fp8_1r_glu_k";
    d.grid[0] = static_cast<uint32_t>(a.w.n);
    d.grid[1] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.tokens), 4);
    d.tg[0] = use_fixed ? 128 : 256;
  } else if (a.glu && (a.w.k & 15) == 0 && (a.ldx & 15) == 0) {
    d.kernel_name = (a.tokens == 1) ? "fp8_glu_t1_k" : ((a.tokens == 2) ? "fp8_glu_t2_k" : ((a.tokens == 8) ? "fp8_glu_t8_k" : "fp8_glu_tn_k"));
    d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.w.n), 8);
    d.grid[1] = (a.tokens <= 2 || a.tokens == 8) ? 1u : backend::div_up<uint32_t>(static_cast<uint32_t>(a.tokens), 4);
    d.tg[0] = 128;
  } else if (!a.glu && a.tokens == 1 && a.w.k == 3072 && a.w.n >= 256 &&
             a.ldx >= a.w.k && !(a.ldx & 15) && a.ldy >= a.w.n &&
             a.w.scales && !a.residual && a.y_type == kernels::dense::DType::kBF16 &&
             ((a.w.n >= 1024 && !(a.w.n & 7)) || (a.w.n < 1024 && !(a.w.n & 3)))) {
    const bool use_2r = a.w.n >= 1024;
    d.kernel_name = use_2r ? "fp8_k3072_2r_t1_k" : "fp8_k3072_1r_t1_k";
    d.grid[0] = static_cast<uint32_t>(a.w.n / (use_2r ? 8 : 4));
    d.grid[1] = 1;
    d.tg[0] = 128;
  } else if (!a.glu && a.tokens == 4 && a.w.k == 3072 && a.w.n >= 1024 && !(a.w.n & 7) &&
             a.ldx >= a.w.k && !(a.ldx & 15) && a.ldy >= a.w.n &&
             a.w.scales && !a.residual && a.y_type == kernels::dense::DType::kBF16) {
    d.kernel_name = "fp8_k3072_2r_t4_k";
    d.grid[0] = static_cast<uint32_t>(a.w.n / 8);
    d.grid[1] = 1;
    d.tg[0] = 128;
  } else if (!a.glu && a.tokens >= 5 && a.tokens <= 8 && a.w.n >= 512 && (a.w.k % 32) == 0 && (a.ldx & 7) == 0) {
    d.kernel_name = "fp8_gemm8x16_ks4_lin_k";
    d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.w.n), 16);
    d.grid[1] = 1;
    d.tg[0] = 128;
  } else if (!a.glu && a.w.n <= 1024 && a.w.k >= 2048 && (a.w.k & 15) == 0 && (a.ldx & 15) == 0) {
    const bool hc_down = p.n == 260 && p.k == 8192 && p.ldx == 8192 && p.ldy == 320 &&
                         p.has_row_scale && !p.has_res && !p.y_f32 && a.sq_relu_clamp == 0.0f;
    const bool use_t3 = hc_down && p.tokens == 3;
    const bool use_1r_t8 = !hc_down && a.tokens >= 5 && a.tokens <= 8;
    if (hc_down && p.tokens == 1) {
      d.kernel_name = "fp8_down_t1_k";
      d.tg[0] = 256;
    } else if (use_t3) {
      d.kernel_name = "fp8_down_t3_k";
      d.tg[0] = 256;
    } else if (use_1r_t8) {
      d.kernel_name = "fp8_1r_128_t8_k";
      d.tg[0] = 128;
    } else if (a.w.k < 4096) {
      d.kernel_name = (a.tokens == 1) ? "fp8_1r_128_t1_k" : "fp8_1r_128_k";
      d.tg[0] = 128;
    } else {
      d.kernel_name = "fp8_1r_k";
      d.tg[0] = 256;
    }
    d.grid[0] = static_cast<uint32_t>(use_t3 ? a.w.n / 2 : a.w.n);
    d.grid[1] = use_1r_t8 ? 1u : backend::div_up<uint32_t>(static_cast<uint32_t>(a.tokens), 4);
  } else if (!a.glu && a.tokens <= 4 && (a.w.k <= 256 || (a.w.k <= 1024 && (a.w.k & 511) != 0)) &&
             a.w.n > 512 && (a.w.k & 15) == 0 && (a.ldx & 15) == 0) {
    static constexpr const char* kFp8_sub16[4] = {"fp8_sub16_t1_k", "fp8_sub16_t2_k", "fp8_sub16_t3_k", "fp8_sub16_t4_k"};
    d.kernel_name = kFp8_sub16[a.tokens - 1];
    d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.w.n), 16);
    d.grid[1] = 1;
    d.tg[0] = 128;
  } else if (!a.glu && a.tokens >= 5 && a.tokens <= 8 && (a.w.k % 32) == 0 && (a.ldx & 7) == 0) {
    d.kernel_name = "fp8_gemm8x16_ks4_lin_k";
    d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.w.n), 16);
    d.grid[1] = 1;
    d.tg[0] = 128;
  } else if (!a.glu && a.tokens >= 9 && a.tokens < 16 && (a.w.k % 32) == 0 && (a.ldx & 7) == 0) {
    d.kernel_name = "fp8_gemm_sg16x32_lin_k";
    d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.w.n), 32);
    d.grid[1] = 1;
    d.tg[0] = 128;
  } else if (!a.glu && (a.tokens == 1 || a.tokens == 3) && a.w.k == 2048 &&
             a.w.n >= 32768 && !(a.w.n & 7) && a.ldx >= a.w.k && !(a.ldx & 15) && a.ldy >= a.w.n &&
             a.w.scales && !a.residual && a.y_type == kernels::dense::DType::kF32) {
    d.kernel_name = (a.tokens == 1) ? "fp8_packed_head_t1_k" : "fp8_packed_head_t3_k";
    d.grid[0] = static_cast<uint32_t>(a.w.n / 8);
    d.grid[1] = 1;
    d.tg[0] = 128;
  } else if (!a.glu && a.tokens <= 4 && (a.w.k & 15) == 0 && (a.ldx & 15) == 0 &&
             (a.tokens >= 3 || a.w.n <= 8192 || (a.tokens == 1 && (a.w.k == 2048 || a.w.k == 3072)))) {
    static constexpr const char* kFp8_2r[4] = {"fp8_2r_t1_k", "fp8_2r_t2_k", "fp8_2r_t3_k", "fp8_2r_t4_k"};
    d.kernel_name = kFp8_2r[a.tokens - 1];
    uint32_t rows_per_group = 8;
    if (a.ldx >= a.w.k && a.ldy >= a.w.n && !(a.w.n & 7) && a.w.scales && !a.residual &&
        a.y_type == kernels::dense::DType::kBF16) {
      if (a.tokens == 3 && a.w.k == 2048) {
        if (a.w.n == 12288 || a.w.n == 9216) {
          d.kernel_name = "fp8_packed_3r_t3_k";
          rows_per_group = 12;
        } else {
          d.kernel_name = "fp8_packed_t3_k";
        }
      }
      if ((a.tokens == 1 || a.tokens == 3) && a.w.n == 2048) {
        if (a.w.k == 4096)
          d.kernel_name = (a.tokens == 1) ? "fp8_packed_out_4096_t1_k" : "fp8_packed_out_4096_t3_k";
        if (a.w.k == 512)
          d.kernel_name = (a.tokens == 1) ? "fp8_packed_out_512_t1_k" : "fp8_packed_out_512_t3_k";
      }
    }
    d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.w.n), rows_per_group);
    d.grid[1] = 1;
    d.tg[0] = 128;
  } else if (!a.glu && (a.w.k & 15) == 0 && (a.ldx & 15) == 0) {
    d.kernel_name = (a.tokens == 1) ? "fp8_4r_t1_k" : ((a.tokens == 2) ? "fp8_4r_t2_k" : "fp8_4r_tn_k");
    d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.w.n), 16);
    d.grid[1] = (a.tokens <= 2) ? 1u : backend::div_up<uint32_t>(static_cast<uint32_t>(a.tokens), 4);
    d.tg[0] = 128;
  } else {
    d.kernel_name = "fp8_k";
    d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.w.n), 8);
    d.grid[1] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.tokens), 4);
    d.tg[0] = 256;
  }
  d.bufs = bufs;
  d.num_bufs = 7;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status run_bf16(backend::Stream& s, const uint16_t* w, const uint16_t* w_up, int n, int k, const uint16_t* x, int ldx,
                int tokens, void* y, kernels::dense::DType y_type, int ldy, const void* res, int ld_res, bool glu) {
  if (tokens <= 0 || !w || !x || !y) return invalid_argument("metal bf16: bad args");
  struct {
    int32_t n, k, ldx, ldy, ld_res, tokens, y_f32, has_res, glu;
  } p{n, k, ldx, ldy, ld_res, tokens, y_type == kernels::dense::DType::kF32 ? 1 : 0, res ? 1 : 0, glu ? 1 : 0};
  const void* dummy = y;
  mtl::BufferArg bufs[5] = {
      {0, w},
      {1, glu ? static_cast<const void*>(w_up) : static_cast<const void*>(w)},
      {2, x},
      {3, y},
      {4, res ? res : dummy},
  };
  mtl::BytesArg bytes[1] = {{5, &p, sizeof(p)}};
  const bool use_sg = (tokens >= 16 && (k % 32 == 0) && (ldx & 7) == 0);
  const uint32_t bg64_x = backend::div_up<uint32_t>(static_cast<uint32_t>(n), 64);
  const uint32_t bg64_y = backend::div_up<uint32_t>(static_cast<uint32_t>(tokens), 64);
  const uint32_t bg32_y = backend::div_up<uint32_t>(static_cast<uint32_t>(tokens), 32);
  const uint32_t bg16_x = backend::div_up<uint32_t>(static_cast<uint32_t>(n), 32);
  const uint32_t bg16_y = backend::div_up<uint32_t>(static_cast<uint32_t>(tokens), 16);
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kLinearMsl;
  if (use_sg && !glu && tokens >= 64 && (bg64_x * bg64_y) >= 64u) {
    d.kernel_name = "bf16_gemm_sg64_lin_k";
    d.grid[0] = bg64_x;
    d.grid[1] = bg64_y;
    d.tg[0] = 128;
  } else if (use_sg && !glu && k >= 128 && ((bg16_x * bg16_y) <= 48u || n <= 32)) {
    d.kernel_name = "bf16_gemm8x16_ks4_lin_k";
    d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(n), 16);
    d.grid[1] = backend::div_up<uint32_t>(static_cast<uint32_t>(tokens), 8);
    d.tg[0] = 128;
  } else if (use_sg && !glu && (n <= 512 || (bg64_x * bg32_y) < 64u)) {
    d.kernel_name = "bf16_gemm_sg16x32_lin_k";
    d.grid[0] = bg16_x;
    d.grid[1] = bg16_y;
    d.tg[0] = 128;
  } else if (use_sg) {
    d.kernel_name = glu ? "bf16_gemm_sg_glu_k" : "bf16_gemm_sg_lin_k";
    d.grid[0] = bg64_x;
    d.grid[1] = bg32_y;
    d.tg[0] = 128;
  } else if (!glu && tokens == 8 && n <= 1024 && k >= 512 && (k & 7) == 0 && (ldx & 7) == 0) {
    const bool small_n = (n <= 128);
    d.kernel_name = small_n ? "bf16_1r_256_t8_k" : "bf16_1r_64_t8_k";
    d.grid[0] = static_cast<uint32_t>(n);
    d.grid[1] = 1;
    d.tg[0] = small_n ? 256 : 64;
  } else if (!glu && tokens >= 5 && tokens <= 8 && n <= 1024 && k >= 512 && (k & 7) == 0 && (ldx & 7) == 0) {
    d.kernel_name = "bf16_1r_128_t8_k";
    d.grid[0] = static_cast<uint32_t>(n);
    d.grid[1] = 1;
    d.tg[0] = 128;
  } else if (!glu && tokens >= 1 && tokens <= 4 && n <= 1024 && k >= 512 && (k & 7) == 0 && (ldx & 7) == 0) {
    static constexpr const char* kSmallN[4] = {
        "bf16_1r_256_t1_k", "bf16_1r_256_t2_k", "bf16_1r_256_t3_k", "bf16_1r_256_t4_k"};
    static constexpr const char* kMedN[4] = {
        "bf16_1r_128_t1_k", "bf16_1r_128_t2_k", "bf16_1r_128_t3_k", "bf16_1r_128_t4_k"};
    const bool small_n = (n <= 128);
    d.kernel_name = small_n ? kSmallN[tokens - 1] : kMedN[tokens - 1];
    d.grid[0] = static_cast<uint32_t>(n);
    d.grid[1] = 1;
    d.tg[0] = small_n ? 256 : 128;
  } else if (!glu && tokens == 1 && (k & 7) == 0 && (ldx & 7) == 0) {
    d.kernel_name = "bf16_4r_k";
    d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(n), 16);
    d.grid[1] = 1;
    d.tg[0] = 128;
  } else if (!glu && ((tokens >= 2 && tokens <= 4) || tokens == 8) && (k & 7) == 0 && (ldx & 7) == 0) {
    static constexpr const char* kBf16SmNames[3] = {"bf16_2r_t2_k", "bf16_2r_t3_k", "bf16_2r_t4_k"};
    d.kernel_name = (tokens == 8) ? "bf16_2r_t8_k" : kBf16SmNames[tokens - 2];
    d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(n), 8);
    d.grid[1] = 1;
    d.tg[0] = 128;
  } else {
    d.kernel_name = "bf16_k";
    d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(n), 8);
    d.grid[1] = backend::div_up<uint32_t>(static_cast<uint32_t>(tokens), 4);
    d.tg[0] = 256;
  }
  d.bufs = bufs;
  d.num_bufs = 5;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

}  // namespace

bool has_nvfp4_gemv_copy(const Nvfp4Args&) { return false; }
Status nvfp4_gemv_copy(backend::Stream& s, const Nvfp4Args& a) { return run_nvfp4(s, a); }
Status nvfp4_gemv(backend::Stream& s, const Nvfp4Args& a) { return run_nvfp4(s, a); }
Status nvfp4_gemm(backend::Stream& s, const Nvfp4Args& a) { return run_nvfp4(s, a); }
void nvfp4_warm_cublaslt() {}
void nvfp4_prefetch_detile(backend::Stream&, const MatrixDesc&, int) {}
bool nvfp4_rmsnorm_quant(backend::Stream&, const NormArgs&, Status*) { return false; }

Status fp8_shared_gate_router(backend::Stream& s, const Fp8Args& a, const uint16_t* router, uint16_t* logits,
                              int ld_logits) {
  TS_RETURN_IF_ERROR(check_matrix(a.w, "metal shared gate"));
  TS_RETURN_IF_ERROR(check_matrix(a.w_up, "metal shared up"));
  const bool is_fp8 = (a.w.format == MatrixFormat::kFP8 && a.w_up.format == MatrixFormat::kFP8);
  const bool is_q8_split = (a.w.format == MatrixFormat::kQ8_0 && a.w_up.format == MatrixFormat::kQ8_0);
  if (!a.glu || a.tokens != 3 || (!is_fp8 && !is_q8_split) ||
      a.w.n != 512 || a.w.k != 2048 || a.w_up.n != 512 || a.w_up.k != 2048 || !a.w.scales || !a.w_up.scales ||
      !a.x || !a.y || !router || !logits || a.ldx < 2048 || (a.ldx & 15) || a.ldy < 512 || ld_logits < 257 ||
      a.y_type != kernels::dense::DType::kBF16 || a.residual ||
      ((reinterpret_cast<uintptr_t>(a.x) | reinterpret_cast<uintptr_t>(a.w.data) |
        reinterpret_cast<uintptr_t>(a.w_up.data) | reinterpret_cast<uintptr_t>(router)) & 15u))
    return invalid_argument("metal shared gate/router: incompatible T3 projection");
  struct { int32_t ldx, ldy, ld_logits; } p{a.ldx, a.ldy, ld_logits};
  mtl::BufferArg bufs[8] = {
      {0, a.w.data}, {1, a.w_up.data}, {2, a.w.scales}, {3, a.w_up.scales},
      {4, a.x}, {5, a.y}, {6, router}, {7, logits},
  };
  mtl::BytesArg bytes[1] = {{8, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib; d.msl_source = kLinearMsl;
  d.kernel_name = is_q8_split ? "q8_0_shared_gate_router_t3_k" : "fp8_shared_gate_router_t3_k";
  d.grid[0] = 512 + 257; d.tg[0] = 128;
  d.bufs = bufs; d.num_bufs = 8; d.bytes = bytes; d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

namespace {

constexpr int kColmajorMaxKSplits = 64;
constexpr const char* kColmajorPartTag = "fp8_colmajor_sparse_part";

int colmajor_k_splits_for_n(int n) {
  const int n_tiles = std::max(1, n / 512);
  const int want = backend::div_up(192, n_tiles);
  return std::max(1, std::min(want, kColmajorMaxKSplits));
}

}  // namespace

Status fp8_colmajor_sparse_prealloc(backend::Stream& s, int max_tokens, int n) {
  if (max_tokens < 1 || n <= 0 || (n % 512) != 0) return Status::ok();
  const int toks = std::min(max_tokens, 4);
  const int k_splits = colmajor_k_splits_for_n(n);
  const size_t part_bytes = static_cast<size_t>(k_splits) * static_cast<size_t>(toks) *
                            static_cast<size_t>(n) * sizeof(float);
  void* part = mtl::scratch_buffer(s, kColmajorPartTag, part_bytes);
  if (!part) {
    return resource_exhausted("metal fp8 colmajor sparse: failed to allocate scratch (%zu bytes)", part_bytes);
  }
  return Status::ok();
}

Status try_fp8_colmajor_sparse_gemv(backend::Stream& s, const uint16_t* x, int ldx, const uint8_t* w_col,
                                    const float* row_scales, uint16_t* y, int ldy, int tokens, int n, int k,
                                    bool& launched) {
  launched = false;
  if (!x || !w_col || !row_scales || !y || tokens < 1 || tokens > 4 || n <= 0 || k <= 0 ||
      (n % 512) != 0 || (k % 128) != 0 || ldx < k || ldy < n ||
      (reinterpret_cast<uintptr_t>(w_col) & 3u) != 0u) {
    return Status::ok();
  }
  const int n_tiles = n / 512;
  const int k_chunks = k / 128;
  const int k_splits = std::max(1, std::min(colmajor_k_splits_for_n(n), k_chunks));
  void* part = nullptr;
  if (k_splits > 1) {
    const size_t part_bytes = static_cast<size_t>(k_splits) * static_cast<size_t>(tokens) *
                              static_cast<size_t>(n) * sizeof(float);
    part = mtl::scratch_buffer(s, kColmajorPartTag, part_bytes);
    if (!part) return Status::ok();
  } else {
    part = y;
  }

  struct alignas(16) ColmajorSparseParams {
    int32_t n, k, ldx, ldy, tokens, k_splits, pad0, pad1;
  } p{n, k, ldx, ldy, tokens, k_splits, 0, 0};

  static constexpr const char* kNames[4] = {
      "fp8_colmajor_sparse_t1_k",
      "fp8_colmajor_sparse_t2_k",
      "fp8_colmajor_sparse_t3_k",
      "fp8_colmajor_sparse_t4_k",
  };
  mtl::BufferArg bufs[5] = {
      {0, x},
      {1, w_col},
      {2, row_scales},
      {3, y},
      {4, part},
  };
  mtl::BytesArg bytes[1] = {{5, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kLinearMsl;
  d.kernel_name = kNames[tokens - 1];
  d.grid[0] = static_cast<uint32_t>(n_tiles);
  d.grid[1] = static_cast<uint32_t>(k_splits);
  d.tg[0] = 128;
  d.bufs = bufs;
  d.num_bufs = 5;
  d.bytes = bytes;
  d.num_bytes = 1;
  Status st = mtl::dispatch(s, d);
  if (!st.is_ok()) return st;
  if (k_splits > 1) {
    mtl::BufferArg rbufs[3] = {
        {0, part},
        {1, row_scales},
        {2, y},
    };
    mtl::BytesArg rbytes[1] = {{3, &p, sizeof(p)}};
    mtl::Dispatch rd;
    rd.library_name = kLib;
    rd.msl_source = kLinearMsl;
    rd.kernel_name = "fp8_colmajor_sparse_reduce_k";
    rd.grid[0] = static_cast<uint32_t>(n_tiles);
    rd.tg[0] = 128;
    rd.bufs = rbufs;
    rd.num_bufs = 3;
    rd.bytes = rbytes;
    rd.num_bytes = 1;
    st = mtl::dispatch(s, rd);
    if (!st.is_ok()) return st;
  }
  launched = true;
  return Status::ok();
}

Status try_fp8_bf16_paired_gemv(backend::Stream& s, const Fp8Args& a, const MatrixDesc& bf16, uint16_t* y_bf16,
                                int ld_bf16, bool& launched) {
  launched = false;
  const bool is_fp8 = (a.w.format == MatrixFormat::kFP8);
  const bool is_q8_split = (a.w.format == MatrixFormat::kQ8_0 && a.w.scales != nullptr);
  if (a.tokens < 1 || a.tokens > 8 || a.glu || a.residual || a.sq_relu_clamp != 0.0f ||
      (!is_fp8 && !is_q8_split) || bf16.format != MatrixFormat::kBF16 ||
      a.w.n <= 0 || bf16.n <= 0 || a.w.k <= 0 || a.w.k != bf16.k || (a.w.k % 64) != 0 ||
      (bf16.ld != 0 && bf16.ld != bf16.k) ||
      !a.x || !a.y || !a.w.data || !bf16.data || !y_bf16 ||
      a.ldx < a.w.k || (a.ldx & 15) != 0 || a.ldy < a.w.n || ld_bf16 < bf16.n ||
      (a.y_type != kernels::dense::DType::kBF16 && a.y_type != kernels::dense::DType::kF32) ||
      ((reinterpret_cast<uintptr_t>(a.x) | reinterpret_cast<uintptr_t>(a.w.data) |
        reinterpret_cast<uintptr_t>(bf16.data)) & 15u) != 0u) {
    return Status::ok();
  }
  const int bf16_rpg = (bf16.n <= 1024) ? 1 : 4;
  const int fp8_rpg = is_q8_split ? ((a.w.n <= 1024) ? 1 : 4)
                                  : ((a.tokens >= 4) ? 16 : ((a.w.n <= 1024) ? 1 : 4));
  const int bf16_tgs = backend::div_up(bf16.n, bf16_rpg);
  const int fp8_tgs = backend::div_up(a.w.n, fp8_rpg);

  struct alignas(16) PairedParams {
    int32_t fp8_n, bf16_n, k, ldx, ldy_fp8, ldy_bf16, tokens, y_f32;
    int32_t has_row_scale, bf16_rpg, fp8_rpg, bf16_tgs;
    int32_t seg_end[4];
    float seg_sc[4];
  } p{};
  p.fp8_n = a.w.n;
  p.bf16_n = bf16.n;
  p.k = a.w.k;
  p.ldx = a.ldx;
  p.ldy_fp8 = a.ldy;
  p.ldy_bf16 = ld_bf16;
  p.tokens = a.tokens;
  p.y_f32 = (a.y_type == kernels::dense::DType::kF32) ? 1 : 0;
  p.has_row_scale = a.w.scales ? 1 : 0;
  p.bf16_rpg = bf16_rpg;
  p.fp8_rpg = fp8_rpg;
  p.bf16_tgs = bf16_tgs;
  fill_segs(a.w, p.seg_end, p.seg_sc);

  static constexpr const char* kFp8Names[4] = {
      "fp8_bf16_paired_t1_k",
      "fp8_bf16_paired_t2_k",
      "fp8_bf16_paired_t3_k",
      "fp8_bf16_paired_t4_k",
  };
  static constexpr const char* kQ8Names[4] = {
      "q8_0_bf16_paired_t1_k",
      "q8_0_bf16_paired_t2_k",
      "q8_0_bf16_paired_t3_k",
      "q8_0_bf16_paired_t4_k",
  };
  const void* dummy = a.y;
  mtl::BufferArg bufs[6] = {
      {0, a.w.data},
      {1, a.w.scales ? a.w.scales : dummy},
      {2, bf16.data},
      {3, a.x},
      {4, a.y},
      {5, y_bf16},
  };
  mtl::BytesArg bytes[1] = {{6, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kLinearMsl;
  if (is_q8_split) {
    d.kernel_name = (a.tokens <= 4) ? kQ8Names[a.tokens - 1] : "q8_0_bf16_paired_t8_k";
  } else {
    d.kernel_name = (a.tokens <= 3) ? kFp8Names[a.tokens - 1] : "fp8_bf16_paired_t8_k";
  }
  d.grid[0] = static_cast<uint32_t>(bf16_tgs + fp8_tgs);
  d.grid[1] = 1;
  d.tg[0] = 128;
  d.bufs = bufs;
  d.num_bufs = 6;
  d.bytes = bytes;
  d.num_bytes = 1;
  Status st = mtl::dispatch(s, d);
  if (st.is_ok()) launched = true;
  return st;
}

Status try_nvfp4_bf16_paired_gemv(backend::Stream& s, const Nvfp4Args& a, const MatrixDesc& bf16, uint16_t* y_bf16,
                                  int ld_bf16, bool& launched) {
  launched = false;
  if (a.tokens < 1 || a.tokens > 8 || a.glu || a.residual || a.sq_relu_clamp != 0.0f ||
      a.x_seg[0] || a.x_seg[1] ||
      a.w.format != MatrixFormat::kNVFP4 || bf16.format != MatrixFormat::kBF16 ||
      a.w.n <= 0 || (a.w.n % 16) != 0 || bf16.n <= 0 || a.w.k <= 0 || a.w.k != bf16.k || (a.w.k % 64) != 0 ||
      (bf16.ld != 0 && bf16.ld != bf16.k) ||
      !a.x || !a.y || !a.w.data || !a.w.scales || !bf16.data || !y_bf16 ||
      a.ldx < a.w.k || (a.ldx & 15) != 0 || a.ldy < a.w.n || ld_bf16 < bf16.n ||
      (a.y_type != kernels::dense::DType::kBF16 && a.y_type != kernels::dense::DType::kF32) ||
      ((reinterpret_cast<uintptr_t>(a.x) | reinterpret_cast<uintptr_t>(a.w.data) |
        reinterpret_cast<uintptr_t>(bf16.data)) & 15u) != 0u) {
    return Status::ok();
  }
  const int bf16_rpg = (bf16.n <= 1024) ? 1 : ((a.tokens <= 4) ? 8 : 4);
  const int bf16_tgs = backend::div_up(bf16.n, bf16_rpg);
  const int nvfp4_tgs = a.w.n / 16;

  struct alignas(16) PairedParams {
    int32_t nvfp4_n, bf16_n, k, ldx, ldy_nvfp4, ldy_bf16, tokens, y_f32;
    int32_t bf16_rpg, bf16_tgs, pad0, pad1;
    int32_t seg_end[4];
    float seg_sc[4];
  } p{};
  p.nvfp4_n = a.w.n;
  p.bf16_n = bf16.n;
  p.k = a.w.k;
  p.ldx = a.ldx;
  p.ldy_nvfp4 = a.ldy;
  p.ldy_bf16 = ld_bf16;
  p.tokens = a.tokens;
  p.y_f32 = (a.y_type == kernels::dense::DType::kF32) ? 1 : 0;
  p.bf16_rpg = bf16_rpg;
  p.bf16_tgs = bf16_tgs;
  fill_segs(a.w, p.seg_end, p.seg_sc);

  static constexpr const char* kNames[4] = {
      "nvfp4_bf16_paired_t1_k",
      "nvfp4_bf16_paired_t2_k",
      "nvfp4_bf16_paired_t3_k",
      "nvfp4_bf16_paired_t4_k",
  };
  mtl::BufferArg bufs[6] = {
      {0, a.w.data},
      {1, a.w.scales},
      {2, bf16.data},
      {3, a.x},
      {4, a.y},
      {5, y_bf16},
  };
  mtl::BytesArg bytes[1] = {{6, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kLinearMsl;
  d.kernel_name = (a.tokens <= 4) ? kNames[a.tokens - 1] : "nvfp4_bf16_paired_t8_k";
  d.grid[0] = static_cast<uint32_t>(bf16_tgs + nvfp4_tgs);
  d.grid[1] = 1;
  d.tg[0] = (a.tokens <= 4) ? 256 : 128;
  d.bufs = bufs;
  d.num_bufs = 6;
  d.bytes = bytes;
  d.num_bytes = 1;
  Status st = mtl::dispatch(s, d);
  if (st.is_ok()) launched = true;
  return st;
}

Status fp8_gemv(backend::Stream& s, const Fp8Args& a) { return run_fp8(s, a); }
Status fp8_gemm(backend::Stream& s, const Fp8Args& a) { return run_fp8(s, a); }

Status gemm_bf16(backend::Stream& s, const GemmBf16Args& a) {
  return run_bf16(s, a.w, a.w_up, a.n, a.k, a.x, a.ldx, a.m, a.y, a.y_type, a.ldy, a.residual, a.ld_residual,
                  a.w_up != nullptr);
}

Status decode(backend::Stream& s, const kernels::dense::GemvArgs& a) {
  const bool glu = a.ep.glu == kernels::dense::GluKind::kSilu;
  return run_bf16(s, static_cast<const uint16_t*>(a.w.data),
                  static_cast<const uint16_t*>(a.w_up.data), a.w.n, a.w.k,
                  static_cast<const uint16_t*>(a.x), a.ldx, a.batch, a.y, a.y_type, a.ldy,
                  a.ep.residual, a.ep.ld_aux, glu);
}

}  // namespace blocks
}  // namespace ts
