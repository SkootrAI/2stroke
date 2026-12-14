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

inline float bf16_to_f32(uint16_t u) {
  return as_type<float>(uint32_t(u) << 16);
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

// Register bit-shift E4M3FN -> half4 (scaled by 2^-8; multiply epilogue by 256.0f).
// Zero threadgroup memory, zero barrier, zero bank conflicts.
inline half4 e4m3x4_to_h4_raw(uint32_t w) {
  const ushort4 u = ushort4(as_type<uchar4>(w));
  return as_type<half4>(ushort4(((u & 0x7fu) << 7) | ((u & 0x80u) << 8)));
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
    if (p.y_f32) {
      reinterpret_cast<device float*>(y)[yoff] = v;
    } else {
      reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(v);
    }
  }
}

// ---- Specialized 1-token NVFP4 T16 GEMV (4 warps = 4 bands = 64 rows/TG, 1 KB lut_s, ZERO part[] SRAM, ZERO reduction barrier) ----
// For GLU, each warp computes BOTH gate and up for the same band, reusing BF16->half4 x conversion 2x with zero barriers!
template <bool kGlu>
inline void nvfp4_1tok_impl(device const uint8_t* codes,
                            device const uint8_t* scales,
                            device const uint8_t* codes_up,
                            device const uint8_t* scales_up,
                            device const uint16_t* x,
                            device uint8_t* y,
                            device const uint8_t* residual,
                            constant Nvfp4Params& p,
                            uint tid,
                            uint bid,
                            threadgroup half2* lut_s) {
  lut_s[tid] = half2(half(kE2M1[tid & 15u]), half(kE2M1[(tid >> 4) & 15u]));
  lut_s[tid + 128u] = half2(half(kE2M1[(tid + 128u) & 15u]), half(kE2M1[((tid + 128u) >> 4) & 15u]));
  threadgroup_barrier(mem_flags::mem_threadgroup);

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
    const half4 h0(half(as_type<float>(x0.x << 16)), half(as_type<float>(x0.x & 0xffff0000u)),
                   half(as_type<float>(x0.y << 16)), half(as_type<float>(x0.y & 0xffff0000u)));
    const half4 h1(half(as_type<float>(x0.z << 16)), half(as_type<float>(x0.z & 0xffff0000u)),
                   half(as_type<float>(x0.w << 16)), half(as_type<float>(x0.w & 0xffff0000u)));
    const half4 h2(half(as_type<float>(x1.x << 16)), half(as_type<float>(x1.x & 0xffff0000u)),
                   half(as_type<float>(x1.y << 16)), half(as_type<float>(x1.y & 0xffff0000u)));
    const half4 h3(half(as_type<float>(x1.z << 16)), half(as_type<float>(x1.z & 0xffff0000u)),
                   half(as_type<float>(x1.w << 16)), half(as_type<float>(x1.w & 0xffff0000u)));
    const half4 h4(half(as_type<float>(x2.x << 16)), half(as_type<float>(x2.x & 0xffff0000u)),
                   half(as_type<float>(x2.y << 16)), half(as_type<float>(x2.y & 0xffff0000u)));
    const half4 h5(half(as_type<float>(x2.z << 16)), half(as_type<float>(x2.z & 0xffff0000u)),
                   half(as_type<float>(x2.w << 16)), half(as_type<float>(x2.w & 0xffff0000u)));
    const half4 h6(half(as_type<float>(x3.x << 16)), half(as_type<float>(x3.x & 0xffff0000u)),
                   half(as_type<float>(x3.y << 16)), half(as_type<float>(x3.y & 0xffff0000u)));
    const half4 h7(half(as_type<float>(x3.z << 16)), half(as_type<float>(x3.z & 0xffff0000u)),
                   half(as_type<float>(x3.w << 16)), half(as_type<float>(x3.w & 0xffff0000u)));

    {
      const uint4 q = *reinterpret_cast<device const uint4*>(cband + size_t(it) * 512u);
      const uint32_t sw = (*reinterpret_cast<device const uint32_t*>(sband + size_t(it) * 64u)) >> (16 * h);
      const float s0 = e4m3_to_f32(sw & 0xffu);
      const float s1 = e4m3_to_f32((sw >> 8) & 0xffu);
      const float p0 = (float(dot(half4(lut_s[q.x & 255u], lut_s[(q.x >> 8) & 255u]), h0)) +
                        float(dot(half4(lut_s[(q.x >> 16) & 255u], lut_s[(q.x >> 24) & 255u]), h1))) +
                       (float(dot(half4(lut_s[q.y & 255u], lut_s[(q.y >> 8) & 255u]), h2)) +
                        float(dot(half4(lut_s[(q.y >> 16) & 255u], lut_s[(q.y >> 24) & 255u]), h3)));
      const float p1 = (float(dot(half4(lut_s[q.z & 255u], lut_s[(q.z >> 8) & 255u]), h4)) +
                        float(dot(half4(lut_s[(q.z >> 16) & 255u], lut_s[(q.z >> 24) & 255u]), h5))) +
                       (float(dot(half4(lut_s[q.w & 255u], lut_s[(q.w >> 8) & 255u]), h6)) +
                        float(dot(half4(lut_s[(q.w >> 16) & 255u], lut_s[(q.w >> 24) & 255u]), h7)));
      acc = fma(s0, p0, fma(s1, p1, acc));
    }
    if (kGlu) {
      const uint4 q = *reinterpret_cast<device const uint4*>(cuband + size_t(it) * 512u);
      const uint32_t sw = (*reinterpret_cast<device const uint32_t*>(suband + size_t(it) * 64u)) >> (16 * h);
      const float s0 = e4m3_to_f32(sw & 0xffu);
      const float s1 = e4m3_to_f32((sw >> 8) & 0xffu);
      const float p0 = (float(dot(half4(lut_s[q.x & 255u], lut_s[(q.x >> 8) & 255u]), h0)) +
                        float(dot(half4(lut_s[(q.x >> 16) & 255u], lut_s[(q.x >> 24) & 255u]), h1))) +
                       (float(dot(half4(lut_s[q.y & 255u], lut_s[(q.y >> 8) & 255u]), h2)) +
                        float(dot(half4(lut_s[(q.y >> 16) & 255u], lut_s[(q.y >> 24) & 255u]), h3)));
      const float p1 = (float(dot(half4(lut_s[q.z & 255u], lut_s[(q.z >> 8) & 255u]), h4)) +
                        float(dot(half4(lut_s[(q.z >> 16) & 255u], lut_s[(q.z >> 24) & 255u]), h5))) +
                       (float(dot(half4(lut_s[q.w & 255u], lut_s[(q.w >> 8) & 255u]), h6)) +
                        float(dot(half4(lut_s[(q.w >> 16) & 255u], lut_s[(q.w >> 24) & 255u]), h7)));
      accu = fma(s0, p0, fma(s1, p1, accu));
    }
  }

  acc += simd_shuffle_xor(acc, 16);
  if (kGlu) accu += simd_shuffle_xor(accu, 16);
  if (h != 0 || row >= p.n) return;

  float v = acc * seg_scale(row, p.seg_end, p.seg_sc);
  if (kGlu) {
    const float u = accu * seg_scale(row, p.seg_up_end, p.seg_up_sc);
    v = (v / (1.0f + exp(-v))) * u;
  }
  if (p.has_res) {
    v += p.y_f32 ? reinterpret_cast<device const float*>(residual)[row]
                 : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[row]);
  }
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
  threadgroup half2 lut_s[256];
  nvfp4_1tok_impl<false>(codes, scales, codes_up, scales_up, x, y, residual, p, tid, bid, lut_s);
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
  threadgroup half2 lut_s[256];
  nvfp4_1tok_impl<true>(codes, scales, codes_up, scales_up, x, y, residual, p, tid, bid, lut_s);
}

// Specialized 1-token K-split NVFP4 T16 GEMV (1 band/TG, 8 warps = 8 K-slices, 1 KB lut_s + 512/1024 B part).
// Used for N <= 8192 to saturate all 64 cores on M1 Ultra.
template <bool kGlu>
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
                               threadgroup half2* lut_s,
                               threadgroup float (*part)[16],
                               threadgroup float (*partu)[16]) {
  lut_s[tid] = half2(half(kE2M1[tid & 15u]), half(kE2M1[(tid >> 4) & 15u]));
  threadgroup_barrier(mem_flags::mem_threadgroup);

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
    const half4 h0(half(as_type<float>(x0.x << 16)), half(as_type<float>(x0.x & 0xffff0000u)),
                   half(as_type<float>(x0.y << 16)), half(as_type<float>(x0.y & 0xffff0000u)));
    const half4 h1(half(as_type<float>(x0.z << 16)), half(as_type<float>(x0.z & 0xffff0000u)),
                   half(as_type<float>(x0.w << 16)), half(as_type<float>(x0.w & 0xffff0000u)));
    const half4 h2(half(as_type<float>(x1.x << 16)), half(as_type<float>(x1.x & 0xffff0000u)),
                   half(as_type<float>(x1.y << 16)), half(as_type<float>(x1.y & 0xffff0000u)));
    const half4 h3(half(as_type<float>(x1.z << 16)), half(as_type<float>(x1.z & 0xffff0000u)),
                   half(as_type<float>(x1.w << 16)), half(as_type<float>(x1.w & 0xffff0000u)));
    const half4 h4(half(as_type<float>(x2.x << 16)), half(as_type<float>(x2.x & 0xffff0000u)),
                   half(as_type<float>(x2.y << 16)), half(as_type<float>(x2.y & 0xffff0000u)));
    const half4 h5(half(as_type<float>(x2.z << 16)), half(as_type<float>(x2.z & 0xffff0000u)),
                   half(as_type<float>(x2.w << 16)), half(as_type<float>(x2.w & 0xffff0000u)));
    const half4 h6(half(as_type<float>(x3.x << 16)), half(as_type<float>(x3.x & 0xffff0000u)),
                   half(as_type<float>(x3.y << 16)), half(as_type<float>(x3.y & 0xffff0000u)));
    const half4 h7(half(as_type<float>(x3.z << 16)), half(as_type<float>(x3.z & 0xffff0000u)),
                   half(as_type<float>(x3.w << 16)), half(as_type<float>(x3.w & 0xffff0000u)));
    {
      const uint4 q = *reinterpret_cast<device const uint4*>(cband + size_t(it) * 512u);
      const uint32_t sw = (*reinterpret_cast<device const uint32_t*>(sband + size_t(it) * 64u)) >> (16 * h);
      const float s0 = e4m3_to_f32(sw & 0xffu);
      const float s1 = e4m3_to_f32((sw >> 8) & 0xffu);
      const float p0 = (float(dot(half4(lut_s[q.x & 255u], lut_s[(q.x >> 8) & 255u]), h0)) +
                        float(dot(half4(lut_s[(q.x >> 16) & 255u], lut_s[(q.x >> 24) & 255u]), h1))) +
                       (float(dot(half4(lut_s[q.y & 255u], lut_s[(q.y >> 8) & 255u]), h2)) +
                        float(dot(half4(lut_s[(q.y >> 16) & 255u], lut_s[(q.y >> 24) & 255u]), h3)));
      const float p1 = (float(dot(half4(lut_s[q.z & 255u], lut_s[(q.z >> 8) & 255u]), h4)) +
                        float(dot(half4(lut_s[(q.z >> 16) & 255u], lut_s[(q.z >> 24) & 255u]), h5))) +
                       (float(dot(half4(lut_s[q.w & 255u], lut_s[(q.w >> 8) & 255u]), h6)) +
                        float(dot(half4(lut_s[(q.w >> 16) & 255u], lut_s[(q.w >> 24) & 255u]), h7)));
      acc = fma(s0, p0, fma(s1, p1, acc));
    }
    if (kGlu) {
      const uint4 q = *reinterpret_cast<device const uint4*>(cuband + size_t(it) * 512u);
      const uint32_t sw = (*reinterpret_cast<device const uint32_t*>(suband + size_t(it) * 64u)) >> (16 * h);
      const float s0 = e4m3_to_f32(sw & 0xffu);
      const float s1 = e4m3_to_f32((sw >> 8) & 0xffu);
      const float p0 = (float(dot(half4(lut_s[q.x & 255u], lut_s[(q.x >> 8) & 255u]), h0)) +
                        float(dot(half4(lut_s[(q.x >> 16) & 255u], lut_s[(q.x >> 24) & 255u]), h1))) +
                       (float(dot(half4(lut_s[q.y & 255u], lut_s[(q.y >> 8) & 255u]), h2)) +
                        float(dot(half4(lut_s[(q.y >> 16) & 255u], lut_s[(q.y >> 24) & 255u]), h3)));
      const float p1 = (float(dot(half4(lut_s[q.z & 255u], lut_s[(q.z >> 8) & 255u]), h4)) +
                        float(dot(half4(lut_s[(q.z >> 16) & 255u], lut_s[(q.z >> 24) & 255u]), h5))) +
                       (float(dot(half4(lut_s[q.w & 255u], lut_s[(q.w >> 8) & 255u]), h6)) +
                        float(dot(half4(lut_s[(q.w >> 16) & 255u], lut_s[(q.w >> 24) & 255u]), h7)));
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
             (part[4][r] + part[5][r]) + (part[6][r] + part[7][r])) * seg_scale(row, p.seg_end, p.seg_sc);
  if (kGlu) {
    const float u = ((partu[0][r] + partu[1][r]) + (partu[2][r] + partu[3][r]) +
                     (partu[4][r] + partu[5][r]) + (partu[6][r] + partu[7][r])) * seg_scale(row, p.seg_up_end, p.seg_up_sc);
    v = (v / (1.0f + exp(-v))) * u;
  }
  if (p.has_res) {
    v += p.y_f32 ? reinterpret_cast<device const float*>(residual)[row]
                 : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[row]);
  }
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
  threadgroup half2 lut_s[256];
  threadgroup float part[8][16];
  nvfp4_1tok_ks_impl<false>(codes, scales, codes_up, scales_up, x, y, residual, p, tid, bid, lut_s, part, part);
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
  threadgroup half2 lut_s[256];
  threadgroup float part[8][16];
  threadgroup float partu[8][16];
  nvfp4_1tok_ks_impl<true>(codes, scales, codes_up, scales_up, x, y, residual, p, tid, bid, lut_s, part, partu);
}

// Specialized small-M (tokens = 2, 3, 4) K-split NVFP4 T16 GEMV for speculative verification.
// 1 band/TG (16 rows), 4 warps = 4 K-slices (128 threads), loads each weight word ONCE across all kNb tokens.
template <bool kGlu, int kNb>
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
                             threadgroup half2* lut_s,
                             threadgroup float (*part)[16][kNb],
                             threadgroup float (*partu)[16][kNb]) {
  lut_s[tid] = half2(half(kE2M1[tid & 15u]), half(kE2M1[(tid >> 4) & 15u]));
  lut_s[tid + 128u] = half2(half(kE2M1[(tid + 128u) & 15u]), half(kE2M1[((tid + 128u) >> 4) & 15u]));
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int warp = int(tid >> 5);   // 0..3 K-slice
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

  float acc[kNb];
  float accu[kGlu ? kNb : 1];
  #pragma unroll
  for (int b = 0; b < kNb; ++b) {
    acc[b] = 0.0f;
    if (kGlu) accu[b] = 0.0f;
  }

  for (int it = warp; it < words; it += 4) {
    const uint4 q = *reinterpret_cast<device const uint4*>(cband + size_t(it) * 512u);
    const uint32_t sw = (*reinterpret_cast<device const uint32_t*>(sband + size_t(it) * 64u)) >> (16 * h);
    const float s0 = e4m3_to_f32(sw & 0xffu);
    const float s1 = e4m3_to_f32((sw >> 8) & 0xffu);
    const half4 w0(lut_s[q.x & 255u], lut_s[(q.x >> 8) & 255u]);
    const half4 w1(lut_s[(q.x >> 16) & 255u], lut_s[(q.x >> 24) & 255u]);
    const half4 w2(lut_s[q.y & 255u], lut_s[(q.y >> 8) & 255u]);
    const half4 w3(lut_s[(q.y >> 16) & 255u], lut_s[(q.y >> 24) & 255u]);
    const half4 w4(lut_s[q.z & 255u], lut_s[(q.z >> 8) & 255u]);
    const half4 w5(lut_s[(q.z >> 16) & 255u], lut_s[(q.z >> 24) & 255u]);
    const half4 w6(lut_s[q.w & 255u], lut_s[(q.w >> 8) & 255u]);
    const half4 w7(lut_s[(q.w >> 16) & 255u], lut_s[(q.w >> 24) & 255u]);

    float su0 = 0.0f, su1 = 0.0f;
    half4 wu0, wu1, wu2, wu3, wu4, wu5, wu6, wu7;
    if (kGlu) {
      const uint4 qu = *reinterpret_cast<device const uint4*>(cuband + size_t(it) * 512u);
      const uint32_t swu = (*reinterpret_cast<device const uint32_t*>(suband + size_t(it) * 64u)) >> (16 * h);
      su0 = e4m3_to_f32(swu & 0xffu);
      su1 = e4m3_to_f32((swu >> 8) & 0xffu);
      wu0 = half4(lut_s[qu.x & 255u], lut_s[(qu.x >> 8) & 255u]);
      wu1 = half4(lut_s[(qu.x >> 16) & 255u], lut_s[(qu.x >> 24) & 255u]);
      wu2 = half4(lut_s[qu.y & 255u], lut_s[(qu.y >> 8) & 255u]);
      wu3 = half4(lut_s[(qu.y >> 16) & 255u], lut_s[(qu.y >> 24) & 255u]);
      wu4 = half4(lut_s[qu.z & 255u], lut_s[(qu.z >> 8) & 255u]);
      wu5 = half4(lut_s[(qu.z >> 16) & 255u], lut_s[(qu.z >> 24) & 255u]);
      wu6 = half4(lut_s[qu.w & 255u], lut_s[(qu.w >> 8) & 255u]);
      wu7 = half4(lut_s[(qu.w >> 16) & 255u], lut_s[(qu.w >> 24) & 255u]);
    }

    const size_t xbase = size_t(it) * 64u + size_t(h) * 32u;
    #pragma unroll
    for (int b = 0; b < kNb; ++b) {
      device const uint16_t* xb = x + size_t(b) * size_t(p.ldx) + xbase;
      const uint4 x0 = *reinterpret_cast<device const uint4*>(xb + 0);
      const uint4 x1 = *reinterpret_cast<device const uint4*>(xb + 8);
      const uint4 x2 = *reinterpret_cast<device const uint4*>(xb + 16);
      const uint4 x3 = *reinterpret_cast<device const uint4*>(xb + 24);
      const half4 h0(half(as_type<float>(x0.x << 16)), half(as_type<float>(x0.x & 0xffff0000u)),
                     half(as_type<float>(x0.y << 16)), half(as_type<float>(x0.y & 0xffff0000u)));
      const half4 h1(half(as_type<float>(x0.z << 16)), half(as_type<float>(x0.z & 0xffff0000u)),
                     half(as_type<float>(x0.w << 16)), half(as_type<float>(x0.w & 0xffff0000u)));
      const half4 h2(half(as_type<float>(x1.x << 16)), half(as_type<float>(x1.x & 0xffff0000u)),
                     half(as_type<float>(x1.y << 16)), half(as_type<float>(x1.y & 0xffff0000u)));
      const half4 h3(half(as_type<float>(x1.z << 16)), half(as_type<float>(x1.z & 0xffff0000u)),
                     half(as_type<float>(x1.w << 16)), half(as_type<float>(x1.w & 0xffff0000u)));
      const half4 h4(half(as_type<float>(x2.x << 16)), half(as_type<float>(x2.x & 0xffff0000u)),
                     half(as_type<float>(x2.y << 16)), half(as_type<float>(x2.y & 0xffff0000u)));
      const half4 h5(half(as_type<float>(x2.z << 16)), half(as_type<float>(x2.z & 0xffff0000u)),
                     half(as_type<float>(x2.w << 16)), half(as_type<float>(x2.w & 0xffff0000u)));
      const half4 h6(half(as_type<float>(x3.x << 16)), half(as_type<float>(x3.x & 0xffff0000u)),
                     half(as_type<float>(x3.y << 16)), half(as_type<float>(x3.y & 0xffff0000u)));
      const half4 h7(half(as_type<float>(x3.z << 16)), half(as_type<float>(x3.z & 0xffff0000u)),
                     half(as_type<float>(x3.w << 16)), half(as_type<float>(x3.w & 0xffff0000u)));
      const float p0 = (float(dot(w0, h0)) + float(dot(w1, h1))) + (float(dot(w2, h2)) + float(dot(w3, h3)));
      const float p1 = (float(dot(w4, h4)) + float(dot(w5, h5))) + (float(dot(w6, h6)) + float(dot(w7, h7)));
      acc[b] = fma(s0, p0, fma(s1, p1, acc[b]));
      if (kGlu) {
        const float pu0 = (float(dot(wu0, h0)) + float(dot(wu1, h1))) + (float(dot(wu2, h2)) + float(dot(wu3, h3)));
        const float pu1 = (float(dot(wu4, h4)) + float(dot(wu5, h5))) + (float(dot(wu6, h6)) + float(dot(wu7, h7)));
        accu[b] = fma(su0, pu0, fma(su1, pu1, accu[b]));
      }
    }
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
  const float sg = seg_scale(row, p.seg_end, p.seg_sc);
  const float su = kGlu ? seg_scale(row, p.seg_up_end, p.seg_up_sc) : 1.0f;
  #pragma unroll
  for (int b = 0; b < kNb; ++b) {
    float v = ((part[0][r][b] + part[1][r][b]) + (part[2][r][b] + part[3][r][b])) * sg;
    if (kGlu) {
      const float u = ((partu[0][r][b] + partu[1][r][b]) + (partu[2][r][b] + partu[3][r][b])) * su;
      v = (v / (1.0f + exp(-v))) * u;
    }
    const size_t yoff = size_t(b) * size_t(p.ldy) + size_t(row);
    if (p.has_res) {
      const size_t roff = size_t(b) * size_t(p.ld_res) + size_t(row);
      v += p.y_f32 ? reinterpret_cast<device const float*>(residual)[roff]
                   : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[roff]);
    }
    if (p.y_f32) reinterpret_cast<device float*>(y)[yoff] = v;
    else reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(v);
  }
}

#define DEF_NVFP4_SM(NAME, GLU, NB) \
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
  threadgroup half2 lut_s[256]; \
  threadgroup float part[4][16][NB]; \
  threadgroup float partu[GLU ? 4 : 1][16][NB]; \
  nvfp4_sm_ks_impl<GLU, NB>(codes, scales, codes_up, scales_up, x, y, residual, p, tid, bid, lut_s, part, partu); \
}
DEF_NVFP4_SM(nvfp4_t2_lin_k, false, 2)
DEF_NVFP4_SM(nvfp4_t3_lin_k, false, 3)
DEF_NVFP4_SM(nvfp4_t4_lin_k, false, 4)
DEF_NVFP4_SM(nvfp4_t2_glu_k, true, 2)
DEF_NVFP4_SM(nvfp4_t3_glu_k, true, 3)
DEF_NVFP4_SM(nvfp4_t4_glu_k, true, 4)
#undef DEF_NVFP4_SM

// ---- NVFP4 T16 simdgroup_half8x8 -> float8x8 tiled prefill GEMM (M >= 16, split linear / SwiGLU) ----
// Tile: 32 M x 64 N x 32 K, 128 threads (4 SIMD groups: 16 M x 32 N per SIMD group).
// Threadgroup memory union keeps SRAM <= 8 KB (linear) / 10 KB (GLU) for 3-4 TGs/core occupancy.
template <bool kGlu>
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
                               threadgroup float (*out_s)[64],
                               threadgroup half2* lut_s) {
  lut_s[tid] = half2(half(kE2M1[tid & 15u]), half(kE2M1[(tid >> 4) & 15u]));
  lut_s[tid + 128u] = half2(half(kE2M1[(tid + 128u) & 15u]), half(kE2M1[((tid + 128u) >> 4) & 15u]));
  threadgroup_barrier(mem_flags::mem_threadgroup);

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
        if (m0 + xr < p.tokens) {
          const uint4 xv = *reinterpret_cast<device const uint4*>(x + size_t(m0 + xr) * p.ldx + k0 + xc);
          xs[xr][xc + 0] = half(as_type<float>(xv.x << 16));
          xs[xr][xc + 1] = half(as_type<float>(xv.x & 0xffff0000u));
          xs[xr][xc + 2] = half(as_type<float>(xv.y << 16));
          xs[xr][xc + 3] = half(as_type<float>(xv.y & 0xffff0000u));
          xs[xr][xc + 4] = half(as_type<float>(xv.z << 16));
          xs[xr][xc + 5] = half(as_type<float>(xv.z & 0xffff0000u));
          xs[xr][xc + 6] = half(as_type<float>(xv.w << 16));
          xs[xr][xc + 7] = half(as_type<float>(xv.w & 0xffff0000u));
        } else {
          for (int c = 0; c < 8; ++c) xs[xr][xc + c] = half(0.0f);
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
        const half sh0 = half(e4m3_to_f32(sw & 0xffu));
        const half sh1 = half(e4m3_to_f32((sw >> 8) & 0xffu));
        threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(load_up ? &ws_up[local_r][0] : &ws[local_r][0]);
        dst4[0] = half4(lut_s[q.x & 255u], lut_s[(q.x >> 8) & 255u]) * sh0;
        dst4[1] = half4(lut_s[(q.x >> 16) & 255u], lut_s[(q.x >> 24) & 255u]) * sh0;
        dst4[2] = half4(lut_s[q.y & 255u], lut_s[(q.y >> 8) & 255u]) * sh0;
        dst4[3] = half4(lut_s[(q.y >> 16) & 255u], lut_s[(q.y >> 24) & 255u]) * sh0;
        dst4[4] = half4(lut_s[q.z & 255u], lut_s[(q.z >> 8) & 255u]) * sh1;
        dst4[5] = half4(lut_s[(q.z >> 16) & 255u], lut_s[(q.z >> 24) & 255u]) * sh1;
        dst4[6] = half4(lut_s[q.w & 255u], lut_s[(q.w >> 8) & 255u]) * sh1;
        dst4[7] = half4(lut_s[(q.w >> 16) & 255u], lut_s[(q.w >> 24) & 255u]) * sh1;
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
        const half sh = half(e4m3_to_f32(*sb));
        threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(&ws[local_r][sub * 16]);
        dst4[0] = half4(lut_s[q.x & 255u], lut_s[(q.x >> 8) & 255u]) * sh;
        dst4[1] = half4(lut_s[(q.x >> 16) & 255u], lut_s[(q.x >> 24) & 255u]) * sh;
        dst4[2] = half4(lut_s[q.y & 255u], lut_s[(q.y >> 8) & 255u]) * sh;
        dst4[3] = half4(lut_s[(q.y >> 16) & 255u], lut_s[(q.y >> 24) & 255u]) * sh;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (int kk = 0; kk < 32; kk += 8) {
        simdgroup_half8x8 a0, a1;
        simdgroup_load(a0, &xs[wm * 16 + 0][kk], 32);
        simdgroup_load(a1, &xs[wm * 16 + 8][kk], 32);
        for (int j = 0; j < 4; ++j) {
          simdgroup_half8x8 b;
          simdgroup_load(b, &ws[wn * 32 + j * 8][kk], 32, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(acc[0][j], a0, b, acc[0][j]);
          simdgroup_multiply_accumulate(acc[1][j], a1, b, acc[1][j]);
        }
        if (kGlu) {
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
      const float g = out_s[mr][nc] * seg_scale(n0 + nc, p.seg_end, p.seg_sc);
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
      float v = g_reg[k] * (out_s[mr][nc] * seg_scale(col, p.seg_up_end, p.seg_up_sc));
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
      float v = out_s[mr][nc] * seg_scale(col, p.seg_end, p.seg_sc);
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
  threadgroup half2 lut_s[256];
  nvfp4_gemm_sg_impl<false>(codes, scales, codes_up, scales_up, x, y, residual, p, tid2.x, bid,
                            sm.ld.xs, sm.ld.ws, sm.ld.ws, sm.out_s, lut_s);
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
  threadgroup half2 lut_s[256];
  nvfp4_gemm_sg_impl<true>(codes, scales, codes_up, scales_up, x, y, residual, p, tid2.x, bid,
                           sm.ld.xs, sm.ld.ws, sm.ld.ws_up, sm.out_s, lut_s);
}

// Skinny-M NVFP4 x BF16 4-warp K-split hardware MMA GEMM (8 M x 16 N x 32 K, 128 threads = 4 warps, 7 KB SRAM).
// Zero cross-warp barriers in the K loop, 1 T16 band/TG -> 4x higher GPU occupancy on N=1024..3072 for DFlash2 B=8!
template <bool kGlu>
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
                                    threadgroup float (*part)[8][16],
                                    threadgroup half2* lut_s) {
  lut_s[tid] = half2(half(kE2M1[tid & 15u]), half(kE2M1[(tid >> 4) & 15u]));
  lut_s[tid + 128u] = half2(half(kE2M1[(tid + 128u) & 15u]), half(kE2M1[((tid + 128u) >> 4) & 15u]));
  threadgroup_barrier(mem_flags::mem_threadgroup);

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
        const half sh = half(e4m3_to_f32(scales[s_off]));
        wdst[0] = half4(lut_s[q.x & 255u], lut_s[(q.x >> 8) & 255u]) * sh;
        wdst[1] = half4(lut_s[(q.x >> 16) & 255u], lut_s[(q.x >> 24) & 255u]) * sh;
        wdst[2] = half4(lut_s[q.y & 255u], lut_s[(q.y >> 8) & 255u]) * sh;
        wdst[3] = half4(lut_s[(q.y >> 16) & 255u], lut_s[(q.y >> 24) & 255u]) * sh;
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
        const half shu = half(e4m3_to_f32(scales_up[s_off]));
        wdst[0] = half4(lut_s[qu.x & 255u], lut_s[(qu.x >> 8) & 255u]) * shu;
        wdst[1] = half4(lut_s[(qu.x >> 16) & 255u], lut_s[(qu.x >> 24) & 255u]) * shu;
        wdst[2] = half4(lut_s[qu.y & 255u], lut_s[(qu.y >> 8) & 255u]) * shu;
        wdst[3] = half4(lut_s[(qu.y >> 16) & 255u], lut_s[(qu.y >> 24) & 255u]) * shu;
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
    const float g = g_sum * seg_scale(col, p.seg_end, p.seg_sc);
    const float g_silu = g / (1.0f + exp(-g));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(accu0, &part[warp][0][0], 16);
    simdgroup_store(accu1, &part[warp][0][8], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row < p.tokens && col < p.n) {
      const float u_sum = (part[0][mr][nc] + part[1][mr][nc]) + (part[2][mr][nc] + part[3][mr][nc]);
      float v = g_silu * (u_sum * seg_scale(col, p.seg_up_end, p.seg_up_sc));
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
      float v = g_sum * seg_scale(col, p.seg_end, p.seg_sc);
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
  threadgroup half2 lut_s[256];
  nvfp4_gemm8x16_ks4_impl<false>(codes, scales, codes_up, scales_up, x, y, residual, p, tid2.x, bid,
                                 sm.ld.xs, sm.ld.ws, sm.part, lut_s);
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
  threadgroup half2 lut_s[256];
  nvfp4_gemm8x16_ks4_impl<true>(codes, scales, codes_up, scales_up, x, y, residual, p, tid2.x, bid,
                                sm.ld.xs, sm.ld.ws, sm.part, lut_s);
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

inline half4 unpack_fp8_packed(uint w) {
  // Convert even and odd bytes in parallel, then restore the original half4 order.
  const uint2 v = uint2(w, w >> 8);
  return as_type<half4>(((v & 0x007f007fu) << 7) | ((v & 0x00800080u) << 8)).xzyw;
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
      const half4 d0 = unpack_fp8_packed(q.x);
      const half4 d1 = unpack_fp8_packed(q.y);
      const half4 d2 = unpack_fp8_packed(q.z);
      const half4 d3 = unpack_fp8_packed(q.w);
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
        if (F32) reinterpret_cast<device float*>(y)[size_t(b) * p.ldy + row] = s * sg;
        else reinterpret_cast<device uint16_t*>(y)[size_t(b) * p.ldy + row] = f32_to_bf16(s * sg);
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
      half xs[64][40];
      half ws[64][40];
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

  for (int k0 = 0; k0 < p.k; k0 += 32) {
    {
      threadgroup half4* xdst0 = reinterpret_cast<threadgroup half4*>(&sm.ld.xs[xr0][xc]);
      if (valid_x0) {
        const uint4 xv = *reinterpret_cast<device const uint4*>(x + size_t(m0 + xr0) * p.ldx + k0 + xc);
        xdst0[0] = bf16x4_to_h4(uint2(xv.x, xv.y));
        xdst0[1] = bf16x4_to_h4(uint2(xv.z, xv.w));
      } else {
        xdst0[0] = half4(0.0h); xdst0[1] = half4(0.0h);
      }
      threadgroup half4* xdst1 = reinterpret_cast<threadgroup half4*>(&sm.ld.xs[xr0 + 32][xc]);
      if (valid_x1) {
        const uint4 xv = *reinterpret_cast<device const uint4*>(x + size_t(m0 + xr0 + 32) * p.ldx + k0 + xc);
        xdst1[0] = bf16x4_to_h4(uint2(xv.x, xv.y));
        xdst1[1] = bf16x4_to_h4(uint2(xv.z, xv.w));
      } else {
        xdst1[0] = half4(0.0h); xdst1[1] = half4(0.0h);
      }
    }
    {
      threadgroup half4* wdst0 = reinterpret_cast<threadgroup half4*>(&sm.ld.ws[xr0][xc]);
      if (valid_w0) {
        const uint4 wv = *reinterpret_cast<device const uint4*>(w + size_t(n0 + xr0) * p.k + k0 + xc);
        wdst0[0] = bf16x4_to_h4(uint2(wv.x, wv.y));
        wdst0[1] = bf16x4_to_h4(uint2(wv.z, wv.w));
      } else {
        wdst0[0] = half4(0.0h); wdst0[1] = half4(0.0h);
      }
      threadgroup half4* wdst1 = reinterpret_cast<threadgroup half4*>(&sm.ld.ws[xr0 + 32][xc]);
      if (valid_w1) {
        const uint4 wv = *reinterpret_cast<device const uint4*>(w + size_t(n0 + xr0 + 32) * p.k + k0 + xc);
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
      simdgroup_load(a0, &sm.ld.xs[wm * 32 + 0][kk], 40);
      simdgroup_load(a1, &sm.ld.xs[wm * 32 + 8][kk], 40);
      simdgroup_load(a2, &sm.ld.xs[wm * 32 + 16][kk], 40);
      simdgroup_load(a3, &sm.ld.xs[wm * 32 + 24][kk], 40);
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        simdgroup_half8x8 b;
        simdgroup_load(b, &sm.ld.ws[wn * 32 + j * 8][kk], 40, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][j], a0, b, acc[0][j]);
        simdgroup_multiply_accumulate(acc[1][j], a1, b, acc[1][j]);
        simdgroup_multiply_accumulate(acc[2][j], a2, b, acc[2][j]);
        simdgroup_multiply_accumulate(acc[3][j], a3, b, acc[3][j]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (int half_m = 0; half_m < 2; ++half_m) {
    if (wm == half_m) {
      #pragma unroll
      for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) simdgroup_store(acc[i][j], &sm.out_s[i * 8][wn * 32 + j * 8], 64);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int m_off = m0 + half_m * 32;
    for (int idx = int(tid); idx < 32 * 64; idx += 128) {
      const int mr = idx >> 6, nc = idx & 63;
      const int row = m_off + mr, col = n0 + nc;
      if (row >= p.tokens || col >= p.n) continue;
      float v = sm.out_s[mr][nc];
      const size_t yoff = size_t(row) * p.ldy + col;
      if (p.has_res) {
        const size_t roff = size_t(row) * p.ld_res + col;
        v += p.y_f32 ? reinterpret_cast<device const float*>(residual)[roff]
                     : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[roff]);
      }
      if (p.y_f32) reinterpret_cast<device float*>(y)[yoff] = v;
      else reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(v);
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

// Fast 1-row/TG FP8 E4M3 x BF16 decode GEMV for small/medium N (256 threads/row, 4-token weight reuse, register bit-shift).
// Grid: (n, ceil(tokens / 4)), TG: 256.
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
  const int row = int(bid.x);
  const int t0 = int(bid.y) * 4;
  const int nb = min(4, p.tokens - t0);
  if (row >= p.n || nb <= 0) return;

  const int n16 = p.k >> 4;
  device const uint4* wr = reinterpret_cast<device const uint4*>(w + size_t(row) * size_t(p.k));
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int v = int(tid); v < n16; v += 256) {
    const uint4 q = wr[v];
    const half4 d0 = e4m3x4_to_h4_raw(q.x);
    const half4 d1 = e4m3x4_to_h4_raw(q.y);
    const half4 d2 = e4m3x4_to_h4_raw(q.z);
    const half4 d3 = e4m3x4_to_h4_raw(q.w);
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
      acc[b] += (float(dot(d0, v0)) + float(dot(d1, v1))) + (float(dot(d2, v2)) + float(dot(d3, v3)));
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
    const float sg = (p.has_row_scale ? row_sc[row] : seg_scale(row, p.seg_end, p.seg_sc)) * 256.0f;
    float val = ((red[b][0] + red[b][1]) + (red[b][2] + red[b][3]) + (red[b][4] + red[b][5]) + (red[b][6] + red[b][7])) * sg;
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
// uint4 16B coalesced weight loads, 8 KB SRAM union with two-phase 32x64 epilogue -> 4 TGs/core!).
// Grid: (ceil(n / 64), ceil(tokens / 64)), TG: 128.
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
  const uint tid = tid2.x;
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
      threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(&sm.ld.ws[wr][wc]);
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

  for (int half_m = 0; half_m < 2; ++half_m) {
    if (wm == half_m) {
      #pragma unroll
      for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) simdgroup_store(acc[i][j], &sm.out_s[i * 8][wn * 32 + j * 8], 64);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int m_off = m0 + half_m * 32;
    for (int idx = int(tid); idx < 32 * 64; idx += 128) {
      const int mr = idx >> 6, nc = idx & 63;
      const int row = m_off + mr, col = n0 + nc;
      if (row >= p.tokens || col >= p.n) continue;
      const float sg = (p.has_row_scale ? row_sc[col] : seg_scale(col, p.seg_end, p.seg_sc)) * 256.0f;
      float v = sm.out_s[mr][nc] * sg;
      const size_t yoff = size_t(row) * p.ldy + col;
      if (p.has_res) {
        const size_t roff = size_t(row) * p.ld_res + col;
        v += p.y_f32 ? reinterpret_cast<device const float*>(residual)[roff]
                     : bf16_to_f32(reinterpret_cast<device const uint16_t*>(residual)[roff]);
      }
      if (p.y_f32) reinterpret_cast<device float*>(y)[yoff] = v;
      else reinterpret_cast<device uint16_t*>(y)[yoff] = f32_to_bf16(v);
    }
    if (half_m == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// High-occupancy 16x32x32 FP8 prefill GEMM for small N (<= 512, e.g. hc.down N=256 K=8192, router N=256, in_proj_ab N=96).
// 4x more threadgroups than 32x64 -> saturates all 64 cores; 3.8 KB SRAM; threads 0..63 load X and 64..127 load W in parallel.
// Grid: (ceil(n / 16), 1), TG: 64 (2 warps). Optimized 8x16 simdgroup_matrix tile for B=5..8 decode:
// 100% active threads during load (warp 0 loads 8x32 X, warp 1 loads 16x32 W), 2x TGs for M1 Ultra saturation.
kernel void fp8_gemm_sg8x16_lin_k(device const uint8_t* w [[buffer(0)]],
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
      half xs[8][40];
      half ws[16][40];
    } ld;
    float out_s[8][16];
  } sm;
  const uint tid = tid2.x;
  const int warp = int(tid >> 5);  // 0..1 (8 N-cols each -> 16)
  const int m0 = int(bid.y) * 8;
  const int n0 = int(bid.x) * 16;

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const bool is_w = (tid >= 32u);
  const int t32 = int(tid & 31u);
  const int xr = t32 >> 2;  // 0..7
  const int xc = (t32 & 3) * 8;
  const int wr = t32 >> 1;  // 0..15
  const int wc = (t32 & 1) * 16;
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
      simdgroup_half8x8 a0, b;
      simdgroup_load(a0, &sm.ld.xs[0][kk], 40);
      simdgroup_load(b, &sm.ld.ws[warp * 8][kk], 40, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc0, a0, b, acc0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_store(acc0, &sm.out_s[0][warp * 8], 16);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int idx = int(tid); idx < 8 * 16; idx += 64) {
    const int mr = idx >> 4, nc = idx & 15;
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
  struct alignas(16) Params {
    int32_t n, k, ldx, ldy, ld_res, tokens, y_f32, has_res, glu, ks_shift;
    int32_t pad0, pad1;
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
  const bool use_sg = (a.tokens >= 16 && (a.w.n % 64 == 0) && (a.w.k % 64 == 0));
  const bool use_sg8 = (a.tokens >= 5 && a.tokens <= 15 && (a.w.n % 16 == 0) && (a.w.k % 64 == 0) && (a.ldx & 7) == 0);
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kLinearMsl;
  if (use_sg) {
    d.kernel_name = a.glu ? "nvfp4_gemm_sg_glu_k" : "nvfp4_gemm_sg_lin_k";
    d.grid[0] = static_cast<uint32_t>(a.w.n / 64);
    d.grid[1] = static_cast<uint32_t>(backend::div_up(a.tokens, 32));
    d.tg[0] = 128;
  } else if (use_sg8) {
    d.kernel_name = a.glu ? "nvfp4_gemm8x16_ks4_glu_k" : "nvfp4_gemm8x16_ks4_lin_k";
    d.grid[0] = static_cast<uint32_t>(a.w.n / 16);
    d.grid[1] = static_cast<uint32_t>(backend::div_up(a.tokens, 8));
    d.tg[0] = 128;
  } else if (a.tokens == 1 && (a.w.n > 8192) && (a.w.n % 16 == 0) && (a.w.k % 64 == 0)) {
    d.kernel_name = a.glu ? "nvfp4_1tok_glu_k" : "nvfp4_1tok_lin_k";
    d.grid[0] = static_cast<uint32_t>(backend::div_up(a.w.n / 16, 4));
    d.grid[1] = 1;
    d.tg[0] = 128;
  } else if (a.tokens == 1 && (a.w.n % 16 == 0) && (a.w.k % 64 == 0)) {
    d.kernel_name = a.glu ? "nvfp4_1tok_ks_glu_k" : "nvfp4_1tok_ks_k";
    d.grid[0] = static_cast<uint32_t>(a.w.n / 16);
    d.grid[1] = 1;
    d.tg[0] = 256;
  } else if ((a.tokens >= 2 && a.tokens <= 4) && (a.w.n % 16 == 0) && (a.w.k % 64 == 0) && (a.ldx & 7) == 0) {
    static constexpr const char* kLinNames[3] = {"nvfp4_t2_lin_k", "nvfp4_t3_lin_k", "nvfp4_t4_lin_k"};
    static constexpr const char* kGluNames[3] = {"nvfp4_t2_glu_k", "nvfp4_t3_glu_k", "nvfp4_t4_glu_k"};
    d.kernel_name = a.glu ? kGluNames[a.tokens - 2] : kLinNames[a.tokens - 2];
    d.grid[0] = static_cast<uint32_t>(a.w.n / 16);
    d.grid[1] = 1;
    d.tg[0] = 128;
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
    int32_t pad0, pad1;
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
  const uint32_t g64_x = backend::div_up<uint32_t>(static_cast<uint32_t>(a.w.n), 64);
  const uint32_t g64_y = backend::div_up<uint32_t>(static_cast<uint32_t>(a.tokens), 64);
  if (!a.glu && a.tokens >= 64 && (a.w.k % 32) == 0 && (a.ldx & 7) == 0 && (g64_x * g64_y) >= 64u) {
    d.kernel_name = "fp8_gemm_sg64_lin_k";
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
  } else if (!a.glu && a.w.n <= 512 && a.w.k >= 2048 && (a.w.k & 15) == 0 && (a.ldx & 15) == 0) {
    const bool hc_down = p.n == 260 && p.k == 8192 && p.ldx == 8192 && p.ldy == 320 &&
                         p.has_row_scale && !p.has_res && !p.y_f32;
    d.kernel_name = "fp8_1r_k";
    if (hc_down && p.tokens == 1) d.kernel_name = "fp8_down_t1_k";
    const bool use_t3 = hc_down && p.tokens == 3;
    if (use_t3) d.kernel_name = "fp8_down_t3_k";
    d.grid[0] = static_cast<uint32_t>(use_t3 ? a.w.n / 2 : a.w.n);
    d.grid[1] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.tokens), 4);
    d.tg[0] = 256;
  } else if (!a.glu && a.tokens <= 4 && a.w.k <= 256 && a.w.n > 512 && (a.w.k & 15) == 0 && (a.ldx & 15) == 0) {
    static constexpr const char* kFp8_sub16[4] = {"fp8_sub16_t1_k", "fp8_sub16_t2_k", "fp8_sub16_t3_k", "fp8_sub16_t4_k"};
    d.kernel_name = kFp8_sub16[a.tokens - 1];
    d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.w.n), 16);
    d.grid[1] = 1;
    d.tg[0] = 128;
  } else if (!a.glu && a.tokens >= 5 && a.tokens <= 8 && (a.w.k % 32) == 0 && (a.ldx & 7) == 0) {
    d.kernel_name = "fp8_gemm_sg8x16_lin_k";
    d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.w.n), 16);
    d.grid[1] = 1;
    d.tg[0] = 64;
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
             (a.tokens >= 3 || a.w.n <= 8192 || (a.tokens == 1 && a.w.k == 2048))) {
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
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kLinearMsl;
  if (use_sg && !glu && tokens >= 64 && (bg64_x * bg64_y) >= 64u) {
    d.kernel_name = "bf16_gemm_sg64_lin_k";
    d.grid[0] = bg64_x;
    d.grid[1] = bg64_y;
    d.tg[0] = 128;
  } else if (use_sg) {
    d.kernel_name = glu ? "bf16_gemm_sg_glu_k" : "bf16_gemm_sg_lin_k";
    d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(n), 64);
    d.grid[1] = backend::div_up<uint32_t>(static_cast<uint32_t>(tokens), 32);
    d.tg[0] = 128;
  } else if (!glu && tokens <= 8 && n <= 1024 && k >= 512 && (k & 7) == 0 && (ldx & 7) == 0) {
    d.kernel_name = "bf16_1r_k";
    d.grid[0] = static_cast<uint32_t>(n);
    d.grid[1] = backend::div_up<uint32_t>(static_cast<uint32_t>(tokens), 4);
    d.tg[0] = 256;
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
  if (!a.glu || a.tokens != 3 || a.w.format != MatrixFormat::kFP8 || a.w_up.format != MatrixFormat::kFP8 ||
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
  d.kernel_name = "fp8_shared_gate_router_t3_k";
  d.grid[0] = 512 + 257; d.tg[0] = 128;
  d.bufs = bufs; d.num_bufs = 8; d.bytes = bytes; d.num_bytes = 1;
  return mtl::dispatch(s, d);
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
