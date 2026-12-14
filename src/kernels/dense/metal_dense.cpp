// Apple Metal implementation of ts::kernels::dense (dense.h).
#include "kernels/dense/dense.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>

#include "backend/metal/metal_backend.h"

namespace ts {
namespace kernels {
namespace dense {
namespace {

namespace mtl = ts::backend::metal;

constexpr const char* kDenseMsl = R"msl(
#include <metal_stdlib>
using namespace metal;

inline float bf16_to_f32(uint16_t b) { return as_type<float>(uint32_t(b) << 16); }
inline uint16_t f32_to_bf16(float f) {
  uint32_t u = as_type<uint32_t>(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t(0x7fc0u);
  return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

inline float load_dt(device const uint8_t* base, int dt, size_t idx) {
  if (dt == 0) return reinterpret_cast<device const float*>(base)[idx];
  if (dt == 1) return float(reinterpret_cast<device const half*>(base)[idx]);
  return bf16_to_f32(reinterpret_cast<device const uint16_t*>(base)[idx]);
}

inline void store_dt(device uint8_t* base, int dt, size_t idx, float v) {
  if (dt == 0) reinterpret_cast<device float*>(base)[idx] = v;
  else if (dt == 1) reinterpret_cast<device half*>(base)[idx] = half(v);
  else reinterpret_cast<device uint16_t*>(base)[idx] = f32_to_bf16(v);
}

inline float e4m3_to_f32(uint32_t b) {
  const uint32_t s = (b & 0x80u) << 24;
  const uint32_t e = (b >> 3) & 0xfu;
  const uint32_t m = b & 0x7u;
  if (e == 0u) {
    if (m == 0u) return as_type<float>(s);
    const float v = float(m) * (1.0f / 512.0f);
    return s ? -v : v;
  }
  return as_type<float>(s | ((e + 120u) << 23) | (m << 20));
}

constant float kE2M1[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

inline float q6_dot16_swar_f4(uint2 ql, uint32_t qh,
                              float4 x0, float4 x1, float4 x2, float4 x3,
                              float neg32_sumx) {
  const uchar4 qx = as_type<uchar4>(ql.x);
  const uchar4 qy = as_type<uchar4>(ql.y);
  const uint32_t a = as_type<uint32_t>(uchar4(qx.x, qx.z, qy.x, qy.z));
  const uint32_t b = as_type<uint32_t>(uchar4(qx.y, qx.w, qy.y, qy.w));
  const uchar4 u0 = as_type<uchar4>((a & 0x0f0f0f0fu) | ((qh << 4) & 0x30303030u));
  const uchar4 u1 = as_type<uchar4>(((a >> 4) & 0x0f0f0f0fu) | ((qh << 2) & 0x30303030u));
  const uchar4 u2 = as_type<uchar4>((b & 0x0f0f0f0fu) | (qh & 0x30303030u));
  const uchar4 u3 = as_type<uchar4>(((b >> 4) & 0x0f0f0f0fu) | ((qh >> 2) & 0x30303030u));
  return ((dot(float4(u0), x0) + dot(float4(u1), x1)) +
          (dot(float4(u2), x2) + dot(float4(u3), x3))) + neg32_sumx;
}

inline void q6_unpack16_swar_f4(uint2 ql, uint32_t qh,
                                thread float4& f0, thread float4& f1,
                                thread float4& f2, thread float4& f3) {
  const uchar4 qx = as_type<uchar4>(ql.x);
  const uchar4 qy = as_type<uchar4>(ql.y);
  const uint32_t a = as_type<uint32_t>(uchar4(qx.x, qx.z, qy.x, qy.z));
  const uint32_t b = as_type<uint32_t>(uchar4(qx.y, qx.w, qy.y, qy.w));
  const uchar4 u0 = as_type<uchar4>((a & 0x0f0f0f0fu) | ((qh << 4) & 0x30303030u));
  const uchar4 u1 = as_type<uchar4>(((a >> 4) & 0x0f0f0f0fu) | ((qh << 2) & 0x30303030u));
  const uchar4 u2 = as_type<uchar4>((b & 0x0f0f0f0fu) | (qh & 0x30303030u));
  const uchar4 u3 = as_type<uchar4>(((b >> 4) & 0x0f0f0f0fu) | ((qh >> 2) & 0x30303030u));
  f0 = float4(u0) - 32.0f;
  f1 = float4(u1) - 32.0f;
  f2 = float4(u2) - 32.0f;
  f3 = float4(u3) - 32.0f;
}

inline void load_x16_swar_f4(device const uint8_t* xbuf, int x_type, size_t xoff,
                             thread float4& x0, thread float4& x1,
                             thread float4& x2, thread float4& x3) {
  float4 v0, v1, v2, v3;
  if (x_type == 2) {
    device const uint16_t* xb = reinterpret_cast<device const uint16_t*>(xbuf) + xoff;
    const uint2 a0 = *reinterpret_cast<device const uint2*>(xb + 0);
    const uint2 a1 = *reinterpret_cast<device const uint2*>(xb + 4);
    const uint2 a2 = *reinterpret_cast<device const uint2*>(xb + 8);
    const uint2 a3 = *reinterpret_cast<device const uint2*>(xb + 12);
    v0 = float4(as_type<float>(a0.x << 16), as_type<float>(a0.x & 0xffff0000u),
                as_type<float>(a0.y << 16), as_type<float>(a0.y & 0xffff0000u));
    v1 = float4(as_type<float>(a1.x << 16), as_type<float>(a1.x & 0xffff0000u),
                as_type<float>(a1.y << 16), as_type<float>(a1.y & 0xffff0000u));
    v2 = float4(as_type<float>(a2.x << 16), as_type<float>(a2.x & 0xffff0000u),
                as_type<float>(a2.y << 16), as_type<float>(a2.y & 0xffff0000u));
    v3 = float4(as_type<float>(a3.x << 16), as_type<float>(a3.x & 0xffff0000u),
                as_type<float>(a3.y << 16), as_type<float>(a3.y & 0xffff0000u));
  } else if (x_type == 1) {
    device const half* xh = reinterpret_cast<device const half*>(xbuf) + xoff;
    v0 = float4(*reinterpret_cast<device const half4*>(xh + 0));
    v1 = float4(*reinterpret_cast<device const half4*>(xh + 4));
    v2 = float4(*reinterpret_cast<device const half4*>(xh + 8));
    v3 = float4(*reinterpret_cast<device const half4*>(xh + 12));
  } else {
    device const float* xf = reinterpret_cast<device const float*>(xbuf) + xoff;
    v0 = *reinterpret_cast<device const float4*>(xf + 0);
    v1 = *reinterpret_cast<device const float4*>(xf + 4);
    v2 = *reinterpret_cast<device const float4*>(xf + 8);
    v3 = *reinterpret_cast<device const float4*>(xf + 12);
  }
  x0 = float4(v0.x, v1.x, v2.x, v3.x);
  x1 = float4(v0.y, v1.y, v2.y, v3.y);
  x2 = float4(v0.z, v1.z, v2.z, v3.z);
  x3 = float4(v0.w, v1.w, v2.w, v3.w);
}

inline void bf16_to_swar_f4(uint4 xv0, uint4 xv1,
                            thread float4& x0, thread float4& x1,
                            thread float4& x2, thread float4& x3) {
  const float4 v0(as_type<float>(xv0.x << 16), as_type<float>(xv0.x & 0xffff0000u),
                  as_type<float>(xv0.y << 16), as_type<float>(xv0.y & 0xffff0000u));
  const float4 v1(as_type<float>(xv0.z << 16), as_type<float>(xv0.z & 0xffff0000u),
                  as_type<float>(xv0.w << 16), as_type<float>(xv0.w & 0xffff0000u));
  const float4 v2(as_type<float>(xv1.x << 16), as_type<float>(xv1.x & 0xffff0000u),
                  as_type<float>(xv1.y << 16), as_type<float>(xv1.y & 0xffff0000u));
  const float4 v3(as_type<float>(xv1.z << 16), as_type<float>(xv1.z & 0xffff0000u),
                  as_type<float>(xv1.w << 16), as_type<float>(xv1.w & 0xffff0000u));
  x0 = float4(v0.x, v1.x, v2.x, v3.x);
  x1 = float4(v0.y, v1.y, v2.y, v3.y);
  x2 = float4(v0.z, v1.z, v2.z, v3.z);
  x3 = float4(v0.w, v1.w, v2.w, v3.w);
}

inline float q6_dot16_swar_s4(uint2 ql, uint32_t qh,
                              float4 x0, float4 x1, float4 x2, float4 x3) {
  const uchar4 qx = as_type<uchar4>(ql.x);
  const uchar4 qy = as_type<uchar4>(ql.y);
  const uint32_t a = as_type<uint32_t>(uchar4(qx.x, qx.z, qy.x, qy.z));
  const uint32_t b = as_type<uint32_t>(uchar4(qx.y, qx.w, qy.y, qy.w));
  const char4 s0 = as_type<char4>((((a << 2) & 0x3c3c3c3cu) | ((qh << 6) & 0xc0c0c0c0u)) ^ 0x80808080u);
  const char4 s1 = as_type<char4>((((a >> 2) & 0x3c3c3c3cu) | ((qh << 4) & 0xc0c0c0c0u)) ^ 0x80808080u);
  const char4 s2 = as_type<char4>((((b << 2) & 0x3c3c3c3cu) | ((qh << 2) & 0xc0c0c0c0u)) ^ 0x80808080u);
  const char4 s3 = as_type<char4>((((b >> 2) & 0x3c3c3c3cu) | (qh & 0xc0c0c0c0u)) ^ 0x80808080u);
  const float4 acc = fma(float4(s0), x0, fma(float4(s1), x1, fma(float4(s2), x2, float4(s3) * x3)));
  return (acc.x + acc.y) + (acc.z + acc.w);
}

inline void q6_unpack16_to_tg_h4(uint2 ql, uint32_t qh, float sc4, threadgroup half4* dst4) {
  const uchar4 qx = as_type<uchar4>(ql.x);
  const uchar4 qy = as_type<uchar4>(ql.y);
  const uint32_t a = as_type<uint32_t>(uchar4(qx.x, qx.z, qy.x, qy.z));
  const uint32_t b = as_type<uint32_t>(uchar4(qx.y, qx.w, qy.y, qy.w));
  const char4 s0 = as_type<char4>((((a << 2) & 0x3c3c3c3cu) | ((qh << 6) & 0xc0c0c0c0u)) ^ 0x80808080u);
  const char4 s1 = as_type<char4>((((a >> 2) & 0x3c3c3c3cu) | ((qh << 4) & 0xc0c0c0c0u)) ^ 0x80808080u);
  const char4 s2 = as_type<char4>((((b << 2) & 0x3c3c3c3cu) | ((qh << 2) & 0xc0c0c0c0u)) ^ 0x80808080u);
  const char4 s3 = as_type<char4>((((b >> 2) & 0x3c3c3c3cu) | (qh & 0xc0c0c0c0u)) ^ 0x80808080u);
  dst4[0] = half4(float4(s0.x, s1.x, s2.x, s3.x) * sc4);
  dst4[1] = half4(float4(s0.y, s1.y, s2.y, s3.y) * sc4);
  dst4[2] = half4(float4(s0.z, s1.z, s2.z, s3.z) * sc4);
  dst4[3] = half4(float4(s0.w, s1.w, s2.w, s3.w) * sc4);
}

inline void q6_load16_to_tg_h4(device const uint8_t* w_q6, device const float* w_scales,
                               int row, int groups, int k0_plus_wc,
                               threadgroup half4* dst4) {
  const int v = k0_plus_wc >> 4;
  const int grp = v >> 3;
  const int sub = v & 7;
  device const uint8_t* base = w_q6 + (size_t(row) * size_t(groups) + size_t(grp)) * 96;
  const uint2 ql = *reinterpret_cast<device const uint2*>(base + sub * 8);
  const uint32_t qh = *reinterpret_cast<device const uint32_t*>(base + 64 + sub * 4);
  const float sc4 = 0.25f * w_scales[size_t(row) * size_t(groups) + size_t(grp)];
  q6_unpack16_to_tg_h4(ql, qh, sc4, dst4);
}

struct EpilogueParams {
  float alpha;
  float softcap;
  int32_t act;       // 0=none, 1=sigmoid, 2=silu
  int32_t glu;       // 0=none, 1=silu, 2=softcap_swiglu
  float gate_cap;
  float up_cap;
  int32_t has_mul;
  int32_t has_res;
  int32_t ld_aux;
};

inline float apply_epilogue(constant EpilogueParams& ep,
                            device const uint8_t* mul_buf,
                            device const uint8_t* res_buf,
                            int y_dt, int b, int o, float acc, float acc_up) {
  float y;
  if (ep.glu == 1) {
    const float g = ep.alpha * acc;
    const float u = ep.alpha * acc_up;
    y = (g / (1.0f + exp(-g))) * u;
  } else if (ep.glu == 2) {
    const float g = ep.alpha * acc;
    const float u = ep.alpha * acc_up;
    const float gc = ep.gate_cap * tanh(g / ep.gate_cap);
    const float uc = ep.up_cap * tanh(u / ep.up_cap);
    y = gc * (1.0f / (1.0f + exp(-g))) * uc;
  } else {
    y = ep.alpha * acc;
    if (ep.softcap > 0.0f) y = ep.softcap * tanh(y / ep.softcap);
    if (ep.act == 1) y = 1.0f / (1.0f + exp(-y));
    else if (ep.act == 2) y = y / (1.0f + exp(-y));
  }
  const size_t aux_off = size_t(b) * size_t(ep.ld_aux) + size_t(o);
  if (ep.has_mul) y *= load_dt(mul_buf, y_dt, aux_off);
  if (ep.has_res) y += load_dt(res_buf, y_dt, aux_off);
  return y;
}

struct GemvParams {
  int32_t w_type;   // 0=Q8, 1=BF16, 2=F32, 3=NVFP4, 4=Q6
  int32_t n;
  int32_t k;
  int32_t group;    // effective group size for Q8
  int32_t groups;   // scales per row
  int32_t x_type;
  int32_t ldx;
  int32_t batch;
  int32_t y_type;
  int32_t ldy;
  int32_t has_seg0;
  int32_t seg_row0;
  int32_t has_seg1;
  int32_t seg_row1;
  int32_t nv_nsegs;
  int32_t pad0;
  int4 nv_seg_end;
  float4 nv_seg_sc;
  EpilogueParams ep;
};

inline float nv_seg_scale(int row, int4 seg_end, float4 seg_sc) {
  if (row < seg_end.x) return seg_sc.x;
  if (row < seg_end.y) return seg_sc.y;
  if (row < seg_end.z) return seg_sc.z;
  return seg_sc.w;
}

// General batched GEMV: 8 SIMD groups (256 threads) -> 8 output rows per TG, up to 4 batch rows per TG.
kernel void dense_gemv_k(device const uint8_t* w_data [[buffer(0)]],
                         device const float* w_scales [[buffer(1)]],
                         device const uint8_t* w_up_data [[buffer(2)]],
                         device const float* w_up_scales [[buffer(3)]],
                         device const uint8_t* x0 [[buffer(4)]],
                         device const uint8_t* x1 [[buffer(5)]],
                         device const uint8_t* x2 [[buffer(6)]],
                         device uint8_t* y [[buffer(7)]],
                         device const uint8_t* mul_buf [[buffer(8)]],
                         device const uint8_t* res_buf [[buffer(9)]],
                         constant GemvParams& p [[buffer(10)]],
                         uint2 tid2 [[thread_position_in_threadgroup]],
                         uint2 bid [[threadgroup_position_in_grid]]) {
  const uint tid = tid2.x;
  const int warp = int(tid >> 5);
  const int lane = int(tid & 31u);
  const int row = int(bid.x) * 8 + warp;
  if (row >= p.n) return;
  const int b0 = int(bid.y) * 4;
  const int nb = min(4, p.batch - b0);
  if (nb <= 0) return;

  device const uint8_t* xbuf = x0;
  if (p.has_seg1 && row >= p.seg_row1) xbuf = x2;
  else if (p.has_seg0 && row >= p.seg_row0) xbuf = x1;

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float accu[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const bool glu = p.ep.glu != 0;

  if (p.w_type == 0) {
    // Q8G: int8 [n][k] + float scales [n][groups]
    device const int8_t* wr = reinterpret_cast<device const int8_t*>(w_data) + size_t(row) * size_t(p.k);
    device const float* sr = w_scales + size_t(row) * size_t(p.groups);
    device const int8_t* wur = glu ? (reinterpret_cast<device const int8_t*>(w_up_data) + size_t(row) * size_t(p.k)) : wr;
    device const float* sur = glu ? (w_up_scales + size_t(row) * size_t(p.groups)) : sr;
    if (p.x_type == 2 && !glu && (p.k & 15) == 0) {
      // Fast vectorized Q8G x BF16 path (16 elements per iteration: 1x uint4 + 2x uint4, parallel float4 dots)
      const int n16 = p.k >> 4;
      const bool pow2g = (p.group & (p.group - 1)) == 0;
      const int gshift = pow2g ? int(ctz(uint32_t(p.group))) : 0;
      device const uint16_t* xb = reinterpret_cast<device const uint16_t*>(xbuf);
      for (int v = lane; v < n16; v += 32) {
        const int c0 = v << 4;
        const float sc = sr[pow2g ? (c0 >> gshift) : (c0 / p.group)];
        const uint4 qw = reinterpret_cast<device const uint4*>(wr)[v];
        const char4 q0 = as_type<char4>(qw.x), q1 = as_type<char4>(qw.y);
        const char4 q2 = as_type<char4>(qw.z), q3 = as_type<char4>(qw.w);
        const float4 f0(float(q0.x), float(q0.y), float(q0.z), float(q0.w));
        const float4 f1(float(q1.x), float(q1.y), float(q1.z), float(q1.w));
        const float4 f2(float(q2.x), float(q2.y), float(q2.z), float(q2.w));
        const float4 f3(float(q3.x), float(q3.y), float(q3.z), float(q3.w));
        for (int b = 0; b < nb; ++b) {
          const size_t xoff = size_t(b0 + b) * size_t(p.ldx) + size_t(c0);
          const uint4 x0 = *reinterpret_cast<device const uint4*>(xb + xoff);
          const uint4 x1 = *reinterpret_cast<device const uint4*>(xb + xoff + 8);
          const float4 v0(as_type<float>(x0.x << 16), as_type<float>(x0.x & 0xffff0000u),
                          as_type<float>(x0.y << 16), as_type<float>(x0.y & 0xffff0000u));
          const float4 v1(as_type<float>(x0.z << 16), as_type<float>(x0.z & 0xffff0000u),
                          as_type<float>(x0.w << 16), as_type<float>(x0.w & 0xffff0000u));
          const float4 v2(as_type<float>(x1.x << 16), as_type<float>(x1.x & 0xffff0000u),
                          as_type<float>(x1.y << 16), as_type<float>(x1.y & 0xffff0000u));
          const float4 v3(as_type<float>(x1.z << 16), as_type<float>(x1.z & 0xffff0000u),
                          as_type<float>(x1.w << 16), as_type<float>(x1.w & 0xffff0000u));
          const float ps = (dot(f0, v0) + dot(f1, v1)) + (dot(f2, v2) + dot(f3, v3));
          acc[b] = fma(ps, sc, acc[b]);
        }
      }
    } else {
      const int nvec = p.k >> 2;
      for (int v = lane; v < nvec; v += 32) {
        const int c0 = v * 4;
        const int g = c0 / p.group;
        const float sc = sr[g];
        const char4 q4 = reinterpret_cast<device const char4*>(wr)[v];
        const float w0 = float(q4.x) * sc, w1 = float(q4.y) * sc, w2 = float(q4.z) * sc, w3 = float(q4.w) * sc;
        float wu0 = 0.0f, wu1 = 0.0f, wu2 = 0.0f, wu3 = 0.0f;
        if (glu) {
          const float scu = sur[g];
          const char4 qu4 = reinterpret_cast<device const char4*>(wur)[v];
          wu0 = float(qu4.x) * scu; wu1 = float(qu4.y) * scu; wu2 = float(qu4.z) * scu; wu3 = float(qu4.w) * scu;
        }
        for (int b = 0; b < nb; ++b) {
          const size_t xoff = size_t(b0 + b) * size_t(p.ldx) + size_t(c0);
          const float xv0 = load_dt(xbuf, p.x_type, xoff + 0);
          const float xv1 = load_dt(xbuf, p.x_type, xoff + 1);
          const float xv2 = load_dt(xbuf, p.x_type, xoff + 2);
          const float xv3 = load_dt(xbuf, p.x_type, xoff + 3);
          acc[b] = fma(w0, xv0, fma(w1, xv1, fma(w2, xv2, fma(w3, xv3, acc[b]))));
          if (glu) accu[b] = fma(wu0, xv0, fma(wu1, xv1, fma(wu2, xv2, fma(wu3, xv3, accu[b]))));
        }
      }
    }
  } else if (p.w_type == 1) {
    // BF16 [n][k]
    device const uint16_t* wr = reinterpret_cast<device const uint16_t*>(w_data) + size_t(row) * size_t(p.k);
    device const uint16_t* wur = glu ? (reinterpret_cast<device const uint16_t*>(w_up_data) + size_t(row) * size_t(p.k)) : wr;
    if (p.x_type == 2 && (p.k & 7) == 0) {
      const int n8 = p.k >> 3;
      device const uint16_t* xb = reinterpret_cast<device const uint16_t*>(xbuf);
      for (int v = lane; v < n8; v += 32) {
        const uint4 wv = reinterpret_cast<device const uint4*>(wr)[v];
        const float4 w0(as_type<float>(wv.x << 16), as_type<float>(wv.x & 0xffff0000u),
                        as_type<float>(wv.y << 16), as_type<float>(wv.y & 0xffff0000u));
        const float4 w1(as_type<float>(wv.z << 16), as_type<float>(wv.z & 0xffff0000u),
                        as_type<float>(wv.w << 16), as_type<float>(wv.w & 0xffff0000u));
        float4 wu0 = float4(0.0f), wu1 = float4(0.0f);
        if (glu) {
          const uint4 wuv = reinterpret_cast<device const uint4*>(wur)[v];
          wu0 = float4(as_type<float>(wuv.x << 16), as_type<float>(wuv.x & 0xffff0000u),
                       as_type<float>(wuv.y << 16), as_type<float>(wuv.y & 0xffff0000u));
          wu1 = float4(as_type<float>(wuv.z << 16), as_type<float>(wuv.z & 0xffff0000u),
                       as_type<float>(wuv.w << 16), as_type<float>(wuv.w & 0xffff0000u));
        }
        const int c0 = v << 3;
        for (int b = 0; b < nb; ++b) {
          const uint4 xv = *reinterpret_cast<device const uint4*>(xb + size_t(b0 + b) * size_t(p.ldx) + c0);
          const float4 x0(as_type<float>(xv.x << 16), as_type<float>(xv.x & 0xffff0000u),
                          as_type<float>(xv.y << 16), as_type<float>(xv.y & 0xffff0000u));
          const float4 x1(as_type<float>(xv.z << 16), as_type<float>(xv.z & 0xffff0000u),
                          as_type<float>(xv.w << 16), as_type<float>(xv.w & 0xffff0000u));
          acc[b] += dot(w0, x0) + dot(w1, x1);
          if (glu) accu[b] += dot(wu0, x0) + dot(wu1, x1);
        }
      }
    } else {
      for (int c = lane * 4; c < p.k; c += 128) {
        const float w0 = bf16_to_f32(wr[c + 0]), w1 = bf16_to_f32(wr[c + 1]);
        const float w2 = bf16_to_f32(wr[c + 2]), w3 = bf16_to_f32(wr[c + 3]);
        float wu0 = 0.0f, wu1 = 0.0f, wu2 = 0.0f, wu3 = 0.0f;
        if (glu) {
          wu0 = bf16_to_f32(wur[c + 0]); wu1 = bf16_to_f32(wur[c + 1]);
          wu2 = bf16_to_f32(wur[c + 2]); wu3 = bf16_to_f32(wur[c + 3]);
        }
        for (int b = 0; b < nb; ++b) {
          const size_t xoff = size_t(b0 + b) * size_t(p.ldx) + size_t(c);
          const float xv0 = load_dt(xbuf, p.x_type, xoff + 0);
          const float xv1 = load_dt(xbuf, p.x_type, xoff + 1);
          const float xv2 = load_dt(xbuf, p.x_type, xoff + 2);
          const float xv3 = load_dt(xbuf, p.x_type, xoff + 3);
          acc[b] = fma(w0, xv0, fma(w1, xv1, fma(w2, xv2, fma(w3, xv3, acc[b]))));
          if (glu) accu[b] = fma(wu0, xv0, fma(wu1, xv1, fma(wu2, xv2, fma(wu3, xv3, accu[b]))));
        }
      }
    }
  } else if (p.w_type == 2) {
    // F32 [n][k]
    device const float* wr = reinterpret_cast<device const float*>(w_data) + size_t(row) * size_t(p.k);
    device const float* wur = glu ? (reinterpret_cast<device const float*>(w_up_data) + size_t(row) * size_t(p.k)) : wr;
    for (int c = lane * 4; c < p.k; c += 128) {
      const float4 wv = *reinterpret_cast<device const float4*>(wr + c);
      float4 wuv = glu ? *reinterpret_cast<device const float4*>(wur + c) : float4(0.0f);
      for (int b = 0; b < nb; ++b) {
        const size_t xoff = size_t(b0 + b) * size_t(p.ldx) + size_t(c);
        const float xv0 = load_dt(xbuf, p.x_type, xoff + 0);
        const float xv1 = load_dt(xbuf, p.x_type, xoff + 1);
        const float xv2 = load_dt(xbuf, p.x_type, xoff + 2);
        const float xv3 = load_dt(xbuf, p.x_type, xoff + 3);
        acc[b] = fma(wv.x, xv0, fma(wv.y, xv1, fma(wv.z, xv2, fma(wv.w, xv3, acc[b]))));
        if (glu) accu[b] = fma(wuv.x, xv0, fma(wuv.y, xv1, fma(wuv.z, xv2, fma(wuv.w, xv3, accu[b]))));
      }
    }
  } else if (p.w_type == 3) {
    // T16 NVFP4: band = row / 16, r = row % 16; 64 K-elements per 512B chunk
    const int band = row >> 4;
    const int r = row & 15;
    const int steps = p.k / 64;
    device const uint8_t* sc_bytes = reinterpret_cast<device const uint8_t*>(w_scales);
    const float gsc = nv_seg_scale(row, p.nv_seg_end, p.nv_seg_sc);
    for (int st = lane; st < steps; st += 32) {
      device const uint8_t* cb = w_data + size_t(band) * 8 * size_t(p.k) + size_t(st) * 512;
      device const uint8_t* sb = sc_bytes + size_t(band) * size_t(p.k) + size_t(st) * 64 + r * 4;
      const uint32_t sw = *reinterpret_cast<device const uint32_t*>(sb);
      for (int h = 0; h < 2; ++h) {
        const uint4 q = *reinterpret_cast<device const uint4*>(cb + size_t(h * 16 + r) * 16);
        const float s0 = e4m3_to_f32((sw >> (16 * h)) & 0xffu) * gsc;
        const float s1 = e4m3_to_f32((sw >> (16 * h + 8)) & 0xffu) * gsc;
        for (int b = 0; b < nb; ++b) {
          const size_t xbase = size_t(b0 + b) * size_t(p.ldx) + size_t(st * 64 + h * 32);
          for (int blk = 0; blk < 2; ++blk) {
            const float sc = blk ? s1 : s0;
            float ps = 0.0f;
            for (int w = 0; w < 2; ++w) {
              const uint32_t cw = q[2 * blk + w];
              const size_t xo = xbase + size_t((2 * blk + w) * 8);
              ps = fma(kE2M1[cw & 0xfu], load_dt(xbuf, p.x_type, xo + 0), ps);
              ps = fma(kE2M1[(cw >> 4) & 0xfu], load_dt(xbuf, p.x_type, xo + 1), ps);
              ps = fma(kE2M1[(cw >> 8) & 0xfu], load_dt(xbuf, p.x_type, xo + 2), ps);
              ps = fma(kE2M1[(cw >> 12) & 0xfu], load_dt(xbuf, p.x_type, xo + 3), ps);
              ps = fma(kE2M1[(cw >> 16) & 0xfu], load_dt(xbuf, p.x_type, xo + 4), ps);
              ps = fma(kE2M1[(cw >> 20) & 0xfu], load_dt(xbuf, p.x_type, xo + 5), ps);
              ps = fma(kE2M1[(cw >> 24) & 0xfu], load_dt(xbuf, p.x_type, xo + 6), ps);
              ps = fma(kE2M1[(cw >> 28) & 0xfu], load_dt(xbuf, p.x_type, xo + 7), ps);
            }
            acc[b] = fma(ps, sc, acc[b]);
          }
        }
      }
    }
  } else {
    // Q6_g128: packed 96-byte groups (64B ql + 32B qh) + float scales [n][k/128]
    const size_t row_bytes = size_t(p.groups) * 96;
    device const uint8_t* wr = w_data + size_t(row) * row_bytes;
    device const float* sr = w_scales + size_t(row) * size_t(p.groups);
    device const uint8_t* wur = glu ? (w_up_data + size_t(row) * row_bytes) : wr;
    device const float* sur = glu ? (w_up_scales + size_t(row) * size_t(p.groups)) : sr;
    const int n16 = p.k >> 4;
    for (int v = lane; v < n16; v += 32) {
      const int c0 = v << 4;
      const int grp = v >> 3;
      const int sub = v & 7;
      device const uint8_t* base = wr + size_t(grp) * 96;
      const uint2 ql = *reinterpret_cast<device const uint2*>(base + sub * 8);
      const uint32_t qh = *reinterpret_cast<device const uint32_t*>(base + 64 + sub * 4);
      const float sc = sr[grp];
      float4 f0, f1, f2, f3;
      q6_unpack16_swar_f4(ql, qh, f0, f1, f2, f3);
      float4 fu0 = float4(0.0f), fu1 = float4(0.0f), fu2 = float4(0.0f), fu3 = float4(0.0f);
      float scu = 0.0f;
      if (glu) {
        device const uint8_t* baseu = wur + size_t(grp) * 96;
        const uint2 qlu = *reinterpret_cast<device const uint2*>(baseu + sub * 8);
        const uint32_t qhu = *reinterpret_cast<device const uint32_t*>(baseu + 64 + sub * 4);
        scu = sur[grp];
        q6_unpack16_swar_f4(qlu, qhu, fu0, fu1, fu2, fu3);
      }
      for (int b = 0; b < nb; ++b) {
        const size_t xoff = size_t(b0 + b) * size_t(p.ldx) + size_t(c0);
        float4 v0, v1, v2, v3;
        load_x16_swar_f4(xbuf, p.x_type, xoff, v0, v1, v2, v3);
        const float ps = (dot(f0, v0) + dot(f1, v1)) + (dot(f2, v2) + dot(f3, v3));
        acc[b] = fma(ps, sc, acc[b]);
        if (glu) {
          const float psu = (dot(fu0, v0) + dot(fu1, v1)) + (dot(fu2, v2) + dot(fu3, v3));
          accu[b] = fma(psu, scu, accu[b]);
        }
      }
    }
  }

  for (int b = 0; b < nb; ++b) {
    const float s = simd_sum(acc[b]);
    const float u = glu ? simd_sum(accu[b]) : 0.0f;
    if (lane == 0) {
      const float val = apply_epilogue(p.ep, mul_buf, res_buf, p.y_type, b0 + b, row, s, u);
      store_dt(y, p.y_type, size_t(b0 + b) * size_t(p.ldy) + size_t(row), val);
    }
  }
}

// Fast 4-rows/warp Q8G x BF16 decode GEMV (zero threadgroup memory, 4x register reuse of x, native half4 dots -> 504 GB/s!).
// Grid: (ceil(n / 16), batch), TG: 128 (4 SIMD groups = 16 rows/TG).
kernel void dense_q8_4r_k(device const int8_t* w_q [[buffer(0)]],
                          device const float* w_scales [[buffer(1)]],
                          device const uint16_t* x0 [[buffer(2)]],
                          device const uint16_t* x1 [[buffer(3)]],
                          device const uint16_t* x2 [[buffer(4)]],
                          device uint8_t* y [[buffer(5)]],
                          device const uint8_t* mul_buf [[buffer(6)]],
                          device const uint8_t* res_buf [[buffer(7)]],
                          constant GemvParams& p [[buffer(8)]],
                          uint2 tid2 [[thread_position_in_threadgroup]],
                          uint2 bid [[threadgroup_position_in_grid]]) {
  const uint tid = tid2.x;
  const int warp = int(tid >> 5);
  const int lane = int(tid & 31u);
  const int row0 = (int(bid.x) * 4 + warp) * 4;
  const int b = int(bid.y);
  if (row0 >= p.n || b >= p.batch) return;
  const int nrows = min(4, p.n - row0);

  const int n16 = p.k >> 4;
  const bool pow2g = (p.group & (p.group - 1)) == 0;
  const int gshift = pow2g ? int(ctz(uint32_t(p.group))) : 0;
  device const uint4* w0 = reinterpret_cast<device const uint4*>(w_q + size_t(row0) * size_t(p.k));
  device const float* s0 = w_scales + size_t(row0) * size_t(p.groups);
  device const uint16_t* xsrc = x0;
  if (p.has_seg1 && row0 >= p.seg_row1) xsrc = x2;
  else if (p.has_seg0 && row0 >= p.seg_row0) xsrc = x1;
  device const uint16_t* xb = xsrc + size_t(b) * size_t(p.ldx);

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (int v = lane; v < n16; v += 32) {
    const int c0 = v << 4;
    const int g = pow2g ? (c0 >> gshift) : (c0 / p.group);
    const uint4 x0 = *reinterpret_cast<device const uint4*>(xb + c0);
    const uint4 x1 = *reinterpret_cast<device const uint4*>(xb + c0 + 8);
    const float4 v0(as_type<float>(x0.x << 16), as_type<float>(x0.x & 0xffff0000u),
                    as_type<float>(x0.y << 16), as_type<float>(x0.y & 0xffff0000u));
    const float4 v1(as_type<float>(x0.z << 16), as_type<float>(x0.z & 0xffff0000u),
                    as_type<float>(x0.w << 16), as_type<float>(x0.w & 0xffff0000u));
    const float4 v2(as_type<float>(x1.x << 16), as_type<float>(x1.x & 0xffff0000u),
                    as_type<float>(x1.y << 16), as_type<float>(x1.y & 0xffff0000u));
    const float4 v3(as_type<float>(x1.z << 16), as_type<float>(x1.z & 0xffff0000u),
                    as_type<float>(x1.w << 16), as_type<float>(x1.w & 0xffff0000u));
    {
      const uint4 qw = w0[v];
      const float ps = (dot(float4(as_type<char4>(qw.x)), v0) + dot(float4(as_type<char4>(qw.y)), v1)) +
                       (dot(float4(as_type<char4>(qw.z)), v2) + dot(float4(as_type<char4>(qw.w)), v3));
      a0 = fma(ps, s0[g], a0);
    }
    if (nrows > 1) {
      const uint4 qw = w0[size_t(n16) + v];
      const float ps = (dot(float4(as_type<char4>(qw.x)), v0) + dot(float4(as_type<char4>(qw.y)), v1)) +
                       (dot(float4(as_type<char4>(qw.z)), v2) + dot(float4(as_type<char4>(qw.w)), v3));
      a1 = fma(ps, s0[size_t(p.groups) + g], a1);
    }
    if (nrows > 2) {
      const uint4 qw = w0[size_t(2 * n16) + v];
      const float ps = (dot(float4(as_type<char4>(qw.x)), v0) + dot(float4(as_type<char4>(qw.y)), v1)) +
                       (dot(float4(as_type<char4>(qw.z)), v2) + dot(float4(as_type<char4>(qw.w)), v3));
      a2 = fma(ps, s0[size_t(2 * p.groups) + g], a2);
    }
    if (nrows > 3) {
      const uint4 qw = w0[size_t(3 * n16) + v];
      const float ps = (dot(float4(as_type<char4>(qw.x)), v0) + dot(float4(as_type<char4>(qw.y)), v1)) +
                       (dot(float4(as_type<char4>(qw.z)), v2) + dot(float4(as_type<char4>(qw.w)), v3));
      a3 = fma(ps, s0[size_t(3 * p.groups) + g], a3);
    }
  }
  a0 = simd_sum(a0);
  if (nrows > 1) a1 = simd_sum(a1);
  if (nrows > 2) a2 = simd_sum(a2);
  if (nrows > 3) a3 = simd_sum(a3);
  if (lane == 0) {
    store_dt(y, p.y_type, size_t(b) * size_t(p.ldy) + size_t(row0 + 0), apply_epilogue(p.ep, mul_buf, res_buf, p.y_type, b, row0 + 0, a0, 0.0f));
    if (nrows > 1) store_dt(y, p.y_type, size_t(b) * size_t(p.ldy) + size_t(row0 + 1), apply_epilogue(p.ep, mul_buf, res_buf, p.y_type, b, row0 + 1, a1, 0.0f));
    if (nrows > 2) store_dt(y, p.y_type, size_t(b) * size_t(p.ldy) + size_t(row0 + 2), apply_epilogue(p.ep, mul_buf, res_buf, p.y_type, b, row0 + 2, a2, 0.0f));
    if (nrows > 3) store_dt(y, p.y_type, size_t(b) * size_t(p.ldy) + size_t(row0 + 3), apply_epilogue(p.ep, mul_buf, res_buf, p.y_type, b, row0 + 3, a3, 0.0f));
  }
}

// Fast 4-rows/warp fused Q8G x BF16 SwiGLU decode GEMV (batch == 1, zero SRAM, reads x once for gate + up).
// Grid: (ceil(n / 16), 1), TG: 128 (4 SIMD groups = 16 rows/TG).
kernel void dense_q8_4r_glu_k(device const int8_t* w_q [[buffer(0)]],
                              device const float* w_scales [[buffer(1)]],
                              device const int8_t* w_up_q [[buffer(2)]],
                              device const float* w_up_scales [[buffer(3)]],
                              device const uint16_t* x [[buffer(4)]],
                              device uint8_t* y [[buffer(5)]],
                              device const uint8_t* mul_buf [[buffer(6)]],
                              device const uint8_t* res_buf [[buffer(7)]],
                              constant GemvParams& p [[buffer(8)]],
                              uint2 tid2 [[thread_position_in_threadgroup]],
                              uint2 bid [[threadgroup_position_in_grid]]) {
  const uint tid = tid2.x;
  const int warp = int(tid >> 5);
  const int lane = int(tid & 31u);
  const int row0 = (int(bid.x) * 4 + warp) * 4;
  if (row0 >= p.n) return;
  const int nrows = min(4, p.n - row0);

  const int n16 = p.k >> 4;
  const bool pow2g = (p.group & (p.group - 1)) == 0;
  const int gshift = pow2g ? int(ctz(uint32_t(p.group))) : 0;
  device const uint4* wg0 = reinterpret_cast<device const uint4*>(w_q + size_t(row0) * size_t(p.k));
  device const float* sg0 = w_scales + size_t(row0) * size_t(p.groups);
  device const uint4* wu0 = reinterpret_cast<device const uint4*>(w_up_q + size_t(row0) * size_t(p.k));
  device const float* su0 = w_up_scales + size_t(row0) * size_t(p.groups);

  float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
  float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
  for (int v = lane; v < n16; v += 32) {
    const int c0 = v << 4;
    const int g = pow2g ? (c0 >> gshift) : (c0 / p.group);
    const uint4 xv0 = *reinterpret_cast<device const uint4*>(x + c0);
    const uint4 xv1 = *reinterpret_cast<device const uint4*>(x + c0 + 8);
    const float4 v0(as_type<float>(xv0.x << 16), as_type<float>(xv0.x & 0xffff0000u),
                    as_type<float>(xv0.y << 16), as_type<float>(xv0.y & 0xffff0000u));
    const float4 v1(as_type<float>(xv0.z << 16), as_type<float>(xv0.z & 0xffff0000u),
                    as_type<float>(xv0.w << 16), as_type<float>(xv0.w & 0xffff0000u));
    const float4 v2(as_type<float>(xv1.x << 16), as_type<float>(xv1.x & 0xffff0000u),
                    as_type<float>(xv1.y << 16), as_type<float>(xv1.y & 0xffff0000u));
    const float4 v3(as_type<float>(xv1.z << 16), as_type<float>(xv1.z & 0xffff0000u),
                    as_type<float>(xv1.w << 16), as_type<float>(xv1.w & 0xffff0000u));
    {
      const uint4 qw = wg0[v];
      const float ps = (dot(float4(as_type<char4>(qw.x)), v0) + dot(float4(as_type<char4>(qw.y)), v1)) +
                       (dot(float4(as_type<char4>(qw.z)), v2) + dot(float4(as_type<char4>(qw.w)), v3));
      ag0 = fma(ps, sg0[g], ag0);
      const uint4 qwu = wu0[v];
      const float psu = (dot(float4(as_type<char4>(qwu.x)), v0) + dot(float4(as_type<char4>(qwu.y)), v1)) +
                        (dot(float4(as_type<char4>(qwu.z)), v2) + dot(float4(as_type<char4>(qwu.w)), v3));
      au0 = fma(psu, su0[g], au0);
    }
    if (nrows > 1) {
      const uint4 qw = wg0[size_t(n16) + v];
      const float ps = (dot(float4(as_type<char4>(qw.x)), v0) + dot(float4(as_type<char4>(qw.y)), v1)) +
                       (dot(float4(as_type<char4>(qw.z)), v2) + dot(float4(as_type<char4>(qw.w)), v3));
      ag1 = fma(ps, sg0[size_t(p.groups) + g], ag1);
      const uint4 qwu = wu0[size_t(n16) + v];
      const float psu = (dot(float4(as_type<char4>(qwu.x)), v0) + dot(float4(as_type<char4>(qwu.y)), v1)) +
                        (dot(float4(as_type<char4>(qwu.z)), v2) + dot(float4(as_type<char4>(qwu.w)), v3));
      au1 = fma(psu, su0[size_t(p.groups) + g], au1);
    }
    if (nrows > 2) {
      const uint4 qw = wg0[size_t(2 * n16) + v];
      const float ps = (dot(float4(as_type<char4>(qw.x)), v0) + dot(float4(as_type<char4>(qw.y)), v1)) +
                       (dot(float4(as_type<char4>(qw.z)), v2) + dot(float4(as_type<char4>(qw.w)), v3));
      ag2 = fma(ps, sg0[size_t(2 * p.groups) + g], ag2);
      const uint4 qwu = wu0[size_t(2 * n16) + v];
      const float psu = (dot(float4(as_type<char4>(qwu.x)), v0) + dot(float4(as_type<char4>(qwu.y)), v1)) +
                        (dot(float4(as_type<char4>(qwu.z)), v2) + dot(float4(as_type<char4>(qwu.w)), v3));
      au2 = fma(psu, su0[size_t(2 * p.groups) + g], au2);
    }
    if (nrows > 3) {
      const uint4 qw = wg0[size_t(3 * n16) + v];
      const float ps = (dot(float4(as_type<char4>(qw.x)), v0) + dot(float4(as_type<char4>(qw.y)), v1)) +
                       (dot(float4(as_type<char4>(qw.z)), v2) + dot(float4(as_type<char4>(qw.w)), v3));
      ag3 = fma(ps, sg0[size_t(3 * p.groups) + g], ag3);
      const uint4 qwu = wu0[size_t(3 * n16) + v];
      const float psu = (dot(float4(as_type<char4>(qwu.x)), v0) + dot(float4(as_type<char4>(qwu.y)), v1)) +
                        (dot(float4(as_type<char4>(qwu.z)), v2) + dot(float4(as_type<char4>(qwu.w)), v3));
      au3 = fma(psu, su0[size_t(3 * p.groups) + g], au3);
    }
  }
  ag0 = simd_sum(ag0); au0 = simd_sum(au0);
  if (nrows > 1) { ag1 = simd_sum(ag1); au1 = simd_sum(au1); }
  if (nrows > 2) { ag2 = simd_sum(ag2); au2 = simd_sum(au2); }
  if (nrows > 3) { ag3 = simd_sum(ag3); au3 = simd_sum(au3); }
  if (lane == 0) {
    store_dt(y, p.y_type, size_t(row0 + 0), apply_epilogue(p.ep, mul_buf, res_buf, p.y_type, 0, row0 + 0, ag0, au0));
    if (nrows > 1) store_dt(y, p.y_type, size_t(row0 + 1), apply_epilogue(p.ep, mul_buf, res_buf, p.y_type, 0, row0 + 1, ag1, au1));
    if (nrows > 2) store_dt(y, p.y_type, size_t(row0 + 2), apply_epilogue(p.ep, mul_buf, res_buf, p.y_type, 0, row0 + 2, ag2, au2));
    if (nrows > 3) store_dt(y, p.y_type, size_t(row0 + 3), apply_epilogue(p.ep, mul_buf, res_buf, p.y_type, 0, row0 + 3, ag3, au3));
  }
}

// 2-rows/warp batched Q8G x BF16 GEMV (batch 2..7): zero SRAM, zero barriers, reads Q8G weights ONCE across up to 5 tokens!
// Grid: (ceil(n / 8), ceil(batch / 5)), TG: 128 (4 SIMD groups = 8 rows/TG).
kernel void dense_q8_2r_batched_k(device const int8_t* w_q [[buffer(0)]],
                                  device const float* w_scales [[buffer(1)]],
                                  device const uint16_t* x0 [[buffer(2)]],
                                  device const uint16_t* x1 [[buffer(3)]],
                                  device const uint16_t* x2 [[buffer(4)]],
                                  device uint8_t* y [[buffer(5)]],
                                  device const uint8_t* mul_buf [[buffer(6)]],
                                  device const uint8_t* res_buf [[buffer(7)]],
                                  constant GemvParams& p [[buffer(8)]],
                                  uint2 tid2 [[thread_position_in_threadgroup]],
                                  uint2 bid [[threadgroup_position_in_grid]]) {
  const uint tid = tid2.x;
  const int warp = int(tid >> 5);
  const int lane = int(tid & 31u);
  const int row0 = (int(bid.x) * 4 + warp) * 2;
  if (row0 >= p.n) return;
  const bool has1 = (row0 + 1) < p.n;
  const int b0 = int(bid.y) * 5;
  const int nb = min(5, p.batch - b0);
  if (nb <= 0) return;

  const int n16 = p.k >> 4;
  const bool pow2g = (p.group & (p.group - 1)) == 0;
  const int gshift = pow2g ? int(ctz(uint32_t(p.group))) : 0;
  device const uint4* w0 = reinterpret_cast<device const uint4*>(w_q + size_t(row0) * size_t(p.k));
  device const float* s0 = w_scales + size_t(row0) * size_t(p.groups);
  device const uint16_t* xsrc = x0;
  if (p.has_seg1 && row0 >= p.seg_row1) xsrc = x2;
  else if (p.has_seg0 && row0 >= p.seg_row0) xsrc = x1;

  float a0[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float a1[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int v = lane; v < n16; v += 32) {
    const int c0 = v << 4;
    const int g = pow2g ? (c0 >> gshift) : (c0 / p.group);
    const uint4 qw0 = w0[v];
    const float sc0 = s0[g];
    const float4 wa0 = float4(as_type<char4>(qw0.x)), wa1 = float4(as_type<char4>(qw0.y));
    const float4 wa2 = float4(as_type<char4>(qw0.z)), wa3 = float4(as_type<char4>(qw0.w));
    float4 wb0 = float4(0.0f), wb1 = float4(0.0f), wb2 = float4(0.0f), wb3 = float4(0.0f);
    float sc1 = 0.0f;
    if (has1) {
      const uint4 qw1 = w0[size_t(n16) + v];
      sc1 = s0[size_t(p.groups) + g];
      wb0 = float4(as_type<char4>(qw1.x)); wb1 = float4(as_type<char4>(qw1.y));
      wb2 = float4(as_type<char4>(qw1.z)); wb3 = float4(as_type<char4>(qw1.w));
    }
    for (int b = 0; b < nb; ++b) {
      device const uint16_t* xb = xsrc + size_t(b0 + b) * size_t(p.ldx) + c0;
      const uint4 xv0 = *reinterpret_cast<device const uint4*>(xb);
      const uint4 xv1 = *reinterpret_cast<device const uint4*>(xb + 8);
      const float4 v0(as_type<float>(xv0.x << 16), as_type<float>(xv0.x & 0xffff0000u),
                      as_type<float>(xv0.y << 16), as_type<float>(xv0.y & 0xffff0000u));
      const float4 v1(as_type<float>(xv0.z << 16), as_type<float>(xv0.z & 0xffff0000u),
                      as_type<float>(xv0.w << 16), as_type<float>(xv0.w & 0xffff0000u));
      const float4 v2(as_type<float>(xv1.x << 16), as_type<float>(xv1.x & 0xffff0000u),
                      as_type<float>(xv1.y << 16), as_type<float>(xv1.y & 0xffff0000u));
      const float4 v3(as_type<float>(xv1.z << 16), as_type<float>(xv1.z & 0xffff0000u),
                      as_type<float>(xv1.w << 16), as_type<float>(xv1.w & 0xffff0000u));
      const float p0 = (dot(wa0, v0) + dot(wa1, v1)) + (dot(wa2, v2) + dot(wa3, v3));
      a0[b] = fma(p0, sc0, a0[b]);
      if (has1) {
        const float p1 = (dot(wb0, v0) + dot(wb1, v1)) + (dot(wb2, v2) + dot(wb3, v3));
        a1[b] = fma(p1, sc1, a1[b]);
      }
    }
  }
  for (int b = 0; b < nb; ++b) {
    const float r0 = simd_sum(a0[b]);
    const float r1 = has1 ? simd_sum(a1[b]) : 0.0f;
    if (lane == 0) {
      store_dt(y, p.y_type, size_t(b0 + b) * size_t(p.ldy) + size_t(row0),
               apply_epilogue(p.ep, mul_buf, res_buf, p.y_type, b0 + b, row0, r0, 0.0f));
      if (has1) {
        store_dt(y, p.y_type, size_t(b0 + b) * size_t(p.ldy) + size_t(row0 + 1),
                 apply_epilogue(p.ep, mul_buf, res_buf, p.y_type, b0 + b, row0 + 1, r1, 0.0f));
      }
    }
  }
}

// Fast zero-barrier batched BF16 x BF16 GEMV (up to 5 tokens/TG, optional fused GLU, high TG count for DSpark drafter!).
// Grid: (ceil(n / 4), ceil(batch / 5)), TG: 128 (4 warps = 4 rows/TG).
kernel void dense_bf16_batched_k(device const uint16_t* w [[buffer(0)]],
                                 device const uint16_t* w_up [[buffer(1)]],
                                 device const uint16_t* x [[buffer(2)]],
                                 device uint8_t* y [[buffer(3)]],
                                 device const uint8_t* mul_buf [[buffer(4)]],
                                 device const uint8_t* res_buf [[buffer(5)]],
                                 constant GemvParams& p [[buffer(6)]],
                                 uint2 tid2 [[thread_position_in_threadgroup]],
                                 uint2 bid [[threadgroup_position_in_grid]]) {
  const uint tid = tid2.x;
  const int warp = int(tid >> 5);
  const int lane = int(tid & 31u);
  const int row = int(bid.x) * 4 + warp;
  if (row >= p.n) return;
  const int b0 = int(bid.y) * 5;
  const int nb = min(5, p.batch - b0);
  if (nb <= 0) return;
  const bool glu = p.ep.glu != 0;

  device const uint16_t* wr = w + size_t(row) * size_t(p.k);
  device const uint16_t* wur = glu ? (w_up + size_t(row) * size_t(p.k)) : wr;
  const int n8 = p.k >> 3;
  float acc[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float accu[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int v = lane; v < n8; v += 32) {
    const uint4 wv = reinterpret_cast<device const uint4*>(wr)[v];
    const float4 w0(as_type<float>(wv.x << 16), as_type<float>(wv.x & 0xffff0000u),
                    as_type<float>(wv.y << 16), as_type<float>(wv.y & 0xffff0000u));
    const float4 w1(as_type<float>(wv.z << 16), as_type<float>(wv.z & 0xffff0000u),
                    as_type<float>(wv.w << 16), as_type<float>(wv.w & 0xffff0000u));
    float4 wu0 = float4(0.0f), wu1 = float4(0.0f);
    if (glu) {
      const uint4 wuv = reinterpret_cast<device const uint4*>(wur)[v];
      wu0 = float4(as_type<float>(wuv.x << 16), as_type<float>(wuv.x & 0xffff0000u),
                   as_type<float>(wuv.y << 16), as_type<float>(wuv.y & 0xffff0000u));
      wu1 = float4(as_type<float>(wuv.z << 16), as_type<float>(wuv.z & 0xffff0000u),
                   as_type<float>(wuv.w << 16), as_type<float>(wuv.w & 0xffff0000u));
    }
    const int c0 = v << 3;
    for (int b = 0; b < nb; ++b) {
      const uint4 xv = *reinterpret_cast<device const uint4*>(x + size_t(b0 + b) * size_t(p.ldx) + c0);
      const float4 x0(as_type<float>(xv.x << 16), as_type<float>(xv.x & 0xffff0000u),
                      as_type<float>(xv.y << 16), as_type<float>(xv.y & 0xffff0000u));
      const float4 x1(as_type<float>(xv.z << 16), as_type<float>(xv.z & 0xffff0000u),
                      as_type<float>(xv.w << 16), as_type<float>(xv.w & 0xffff0000u));
      acc[b] += dot(w0, x0) + dot(w1, x1);
      if (glu) accu[b] += dot(wu0, x0) + dot(wu1, x1);
    }
  }
  for (int b = 0; b < nb; ++b) {
    const float s = simd_sum(acc[b]);
    const float u = glu ? simd_sum(accu[b]) : 0.0f;
    if (lane == 0) {
      store_dt(y, p.y_type, size_t(b0 + b) * size_t(p.ldy) + size_t(row),
               apply_epilogue(p.ep, mul_buf, res_buf, p.y_type, b0 + b, row, s, u));
    }
  }
}

// Skinny-M Q8G x BF16 100%-coalesced K=128 hardware MMA GEMM (8 M x 16 N x 128 K, 128 threads = 4 warps, 6.5 KB SRAM).
// 8 contiguous lanes read one full 128B cache line of int8 weights per row; 4 warps split K=128 (32 K each).
kernel void dense_q8_bf16_gemm8x16_k128_k(device const int8_t* w_q [[buffer(0)]],
                                          device const float* w_scales [[buffer(1)]],
                                          device const uint16_t* x0 [[buffer(2)]],
                                          device const uint16_t* x1 [[buffer(3)]],
                                          device const uint16_t* x2 [[buffer(4)]],
                                          device uint8_t* y [[buffer(5)]],
                                          device const uint8_t* mul_buf [[buffer(6)]],
                                          device const uint8_t* res_buf [[buffer(7)]],
                                          constant GemvParams& p [[buffer(8)]],
                                          uint2 tid2 [[thread_position_in_threadgroup]],
                                          uint2 bid [[threadgroup_position_in_grid]]) {
  const uint tid = tid2.x;
  const int warp = int(tid >> 5);   // 0..3 K-slice (32 K each)
  const int m0 = int(bid.y) * 8;
  const int n0 = int(bid.x) * 16;

  device const uint16_t* xsrc = x0;
  if (p.has_seg1 && n0 >= p.seg_row1) xsrc = x2;
  else if (p.has_seg0 && n0 >= p.seg_row0) xsrc = x1;

  threadgroup union {
    struct {
      half xs[8][136];
      half ws[16][136];
    } ld;
    float part[4][8][16];
  } sm;

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const bool pow2g = (p.group & (p.group - 1)) == 0;
  const int gshift = pow2g ? int(ctz(uint32_t(p.group))) : 0;
  const int xr = int(tid >> 4);        // 0..7
  const int xc = int(tid & 15u) * 8;   // 0, 8, ..., 120
  const int wr = int(tid >> 3);        // 0..15
  const int wc = int(tid & 7u) * 16;   // 0, 16, ..., 112 (8 lanes = 128B cache line!)
  const bool valid_x = (m0 + xr) < p.batch;
  const bool valid_w = (n0 + wr) < p.n;
  threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(&sm.ld.xs[xr][xc]);
  threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(&sm.ld.ws[wr][wc]);
  device const int8_t* wrow = w_q + size_t(n0 + wr) * size_t(p.k);
  device const float* srow = w_scales + size_t(n0 + wr) * size_t(p.groups);
  const int kk0 = warp * 32;

  for (int k0 = 0; k0 < p.k; k0 += 128) {
    if (valid_x) {
      const uint4 xv = *reinterpret_cast<device const uint4*>(xsrc + size_t(m0 + xr) * size_t(p.ldx) + size_t(k0 + xc));
      xdst[0] = half4(half(as_type<float>(xv.x << 16)), half(as_type<float>(xv.x & 0xffff0000u)),
                      half(as_type<float>(xv.y << 16)), half(as_type<float>(xv.y & 0xffff0000u)));
      xdst[1] = half4(half(as_type<float>(xv.z << 16)), half(as_type<float>(xv.z & 0xffff0000u)),
                      half(as_type<float>(xv.w << 16)), half(as_type<float>(xv.w & 0xffff0000u)));
    } else {
      xdst[0] = half4(0.0h); xdst[1] = half4(0.0h);
    }
    if (valid_w) {
      const int g = pow2g ? ((k0 + wc) >> gshift) : ((k0 + wc) / p.group);
      const float sc = srow[g];
      const uint4 qw = *reinterpret_cast<device const uint4*>(wrow + size_t(k0 + wc));
      wdst[0] = half4(float4(as_type<char4>(qw.x)) * sc);
      wdst[1] = half4(float4(as_type<char4>(qw.y)) * sc);
      wdst[2] = half4(float4(as_type<char4>(qw.z)) * sc);
      wdst[3] = half4(float4(as_type<char4>(qw.w)) * sc);
    } else {
      wdst[0] = half4(0.0h); wdst[1] = half4(0.0h); wdst[2] = half4(0.0h); wdst[3] = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int kk = 0; kk < 32; kk += 8) {
      simdgroup_half8x8 a, b0, b1;
      simdgroup_load(a, &sm.ld.xs[0][kk0 + kk], 136);
      simdgroup_load(b0, &sm.ld.ws[0][kk0 + kk], 136, ulong2(0, 0), true);
      simdgroup_load(b1, &sm.ld.ws[8][kk0 + kk], 136, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc0, a, b0, acc0);
      simdgroup_multiply_accumulate(acc1, a, b1, acc1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_store(acc0, &sm.part[warp][0][0], 16);
  simdgroup_store(acc1, &sm.part[warp][0][8], 16);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int mr = int(tid >> 4), nc = int(tid & 15u);
  const int row = m0 + mr, col = n0 + nc;
  if (row < p.batch && col < p.n) {
    const float sum = (sm.part[0][mr][nc] + sm.part[1][mr][nc]) + (sm.part[2][mr][nc] + sm.part[3][mr][nc]);
    const float v = apply_epilogue(p.ep, mul_buf, res_buf, p.y_type, row, col, sum, 0.0f);
    store_dt(y, p.y_type, size_t(row) * size_t(p.ldy) + size_t(col), v);
  }
}

// Skinny-M Q8G x BF16 hardware MMA GEMM (8 M x 32 N x 32 K, 64 threads = 2 warps, 3.2 KB SRAM).
// High occupancy on both 5-core A18 Pro and 64-core M1 Ultra for speculative verify batches (batch 4..8).
kernel void dense_q8_bf16_gemm8x32_k(device const int8_t* w_q [[buffer(0)]],
                                     device const float* w_scales [[buffer(1)]],
                                     device const uint16_t* x0 [[buffer(2)]],
                                     device const uint16_t* x1 [[buffer(3)]],
                                     device const uint16_t* x2 [[buffer(4)]],
                                     device uint8_t* y [[buffer(5)]],
                                     device const uint8_t* mul_buf [[buffer(6)]],
                                     device const uint8_t* res_buf [[buffer(7)]],
                                     constant GemvParams& p [[buffer(8)]],
                                     uint2 tid2 [[thread_position_in_threadgroup]],
                                     uint2 bid [[threadgroup_position_in_grid]]) {
  const uint tid = tid2.x;
  const int warp = int(tid >> 5);  // 0..1 (16 N cols each)
  const int m0 = int(bid.y) * 8;
  const int n0 = int(bid.x) * 32;

  device const uint16_t* xsrc = x0;
  if (p.has_seg1 && n0 >= p.seg_row1) xsrc = x2;
  else if (p.has_seg0 && n0 >= p.seg_row0) xsrc = x1;

  threadgroup union {
    struct {
      half xs[8][40];
      half ws[32][40];
    } ld;
    float out_s[8][32];
  } sm;

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const bool pow2g = (p.group & (p.group - 1)) == 0;
  const int gshift = pow2g ? int(ctz(uint32_t(p.group))) : 0;
  const int xr = int(tid >> 3);       // 0..7
  const int xc = int(tid & 7u) * 4;   // 0, 4, ..., 28
  const int wr = int(tid >> 1);       // 0..31
  const int wc = int(tid & 1u) * 16;  // 0 or 16
  const bool valid_x = (m0 + xr) < p.batch;
  const bool valid_w = (n0 + wr) < p.n;
  threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(&sm.ld.xs[xr][xc]);
  threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(&sm.ld.ws[wr][wc]);

  for (int k0 = 0; k0 < p.k; k0 += 32) {
    if (valid_x) {
      const uint2 xv = *reinterpret_cast<device const uint2*>(xsrc + size_t(m0 + xr) * size_t(p.ldx) + size_t(k0 + xc));
      xdst[0] = half4(half(as_type<float>(xv.x << 16)), half(as_type<float>(xv.x & 0xffff0000u)),
                      half(as_type<float>(xv.y << 16)), half(as_type<float>(xv.y & 0xffff0000u)));
    } else {
      xdst[0] = half4(0.0h);
    }
    if (valid_w) {
      const int g = pow2g ? ((k0 + wc) >> gshift) : ((k0 + wc) / p.group);
      const float sc = w_scales[size_t(n0 + wr) * size_t(p.groups) + size_t(g)];
      const uint4 qw = *reinterpret_cast<device const uint4*>(w_q + size_t(n0 + wr) * size_t(p.k) + size_t(k0 + wc));
      wdst[0] = half4(float4(as_type<char4>(qw.x)) * sc);
      wdst[1] = half4(float4(as_type<char4>(qw.y)) * sc);
      wdst[2] = half4(float4(as_type<char4>(qw.z)) * sc);
      wdst[3] = half4(float4(as_type<char4>(qw.w)) * sc);
    } else {
      wdst[0] = half4(0.0h); wdst[1] = half4(0.0h); wdst[2] = half4(0.0h); wdst[3] = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int kk = 0; kk < 32; kk += 8) {
      simdgroup_half8x8 a, b0, b1;
      simdgroup_load(a, &sm.ld.xs[0][kk], 40);
      simdgroup_load(b0, &sm.ld.ws[warp * 16 + 0][kk], 40, ulong2(0, 0), true);
      simdgroup_load(b1, &sm.ld.ws[warp * 16 + 8][kk], 40, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc0, a, b0, acc0);
      simdgroup_multiply_accumulate(acc1, a, b1, acc1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_store(acc0, &sm.out_s[0][warp * 16 + 0], 32);
  simdgroup_store(acc1, &sm.out_s[0][warp * 16 + 8], 32);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int idx = int(tid); idx < 8 * 32; idx += 64) {
    const int mr = idx >> 5, nc = idx & 31;
    const int row = m0 + mr, col = n0 + nc;
    if (row >= p.batch || col >= p.n) continue;
    const float v = apply_epilogue(p.ep, mul_buf, res_buf, p.y_type, row, col, sm.out_s[mr][nc], 0.0f);
    store_dt(y, p.y_type, size_t(row) * size_t(p.ldy) + size_t(col), v);
  }
}

// Q8G x BF16 tiled AMX GEMM (16 M x 64 N x 32 K, 128 threads, 6.4 KB SRAM).
// Reuses Q8G weights ONCE across 4..16 tokens (for 4s/8s decode and MTP verify)!
kernel void dense_q8_bf16_gemm_k(device const int8_t* w_q [[buffer(0)]],
                                 device const float* w_scales [[buffer(1)]],
                                 device const uint16_t* x0 [[buffer(2)]],
                                 device const uint16_t* x1 [[buffer(3)]],
                                 device const uint16_t* x2 [[buffer(4)]],
                                 device uint8_t* y [[buffer(5)]],
                                 device const uint8_t* mul_buf [[buffer(6)]],
                                 device const uint8_t* res_buf [[buffer(7)]],
                                 constant GemvParams& p [[buffer(8)]],
                                 uint2 tid2 [[thread_position_in_threadgroup]],
                                 uint2 bid [[threadgroup_position_in_grid]]) {
  const uint tid = tid2.x;
  const int warp = int(tid >> 5);
  const int wm = warp >> 1;  // 0..1 (8 M rows each)
  const int wn = warp & 1;   // 0..1 (32 N cols each)
  const int m0 = int(bid.y) * 16;
  const int n0 = int(bid.x) * 64;

  device const uint16_t* xsrc = x0;
  if (p.has_seg1 && n0 >= p.seg_row1) xsrc = x2;
  else if (p.has_seg0 && n0 >= p.seg_row0) xsrc = x1;

  threadgroup union {
    struct {
      half xs[16][40];
      half ws[64][40];
    } ld;
    float out_s[16][64];
  } sm;

  simdgroup_float8x8 acc[4];
  for (int j = 0; j < 4; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const bool pow2g = (p.group & (p.group - 1)) == 0;
  const int gshift = pow2g ? int(ctz(uint32_t(p.group))) : 0;

  for (int k0 = 0; k0 < p.k; k0 += 32) {
    // Load X (16 x 32 BF16 -> half xs[16][40]): 64 threads x 8 elems
    if (tid < 64u) {
      const int xr = int(tid >> 2);
      const int xc = int(tid & 3u) * 8;
      threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&sm.ld.xs[xr][xc]);
      if (m0 + xr < p.batch) {
        const uint4 xv = *reinterpret_cast<device const uint4*>(xsrc + size_t(m0 + xr) * size_t(p.ldx) + size_t(k0 + xc));
        dst[0] = half4(half(as_type<float>(xv.x << 16)), half(as_type<float>(xv.x & 0xffff0000u)),
                       half(as_type<float>(xv.y << 16)), half(as_type<float>(xv.y & 0xffff0000u)));
        dst[1] = half4(half(as_type<float>(xv.z << 16)), half(as_type<float>(xv.z & 0xffff0000u)),
                       half(as_type<float>(xv.w << 16)), half(as_type<float>(xv.w & 0xffff0000u)));
      } else {
        dst[0] = half4(0.0h); dst[1] = half4(0.0h);
      }
    }
    // Load W (64 x 32 Q8G -> half ws[64][40]): 128 threads x 16 elems
    {
      const int wr = int(tid >> 1);       // 0..63
      const int wc = int(tid & 1u) * 16;  // 0 or 16
      threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(&sm.ld.ws[wr][wc]);
      if (n0 + wr < p.n) {
        const int g = pow2g ? ((k0 + wc) >> gshift) : ((k0 + wc) / p.group);
        const float sc = w_scales[size_t(n0 + wr) * size_t(p.groups) + size_t(g)];
        const uint4 qw = *reinterpret_cast<device const uint4*>(w_q + size_t(n0 + wr) * size_t(p.k) + size_t(k0 + wc));
        dst4[0] = half4(float4(as_type<char4>(qw.x)) * sc);
        dst4[1] = half4(float4(as_type<char4>(qw.y)) * sc);
        dst4[2] = half4(float4(as_type<char4>(qw.z)) * sc);
        dst4[3] = half4(float4(as_type<char4>(qw.w)) * sc);
      } else {
        dst4[0] = half4(0.0h); dst4[1] = half4(0.0h); dst4[2] = half4(0.0h); dst4[3] = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int kk = 0; kk < 32; kk += 8) {
      simdgroup_half8x8 a;
      simdgroup_load(a, &sm.ld.xs[wm * 8][kk], 40);
      for (int j = 0; j < 4; ++j) {
        simdgroup_half8x8 b;
        simdgroup_load(b, &sm.ld.ws[wn * 32 + j * 8][kk], 40, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[j], a, b, acc[j]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (int j = 0; j < 4; ++j) simdgroup_store(acc[j], &sm.out_s[wm * 8][wn * 32 + j * 8], 64);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int idx = int(tid); idx < 16 * 64; idx += 128) {
    const int mr = idx >> 6, nc = idx & 63;
    const int row = m0 + mr, col = n0 + nc;
    if (row >= p.batch || col >= p.n) continue;
    const float v = apply_epilogue(p.ep, mul_buf, res_buf, p.y_type, row, col, sm.out_s[mr][nc], 0.0f);
    store_dt(y, p.y_type, size_t(row) * size_t(p.ldy) + size_t(col), v);
  }
}

// Q8G x BF16 tiled AMX GEMM (32 M x 64 N x 32 K, 128 threads, 8 KB SRAM).
// Halves Q8G weight reads vs 16 M tile for prefill (batch >= 24).
kernel void dense_q8_bf16_gemm32_k(device const int8_t* w_q [[buffer(0)]],
                                   device const float* w_scales [[buffer(1)]],
                                   device const uint16_t* x0 [[buffer(2)]],
                                   device const uint16_t* x1 [[buffer(3)]],
                                   device const uint16_t* x2 [[buffer(4)]],
                                   device uint8_t* y [[buffer(5)]],
                                   device const uint8_t* mul_buf [[buffer(6)]],
                                   device const uint8_t* res_buf [[buffer(7)]],
                                   constant GemvParams& p [[buffer(8)]],
                                   uint2 tid2 [[thread_position_in_threadgroup]],
                                   uint2 bid [[threadgroup_position_in_grid]]) {
  const uint tid = tid2.x;
  const int warp = int(tid >> 5);
  const int wm = warp >> 1;  // 0..1 (16 M rows each)
  const int wn = warp & 1;   // 0..1 (32 N cols each)
  // L2 tile swizzling (8 M-tiles per N-strip) keeps Q8G weights hot in L2 on A18 Pro and M-series.
  const int tiles_m = (p.batch + 31) >> 5;
  const int tiles_n = (p.n + 63) >> 6;
  const int linear = int(bid.y) * tiles_n + int(bid.x);
  const int swz = min(8, tiles_m);
  const int strip = linear / (swz * tiles_n);
  const int rem = linear - strip * (swz * tiles_n);
  const int cur_swz = min(swz, tiles_m - strip * swz);
  const int m_tile = strip * swz + (rem % cur_swz);
  const int n_tile = rem / cur_swz;
  if (m_tile >= tiles_m || n_tile >= tiles_n) return;
  const int m0 = m_tile * 32;
  const int n0 = n_tile * 64;

  device const uint16_t* xsrc = x0;
  if (p.has_seg1 && n0 >= p.seg_row1) xsrc = x2;
  else if (p.has_seg0 && n0 >= p.seg_row0) xsrc = x1;

  threadgroup union {
    struct {
      half xs[32][40];
      half ws[64][40];
    } ld;
    float out_s[32][64];
  } sm;

  simdgroup_float8x8 acc[2][4];
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const bool pow2g = (p.group & (p.group - 1)) == 0;
  const int gshift = pow2g ? int(ctz(uint32_t(p.group))) : 0;

  for (int k0 = 0; k0 < p.k; k0 += 32) {
    // Load X (32 x 32 BF16 -> half xs[32][40]): all 128 threads x 8 elems
    {
      const int xr = int(tid >> 2);
      const int xc = int(tid & 3u) * 8;
      threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&sm.ld.xs[xr][xc]);
      if (m0 + xr < p.batch) {
        const uint4 xv = *reinterpret_cast<device const uint4*>(xsrc + size_t(m0 + xr) * size_t(p.ldx) + size_t(k0 + xc));
        dst[0] = half4(half(as_type<float>(xv.x << 16)), half(as_type<float>(xv.x & 0xffff0000u)),
                       half(as_type<float>(xv.y << 16)), half(as_type<float>(xv.y & 0xffff0000u)));
        dst[1] = half4(half(as_type<float>(xv.z << 16)), half(as_type<float>(xv.z & 0xffff0000u)),
                       half(as_type<float>(xv.w << 16)), half(as_type<float>(xv.w & 0xffff0000u)));
      } else {
        dst[0] = half4(0.0h); dst[1] = half4(0.0h);
      }
    }
    // Load W (64 x 32 Q8G -> half ws[64][40]): 128 threads x 16 elems
    {
      const int wr = int(tid >> 1);       // 0..63
      const int wc = int(tid & 1u) * 16;  // 0 or 16
      threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(&sm.ld.ws[wr][wc]);
      if (n0 + wr < p.n) {
        const int g = pow2g ? ((k0 + wc) >> gshift) : ((k0 + wc) / p.group);
        const float sc = w_scales[size_t(n0 + wr) * size_t(p.groups) + size_t(g)];
        const uint4 qw = *reinterpret_cast<device const uint4*>(w_q + size_t(n0 + wr) * size_t(p.k) + size_t(k0 + wc));
        dst4[0] = half4(float4(as_type<char4>(qw.x)) * sc);
        dst4[1] = half4(float4(as_type<char4>(qw.y)) * sc);
        dst4[2] = half4(float4(as_type<char4>(qw.z)) * sc);
        dst4[3] = half4(float4(as_type<char4>(qw.w)) * sc);
      } else {
        dst4[0] = half4(0.0h); dst4[1] = half4(0.0h); dst4[2] = half4(0.0h); dst4[3] = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int kk = 0; kk < 32; kk += 8) {
      simdgroup_half8x8 a0, a1;
      simdgroup_load(a0, &sm.ld.xs[wm * 16 + 0][kk], 40);
      simdgroup_load(a1, &sm.ld.xs[wm * 16 + 8][kk], 40);
      for (int j = 0; j < 4; ++j) {
        simdgroup_half8x8 b;
        simdgroup_load(b, &sm.ld.ws[wn * 32 + j * 8][kk], 40, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][j], a0, b, acc[0][j]);
        simdgroup_multiply_accumulate(acc[1][j], a1, b, acc[1][j]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 4; ++j) simdgroup_store(acc[i][j], &sm.out_s[wm * 16 + i * 8][wn * 32 + j * 8], 64);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int idx = int(tid); idx < 32 * 64; idx += 128) {
    const int mr = idx >> 6, nc = idx & 63;
    const int row = m0 + mr, col = n0 + nc;
    if (row >= p.batch || col >= p.n) continue;
    const float v = apply_epilogue(p.ep, mul_buf, res_buf, p.y_type, row, col, sm.out_s[mr][nc], 0.0f);
    store_dt(y, p.y_type, size_t(row) * size_t(p.ldy) + size_t(col), v);
  }
}

// BF16 x BF16 tiled AMX GEMM (16 M x 64 N x 32 K, 128 threads, optional fused GLU, 8 KB SRAM).
// Used for DSpark MTP drafter (batch = 5..16) and batched BF16 projections.
kernel void dense_bf16_gemm_k(device const uint16_t* w [[buffer(0)]],
                              device const uint16_t* w_up [[buffer(1)]],
                              device const uint16_t* x [[buffer(2)]],
                              device uint8_t* y [[buffer(3)]],
                              device const uint8_t* mul_buf [[buffer(4)]],
                              device const uint8_t* res_buf [[buffer(5)]],
                              constant GemvParams& p [[buffer(6)]],
                              uint2 tid2 [[thread_position_in_threadgroup]],
                              uint2 bid [[threadgroup_position_in_grid]]) {
  const uint tid = tid2.x;
  const int warp = int(tid >> 5);
  const int wm = warp >> 1;  // 0..1 (8 M rows each)
  const int wn = warp & 1;   // 0..1 (32 N cols each)
  const int m0 = int(bid.y) * 16;
  const int n0 = int(bid.x) * 64;
  const bool glu = p.ep.glu != 0;

  threadgroup union {
    struct {
      half xs[16][40];
      half ws[64][40];
    } ld;
    struct {
      float g[16][64];
      float u[16][64];
    } out_s;
  } sm;

  simdgroup_float8x8 acc[4];
  simdgroup_float8x8 accu[4];
  for (int j = 0; j < 4; ++j) {
    acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    accu[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  for (int k0 = 0; k0 < p.k; k0 += 32) {
    // Load X (16 x 32 BF16 -> half xs[16][40]): 64 active threads x 8 elems = 512
    if (tid < 64u) {
      const int xr = int(tid >> 2);
      const int xc = int(tid & 3u) * 8;
      threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&sm.ld.xs[xr][xc]);
      if (m0 + xr < p.batch) {
        const uint4 xv = *reinterpret_cast<device const uint4*>(x + size_t(m0 + xr) * size_t(p.ldx) + size_t(k0 + xc));
        dst[0] = half4(half(as_type<float>(xv.x << 16)), half(as_type<float>(xv.x & 0xffff0000u)),
                       half(as_type<float>(xv.y << 16)), half(as_type<float>(xv.y & 0xffff0000u)));
        dst[1] = half4(half(as_type<float>(xv.z << 16)), half(as_type<float>(xv.z & 0xffff0000u)),
                       half(as_type<float>(xv.w << 16)), half(as_type<float>(xv.w & 0xffff0000u)));
      } else {
        dst[0] = half4(0.0h); dst[1] = half4(0.0h);
      }
    }
    // Load W (64 x 32 BF16 -> half ws[64][40]): 128 threads x 2 steps x 8 elems = 2048
    for (int step = 0; step < 2; ++step) {
      const int idx = int(tid) + step * 128;
      const int wr = idx >> 2;
      const int wc = (idx & 3) * 8;
      threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&sm.ld.ws[wr][wc]);
      if (n0 + wr < p.n) {
        const uint4 wv = *reinterpret_cast<device const uint4*>(w + size_t(n0 + wr) * size_t(p.k) + size_t(k0 + wc));
        dst[0] = half4(half(as_type<float>(wv.x << 16)), half(as_type<float>(wv.x & 0xffff0000u)),
                       half(as_type<float>(wv.y << 16)), half(as_type<float>(wv.y & 0xffff0000u)));
        dst[1] = half4(half(as_type<float>(wv.z << 16)), half(as_type<float>(wv.z & 0xffff0000u)),
                       half(as_type<float>(wv.w << 16)), half(as_type<float>(wv.w & 0xffff0000u)));
      } else {
        dst[0] = half4(0.0h); dst[1] = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int kk = 0; kk < 32; kk += 8) {
      simdgroup_half8x8 a;
      simdgroup_load(a, &sm.ld.xs[wm * 8][kk], 40);
      for (int j = 0; j < 4; ++j) {
        simdgroup_half8x8 b;
        simdgroup_load(b, &sm.ld.ws[wn * 32 + j * 8][kk], 40, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[j], a, b, acc[j]);
      }
    }

    if (glu) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int step = 0; step < 2; ++step) {
        const int idx = int(tid) + step * 128;
        const int wr = idx >> 2;
        const int wc = (idx & 3) * 8;
        threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&sm.ld.ws[wr][wc]);
        if (n0 + wr < p.n) {
          const uint4 wv = *reinterpret_cast<device const uint4*>(w_up + size_t(n0 + wr) * size_t(p.k) + size_t(k0 + wc));
          dst[0] = half4(half(as_type<float>(wv.x << 16)), half(as_type<float>(wv.x & 0xffff0000u)),
                         half(as_type<float>(wv.y << 16)), half(as_type<float>(wv.y & 0xffff0000u)));
          dst[1] = half4(half(as_type<float>(wv.z << 16)), half(as_type<float>(wv.z & 0xffff0000u)),
                         half(as_type<float>(wv.w << 16)), half(as_type<float>(wv.w & 0xffff0000u)));
        } else {
          dst[0] = half4(0.0h); dst[1] = half4(0.0h);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int kk = 0; kk < 32; kk += 8) {
        simdgroup_half8x8 a;
        simdgroup_load(a, &sm.ld.xs[wm * 8][kk], 40);
        for (int j = 0; j < 4; ++j) {
          simdgroup_half8x8 b;
          simdgroup_load(b, &sm.ld.ws[wn * 32 + j * 8][kk], 40, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(accu[j], a, b, accu[j]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (int j = 0; j < 4; ++j) {
    simdgroup_store(acc[j], &sm.out_s.g[wm * 8][wn * 32 + j * 8], 64);
    if (glu) simdgroup_store(accu[j], &sm.out_s.u[wm * 8][wn * 32 + j * 8], 64);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int idx = int(tid); idx < 16 * 64; idx += 128) {
    const int mr = idx >> 6, nc = idx & 63;
    const int row = m0 + mr, col = n0 + nc;
    if (row >= p.batch || col >= p.n) continue;
    const float v = apply_epilogue(p.ep, mul_buf, res_buf, p.y_type, row, col, sm.out_s.g[mr][nc],
                                   glu ? sm.out_s.u[mr][nc] : 0.0f);
    store_dt(y, p.y_type, size_t(row) * size_t(p.ldy) + size_t(col), v);
  }
}

// Q8G prefill tiled GEMM: Y[m][n] = epilogue(X_fp16[m][k] @ W_q8^T).
// Tile: 32 M x 64 N x 32 K, 128 threads, simdgroup_half8x8 -> float8x8, unioned SRAM = 8 KB.
struct GemmParams {
  int32_t m;
  int32_t n;
  int32_t k;
  int32_t group;
  int32_t groups;
  int32_t ldx;
  int32_t y_type;
  int32_t ldy;
  EpilogueParams ep;
};

kernel void dense_q8_gemm_k(device const int8_t* w_q [[buffer(0)]],
                            device const float* w_scales [[buffer(1)]],
                            device const half* x [[buffer(2)]],
                            device uint8_t* y [[buffer(3)]],
                            device const uint8_t* mul_buf [[buffer(4)]],
                            device const uint8_t* res_buf [[buffer(5)]],
                            constant GemmParams& p [[buffer(6)]],
                            uint2 tid2 [[thread_position_in_threadgroup]],
                            uint2 bid [[threadgroup_position_in_grid]]) {
  const uint tid = tid2.x;
  const int warp = int(tid >> 5);
  const int wm = warp >> 1;
  const int wn = warp & 1;
  const int m0 = int(bid.y) * 32;
  const int n0 = int(bid.x) * 64;

  threadgroup union {
    struct {
      half xs[32][40];
      half ws[64][40];
    } ld;
    float out_s[32][64];
  } sm;

  simdgroup_float8x8 acc[2][4];
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (int k0 = 0; k0 < p.k; k0 += 32) {
    {
      const int xr = int(tid >> 2);
      const int xc = int(tid & 3) * 8;
      if (m0 + xr < p.m) {
        *reinterpret_cast<threadgroup uint4*>(&sm.ld.xs[xr][xc]) =
            *reinterpret_cast<device const uint4*>(x + size_t(m0 + xr) * size_t(p.ldx) + size_t(k0 + xc));
      } else {
        for (int c = 0; c < 8; ++c) sm.ld.xs[xr][xc + c] = half(0.0f);
      }
    }
    // 128 threads load 64 rows x 32 K of Q8 -> half ws[64][32] (vectorized 16B uint4 load per thread)
    {
      const int wr = int(tid >> 1);       // 0..63
      const int wc = int(tid & 1) * 16;   // 0 or 16
      threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(&sm.ld.ws[wr][wc]);
      if (n0 + wr < p.n) {
        const bool pow2g = (p.group & (p.group - 1)) == 0;
        const int g = pow2g ? ((k0 + wc) >> int(ctz(uint32_t(p.group)))) : ((k0 + wc) / p.group);
        const float sc = w_scales[size_t(n0 + wr) * size_t(p.groups) + size_t(g)];
        const uint4 qw = *reinterpret_cast<device const uint4*>(w_q + size_t(n0 + wr) * size_t(p.k) + size_t(k0 + wc));
        const char4 q0 = as_type<char4>(qw.x), q1 = as_type<char4>(qw.y);
        const char4 q2 = as_type<char4>(qw.z), q3 = as_type<char4>(qw.w);
        dst4[0] = half4(float4(q0) * sc);
        dst4[1] = half4(float4(q1) * sc);
        dst4[2] = half4(float4(q2) * sc);
        dst4[3] = half4(float4(q3) * sc);
      } else {
        dst4[0] = half4(0.0h); dst4[1] = half4(0.0h); dst4[2] = half4(0.0h); dst4[3] = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int kk = 0; kk < 32; kk += 8) {
      simdgroup_half8x8 a0, a1;
      simdgroup_load(a0, &sm.ld.xs[wm * 16 + 0][kk], 40);
      simdgroup_load(a1, &sm.ld.xs[wm * 16 + 8][kk], 40);
      for (int j = 0; j < 4; ++j) {
        simdgroup_half8x8 b;
        simdgroup_load(b, &sm.ld.ws[wn * 32 + j * 8][kk], 40, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][j], a0, b, acc[0][j]);
        simdgroup_multiply_accumulate(acc[1][j], a1, b, acc[1][j]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 4; ++j) simdgroup_store(acc[i][j], &sm.out_s[wm * 16 + i * 8][wn * 32 + j * 8], 64);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int idx = int(tid); idx < 32 * 64; idx += 128) {
    const int mr = idx >> 6, nc = idx & 63;
    const int row = m0 + mr, col = n0 + nc;
    if (row >= p.m || col >= p.n) continue;
    const float v = apply_epilogue(p.ep, mul_buf, res_buf, p.y_type, row, col, sm.out_s[mr][nc], 0.0f);
    store_dt(y, p.y_type, size_t(row) * size_t(p.ldy) + size_t(col), v);
  }
}

struct DequantParams {
  int32_t n;
  int32_t k;
  int32_t group;
  int32_t groups;
};

kernel void dense_dequant_f16_k(device const int8_t* w_q [[buffer(0)]],
                                device const float* w_scales [[buffer(1)]],
                                device half* dst [[buffer(2)]],
                                constant DequantParams& p [[buffer(3)]],
                                uint gid [[thread_position_in_grid]]) {
  const size_t total = size_t(p.n) * size_t(p.k);
  if (size_t(gid) >= total) return;
  const int row = int(gid / uint(p.k));
  const int col = int(gid - uint(row) * uint(p.k));
  const float sc = w_scales[size_t(row) * size_t(p.groups) + size_t(col / p.group)];
  dst[gid] = half(float(w_q[gid]) * sc);
}

// Fast 1-row/warp Q6_g128 x BF16 decode GEMV: 32 weights/lane (uint4 ql + uint2 qh), split x live-range, 4 rows/TG -> 768..2688 TGs.
// Grid: (ceil(n / 4), 1), TG: 128 (4 SIMD groups = 4 rows/TG, zero SRAM, zero barriers).
// Fast 1-row/warp Q6_g128 x BF16 decode GEMV: 32 weights/lane (uint4 ql + uint2 qh), split x live-range, 4 rows/TG.
// Grid: (ceil(n / 4), 1), TG: 128 (4 SIMD groups = 4 rows/TG).
kernel void dense_q6_4r_bf16_k(device const uint8_t* w_q6 [[buffer(0)]],
                               device const float* w_scales [[buffer(1)]],
                               device const uint16_t* x0 [[buffer(2)]],
                               device const uint16_t* x1 [[buffer(3)]],
                               device const uint16_t* x2 [[buffer(4)]],
                               device uint8_t* y [[buffer(5)]],
                               device const uint8_t* mul_buf [[buffer(6)]],
                               device const uint8_t* res_buf [[buffer(7)]],
                               constant GemvParams& p [[buffer(8)]],
                               uint2 tid2 [[thread_position_in_threadgroup]],
                               uint2 bid [[threadgroup_position_in_grid]]) {
  const uint tid = tid2.x;
  const int warp = int(tid >> 5);
  const int lane = int(tid & 31u);
  const int row = int(bid.x) * 4 + warp;
  if (row >= p.n) return;

  const int n32 = p.k >> 5;
  const size_t row_bytes = size_t(p.groups) * 96u;
  device const uint8_t* wr = w_q6 + size_t(row) * row_bytes;
  device const float* sr = w_scales + size_t(row) * size_t(p.groups);
  device const uint16_t* xsrc = x0;
  if (p.has_seg1 && row >= p.seg_row1) xsrc = x2;
  else if (p.has_seg0 && row >= p.seg_row0) xsrc = x1;

  float acc = 0.0f;
  for (int v32 = lane; v32 < n32; v32 += 32) {
    const uint32_t c0 = uint32_t(v32) << 5;
    const uint32_t grp = uint32_t(v32) >> 2;
    const uint32_t sub2 = uint32_t(v32) & 3u;
    const uint32_t gbase = grp * 96u;
    const uint4 ql = *reinterpret_cast<device const uint4*>(wr + gbase + sub2 * 16u);
    const uint2 qh = *reinterpret_cast<device const uint2*>(wr + gbase + 64u + sub2 * 8u);
    const float sc4 = 0.25f * sr[grp];
    float4 x_0, x_1, x_2, x_3;
    bf16_to_swar_f4(*reinterpret_cast<device const uint4*>(xsrc + c0 + 0),
                    *reinterpret_cast<device const uint4*>(xsrc + c0 + 8),
                    x_0, x_1, x_2, x_3);
    const float d0 = q6_dot16_swar_s4(ql.xy, qh.x, x_0, x_1, x_2, x_3);
    bf16_to_swar_f4(*reinterpret_cast<device const uint4*>(xsrc + c0 + 16),
                    *reinterpret_cast<device const uint4*>(xsrc + c0 + 24),
                    x_0, x_1, x_2, x_3);
    const float d1 = q6_dot16_swar_s4(ql.zw, qh.y, x_0, x_1, x_2, x_3);
    acc = fma(d0 + d1, sc4, acc);
  }
  acc = simd_sum(acc);
  if (lane == 0) {
    store_dt(y, p.y_type, size_t(row), apply_epilogue(p.ep, mul_buf, res_buf, p.y_type, 0, row, acc, 0.0f));
  }
}

// Fast 1-row/warp fused Q6_g128 x BF16 GLU decode GEMV: 32 weights/lane, exact FP32 dot, 4 rows/TG.
// Grid: (ceil(n / 4), 1), TG: 128 (4 SIMD groups = 4 rows/TG).
kernel void dense_q6_4r_bf16_glu_k(device const uint8_t* w_q6 [[buffer(0)]],
                                   device const float* w_scales [[buffer(1)]],
                                   device const uint8_t* w_up_q6 [[buffer(2)]],
                                   device const float* w_up_scales [[buffer(3)]],
                                   device const uint16_t* x [[buffer(4)]],
                                   device uint8_t* y [[buffer(5)]],
                                   device const uint8_t* mul_buf [[buffer(6)]],
                                   device const uint8_t* res_buf [[buffer(7)]],
                                   constant GemvParams& p [[buffer(8)]],
                                   uint2 tid2 [[thread_position_in_threadgroup]],
                                   uint2 bid [[threadgroup_position_in_grid]]) {
  const uint tid = tid2.x;
  const int warp = int(tid >> 5);
  const int lane = int(tid & 31u);
  const int row = int(bid.x) * 4 + warp;
  if (row >= p.n) return;

  const int n32 = p.k >> 5;
  const size_t row_bytes = size_t(p.groups) * 96u;
  device const uint8_t* wg = w_q6 + size_t(row) * row_bytes;
  device const float* sg = w_scales + size_t(row) * size_t(p.groups);
  device const uint8_t* wu = w_up_q6 + size_t(row) * row_bytes;
  device const float* su = w_up_scales + size_t(row) * size_t(p.groups);

  float ag = 0.0f, au = 0.0f;
  for (int v32 = lane; v32 < n32; v32 += 32) {
    const uint32_t c0 = uint32_t(v32) << 5;
    const uint32_t grp = uint32_t(v32) >> 2;
    const uint32_t sub2 = uint32_t(v32) & 3u;
    const uint32_t ql_off = grp * 96u + sub2 * 16u;
    const uint32_t qh_off = grp * 96u + 64u + sub2 * 8u;
    const uint4 qlg = *reinterpret_cast<device const uint4*>(wg + ql_off);
    const uint2 qhg = *reinterpret_cast<device const uint2*>(wg + qh_off);
    const uint4 qlu = *reinterpret_cast<device const uint4*>(wu + ql_off);
    const uint2 qhu = *reinterpret_cast<device const uint2*>(wu + qh_off);
    float4 x_0, x_1, x_2, x_3;
    bf16_to_swar_f4(*reinterpret_cast<device const uint4*>(x + c0 + 0),
                    *reinterpret_cast<device const uint4*>(x + c0 + 8),
                    x_0, x_1, x_2, x_3);
    const float dg0 = q6_dot16_swar_s4(qlg.xy, qhg.x, x_0, x_1, x_2, x_3);
    const float du0 = q6_dot16_swar_s4(qlu.xy, qhu.x, x_0, x_1, x_2, x_3);
    bf16_to_swar_f4(*reinterpret_cast<device const uint4*>(x + c0 + 16),
                    *reinterpret_cast<device const uint4*>(x + c0 + 24),
                    x_0, x_1, x_2, x_3);
    const float dg1 = q6_dot16_swar_s4(qlg.zw, qhg.y, x_0, x_1, x_2, x_3);
    const float du1 = q6_dot16_swar_s4(qlu.zw, qhu.y, x_0, x_1, x_2, x_3);
    ag = fma(dg0 + dg1, 0.25f * sg[grp], ag);
    au = fma(du0 + du1, 0.25f * su[grp], au);
  }
  ag = simd_sum(ag);
  au = simd_sum(au);
  if (lane == 0) {
    store_dt(y, p.y_type, size_t(row), apply_epilogue(p.ep, mul_buf, res_buf, p.y_type, 0, row, ag, au));
  }
}

// Fast 4-rows/warp Q6_g128 decode GEMV (batch == 1, zero SRAM, all x dtypes, exact FP32 accumulation).
// Grid: (ceil(n / 16), 1), TG: 128 (4 SIMD groups = 16 rows/TG).
kernel void dense_q6_4r_k(device const uint8_t* w_q6 [[buffer(0)]],
                          device const float* w_scales [[buffer(1)]],
                          device const uint8_t* x0 [[buffer(2)]],
                          device const uint8_t* x1 [[buffer(3)]],
                          device const uint8_t* x2 [[buffer(4)]],
                          device uint8_t* y [[buffer(5)]],
                          device const uint8_t* mul_buf [[buffer(6)]],
                          device const uint8_t* res_buf [[buffer(7)]],
                          constant GemvParams& p [[buffer(8)]],
                          uint2 tid2 [[thread_position_in_threadgroup]],
                          uint2 bid [[threadgroup_position_in_grid]]) {
  const uint tid = tid2.x;
  const int warp = int(tid >> 5);
  const int lane = int(tid & 31u);
  const int row0 = (int(bid.x) * 4 + warp) * 4;
  if (row0 >= p.n) return;
  const int nrows = min(4, p.n - row0);

  const int n16 = p.k >> 4;
  const size_t row_bytes = size_t(p.groups) * 96;
  device const uint8_t* w0 = w_q6 + size_t(row0) * row_bytes;
  device const float* s0 = w_scales + size_t(row0) * size_t(p.groups);
  device const uint8_t* xsrc = x0;
  if (p.has_seg1 && row0 >= p.seg_row1) xsrc = x2;
  else if (p.has_seg0 && row0 >= p.seg_row0) xsrc = x1;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (int v = lane; v < n16; v += 32) {
    const int c0 = v << 4;
    const int grp = v >> 3;
    const int sub = v & 7;
    const size_t ql_off = size_t(grp) * 96 + size_t(sub) * 8;
    const size_t qh_off = size_t(grp) * 96 + 64 + size_t(sub) * 4;
    float4 v0, v1, v2, v3;
    load_x16_swar_f4(xsrc, p.x_type, size_t(c0), v0, v1, v2, v3);
    const float4 xs = (v0 + v1) + (v2 + v3);
    const float neg32_sumx = -32.0f * ((xs.x + xs.y) + (xs.z + xs.w));
    {
      const uint2 ql = *reinterpret_cast<device const uint2*>(w0 + ql_off);
      const uint32_t qh = *reinterpret_cast<device const uint32_t*>(w0 + qh_off);
      a0 = fma(q6_dot16_swar_f4(ql, qh, v0, v1, v2, v3, neg32_sumx), s0[grp], a0);
    }
    if (nrows > 1) {
      device const uint8_t* wr = w0 + row_bytes;
      const uint2 ql = *reinterpret_cast<device const uint2*>(wr + ql_off);
      const uint32_t qh = *reinterpret_cast<device const uint32_t*>(wr + qh_off);
      a1 = fma(q6_dot16_swar_f4(ql, qh, v0, v1, v2, v3, neg32_sumx), s0[size_t(p.groups) + grp], a1);
    }
    if (nrows > 2) {
      device const uint8_t* wr = w0 + 2 * row_bytes;
      const uint2 ql = *reinterpret_cast<device const uint2*>(wr + ql_off);
      const uint32_t qh = *reinterpret_cast<device const uint32_t*>(wr + qh_off);
      a2 = fma(q6_dot16_swar_f4(ql, qh, v0, v1, v2, v3, neg32_sumx), s0[size_t(2 * p.groups) + grp], a2);
    }
    if (nrows > 3) {
      device const uint8_t* wr = w0 + 3 * row_bytes;
      const uint2 ql = *reinterpret_cast<device const uint2*>(wr + ql_off);
      const uint32_t qh = *reinterpret_cast<device const uint32_t*>(wr + qh_off);
      a3 = fma(q6_dot16_swar_f4(ql, qh, v0, v1, v2, v3, neg32_sumx), s0[size_t(3 * p.groups) + grp], a3);
    }
  }
  a0 = simd_sum(a0);
  if (nrows > 1) a1 = simd_sum(a1);
  if (nrows > 2) a2 = simd_sum(a2);
  if (nrows > 3) a3 = simd_sum(a3);
  if (lane == 0) {
    store_dt(y, p.y_type, size_t(row0 + 0), apply_epilogue(p.ep, mul_buf, res_buf, p.y_type, 0, row0 + 0, a0, 0.0f));
    if (nrows > 1) store_dt(y, p.y_type, size_t(row0 + 1), apply_epilogue(p.ep, mul_buf, res_buf, p.y_type, 0, row0 + 1, a1, 0.0f));
    if (nrows > 2) store_dt(y, p.y_type, size_t(row0 + 2), apply_epilogue(p.ep, mul_buf, res_buf, p.y_type, 0, row0 + 2, a2, 0.0f));
    if (nrows > 3) store_dt(y, p.y_type, size_t(row0 + 3), apply_epilogue(p.ep, mul_buf, res_buf, p.y_type, 0, row0 + 3, a3, 0.0f));
  }
}

// Fast 4-rows/warp fused Q6_g128 GLU decode GEMV (batch == 1, zero SRAM, reads x once for gate + up).
// Grid: (ceil(n / 16), 1), TG: 128 (4 SIMD groups = 16 rows/TG).
kernel void dense_q6_4r_glu_k(device const uint8_t* w_q6 [[buffer(0)]],
                              device const float* w_scales [[buffer(1)]],
                              device const uint8_t* w_up_q6 [[buffer(2)]],
                              device const float* w_up_scales [[buffer(3)]],
                              device const uint8_t* x [[buffer(4)]],
                              device uint8_t* y [[buffer(5)]],
                              device const uint8_t* mul_buf [[buffer(6)]],
                              device const uint8_t* res_buf [[buffer(7)]],
                              constant GemvParams& p [[buffer(8)]],
                              uint2 tid2 [[thread_position_in_threadgroup]],
                              uint2 bid [[threadgroup_position_in_grid]]) {
  const uint tid = tid2.x;
  const int warp = int(tid >> 5);
  const int lane = int(tid & 31u);
  const int row0 = (int(bid.x) * 4 + warp) * 4;
  if (row0 >= p.n) return;
  const int nrows = min(4, p.n - row0);

  const int n16 = p.k >> 4;
  const size_t row_bytes = size_t(p.groups) * 96;
  device const uint8_t* wg0 = w_q6 + size_t(row0) * row_bytes;
  device const float* sg0 = w_scales + size_t(row0) * size_t(p.groups);
  device const uint8_t* wu0 = w_up_q6 + size_t(row0) * row_bytes;
  device const float* su0 = w_up_scales + size_t(row0) * size_t(p.groups);

  float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
  float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
  for (int v = lane; v < n16; v += 32) {
    const int c0 = v << 4;
    const int grp = v >> 3;
    const int sub = v & 7;
    const size_t ql_off = size_t(grp) * 96 + size_t(sub) * 8;
    const size_t qh_off = size_t(grp) * 96 + 64 + size_t(sub) * 4;
    float4 v0, v1, v2, v3;
    load_x16_swar_f4(x, p.x_type, size_t(c0), v0, v1, v2, v3);
    const float4 xs = (v0 + v1) + (v2 + v3);
    const float neg32_sumx = -32.0f * ((xs.x + xs.y) + (xs.z + xs.w));
    {
      const uint2 ql = *reinterpret_cast<device const uint2*>(wg0 + ql_off);
      const uint32_t qh = *reinterpret_cast<device const uint32_t*>(wg0 + qh_off);
      ag0 = fma(q6_dot16_swar_f4(ql, qh, v0, v1, v2, v3, neg32_sumx), sg0[grp], ag0);
      const uint2 qlu = *reinterpret_cast<device const uint2*>(wu0 + ql_off);
      const uint32_t qhu = *reinterpret_cast<device const uint32_t*>(wu0 + qh_off);
      au0 = fma(q6_dot16_swar_f4(qlu, qhu, v0, v1, v2, v3, neg32_sumx), su0[grp], au0);
    }
    if (nrows > 1) {
      const uint2 ql = *reinterpret_cast<device const uint2*>(wg0 + row_bytes + ql_off);
      const uint32_t qh = *reinterpret_cast<device const uint32_t*>(wg0 + row_bytes + qh_off);
      ag1 = fma(q6_dot16_swar_f4(ql, qh, v0, v1, v2, v3, neg32_sumx), sg0[size_t(p.groups) + grp], ag1);
      const uint2 qlu = *reinterpret_cast<device const uint2*>(wu0 + row_bytes + ql_off);
      const uint32_t qhu = *reinterpret_cast<device const uint32_t*>(wu0 + row_bytes + qh_off);
      au1 = fma(q6_dot16_swar_f4(qlu, qhu, v0, v1, v2, v3, neg32_sumx), su0[size_t(p.groups) + grp], au1);
    }
    if (nrows > 2) {
      const uint2 ql = *reinterpret_cast<device const uint2*>(wg0 + 2 * row_bytes + ql_off);
      const uint32_t qh = *reinterpret_cast<device const uint32_t*>(wg0 + 2 * row_bytes + qh_off);
      ag2 = fma(q6_dot16_swar_f4(ql, qh, v0, v1, v2, v3, neg32_sumx), sg0[size_t(2 * p.groups) + grp], ag2);
      const uint2 qlu = *reinterpret_cast<device const uint2*>(wu0 + 2 * row_bytes + ql_off);
      const uint32_t qhu = *reinterpret_cast<device const uint32_t*>(wu0 + 2 * row_bytes + qh_off);
      au2 = fma(q6_dot16_swar_f4(qlu, qhu, v0, v1, v2, v3, neg32_sumx), su0[size_t(2 * p.groups) + grp], au2);
    }
    if (nrows > 3) {
      const uint2 ql = *reinterpret_cast<device const uint2*>(wg0 + 3 * row_bytes + ql_off);
      const uint32_t qh = *reinterpret_cast<device const uint32_t*>(wg0 + 3 * row_bytes + qh_off);
      ag3 = fma(q6_dot16_swar_f4(ql, qh, v0, v1, v2, v3, neg32_sumx), sg0[size_t(3 * p.groups) + grp], ag3);
      const uint2 qlu = *reinterpret_cast<device const uint2*>(wu0 + 3 * row_bytes + ql_off);
      const uint32_t qhu = *reinterpret_cast<device const uint32_t*>(wu0 + 3 * row_bytes + qh_off);
      au3 = fma(q6_dot16_swar_f4(qlu, qhu, v0, v1, v2, v3, neg32_sumx), su0[size_t(3 * p.groups) + grp], au3);
    }
  }
  ag0 = simd_sum(ag0); au0 = simd_sum(au0);
  if (nrows > 1) { ag1 = simd_sum(ag1); au1 = simd_sum(au1); }
  if (nrows > 2) { ag2 = simd_sum(ag2); au2 = simd_sum(au2); }
  if (nrows > 3) { ag3 = simd_sum(ag3); au3 = simd_sum(au3); }
  if (lane == 0) {
    store_dt(y, p.y_type, size_t(row0 + 0), apply_epilogue(p.ep, mul_buf, res_buf, p.y_type, 0, row0 + 0, ag0, au0));
    if (nrows > 1) store_dt(y, p.y_type, size_t(row0 + 1), apply_epilogue(p.ep, mul_buf, res_buf, p.y_type, 0, row0 + 1, ag1, au1));
    if (nrows > 2) store_dt(y, p.y_type, size_t(row0 + 2), apply_epilogue(p.ep, mul_buf, res_buf, p.y_type, 0, row0 + 2, ag2, au2));
    if (nrows > 3) store_dt(y, p.y_type, size_t(row0 + 3), apply_epilogue(p.ep, mul_buf, res_buf, p.y_type, 0, row0 + 3, ag3, au3));
  }
}

// 2-rows/warp batched Q6_g128 GEMV (batch 2..8): zero SRAM, zero barriers, reads Q6 weights ONCE across up to 8 tokens.
// Grid: (ceil(n / 8), ceil(batch / 8)), TG: 128 (4 SIMD groups = 8 rows/TG).
kernel void dense_q6_2r_batched_k(device const uint8_t* w_q6 [[buffer(0)]],
                                  device const float* w_scales [[buffer(1)]],
                                  device const uint8_t* x0 [[buffer(2)]],
                                  device const uint8_t* x1 [[buffer(3)]],
                                  device const uint8_t* x2 [[buffer(4)]],
                                  device uint8_t* y [[buffer(5)]],
                                  device const uint8_t* mul_buf [[buffer(6)]],
                                  device const uint8_t* res_buf [[buffer(7)]],
                                  constant GemvParams& p [[buffer(8)]],
                                  uint2 tid2 [[thread_position_in_threadgroup]],
                                  uint2 bid [[threadgroup_position_in_grid]]) {
  const uint tid = tid2.x;
  const int warp = int(tid >> 5);
  const int lane = int(tid & 31u);
  const int row0 = (int(bid.x) * 4 + warp) * 2;
  if (row0 >= p.n) return;
  const bool has1 = (row0 + 1) < p.n;
  const int b0 = int(bid.y) * 8;
  const int nb = min(8, p.batch - b0);
  if (nb <= 0) return;

  const int n16 = p.k >> 4;
  const size_t row_bytes = size_t(p.groups) * 96;
  device const uint8_t* w0 = w_q6 + size_t(row0) * row_bytes;
  device const float* s0 = w_scales + size_t(row0) * size_t(p.groups);
  device const uint8_t* xsrc = x0;
  if (p.has_seg1 && row0 >= p.seg_row1) xsrc = x2;
  else if (p.has_seg0 && row0 >= p.seg_row0) xsrc = x1;

  float a0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float a1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int v = lane; v < n16; v += 32) {
    const int c0 = v << 4;
    const int grp = v >> 3;
    const int sub = v & 7;
    const size_t ql_off = size_t(grp) * 96 + size_t(sub) * 8;
    const size_t qh_off = size_t(grp) * 96 + 64 + size_t(sub) * 4;

    const uint2 ql0 = *reinterpret_cast<device const uint2*>(w0 + ql_off);
    const uint32_t qh0 = *reinterpret_cast<device const uint32_t*>(w0 + qh_off);
    const float sc0 = s0[grp];
    float4 wa0, wa1, wa2, wa3;
    q6_unpack16_swar_f4(ql0, qh0, wa0, wa1, wa2, wa3);

    float4 wb0 = float4(0.0f), wb1 = float4(0.0f), wb2 = float4(0.0f), wb3 = float4(0.0f);
    float sc1 = 0.0f;
    if (has1) {
      const uint2 ql1 = *reinterpret_cast<device const uint2*>(w0 + row_bytes + ql_off);
      const uint32_t qh1 = *reinterpret_cast<device const uint32_t*>(w0 + row_bytes + qh_off);
      sc1 = s0[size_t(p.groups) + grp];
      q6_unpack16_swar_f4(ql1, qh1, wb0, wb1, wb2, wb3);
    }

    for (int b = 0; b < nb; ++b) {
      const size_t xoff = size_t(b0 + b) * size_t(p.ldx) + size_t(c0);
      float4 v0, v1, v2, v3;
      load_x16_swar_f4(xsrc, p.x_type, xoff, v0, v1, v2, v3);
      const float p0 = (dot(wa0, v0) + dot(wa1, v1)) + (dot(wa2, v2) + dot(wa3, v3));
      a0[b] = fma(p0, sc0, a0[b]);
      if (has1) {
        const float p1 = (dot(wb0, v0) + dot(wb1, v1)) + (dot(wb2, v2) + dot(wb3, v3));
        a1[b] = fma(p1, sc1, a1[b]);
      }
    }
  }
  for (int b = 0; b < nb; ++b) {
    const float r0 = simd_sum(a0[b]);
    const float r1 = has1 ? simd_sum(a1[b]) : 0.0f;
    if (lane == 0) {
      store_dt(y, p.y_type, size_t(b0 + b) * size_t(p.ldy) + size_t(row0),
               apply_epilogue(p.ep, mul_buf, res_buf, p.y_type, b0 + b, row0, r0, 0.0f));
      if (has1) {
        store_dt(y, p.y_type, size_t(b0 + b) * size_t(p.ldy) + size_t(row0 + 1),
                 apply_epilogue(p.ep, mul_buf, res_buf, p.y_type, b0 + b, row0 + 1, r1, 0.0f));
      }
    }
  }
}

// Skinny-M Q6_g128 x (BF16/F16) 100%-coalesced K=128 hardware MMA GEMM (8 M x 16 N x 128 K, 128 threads = 4 warps, 6.5 KB SRAM).
// 8 contiguous lanes read one full 96B Q6 group per row in a single cache-line burst; 4 warps split K=128 (32 K each).
kernel void dense_q6_gemm8x16_k128_k(device const uint8_t* w_q6 [[buffer(0)]],
                                     device const float* w_scales [[buffer(1)]],
                                     device const uint16_t* x0 [[buffer(2)]],
                                     device const uint16_t* x1 [[buffer(3)]],
                                     device const uint16_t* x2 [[buffer(4)]],
                                     device uint8_t* y [[buffer(5)]],
                                     device const uint8_t* mul_buf [[buffer(6)]],
                                     device const uint8_t* res_buf [[buffer(7)]],
                                     constant GemvParams& p [[buffer(8)]],
                                     uint2 tid2 [[thread_position_in_threadgroup]],
                                     uint2 bid [[threadgroup_position_in_grid]]) {
  const uint tid = tid2.x;
  const int warp = int(tid >> 5);   // 0..3 K-slice (32 K each)
  const int m0 = int(bid.y) * 8;
  const int n0 = int(bid.x) * 16;

  device const uint16_t* xsrc = x0;
  if (p.has_seg1 && n0 >= p.seg_row1) xsrc = x2;
  else if (p.has_seg0 && n0 >= p.seg_row0) xsrc = x1;

  threadgroup union {
    struct {
      half xs[8][136];
      half ws[16][136];
    } ld;
    float part[4][8][16];
  } sm;

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const int xr = int(tid >> 4);          // 0..7
  const int xc = int(tid & 15u) * 8;     // 0, 8, ..., 120
  const int wr = int(tid >> 3);          // 0..15
  const int sub = int(tid & 7u);         // 0..7 (16 weights each = full 96B Q6 group across 8 lanes!)
  const bool valid_x = (m0 + xr) < p.batch;
  const bool valid_w = (n0 + wr) < p.n;
  threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(&sm.ld.xs[xr][xc]);
  threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(&sm.ld.ws[wr][sub * 16]);
  device const uint8_t* wrow = w_q6 + size_t(n0 + wr) * size_t(p.groups) * 96u;
  device const float* srow = w_scales + size_t(n0 + wr) * size_t(p.groups);
  const int kk0 = warp * 32;

  for (int grp = 0; grp < p.groups; ++grp) {
    const int k0 = grp << 7;
    if (valid_x) {
      device const uint16_t* xp = xsrc + size_t(m0 + xr) * size_t(p.ldx) + size_t(k0 + xc);
      if (p.x_type == 2) {
        const uint4 xv = *reinterpret_cast<device const uint4*>(xp);
        xdst[0] = half4(half(as_type<float>(xv.x << 16)), half(as_type<float>(xv.x & 0xffff0000u)),
                        half(as_type<float>(xv.y << 16)), half(as_type<float>(xv.y & 0xffff0000u)));
        xdst[1] = half4(half(as_type<float>(xv.z << 16)), half(as_type<float>(xv.z & 0xffff0000u)),
                        half(as_type<float>(xv.w << 16)), half(as_type<float>(xv.w & 0xffff0000u)));
      } else {
        *reinterpret_cast<threadgroup uint4*>(&sm.ld.xs[xr][xc]) = *reinterpret_cast<device const uint4*>(xp);
      }
    } else {
      xdst[0] = half4(0.0h); xdst[1] = half4(0.0h);
    }
    if (valid_w) {
      device const uint8_t* gbase = wrow + size_t(grp) * 96u;
      const uint2 ql = *reinterpret_cast<device const uint2*>(gbase + sub * 8);
      const uint32_t qh = *reinterpret_cast<device const uint32_t*>(gbase + 64 + sub * 4);
      q6_unpack16_to_tg_h4(ql, qh, 0.25f * srow[grp], wdst);
    } else {
      wdst[0] = half4(0.0h); wdst[1] = half4(0.0h); wdst[2] = half4(0.0h); wdst[3] = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int kk = 0; kk < 32; kk += 8) {
      simdgroup_half8x8 a, b0, b1;
      simdgroup_load(a, &sm.ld.xs[0][kk0 + kk], 136);
      simdgroup_load(b0, &sm.ld.ws[0][kk0 + kk], 136, ulong2(0, 0), true);
      simdgroup_load(b1, &sm.ld.ws[8][kk0 + kk], 136, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc0, a, b0, acc0);
      simdgroup_multiply_accumulate(acc1, a, b1, acc1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_store(acc0, &sm.part[warp][0][0], 16);
  simdgroup_store(acc1, &sm.part[warp][0][8], 16);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int mr = int(tid >> 4), nc = int(tid & 15u);
  const int row = m0 + mr, col = n0 + nc;
  if (row < p.batch && col < p.n) {
    const float sum = (sm.part[0][mr][nc] + sm.part[1][mr][nc]) + (sm.part[2][mr][nc] + sm.part[3][mr][nc]);
    const float v = apply_epilogue(p.ep, mul_buf, res_buf, p.y_type, row, col, sum, 0.0f);
    store_dt(y, p.y_type, size_t(row) * size_t(p.ldy) + size_t(col), v);
  }
}

// Skinny-M Q6_g128 x (BF16/F16) fused GLU 100%-coalesced K=128 hardware MMA GEMM (8 M x 16 N x 128 K, 128 threads, 6.5 KB SRAM).
kernel void dense_q6_gemm8x16_k128_glu_k(device const uint8_t* w_q6 [[buffer(0)]],
                                         device const float* w_scales [[buffer(1)]],
                                         device const uint8_t* w_up_q6 [[buffer(2)]],
                                         device const float* w_up_scales [[buffer(3)]],
                                         device const uint16_t* x [[buffer(4)]],
                                         device uint8_t* y [[buffer(5)]],
                                         device const uint8_t* mul_buf [[buffer(6)]],
                                         device const uint8_t* res_buf [[buffer(7)]],
                                         constant GemvParams& p [[buffer(8)]],
                                         uint2 tid2 [[thread_position_in_threadgroup]],
                                         uint2 bid [[threadgroup_position_in_grid]]) {
  const uint tid = tid2.x;
  const int warp = int(tid >> 5);
  const int m0 = int(bid.y) * 8;
  const int n0 = int(bid.x) * 16;

  threadgroup union {
    struct {
      half xs[8][136];
      half ws[16][136];
    } ld;
    float part[4][8][16];
  } sm;

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 accu0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 accu1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const int xr = int(tid >> 4);
  const int xc = int(tid & 15u) * 8;
  const int wr = int(tid >> 3);
  const int sub = int(tid & 7u);
  const bool valid_x = (m0 + xr) < p.batch;
  const bool valid_w = (n0 + wr) < p.n;
  threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(&sm.ld.xs[xr][xc]);
  threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(&sm.ld.ws[wr][sub * 16]);
  device const uint8_t* wgrow = w_q6 + size_t(n0 + wr) * size_t(p.groups) * 96u;
  device const float* sgrow = w_scales + size_t(n0 + wr) * size_t(p.groups);
  device const uint8_t* wurow = w_up_q6 + size_t(n0 + wr) * size_t(p.groups) * 96u;
  device const float* surow = w_up_scales + size_t(n0 + wr) * size_t(p.groups);
  const int kk0 = warp * 32;

  for (int grp = 0; grp < p.groups; ++grp) {
    const int k0 = grp << 7;
    if (valid_x) {
      device const uint16_t* xp = x + size_t(m0 + xr) * size_t(p.ldx) + size_t(k0 + xc);
      if (p.x_type == 2) {
        const uint4 xv = *reinterpret_cast<device const uint4*>(xp);
        xdst[0] = half4(half(as_type<float>(xv.x << 16)), half(as_type<float>(xv.x & 0xffff0000u)),
                        half(as_type<float>(xv.y << 16)), half(as_type<float>(xv.y & 0xffff0000u)));
        xdst[1] = half4(half(as_type<float>(xv.z << 16)), half(as_type<float>(xv.z & 0xffff0000u)),
                        half(as_type<float>(xv.w << 16)), half(as_type<float>(xv.w & 0xffff0000u)));
      } else {
        *reinterpret_cast<threadgroup uint4*>(&sm.ld.xs[xr][xc]) = *reinterpret_cast<device const uint4*>(xp);
      }
    } else {
      xdst[0] = half4(0.0h); xdst[1] = half4(0.0h);
    }
    if (valid_w) {
      device const uint8_t* gbase = wgrow + size_t(grp) * 96u;
      const uint2 ql = *reinterpret_cast<device const uint2*>(gbase + sub * 8);
      const uint32_t qh = *reinterpret_cast<device const uint32_t*>(gbase + 64 + sub * 4);
      q6_unpack16_to_tg_h4(ql, qh, 0.25f * sgrow[grp], wdst);
    } else {
      wdst[0] = half4(0.0h); wdst[1] = half4(0.0h); wdst[2] = half4(0.0h); wdst[3] = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int kk = 0; kk < 32; kk += 8) {
      simdgroup_half8x8 a, b0, b1;
      simdgroup_load(a, &sm.ld.xs[0][kk0 + kk], 136);
      simdgroup_load(b0, &sm.ld.ws[0][kk0 + kk], 136, ulong2(0, 0), true);
      simdgroup_load(b1, &sm.ld.ws[8][kk0 + kk], 136, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc0, a, b0, acc0);
      simdgroup_multiply_accumulate(acc1, a, b1, acc1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_w) {
      device const uint8_t* gbase = wurow + size_t(grp) * 96u;
      const uint2 ql = *reinterpret_cast<device const uint2*>(gbase + sub * 8);
      const uint32_t qh = *reinterpret_cast<device const uint32_t*>(gbase + 64 + sub * 4);
      q6_unpack16_to_tg_h4(ql, qh, 0.25f * surow[grp], wdst);
    } else {
      wdst[0] = half4(0.0h); wdst[1] = half4(0.0h); wdst[2] = half4(0.0h); wdst[3] = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int kk = 0; kk < 32; kk += 8) {
      simdgroup_half8x8 a, b0, b1;
      simdgroup_load(a, &sm.ld.xs[0][kk0 + kk], 136);
      simdgroup_load(b0, &sm.ld.ws[0][kk0 + kk], 136, ulong2(0, 0), true);
      simdgroup_load(b1, &sm.ld.ws[8][kk0 + kk], 136, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(accu0, a, b0, accu0);
      simdgroup_multiply_accumulate(accu1, a, b1, accu1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_store(acc0, &sm.part[warp][0][0], 16);
  simdgroup_store(acc1, &sm.part[warp][0][8], 16);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int mr = int(tid >> 4), nc = int(tid & 15u);
  const float g_sum = (sm.part[0][mr][nc] + sm.part[1][mr][nc]) + (sm.part[2][mr][nc] + sm.part[3][mr][nc]);

  threadgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_store(accu0, &sm.part[warp][0][0], 16);
  simdgroup_store(accu1, &sm.part[warp][0][8], 16);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int row = m0 + mr, col = n0 + nc;
  if (row < p.batch && col < p.n) {
    const float u_sum = (sm.part[0][mr][nc] + sm.part[1][mr][nc]) + (sm.part[2][mr][nc] + sm.part[3][mr][nc]);
    const float v = apply_epilogue(p.ep, mul_buf, res_buf, p.y_type, row, col, g_sum, u_sum);
    store_dt(y, p.y_type, size_t(row) * size_t(p.ldy) + size_t(col), v);
  }
}

// Q6_g128 x (BF16/F16) tiled AMX GEMM (16 M x 64 N x 32 K, 128 threads, 6.4 KB SRAM).
kernel void dense_q6_gemm16x64_k(device const uint8_t* w_q6 [[buffer(0)]],
                                 device const float* w_scales [[buffer(1)]],
                                 device const uint16_t* x0 [[buffer(2)]],
                                 device const uint16_t* x1 [[buffer(3)]],
                                 device const uint16_t* x2 [[buffer(4)]],
                                 device uint8_t* y [[buffer(5)]],
                                 device const uint8_t* mul_buf [[buffer(6)]],
                                 device const uint8_t* res_buf [[buffer(7)]],
                                 constant GemvParams& p [[buffer(8)]],
                                 uint2 tid2 [[thread_position_in_threadgroup]],
                                 uint2 bid [[threadgroup_position_in_grid]]) {
  const uint tid = tid2.x;
  const int warp = int(tid >> 5);
  const int wm = warp >> 1;  // 0..1 (8 M rows each)
  const int wn = warp & 1;   // 0..1 (32 N cols each)
  const int m0 = int(bid.y) * 16;
  const int n0 = int(bid.x) * 64;

  device const uint16_t* xsrc = x0;
  if (p.has_seg1 && n0 >= p.seg_row1) xsrc = x2;
  else if (p.has_seg0 && n0 >= p.seg_row0) xsrc = x1;

  threadgroup union {
    struct {
      half xs[16][40];
      half ws[64][40];
    } ld;
    float out_s[16][64];
  } sm;

  simdgroup_float8x8 acc[4];
  for (int j = 0; j < 4; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (int k0 = 0; k0 < p.k; k0 += 32) {
    if (tid < 64u) {
      const int xr = int(tid >> 2);
      const int xc = int(tid & 3u) * 8;
      threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&sm.ld.xs[xr][xc]);
      if (m0 + xr < p.batch) {
        device const uint16_t* xp = xsrc + size_t(m0 + xr) * size_t(p.ldx) + size_t(k0 + xc);
        if (p.x_type == 2) {
          const uint4 xv = *reinterpret_cast<device const uint4*>(xp);
          dst[0] = half4(half(as_type<float>(xv.x << 16)), half(as_type<float>(xv.x & 0xffff0000u)),
                         half(as_type<float>(xv.y << 16)), half(as_type<float>(xv.y & 0xffff0000u)));
          dst[1] = half4(half(as_type<float>(xv.z << 16)), half(as_type<float>(xv.z & 0xffff0000u)),
                         half(as_type<float>(xv.w << 16)), half(as_type<float>(xv.w & 0xffff0000u)));
        } else {
          *reinterpret_cast<threadgroup uint4*>(&sm.ld.xs[xr][xc]) = *reinterpret_cast<device const uint4*>(xp);
        }
      } else {
        dst[0] = half4(0.0h); dst[1] = half4(0.0h);
      }
    }
    {
      const int wr = int(tid >> 1);       // 0..63
      const int wc = int(tid & 1u) * 16;  // 0 or 16
      threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(&sm.ld.ws[wr][wc]);
      if (n0 + wr < p.n) {
        q6_load16_to_tg_h4(w_q6, w_scales, n0 + wr, p.groups, k0 + wc, dst4);
      } else {
        dst4[0] = half4(0.0h); dst4[1] = half4(0.0h); dst4[2] = half4(0.0h); dst4[3] = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int kk = 0; kk < 32; kk += 8) {
      simdgroup_half8x8 a;
      simdgroup_load(a, &sm.ld.xs[wm * 8][kk], 40);
      for (int j = 0; j < 4; ++j) {
        simdgroup_half8x8 b;
        simdgroup_load(b, &sm.ld.ws[wn * 32 + j * 8][kk], 40, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[j], a, b, acc[j]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (int j = 0; j < 4; ++j) simdgroup_store(acc[j], &sm.out_s[wm * 8][wn * 32 + j * 8], 64);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int idx = int(tid); idx < 16 * 64; idx += 128) {
    const int mr = idx >> 6, nc = idx & 63;
    const int row = m0 + mr, col = n0 + nc;
    if (row >= p.batch || col >= p.n) continue;
    const float v = apply_epilogue(p.ep, mul_buf, res_buf, p.y_type, row, col, sm.out_s[mr][nc], 0.0f);
    store_dt(y, p.y_type, size_t(row) * size_t(p.ldy) + size_t(col), v);
  }
}

// Q6_g128 x (BF16/F16) tiled AMX GEMM (32 M x 64 N x 32 K, 128 threads, L2 tile swizzle, 8 KB SRAM).
// Used for both batched gemv (batch >= 24) and gemm_prefill (F16 X).
kernel void dense_q6_gemm32x64_k(device const uint8_t* w_q6 [[buffer(0)]],
                                 device const float* w_scales [[buffer(1)]],
                                 device const uint16_t* x0 [[buffer(2)]],
                                 device const uint16_t* x1 [[buffer(3)]],
                                 device const uint16_t* x2 [[buffer(4)]],
                                 device uint8_t* y [[buffer(5)]],
                                 device const uint8_t* mul_buf [[buffer(6)]],
                                 device const uint8_t* res_buf [[buffer(7)]],
                                 constant GemvParams& p [[buffer(8)]],
                                 uint2 tid2 [[thread_position_in_threadgroup]],
                                 uint2 bid [[threadgroup_position_in_grid]]) {
  const uint tid = tid2.x;
  const int warp = int(tid >> 5);
  const int wm = warp >> 1;  // 0..1 (16 M rows each)
  const int wn = warp & 1;   // 0..1 (32 N cols each)
  const int tiles_m = (p.batch + 31) >> 5;
  const int tiles_n = (p.n + 63) >> 6;
  const int linear = int(bid.y) * tiles_n + int(bid.x);
  const int swz = min(8, tiles_m);
  const int strip = linear / (swz * tiles_n);
  const int rem = linear - strip * (swz * tiles_n);
  const int cur_swz = min(swz, tiles_m - strip * swz);
  const int m_tile = strip * swz + (rem % cur_swz);
  const int n_tile = rem / cur_swz;
  if (m_tile >= tiles_m || n_tile >= tiles_n) return;
  const int m0 = m_tile * 32;
  const int n0 = n_tile * 64;

  device const uint16_t* xsrc = x0;
  if (p.has_seg1 && n0 >= p.seg_row1) xsrc = x2;
  else if (p.has_seg0 && n0 >= p.seg_row0) xsrc = x1;

  threadgroup union {
    struct {
      half xs[32][40];
      half ws[64][40];
    } ld;
    float out_s[32][64];
  } sm;

  simdgroup_float8x8 acc[2][4];
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (int k0 = 0; k0 < p.k; k0 += 32) {
    {
      const int xr = int(tid >> 2);
      const int xc = int(tid & 3u) * 8;
      threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&sm.ld.xs[xr][xc]);
      if (m0 + xr < p.batch) {
        device const uint16_t* xp = xsrc + size_t(m0 + xr) * size_t(p.ldx) + size_t(k0 + xc);
        if (p.x_type == 2) {
          const uint4 xv = *reinterpret_cast<device const uint4*>(xp);
          dst[0] = half4(half(as_type<float>(xv.x << 16)), half(as_type<float>(xv.x & 0xffff0000u)),
                         half(as_type<float>(xv.y << 16)), half(as_type<float>(xv.y & 0xffff0000u)));
          dst[1] = half4(half(as_type<float>(xv.z << 16)), half(as_type<float>(xv.z & 0xffff0000u)),
                         half(as_type<float>(xv.w << 16)), half(as_type<float>(xv.w & 0xffff0000u)));
        } else {
          *reinterpret_cast<threadgroup uint4*>(&sm.ld.xs[xr][xc]) = *reinterpret_cast<device const uint4*>(xp);
        }
      } else {
        dst[0] = half4(0.0h); dst[1] = half4(0.0h);
      }
    }
    {
      const int wr = int(tid >> 1);       // 0..63
      const int wc = int(tid & 1u) * 16;  // 0 or 16
      threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(&sm.ld.ws[wr][wc]);
      if (n0 + wr < p.n) {
        q6_load16_to_tg_h4(w_q6, w_scales, n0 + wr, p.groups, k0 + wc, dst4);
      } else {
        dst4[0] = half4(0.0h); dst4[1] = half4(0.0h); dst4[2] = half4(0.0h); dst4[3] = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int kk = 0; kk < 32; kk += 8) {
      simdgroup_half8x8 a0, a1;
      simdgroup_load(a0, &sm.ld.xs[wm * 16 + 0][kk], 40);
      simdgroup_load(a1, &sm.ld.xs[wm * 16 + 8][kk], 40);
      for (int j = 0; j < 4; ++j) {
        simdgroup_half8x8 b;
        simdgroup_load(b, &sm.ld.ws[wn * 32 + j * 8][kk], 40, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][j], a0, b, acc[0][j]);
        simdgroup_multiply_accumulate(acc[1][j], a1, b, acc[1][j]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 4; ++j) simdgroup_store(acc[i][j], &sm.out_s[wm * 16 + i * 8][wn * 32 + j * 8], 64);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int idx = int(tid); idx < 32 * 64; idx += 128) {
    const int mr = idx >> 6, nc = idx & 63;
    const int row = m0 + mr, col = n0 + nc;
    if (row >= p.batch || col >= p.n) continue;
    const float v = apply_epilogue(p.ep, mul_buf, res_buf, p.y_type, row, col, sm.out_s[mr][nc], 0.0f);
    store_dt(y, p.y_type, size_t(row) * size_t(p.ldy) + size_t(col), v);
  }
}

kernel void dense_dequant_q6_f16_k(device const uint8_t* w_q6 [[buffer(0)]],
                                   device const float* w_scales [[buffer(1)]],
                                   device half* dst [[buffer(2)]],
                                   constant DequantParams& p [[buffer(3)]],
                                   uint gid [[thread_position_in_grid]]) {
  const uint n16 = uint(p.k >> 4);
  const size_t total16 = size_t(p.n) * size_t(n16);
  if (size_t(gid) >= total16) return;
  const uint row = gid / n16;
  const uint v = gid - row * n16;
  const uint grp = v >> 3;
  const uint sub = v & 7u;
  device const uint8_t* base = w_q6 + (size_t(row) * size_t(p.groups) + size_t(grp)) * 96;
  const uint2 ql = *reinterpret_cast<device const uint2*>(base + sub * 8);
  const uint32_t qh = *reinterpret_cast<device const uint32_t*>(base + 64 + sub * 4);
  const float sc = w_scales[size_t(row) * size_t(p.groups) + size_t(grp)];
  const uchar4 qx = as_type<uchar4>(ql.x);
  const uchar4 qy = as_type<uchar4>(ql.y);
  const uint32_t a = as_type<uint32_t>(uchar4(qx.x, qx.z, qy.x, qy.z));
  const uint32_t b = as_type<uint32_t>(uchar4(qx.y, qx.w, qy.y, qy.w));
  const uchar4 u0 = as_type<uchar4>((a & 0x0f0f0f0fu) | ((qh << 4) & 0x30303030u));
  const uchar4 u1 = as_type<uchar4>(((a >> 4) & 0x0f0f0f0fu) | ((qh << 2) & 0x30303030u));
  const uchar4 u2 = as_type<uchar4>((b & 0x0f0f0f0fu) | (qh & 0x30303030u));
  const uchar4 u3 = as_type<uchar4>(((b >> 4) & 0x0f0f0f0fu) | ((qh >> 2) & 0x30303030u));
  device half4* out4 = reinterpret_cast<device half4*>(dst + size_t(row) * size_t(p.k) + size_t(v << 4));
  out4[0] = half4((float4(u0.x, u1.x, u2.x, u3.x) - 32.0f) * sc);
  out4[1] = half4((float4(u0.y, u1.y, u2.y, u3.y) - 32.0f) * sc);
  out4[2] = half4((float4(u0.z, u1.z, u2.z, u3.z) - 32.0f) * sc);
  out4[3] = half4((float4(u0.w, u1.w, u2.w, u3.w) - 32.0f) * sc);
}

inline uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

struct RandParams {
  uint64_t count;
  uint64_t seed;
  int32_t dt;
  float lo;
  float hi;
};

kernel void dense_fill_rand_bytes_k(device uint8_t* dst [[buffer(0)]],
                                    constant RandParams& p [[buffer(1)]],
                                    uint gid [[thread_position_in_grid]]) {
  if (uint64_t(gid) >= p.count) return;
  dst[gid] = uint8_t(splitmix64(p.seed ^ uint64_t(gid)) & 0xffu);
}

kernel void dense_fill_rand_k(device uint8_t* dst [[buffer(0)]],
                              constant RandParams& p [[buffer(1)]],
                              uint gid [[thread_position_in_grid]]) {
  if (uint64_t(gid) >= p.count) return;
  const uint64_t h = splitmix64(p.seed ^ uint64_t(gid));
  const float u = float(h >> 40) * (1.0f / 16777216.0f);
  store_dt(dst, p.dt, size_t(gid), p.lo + u * (p.hi - p.lo));
}

kernel void dense_fill_rand_q8_k(device int8_t* q [[buffer(0)]],
                                 constant RandParams& p [[buffer(1)]],
                                 uint gid [[thread_position_in_grid]]) {
  if (uint64_t(gid) >= p.count) return;
  const uint64_t h = splitmix64(p.seed ^ uint64_t(gid));
  q[gid] = int8_t(int(h % 255ull) - 127);
}
)msl";

constexpr const char* kLib = "metal_dense";

struct HostEpilogue {
  float alpha;
  float softcap;
  int32_t act;
  int32_t glu;
  float gate_cap;
  float up_cap;
  int32_t has_mul;
  int32_t has_res;
  int32_t ld_aux;
};

HostEpilogue pack_ep(const Epilogue& e) {
  return {e.alpha, e.softcap, static_cast<int32_t>(e.act), static_cast<int32_t>(e.glu),
          e.gate_cap, e.up_cap, e.mul ? 1 : 0, e.residual ? 1 : 0, e.ld_aux};
}

}  // namespace

Status gemv(backend::Stream& s, const GemvArgs& a, const GemvConfig& cfg) {
  if (!a.w.data || !a.x || !a.y || a.w.n <= 0 || a.w.k <= 0 || a.batch <= 0)
    return invalid_argument("metal dense::gemv: bad arguments");
  if ((reinterpret_cast<uintptr_t>(a.w.data) & 15) != 0)
    return invalid_argument("metal dense::gemv: weight data must be 16-byte aligned");
  if ((a.w.k % 16) != 0)
    return invalid_argument("metal dense::gemv: K must be a multiple of 16");
  if (a.ldx != 0 && (a.ldx < a.w.k || (a.ldx % 4) != 0))
    return invalid_argument("metal dense::gemv: ldx must be >= K and a multiple of 4");
  if (a.ldy != 0 && a.ldy < a.w.n)
    return invalid_argument("metal dense::gemv: ldy must be >= N");
  const bool glu = a.ep.glu != GluKind::kNone;
  if (glu && !a.w_up.data) return invalid_argument("metal dense::gemv: GLU requires w_up");
  if (glu && (reinterpret_cast<uintptr_t>(a.w_up.data) & 15) != 0)
    return invalid_argument("metal dense::gemv: w_up data must be 16-byte aligned");
  if (a.w.type == WeightType::kQ8) {
    TS_RETURN_IF_ERROR(check_q8_shape(a.w.n, a.w.k, a.w.group));
    if (!a.w.scales) return invalid_argument("metal dense::gemv: kQ8 requires scales");
    if (glu && (a.w_up.type != WeightType::kQ8 || !a.w_up.scales || a.w_up.group != a.w.group ||
                a.w_up.n != a.w.n || a.w_up.k != a.w.k))
      return invalid_argument("metal dense::gemv: kQ8 GLU requires matching kQ8 w_up");
  }
  if (a.w.type == WeightType::kQ6) {
    if (!a.w.scales || (a.w.k % kQ6Group) != 0 || a.w.group != kQ6Group)
      return invalid_argument("metal dense::gemv: kQ6 requires scales, K %% 128 == 0, group == 128");
    if (glu && (a.w_up.type != WeightType::kQ6 || !a.w_up.scales || a.w_up.group != kQ6Group ||
                a.w_up.n != a.w.n || a.w_up.k != a.w.k))
      return invalid_argument("metal dense::gemv: kQ6 GLU requires matching kQ6 w_up");
  }
  if (cfg.lanes_per_row != 0 &&
      (cfg.lanes_per_row < 4 || cfg.lanes_per_row > 32 || (cfg.lanes_per_row & (cfg.lanes_per_row - 1)) != 0))
    return invalid_argument("metal dense::gemv: lanes_per_row must be a power of two in [4, 32]");
  if (cfg.ksplit != 0 && (cfg.ksplit < 1 || cfg.ksplit > 8 || (cfg.ksplit & (cfg.ksplit - 1)) != 0))
    return invalid_argument("metal dense::gemv: ksplit must be 1, 2, 4 or 8");
  const int eff_ldx = a.ldx ? a.ldx : a.w.k;
  if (cfg.path == GemvPath::kWmma) {
    const bool wmma_ok = a.w.type == WeightType::kQ8 && (a.x_type == DType::kF16 || a.x_type == DType::kBF16) &&
                         (a.w.k % 64) == 0 && (a.w.group == 0 || a.w.group >= 64) &&
                         (reinterpret_cast<uintptr_t>(a.x) & 15) == 0 && (eff_ldx % 8) == 0;
    if (!wmma_ok)
      return invalid_argument("metal dense::gemv: the WMMA path needs q8 weights, f16/bf16 x, K %% 64 == 0, "
                              "group 0 or >= 64, 16-byte aligned x rows");
  }

  struct alignas(16) Params {
    int32_t w_type, n, k, group, groups, x_type, ldx, batch, y_type, ldy;
    int32_t has_seg0, seg_row0, has_seg1, seg_row1, nv_nsegs, pad0;
    int32_t nv_seg_end[4];
    float nv_seg_sc[4];
    HostEpilogue ep;
  } p{};
  p.w_type = static_cast<int32_t>(a.w.type);
  p.n = a.w.n;
  p.k = a.w.k;
  p.group = effective_group(a.w.k, a.w.group);
  p.groups = groups_per_row(a.w.k, a.w.group);
  p.x_type = static_cast<int32_t>(a.x_type);
  p.ldx = a.ldx ? a.ldx : a.w.k;
  p.batch = a.batch;
  p.y_type = static_cast<int32_t>(a.y_type);
  p.ldy = a.ldy ? a.ldy : a.w.n;
  p.has_seg0 = a.x_seg[0] ? 1 : 0;
  p.seg_row0 = a.seg_row[0];
  p.has_seg1 = a.x_seg[1] ? 1 : 0;
  p.seg_row1 = a.seg_row[1];
  p.nv_nsegs = a.w.nvfp4_num_segments;
  for (int i = 0; i < 4; ++i) {
    if (a.w.nvfp4_num_segments > 0 && i < a.w.nvfp4_num_segments) {
      p.nv_seg_end[i] = (i < a.w.nvfp4_num_segments - 1) ? a.w.nvfp4_seg_end[i] : INT_MAX;
      p.nv_seg_sc[i] = a.w.nvfp4_seg_scale[i];
    } else {
      p.nv_seg_end[i] = INT_MAX;
      p.nv_seg_sc[i] = a.w.nvfp4_gscale;
    }
  }
  p.ep = pack_ep(a.ep);

  const void* dummy = a.y;
  const bool seg_aligned64 = (!a.x_seg[0] || (a.seg_row[0] & 63) == 0) && (!a.x_seg[1] || (a.seg_row[1] & 63) == 0);
  const bool seg_aligned32 = (!a.x_seg[0] || (a.seg_row[0] & 31) == 0) && (!a.x_seg[1] || (a.seg_row[1] & 31) == 0);
  const bool seg_aligned = (!a.x_seg[0] || (a.seg_row[0] & 3) == 0) && (!a.x_seg[1] || (a.seg_row[1] & 3) == 0);
  const bool x_aligned16 = (reinterpret_cast<uintptr_t>(a.x) & 15) == 0 &&
                           (!a.x_seg[0] || (reinterpret_cast<uintptr_t>(a.x_seg[0]) & 15) == 0) &&
                           (!a.x_seg[1] || (reinterpret_cast<uintptr_t>(a.x_seg[1]) & 15) == 0);
  if (a.w.type == WeightType::kQ6) {
    const bool x_is_16b = (a.x_type == DType::kBF16 || a.x_type == DType::kF16);
    if (x_is_16b && !glu && seg_aligned64 && x_aligned16 && (p.ldx & 7) == 0 && a.batch >= 24) {
      mtl::BufferArg bufs[8] = {
          {0, a.w.data},
          {1, a.w.scales},
          {2, a.x},
          {3, a.x_seg[0] ? a.x_seg[0] : a.x},
          {4, a.x_seg[1] ? a.x_seg[1] : a.x},
          {5, a.y},
          {6, a.ep.mul ? a.ep.mul : dummy},
          {7, a.ep.residual ? a.ep.residual : dummy},
      };
      mtl::BytesArg bytes[1] = {{8, &p, sizeof(p)}};
      mtl::Dispatch d;
      d.library_name = kLib;
      d.msl_source = kDenseMsl;
      d.kernel_name = "dense_q6_gemm32x64_k";
      d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.w.n), 64);
      d.grid[1] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.batch), 32);
      d.tg[0] = 128;
      d.bufs = bufs;
      d.num_bufs = 8;
      d.bytes = bytes;
      d.num_bytes = 1;
      return mtl::dispatch(s, d);
    }
    const bool seg_aligned16 = (!a.x_seg[0] || (a.seg_row[0] & 15) == 0) && (!a.x_seg[1] || (a.seg_row[1] & 15) == 0);
    if (x_is_16b && !glu && seg_aligned16 && x_aligned16 && (p.ldx & 7) == 0 && a.batch >= 2 && a.batch <= 8) {
      mtl::BufferArg bufs[8] = {
          {0, a.w.data},
          {1, a.w.scales},
          {2, a.x},
          {3, a.x_seg[0] ? a.x_seg[0] : a.x},
          {4, a.x_seg[1] ? a.x_seg[1] : a.x},
          {5, a.y},
          {6, a.ep.mul ? a.ep.mul : dummy},
          {7, a.ep.residual ? a.ep.residual : dummy},
      };
      mtl::BytesArg bytes[1] = {{8, &p, sizeof(p)}};
      mtl::Dispatch d;
      d.library_name = kLib;
      d.msl_source = kDenseMsl;
      d.kernel_name = "dense_q6_gemm8x16_k128_k";
      d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.w.n), 16u);
      d.grid[1] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.batch), 8u);
      d.tg[0] = 128;
      d.bufs = bufs;
      d.num_bufs = 8;
      d.bytes = bytes;
      d.num_bytes = 1;
      return mtl::dispatch(s, d);
    }
    if (x_is_16b && glu && !a.x_seg[0] && !a.x_seg[1] && x_aligned16 && (p.ldx & 7) == 0 && a.batch >= 2 && a.batch <= 8) {
      mtl::BufferArg bufs[8] = {
          {0, a.w.data},
          {1, a.w.scales},
          {2, a.w_up.data},
          {3, a.w_up.scales},
          {4, a.x},
          {5, a.y},
          {6, a.ep.mul ? a.ep.mul : dummy},
          {7, a.ep.residual ? a.ep.residual : dummy},
      };
      mtl::BytesArg bytes[1] = {{8, &p, sizeof(p)}};
      mtl::Dispatch d;
      d.library_name = kLib;
      d.msl_source = kDenseMsl;
      d.kernel_name = "dense_q6_gemm8x16_k128_glu_k";
      d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.w.n), 16u);
      d.grid[1] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.batch), 8u);
      d.tg[0] = 128;
      d.bufs = bufs;
      d.num_bufs = 8;
      d.bytes = bytes;
      d.num_bytes = 1;
      return mtl::dispatch(s, d);
    }
    if (x_is_16b && !glu && seg_aligned64 && x_aligned16 && (p.ldx & 7) == 0 && a.batch >= 9) {
      mtl::BufferArg bufs[8] = {
          {0, a.w.data},
          {1, a.w.scales},
          {2, a.x},
          {3, a.x_seg[0] ? a.x_seg[0] : a.x},
          {4, a.x_seg[1] ? a.x_seg[1] : a.x},
          {5, a.y},
          {6, a.ep.mul ? a.ep.mul : dummy},
          {7, a.ep.residual ? a.ep.residual : dummy},
      };
      mtl::BytesArg bytes[1] = {{8, &p, sizeof(p)}};
      mtl::Dispatch d;
      d.library_name = kLib;
      d.msl_source = kDenseMsl;
      d.kernel_name = "dense_q6_gemm16x64_k";
      d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.w.n), 64);
      d.grid[1] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.batch), 16);
      d.tg[0] = 128;
      d.bufs = bufs;
      d.num_bufs = 8;
      d.bytes = bytes;
      d.num_bytes = 1;
      return mtl::dispatch(s, d);
    }
    if (!glu && seg_aligned && a.batch >= 2 && a.batch <= 8) {
      mtl::BufferArg bufs[8] = {
          {0, a.w.data},
          {1, a.w.scales},
          {2, a.x},
          {3, a.x_seg[0] ? a.x_seg[0] : a.x},
          {4, a.x_seg[1] ? a.x_seg[1] : a.x},
          {5, a.y},
          {6, a.ep.mul ? a.ep.mul : dummy},
          {7, a.ep.residual ? a.ep.residual : dummy},
      };
      mtl::BytesArg bytes[1] = {{8, &p, sizeof(p)}};
      mtl::Dispatch d;
      d.library_name = kLib;
      d.msl_source = kDenseMsl;
      d.kernel_name = "dense_q6_2r_batched_k";
      d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.w.n), 8);
      d.grid[1] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.batch), 8);
      d.tg[0] = 128;
      d.bufs = bufs;
      d.num_bufs = 8;
      d.bytes = bytes;
      d.num_bytes = 1;
      return mtl::dispatch(s, d);
    }
    if (!glu && seg_aligned && a.batch == 1) {
      mtl::BufferArg bufs[8] = {
          {0, a.w.data},
          {1, a.w.scales},
          {2, a.x},
          {3, a.x_seg[0] ? a.x_seg[0] : a.x},
          {4, a.x_seg[1] ? a.x_seg[1] : a.x},
          {5, a.y},
          {6, a.ep.mul ? a.ep.mul : dummy},
          {7, a.ep.residual ? a.ep.residual : dummy},
      };
      mtl::BytesArg bytes[1] = {{8, &p, sizeof(p)}};
      mtl::Dispatch d;
      d.library_name = kLib;
      d.msl_source = kDenseMsl;
      const bool fast_bf16 = (a.x_type == DType::kBF16 && x_aligned16);
      d.kernel_name = fast_bf16 ? "dense_q6_4r_bf16_k" : "dense_q6_4r_k";
      d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.w.n), fast_bf16 ? 4u : 16u);
      d.grid[1] = 1;
      d.tg[0] = 128;
      d.bufs = bufs;
      d.num_bufs = 8;
      d.bytes = bytes;
      d.num_bytes = 1;
      return mtl::dispatch(s, d);
    }
    if (glu && a.batch == 1 && !a.x_seg[0] && !a.x_seg[1]) {
      mtl::BufferArg bufs[8] = {
          {0, a.w.data},
          {1, a.w.scales},
          {2, a.w_up.data},
          {3, a.w_up.scales},
          {4, a.x},
          {5, a.y},
          {6, a.ep.mul ? a.ep.mul : dummy},
          {7, a.ep.residual ? a.ep.residual : dummy},
      };
      mtl::BytesArg bytes[1] = {{8, &p, sizeof(p)}};
      mtl::Dispatch d;
      d.library_name = kLib;
      d.msl_source = kDenseMsl;
      const bool fast_bf16 = (a.x_type == DType::kBF16 && x_aligned16);
      d.kernel_name = fast_bf16 ? "dense_q6_4r_bf16_glu_k" : "dense_q6_4r_glu_k";
      d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.w.n), fast_bf16 ? 4u : 16u);
      d.grid[1] = 1;
      d.tg[0] = 128;
      d.bufs = bufs;
      d.num_bufs = 8;
      d.bytes = bytes;
      d.num_bytes = 1;
      return mtl::dispatch(s, d);
    }
  }
  if (a.w.type == WeightType::kQ8 && a.x_type == DType::kBF16 && !glu && seg_aligned64 &&
      (a.w.k & 31) == 0 && (p.ldx & 7) == 0 && a.batch >= 24) {
    mtl::BufferArg bufs[8] = {
        {0, a.w.data},
        {1, a.w.scales},
        {2, a.x},
        {3, a.x_seg[0] ? a.x_seg[0] : a.x},
        {4, a.x_seg[1] ? a.x_seg[1] : a.x},
        {5, a.y},
        {6, a.ep.mul ? a.ep.mul : dummy},
        {7, a.ep.residual ? a.ep.residual : dummy},
    };
    mtl::BytesArg bytes[1] = {{8, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kDenseMsl;
    d.kernel_name = "dense_q8_bf16_gemm32_k";
    d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.w.n), 64);
    d.grid[1] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.batch), 32);
    d.tg[0] = 128;
    d.bufs = bufs;
    d.num_bufs = 8;
    d.bytes = bytes;
    d.num_bytes = 1;
    return mtl::dispatch(s, d);
  }
  const bool seg_aligned16_q8 = (!a.x_seg[0] || (a.seg_row[0] & 15) == 0) && (!a.x_seg[1] || (a.seg_row[1] & 15) == 0);
  if (a.w.type == WeightType::kQ8 && a.x_type == DType::kBF16 && !glu && seg_aligned16_q8 && x_aligned16 &&
      (a.w.k & 127) == 0 && (p.ldx & 7) == 0 && p.group >= 16 && (p.group & 15) == 0 &&
      a.batch >= 2 && a.batch <= 8) {
    mtl::BufferArg bufs[8] = {
        {0, a.w.data},
        {1, a.w.scales},
        {2, a.x},
        {3, a.x_seg[0] ? a.x_seg[0] : a.x},
        {4, a.x_seg[1] ? a.x_seg[1] : a.x},
        {5, a.y},
        {6, a.ep.mul ? a.ep.mul : dummy},
        {7, a.ep.residual ? a.ep.residual : dummy},
    };
    mtl::BytesArg bytes[1] = {{8, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kDenseMsl;
    d.kernel_name = "dense_q8_bf16_gemm8x16_k128_k";
    d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.w.n), 16u);
    d.grid[1] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.batch), 8u);
    d.tg[0] = 128;
    d.bufs = bufs;
    d.num_bufs = 8;
    d.bytes = bytes;
    d.num_bytes = 1;
    return mtl::dispatch(s, d);
  }
  if (a.w.type == WeightType::kQ8 && a.x_type == DType::kBF16 && !glu && seg_aligned32 &&
      (a.w.k & 31) == 0 && (p.ldx & 3) == 0 && a.batch == 8) {
    mtl::BufferArg bufs[8] = {
        {0, a.w.data},
        {1, a.w.scales},
        {2, a.x},
        {3, a.x_seg[0] ? a.x_seg[0] : a.x},
        {4, a.x_seg[1] ? a.x_seg[1] : a.x},
        {5, a.y},
        {6, a.ep.mul ? a.ep.mul : dummy},
        {7, a.ep.residual ? a.ep.residual : dummy},
    };
    mtl::BytesArg bytes[1] = {{8, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kDenseMsl;
    d.kernel_name = "dense_q8_bf16_gemm8x32_k";
    d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.w.n), 32);
    d.grid[1] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.batch), 8);
    d.tg[0] = 64;
    d.bufs = bufs;
    d.num_bufs = 8;
    d.bytes = bytes;
    d.num_bytes = 1;
    return mtl::dispatch(s, d);
  }
  if (a.w.type == WeightType::kQ8 && a.x_type == DType::kBF16 && !glu && seg_aligned64 &&
      (a.w.k & 31) == 0 && (p.ldx & 7) == 0 && a.batch >= 9) {
    mtl::BufferArg bufs[8] = {
        {0, a.w.data},
        {1, a.w.scales},
        {2, a.x},
        {3, a.x_seg[0] ? a.x_seg[0] : a.x},
        {4, a.x_seg[1] ? a.x_seg[1] : a.x},
        {5, a.y},
        {6, a.ep.mul ? a.ep.mul : dummy},
        {7, a.ep.residual ? a.ep.residual : dummy},
    };
    mtl::BytesArg bytes[1] = {{8, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kDenseMsl;
    d.kernel_name = "dense_q8_bf16_gemm_k";
    d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.w.n), 64);
    d.grid[1] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.batch), 16);
    d.tg[0] = 128;
    d.bufs = bufs;
    d.num_bufs = 8;
    d.bytes = bytes;
    d.num_bytes = 1;
    return mtl::dispatch(s, d);
  }
  if (a.w.type == WeightType::kQ8 && a.x_type == DType::kBF16 && !glu && seg_aligned &&
      (a.w.k & 15) == 0 && a.batch >= 2 && a.batch <= 7) {
    mtl::BufferArg bufs[8] = {
        {0, a.w.data},
        {1, a.w.scales},
        {2, a.x},
        {3, a.x_seg[0] ? a.x_seg[0] : a.x},
        {4, a.x_seg[1] ? a.x_seg[1] : a.x},
        {5, a.y},
        {6, a.ep.mul ? a.ep.mul : dummy},
        {7, a.ep.residual ? a.ep.residual : dummy},
    };
    mtl::BytesArg bytes[1] = {{8, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kDenseMsl;
    d.kernel_name = "dense_q8_2r_batched_k";
    d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.w.n), 8);
    d.grid[1] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.batch), 5);
    d.tg[0] = 128;
    d.bufs = bufs;
    d.num_bufs = 8;
    d.bytes = bytes;
    d.num_bytes = 1;
    return mtl::dispatch(s, d);
  }
  if (a.w.type == WeightType::kQ8 && a.x_type == DType::kBF16 && !glu && seg_aligned &&
      (a.w.k & 15) == 0 && a.batch == 1) {
    mtl::BufferArg bufs[8] = {
        {0, a.w.data},
        {1, a.w.scales},
        {2, a.x},
        {3, a.x_seg[0] ? a.x_seg[0] : a.x},
        {4, a.x_seg[1] ? a.x_seg[1] : a.x},
        {5, a.y},
        {6, a.ep.mul ? a.ep.mul : dummy},
        {7, a.ep.residual ? a.ep.residual : dummy},
    };
    mtl::BytesArg bytes[1] = {{8, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kDenseMsl;
    d.kernel_name = "dense_q8_4r_k";
    d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.w.n), 16);
    d.grid[1] = 1;
    d.tg[0] = 128;
    d.bufs = bufs;
    d.num_bufs = 8;
    d.bytes = bytes;
    d.num_bytes = 1;
    return mtl::dispatch(s, d);
  }
  if (a.w.type == WeightType::kQ8 && a.w_up.type == WeightType::kQ8 && a.w_up.scales &&
      a.x_type == DType::kBF16 && a.ep.glu == GluKind::kSilu && a.batch == 1 &&
      !a.x_seg[0] && !a.x_seg[1] && (a.w.k & 15) == 0) {
    mtl::BufferArg bufs[8] = {
        {0, a.w.data},
        {1, a.w.scales},
        {2, a.w_up.data},
        {3, a.w_up.scales},
        {4, a.x},
        {5, a.y},
        {6, a.ep.mul ? a.ep.mul : dummy},
        {7, a.ep.residual ? a.ep.residual : dummy},
    };
    mtl::BytesArg bytes[1] = {{8, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kDenseMsl;
    d.kernel_name = "dense_q8_4r_glu_k";
    d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.w.n), 16);
    d.grid[1] = 1;
    d.tg[0] = 128;
    d.bufs = bufs;
    d.num_bufs = 8;
    d.bytes = bytes;
    d.num_bytes = 1;
    return mtl::dispatch(s, d);
  }
  if (a.w.type == WeightType::kBF16 && a.x_type == DType::kBF16 && !a.x_seg[0] && !a.x_seg[1] &&
      (a.w.k & 31) == 0 && (p.ldx & 7) == 0 && a.batch >= 16) {
    mtl::BufferArg bufs[6] = {
        {0, a.w.data},
        {1, glu ? a.w_up.data : a.w.data},
        {2, a.x},
        {3, a.y},
        {4, a.ep.mul ? a.ep.mul : dummy},
        {5, a.ep.residual ? a.ep.residual : dummy},
    };
    mtl::BytesArg bytes[1] = {{6, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kDenseMsl;
    d.kernel_name = "dense_bf16_gemm_k";
    d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.w.n), 64);
    d.grid[1] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.batch), 16);
    d.tg[0] = 128;
    d.bufs = bufs;
    d.num_bufs = 6;
    d.bytes = bytes;
    d.num_bytes = 1;
    return mtl::dispatch(s, d);
  }
  if (a.w.type == WeightType::kBF16 && a.x_type == DType::kBF16 && !a.x_seg[0] && !a.x_seg[1] &&
      (a.w.k & 7) == 0 && (p.ldx & 7) == 0) {
    mtl::BufferArg bufs[6] = {
        {0, a.w.data},
        {1, glu ? a.w_up.data : a.w.data},
        {2, a.x},
        {3, a.y},
        {4, a.ep.mul ? a.ep.mul : dummy},
        {5, a.ep.residual ? a.ep.residual : dummy},
    };
    mtl::BytesArg bytes[1] = {{6, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kDenseMsl;
    d.kernel_name = "dense_bf16_batched_k";
    d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.w.n), 4);
    d.grid[1] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.batch), 5);
    d.tg[0] = 128;
    d.bufs = bufs;
    d.num_bufs = 6;
    d.bytes = bytes;
    d.num_bytes = 1;
    return mtl::dispatch(s, d);
  }
  const void* sc_ptr = (a.w.type == WeightType::kNvfp4) ? static_cast<const void*>(a.w.nvfp4_scales)
                                                        : static_cast<const void*>(a.w.scales);
  const void* sc_up_ptr = glu ? ((a.w_up.type == WeightType::kNvfp4) ? static_cast<const void*>(a.w_up.nvfp4_scales)
                                                                     : static_cast<const void*>(a.w_up.scales))
                              : dummy;
  mtl::BufferArg bufs[10] = {
      {0, a.w.data},
      {1, sc_ptr ? sc_ptr : dummy},
      {2, glu ? a.w_up.data : a.w.data},
      {3, sc_up_ptr ? sc_up_ptr : dummy},
      {4, a.x},
      {5, a.x_seg[0] ? a.x_seg[0] : a.x},
      {6, a.x_seg[1] ? a.x_seg[1] : a.x},
      {7, a.y},
      {8, a.ep.mul ? a.ep.mul : dummy},
      {9, a.ep.residual ? a.ep.residual : dummy},
  };
  mtl::BytesArg bytes[1] = {{10, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kDenseMsl;
  d.kernel_name = "dense_gemv_k";
  d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.w.n), 8);
  d.grid[1] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.batch), 4);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 10;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status gemm_prefill(backend::Stream& s, const GemmArgs& a) {
  if (!a.w.data || !a.w.scales || !a.x || !a.y ||
      (a.w.type != WeightType::kQ8 && a.w.type != WeightType::kQ6) ||
      a.m <= 0 || a.w.n <= 0 || a.w.k <= 0)
    return invalid_argument("metal dense::gemm_prefill: bad arguments");
  if (a.w.type == WeightType::kQ6) {
    if ((a.w.k % kQ6Group) != 0 || a.w.group != kQ6Group)
      return invalid_argument("metal dense::gemm_prefill: kQ6 requires K %% 128 == 0 and group == 128");
    const int ldx = a.ldx ? a.ldx : a.w.k;
    if ((ldx & 7) != 0 || (reinterpret_cast<uintptr_t>(a.x) & 15) != 0) {
      GemvArgs g;
      g.w = a.w;
      g.x = a.x;
      g.x_type = DType::kF16;
      g.ldx = ldx;
      g.batch = a.m;
      g.y = a.y;
      g.y_type = a.y_type;
      g.ldy = a.ldy;
      g.ep = a.ep;
      return gemv(s, g);
    }
    struct alignas(16) Params {
      int32_t w_type, n, k, group, groups, x_type, ldx, batch, y_type, ldy;
      int32_t has_seg0, seg_row0, has_seg1, seg_row1, nv_nsegs, pad0;
      int32_t nv_seg_end[4];
      float nv_seg_sc[4];
      HostEpilogue ep;
    } p{};
    p.w_type = static_cast<int32_t>(WeightType::kQ6);
    p.n = a.w.n;
    p.k = a.w.k;
    p.group = kQ6Group;
    p.groups = a.w.k / kQ6Group;
    p.x_type = static_cast<int32_t>(DType::kF16);
    p.ldx = ldx;
    p.batch = a.m;
    p.y_type = static_cast<int32_t>(a.y_type);
    p.ldy = a.ldy ? a.ldy : a.w.n;
    p.ep = pack_ep(a.ep);

    const void* dummy = a.y;
    mtl::BufferArg bufs[8] = {
        {0, a.w.data},
        {1, a.w.scales},
        {2, a.x},
        {3, a.x},
        {4, a.x},
        {5, a.y},
        {6, a.ep.mul ? a.ep.mul : dummy},
        {7, a.ep.residual ? a.ep.residual : dummy},
    };
    mtl::BytesArg bytes[1] = {{8, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kDenseMsl;
    d.kernel_name = "dense_q6_gemm32x64_k";
    d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.w.n), 64u);
    d.grid[1] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.m), 32u);
    d.tg[0] = 128u;
    d.bufs = bufs;
    d.num_bufs = 8;
    d.bytes = bytes;
    d.num_bytes = 1;
    return mtl::dispatch(s, d);
  }
  if ((a.w.k % 32) != 0) {
    GemvArgs g;
    g.w = a.w;
    g.x = a.x;
    g.x_type = DType::kF16;
    g.ldx = a.ldx;
    g.batch = a.m;
    g.y = a.y;
    g.y_type = a.y_type;
    g.ldy = a.ldy;
    g.ep = a.ep;
    return gemv(s, g);
  }
  struct Params {
    int32_t m, n, k, group, groups, ldx, y_type, ldy;
    HostEpilogue ep;
  } p{};
  p.m = a.m;
  p.n = a.w.n;
  p.k = a.w.k;
  p.group = effective_group(a.w.k, a.w.group);
  p.groups = groups_per_row(a.w.k, a.w.group);
  p.ldx = a.ldx ? a.ldx : a.w.k;
  p.y_type = static_cast<int32_t>(a.y_type);
  p.ldy = a.ldy ? a.ldy : a.w.n;
  p.ep = pack_ep(a.ep);

  const void* dummy = a.y;
  mtl::BufferArg bufs[6] = {
      {0, a.w.data},
      {1, a.w.scales},
      {2, a.x},
      {3, a.y},
      {4, a.ep.mul ? a.ep.mul : dummy},
      {5, a.ep.residual ? a.ep.residual : dummy},
  };
  mtl::BytesArg bytes[1] = {{6, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kDenseMsl;
  d.kernel_name = "dense_q8_gemm_k";
  d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.w.n), 64);
  d.grid[1] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.m), 32);
  d.tg[0] = 128;
  d.bufs = bufs;
  d.num_bufs = 6;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status dequantize_to_f16(backend::Stream& s, const DenseWeights& w, void* dst) {
  if (!w.data || !w.scales || !dst ||
      (w.type != WeightType::kQ8 && w.type != WeightType::kQ6) ||
      w.n <= 0 || w.k <= 0)
    return invalid_argument("metal dense::dequantize_to_f16: bad arguments");
  if (w.type == WeightType::kQ6) {
    if ((w.k % kQ6Group) != 0 || w.group != kQ6Group)
      return invalid_argument("metal dense::dequantize_to_f16: kQ6 requires K %% 128 == 0 and group == 128");
    struct {
      int32_t n, k, group, groups;
    } p{w.n, w.k, kQ6Group, w.k / kQ6Group};
    mtl::BufferArg bufs[3] = {{0, w.data}, {1, w.scales}, {2, dst}};
    mtl::BytesArg bytes[1] = {{3, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kDenseMsl;
    d.kernel_name = "dense_dequant_q6_f16_k";
    const size_t total16 = static_cast<size_t>(w.n) * static_cast<size_t>(w.k >> 4);
    d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(total16), 256);
    d.tg[0] = 256;
    d.bufs = bufs;
    d.num_bufs = 3;
    d.bytes = bytes;
    d.num_bytes = 1;
    return mtl::dispatch(s, d);
  }
  struct {
    int32_t n, k, group, groups;
  } p{w.n, w.k, effective_group(w.k, w.group), groups_per_row(w.k, w.group)};
  mtl::BufferArg bufs[3] = {{0, w.data}, {1, w.scales}, {2, dst}};
  mtl::BytesArg bytes[1] = {{3, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kDenseMsl;
  d.kernel_name = "dense_dequant_f16_k";
  d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(static_cast<size_t>(w.n) * w.k), 256);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 3;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status fill_random_bytes(backend::Stream& s, void* dst, size_t nbytes, uint64_t seed) {
  if (!dst || nbytes == 0) return Status::ok();
  struct {
    uint64_t count, seed;
    int32_t dt;
    float lo, hi;
  } p{nbytes, seed, 0, 0.0f, 1.0f};
  mtl::BufferArg bufs[1] = {{0, dst}};
  mtl::BytesArg bytes[1] = {{1, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kDenseMsl;
  d.kernel_name = "dense_fill_rand_bytes_k";
  d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(nbytes), 256);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 1;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status fill_random(backend::Stream& s, void* dst, DType t, size_t count, uint64_t seed, float lo, float hi) {
  if (!dst || count == 0) return Status::ok();
  struct {
    uint64_t count, seed;
    int32_t dt;
    float lo, hi;
  } p{count, seed, static_cast<int32_t>(t), lo, hi};
  mtl::BufferArg bufs[1] = {{0, dst}};
  mtl::BytesArg bytes[1] = {{1, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kDenseMsl;
  d.kernel_name = "dense_fill_rand_k";
  d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(count), 256);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 1;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status fill_random_q8(backend::Stream& s, const DenseWeights& w, uint64_t seed, float scale_lo, float scale_hi) {
  if (!w.data || !w.scales || w.n <= 0 || w.k <= 0) return invalid_argument("metal dense::fill_random_q8: bad args");
  const size_t nq = static_cast<size_t>(w.n) * static_cast<size_t>(w.k);
  const size_t ns = static_cast<size_t>(w.n) * static_cast<size_t>(groups_per_row(w.k, w.group));
  struct {
    uint64_t count, seed;
    int32_t dt;
    float lo, hi;
  } p{nq, seed, 0, 0.0f, 0.0f};
  mtl::BufferArg bufs[1] = {{0, const_cast<void*>(w.data)}};
  mtl::BytesArg bytes[1] = {{1, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kDenseMsl;
  d.kernel_name = "dense_fill_rand_q8_k";
  d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(nq), 256);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 1;
  d.bytes = bytes;
  d.num_bytes = 1;
  TS_RETURN_IF_ERROR(mtl::dispatch(s, d));
  return fill_random(s, const_cast<float*>(w.scales), DType::kF32, ns, seed ^ 0x55aa55aaULL, scale_lo, scale_hi);
}

}  // namespace dense
}  // namespace kernels
}  // namespace ts
