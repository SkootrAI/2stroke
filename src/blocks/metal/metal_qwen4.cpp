// Apple Metal implementations of Qwen4 MoE kernels (blocks/qwen4_ops.h).
#include <algorithm>

#include "backend/metal/metal_backend.h"
#include "blocks/qwen4_ops.h"

namespace ts {
namespace blocks {
namespace {

namespace mtl = backend::metal;
constexpr const char* kLib = "qwen4_ops";

constexpr const char* kQwen4Msl = R"msl(
#include <metal_stdlib>
using namespace metal;

inline float bf16_to_f32(uint16_t u) { return as_type<float>(uint32_t(u) << 16); }
inline float4 bf16x4_to_f32x4_u2(uint2 v) {
  return as_type<float4>(uint4(v.x << 16, v.x & 0xffff0000u, v.y << 16, v.y & 0xffff0000u));
}
inline uint16_t f32_to_bf16(float f) {
  uint32_t u = as_type<uint32_t>(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x0040u);
  uint32_t r = 0x7fffu + ((u >> 16) & 1u);
  return uint16_t((u + r) >> 16);
}
inline uint16_t f32_to_bf16_fast(float f) {
  uint32_t u = as_type<uint32_t>(f);
  uint32_t r = 0x7fffu + ((u >> 16) & 1u);
  return uint16_t((u + r) >> 16);
}
inline float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float sigmoid_fast(float x) { return 1.0f / (1.0f + fast::exp(-x)); }
inline float silu_f(float x) { return x / (1.0f + exp(-x)); }
inline float silu_fast(float x) { return x / (1.0f + fast::exp(-x)); }

inline float e4m3_raw_f(uint8_t b) {
  uint16_t h = uint16_t(((uint32_t(b) & 0x7fu) << 7) | ((uint32_t(b) & 0x80u) << 8));
  return float(as_type<half>(h));
}
inline float e4m3_f(uint8_t b) {
  return e4m3_raw_f(b) * 256.0f;
}
inline half4 e4m3x4_to_h4_raw(uint32_t w) {
  const ushort4 u = ushort4(as_type<uchar4>(w));
  return as_type<half4>(ushort4(((u & 0x7fu) << 7) | ((u & 0x80u) << 8)));
}
inline uint32_t pack_bf16x2(float a, float b) {
  return uint32_t(f32_to_bf16(a)) | (uint32_t(f32_to_bf16(b)) << 16);
}
inline uint32_t pack_bf16x2_fast(float a, float b) {
  return uint32_t(f32_to_bf16_fast(a)) | (uint32_t(f32_to_bf16_fast(b)) << 16);
}

struct HcExpandP { int32_t ldx, tokens, hc_count, width; };
kernel void hc_expand_k(device const uint16_t* x [[buffer(0)]],
                        device uint16_t* hyper [[buffer(1)]],
                        constant HcExpandP& p [[buffer(2)]],
                        uint2 gid [[thread_position_in_grid]]) {
  const int d = int(gid.x);
  const int t = int(gid.y);
  if (d >= p.width || t >= p.tokens) return;
  const uint16_t v = x[size_t(t) * p.ldx + d];
  device uint16_t* dst = hyper + size_t(t) * (p.hc_count * p.width);
  for (int c = 0; c < p.hc_count; ++c) dst[c * p.width + d] = v;
}

struct GroupNormP { int32_t tokens, groups, group_size; float eps, gain_bias; };
kernel void grouped_rmsnorm_k(device const uint16_t* x [[buffer(0)]],
                              device const uint16_t* gain [[buffer(1)]],
                              device uint16_t* out [[buffer(2)]],
                              constant GroupNormP& p [[buffer(3)]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint2 bid [[threadgroup_position_in_grid]],
                              uint simd_lane [[thread_index_in_simdgroup]],
                              uint simd_id [[simdgroup_index_in_threadgroup]]) {
  const int g = int(bid.x);
  const int t = int(bid.y);
  if (g >= p.groups || t >= p.tokens) return;
  const size_t base = (size_t(t) * p.groups + g) * p.group_size;
  device const uint16_t* xp = x + base;
  device const uint16_t* gp = gain + size_t(g) * p.group_size;
  device uint16_t* op = out + base;
  threadgroup float red[8];
  if (p.group_size == 2048) {
    // Fast single-pass vectorized path for Qwen4 width=2048 (256 threads x 8 BF16 = 2048).
    // Prefetch gain before reduction barrier to hide load latency.
    const uint4 xv = reinterpret_cast<device const uint4*>(xp)[tid];
    const uint4 gv = reinterpret_cast<device const uint4*>(gp)[tid];
    const float v0 = as_type<float>(xv.x << 16), v1 = as_type<float>(xv.x & 0xffff0000u);
    const float v2 = as_type<float>(xv.y << 16), v3 = as_type<float>(xv.y & 0xffff0000u);
    const float v4 = as_type<float>(xv.z << 16), v5 = as_type<float>(xv.z & 0xffff0000u);
    const float v6 = as_type<float>(xv.w << 16), v7 = as_type<float>(xv.w & 0xffff0000u);
    float ss = fma(v0, v0, fma(v1, v1, fma(v2, v2, fma(v3, v3, fma(v4, v4, fma(v5, v5, fma(v6, v6, v7 * v7)))))));
    float ws = simd_sum(ss);
    if (simd_lane == 0) red[simd_id] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (red[0] + red[1]) + (red[2] + red[3]) + (red[4] + red[5]) + (red[6] + red[7]);
    float inv = rsqrt(tot * (1.0f / 2048.0f) + p.eps);
    const float gb = p.gain_bias;
    uint4 ov;
    ov.x = pack_bf16x2_fast(v0 * inv * (gb + as_type<float>(gv.x << 16)), v1 * inv * (gb + as_type<float>(gv.x & 0xffff0000u)));
    ov.y = pack_bf16x2_fast(v2 * inv * (gb + as_type<float>(gv.y << 16)), v3 * inv * (gb + as_type<float>(gv.y & 0xffff0000u)));
    ov.z = pack_bf16x2_fast(v4 * inv * (gb + as_type<float>(gv.z << 16)), v5 * inv * (gb + as_type<float>(gv.z & 0xffff0000u)));
    ov.w = pack_bf16x2_fast(v6 * inv * (gb + as_type<float>(gv.w << 16)), v7 * inv * (gb + as_type<float>(gv.w & 0xffff0000u)));
    reinterpret_cast<device uint4*>(op)[tid] = ov;
    return;
  }
  float ss = 0.0f;
  for (int i = int(tid); i < p.group_size; i += 256) {
    float v = bf16_to_f32(xp[i]);
    ss = fma(v, v, ss);
  }
  float ws = simd_sum(ss);
  if (simd_lane == 0) red[simd_id] = ws;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
  float inv = rsqrt(tot / float(p.group_size) + p.eps);
  for (int i = int(tid); i < p.group_size; i += 256) {
    op[i] = f32_to_bf16(bf16_to_f32(xp[i]) * inv * (p.gain_bias + bf16_to_f32(gp[i])));
  }
}

struct SiluScaleP { int32_t count; float scale; };
kernel void silu_scale_k(device uint16_t* x [[buffer(0)]],
                         constant SiluScaleP& p [[buffer(1)]],
                         uint gid [[thread_position_in_grid]]) {
  if (int(gid) >= p.count) return;
  x[gid] = f32_to_bf16(silu_f(bf16_to_f32(x[gid]) * p.scale));
}

struct HcMixP { int32_t ld_out, tokens, hc_count, width; };
kernel void hc_mix_k(device const uint16_t* h_norm [[buffer(0)]],
                     device const uint16_t* up_logits [[buffer(1)]],
                     device uint16_t* out [[buffer(2)]],
                     constant HcMixP& p [[buffer(3)]],
                     uint2 gid [[thread_position_in_grid]]) {
  const int d = int(gid.x);
  const int t = int(gid.y);
  if (d >= p.width || t >= p.tokens) return;
  const size_t base = size_t(t) * (p.hc_count * p.width);
  float acc = 0.0f;
  for (int c = 0; c < p.hc_count; ++c) {
    acc = fma(sigmoid_f(bf16_to_f32(up_logits[base + c * p.width + d])),
              bf16_to_f32(h_norm[base + c * p.width + d]), acc);
  }
  out[size_t(t) * p.ld_out + d] = f32_to_bf16(acc / float(p.hc_count));
}

kernel void hc_mix_v2_k(device const uint16_t* h_norm [[buffer(0)]],
                        device const uint16_t* up_logits [[buffer(1)]],
                        device uint16_t* out [[buffer(2)]],
                        constant HcMixP& p [[buffer(3)]],
                        uint2 gid [[thread_position_in_grid]]) {
  const int d2 = int(gid.x);
  const int t = int(gid.y);
  const int w2 = p.width >> 1;
  if (d2 >= w2 || t >= p.tokens) return;
  const size_t base2 = size_t(t) * size_t(p.hc_count * w2);
  device const uint32_t* hn = reinterpret_cast<device const uint32_t*>(h_norm) + base2 + d2;
  device const uint32_t* ul = reinterpret_cast<device const uint32_t*>(up_logits) + base2 + d2;
  float a0 = 0.0f, a1 = 0.0f;
  if (p.hc_count == 4) {
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint32_t h = hn[size_t(c) * w2];
      const uint32_t u = ul[size_t(c) * w2];
      a0 = fma(sigmoid_fast(as_type<float>(u << 16)), as_type<float>(h << 16), a0);
      a1 = fma(sigmoid_fast(as_type<float>(u & 0xffff0000u)), as_type<float>(h & 0xffff0000u), a1);
    }
    *reinterpret_cast<device uint32_t*>(out + size_t(t) * p.ld_out + d2 * 2) =
        pack_bf16x2_fast(a0 * 0.25f, a1 * 0.25f);
    return;
  }
  for (int c = 0; c < p.hc_count; ++c) {
    const uint32_t h = hn[size_t(c) * w2];
    const uint32_t u = ul[size_t(c) * w2];
    a0 = fma(sigmoid_fast(as_type<float>(u << 16)), as_type<float>(h << 16), a0);
    a1 = fma(sigmoid_fast(as_type<float>(u & 0xffff0000u)), as_type<float>(h & 0xffff0000u), a1);
  }
  const float inv_c = 1.0f / float(p.hc_count);
  *reinterpret_cast<device uint32_t*>(out + size_t(t) * p.ld_out + d2 * 2) =
      pack_bf16x2_fast(a0 * inv_c, a1 * inv_c);
}

kernel void hc_mix_v8_k(device const uint16_t* h_norm [[buffer(0)]],
                        device const uint16_t* up_logits [[buffer(1)]],
                        device uint16_t* out [[buffer(2)]],
                        constant HcMixP& p [[buffer(3)]],
                        uint2 gid [[thread_position_in_grid]]) {
  const int d8 = int(gid.x);
  const int t = int(gid.y);
  const int w8 = p.width >> 3;
  if (d8 >= w8 || t >= p.tokens) return;
  const size_t base8 = size_t(t) * size_t(p.hc_count * w8);
  device const uint4* hn = reinterpret_cast<device const uint4*>(h_norm) + base8 + d8;
  device const uint4* ul = reinterpret_cast<device const uint4*>(up_logits) + base8 + d8;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  if (p.hc_count == 4) {
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint4 h = hn[size_t(c) * w8];
      const uint4 u = ul[size_t(c) * w8];
      a0 = fma(sigmoid_fast(as_type<float>(u.x << 16)), as_type<float>(h.x << 16), a0);
      a1 = fma(sigmoid_fast(as_type<float>(u.x & 0xffff0000u)), as_type<float>(h.x & 0xffff0000u), a1);
      a2 = fma(sigmoid_fast(as_type<float>(u.y << 16)), as_type<float>(h.y << 16), a2);
      a3 = fma(sigmoid_fast(as_type<float>(u.y & 0xffff0000u)), as_type<float>(h.y & 0xffff0000u), a3);
      a4 = fma(sigmoid_fast(as_type<float>(u.z << 16)), as_type<float>(h.z << 16), a4);
      a5 = fma(sigmoid_fast(as_type<float>(u.z & 0xffff0000u)), as_type<float>(h.z & 0xffff0000u), a5);
      a6 = fma(sigmoid_fast(as_type<float>(u.w << 16)), as_type<float>(h.w << 16), a6);
      a7 = fma(sigmoid_fast(as_type<float>(u.w & 0xffff0000u)), as_type<float>(h.w & 0xffff0000u), a7);
    }
    uint4 ov(pack_bf16x2_fast(a0 * 0.25f, a1 * 0.25f), pack_bf16x2_fast(a2 * 0.25f, a3 * 0.25f),
             pack_bf16x2_fast(a4 * 0.25f, a5 * 0.25f), pack_bf16x2_fast(a6 * 0.25f, a7 * 0.25f));
    *reinterpret_cast<device uint4*>(out + size_t(t) * p.ld_out + d8 * 8) = ov;
    return;
  }
  for (int c = 0; c < p.hc_count; ++c) {
    const uint4 h = hn[size_t(c) * w8];
    const uint4 u = ul[size_t(c) * w8];
    a0 = fma(sigmoid_fast(as_type<float>(u.x << 16)), as_type<float>(h.x << 16), a0);
    a1 = fma(sigmoid_fast(as_type<float>(u.x & 0xffff0000u)), as_type<float>(h.x & 0xffff0000u), a1);
    a2 = fma(sigmoid_fast(as_type<float>(u.y << 16)), as_type<float>(h.y << 16), a2);
    a3 = fma(sigmoid_fast(as_type<float>(u.y & 0xffff0000u)), as_type<float>(h.y & 0xffff0000u), a3);
    a4 = fma(sigmoid_fast(as_type<float>(u.z << 16)), as_type<float>(h.z << 16), a4);
    a5 = fma(sigmoid_fast(as_type<float>(u.z & 0xffff0000u)), as_type<float>(h.z & 0xffff0000u), a5);
    a6 = fma(sigmoid_fast(as_type<float>(u.w << 16)), as_type<float>(h.w << 16), a6);
    a7 = fma(sigmoid_fast(as_type<float>(u.w & 0xffff0000u)), as_type<float>(h.w & 0xffff0000u), a7);
  }
  const float inv_c = 1.0f / float(p.hc_count);
  uint4 ov(pack_bf16x2_fast(a0 * inv_c, a1 * inv_c), pack_bf16x2_fast(a2 * inv_c, a3 * inv_c),
           pack_bf16x2_fast(a4 * inv_c, a5 * inv_c), pack_bf16x2_fast(a6 * inv_c, a7 * inv_c));
  *reinterpret_cast<device uint4*>(out + size_t(t) * p.ld_out + d8 * 8) = ov;
}

struct HcInjP { int32_t ld_sub, ld_inj, tokens, hc_count, width; };
kernel void hc_inject_k(device uint16_t* hyper [[buffer(0)]],
                        device const uint16_t* sub_out [[buffer(1)]],
                        device const uint16_t* inj [[buffer(2)]],
                        constant HcInjP& p [[buffer(3)]],
                        uint2 gid [[thread_position_in_grid]]) {
  const int d = int(gid.x);
  const int t = int(gid.y);
  if (d >= p.width || t >= p.tokens) return;
  const float s = bf16_to_f32(sub_out[size_t(t) * p.ld_sub + d]);
  const float inv_c = 1.0f / float(p.hc_count);
  device uint16_t* hp = hyper + size_t(t) * (p.hc_count * p.width);
  device const uint16_t* ip = inj + size_t(t) * p.ld_inj;
  for (int c = 0; c < p.hc_count; ++c) {
    float w = 2.0f * sigmoid_f(bf16_to_f32(ip[c]) * inv_c);
    hp[c * p.width + d] = f32_to_bf16(fma(w, s, bf16_to_f32(hp[c * p.width + d])));
  }
}

kernel void hc_inject_v8_k(device uint16_t* hyper [[buffer(0)]],
                           device const uint16_t* sub_out [[buffer(1)]],
                           device const uint16_t* inj [[buffer(2)]],
                           constant HcInjP& p [[buffer(3)]],
                           uint2 gid [[thread_position_in_grid]]) {
  const int d8 = int(gid.x);
  const int t = int(gid.y);
  const int w8 = p.width >> 3;
  if (d8 >= w8 || t >= p.tokens) return;
  const uint4 sv = *reinterpret_cast<device const uint4*>(sub_out + size_t(t) * p.ld_sub + d8 * 8);
  const float s0 = as_type<float>(sv.x << 16), s1 = as_type<float>(sv.x & 0xffff0000u);
  const float s2 = as_type<float>(sv.y << 16), s3 = as_type<float>(sv.y & 0xffff0000u);
  const float s4 = as_type<float>(sv.z << 16), s5 = as_type<float>(sv.z & 0xffff0000u);
  const float s6 = as_type<float>(sv.w << 16), s7 = as_type<float>(sv.w & 0xffff0000u);
  const float inv_c = 1.0f / float(p.hc_count);
  device uint4* hp = reinterpret_cast<device uint4*>(hyper) + size_t(t) * size_t(p.hc_count * w8) + d8;
  device const uint16_t* ip = inj + size_t(t) * p.ld_inj;
  for (int c = 0; c < p.hc_count; ++c) {
    const float w = 2.0f * sigmoid_f(bf16_to_f32(ip[c]) * inv_c);
    const uint4 hv = hp[size_t(c) * w8];
    uint4 ov;
    ov.x = pack_bf16x2(fma(w, s0, as_type<float>(hv.x << 16)), fma(w, s1, as_type<float>(hv.x & 0xffff0000u)));
    ov.y = pack_bf16x2(fma(w, s2, as_type<float>(hv.y << 16)), fma(w, s3, as_type<float>(hv.y & 0xffff0000u)));
    ov.z = pack_bf16x2(fma(w, s4, as_type<float>(hv.z << 16)), fma(w, s5, as_type<float>(hv.z & 0xffff0000u)));
    ov.w = pack_bf16x2(fma(w, s6, as_type<float>(hv.w << 16)), fma(w, s7, as_type<float>(hv.w & 0xffff0000u)));
    hp[size_t(c) * w8] = ov;
  }
}

struct PleGateP { int32_t ld_val, tokens, hc_count, width; };
kernel void ple_gate_k(device const uint16_t* key_normed [[buffer(0)]],
                       device const uint16_t* query_normed [[buffer(1)]],
                       device const uint16_t* value [[buffer(2)]],
                       device uint16_t* gv_out [[buffer(3)]],
                       constant PleGateP& p [[buffer(4)]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint2 bid [[threadgroup_position_in_grid]],
                       uint simd_lane [[thread_index_in_simdgroup]],
                       uint simd_id [[simdgroup_index_in_threadgroup]]) {
  const int c = int(bid.x);
  const int t = int(bid.y);
  if (c >= p.hc_count || t >= p.tokens) return;
  const size_t base = (size_t(t) * p.hc_count + c) * p.width;
  device const uint16_t* kp = key_normed + base;
  device const uint16_t* qp = query_normed + base;
  device const uint16_t* vp = value + size_t(t) * p.ld_val;
  device uint16_t* gp = gv_out + base;
  float dot = 0.0f;
  for (int i = int(tid); i < p.width; i += 256) dot = fma(bf16_to_f32(kp[i]), bf16_to_f32(qp[i]), dot);
  float ws = simd_sum(dot);
  threadgroup float red[8];
  if (simd_lane == 0) red[simd_id] = ws;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
  float scaled = tot * rsqrt(float(p.width));
  float ag = fabs(scaled);
  float sg = scaled > 0.0f ? 1.0f : (scaled < 0.0f ? -1.0f : 0.0f);
  float gate = sigmoid_f(sqrt(ag > 1e-6f ? ag : 1e-6f) * sg);
  for (int i = int(tid); i < p.width; i += 256) gp[i] = f32_to_bf16(gate * bf16_to_f32(vp[i]));
}

struct PleConvP {
  uint64_t fixed_stride, ple_state_offset, save_step_stride;
  int32_t max_seqs, rows, channels, kernel_size, dilation, save_max_steps, has_save;
};
kernel void ple_dilated_conv_k(device const uint16_t* gv_normed [[buffer(0)]],
                               device const uint16_t* gv [[buffer(1)]],
                               device const uint16_t* conv_w [[buffer(2)]],
                               device uint8_t* fixed_base [[buffer(3)]],
                               device uint16_t* hyper [[buffer(4)]],
                               device const int32_t* row_seq [[buffer(5)]],
                               device const int32_t* row_ntok [[buffer(6)]],
                               device const int32_t* row_tok0 [[buffer(7)]],
                               device uint8_t* save_steps [[buffer(8)]],
                               constant PleConvP& p [[buffer(9)]],
                               uint2 gid [[thread_position_in_grid]]) {
  const int ch = int(gid.x);
  const int row = int(gid.y);
  if (ch >= p.channels || row >= p.rows) return;
  const int seq = row_seq[row];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int ntok = row_ntok[row];
  if (ntok <= 0) return;
  const int tok0 = row_tok0[row];
  const int state_len = (p.kernel_size - 1) * p.dilation;
  device uint16_t* state = reinterpret_cast<device uint16_t*>(fixed_base + size_t(seq) * p.fixed_stride + p.ple_state_offset);
  device const uint16_t* w = conv_w + size_t(ch) * p.kernel_size;
  float wf[8];
  for (int k = 0; k < p.kernel_size; ++k) wf[k] = bf16_to_f32(w[k]);
  float st[16];
  for (int s = 0; s < state_len; ++s) st[s] = bf16_to_f32(state[size_t(s) * p.channels + ch]);
  for (int t = 0; t < ntok; ++t) {
    const size_t idx = size_t(tok0 + t) * p.channels + ch;
    const float x = bf16_to_f32(gv_normed[idx]);
    float y = wf[p.kernel_size - 1] * x;
    for (int k = 0; k < p.kernel_size - 1; ++k) y = fma(wf[k], st[k * p.dilation], y);
    const float out_v = bf16_to_f32(gv[idx]) + silu_f(y);
    hyper[idx] = f32_to_bf16(bf16_to_f32(hyper[idx]) + out_v);
    for (int s = 0; s + 1 < state_len; ++s) st[s] = st[s + 1];
    if (state_len > 0) st[state_len - 1] = x;
    if (p.has_save && t < p.save_max_steps) {
      device uint16_t* dst = reinterpret_cast<device uint16_t*>(
          save_steps + (size_t(row) * size_t(p.save_max_steps) + size_t(t)) * p.save_step_stride + p.ple_state_offset);
      for (int s = 0; s < state_len; ++s) dst[size_t(s) * p.channels + ch] = f32_to_bf16(st[s]);
    }
  }
  for (int s = 0; s < state_len; ++s) state[size_t(s) * p.channels + ch] = f32_to_bf16(st[s]);
}

constant float kNf4Lut[16] = {
    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
    0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
    0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f};
struct NgramGatherP { int64_t total_rows; int32_t table_dtype, tokens, ngram_heads, head_dim, has_scales, scale_blocks; };
kernel void ngram_gather_k(device const uint8_t* table_data [[buffer(0)]],
                           device const float* table_scales [[buffer(1)]],
                           device const int64_t* row_ids [[buffer(2)]],
                           device uint16_t* out [[buffer(3)]],
                           constant NgramGatherP& p [[buffer(4)]],
                           uint bid [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
  const int th = int(bid);
  const int d = int(tid);
  if (th >= p.tokens * p.ngram_heads || d >= p.head_dim) return;
  const int64_t row = row_ids[th];
  uint16_t val = 0;
  if (row >= 0 && row < p.total_rows) {
    const size_t idx = size_t(row) * size_t(p.head_dim) + size_t(d);
    if (p.table_dtype == 0) {
      val = reinterpret_cast<device const uint16_t*>(table_data)[idx];
    } else if (p.table_dtype == 1) {
      float sc = p.has_scales ? table_scales[row] : 1.0f;
      val = f32_to_bf16(float(reinterpret_cast<device const int8_t*>(table_data)[idx]) * sc);
    } else if (p.table_dtype == 3) {
      float sc = p.has_scales ? table_scales[row] : 1.0f;
      uint8_t b = table_data[size_t(row) * size_t(p.head_dim >> 1) + size_t(d >> 1)];
      int q = int((d & 1) ? ((b >> 4) & 0xfu) : (b & 0xfu)) - 8;
      val = f32_to_bf16(float(q) * sc);
    } else if (p.table_dtype == 4) {
      const int nblk = p.scale_blocks > 1 ? p.scale_blocks : 1;
      const int blk = (nblk > 1) ? (d / (p.head_dim / nblk)) : 0;
      const float sc = p.has_scales ? table_scales[size_t(row) * size_t(nblk) + size_t(blk)] : 1.0f;
      const size_t row_bytes = size_t((p.head_dim * 3) / 4);
      device const uint8_t* p3 = table_data + size_t(row) * row_bytes + size_t(d >> 2) * 3u;
      const uint32_t u = uint32_t(p3[0]) | (uint32_t(p3[1]) << 8) | (uint32_t(p3[2]) << 16);
      const int q = int((u >> ((d & 3) * 6)) & 0x3fu) - 32;
      val = f32_to_bf16(float(q) * sc);
    } else if (p.table_dtype == 5) {
      const int nblk = p.scale_blocks > 1 ? p.scale_blocks : 1;
      const int blk = (nblk > 1) ? (d / (p.head_dim / nblk)) : 0;
      const float sc = p.has_scales ? table_scales[size_t(row) * size_t(nblk) + size_t(blk)] : 1.0f;
      const uint8_t b = table_data[size_t(row) * size_t(p.head_dim >> 1) + size_t(d >> 1)];
      const uint32_t nib = (d & 1) ? ((b >> 4) & 0xfu) : (b & 0xfu);
      val = f32_to_bf16(kNf4Lut[nib] * sc);
    } else {
      float sc = p.has_scales ? table_scales[row] : 1.0f;
      val = f32_to_bf16(e4m3_f(table_data[idx]) * sc);
    }
  }
  out[size_t(th) * size_t(p.head_dim) + size_t(d)] = val;
}

struct HcAddBcastP { int32_t ld_add, tokens, hc_count, width; };
kernel void hc_add_broadcast_k(device uint16_t* hyper [[buffer(0)]],
                               device const uint16_t* add [[buffer(1)]],
                               constant HcAddBcastP& p [[buffer(2)]],
                               uint2 gid [[thread_position_in_grid]]) {
  const int d = int(gid.x);
  const int t = int(gid.y);
  if (d >= p.width || t >= p.tokens) return;
  const float a = bf16_to_f32(add[size_t(t) * p.ld_add + d]);
  device uint16_t* hp = hyper + size_t(t) * p.hc_count * p.width;
  for (int c = 0; c < p.hc_count; ++c) {
    const size_t idx = size_t(c) * p.width + d;
    hp[idx] = f32_to_bf16(bf16_to_f32(hp[idx]) + a);
  }
}

struct GatherRowsP { int32_t rows, row_width, max_src_rows; };
kernel void gather_bf16_rows_k(device const uint16_t* src [[buffer(0)]],
                               device const int32_t* row_indices [[buffer(1)]],
                               device uint16_t* dst [[buffer(2)]],
                               constant GatherRowsP& p [[buffer(3)]],
                               uint2 gid [[thread_position_in_grid]]) {
  const int d = int(gid.x);
  const int r = int(gid.y);
  if (d >= p.row_width || r >= p.rows) return;
  const int idx = row_indices[r];
  dst[size_t(r) * p.row_width + d] =
      (idx >= 0 && idx < p.max_src_rows) ? src[size_t(idx) * p.row_width + d] : uint16_t(0);
}

struct CopyU32P { uint64_t dst_off_u32, src_off_u32, count; };
kernel void copy_u32_k(device uint32_t* dst [[buffer(0)]],
                       device const uint32_t* src [[buffer(1)]],
                       constant CopyU32P& p [[buffer(2)]],
                       uint gid [[thread_position_in_grid]]) {
  if (uint64_t(gid) < p.count) dst[p.dst_off_u32 + gid] = src[p.src_off_u32 + gid];
}

struct NgramHashP {
  long eos_token_id;
  int32_t rows, tokens, ngram_size, heads_per_ngram, max_seqs, _pad;
};
kernel void ngram_hash_tokens_k(device const int32_t* row_seq [[buffer(0)]],
                                device const int32_t* row_npast [[buffer(1)]],
                                device const int32_t* row_ntok [[buffer(2)]],
                                device const int32_t* row_tok0 [[buffer(3)]],
                                device const int32_t* tok_row [[buffer(4)]],
                                device const int32_t* input_ids [[buffer(5)]],
                                device const long* prev_ctx [[buffer(6)]],
                                device const long* multipliers [[buffer(7)]],
                                device const long* head_vocab_sizes [[buffer(8)]],
                                device const long* head_offsets [[buffer(9)]],
                                device long* out_row_ids [[buffer(10)]],
                                constant NgramHashP& p [[buffer(11)]],
                                uint gid [[thread_position_in_grid]]) {
  const int tid = int(gid);
  if (tid >= p.tokens) return;
  const int ngram_heads = (p.ngram_size - 1) * p.heads_per_ngram;
  device long* dst = out_row_ids + size_t(tid) * size_t(ngram_heads);
  const int r = tok_row[tid];
  if (r < 0 || r >= p.rows) {
    for (int h = 0; h < ngram_heads; ++h) dst[h] = -1;
    return;
  }
  const int seq = row_seq[r];
  const int ntok = row_ntok[r];
  const int tok0 = row_tok0[r];
  if (seq < 0 || seq >= p.max_seqs || ntok <= 0 || tid < tok0 || tid >= tok0 + ntok) {
    for (int h = 0; h < ngram_heads; ++h) dst[h] = -1;
    return;
  }
  const int npast = row_npast[r];
  const int context_len = p.ngram_size - 1;
  const int pos = context_len + (tid - tok0);
  device const long* ctx = prev_ctx + size_t(seq) * size_t(context_len);
  long shifted[8];
  shifted[0] = (pos < context_len) ? ((npast == 0) ? p.eos_token_id : ctx[pos])
                                   : long(input_ids[tok0 + pos - context_len]);
  bool masked = false;
  for (int sh = 1; sh < p.ngram_size; ++sh) {
    long prev = p.eos_token_id;
    if (pos >= sh) {
      const int idx = pos - sh;
      prev = (idx < context_len) ? ((npast == 0) ? p.eos_token_id : ctx[idx])
                                 : long(input_ids[tok0 + idx - context_len]);
    }
    if (prev == p.eos_token_id) masked = true;
    shifted[sh] = masked ? p.eos_token_id : prev;
  }
  for (int ngram = 2; ngram <= p.ngram_size; ++ngram) {
    const int start_h = (ngram - 2) * p.heads_per_ngram;
    ulong mixed = ulong(shifted[0] * multipliers[0]);
    for (int q = 1; q < ngram; ++q) mixed ^= ulong(shifted[q] * multipliers[q]);
    for (int k = 0; k < p.heads_per_ngram; ++k) {
      const int h = start_h + k;
      const ulong vsize = ulong(head_vocab_sizes[h]);
      dst[h] = long(mixed % vsize) + head_offsets[h];
    }
  }
}

struct NgramUpdateP {
  long eos_token_id;
  int32_t rows, context_len, max_seqs, _pad;
};
kernel void ngram_update_ctx_k(device const int32_t* row_seq [[buffer(0)]],
                               device const int32_t* row_npast [[buffer(1)]],
                               device const int32_t* row_ntok [[buffer(2)]],
                               device const int32_t* row_tok0 [[buffer(3)]],
                               device const int32_t* input_ids [[buffer(4)]],
                               device long* prev_ctx [[buffer(5)]],
                               constant NgramUpdateP& p [[buffer(6)]],
                               uint gid [[thread_position_in_grid]]) {
  const int r = int(gid);
  if (r >= p.rows) return;
  const int seq = row_seq[r];
  const int ntok = row_ntok[r];
  if (seq < 0 || seq >= p.max_seqs || ntok <= 0) return;
  const int tok0 = row_tok0[r];
  const int npast = row_npast[r];
  device long* ctx = prev_ctx + size_t(seq) * size_t(p.context_len);
  long old_ctx[8];
  for (int i = 0; i < p.context_len; ++i) old_ctx[i] = (npast == 0) ? p.eos_token_id : ctx[i];
  for (int i = 0; i < p.context_len; ++i) {
    const int idx = ntok + i;
    ctx[i] = (idx < p.context_len) ? old_ctx[idx] : long(input_ids[tok0 + idx - p.context_len]);
  }
}

struct HcSiluUpMixP { int32_t ld_down, ld_out, tokens, hc_count, width, hc_lowrank; };
kernel void hc_silu_up_mix_k(device const uint16_t* h_norm [[buffer(0)]],
                             device const uint16_t* hc_down [[buffer(1)]],
                             device const uint16_t* up_w [[buffer(2)]],
                             device uint16_t* out [[buffer(3)]],
                             constant HcSiluUpMixP& p [[buffer(4)]],
                             uint2 bid [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint simd_lane [[thread_index_in_simdgroup]],
                             uint simd_id [[simdgroup_index_in_threadgroup]]) {
  threadgroup float s_act[512];
  const int t = int(bid.y);
  if (t >= p.tokens) return;
  const float inv_c = 1.0f / float(p.hc_count);
  device const uint16_t* dp = hc_down + size_t(t) * p.ld_down;
  for (int k = int(tid); k < p.hc_lowrank; k += 256) {
    s_act[k] = bf16_to_f32(f32_to_bf16(silu_f(bf16_to_f32(dp[k]) * inv_c)));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int d = int(bid.x) * 8 + int(simd_id);
  if (d >= p.width) return;
  const size_t hbase = size_t(t) * size_t(p.hc_count * p.width) + size_t(d);
  float acc = 0.0f;
  for (int c = 0; c < p.hc_count; ++c) {
    device const uint16_t* wr = up_w + size_t(c * p.width + d) * size_t(p.hc_lowrank);
    float dot = 0.0f;
    for (int k = int(simd_lane); k < p.hc_lowrank; k += 32) {
      dot = fma(bf16_to_f32(wr[k]), s_act[k], dot);
    }
    const float up_c = bf16_to_f32(f32_to_bf16(simd_sum(dot)));
    if (simd_lane == 0) {
      acc = fma(sigmoid_f(up_c), bf16_to_f32(h_norm[hbase + size_t(c) * p.width]), acc);
    }
  }
  if (simd_lane == 0) out[size_t(t) * p.ld_out + d] = f32_to_bf16(acc * inv_c);
}

struct HcSiluUpMixFp8P {
  int32_t ld_down, ld_out, tokens, hc_count, width, hc_lowrank;
  int32_t has_row_scale, seg_num;
  int32_t seg_begin[4], seg_end[4], seg_step[4];
  float seg_scale[4];
};
inline float hc_fp8_seg_scale_m(constant HcSiluUpMixFp8P& p, int row) {
  for (int i = 0; i < p.seg_num; ++i) {
    if (row >= p.seg_begin[i] && row < p.seg_end[i] && ((row - p.seg_begin[i]) % p.seg_step[i]) == 0) {
      return p.seg_scale[i];
    }
  }
  return 1.0f;
}
// Qwen4 single-token mix. Each 16-lane group covers all 256 inputs in one pass.
kernel void hc_silu_up_mix_fp8_fixed_k(device const uint16_t* h_norm [[buffer(0)]],
                                       device const uint16_t* hc_down [[buffer(1)]],
                                       device const uint8_t* up_w [[buffer(2)]],
                                       device const float* row_scale [[buffer(3)]],
                                       device uint16_t* out [[buffer(4)]],
                                       constant HcSiluUpMixFp8P& p [[buffer(5)]],
                                       uint bid [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
  (void)p;
  const float inv_c = 0.25f;
  const int slane = int(tid & 15u);
  const int d = int(bid) * 8 + int(tid >> 4);

  threadgroup half s_act[256];
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int k = int(tid) + 128 * i;
    const float v = bf16_to_f32(hc_down[k]) * inv_c;
    s_act[k] = half(bf16_to_f32(f32_to_bf16(silu_f(v))));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup const half4* xb = reinterpret_cast<threadgroup const half4*>(s_act) + slane * 4;

  float acc = 0.0f;
  #pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int row = c * 2048 + d;
    const uint4 q = reinterpret_cast<device const uint4*>(up_w)[row * 16 + slane];
    const half4 pr = fma(e4m3x4_to_h4_raw(q.x), xb[0],
                     fma(e4m3x4_to_h4_raw(q.y), xb[1],
                     fma(e4m3x4_to_h4_raw(q.z), xb[2],
                         e4m3x4_to_h4_raw(q.w) * xb[3])));
    float dot = float(pr.x) + float(pr.y) + float(pr.z) + float(pr.w);
    dot += simd_shuffle_xor(dot, ushort(8));
    dot += simd_shuffle_xor(dot, ushort(4));
    dot += simd_shuffle_xor(dot, ushort(2));
    dot += simd_shuffle_xor(dot, ushort(1));
    if (slane == 0) {
      const float sc = 256.0f * row_scale[row];
      const float up_c = bf16_to_f32(f32_to_bf16(dot * sc));
      acc = fma(sigmoid_f(up_c), bf16_to_f32(h_norm[row]), acc);
    }
  }
  if (slane == 0) out[d] = f32_to_bf16(acc * inv_c);
}

// Fast T==1 specialization: 1 KB TG memory, zero register arrays/spills.
kernel void hc_silu_up_mix_fp8_t1_k(device const uint16_t* h_norm [[buffer(0)]],
                                    device const uint16_t* hc_down [[buffer(1)]],
                                    device const uint8_t* up_w [[buffer(2)]],
                                    device const float* row_scale [[buffer(3)]],
                                    device uint16_t* out [[buffer(4)]],
                                    constant HcSiluUpMixFp8P& p [[buffer(5)]],
                                    uint bid [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup half s_act[512];
  const float inv_c = 1.0f / float(p.hc_count);
  for (int k = int(tid); k < p.hc_lowrank; k += 128) {
    const float v = bf16_to_f32(hc_down[k]) * inv_c;
    s_act[k] = half(bf16_to_f32(f32_to_bf16(silu_f(v))));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int sub = int(tid >> 4);
  const int slane = int(tid & 15u);
  const int d = int(bid) * 8 + sub;
  if (d >= p.width) return;

  float acc = 0.0f;
  if ((p.hc_lowrank & 15) == 0) {
    const int k16_end = p.hc_lowrank >> 4;
    for (int c = 0; c < p.hc_count; ++c) {
      const int row = c * p.width + d;
      const float sc = 256.0f * (p.has_row_scale ? row_scale[row] : hc_fp8_seg_scale_m(p, row));
      device const uint4* wr4 = reinterpret_cast<device const uint4*>(up_w + size_t(row) * size_t(p.hc_lowrank));
      float dot = 0.0f;
      for (int k16 = slane; k16 < k16_end; k16 += 16) {
        const uint4 q = wr4[k16];
        threadgroup const half4* xb = reinterpret_cast<threadgroup const half4*>(s_act) + k16 * 4;
        const half4 pr = fma(e4m3x4_to_h4_raw(q.x), xb[0],
                         fma(e4m3x4_to_h4_raw(q.y), xb[1],
                         fma(e4m3x4_to_h4_raw(q.z), xb[2],
                             e4m3x4_to_h4_raw(q.w) * xb[3])));
        dot += float(pr.x) + float(pr.y) + float(pr.z) + float(pr.w);
      }
      dot += simd_shuffle_xor(dot, uint16_t(8));
      dot += simd_shuffle_xor(dot, uint16_t(4));
      dot += simd_shuffle_xor(dot, uint16_t(2));
      dot += simd_shuffle_xor(dot, uint16_t(1));
      if (slane == 0) {
        const float up_c = bf16_to_f32(f32_to_bf16(dot * sc));
        acc = fma(sigmoid_f(up_c), bf16_to_f32(h_norm[size_t(c) * p.width + d]), acc);
      }
    }
  } else {
    for (int c = 0; c < p.hc_count; ++c) {
      const int row = c * p.width + d;
      const float sc = p.has_row_scale ? row_scale[row] : hc_fp8_seg_scale_m(p, row);
      device const uint8_t* wr = up_w + size_t(row) * size_t(p.hc_lowrank);
      float dot = 0.0f;
      for (int k = slane; k < p.hc_lowrank; k += 16) dot = fma(e4m3_f(wr[k]), float(s_act[k]), dot);
      dot += simd_shuffle_xor(dot, uint16_t(8));
      dot += simd_shuffle_xor(dot, uint16_t(4));
      dot += simd_shuffle_xor(dot, uint16_t(2));
      dot += simd_shuffle_xor(dot, uint16_t(1));
      if (slane == 0) {
        const float up_c = bf16_to_f32(f32_to_bf16(dot * sc));
        acc = fma(sigmoid_f(up_c), bf16_to_f32(h_norm[size_t(c) * p.width + d]), acc);
      }
    }
  }
  if (slane == 0) out[d] = f32_to_bf16(acc * inv_c);
}

// Three-token verification shares one FP8 weight vector across all three activations.
kernel void hc_silu_up_mix_fp8_t3_k(device const uint16_t* h_norm [[buffer(0)]],
                                    device const uint16_t* hc_down [[buffer(1)]],
                                    device const uint8_t* up_w [[buffer(2)]],
                                    device const float* row_scale [[buffer(3)]],
                                    device uint16_t* out [[buffer(4)]],
                                    constant HcSiluUpMixFp8P& p [[buffer(5)]],
                                    uint bid [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup half s_act[3][256];
  const float inv_c = 1.0f / float(4);
  const int T = 3;
  for (int b = 0; b < T; ++b) {
    device const uint16_t* dp = hc_down + size_t(b) * p.ld_down;
    for (int k = int(tid); k < 256; k += 256) {
      const float v = bf16_to_f32(dp[k]) * inv_c;
      const float act = bf16_to_f32(f32_to_bf16(silu_f(v)));
      s_act[b][k] = half(act);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int sub = int(tid >> 4);
  const int slane = int(tid & 15u);
  const int d = int(bid) * 16 + sub;

  float acc[3];
  for (int b = 0; b < T; ++b) acc[b] = 0.0f;

  #pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int row = c * 2048 + d;
    const float sc = 256.0f * row_scale[row];
    device const uint4* wr4 = reinterpret_cast<device const uint4*>(up_w + size_t(row) * size_t(256));
    float dot[3];
    for (int b = 0; b < T; ++b) dot[b] = 0.0f;
    {
      const int k16 = slane;
      const uint4 q = wr4[k16];
      const half4 d0 = e4m3x4_to_h4_raw(q.x);
      const half4 d1 = e4m3x4_to_h4_raw(q.y);
      const half4 d2 = e4m3x4_to_h4_raw(q.z);
      const half4 d3 = e4m3x4_to_h4_raw(q.w);
      for (int b = 0; b < T; ++b) {
        threadgroup const half4* xb = reinterpret_cast<threadgroup const half4*>(s_act[b]) + k16 * 4;
        const half4 pr = fma(d0, xb[0], fma(d1, xb[1], fma(d2, xb[2], d3 * xb[3])));
        dot[b] += float(pr.x) + float(pr.y) + float(pr.z) + float(pr.w);
      }
    }
    for (int b = 0; b < T; ++b) {
      float v = dot[b];
      v += simd_shuffle_xor(v, uint16_t(8));
      v += simd_shuffle_xor(v, uint16_t(4));
      v += simd_shuffle_xor(v, uint16_t(2));
      v += simd_shuffle_xor(v, uint16_t(1));
      if (slane == 0) {
        const float up_c = bf16_to_f32(f32_to_bf16(v * sc));
        const float hn = bf16_to_f32(h_norm[(size_t(b) * 4 + c) * 2048 + d]);
        acc[b] = fma(sigmoid_f(up_c), hn, acc[b]);
      }
    }
  }
  if (slane == 0) {
    for (int b = 0; b < T; ++b) out[size_t(b) * p.ld_out + d] = f32_to_bf16(acc[b] * inv_c);
  }
}

// Fused HC silu_scale + FP8 (E4M3FN) up_proj + hc_mix_streams: 3 launches -> 1 launch.
// Grid: (div_up(width, 8), 1), TG: 128 (8 sub-simdgroups of 16 lanes; up_w reused across up to 8 tokens).
kernel void hc_silu_up_mix_fp8_k(device const uint16_t* h_norm [[buffer(0)]],
                                 device const uint16_t* hc_down [[buffer(1)]],
                                 device const uint8_t* up_w [[buffer(2)]],
                                 device const float* row_scale [[buffer(3)]],
                                 device uint16_t* out [[buffer(4)]],
                                 constant HcSiluUpMixFp8P& p [[buffer(5)]],
                                 uint bid [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
  threadgroup half s_act[8][512];
  const float inv_c = 1.0f / float(p.hc_count);
  const int T = p.tokens;
  for (int b = 0; b < T; ++b) {
    device const uint16_t* dp = hc_down + size_t(b) * p.ld_down;
    for (int k = int(tid); k < p.hc_lowrank; k += 128) {
      const float v = bf16_to_f32(dp[k]) * inv_c;
      const float act = bf16_to_f32(f32_to_bf16(silu_f(v)));
      s_act[b][k] = half(act);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int sub = int(tid >> 4);
  const int slane = int(tid & 15u);
  const int d = int(bid) * 8 + sub;
  if (d >= p.width) return;

  float acc[8];
  for (int b = 0; b < T; ++b) acc[b] = 0.0f;

  if ((p.hc_lowrank & 15) == 0) {
    const int k16_end = p.hc_lowrank >> 4;
    for (int c = 0; c < p.hc_count; ++c) {
      const int row = c * p.width + d;
      const float sc = 256.0f * (p.has_row_scale ? row_scale[row] : hc_fp8_seg_scale_m(p, row));
      device const uint4* wr4 = reinterpret_cast<device const uint4*>(up_w + size_t(row) * size_t(p.hc_lowrank));
      float dot[8];
      for (int b = 0; b < T; ++b) dot[b] = 0.0f;
      for (int k16 = slane; k16 < k16_end; k16 += 16) {
        const uint4 q = wr4[k16];
        const half4 d0 = e4m3x4_to_h4_raw(q.x);
        const half4 d1 = e4m3x4_to_h4_raw(q.y);
        const half4 d2 = e4m3x4_to_h4_raw(q.z);
        const half4 d3 = e4m3x4_to_h4_raw(q.w);
        for (int b = 0; b < T; ++b) {
          threadgroup const half4* xb = reinterpret_cast<threadgroup const half4*>(s_act[b]) + k16 * 4;
          const half4 pr = fma(d0, xb[0], fma(d1, xb[1], fma(d2, xb[2], d3 * xb[3])));
          dot[b] += float(pr.x) + float(pr.y) + float(pr.z) + float(pr.w);
        }
      }
      for (int b = 0; b < T; ++b) {
        float v = dot[b];
        v += simd_shuffle_xor(v, uint16_t(8));
        v += simd_shuffle_xor(v, uint16_t(4));
        v += simd_shuffle_xor(v, uint16_t(2));
        v += simd_shuffle_xor(v, uint16_t(1));
        if (slane == 0) {
          const float up_c = bf16_to_f32(f32_to_bf16(v * sc));
          const float hn = bf16_to_f32(h_norm[(size_t(b) * p.hc_count + c) * p.width + d]);
          acc[b] = fma(sigmoid_f(up_c), hn, acc[b]);
        }
      }
    }
  } else {
    for (int c = 0; c < p.hc_count; ++c) {
      const int row = c * p.width + d;
      const float sc = p.has_row_scale ? row_scale[row] : hc_fp8_seg_scale_m(p, row);
      device const uint8_t* wr = up_w + size_t(row) * size_t(p.hc_lowrank);
      float dot[8];
      for (int b = 0; b < T; ++b) dot[b] = 0.0f;
      for (int k = slane; k < p.hc_lowrank; k += 16) {
        const float wv = e4m3_f(wr[k]);
        for (int b = 0; b < T; ++b) dot[b] = fma(wv, float(s_act[b][k]), dot[b]);
      }
      for (int b = 0; b < T; ++b) {
        float v = dot[b];
        v += simd_shuffle_xor(v, uint16_t(8));
        v += simd_shuffle_xor(v, uint16_t(4));
        v += simd_shuffle_xor(v, uint16_t(2));
        v += simd_shuffle_xor(v, uint16_t(1));
        if (slane == 0) {
          const float up_c = bf16_to_f32(f32_to_bf16(v * sc));
          const float hn = bf16_to_f32(h_norm[(size_t(b) * p.hc_count + c) * p.width + d]);
          acc[b] = fma(sigmoid_f(up_c), hn, acc[b]);
        }
      }
    }
  }
  if (slane == 0) {
    for (int b = 0; b < T; ++b) out[size_t(b) * p.ld_out + d] = f32_to_bf16(acc[b] * inv_c);
  }
}

// Qwen4 single-token split Q8_0 mix (T=1, hc_count=4, width=2048, hc_lowrank=256).
// TG=256 (16 sub-simdgroups of 16 lanes -> 16 outputs/TG, 128 TGs); FP32 accumulation.
kernel void hc_silu_up_mix_q8_fixed_k(device const uint16_t* h_norm [[buffer(0)]],
                                      device const uint16_t* hc_down [[buffer(1)]],
                                      device const int8_t* up_w [[buffer(2)]],
                                      device const half* scales [[buffer(3)]],
                                      device uint16_t* out [[buffer(4)]],
                                      constant HcSiluUpMixFp8P& p [[buffer(5)]],
                                      uint bid [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
  (void)p;
  const float inv_c = 0.25f;
  const int slane = int(tid & 15u);
  const int d = int(bid) * 16 + int(tid >> 4);

  threadgroup float s_x[256];
  {
    const float v = bf16_to_f32(hc_down[tid]) * inv_c;
    s_x[tid] = bf16_to_f32(f32_to_bf16_fast(silu_fast(v)));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup const float4* xb = reinterpret_cast<threadgroup const float4*>(s_x) + slane * 4;
  const float4 x0 = xb[0];
  const float4 x1 = xb[1];
  const float4 x2 = xb[2];
  const float4 x3 = xb[3];

  device const uint4* up4 = reinterpret_cast<device const uint4*>(up_w);
  const size_t r0 = size_t(d);
  const size_t r1 = size_t(2048 + d);
  const size_t r2 = size_t(4096 + d);
  const size_t r3 = size_t(6144 + d);
  const size_t sc_lane = size_t(slane >> 1);

  const uint4 q0 = up4[r0 * 16u + size_t(slane)];
  const float sc0 = float(scales[(r0 << 3) + sc_lane]);
  float dp0 = (dot(float4(as_type<char4>(q0.x)), x0) + dot(float4(as_type<char4>(q0.y)), x1) +
               dot(float4(as_type<char4>(q0.z)), x2) + dot(float4(as_type<char4>(q0.w)), x3)) * sc0;

  const uint4 q1 = up4[r1 * 16u + size_t(slane)];
  const float sc1 = float(scales[(r1 << 3) + sc_lane]);
  float dp1 = (dot(float4(as_type<char4>(q1.x)), x0) + dot(float4(as_type<char4>(q1.y)), x1) +
               dot(float4(as_type<char4>(q1.z)), x2) + dot(float4(as_type<char4>(q1.w)), x3)) * sc1;

  const uint4 q2 = up4[r2 * 16u + size_t(slane)];
  const float sc2 = float(scales[(r2 << 3) + sc_lane]);
  float dp2 = (dot(float4(as_type<char4>(q2.x)), x0) + dot(float4(as_type<char4>(q2.y)), x1) +
               dot(float4(as_type<char4>(q2.z)), x2) + dot(float4(as_type<char4>(q2.w)), x3)) * sc2;

  const uint4 q3 = up4[r3 * 16u + size_t(slane)];
  const float sc3 = float(scales[(r3 << 3) + sc_lane]);
  float dp3 = (dot(float4(as_type<char4>(q3.x)), x0) + dot(float4(as_type<char4>(q3.y)), x1) +
               dot(float4(as_type<char4>(q3.z)), x2) + dot(float4(as_type<char4>(q3.w)), x3)) * sc3;

  float hn0 = 0.0f, hn1 = 0.0f, hn2 = 0.0f, hn3 = 0.0f;
  if (slane == 0) {
    hn0 = bf16_to_f32(h_norm[r0]);
    hn1 = bf16_to_f32(h_norm[r1]);
    hn2 = bf16_to_f32(h_norm[r2]);
    hn3 = bf16_to_f32(h_norm[r3]);
  }

  dp0 += simd_shuffle_xor(dp0, uint16_t(8));
  dp1 += simd_shuffle_xor(dp1, uint16_t(8));
  dp2 += simd_shuffle_xor(dp2, uint16_t(8));
  dp3 += simd_shuffle_xor(dp3, uint16_t(8));
  dp0 += simd_shuffle_xor(dp0, uint16_t(4));
  dp1 += simd_shuffle_xor(dp1, uint16_t(4));
  dp2 += simd_shuffle_xor(dp2, uint16_t(4));
  dp3 += simd_shuffle_xor(dp3, uint16_t(4));
  dp0 += simd_shuffle_xor(dp0, uint16_t(2));
  dp1 += simd_shuffle_xor(dp1, uint16_t(2));
  dp2 += simd_shuffle_xor(dp2, uint16_t(2));
  dp3 += simd_shuffle_xor(dp3, uint16_t(2));
  dp0 += simd_shuffle_xor(dp0, uint16_t(1));
  dp1 += simd_shuffle_xor(dp1, uint16_t(1));
  dp2 += simd_shuffle_xor(dp2, uint16_t(1));
  dp3 += simd_shuffle_xor(dp3, uint16_t(1));

  if (slane == 0) {
    float acc = 0.0f;
    acc = fma(sigmoid_fast(bf16_to_f32(f32_to_bf16_fast(dp0))), hn0, acc);
    acc = fma(sigmoid_fast(bf16_to_f32(f32_to_bf16_fast(dp1))), hn1, acc);
    acc = fma(sigmoid_fast(bf16_to_f32(f32_to_bf16_fast(dp2))), hn2, acc);
    acc = fma(sigmoid_fast(bf16_to_f32(f32_to_bf16_fast(dp3))), hn3, acc);
    out[d] = f32_to_bf16_fast(acc * inv_c);
  }
}

// Qwen4 multi-token split Q8_0 mix (T=2,3,4,8, hc_count=4, width=2048, hc_lowrank=256).
// TG=256 (16 outputs/TG, 128 TGs); loads up_w and scales once per channel and reuses across TOK tokens; FP32 accumulation.
template <int TOK>
kernel void hc_silu_up_mix_q8_fixed_t(device const uint16_t* h_norm [[buffer(0)]],
                                      device const uint16_t* hc_down [[buffer(1)]],
                                      device const int8_t* up_w [[buffer(2)]],
                                      device const half* scales [[buffer(3)]],
                                      device uint16_t* out [[buffer(4)]],
                                      constant HcSiluUpMixFp8P& p [[buffer(5)]],
                                      uint bid [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
  const float inv_c = 0.25f;
  const int slane = int(tid & 15u);
  const int d = int(bid) * 16 + int(tid >> 4);

  threadgroup float s_x[TOK][256];
  #pragma unroll
  for (int b = 0; b < TOK; ++b) {
    const float v = bf16_to_f32(hc_down[size_t(b) * size_t(p.ld_down) + tid]) * inv_c;
    s_x[b][tid] = bf16_to_f32(f32_to_bf16_fast(silu_fast(v)));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float acc[TOK];
  #pragma unroll
  for (int b = 0; b < TOK; ++b) acc[b] = 0.0f;

  #pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int row = c * 2048 + d;
    const uint4 q = reinterpret_cast<device const uint4*>(up_w)[size_t(row) * 16 + size_t(slane)];
    const float4 w0 = float4(as_type<char4>(q.x));
    const float4 w1 = float4(as_type<char4>(q.y));
    const float4 w2 = float4(as_type<char4>(q.z));
    const float4 w3 = float4(as_type<char4>(q.w));
    const float sc = float(scales[(size_t(row) << 3) + size_t(slane >> 1)]);
    #pragma unroll
    for (int b = 0; b < TOK; ++b) {
      threadgroup const float4* xb = reinterpret_cast<threadgroup const float4*>(s_x[b]) + slane * 4;
      float dp = (dot(w0, xb[0]) + dot(w1, xb[1]) + dot(w2, xb[2]) + dot(w3, xb[3])) * sc;
      dp += simd_shuffle_xor(dp, uint16_t(8));
      dp += simd_shuffle_xor(dp, uint16_t(4));
      dp += simd_shuffle_xor(dp, uint16_t(2));
      dp += simd_shuffle_xor(dp, uint16_t(1));
      if (slane == 0) {
        const float up_c = bf16_to_f32(f32_to_bf16_fast(dp));
        acc[b] = fma(sigmoid_fast(up_c), bf16_to_f32(h_norm[(size_t(b) * 4 + c) * 2048 + d]), acc[b]);
      }
    }
  }
  if (slane == 0) {
    #pragma unroll
    for (int b = 0; b < TOK; ++b) {
      out[size_t(b) * size_t(p.ld_out) + d] = f32_to_bf16_fast(acc[b] * inv_c);
    }
  }
}

template [[host_name("hc_silu_up_mix_q8_fixed_t2_k")]]
kernel void hc_silu_up_mix_q8_fixed_t<2>(device const uint16_t*, device const uint16_t*,
                                         device const int8_t*, device const half*,
                                         device uint16_t*, constant HcSiluUpMixFp8P&, uint, uint);
template [[host_name("hc_silu_up_mix_q8_fixed_t3_k")]]
kernel void hc_silu_up_mix_q8_fixed_t<3>(device const uint16_t*, device const uint16_t*,
                                         device const int8_t*, device const half*,
                                         device uint16_t*, constant HcSiluUpMixFp8P&, uint, uint);
template [[host_name("hc_silu_up_mix_q8_fixed_t4_k")]]
kernel void hc_silu_up_mix_q8_fixed_t<4>(device const uint16_t*, device const uint16_t*,
                                         device const int8_t*, device const half*,
                                         device uint16_t*, constant HcSiluUpMixFp8P&, uint, uint);
template [[host_name("hc_silu_up_mix_q8_fixed_t8_k")]]
kernel void hc_silu_up_mix_q8_fixed_t<8>(device const uint16_t*, device const uint16_t*,
                                         device const int8_t*, device const half*,
                                         device uint16_t*, constant HcSiluUpMixFp8P&, uint, uint);

// General split Q8_0 HC silu_scale + up_proj + hc_mix_streams for T=1..8, hc_lowrank <= 512 (multiple of 32).
// Grid: (div_up(width, 8), 1), TG: 128 (8 sub-simdgroups of 16 lanes); FP32 accumulation.
kernel void hc_silu_up_mix_q8_k(device const uint16_t* h_norm [[buffer(0)]],
                                device const uint16_t* hc_down [[buffer(1)]],
                                device const int8_t* up_w [[buffer(2)]],
                                device const half* scales [[buffer(3)]],
                                device uint16_t* out [[buffer(4)]],
                                constant HcSiluUpMixFp8P& p [[buffer(5)]],
                                uint bid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float s_x[8][512];
  const float inv_c = 1.0f / float(p.hc_count);
  const int T = p.tokens;
  for (int b = 0; b < T; ++b) {
    device const uint16_t* dp_in = hc_down + size_t(b) * p.ld_down;
    for (int k = int(tid); k < p.hc_lowrank; k += 128) {
      const float v = bf16_to_f32(dp_in[k]) * inv_c;
      s_x[b][k] = bf16_to_f32(f32_to_bf16(silu_f(v)));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int sub = int(tid >> 4);
  const int slane = int(tid & 15u);
  const int d = int(bid) * 8 + sub;
  if (d >= p.width) return;

  float acc[8];
  #pragma unroll
  for (int b = 0; b < 8; ++b) acc[b] = 0.0f;

  const int k16_end = p.hc_lowrank >> 4;
  const int nblocks = p.hc_lowrank >> 5;
  for (int c = 0; c < p.hc_count; ++c) {
    const int row = c * p.width + d;
    device const uint4* wr4 = reinterpret_cast<device const uint4*>(up_w + size_t(row) * size_t(p.hc_lowrank));
    device const half* srow = scales + size_t(row) * size_t(nblocks);
    float dp[8];
    #pragma unroll
    for (int b = 0; b < 8; ++b) dp[b] = 0.0f;
    for (int k16 = slane; k16 < k16_end; k16 += 16) {
      const uint4 q = wr4[k16];
      const float4 w0 = float4(as_type<char4>(q.x));
      const float4 w1 = float4(as_type<char4>(q.y));
      const float4 w2 = float4(as_type<char4>(q.z));
      const float4 w3 = float4(as_type<char4>(q.w));
      const float sc = float(srow[k16 >> 1]);
      #pragma unroll
      for (int b = 0; b < 8; ++b) {
        if (b < T) {
          threadgroup const float4* xb = reinterpret_cast<threadgroup const float4*>(s_x[b]) + k16 * 4;
          const float psum = dot(w0, xb[0]) + dot(w1, xb[1]) + dot(w2, xb[2]) + dot(w3, xb[3]);
          dp[b] = fma(psum, sc, dp[b]);
        }
      }
    }
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
      if (b < T) {
        float v = dp[b];
        v += simd_shuffle_xor(v, uint16_t(8));
        v += simd_shuffle_xor(v, uint16_t(4));
        v += simd_shuffle_xor(v, uint16_t(2));
        v += simd_shuffle_xor(v, uint16_t(1));
        if (slane == 0) {
          const float up_c = bf16_to_f32(f32_to_bf16(v));
          const float hn = bf16_to_f32(h_norm[(size_t(b) * p.hc_count + c) * p.width + d]);
          acc[b] = fma(sigmoid_f(up_c), hn, acc[b]);
        }
      }
    }
  }
  if (slane == 0) {
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
      if (b < T) out[size_t(b) * p.ld_out + d] = f32_to_bf16(acc[b] * inv_c);
    }
  }
}

struct RouterSgateP { int32_t ldx, ldy, tokens, n, k; };
// Fast T==1 router (+ stacked shared_expert_gate) GEMV: scalar accumulator, zero array spills.
kernel void router_sgate_bf16_t1_k(device const uint16_t* w [[buffer(0)]],
                                   device const uint16_t* x [[buffer(1)]],
                                   device uint16_t* y [[buffer(2)]],
                                   constant RouterSgateP& p [[buffer(3)]],
                                   uint bid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint simd_lane [[thread_index_in_simdgroup]],
                                   uint simd_id [[simdgroup_index_in_threadgroup]]) {
  const int row = int(bid);
  if (row >= p.n) return;
  const int k8 = p.k >> 3;
  device const uint4* wr4 = reinterpret_cast<device const uint4*>(w + size_t(row) * size_t(p.k));
  device const uint4* xr4 = reinterpret_cast<device const uint4*>(x);
  float a = 0.0f;
  for (int i = int(tid); i < k8; i += 128) {
    const uint4 wv = wr4[i];
    const uint4 xv = xr4[i];
    a = fma(as_type<float>(wv.x << 16), as_type<float>(xv.x << 16), a);
    a = fma(as_type<float>(wv.x & 0xffff0000u), as_type<float>(xv.x & 0xffff0000u), a);
    a = fma(as_type<float>(wv.y << 16), as_type<float>(xv.y << 16), a);
    a = fma(as_type<float>(wv.y & 0xffff0000u), as_type<float>(xv.y & 0xffff0000u), a);
    a = fma(as_type<float>(wv.z << 16), as_type<float>(xv.z << 16), a);
    a = fma(as_type<float>(wv.z & 0xffff0000u), as_type<float>(xv.z & 0xffff0000u), a);
    a = fma(as_type<float>(wv.w << 16), as_type<float>(xv.w << 16), a);
    a = fma(as_type<float>(wv.w & 0xffff0000u), as_type<float>(xv.w & 0xffff0000u), a);
  }
  threadgroup float red[4];
  const float ws = simd_sum(a);
  if (simd_lane == 0) red[simd_id] = ws;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    y[row] = f32_to_bf16((red[0] + red[1]) + (red[2] + red[3]));
  }
}

// Compile-time specialized T==2 router (+ stacked shared_expert_gate) GEMV: 1 row/TG, tg=128, float4 FMA.
kernel void router_sgate_bf16_t2_k(device const uint16_t* w [[buffer(0)]],
                                   device const uint16_t* x [[buffer(1)]],
                                   device uint16_t* y [[buffer(2)]],
                                   constant RouterSgateP& p [[buffer(3)]],
                                   uint bid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint simd_lane [[thread_index_in_simdgroup]],
                                   uint simd_id [[simdgroup_index_in_threadgroup]]) {
  const int row = int(bid);
  if (row >= p.n) return;
  const int k8 = p.k >> 3;
  device const uint4* wr4 = reinterpret_cast<device const uint4*>(w + size_t(row) * size_t(p.k));
  float4 acc[2] = {float4(0.0f), float4(0.0f)};
  for (int i = int(tid); i < k8; i += 128) {
    const uint4 wv = wr4[i];
    const float4 f0 = bf16x4_to_f32x4_u2(uint2(wv.x, wv.y));
    const float4 f1 = bf16x4_to_f32x4_u2(uint2(wv.z, wv.w));
    const size_t xoff = size_t(i) * 8u;
    #pragma unroll
    for (int b = 0; b < 2; ++b) {
      const uint4 xv = *reinterpret_cast<device const uint4*>(x + size_t(b) * size_t(p.ldx) + xoff);
      acc[b] = fma(f0, bf16x4_to_f32x4_u2(uint2(xv.x, xv.y)), acc[b]);
      acc[b] = fma(f1, bf16x4_to_f32x4_u2(uint2(xv.z, xv.w)), acc[b]);
    }
  }
  threadgroup float red[2][4];
  #pragma unroll
  for (int b = 0; b < 2; ++b) {
    const float4 a = acc[b];
    const float ws = simd_sum((a.x + a.y) + (a.z + a.w));
    if (simd_lane == 0u) red[b][simd_id] = ws;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 2u) {
    const float tot = (red[tid][0] + red[tid][1]) + (red[tid][2] + red[tid][3]);
    y[size_t(tid) * size_t(p.ldy) + size_t(row)] = f32_to_bf16(tot);
  }
}

// Compile-time specialized 2-row/TG router (+ stacked shared_expert_gate) GEMV (T=3,4,8):
// tg=128, reuses x loads and bf16x4 unpacks across 2 rows with strict FP32 accumulation.
template <int kNb>
inline void router_sgate_bf16_2r_impl(device const uint16_t* w,
                                      device const uint16_t* x,
                                      device uint16_t* y,
                                      constant RouterSgateP& p,
                                      uint bid,
                                      uint tid,
                                      uint simd_lane,
                                      uint simd_id,
                                      threadgroup float (*red)[4]) {
  const int row0 = int(bid) * 2;
  if (row0 >= p.n) return;
  const bool has1 = (row0 + 1) < p.n;
  const int row1 = has1 ? (row0 + 1) : row0;
  const int k8 = p.k >> 3;
  device const uint4* wr0 = reinterpret_cast<device const uint4*>(w + size_t(row0) * size_t(p.k));
  device const uint4* wr1 = reinterpret_cast<device const uint4*>(w + size_t(row1) * size_t(p.k));
  float acc0[kNb];
  float acc1[kNb];
  #pragma unroll
  for (int b = 0; b < kNb; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }
  for (int i = int(tid); i < k8; i += 128) {
    const uint4 wv0 = wr0[i];
    const uint4 wv1 = wr1[i];
    const float4 f00 = bf16x4_to_f32x4_u2(uint2(wv0.x, wv0.y));
    const float4 f01 = bf16x4_to_f32x4_u2(uint2(wv0.z, wv0.w));
    const float4 f10 = bf16x4_to_f32x4_u2(uint2(wv1.x, wv1.y));
    const float4 f11 = bf16x4_to_f32x4_u2(uint2(wv1.z, wv1.w));
    const size_t xoff = size_t(i) * 8u;
    #pragma unroll
    for (int b = 0; b < kNb; ++b) {
      const uint4 xv = *reinterpret_cast<device const uint4*>(x + size_t(b) * size_t(p.ldx) + xoff);
      const float4 x0 = bf16x4_to_f32x4_u2(uint2(xv.x, xv.y));
      const float4 x1 = bf16x4_to_f32x4_u2(uint2(xv.z, xv.w));
      acc0[b] += dot(f00, x0) + dot(f01, x1);
      acc1[b] += dot(f10, x0) + dot(f11, x1);
    }
  }
  #pragma unroll
  for (int b = 0; b < kNb; ++b) {
    const float ws0 = simd_sum(acc0[b]);
    const float ws1 = simd_sum(acc1[b]);
    if (simd_lane == 0u) {
      red[b][simd_id] = ws0;
      red[kNb + b][simd_id] = ws1;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < uint(kNb)) {
    const int b = int(tid);
    const float v0 = (red[b][0] + red[b][1]) + (red[b][2] + red[b][3]);
    const float v1 = (red[kNb + b][0] + red[kNb + b][1]) + (red[kNb + b][2] + red[kNb + b][3]);
    y[size_t(b) * size_t(p.ldy) + size_t(row0)] = f32_to_bf16(v0);
    if (has1) y[size_t(b) * size_t(p.ldy) + size_t(row1)] = f32_to_bf16(v1);
  }
}

#define DEF_ROUTER_SGATE_2R(NB) \
kernel void router_sgate_bf16_t##NB##_k(device const uint16_t* w [[buffer(0)]], \
                                        device const uint16_t* x [[buffer(1)]], \
                                        device uint16_t* y [[buffer(2)]], \
                                        constant RouterSgateP& p [[buffer(3)]], \
                                        uint bid [[threadgroup_position_in_grid]], \
                                        uint tid [[thread_index_in_threadgroup]], \
                                        uint simd_lane [[thread_index_in_simdgroup]], \
                                        uint simd_id [[simdgroup_index_in_threadgroup]]) { \
  threadgroup float red[2 * NB][4]; \
  router_sgate_bf16_2r_impl<NB>(w, x, y, p, bid, tid, simd_lane, simd_id, red); \
}
DEF_ROUTER_SGATE_2R(3)
DEF_ROUTER_SGATE_2R(4)
DEF_ROUTER_SGATE_2R(8)
#undef DEF_ROUTER_SGATE_2R

// High-CTA BF16 router (+ stacked shared_expert_gate) GEMV fallback (T=5,6,7): 1 TG of 128 threads per row.
kernel void router_sgate_bf16_k(device const uint16_t* w [[buffer(0)]],
                                device const uint16_t* x [[buffer(1)]],
                                device uint16_t* y [[buffer(2)]],
                                constant RouterSgateP& p [[buffer(3)]],
                                uint bid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint simd_lane [[thread_index_in_simdgroup]],
                                uint simd_id [[simdgroup_index_in_threadgroup]]) {
  const int row = int(bid);
  if (row >= p.n) return;
  const int T = p.tokens;
  const int k8 = p.k >> 3;
  device const uint4* wr4 = reinterpret_cast<device const uint4*>(w + size_t(row) * size_t(p.k));
  float acc[8];
  for (int b = 0; b < T; ++b) acc[b] = 0.0f;
  for (int i = int(tid); i < k8; i += 128) {
    const uint4 wv = wr4[i];
    const float4 f0 = bf16x4_to_f32x4_u2(uint2(wv.x, wv.y));
    const float4 f1 = bf16x4_to_f32x4_u2(uint2(wv.z, wv.w));
    const size_t xoff = size_t(i) * 8u;
    for (int b = 0; b < T; ++b) {
      const uint4 xv = *reinterpret_cast<device const uint4*>(x + size_t(b) * size_t(p.ldx) + xoff);
      acc[b] += dot(f0, bf16x4_to_f32x4_u2(uint2(xv.x, xv.y))) + dot(f1, bf16x4_to_f32x4_u2(uint2(xv.z, xv.w)));
    }
  }
  threadgroup float red[4][8];
  for (int b = 0; b < T; ++b) {
    const float ws = simd_sum(acc[b]);
    if (simd_lane == 0) red[simd_id][b] = ws;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (int(tid) < T) {
    const float tot = (red[0][tid] + red[1][tid]) + (red[2][tid] + red[3][tid]);
    y[size_t(tid) * p.ldy + row] = f32_to_bf16(tot);
  }
}

struct HcInjNormP { int32_t ld_sub, ld_inj, tokens, hc_count, width; float eps, gain_bias; };
kernel void hc_inject_rmsnorm_k(device uint16_t* hyper [[buffer(0)]],
                                device const uint16_t* sub_out [[buffer(1)]],
                                device const uint16_t* inj [[buffer(2)]],
                                device const uint16_t* next_gain [[buffer(3)]],
                                device uint16_t* hc_norm_out [[buffer(4)]],
                                constant HcInjNormP& p [[buffer(5)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint2 bid [[threadgroup_position_in_grid]],
                                uint simd_lane [[thread_index_in_simdgroup]],
                                uint simd_id [[simdgroup_index_in_threadgroup]]) {
  const int c = int(bid.x);
  const int t = int(bid.y);
  if (c >= p.hc_count || t >= p.tokens) return;
  const float inv_c = 1.0f / float(p.hc_count);
  const float w = 2.0f * sigmoid_fast(bf16_to_f32(inj[size_t(t) * p.ld_inj + c]) * inv_c);
  const size_t base = (size_t(t) * p.hc_count + c) * p.width;
  device uint16_t* hp = hyper + base;
  device const uint16_t* sp = sub_out + size_t(t) * p.ld_sub;
  device const uint16_t* gp = next_gain + size_t(c) * p.width;
  device uint16_t* op = hc_norm_out + base;
  threadgroup float red[8];
  if (p.width == 2048 && (p.ld_sub & 7) == 0) {
    // Prefetch next_gain before reduction barrier to hide load latency.
    const uint4 hv = reinterpret_cast<device const uint4*>(hp)[tid];
    const uint4 sv = reinterpret_cast<device const uint4*>(sp)[tid];
    const uint4 gv = reinterpret_cast<device const uint4*>(gp)[tid];
    const uint4 nv(
        pack_bf16x2_fast(fma(w, as_type<float>(sv.x << 16), as_type<float>(hv.x << 16)),
                         fma(w, as_type<float>(sv.x & 0xffff0000u), as_type<float>(hv.x & 0xffff0000u))),
        pack_bf16x2_fast(fma(w, as_type<float>(sv.y << 16), as_type<float>(hv.y << 16)),
                         fma(w, as_type<float>(sv.y & 0xffff0000u), as_type<float>(hv.y & 0xffff0000u))),
        pack_bf16x2_fast(fma(w, as_type<float>(sv.z << 16), as_type<float>(hv.z << 16)),
                         fma(w, as_type<float>(sv.z & 0xffff0000u), as_type<float>(hv.z & 0xffff0000u))),
        pack_bf16x2_fast(fma(w, as_type<float>(sv.w << 16), as_type<float>(hv.w << 16)),
                         fma(w, as_type<float>(sv.w & 0xffff0000u), as_type<float>(hv.w & 0xffff0000u))));
    reinterpret_cast<device uint4*>(hp)[tid] = nv;
    const float v0 = as_type<float>(nv.x << 16), v1 = as_type<float>(nv.x & 0xffff0000u);
    const float v2 = as_type<float>(nv.y << 16), v3 = as_type<float>(nv.y & 0xffff0000u);
    const float v4 = as_type<float>(nv.z << 16), v5 = as_type<float>(nv.z & 0xffff0000u);
    const float v6 = as_type<float>(nv.w << 16), v7 = as_type<float>(nv.w & 0xffff0000u);
    const float ss = fma(v0, v0, fma(v1, v1, fma(v2, v2, fma(v3, v3, fma(v4, v4, fma(v5, v5, fma(v6, v6, v7 * v7)))))));
    const float ws = simd_sum(ss);
    if (simd_lane == 0) red[simd_id] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = (red[0] + red[1]) + (red[2] + red[3]) + (red[4] + red[5]) + (red[6] + red[7]);
    const float inv = rsqrt(tot * (1.0f / 2048.0f) + p.eps);
    const float gb = p.gain_bias;
    const uint4 ov(
        pack_bf16x2_fast(v0 * inv * (gb + as_type<float>(gv.x << 16)), v1 * inv * (gb + as_type<float>(gv.x & 0xffff0000u))),
        pack_bf16x2_fast(v2 * inv * (gb + as_type<float>(gv.y << 16)), v3 * inv * (gb + as_type<float>(gv.y & 0xffff0000u))),
        pack_bf16x2_fast(v4 * inv * (gb + as_type<float>(gv.z << 16)), v5 * inv * (gb + as_type<float>(gv.z & 0xffff0000u))),
        pack_bf16x2_fast(v6 * inv * (gb + as_type<float>(gv.w << 16)), v7 * inv * (gb + as_type<float>(gv.w & 0xffff0000u))));
    reinterpret_cast<device uint4*>(op)[tid] = ov;
    return;
  }
  float ss = 0.0f;
  for (int i = int(tid); i < p.width; i += 256) {
    const uint16_t b = f32_to_bf16(fma(w, bf16_to_f32(sp[i]), bf16_to_f32(hp[i])));
    hp[i] = b;
    const float v = bf16_to_f32(b);
    ss = fma(v, v, ss);
  }
  const float ws = simd_sum(ss);
  if (simd_lane == 0) red[simd_id] = ws;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
  const float inv = rsqrt(tot / float(p.width) + p.eps);
  for (int i = int(tid); i < p.width; i += 256) {
    op[i] = f32_to_bf16(bf16_to_f32(hp[i]) * inv * (p.gain_bias + bf16_to_f32(gp[i])));
  }
}

)msl";

}  // namespace

Status qwen4_hc_expand(backend::Stream& s, const uint16_t* x, int ldx, uint16_t* hyper, int tokens, int hc_count,
                       int width) {
  if (tokens <= 0 || hc_count <= 0 || width <= 0) return Status::ok();
  struct { int32_t ldx, tokens, hc_count, width; } p{ldx, tokens, hc_count, width};
  mtl::BufferArg bufs[2] = {{0, x}, {1, hyper}};
  mtl::BytesArg bytes[1] = {{2, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib; d.msl_source = kQwen4Msl; d.kernel_name = "hc_expand_k";
  d.grid[0] = backend::div_up<uint32_t>(width, 256); d.grid[1] = tokens; d.tg[0] = 256;
  d.bufs = bufs; d.num_bufs = 2; d.bytes = bytes; d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status qwen4_grouped_rmsnorm(backend::Stream& s, const uint16_t* x, const uint16_t* gain, uint16_t* out, int tokens,
                             int groups, int group_size, float eps, float gain_bias) {
  if (tokens <= 0 || groups <= 0 || group_size <= 0) return Status::ok();
  struct { int32_t tokens, groups, group_size; float eps, gain_bias; } p{tokens, groups, group_size, eps, gain_bias};
  mtl::BufferArg bufs[3] = {{0, x}, {1, gain}, {2, out}};
  mtl::BytesArg bytes[1] = {{3, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib; d.msl_source = kQwen4Msl; d.kernel_name = "grouped_rmsnorm_k";
  d.grid[0] = groups; d.grid[1] = tokens; d.tg[0] = 256;
  d.bufs = bufs; d.num_bufs = 3; d.bytes = bytes; d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status qwen4_silu_scale_inplace(backend::Stream& s, uint16_t* x, int count, float scale) {
  if (count <= 0) return Status::ok();
  struct { int32_t count; float scale; } p{count, scale};
  mtl::BufferArg bufs[1] = {{0, x}};
  mtl::BytesArg bytes[1] = {{1, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib; d.msl_source = kQwen4Msl; d.kernel_name = "silu_scale_k";
  d.grid[0] = backend::div_up<uint32_t>(count, 256); d.tg[0] = 256;
  d.bufs = bufs; d.num_bufs = 1; d.bytes = bytes; d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status qwen4_hc_mix_streams(backend::Stream& s, const uint16_t* h_norm, const uint16_t* up_logits, uint16_t* out,
                            int ld_out, int tokens, int hc_count, int width) {
  if (tokens <= 0 || hc_count <= 0 || width <= 0) return Status::ok();
  struct { int32_t ld_out, tokens, hc_count, width; } p{ld_out, tokens, hc_count, width};
  mtl::BufferArg bufs[3] = {{0, h_norm}, {1, up_logits}, {2, out}};
  mtl::BytesArg bytes[1] = {{3, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib; d.msl_source = kQwen4Msl;
  if (tokens <= 32 && (width & 1) == 0 && (ld_out & 1) == 0) {
    constexpr uint32_t tg = 64u;
    d.kernel_name = "hc_mix_v2_k";
    d.grid[0] = backend::div_up<uint32_t>(width >> 1, tg); d.grid[1] = tokens; d.tg[0] = tg;
  } else if ((width & 7) == 0 && (ld_out & 7) == 0) {
    constexpr uint32_t tg = 256u;
    d.kernel_name = "hc_mix_v8_k";
    d.grid[0] = backend::div_up<uint32_t>(width >> 3, tg); d.grid[1] = tokens; d.tg[0] = tg;
  } else {
    d.kernel_name = "hc_mix_k";
    d.grid[0] = backend::div_up<uint32_t>(width, 256); d.grid[1] = tokens; d.tg[0] = 256;
  }
  d.bufs = bufs; d.num_bufs = 3; d.bytes = bytes; d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status qwen4_hc_inject(backend::Stream& s, uint16_t* hyper, const uint16_t* sub_out, int ld_sub,
                       const uint16_t* inject_logits, int ld_inj, int tokens, int hc_count, int width) {
  if (tokens <= 0 || hc_count <= 0 || width <= 0) return Status::ok();
  struct { int32_t ld_sub, ld_inj, tokens, hc_count, width; } p{ld_sub, ld_inj, tokens, hc_count, width};
  mtl::BufferArg bufs[3] = {{0, hyper}, {1, sub_out}, {2, inject_logits}};
  mtl::BytesArg bytes[1] = {{3, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib; d.msl_source = kQwen4Msl;
  if ((width & 7) == 0 && (ld_sub & 7) == 0) {
    const uint32_t tg = (tokens <= 4) ? 32u : 256u;
    d.kernel_name = "hc_inject_v8_k";
    d.grid[0] = backend::div_up<uint32_t>(width >> 3, tg); d.grid[1] = tokens; d.tg[0] = tg;
  } else {
    d.kernel_name = "hc_inject_k";
    d.grid[0] = backend::div_up<uint32_t>(width, 256); d.grid[1] = tokens; d.tg[0] = 256;
  }
  d.bufs = bufs; d.num_bufs = 3; d.bytes = bytes; d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status qwen4_hc_silu_up_mix(backend::Stream& s, const uint16_t* h_norm, const uint16_t* hc_down, int ld_down,
                            const uint16_t* up_w, uint16_t* out, int ld_out, int tokens, int hc_count, int width,
                            int hc_lowrank) {
  if (tokens <= 0 || hc_count <= 0 || width <= 0) return Status::ok();
  if (hc_lowrank > 512) return unimplemented("qwen4_hc_silu_up_mix: hc_lowrank %d > 512", hc_lowrank);
  struct { int32_t ld_down, ld_out, tokens, hc_count, width, hc_lowrank; } p{
      ld_down, ld_out, tokens, hc_count, width, hc_lowrank};
  mtl::BufferArg bufs[4] = {{0, h_norm}, {1, hc_down}, {2, up_w}, {3, out}};
  mtl::BytesArg bytes[1] = {{4, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib; d.msl_source = kQwen4Msl; d.kernel_name = "hc_silu_up_mix_k";
  d.grid[0] = backend::div_up<uint32_t>(width, 8); d.grid[1] = tokens; d.tg[0] = 256;
  d.bufs = bufs; d.num_bufs = 4; d.bytes = bytes; d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status qwen4_hc_silu_up_mix_fp8(backend::Stream& s, const uint16_t* h_norm, const uint16_t* hc_down, int ld_down,
                                const MatrixDesc& up_w, uint16_t* out, int ld_out, int tokens, int hc_count, int width,
                                int hc_lowrank) {
  if (tokens <= 0 || hc_count <= 0 || width <= 0 || hc_lowrank <= 0) return Status::ok();
  const bool is_q8 = (up_w.format == MatrixFormat::kQ8_0 && up_w.scales != nullptr);
  if (up_w.format != MatrixFormat::kFP8 && !is_q8)
    return invalid_argument("qwen4_hc_silu_up_mix_fp8: expected FP8 or split Q8_0 matrix");
  if (is_q8 && (hc_lowrank & 31) != 0)
    return invalid_argument("qwen4_hc_silu_up_mix_fp8: Q8_0 requires hc_lowrank multiple of 32 (got %d)", hc_lowrank);
  if (hc_lowrank > 512) return unimplemented("qwen4_hc_silu_up_mix_fp8: hc_lowrank %d > 512", hc_lowrank);
  const bool fixed_shape = hc_count == 4 && width == 2048 && hc_lowrank == 256 &&
                           up_w.n == 8192 && up_w.k == 256 && up_w.scales;
  struct HcFp8P {
    int32_t ld_down, ld_out, tokens, hc_count, width, hc_lowrank;
    int32_t has_row_scale, seg_num;
    int32_t seg_begin[4], seg_end[4], seg_step[4];
    float seg_scale[4];
  };
  HcFp8P p{};
  p.ld_down = ld_down;
  p.ld_out = ld_out;
  p.hc_count = hc_count;
  p.width = width;
  p.hc_lowrank = hc_lowrank;
  p.has_row_scale = (up_w.scales != nullptr) ? 1 : 0;
  p.seg_num = is_q8 ? 0 : std::min(up_w.num_segments, 4);
  for (int i = 0; i < p.seg_num; ++i) {
    p.seg_begin[i] = up_w.segments[i].row_begin;
    p.seg_end[i] = up_w.segments[i].row_end;
    p.seg_step[i] = up_w.segments[i].row_step;
    p.seg_scale[i] = up_w.segments[i].scale;
  }
  const void* rscale_buf = up_w.scales ? up_w.scales : up_w.data;
  for (int off = 0; off < tokens; off += 8) {
    const int nb = std::min(8, tokens - off);
    p.tokens = nb;
    mtl::BufferArg bufs[5] = {
        {0, h_norm + static_cast<size_t>(off) * (hc_count * width)},
        {1, hc_down + static_cast<size_t>(off) * ld_down},
        {2, up_w.data},
        {3, rscale_buf},
        {4, out + static_cast<size_t>(off) * ld_out},
    };
    mtl::BytesArg bytes[1] = {{5, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib; d.msl_source = kQwen4Msl;
    const bool use_t3 = !is_q8 && fixed_shape && tokens == 3;
    bool use_tg256 = use_t3;
    if (is_q8) {
      if (fixed_shape && nb == 1) {
        d.kernel_name = "hc_silu_up_mix_q8_fixed_k";
        use_tg256 = true;
      } else if (fixed_shape && nb == 2) {
        d.kernel_name = "hc_silu_up_mix_q8_fixed_t2_k";
        use_tg256 = true;
      } else if (fixed_shape && nb == 3) {
        d.kernel_name = "hc_silu_up_mix_q8_fixed_t3_k";
        use_tg256 = true;
      } else if (fixed_shape && nb == 4) {
        d.kernel_name = "hc_silu_up_mix_q8_fixed_t4_k";
        use_tg256 = true;
      } else if (fixed_shape && nb == 8) {
        d.kernel_name = "hc_silu_up_mix_q8_fixed_t8_k";
        use_tg256 = true;
      } else {
        d.kernel_name = "hc_silu_up_mix_q8_k";
      }
    } else if (fixed_shape && tokens == 1) {
      d.kernel_name = "hc_silu_up_mix_fp8_fixed_k";
    } else if (use_t3) {
      d.kernel_name = "hc_silu_up_mix_fp8_t3_k";
    } else {
      d.kernel_name = nb == 1 ? "hc_silu_up_mix_fp8_t1_k" : "hc_silu_up_mix_fp8_k";
    }
    d.grid[0] = backend::div_up<uint32_t>(width, use_tg256 ? 16 : 8);
    d.tg[0] = use_tg256 ? 256 : 128;
    d.bufs = bufs; d.num_bufs = 5; d.bytes = bytes; d.num_bytes = 1;
    TS_RETURN_IF_ERROR(mtl::dispatch(s, d));
  }
  return Status::ok();
}

Status qwen4_hc_inject_rmsnorm(backend::Stream& s, uint16_t* hyper, const uint16_t* sub_out, int ld_sub,
                               const uint16_t* inject_logits, int ld_inj, const uint16_t* next_gain,
                               uint16_t* hc_norm_out, int tokens, int hc_count, int width, float eps,
                               float gain_bias) {
  if (tokens <= 0 || hc_count <= 0 || width <= 0) return Status::ok();
  struct { int32_t ld_sub, ld_inj, tokens, hc_count, width; float eps, gain_bias; } p{
      ld_sub, ld_inj, tokens, hc_count, width, eps, gain_bias};
  mtl::BufferArg bufs[5] = {{0, hyper}, {1, sub_out}, {2, inject_logits}, {3, next_gain}, {4, hc_norm_out}};
  mtl::BytesArg bytes[1] = {{5, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib; d.msl_source = kQwen4Msl; d.kernel_name = "hc_inject_rmsnorm_k";
  d.grid[0] = hc_count; d.grid[1] = tokens; d.tg[0] = 256;
  d.bufs = bufs; d.num_bufs = 5; d.bytes = bytes; d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status qwen4_ple_gate(backend::Stream& s, const uint16_t* key_normed, const uint16_t* query_normed,
                      const uint16_t* value, int ld_val, uint16_t* gv_out, int tokens, int hc_count, int width) {
  if (tokens <= 0 || hc_count <= 0 || width <= 0) return Status::ok();
  struct { int32_t ld_val, tokens, hc_count, width; } p{ld_val, tokens, hc_count, width};
  mtl::BufferArg bufs[4] = {{0, key_normed}, {1, query_normed}, {2, value}, {3, gv_out}};
  mtl::BytesArg bytes[1] = {{4, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib; d.msl_source = kQwen4Msl; d.kernel_name = "ple_gate_k";
  d.grid[0] = hc_count; d.grid[1] = tokens; d.tg[0] = 256;
  d.bufs = bufs; d.num_bufs = 4; d.bytes = bytes; d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status qwen4_hc_add_broadcast(backend::Stream& s, uint16_t* hyper, const uint16_t* add, int ld_add, int tokens,
                              int hc_count, int width) {
  if (tokens <= 0 || hc_count <= 0 || width <= 0) return Status::ok();
  struct { int32_t ld_add, tokens, hc_count, width; } p{ld_add, tokens, hc_count, width};
  mtl::BufferArg bufs[2] = {{0, hyper}, {1, add}};
  mtl::BytesArg bytes[1] = {{2, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib; d.msl_source = kQwen4Msl; d.kernel_name = "hc_add_broadcast_k";
  d.grid[0] = backend::div_up<uint32_t>(width, 256); d.grid[1] = tokens; d.tg[0] = 256;
  d.bufs = bufs; d.num_bufs = 2; d.bytes = bytes; d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status qwen4_gather_bf16_rows(backend::Stream& s, const uint16_t* src, const int32_t* row_indices, uint16_t* dst,
                              int rows, int row_width, int max_src_rows) {
  if (rows <= 0 || row_width <= 0) return Status::ok();
  struct { int32_t rows, row_width, max_src_rows; } p{rows, row_width, max_src_rows};
  mtl::BufferArg bufs[3] = {{0, src}, {1, row_indices}, {2, dst}};
  mtl::BytesArg bytes[1] = {{3, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib; d.msl_source = kQwen4Msl; d.kernel_name = "gather_bf16_rows_k";
  d.grid[0] = backend::div_up<uint32_t>(row_width, 256); d.grid[1] = rows; d.tg[0] = 256;
  d.bufs = bufs; d.num_bufs = 3; d.bytes = bytes; d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status qwen4_restore_ple_state(backend::Stream& s, void* fixed_data, size_t fixed_stride, const void* save_steps,
                               size_t save_step_stride, size_t ple_state_offset, size_t ple_state_bytes,
                               int save_max_steps, int seq, int row_idx, int m_accepted) {
  if (!fixed_data || !save_steps || ple_state_bytes == 0 || m_accepted - 1 >= save_max_steps || m_accepted < 1)
    return Status::ok();
  const uint64_t dst_off = (static_cast<uint64_t>(seq) * fixed_stride + ple_state_offset) / 4;
  const uint64_t src_off = ((static_cast<uint64_t>(row_idx) * static_cast<uint64_t>(save_max_steps) +
                             static_cast<uint64_t>(m_accepted - 1)) * save_step_stride + ple_state_offset) / 4;
  const uint64_t count = ple_state_bytes / 4;
  struct { uint64_t dst_off_u32, src_off_u32, count; } p{dst_off, src_off, count};
  mtl::BufferArg bufs[2] = {{0, fixed_data}, {1, save_steps}};
  mtl::BytesArg bytes[1] = {{2, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib; d.msl_source = kQwen4Msl; d.kernel_name = "copy_u32_k";
  d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(count), 256); d.tg[0] = 256;
  d.bufs = bufs; d.num_bufs = 2; d.bytes = bytes; d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status qwen4_ple_dilated_conv_add(backend::Stream& s, const uint16_t* gv_normed, const uint16_t* gv,
                                  const uint16_t* conv_weight, void* fixed_data, size_t fixed_stride,
                                  size_t ple_state_offset, uint16_t* hyper, const StepView& step, const SeqView& seqs,
                                  int channels, int kernel_size, int dilation, void* save_steps,
                                  size_t save_step_stride, int save_max_steps) {
  if (step.rows <= 0 || channels <= 0) return Status::ok();
  const bool has_save = (save_steps != nullptr && save_max_steps > 0);
  struct {
    uint64_t fixed_stride, ple_state_offset, save_step_stride;
    int32_t max_seqs, rows, channels, kernel_size, dilation, save_max_steps, has_save;
  } p{fixed_stride, ple_state_offset, save_step_stride, seqs.max_seqs, step.rows, channels, kernel_size, dilation,
      save_max_steps, has_save ? 1 : 0};
  mtl::BufferArg bufs[9] = {
      {0, gv_normed}, {1, gv}, {2, conv_weight}, {3, fixed_data},
      {4, hyper}, {5, step.row_seq}, {6, step.row_ntok}, {7, step.row_tok0},
      {8, has_save ? save_steps : fixed_data},
  };
  mtl::BytesArg bytes[1] = {{9, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib; d.msl_source = kQwen4Msl; d.kernel_name = "ple_dilated_conv_k";
  d.grid[0] = backend::div_up<uint32_t>(channels, 256); d.grid[1] = step.rows; d.tg[0] = 256;
  d.bufs = bufs; d.num_bufs = 9; d.bytes = bytes; d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status qwen4_router_sgate_bf16(backend::Stream& s, const uint16_t* w, const uint16_t* x, int ldx, uint16_t* y, int ldy,
                               int tokens, int n, int k) {
  if (tokens <= 0 || n <= 0 || k <= 0) return Status::ok();
  if ((k & 7) != 0 || (ldx & 7) != 0)
    return invalid_argument("qwen4_router_sgate_bf16: k=%d ldx=%d must be multiples of 8", k, ldx);
  for (int off = 0; off < tokens; off += 8) {
    const int nb = std::min(8, tokens - off);
    struct { int32_t ldx, ldy, tokens, n, k; } p{ldx, ldy, nb, n, k};
    mtl::BufferArg bufs[3] = {
        {0, w},
        {1, x + static_cast<size_t>(off) * ldx},
        {2, y + static_cast<size_t>(off) * ldy},
    };
    mtl::BytesArg bytes[1] = {{3, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib; d.msl_source = kQwen4Msl;
    switch (nb) {
      case 1:
        d.kernel_name = "router_sgate_bf16_t1_k";
        d.grid[0] = static_cast<uint32_t>(n);
        break;
      case 2:
        d.kernel_name = "router_sgate_bf16_t2_k";
        d.grid[0] = static_cast<uint32_t>(n);
        break;
      case 3:
        d.kernel_name = "router_sgate_bf16_t3_k";
        d.grid[0] = backend::div_up<uint32_t>(n, 2);
        break;
      case 4:
        d.kernel_name = "router_sgate_bf16_t4_k";
        d.grid[0] = backend::div_up<uint32_t>(n, 2);
        break;
      case 8:
        d.kernel_name = "router_sgate_bf16_t8_k";
        d.grid[0] = backend::div_up<uint32_t>(n, 2);
        break;
      default:
        d.kernel_name = "router_sgate_bf16_k";
        d.grid[0] = static_cast<uint32_t>(n);
        break;
    }
    d.tg[0] = 128;
    d.bufs = bufs; d.num_bufs = 3; d.bytes = bytes; d.num_bytes = 1;
    TS_RETURN_IF_ERROR(mtl::dispatch(s, d));
  }
  return Status::ok();
}

Status qwen4_ngram_gather(backend::Stream& s, const void* table_data, const float* table_scales, int table_dtype,
                          int64_t total_rows, const int64_t* row_ids, uint16_t* out, int tokens, int ngram_heads,
                          int head_dim, int scale_blocks) {
  if (tokens <= 0 || ngram_heads <= 0 || head_dim <= 0) return Status::ok();
  struct {
    int64_t total_rows;
    int32_t table_dtype, tokens, ngram_heads, head_dim, has_scales, scale_blocks;
  } p{total_rows, table_dtype, tokens, ngram_heads, head_dim, table_scales ? 1 : 0, scale_blocks > 0 ? scale_blocks : 1};
  const void* dummy = table_data;
  mtl::BufferArg bufs[4] = {
      {0, table_data}, {1, table_scales ? static_cast<const void*>(table_scales) : dummy}, {2, row_ids}, {3, out}};
  mtl::BytesArg bytes[1] = {{4, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib; d.msl_source = kQwen4Msl; d.kernel_name = "ngram_gather_k";
  d.grid[0] = tokens * ngram_heads; d.tg[0] = head_dim;
  d.bufs = bufs; d.num_bufs = 4; d.bytes = bytes; d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status qwen4_ngram_hash(backend::Stream& s, const StepView& step, int64_t* prev_ctx, const int64_t* multipliers,
                        const int64_t* head_vocab_sizes, const int64_t* head_offsets, int64_t eos_token_id,
                        int ngram_size, int heads_per_ngram, int max_seqs, int64_t* out_row_ids) {
  if (step.tokens <= 0 || step.rows <= 0 || ngram_size < 2 || ngram_size > 8 || heads_per_ngram <= 0)
    return Status::ok();
  struct {
    int64_t eos_token_id;
    int32_t rows, tokens, ngram_size, heads_per_ngram, max_seqs, _pad;
  } p{eos_token_id, step.rows, step.tokens, ngram_size, heads_per_ngram, max_seqs, 0};
  mtl::BufferArg bufs[11] = {
      {0, step.row_seq},   {1, step.row_npast},  {2, step.row_ntok},        {3, step.row_tok0},
      {4, step.tok_row},   {5, step.input_ids},  {6, prev_ctx},             {7, multipliers},
      {8, head_vocab_sizes}, {9, head_offsets},  {10, out_row_ids},
  };
  mtl::BytesArg bytes[1] = {{11, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib; d.msl_source = kQwen4Msl; d.kernel_name = "ngram_hash_tokens_k";
  d.grid[0] = backend::div_up<uint32_t>(step.tokens, 256); d.tg[0] = 256;
  d.bufs = bufs; d.num_bufs = 11; d.bytes = bytes; d.num_bytes = 1;
  TS_RETURN_IF_ERROR(mtl::dispatch(s, d));

  struct {
    int64_t eos_token_id;
    int32_t rows, context_len, max_seqs, _pad;
  } up{eos_token_id, step.rows, ngram_size - 1, max_seqs, 0};
  mtl::BufferArg ubufs[6] = {
      {0, step.row_seq}, {1, step.row_npast}, {2, step.row_ntok},
      {3, step.row_tok0}, {4, step.input_ids}, {5, prev_ctx},
  };
  mtl::BytesArg ubytes[1] = {{6, &up, sizeof(up)}};
  mtl::Dispatch ud;
  ud.library_name = kLib; ud.msl_source = kQwen4Msl; ud.kernel_name = "ngram_update_ctx_k";
  ud.grid[0] = backend::div_up<uint32_t>(step.rows, 64); ud.tg[0] = 64;
  ud.bufs = ubufs; ud.num_bufs = 6; ud.bytes = ubytes; ud.num_bytes = 1;
  return mtl::dispatch(s, ud);
}


}  // namespace blocks
}  // namespace ts
