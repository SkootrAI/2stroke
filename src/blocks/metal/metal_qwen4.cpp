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
#include <metal_simdgroup_matrix>
using namespace metal;

inline float bf16_to_f32(uint16_t u) { return as_type<float>(uint32_t(u) << 16); }
inline uint16_t f32_to_bf16(float f) {
  uint32_t u = as_type<uint32_t>(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x0040u);
  uint32_t r = 0x7fffu + ((u >> 16) & 1u);
  return uint16_t((u + r) >> 16);
}
inline float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float silu_f(float x) { return x / (1.0f + exp(-x)); }

constant float kE2M1[16] = {
  0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
  -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};
inline float e2m1_f(uint32_t code) { return kE2M1[code & 15u]; }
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
inline half4 bf16x4_to_h4(uint2 v) {
  return half4(as_type<float4>(uint4(v.x << 16, v.x & 0xffff0000u, v.y << 16, v.y & 0xffff0000u)));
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
  if (p.group_size == 2048) {
    // Fast single-pass vectorized path for Qwen4 width=2048 (256 threads x 8 BF16 = 2048).
    const uint4 xv = reinterpret_cast<device const uint4*>(xp)[tid];
    const float v0 = as_type<float>(xv.x << 16), v1 = as_type<float>(xv.x & 0xffff0000u);
    const float v2 = as_type<float>(xv.y << 16), v3 = as_type<float>(xv.y & 0xffff0000u);
    const float v4 = as_type<float>(xv.z << 16), v5 = as_type<float>(xv.z & 0xffff0000u);
    const float v6 = as_type<float>(xv.w << 16), v7 = as_type<float>(xv.w & 0xffff0000u);
    float ss = fma(v0, v0, fma(v1, v1, fma(v2, v2, fma(v3, v3, fma(v4, v4, fma(v5, v5, fma(v6, v6, v7 * v7)))))));
    float ws = simd_sum(ss);
    threadgroup float red[8];
    if (simd_lane == 0) red[simd_id] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (red[0] + red[1]) + (red[2] + red[3]) + (red[4] + red[5]) + (red[6] + red[7]);
    float inv = rsqrt(tot * (1.0f / 2048.0f) + p.eps);
    const uint4 gv = reinterpret_cast<device const uint4*>(gp)[tid];
    const float gb = p.gain_bias;
    uint4 ov;
    ov.x = pack_bf16x2(v0 * inv * (gb + as_type<float>(gv.x << 16)), v1 * inv * (gb + as_type<float>(gv.x & 0xffff0000u)));
    ov.y = pack_bf16x2(v2 * inv * (gb + as_type<float>(gv.y << 16)), v3 * inv * (gb + as_type<float>(gv.y & 0xffff0000u)));
    ov.z = pack_bf16x2(v4 * inv * (gb + as_type<float>(gv.z << 16)), v5 * inv * (gb + as_type<float>(gv.z & 0xffff0000u)));
    ov.w = pack_bf16x2(v6 * inv * (gb + as_type<float>(gv.w << 16)), v7 * inv * (gb + as_type<float>(gv.w & 0xffff0000u)));
    reinterpret_cast<device uint4*>(op)[tid] = ov;
    return;
  }
  float ss = 0.0f;
  for (int i = int(tid); i < p.group_size; i += 256) {
    float v = bf16_to_f32(xp[i]);
    ss = fma(v, v, ss);
  }
  float ws = simd_sum(ss);
  threadgroup float red[8];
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
  for (int c = 0; c < p.hc_count; ++c) {
    const uint4 h = hn[size_t(c) * w8];
    const uint4 u = ul[size_t(c) * w8];
    a0 = fma(sigmoid_f(as_type<float>(u.x << 16)), as_type<float>(h.x << 16), a0);
    a1 = fma(sigmoid_f(as_type<float>(u.x & 0xffff0000u)), as_type<float>(h.x & 0xffff0000u), a1);
    a2 = fma(sigmoid_f(as_type<float>(u.y << 16)), as_type<float>(h.y << 16), a2);
    a3 = fma(sigmoid_f(as_type<float>(u.y & 0xffff0000u)), as_type<float>(h.y & 0xffff0000u), a3);
    a4 = fma(sigmoid_f(as_type<float>(u.z << 16)), as_type<float>(h.z << 16), a4);
    a5 = fma(sigmoid_f(as_type<float>(u.z & 0xffff0000u)), as_type<float>(h.z & 0xffff0000u), a5);
    a6 = fma(sigmoid_f(as_type<float>(u.w << 16)), as_type<float>(h.w << 16), a6);
    a7 = fma(sigmoid_f(as_type<float>(u.w & 0xffff0000u)), as_type<float>(h.w & 0xffff0000u), a7);
  }
  const float inv_c = 1.0f / float(p.hc_count);
  uint4 ov(pack_bf16x2(a0 * inv_c, a1 * inv_c), pack_bf16x2(a2 * inv_c, a3 * inv_c),
           pack_bf16x2(a4 * inv_c, a5 * inv_c), pack_bf16x2(a6 * inv_c, a7 * inv_c));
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

struct MoeTopkP { int32_t ld_logits, tokens, num_experts, top_k, norm_topk_prob; };
// Fast 1-simdgroup (32-thread), zero-barrier, zero-SRAM top-k softmax for num_experts <= 256.
kernel void moe_topk_sg_k(device const uint16_t* logits [[buffer(0)]],
                          device int32_t* topk_ids [[buffer(1)]],
                          device float* topk_weights [[buffer(2)]],
                          constant MoeTopkP& p [[buffer(3)]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint bid [[threadgroup_position_in_grid]]) {
  const int t = int(bid);
  if (t >= p.tokens) return;
  device const uint16_t* lp = logits + size_t(t) * p.ld_logits;
  float v[8];
  float mx = -1e38f;
  for (int i = 0; i < 8; ++i) {
    const int e = int(lane) + i * 32;
    const float lv = (e < p.num_experts) ? bf16_to_f32(lp[e]) : -1e38f;
    v[i] = lv;
    mx = max(mx, lv);
  }
  const float gmax = simd_max(mx);
  float esum = 0.0f;
  for (int i = 0; i < 8; ++i) {
    const int e = int(lane) + i * 32;
    const float ev = (e < p.num_experts) ? exp(v[i] - gmax) : 0.0f;
    v[i] = ev;
    esum += ev;
  }
  const float inv = 1.0f / simd_sum(esum);
  for (int i = 0; i < 8; ++i) {
    const int e = int(lane) + i * 32;
    v[i] = (e < p.num_experts) ? (v[i] * inv) : -2.0f;
  }
  int32_t ids[16];
  float vals[16];
  float w_tot = 0.0f;
  for (int k = 0; k < p.top_k; ++k) {
    float bv = -2.0f;
    int32_t be = p.num_experts;
    int bi = -1;
    for (int i = 0; i < 8; ++i) {
      const int e = int(lane) + i * 32;
      if (v[i] > bv || (v[i] == bv && e < be)) { bv = v[i]; be = e; bi = i; }
    }
    float gv = bv;
    int32_t ge = be;
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = simd_shuffle_xor(gv, uint16_t(off));
      const int32_t oe = simd_shuffle_xor(ge, uint16_t(off));
      if (ov > gv || (ov == gv && oe < ge)) { gv = ov; ge = oe; }
    }
    if (ge == be && bi >= 0) v[bi] = -2.0f;
    if (lane == 0) { ids[k] = ge; vals[k] = gv; w_tot += gv; }
  }
  if (lane == 0) {
    const float norm = (p.norm_topk_prob && w_tot > 0.0f) ? (1.0f / w_tot) : 1.0f;
    for (int k = 0; k < p.top_k; ++k) {
      topk_ids[size_t(t) * p.top_k + k] = ids[k];
      topk_weights[size_t(t) * p.top_k + k] = bf16_to_f32(f32_to_bf16(vals[k] * norm));
    }
  }
}

kernel void moe_topk_k(device const uint16_t* logits [[buffer(0)]],
                       device int32_t* topk_ids [[buffer(1)]],
                       device float* topk_weights [[buffer(2)]],
                       constant MoeTopkP& p [[buffer(3)]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint bid [[threadgroup_position_in_grid]],
                       uint simd_lane [[thread_index_in_simdgroup]],
                       uint simd_id [[simdgroup_index_in_threadgroup]]) {
  const int t = int(bid);
  if (t >= p.tokens) return;
  threadgroup float probs[512];
  threadgroup float red[8];
  device const uint16_t* lp = logits + size_t(t) * p.ld_logits;
  float mx = -1e38f;
  for (int e = int(tid); e < p.num_experts; e += 256) mx = max(mx, bf16_to_f32(lp[e]));
  float wmax = simd_max(mx);
  if (simd_lane == 0) red[simd_id] = wmax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float gmax = max(max(max(red[0], red[1]), max(red[2], red[3])), max(max(red[4], red[5]), max(red[6], red[7])));
  float esum = 0.0f;
  for (int e = int(tid); e < p.num_experts; e += 256) {
    float ev = exp(bf16_to_f32(lp[e]) - gmax);
    probs[e] = ev;
    esum += ev;
  }
  float wsum = simd_sum(esum);
  if (simd_lane == 0) red[simd_id] = wsum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
  float inv = 1.0f / tot;
  for (int e = int(tid); e < p.num_experts; e += 256) probs[e] *= inv;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float red_v[8];
  threadgroup int32_t red_e[8];
  const bool fast_256 = (p.num_experts <= 256);
  float my_p = (int(tid) < p.num_experts) ? probs[tid] : -2.0f;
  int32_t ids[16];
  float vals[16];
  float w_tot = 0.0f;
  for (int k = 0; k < p.top_k; ++k) {
    float bv = -2.0f;
    int32_t be = p.num_experts;
    if (fast_256) {
      bv = my_p;
      be = int32_t(tid);
    } else {
      for (int e = int(tid); e < p.num_experts; e += 256) {
        const float v = probs[e];
        if (v > bv || (v == bv && e < be)) { bv = v; be = e; }
      }
    }
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = simd_shuffle_xor(bv, uint16_t(off));
      const int32_t oe = simd_shuffle_xor(be, uint16_t(off));
      if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
    }
    if (simd_lane == 0) { red_v[simd_id] = bv; red_e[simd_id] = be; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gv = red_v[0];
    int32_t ge = red_e[0];
    for (int w = 1; w < 8; ++w) {
      if (red_v[w] > gv || (red_v[w] == gv && red_e[w] < ge)) { gv = red_v[w]; ge = red_e[w]; }
    }
    if (fast_256) {
      if (int32_t(tid) == ge) my_p = -2.0f;
    } else if (tid == 0) {
      probs[ge] = -2.0f;
    }
    if (tid == 0) { ids[k] = ge; vals[k] = gv; w_tot += gv; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) {
    float norm = (p.norm_topk_prob && w_tot > 0.0f) ? (1.0f / w_tot) : 1.0f;
    for (int k = 0; k < p.top_k; ++k) {
      topk_ids[size_t(t) * p.top_k + k] = ids[k];
      topk_weights[size_t(t) * p.top_k + k] = bf16_to_f32(f32_to_bf16(vals[k] * norm));
    }
  }
}

inline float row_dot_bf16(device const uint16_t* w, device const uint16_t* x, int K, int lane) {
  float acc = 0.0f;
  for (int c = lane * 2; c < K; c += 64) {
    acc = fma(bf16_to_f32(w[c]), bf16_to_f32(x[c]), fma(bf16_to_f32(w[c + 1]), bf16_to_f32(x[c + 1]), acc));
  }
  return simd_sum(acc);
}

inline float row_dot_nvfp4(device const uint8_t* wc, device const uint8_t* ws, float gs, device const uint16_t* x,
                           int K, int lane) {
  float acc = 0.0f;
  const int nb = K / 16;
  for (int b = lane; b < nb; b += 32) {
    float bs = e4m3_f(ws[b]) * gs;
    device const uint8_t* cp = wc + b * 8;
    device const uint16_t* xp = x + b * 16;
    float s = 0.0f;
    for (int j = 0; j < 8; ++j) {
      uint8_t byte = cp[j];
      s = fma(e2m1_f(byte & 0xfu), bf16_to_f32(xp[2 * j]),
              fma(e2m1_f((byte >> 4) & 0xfu), bf16_to_f32(xp[2 * j + 1]), s));
    }
    acc = fma(bs, s, acc);
  }
  return simd_sum(acc);
}

inline float row_dot_fp8_b128(device const uint8_t* wf, device const float* ws, device const uint16_t* x, int K,
                              int lane) {
  float acc = 0.0f;
  for (int c = lane; c < K; c += 32) acc = fma(e4m3_f(wf[c]) * ws[c >> 7], bf16_to_f32(x[c]), acc);
  return simd_sum(acc);
}

struct MoeGuP { int32_t ldx, format, moe_ffn, K, tokens, top_k; };
kernel void moe_gate_up_k(device const uint16_t* x [[buffer(0)]],
                          device const uint8_t* w_data [[buffer(1)]],
                          device const uint8_t* w_scales [[buffer(2)]],
                          device const float* w_gscales [[buffer(3)]],
                          device const int32_t* topk_ids [[buffer(4)]],
                          device uint16_t* act [[buffer(5)]],
                          constant MoeGuP& p [[buffer(6)]],
                          uint2 bid [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint simd_lane [[thread_index_in_simdgroup]],
                          uint simd_id [[simdgroup_index_in_threadgroup]]) {
  threadgroup half s_x[4096];
  threadgroup half2 lut_s[256];
  const int tk = int(bid.y);
  if (tk >= p.tokens * p.top_k) return;
  const int t = tk / p.top_k;
  device const uint16_t* xp = x + size_t(t) * p.ldx;
  if (p.format == 1 && p.K <= 4096 && (p.K & 7) == 0 && (p.ldx & 7) == 0) {
    lut_s[tid] = half2(half(kE2M1[tid & 15u]), half(kE2M1[(tid >> 4) & 15u]));
    device const uint4* xp8 = reinterpret_cast<device const uint4*>(xp);
    threadgroup half4* sx4 = reinterpret_cast<threadgroup half4*>(s_x);
    const int K8 = p.K >> 3;
    for (int c = int(tid); c < K8; c += 256) {
      const uint4 xv = xp8[c];
      sx4[2 * c + 0] = half4(half(as_type<float>(xv.x << 16)), half(as_type<float>(xv.x & 0xffff0000u)),
                             half(as_type<float>(xv.y << 16)), half(as_type<float>(xv.y & 0xffff0000u)));
      sx4[2 * c + 1] = half4(half(as_type<float>(xv.z << 16)), half(as_type<float>(xv.z & 0xffff0000u)),
                             half(as_type<float>(xv.w << 16)), half(as_type<float>(xv.w & 0xffff0000u)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int m = int(bid.x) * 8 + int(simd_id);
    if (m >= p.moe_ffn) return;
    const int e = topk_ids[tk];
    const int N = 2 * p.moe_ffn;
    const int nb = p.K / 16;
    device const uint8_t* wc = w_data + size_t(e) * N * (p.K / 2);
    device const uint8_t* ws = w_scales + size_t(e) * N * nb;
    const float gs256 = w_gscales[e] * 256.0f;
    device const uint2* wg2 = reinterpret_cast<device const uint2*>(wc + size_t(m) * (p.K / 2));
    device const uint2* wu2 = reinterpret_cast<device const uint2*>(wc + size_t(p.moe_ffn + m) * (p.K / 2));
    device const uint8_t* wsg = ws + size_t(m) * nb;
    device const uint8_t* wsu = ws + size_t(p.moe_ffn + m) * nb;
    float acc_g = 0.0f, acc_u = 0.0f;
    for (int b = int(simd_lane); b < nb; b += 32) {
      const float bsg = e4m3_raw_f(wsg[b]) * gs256;
      const float bsu = e4m3_raw_f(wsu[b]) * gs256;
      const uint2 pg = wg2[b];
      const uint2 pu = wu2[b];
      const half4 h0 = sx4[b * 4 + 0];
      const half4 h1 = sx4[b * 4 + 1];
      const half4 h2 = sx4[b * 4 + 2];
      const half4 h3 = sx4[b * 4 + 3];
      const float sg = (float(dot(half4(lut_s[pg.x & 255u], lut_s[(pg.x >> 8) & 255u]), h0)) +
                        float(dot(half4(lut_s[(pg.x >> 16) & 255u], lut_s[(pg.x >> 24) & 255u]), h1))) +
                       (float(dot(half4(lut_s[pg.y & 255u], lut_s[(pg.y >> 8) & 255u]), h2)) +
                        float(dot(half4(lut_s[(pg.y >> 16) & 255u], lut_s[(pg.y >> 24) & 255u]), h3)));
      const float su = (float(dot(half4(lut_s[pu.x & 255u], lut_s[(pu.x >> 8) & 255u]), h0)) +
                        float(dot(half4(lut_s[(pu.x >> 16) & 255u], lut_s[(pu.x >> 24) & 255u]), h1))) +
                       (float(dot(half4(lut_s[pu.y & 255u], lut_s[(pu.y >> 8) & 255u]), h2)) +
                        float(dot(half4(lut_s[(pu.y >> 16) & 255u], lut_s[(pu.y >> 24) & 255u]), h3)));
      acc_g = fma(bsg, sg, acc_g);
      acc_u = fma(bsu, su, acc_u);
    }
    const float g = simd_sum(acc_g);
    const float u = simd_sum(acc_u);
    if (simd_lane == 0) act[size_t(tk) * p.moe_ffn + m] = f32_to_bf16(silu_f(g) * u);
    return;
  }
  const int m = int(bid.x) * 8 + int(simd_id);
  if (m >= p.moe_ffn) return;
  const int e = topk_ids[tk];
  const int N = 2 * p.moe_ffn;
  float g = 0.0f, u = 0.0f;
  if (p.format == 0) {
    device const uint16_t* wb = reinterpret_cast<device const uint16_t*>(w_data) + (size_t(e) * N) * p.K;
    g = row_dot_bf16(wb + size_t(m) * p.K, xp, p.K, int(simd_lane));
    u = row_dot_bf16(wb + size_t(p.moe_ffn + m) * p.K, xp, p.K, int(simd_lane));
  } else if (p.format == 1) {
    device const uint8_t* wc = w_data + size_t(e) * N * (p.K / 2);
    device const uint8_t* ws = w_scales + size_t(e) * N * (p.K / 16);
    float gs = w_gscales[e];
    g = row_dot_nvfp4(wc + size_t(m) * (p.K / 2), ws + size_t(m) * (p.K / 16), gs, xp, p.K, int(simd_lane));
    u = row_dot_nvfp4(wc + size_t(p.moe_ffn + m) * (p.K / 2), ws + size_t(p.moe_ffn + m) * (p.K / 16), gs, xp, p.K,
                      int(simd_lane));
  } else {
    int nb = (N + 127) / 128, kb = (p.K + 127) / 128;
    device const uint8_t* wf = w_data + (size_t(e) * N) * p.K;
    device const float* ws = reinterpret_cast<device const float*>(w_scales) + (size_t(e) * nb) * kb;
    g = row_dot_fp8_b128(wf + size_t(m) * p.K, ws + size_t(m >> 7) * kb, xp, p.K, int(simd_lane));
    u = row_dot_fp8_b128(wf + size_t(p.moe_ffn + m) * p.K, ws + size_t((p.moe_ffn + m) >> 7) * kb, xp, p.K,
                         int(simd_lane));
  }
  if (simd_lane == 0) act[size_t(tk) * p.moe_ffn + m] = f32_to_bf16(silu_f(g) * u);
}

// 16-lane sub-SIMD NVFP4 gate_up + SiLU for M=1 decode (16 rows/TG, 2 rows/SIMD, 5 KB SRAM, zero cross-SIMD barriers).
// Grid: (ceil(moe_ffn / 16), tokens * top_k), TG: 256 (8 SIMDs x 2 sub-groups of 16 lanes).
kernel void moe_gate_up_sub16_k(device const uint16_t* x [[buffer(0)]],
                                device const uint8_t* w_data [[buffer(1)]],
                                device const uint8_t* w_scales [[buffer(2)]],
                                device const float* w_gscales [[buffer(3)]],
                                device const int32_t* topk_ids [[buffer(4)]],
                                device uint16_t* act [[buffer(5)]],
                                constant MoeGuP& p [[buffer(6)]],
                                uint2 bid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint simd_lane [[thread_index_in_simdgroup]],
                                uint simd_id [[simdgroup_index_in_threadgroup]]) {
  threadgroup half s_x[2048];
  threadgroup half2 lut_s[256];
  const int tk = int(bid.y);
  if (tk >= p.tokens * p.top_k) return;
  const int t = tk / p.top_k;
  lut_s[tid] = half2(half(kE2M1[tid & 15u]), half(kE2M1[(tid >> 4) & 15u]));
  device const uint4* xp8 = reinterpret_cast<device const uint4*>(x + size_t(t) * p.ldx);
  threadgroup half4* sx4 = reinterpret_cast<threadgroup half4*>(s_x);
  const int K8 = p.K >> 3;
  for (int c = int(tid); c < K8; c += 256) {
    const uint4 xv = xp8[c];
    sx4[2 * c + 0] = bf16x4_to_h4(uint2(xv.x, xv.y));
    sx4[2 * c + 1] = bf16x4_to_h4(uint2(xv.z, xv.w));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int sub_id = int(simd_id) * 2 + int(simd_lane >> 4);
  const int sub_lane = int(simd_lane & 15u);
  const int m = int(bid.x) * 16 + sub_id;
  if (m >= p.moe_ffn) return;

  const int e = topk_ids[tk];
  const int N = 2 * p.moe_ffn;
  const int nb = p.K / 16;
  device const uint8_t* wc = w_data + size_t(e) * N * (p.K / 2);
  device const uint8_t* ws = w_scales + size_t(e) * N * nb;
  const float gs256 = w_gscales[e] * 256.0f;

  float acc_g = 0.0f, acc_u = 0.0f;
  if ((nb & 1) == 0) {
    const int nb2 = nb >> 1;
    device const uint4* wg4 = reinterpret_cast<device const uint4*>(wc + size_t(m) * (p.K / 2));
    device const uint4* wu4 = reinterpret_cast<device const uint4*>(wc + size_t(p.moe_ffn + m) * (p.K / 2));
    device const uint16_t* wsg2 = reinterpret_cast<device const uint16_t*>(ws + size_t(m) * nb);
    device const uint16_t* wsu2 = reinterpret_cast<device const uint16_t*>(ws + size_t(p.moe_ffn + m) * nb);
    for (int b2 = sub_lane; b2 < nb2; b2 += 16) {
      const uint4 pg = wg4[b2];
      const uint4 pu = wu4[b2];
      const uint16_t spg = wsg2[b2];
      const uint16_t spu = wsu2[b2];
      const float bsg0 = e4m3_raw_f(uint8_t(spg & 0xffu)) * gs256;
      const float bsg1 = e4m3_raw_f(uint8_t(spg >> 8)) * gs256;
      const float bsu0 = e4m3_raw_f(uint8_t(spu & 0xffu)) * gs256;
      const float bsu1 = e4m3_raw_f(uint8_t(spu >> 8)) * gs256;
      const int base = b2 * 8;
      const half4 h0 = sx4[base + 0], h1 = sx4[base + 1], h2 = sx4[base + 2], h3 = sx4[base + 3];
      const half4 h4 = sx4[base + 4], h5 = sx4[base + 5], h6 = sx4[base + 6], h7 = sx4[base + 7];
      const float sg0 = (float(dot(half4(lut_s[pg.x & 255u], lut_s[(pg.x >> 8) & 255u]), h0)) +
                         float(dot(half4(lut_s[(pg.x >> 16) & 255u], lut_s[(pg.x >> 24) & 255u]), h1))) +
                        (float(dot(half4(lut_s[pg.y & 255u], lut_s[(pg.y >> 8) & 255u]), h2)) +
                         float(dot(half4(lut_s[(pg.y >> 16) & 255u], lut_s[(pg.y >> 24) & 255u]), h3)));
      const float sg1 = (float(dot(half4(lut_s[pg.z & 255u], lut_s[(pg.z >> 8) & 255u]), h4)) +
                         float(dot(half4(lut_s[(pg.z >> 16) & 255u], lut_s[(pg.z >> 24) & 255u]), h5))) +
                        (float(dot(half4(lut_s[pg.w & 255u], lut_s[(pg.w >> 8) & 255u]), h6)) +
                         float(dot(half4(lut_s[(pg.w >> 16) & 255u], lut_s[(pg.w >> 24) & 255u]), h7)));
      const float su0 = (float(dot(half4(lut_s[pu.x & 255u], lut_s[(pu.x >> 8) & 255u]), h0)) +
                         float(dot(half4(lut_s[(pu.x >> 16) & 255u], lut_s[(pu.x >> 24) & 255u]), h1))) +
                        (float(dot(half4(lut_s[pu.y & 255u], lut_s[(pu.y >> 8) & 255u]), h2)) +
                         float(dot(half4(lut_s[(pu.y >> 16) & 255u], lut_s[(pu.y >> 24) & 255u]), h3)));
      const float su1 = (float(dot(half4(lut_s[pu.z & 255u], lut_s[(pu.z >> 8) & 255u]), h4)) +
                         float(dot(half4(lut_s[(pu.z >> 16) & 255u], lut_s[(pu.z >> 24) & 255u]), h5))) +
                        (float(dot(half4(lut_s[pu.w & 255u], lut_s[(pu.w >> 8) & 255u]), h6)) +
                         float(dot(half4(lut_s[(pu.w >> 16) & 255u], lut_s[(pu.w >> 24) & 255u]), h7)));
      acc_g = fma(bsg0, sg0, fma(bsg1, sg1, acc_g));
      acc_u = fma(bsu0, su0, fma(bsu1, su1, acc_u));
    }
  } else {
    device const uint2* wg2 = reinterpret_cast<device const uint2*>(wc + size_t(m) * (p.K / 2));
    device const uint2* wu2 = reinterpret_cast<device const uint2*>(wc + size_t(p.moe_ffn + m) * (p.K / 2));
    device const uint8_t* wsg = ws + size_t(m) * nb;
    device const uint8_t* wsu = ws + size_t(p.moe_ffn + m) * nb;
    for (int b = sub_lane; b < nb; b += 16) {
      const float bsg = e4m3_raw_f(wsg[b]) * gs256;
      const float bsu = e4m3_raw_f(wsu[b]) * gs256;
      const uint2 pg = wg2[b];
      const uint2 pu = wu2[b];
      const half4 h0 = sx4[b * 4 + 0];
      const half4 h1 = sx4[b * 4 + 1];
      const half4 h2 = sx4[b * 4 + 2];
      const half4 h3 = sx4[b * 4 + 3];
      const float sg = (float(dot(half4(lut_s[pg.x & 255u], lut_s[(pg.x >> 8) & 255u]), h0)) +
                        float(dot(half4(lut_s[(pg.x >> 16) & 255u], lut_s[(pg.x >> 24) & 255u]), h1))) +
                       (float(dot(half4(lut_s[pg.y & 255u], lut_s[(pg.y >> 8) & 255u]), h2)) +
                        float(dot(half4(lut_s[(pg.y >> 16) & 255u], lut_s[(pg.y >> 24) & 255u]), h3)));
      const float su = (float(dot(half4(lut_s[pu.x & 255u], lut_s[(pu.x >> 8) & 255u]), h0)) +
                        float(dot(half4(lut_s[(pu.x >> 16) & 255u], lut_s[(pu.x >> 24) & 255u]), h1))) +
                       (float(dot(half4(lut_s[pu.y & 255u], lut_s[(pu.y >> 8) & 255u]), h2)) +
                        float(dot(half4(lut_s[(pu.y >> 16) & 255u], lut_s[(pu.y >> 24) & 255u]), h3)));
      acc_g = fma(bsg, sg, acc_g);
      acc_u = fma(bsu, su, acc_u);
    }
  }
  acc_g += simd_shuffle_xor(acc_g, 8);
  acc_g += simd_shuffle_xor(acc_g, 4);
  acc_g += simd_shuffle_xor(acc_g, 2);
  acc_g += simd_shuffle_xor(acc_g, 1);
  acc_u += simd_shuffle_xor(acc_u, 8);
  acc_u += simd_shuffle_xor(acc_u, 4);
  acc_u += simd_shuffle_xor(acc_u, 2);
  acc_u += simd_shuffle_xor(acc_u, 1);
  if (sub_lane == 0) act[size_t(tk) * p.moe_ffn + m] = f32_to_bf16(silu_f(acc_g) * acc_u);
}

struct MoeDownP { int32_t format, width, moe_ffn, ld_shared, ld_sgate, ld_out, tokens, top_k, has_shared; };
kernel void moe_down_combine_k(device const uint16_t* act [[buffer(0)]],
                               device const uint8_t* w_data [[buffer(1)]],
                               device const uint8_t* w_scales [[buffer(2)]],
                               device const float* w_gscales [[buffer(3)]],
                               device const int32_t* topk_ids [[buffer(4)]],
                               device const float* topk_weights [[buffer(5)]],
                               device const uint16_t* shared_out [[buffer(6)]],
                               device const uint16_t* shared_gate [[buffer(7)]],
                               device uint16_t* out [[buffer(8)]],
                               constant MoeDownP& p [[buffer(9)]],
                               uint2 bid [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint simd_lane [[thread_index_in_simdgroup]],
                               uint simd_id [[simdgroup_index_in_threadgroup]]) {
  threadgroup half s_act[4096];
  threadgroup half2 lut_s[256];
  const int d = int(bid.x) * 8 + int(simd_id);
  const int t = int(bid.y);
  if (t >= p.tokens) return;
  float acc = 0.0f;
  if (p.format == 1 && p.top_k * p.moe_ffn <= 4096 && ((p.top_k * p.moe_ffn) & 7) == 0) {
    lut_s[tid] = half2(half(kE2M1[tid & 15u]), half(kE2M1[(tid >> 4) & 15u]));
    device const uint4* ap8 = reinterpret_cast<device const uint4*>(act + size_t(t) * p.top_k * p.moe_ffn);
    threadgroup half4* sa4 = reinterpret_cast<threadgroup half4*>(s_act);
    const int tot8 = (p.top_k * p.moe_ffn) >> 3;
    for (int c = int(tid); c < tot8; c += 256) {
      const uint4 av = ap8[c];
      sa4[2 * c + 0] = half4(half(as_type<float>(av.x << 16)), half(as_type<float>(av.x & 0xffff0000u)),
                             half(as_type<float>(av.y << 16)), half(as_type<float>(av.y & 0xffff0000u)));
      sa4[2 * c + 1] = half4(half(as_type<float>(av.z << 16)), half(as_type<float>(av.z & 0xffff0000u)),
                             half(as_type<float>(av.w << 16)), half(as_type<float>(av.w & 0xffff0000u)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d < p.width) {
      const int nb = p.moe_ffn / 16;
      const size_t rc = size_t(p.moe_ffn / 2);
      const size_t rs = size_t(nb);
      float lane_acc = 0.0f;
      if ((nb & 1) == 0 && nb >= 64) {
        const int nb2 = nb >> 1;
        for (int k = 0; k < p.top_k; ++k) {
          const int tk = t * p.top_k + k;
          const int e = topk_ids[tk];
          const float w_tok = topk_weights[tk] * w_gscales[e] * 256.0f;
          const size_t row_idx = size_t(e) * p.width + d;
          device const uint4* wc4 = reinterpret_cast<device const uint4*>(w_data + row_idx * rc);
          device const uint16_t* ws2 = reinterpret_cast<device const uint16_t*>(w_scales + row_idx * rs);
          threadgroup const half4* sak = sa4 + k * (p.moe_ffn >> 2);
          for (int b2 = int(simd_lane); b2 < nb2; b2 += 32) {
            const uint16_t sp = ws2[b2];
            const float bs0 = e4m3_raw_f(uint8_t(sp & 0xffu)) * w_tok;
            const float bs1 = e4m3_raw_f(uint8_t(sp >> 8)) * w_tok;
            const uint4 pk = wc4[b2];
            const int base = b2 * 8;
            const float s0 = (float(dot(half4(lut_s[pk.x & 255u], lut_s[(pk.x >> 8) & 255u]), sak[base + 0])) +
                              float(dot(half4(lut_s[(pk.x >> 16) & 255u], lut_s[(pk.x >> 24) & 255u]), sak[base + 1]))) +
                             (float(dot(half4(lut_s[pk.y & 255u], lut_s[(pk.y >> 8) & 255u]), sak[base + 2])) +
                              float(dot(half4(lut_s[(pk.y >> 16) & 255u], lut_s[(pk.y >> 24) & 255u]), sak[base + 3])));
            const float s1 = (float(dot(half4(lut_s[pk.z & 255u], lut_s[(pk.z >> 8) & 255u]), sak[base + 4])) +
                              float(dot(half4(lut_s[(pk.z >> 16) & 255u], lut_s[(pk.z >> 24) & 255u]), sak[base + 5]))) +
                             (float(dot(half4(lut_s[pk.w & 255u], lut_s[(pk.w >> 8) & 255u]), sak[base + 6])) +
                              float(dot(half4(lut_s[(pk.w >> 16) & 255u], lut_s[(pk.w >> 24) & 255u]), sak[base + 7])));
            lane_acc = fma(bs0, s0, fma(bs1, s1, lane_acc));
          }
        }
      } else {
        for (int k = 0; k < p.top_k; ++k) {
          const int tk = t * p.top_k + k;
          const int e = topk_ids[tk];
          const float w_tok = topk_weights[tk] * w_gscales[e] * 256.0f;
          const size_t row_idx = size_t(e) * p.width + d;
          device const uint2* wc2 = reinterpret_cast<device const uint2*>(w_data + row_idx * rc);
          device const uint8_t* ws = w_scales + row_idx * rs;
          threadgroup const half4* sak = sa4 + k * (p.moe_ffn >> 2);
          for (int b = int(simd_lane); b < nb; b += 32) {
            const float bs = e4m3_raw_f(ws[b]) * w_tok;
            const uint2 pk = wc2[b];
            const float s = (float(dot(half4(lut_s[pk.x & 255u], lut_s[(pk.x >> 8) & 255u]), sak[b * 4 + 0])) +
                             float(dot(half4(lut_s[(pk.x >> 16) & 255u], lut_s[(pk.x >> 24) & 255u]), sak[b * 4 + 1]))) +
                            (float(dot(half4(lut_s[pk.y & 255u], lut_s[(pk.y >> 8) & 255u]), sak[b * 4 + 2])) +
                             float(dot(half4(lut_s[(pk.y >> 16) & 255u], lut_s[(pk.y >> 24) & 255u]), sak[b * 4 + 3])));
            lane_acc = fma(bs, s, lane_acc);
          }
        }
      }
      acc = simd_sum(lane_acc);
    }
  } else {
    if (d >= p.width) return;
    for (int k = 0; k < p.top_k; ++k) {
      const int tk = t * p.top_k + k;
      const int e = topk_ids[tk];
      const float wt = topk_weights[tk];
      device const uint16_t* ap = act + size_t(tk) * p.moe_ffn;
      float val = 0.0f;
      if (p.format == 0) {
        device const uint16_t* wb = reinterpret_cast<device const uint16_t*>(w_data) + (size_t(e) * p.width + d) * p.moe_ffn;
        val = row_dot_bf16(wb, ap, p.moe_ffn, int(simd_lane));
      } else if (p.format == 1) {
        size_t row_idx = size_t(e) * p.width + d;
        val = row_dot_nvfp4(w_data + row_idx * (p.moe_ffn / 2), w_scales + row_idx * (p.moe_ffn / 16), w_gscales[e], ap,
                            p.moe_ffn, int(simd_lane));
      } else {
        int nb = (p.width + 127) / 128, kb = (p.moe_ffn + 127) / 128;
        device const uint8_t* wf = w_data + (size_t(e) * p.width + d) * p.moe_ffn;
        device const float* ws = reinterpret_cast<device const float*>(w_scales) + (size_t(e) * nb + (d >> 7)) * kb;
        val = row_dot_fp8_b128(wf, ws, ap, p.moe_ffn, int(simd_lane));
      }
      if (simd_lane == 0) acc = fma(wt, val, acc);
    }
  }
  if (d < p.width && simd_lane == 0) {
    if (p.has_shared) {
      float sg = sigmoid_f(bf16_to_f32(shared_gate[size_t(t) * p.ld_sgate]));
      acc = fma(sg, bf16_to_f32(shared_out[size_t(t) * p.ld_shared + d]), acc);
    }
    out[size_t(t) * p.ld_out + d] = f32_to_bf16(acc);
  }
}

// 8-lane sub-SIMD NVFP4 down_proj + combine for M=1 decode (32 rows/TG, 4 rows/SIMD, 4x fewer s_act loads).
// Grid: (ceil(width / 32), tokens), TG: 256 (8 SIMDs x 4 sub-groups of 8 lanes).
kernel void moe_down_combine_sub8_k(device const uint16_t* act [[buffer(0)]],
                                    device const uint8_t* w_data [[buffer(1)]],
                                    device const uint8_t* w_scales [[buffer(2)]],
                                    device const float* w_gscales [[buffer(3)]],
                                    device const int32_t* topk_ids [[buffer(4)]],
                                    device const float* topk_weights [[buffer(5)]],
                                    device const uint16_t* shared_out [[buffer(6)]],
                                    device const uint16_t* shared_gate [[buffer(7)]],
                                    device uint16_t* out [[buffer(8)]],
                                    constant MoeDownP& p [[buffer(9)]],
                                    uint2 bid [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint simd_lane [[thread_index_in_simdgroup]],
                                    uint simd_id [[simdgroup_index_in_threadgroup]]) {
  threadgroup half s_act[4096];
  threadgroup half2 lut_s[256];
  const int t = int(bid.y);
  if (t >= p.tokens) return;
  lut_s[tid] = half2(half(kE2M1[tid & 15u]), half(kE2M1[(tid >> 4) & 15u]));
  device const uint4* ap8 = reinterpret_cast<device const uint4*>(act + size_t(t) * p.top_k * p.moe_ffn);
  threadgroup half4* sa4 = reinterpret_cast<threadgroup half4*>(s_act);
  const int tot8 = (p.top_k * p.moe_ffn) >> 3;
  for (int c = int(tid); c < tot8; c += 256) {
    const uint4 av = ap8[c];
    sa4[2 * c + 0] = half4(half(as_type<float>(av.x << 16)), half(as_type<float>(av.x & 0xffff0000u)),
                           half(as_type<float>(av.y << 16)), half(as_type<float>(av.y & 0xffff0000u)));
    sa4[2 * c + 1] = half4(half(as_type<float>(av.z << 16)), half(as_type<float>(av.z & 0xffff0000u)),
                           half(as_type<float>(av.w << 16)), half(as_type<float>(av.w & 0xffff0000u)));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int sub_id = int(simd_id) * 4 + int(simd_lane >> 3);
  const int sub_lane = int(simd_lane & 7u);
  const int d = int(bid.x) * 32 + sub_id;
  if (d >= p.width) return;

  const int nb = p.moe_ffn / 16;
  const int nb2 = nb >> 1;
  const size_t rc = size_t(p.moe_ffn / 2);
  const size_t rs = size_t(nb);
  float lane_acc = 0.0f;
  for (int k = 0; k < p.top_k; ++k) {
    const int tk = t * p.top_k + k;
    const int e = topk_ids[tk];
    const float w_tok = topk_weights[tk] * w_gscales[e] * 256.0f;
    const size_t row_idx = size_t(e) * p.width + d;
    device const uint4* wc4 = reinterpret_cast<device const uint4*>(w_data + row_idx * rc);
    device const uint16_t* ws2 = reinterpret_cast<device const uint16_t*>(w_scales + row_idx * rs);
    threadgroup const half4* sak = sa4 + k * (p.moe_ffn >> 2);
    for (int b2 = sub_lane; b2 < nb2; b2 += 8) {
      const uint16_t sp = ws2[b2];
      const float bs0 = e4m3_raw_f(uint8_t(sp & 0xffu)) * w_tok;
      const float bs1 = e4m3_raw_f(uint8_t(sp >> 8)) * w_tok;
      const uint4 pk = wc4[b2];
      const int base = b2 * 8;
      const float s0 = (float(dot(half4(lut_s[pk.x & 255u], lut_s[(pk.x >> 8) & 255u]), sak[base + 0])) +
                        float(dot(half4(lut_s[(pk.x >> 16) & 255u], lut_s[(pk.x >> 24) & 255u]), sak[base + 1]))) +
                       (float(dot(half4(lut_s[pk.y & 255u], lut_s[(pk.y >> 8) & 255u]), sak[base + 2])) +
                        float(dot(half4(lut_s[(pk.y >> 16) & 255u], lut_s[(pk.y >> 24) & 255u]), sak[base + 3])));
      const float s1 = (float(dot(half4(lut_s[pk.z & 255u], lut_s[(pk.z >> 8) & 255u]), sak[base + 4])) +
                        float(dot(half4(lut_s[(pk.z >> 16) & 255u], lut_s[(pk.z >> 24) & 255u]), sak[base + 5]))) +
                       (float(dot(half4(lut_s[pk.w & 255u], lut_s[(pk.w >> 8) & 255u]), sak[base + 6])) +
                        float(dot(half4(lut_s[(pk.w >> 16) & 255u], lut_s[(pk.w >> 24) & 255u]), sak[base + 7])));
      lane_acc = fma(bs0, s0, fma(bs1, s1, lane_acc));
    }
  }
  lane_acc += simd_shuffle_xor(lane_acc, 4);
  lane_acc += simd_shuffle_xor(lane_acc, 2);
  lane_acc += simd_shuffle_xor(lane_acc, 1);
  if (sub_lane == 0) {
    float acc = lane_acc;
    if (p.has_shared) {
      float sg = sigmoid_f(bf16_to_f32(shared_gate[size_t(t) * p.ld_sgate]));
      acc = fma(sg, bf16_to_f32(shared_out[size_t(t) * p.ld_shared + d]), acc);
    }
    out[size_t(t) * p.ld_out + d] = f32_to_bf16(acc);
  }
}

struct NgramGatherP { int64_t total_rows; int32_t table_dtype, tokens, ngram_heads, head_dim, has_scales; };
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

struct GroupTokP { int32_t total_tk, num_experts; };
kernel void moe_group_tokens_k(device const int32_t* topk_ids [[buffer(0)]],
                               device int32_t* expert_offsets [[buffer(1)]],
                               device int32_t* expert_tks [[buffer(2)]],
                               constant GroupTokP& p [[buffer(3)]],
                               uint tid [[thread_index_in_threadgroup]]) {
  threadgroup atomic_int counts[512];
  threadgroup int32_t offsets[513];
  for (int e = int(tid); e < p.num_experts; e += 256) atomic_store_explicit(&counts[e], 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = int(tid); i < p.total_tk; i += 256) {
    const int e = topk_ids[i];
    if (e >= 0 && e < p.num_experts) atomic_fetch_add_explicit(&counts[e], 1, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    int sum = 0;
    for (int e = 0; e < p.num_experts; ++e) {
      offsets[e] = sum;
      expert_offsets[e] = sum;
      sum += atomic_load_explicit(&counts[e], memory_order_relaxed);
      atomic_store_explicit(&counts[e], offsets[e], memory_order_relaxed);
    }
    offsets[p.num_experts] = sum;
    expert_offsets[p.num_experts] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = int(tid); i < p.total_tk; i += 256) {
    const int e = topk_ids[i];
    if (e >= 0 && e < p.num_experts) {
      const int pos = atomic_fetch_add_explicit(&counts[e], 1, memory_order_relaxed);
      expert_tks[pos] = i;
    }
  }
}

// Fast 1-simdgroup (32-lane), zero-barrier, zero-TG-memory expert packer for total_tk <= 64.
kernel void moe_pack_smallb_sg_k(device const int32_t* topk_ids [[buffer(0)]],
                                 device int32_t* expert_offsets [[buffer(1)]],
                                 device int32_t* expert_tks [[buffer(2)]],
                                 constant GroupTokP& p [[buffer(3)]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  const int l = int(lane);
  int e0 = (l < p.total_tk) ? topk_ids[l] : -1;
  if (e0 < 0 || e0 >= p.num_experts) e0 = -1;
  int e1 = (l + 32 < p.total_tk) ? topk_ids[l + 32] : -1;
  if (e1 < 0 || e1 >= p.num_experts) e1 = -1;

  uint32_t rem0 = uint32_t(simd_vote::vote_t(simd_ballot(e0 >= 0)));
  uint32_t rem1 = uint32_t(simd_vote::vote_t(simd_ballot(e1 >= 0)));
  const uint32_t below_mask = (1u << lane) - 1u;

  int n_active = 0;
  int start = 0;
  while ((rem0 | rem1) != 0u) {
    int e_cur;
    if (rem0 != 0u) {
      const uint first_lane = ctz(rem0);
      e_cur = simd_shuffle(e0, uint16_t(first_lane));
    } else {
      const uint first_lane = ctz(rem1);
      e_cur = simd_shuffle(e1, uint16_t(first_lane));
    }
    const uint32_t m0 = uint32_t(simd_vote::vote_t(simd_ballot(e0 == e_cur))) & rem0;
    const uint32_t m1 = uint32_t(simd_vote::vote_t(simd_ballot(e1 == e_cur))) & rem1;
    const int cnt0 = int(popcount(m0));
    const int cnt1 = int(popcount(m1));
    const int cnt = cnt0 + cnt1;

    if ((m0 >> lane) & 1u) {
      const int r0 = int(popcount(m0 & below_mask));
      expert_tks[start + r0] = l;
    }
    if ((m1 >> lane) & 1u) {
      const int r1 = int(popcount(m1 & below_mask));
      expert_tks[start + cnt0 + r1] = l + 32;
    }
    if (lane == 0) {
      expert_offsets[1 + n_active] = (e_cur << 16) | (start << 8) | cnt;
    }
    rem0 &= ~m0;
    rem1 &= ~m1;
    start += cnt;
    ++n_active;
  }
  if (lane == 0) expert_offsets[0] = n_active;
}

// Compact single-TG expert packer for small-B verify (tokens in 2..16, total_tk < 256, total_tk <= num_experts):
// Writes expert_offsets[0] = n_active, expert_offsets[1 + idx] = (e << 16) | (start << 8) | count,
// and expert_tks[start .. start + count) = tk indices routed to expert e.
kernel void moe_pack_smallb_k(device const int32_t* topk_ids [[buffer(0)]],
                              device int32_t* expert_offsets [[buffer(1)]],
                              device int32_t* expert_tks [[buffer(2)]],
                              constant GroupTokP& p [[buffer(3)]],
                              uint tid [[thread_index_in_threadgroup]]) {
  threadgroup atomic_int counts[512];
  for (int e = int(tid); e < p.num_experts; e += 256) atomic_store_explicit(&counts[e], 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = int(tid); i < p.total_tk; i += 256) {
    const int e = topk_ids[i];
    if (e >= 0 && e < p.num_experts) atomic_fetch_add_explicit(&counts[e], 1, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    int sum = 0;
    int n_active = 0;
    for (int e = 0; e < p.num_experts; ++e) {
      const int cnt = atomic_load_explicit(&counts[e], memory_order_relaxed);
      atomic_store_explicit(&counts[e], sum, memory_order_relaxed);
      if (cnt > 0) {
        expert_offsets[1 + n_active] = (e << 16) | (sum << 8) | cnt;
        ++n_active;
      }
      sum += cnt;
    }
    expert_offsets[0] = n_active;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = int(tid); i < p.total_tk; i += 256) {
    const int e = topk_ids[i];
    if (e >= 0 && e < p.num_experts) {
      const int pos = atomic_fetch_add_explicit(&counts[e], 1, memory_order_relaxed);
      expert_tks[pos] = i;
    }
  }
}

// Small-B (B = 2..16) expert-grouped NVFP4 gate_up + SiLU:
// Loads each unique active expert's weights ONCE and multiplies against up to 4 tokens sharing that expert.
// Grid: (ceil(moe_ffn / 16), tokens * top_k), TG: 256 (8 SIMDs x 2 sub-groups of 16 lanes).
struct SmallbGuP { int32_t ldx, moe_ffn, K, top_k; };
kernel void moe_gate_up_smallb_k(device const uint16_t* x [[buffer(0)]],
                                 device const uint8_t* w_data [[buffer(1)]],
                                 device const uint8_t* w_scales [[buffer(2)]],
                                 device const float* w_gscales [[buffer(3)]],
                                 device const int32_t* expert_offsets [[buffer(4)]],
                                 device const int32_t* expert_tks [[buffer(5)]],
                                 device uint16_t* act [[buffer(6)]],
                                 constant SmallbGuP& p [[buffer(7)]],
                                 uint2 bid [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint simd_lane [[thread_index_in_simdgroup]],
                                 uint simd_id [[simdgroup_index_in_threadgroup]]) {
  const int n_active = expert_offsets[0];
  if (int(bid.y) >= n_active) return;

  const int32_t desc = expert_offsets[1 + int(bid.y)];
  const int e = (desc >> 16) & 0xffff;
  const int start = (desc >> 8) & 0xff;
  const int count = desc & 0xff;

  threadgroup half s_x[3][2048];
  threadgroup half2 lut_s[256];
  threadgroup int32_t s_tk[3];
  lut_s[tid] = half2(half(kE2M1[tid & 15u]), half(kE2M1[(tid >> 4) & 15u]));

  const int sub_id = int(simd_id) * 2 + int(simd_lane >> 4);
  const int sub_lane = int(simd_lane & 15u);
  const int m = int(bid.x) * 16 + sub_id;

  const int N = 2 * p.moe_ffn;
  const int nb = p.K >> 4;
  const int nb2 = nb >> 1;
  const int K8 = p.K >> 3;
  device const uint8_t* wc = w_data + size_t(e) * N * (p.K >> 1);
  device const uint8_t* ws = w_scales + size_t(e) * N * nb;
  const float gs256 = w_gscales[e] * 256.0f;
  const int mr = (m < p.moe_ffn) ? m : (p.moe_ffn - 1);
  device const uint4* wg4 = reinterpret_cast<device const uint4*>(wc + size_t(mr) * (p.K >> 1));
  device const uint4* wu4 = reinterpret_cast<device const uint4*>(wc + size_t(p.moe_ffn + mr) * (p.K >> 1));
  device const uint16_t* wsg2 = reinterpret_cast<device const uint16_t*>(ws + size_t(mr) * nb);
  device const uint16_t* wsu2 = reinterpret_cast<device const uint16_t*>(ws + size_t(p.moe_ffn + mr) * nb);

  for (int c0 = 0; c0 < count; c0 += 3) {
    const int nc = (count - c0 < 3) ? (count - c0) : 3;
    if (int(tid) < nc) s_tk[tid] = expert_tks[start + c0 + int(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int c = 0; c < nc; ++c) {
      const int tok = s_tk[c] / p.top_k;
      device const uint4* xp8 = reinterpret_cast<device const uint4*>(x + size_t(tok) * p.ldx);
      threadgroup half4* sx4 = reinterpret_cast<threadgroup half4*>(s_x[c]);
      for (int i = int(tid); i < K8; i += 256) {
        const uint4 xv = xp8[i];
        sx4[2 * i + 0] = bf16x4_to_h4(uint2(xv.x, xv.y));
        sx4[2 * i + 1] = bf16x4_to_h4(uint2(xv.z, xv.w));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (m < p.moe_ffn) {
      if (nc == 1) {
        threadgroup const half4* sx4 = reinterpret_cast<threadgroup const half4*>(s_x[0]);
        float acc_g = 0.0f, acc_u = 0.0f;
        for (int b2 = sub_lane; b2 < nb2; b2 += 16) {
          const uint4 pg = wg4[b2];
          const uint4 pu = wu4[b2];
          const uint16_t spg = wsg2[b2];
          const uint16_t spu = wsu2[b2];
          const float bsg0 = e4m3_raw_f(uint8_t(spg & 0xffu)) * gs256;
          const float bsg1 = e4m3_raw_f(uint8_t(spg >> 8)) * gs256;
          const float bsu0 = e4m3_raw_f(uint8_t(spu & 0xffu)) * gs256;
          const float bsu1 = e4m3_raw_f(uint8_t(spu >> 8)) * gs256;
          const int base = b2 * 8;
          const half4 h0 = sx4[base + 0], h1 = sx4[base + 1], h2 = sx4[base + 2], h3 = sx4[base + 3];
          const half4 h4 = sx4[base + 4], h5 = sx4[base + 5], h6 = sx4[base + 6], h7 = sx4[base + 7];
          const float sg0 = (float(dot(half4(lut_s[pg.x & 255u], lut_s[(pg.x >> 8) & 255u]), h0)) +
                             float(dot(half4(lut_s[(pg.x >> 16) & 255u], lut_s[(pg.x >> 24) & 255u]), h1))) +
                            (float(dot(half4(lut_s[pg.y & 255u], lut_s[(pg.y >> 8) & 255u]), h2)) +
                             float(dot(half4(lut_s[(pg.y >> 16) & 255u], lut_s[(pg.y >> 24) & 255u]), h3)));
          const float sg1 = (float(dot(half4(lut_s[pg.z & 255u], lut_s[(pg.z >> 8) & 255u]), h4)) +
                             float(dot(half4(lut_s[(pg.z >> 16) & 255u], lut_s[(pg.z >> 24) & 255u]), h5))) +
                            (float(dot(half4(lut_s[pg.w & 255u], lut_s[(pg.w >> 8) & 255u]), h6)) +
                             float(dot(half4(lut_s[(pg.w >> 16) & 255u], lut_s[(pg.w >> 24) & 255u]), h7)));
          const float su0 = (float(dot(half4(lut_s[pu.x & 255u], lut_s[(pu.x >> 8) & 255u]), h0)) +
                             float(dot(half4(lut_s[(pu.x >> 16) & 255u], lut_s[(pu.x >> 24) & 255u]), h1))) +
                            (float(dot(half4(lut_s[pu.y & 255u], lut_s[(pu.y >> 8) & 255u]), h2)) +
                             float(dot(half4(lut_s[(pu.y >> 16) & 255u], lut_s[(pu.y >> 24) & 255u]), h3)));
          const float su1 = (float(dot(half4(lut_s[pu.z & 255u], lut_s[(pu.z >> 8) & 255u]), h4)) +
                             float(dot(half4(lut_s[(pu.z >> 16) & 255u], lut_s[(pu.z >> 24) & 255u]), h5))) +
                            (float(dot(half4(lut_s[pu.w & 255u], lut_s[(pu.w >> 8) & 255u]), h6)) +
                             float(dot(half4(lut_s[(pu.w >> 16) & 255u], lut_s[(pu.w >> 24) & 255u]), h7)));
          acc_g = fma(bsg0, sg0, fma(bsg1, sg1, acc_g));
          acc_u = fma(bsu0, su0, fma(bsu1, su1, acc_u));
        }
        acc_g += simd_shuffle_xor(acc_g, 8);
        acc_g += simd_shuffle_xor(acc_g, 4);
        acc_g += simd_shuffle_xor(acc_g, 2);
        acc_g += simd_shuffle_xor(acc_g, 1);
        acc_u += simd_shuffle_xor(acc_u, 8);
        acc_u += simd_shuffle_xor(acc_u, 4);
        acc_u += simd_shuffle_xor(acc_u, 2);
        acc_u += simd_shuffle_xor(acc_u, 1);
        if (sub_lane == 0) act[size_t(s_tk[0]) * p.moe_ffn + m] = f32_to_bf16(silu_f(acc_g) * acc_u);
      } else {
        float acc_g[3] = {0.0f, 0.0f, 0.0f};
        float acc_u[3] = {0.0f, 0.0f, 0.0f};
        for (int b2 = sub_lane; b2 < nb2; b2 += 16) {
          const uint4 pg = wg4[b2];
          const uint4 pu = wu4[b2];
          const uint16_t spg = wsg2[b2];
          const uint16_t spu = wsu2[b2];
          const float bsg0 = e4m3_raw_f(uint8_t(spg & 0xffu)) * gs256;
          const float bsg1 = e4m3_raw_f(uint8_t(spg >> 8)) * gs256;
          const float bsu0 = e4m3_raw_f(uint8_t(spu & 0xffu)) * gs256;
          const float bsu1 = e4m3_raw_f(uint8_t(spu >> 8)) * gs256;
          const int base = b2 * 8;
          // Block 0 (16 elements): decode weights once, apply to all nc tokens.
          const half4 g0 = half4(lut_s[pg.x & 255u], lut_s[(pg.x >> 8) & 255u]);
          const half4 g1 = half4(lut_s[(pg.x >> 16) & 255u], lut_s[(pg.x >> 24) & 255u]);
          const half4 g2 = half4(lut_s[pg.y & 255u], lut_s[(pg.y >> 8) & 255u]);
          const half4 g3 = half4(lut_s[(pg.y >> 16) & 255u], lut_s[(pg.y >> 24) & 255u]);
          const half4 u0 = half4(lut_s[pu.x & 255u], lut_s[(pu.x >> 8) & 255u]);
          const half4 u1 = half4(lut_s[(pu.x >> 16) & 255u], lut_s[(pu.x >> 24) & 255u]);
          const half4 u2 = half4(lut_s[pu.y & 255u], lut_s[(pu.y >> 8) & 255u]);
          const half4 u3 = half4(lut_s[(pu.y >> 16) & 255u], lut_s[(pu.y >> 24) & 255u]);
          for (int c = 0; c < nc; ++c) {
            threadgroup const half4* sx4 = reinterpret_cast<threadgroup const half4*>(s_x[c]);
            const half4 h0 = sx4[base + 0], h1 = sx4[base + 1], h2 = sx4[base + 2], h3 = sx4[base + 3];
            const float sg0 = (float(dot(g0, h0)) + float(dot(g1, h1))) + (float(dot(g2, h2)) + float(dot(g3, h3)));
            const float su0 = (float(dot(u0, h0)) + float(dot(u1, h1))) + (float(dot(u2, h2)) + float(dot(u3, h3)));
            acc_g[c] = fma(bsg0, sg0, acc_g[c]);
            acc_u[c] = fma(bsu0, su0, acc_u[c]);
          }
          // Block 1 (16 elements): decode weights once, apply to all nc tokens.
          const half4 g4 = half4(lut_s[pg.z & 255u], lut_s[(pg.z >> 8) & 255u]);
          const half4 g5 = half4(lut_s[(pg.z >> 16) & 255u], lut_s[(pg.z >> 24) & 255u]);
          const half4 g6 = half4(lut_s[pg.w & 255u], lut_s[(pg.w >> 8) & 255u]);
          const half4 g7 = half4(lut_s[(pg.w >> 16) & 255u], lut_s[(pg.w >> 24) & 255u]);
          const half4 u4 = half4(lut_s[pu.z & 255u], lut_s[(pu.z >> 8) & 255u]);
          const half4 u5 = half4(lut_s[(pu.z >> 16) & 255u], lut_s[(pu.z >> 24) & 255u]);
          const half4 u6 = half4(lut_s[pu.w & 255u], lut_s[(pu.w >> 8) & 255u]);
          const half4 u7 = half4(lut_s[(pu.w >> 16) & 255u], lut_s[(pu.w >> 24) & 255u]);
          for (int c = 0; c < nc; ++c) {
            threadgroup const half4* sx4 = reinterpret_cast<threadgroup const half4*>(s_x[c]);
            const half4 h4 = sx4[base + 4], h5 = sx4[base + 5], h6 = sx4[base + 6], h7 = sx4[base + 7];
            const float sg1 = (float(dot(g4, h4)) + float(dot(g5, h5))) + (float(dot(g6, h6)) + float(dot(g7, h7)));
            const float su1 = (float(dot(u4, h4)) + float(dot(u5, h5))) + (float(dot(u6, h6)) + float(dot(u7, h7)));
            acc_g[c] = fma(bsg1, sg1, acc_g[c]);
            acc_u[c] = fma(bsu1, su1, acc_u[c]);
          }
        }
        for (int c = 0; c < nc; ++c) {
          float g = acc_g[c];
          float u = acc_u[c];
          g += simd_shuffle_xor(g, 8);
          g += simd_shuffle_xor(g, 4);
          g += simd_shuffle_xor(g, 2);
          g += simd_shuffle_xor(g, 1);
          u += simd_shuffle_xor(u, 8);
          u += simd_shuffle_xor(u, 4);
          u += simd_shuffle_xor(u, 2);
          u += simd_shuffle_xor(u, 1);
          if (sub_lane == 0) act[size_t(s_tk[c]) * p.moe_ffn + m] = f32_to_bf16(silu_f(g) * u);
        }
      }
    }
    if (c0 + 3 < count) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Small-B (B = 2..16) expert-grouped NVFP4 down_proj:
// Loads each unique active expert's down weights ONCE and multiplies against up to 4 tokens sharing that expert.
// Grid: (ceil(width / 32), tokens * top_k), TG: 256 (8 SIMDs x 4 sub-groups of 8 lanes).
struct SmallbDownP { int32_t width, moe_ffn, top_k; };
kernel void moe_down_smallb_k(device const uint16_t* act [[buffer(0)]],
                              device const uint8_t* w_data [[buffer(1)]],
                              device const uint8_t* w_scales [[buffer(2)]],
                              device const float* w_gscales [[buffer(3)]],
                              device const float* topk_weights [[buffer(4)]],
                              device const int32_t* expert_offsets [[buffer(5)]],
                              device const int32_t* expert_tks [[buffer(6)]],
                              device atomic_float* down_accum [[buffer(7)]],
                              constant SmallbDownP& p [[buffer(8)]],
                              uint2 bid [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint simd_lane [[thread_index_in_simdgroup]],
                              uint simd_id [[simdgroup_index_in_threadgroup]]) {
  const int n_active = expert_offsets[0];
  if (int(bid.y) >= n_active) return;

  const int32_t desc = expert_offsets[1 + int(bid.y)];
  const int e = (desc >> 16) & 0xffff;
  const int start = (desc >> 8) & 0xff;
  const int count = desc & 0xff;

  threadgroup half s_act[4][1024];
  threadgroup half2 lut_s[256];
  threadgroup int32_t s_tk[4];
  threadgroup int32_t s_tok[4];
  threadgroup float s_wt[4];
  lut_s[tid] = half2(half(kE2M1[tid & 15u]), half(kE2M1[(tid >> 4) & 15u]));

  const int sub_id = int(simd_id) * 4 + int(simd_lane >> 3);
  const int sub_lane = int(simd_lane & 7u);
  const int d = int(bid.x) * 32 + sub_id;

  const int nb = p.moe_ffn >> 4;
  const int nb2 = nb >> 1;
  const int M8 = p.moe_ffn >> 3;
  const float gs256 = w_gscales[e] * 256.0f;
  const int dr = (d < p.width) ? d : (p.width - 1);
  const size_t row_idx = size_t(e) * p.width + dr;
  device const uint4* wc4 = reinterpret_cast<device const uint4*>(w_data + row_idx * size_t(p.moe_ffn >> 1));
  device const uint16_t* ws2 = reinterpret_cast<device const uint16_t*>(w_scales + row_idx * size_t(nb));

  for (int c0 = 0; c0 < count; c0 += 4) {
    const int nc = (count - c0 < 4) ? (count - c0) : 4;
    if (int(tid) < nc) {
      const int tk = expert_tks[start + c0 + int(tid)];
      s_tk[tid] = tk;
      s_tok[tid] = tk / p.top_k;
      s_wt[tid] = topk_weights[tk] * gs256;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int c = 0; c < nc; ++c) {
      device const uint4* ap8 = reinterpret_cast<device const uint4*>(act + size_t(s_tk[c]) * p.moe_ffn);
      threadgroup half4* sa4 = reinterpret_cast<threadgroup half4*>(s_act[c]);
      for (int i = int(tid); i < M8; i += 256) {
        const uint4 av = ap8[i];
        sa4[2 * i + 0] = bf16x4_to_h4(uint2(av.x, av.y));
        sa4[2 * i + 1] = bf16x4_to_h4(uint2(av.z, av.w));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (d < p.width) {
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (int b2 = sub_lane; b2 < nb2; b2 += 8) {
        const uint4 pk = wc4[b2];
        const uint16_t sp = ws2[b2];
        const float bs0 = e4m3_raw_f(uint8_t(sp & 0xffu));
        const float bs1 = e4m3_raw_f(uint8_t(sp >> 8));
        const int base = b2 * 8;
        const half4 w0 = half4(lut_s[pk.x & 255u], lut_s[(pk.x >> 8) & 255u]);
        const half4 w1 = half4(lut_s[(pk.x >> 16) & 255u], lut_s[(pk.x >> 24) & 255u]);
        const half4 w2 = half4(lut_s[pk.y & 255u], lut_s[(pk.y >> 8) & 255u]);
        const half4 w3 = half4(lut_s[(pk.y >> 16) & 255u], lut_s[(pk.y >> 24) & 255u]);
        for (int c = 0; c < nc; ++c) {
          threadgroup const half4* sa4 = reinterpret_cast<threadgroup const half4*>(s_act[c]);
          const float s0 = (float(dot(w0, sa4[base + 0])) + float(dot(w1, sa4[base + 1]))) +
                           (float(dot(w2, sa4[base + 2])) + float(dot(w3, sa4[base + 3])));
          acc[c] = fma(bs0, s0, acc[c]);
        }
        const half4 w4 = half4(lut_s[pk.z & 255u], lut_s[(pk.z >> 8) & 255u]);
        const half4 w5 = half4(lut_s[(pk.z >> 16) & 255u], lut_s[(pk.z >> 24) & 255u]);
        const half4 w6 = half4(lut_s[pk.w & 255u], lut_s[(pk.w >> 8) & 255u]);
        const half4 w7 = half4(lut_s[(pk.w >> 16) & 255u], lut_s[(pk.w >> 24) & 255u]);
        for (int c = 0; c < nc; ++c) {
          threadgroup const half4* sa4 = reinterpret_cast<threadgroup const half4*>(s_act[c]);
          const float s1 = (float(dot(w4, sa4[base + 4])) + float(dot(w5, sa4[base + 5]))) +
                           (float(dot(w6, sa4[base + 6])) + float(dot(w7, sa4[base + 7])));
          acc[c] = fma(bs1, s1, acc[c]);
        }
      }
      for (int c = 0; c < nc; ++c) {
        float v = acc[c];
        v += simd_shuffle_xor(v, 4);
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 1);
        if (sub_lane == 0) {
          atomic_fetch_add_explicit(&down_accum[size_t(s_tok[c]) * p.width + d], s_wt[c] * v, memory_order_relaxed);
        }
      }
    }
    if (c0 + 4 < count) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

struct ZeroF32P { int32_t count; };
kernel void moe_zero_f32_k(device float* dst [[buffer(0)]],
                           constant ZeroF32P& p [[buffer(1)]],
                           uint gid [[thread_position_in_grid]]) {
  if (int(gid) < p.count) dst[gid] = 0.0f;
}

// Simdgroup-matrix grouped NVFP4 gate_up + SiLU prefill (BM=32, BN=32, BK=32, 4 simdgroups = 128 threads).
// Uses 6 KB SRAM (high occupancy, 8 simdgroup matrices -> zero register spill), threadgroup tks_s[32],
// and grid.z = m_split to parallelize hot experts across cores.
struct GroupedGuP { int32_t ldx, moe_ffn, K, top_k, m_split; };
kernel void moe_gate_up_grouped_sg_k(device const uint16_t* x [[buffer(0)]],
                                     device const uint8_t* w_codes [[buffer(1)]],
                                     device const uint8_t* w_scales [[buffer(2)]],
                                     device const float* w_gscales [[buffer(3)]],
                                     device const int32_t* expert_offsets [[buffer(4)]],
                                     device const int32_t* expert_tks [[buffer(5)]],
                                     device uint16_t* act [[buffer(6)]],
                                     constant GroupedGuP& p [[buffer(7)]],
                                     uint3 bid [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
  const int e = int(bid.y);
  const int start = expert_offsets[e];
  const int end = expert_offsets[e + 1];
  const int b0 = start + int(bid.z) * 32;
  if (b0 >= end) return;

  threadgroup half2 lut_s[256];
  threadgroup int32_t tks_s[32];
  threadgroup union {
    struct {
      half xs[32][32];
      half wg[32][32];
      half wu[32][32];
    } ld;
    struct {
      float og[32][32];
      float ou[32][32];
    } out;
  } sm;
  lut_s[tid] = half2(half(kE2M1[tid & 15u]), half(kE2M1[(tid >> 4) & 15u]));
  lut_s[tid + 128u] = half2(half(kE2M1[(tid + 128u) & 15u]), half(kE2M1[((tid + 128u) >> 4) & 15u]));
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int n0 = int(bid.x) * 32;
  const int N = 2 * p.moe_ffn;
  const int n_blocks = p.K / 16;
  const float gs256 = w_gscales[e] * 256.0f;
  device const uint8_t* wc = w_codes + size_t(e) * N * (p.K / 2);
  device const uint8_t* ws = w_scales + size_t(e) * N * n_blocks;
  const int warp = int(tid >> 5);
  const int wm = warp >> 1;  // 0..1 (16 rows each -> 32)
  const int wn = warp & 1;   // 0..1 (16 cols each -> 32)

  const int xr = int(tid >> 2);
  const int xc = int(tid & 3) * 8;
  const int is_up = int(tid >> 6);
  const int bi = int(tid & 63);
  const int wr = bi >> 1;
  const int bk = bi & 1;
  const int row = n0 + wr;
  const bool valid_w = (row < p.moe_ffn);
  const int wrow = is_up ? (p.moe_ffn + row) : row;
  device const uint2* wc2 = valid_w ? reinterpret_cast<device const uint2*>(wc + size_t(wrow) * (p.K / 2)) : nullptr;
  device const uint8_t* wsr = valid_w ? (ws + size_t(wrow) * n_blocks) : nullptr;
  threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(is_up ? &sm.ld.wu[wr][bk * 16] : &sm.ld.wg[wr][bk * 16]);
  threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(&sm.ld.xs[xr][xc]);

  for (int base = b0; base < end; base += 32 * p.m_split) {
    const int ct = min(32, end - base);
    if (int(tid) < ct) tks_s[tid] = expert_tks[base + int(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool valid_x = (xr < ct);
    const int tok = valid_x ? (tks_s[xr] / p.top_k) : 0;
    device const uint16_t* xp = x + size_t(tok) * p.ldx + xc;

    simdgroup_float8x8 ag[2][2], au[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
      #pragma unroll
      for (int j = 0; j < 2; ++j) {
        ag[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        au[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      }

    for (int k0 = 0; k0 < p.K; k0 += 32) {
      if (valid_x) {
        const uint4 xv = *reinterpret_cast<device const uint4*>(xp + k0);
        xdst[0] = bf16x4_to_h4(uint2(xv.x, xv.y));
        xdst[1] = bf16x4_to_h4(uint2(xv.z, xv.w));
      } else {
        xdst[0] = half4(0.0h);
        xdst[1] = half4(0.0h);
      }
      if (valid_w) {
        const int blk = (k0 >> 4) + bk;
        const half sc = half(e4m3_raw_f(wsr[blk]) * gs256);
        const uint2 pk = wc2[blk];
        wdst[0] = half4(lut_s[pk.x & 255u], lut_s[(pk.x >> 8) & 255u]) * sc;
        wdst[1] = half4(lut_s[(pk.x >> 16) & 255u], lut_s[(pk.x >> 24) & 255u]) * sc;
        wdst[2] = half4(lut_s[pk.y & 255u], lut_s[(pk.y >> 8) & 255u]) * sc;
        wdst[3] = half4(lut_s[(pk.y >> 16) & 255u], lut_s[(pk.y >> 24) & 255u]) * sc;
      } else {
        wdst[0] = half4(0.0h); wdst[1] = half4(0.0h); wdst[2] = half4(0.0h); wdst[3] = half4(0.0h);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (wm == 0 || ct > 16) {
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
          simdgroup_half8x8 a0, a1;
          simdgroup_load(a0, &sm.ld.xs[wm * 16 + 0][kk], 32);
          simdgroup_load(a1, &sm.ld.xs[wm * 16 + 8][kk], 32);
          #pragma unroll
          for (int j = 0; j < 2; ++j) {
            simdgroup_half8x8 bg, bu;
            simdgroup_load(bg, &sm.ld.wg[wn * 16 + j * 8][kk], 32, ulong2(0, 0), true);
            simdgroup_load(bu, &sm.ld.wu[wn * 16 + j * 8][kk], 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(ag[0][j], a0, bg, ag[0][j]);
            simdgroup_multiply_accumulate(ag[1][j], a1, bg, ag[1][j]);
            simdgroup_multiply_accumulate(au[0][j], a0, bu, au[0][j]);
            simdgroup_multiply_accumulate(au[1][j], a1, bu, au[1][j]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j) {
        simdgroup_store(ag[i][j], &sm.out.og[wm * 16 + i * 8][wn * 16 + j * 8], 32);
        simdgroup_store(au[i][j], &sm.out.ou[wm * 16 + i * 8][wn * 16 + j * 8], 32);
      }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = int(tid); idx < ct * 32; idx += 128) {
      const int r = idx >> 5;
      const int c = idx & 31;
      const int m = n0 + c;
      if (m < p.moe_ffn) {
        act[size_t(tks_s[r]) * p.moe_ffn + m] = f32_to_bf16(silu_f(sm.out.og[r][c]) * sm.out.ou[r][c]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
// Simdgroup-matrix grouped NVFP4 down_proj prefill (BM=32, BN=64, BK=32, 4 simdgroups = 128 threads).
// All 128 threads participate in weight dequant (1 block/thread) with threadgroup tks_s[32] and grid.z = m_split.
struct GroupedDownP { int32_t width, moe_ffn, top_k, m_split; };
kernel void moe_down_grouped_sg_k(device const uint16_t* act [[buffer(0)]],
                                  device const uint8_t* w_codes [[buffer(1)]],
                                  device const uint8_t* w_scales [[buffer(2)]],
                                  device const float* w_gscales [[buffer(3)]],
                                  device const float* topk_weights [[buffer(4)]],
                                  device const int32_t* expert_offsets [[buffer(5)]],
                                  device const int32_t* expert_tks [[buffer(6)]],
                                  device atomic_float* down_accum [[buffer(7)]],
                                  constant GroupedDownP& p [[buffer(8)]],
                                  uint3 bid [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
  const int e = int(bid.y);
  const int start = expert_offsets[e];
  const int end = expert_offsets[e + 1];
  const int b0 = start + int(bid.z) * 32;
  if (b0 >= end) return;

  threadgroup half2 lut_s[256];
  threadgroup int32_t tks_s[32];
  threadgroup union {
    struct {
      half xs[32][32];
      half wd[64][32];
    } ld;
    float out_d[32][64];
  } sm;
  lut_s[tid] = half2(half(kE2M1[tid & 15u]), half(kE2M1[(tid >> 4) & 15u]));
  lut_s[tid + 128u] = half2(half(kE2M1[(tid + 128u) & 15u]), half(kE2M1[((tid + 128u) >> 4) & 15u]));
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int n0 = int(bid.x) * 64;
  const int n_blocks = p.moe_ffn / 16;
  const float gs256 = w_gscales[e] * 256.0f;
  device const uint8_t* wc = w_codes + size_t(e) * p.width * (p.moe_ffn / 2);
  device const uint8_t* ws = w_scales + size_t(e) * p.width * n_blocks;
  const int warp = int(tid >> 5);
  const int wm = warp >> 1;
  const int wn = warp & 1;

  const int xr = int(tid >> 2);
  const int xc = int(tid & 3) * 8;
  const int wr = int(tid >> 1);
  const int bk = int(tid & 1);
  const int row = n0 + wr;
  const bool valid_w = (row < p.width);
  device const uint2* wc2 = valid_w ? reinterpret_cast<device const uint2*>(wc + size_t(row) * (p.moe_ffn / 2)) : nullptr;
  device const uint8_t* wsr = valid_w ? (ws + size_t(row) * n_blocks) : nullptr;
  threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(&sm.ld.wd[wr][bk * 16]);
  threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(&sm.ld.xs[xr][xc]);

  for (int base = b0; base < end; base += 32 * p.m_split) {
    const int ct = min(32, end - base);
    if (int(tid) < ct) tks_s[tid] = expert_tks[base + int(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool valid_x = (xr < ct);
    device const uint16_t* ap = valid_x ? (act + size_t(tks_s[xr]) * p.moe_ffn + xc) : nullptr;

    simdgroup_float8x8 ad[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
      #pragma unroll
      for (int j = 0; j < 4; ++j) ad[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int k0 = 0; k0 < p.moe_ffn; k0 += 32) {
      if (valid_x) {
        const uint4 av = *reinterpret_cast<device const uint4*>(ap + k0);
        xdst[0] = bf16x4_to_h4(uint2(av.x, av.y));
        xdst[1] = bf16x4_to_h4(uint2(av.z, av.w));
      } else {
        xdst[0] = half4(0.0h);
        xdst[1] = half4(0.0h);
      }
      if (valid_w) {
        const int blk = (k0 >> 4) + bk;
        const half sc = half(e4m3_raw_f(wsr[blk]) * gs256);
        const uint2 pk = wc2[blk];
        wdst[0] = half4(lut_s[pk.x & 255u], lut_s[(pk.x >> 8) & 255u]) * sc;
        wdst[1] = half4(lut_s[(pk.x >> 16) & 255u], lut_s[(pk.x >> 24) & 255u]) * sc;
        wdst[2] = half4(lut_s[pk.y & 255u], lut_s[(pk.y >> 8) & 255u]) * sc;
        wdst[3] = half4(lut_s[(pk.y >> 16) & 255u], lut_s[(pk.y >> 24) & 255u]) * sc;
      } else {
        wdst[0] = half4(0.0h); wdst[1] = half4(0.0h); wdst[2] = half4(0.0h); wdst[3] = half4(0.0h);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (wm == 0 || ct > 16) {
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
          simdgroup_half8x8 a0, a1;
          simdgroup_load(a0, &sm.ld.xs[wm * 16 + 0][kk], 32);
          simdgroup_load(a1, &sm.ld.xs[wm * 16 + 8][kk], 32);
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            simdgroup_half8x8 b;
            simdgroup_load(b, &sm.ld.wd[wn * 32 + j * 8][kk], 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(ad[0][j], a0, b, ad[0][j]);
            simdgroup_multiply_accumulate(ad[1][j], a1, b, ad[1][j]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 4; ++j) simdgroup_store(ad[i][j], &sm.out_d[wm * 16 + i * 8][wn * 32 + j * 8], 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = int(tid); idx < ct * 64; idx += 128) {
      const int r = idx >> 6;
      const int c = idx & 63;
      const int d = n0 + c;
      if (d < p.width) {
        const int tk = tks_s[r];
        const int tok = tk / p.top_k;
        atomic_fetch_add_explicit(&down_accum[size_t(tok) * p.width + d], topk_weights[tk] * sm.out_d[r][c],
                                  memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
struct FinalizeSharedP { int32_t ld_shared, ld_sgate, ld_out, tokens, width, has_shared; };
kernel void moe_finalize_shared_k(device const float* down_accum [[buffer(0)]],
                                  device const uint16_t* shared_out [[buffer(1)]],
                                  device const uint16_t* shared_gate [[buffer(2)]],
                                  device uint16_t* out [[buffer(3)]],
                                  constant FinalizeSharedP& p [[buffer(4)]],
                                  uint2 gid [[thread_position_in_grid]]) {
  const int d = int(gid.x);
  const int t = int(gid.y);
  if (d >= p.width || t >= p.tokens) return;
  float acc = down_accum[size_t(t) * p.width + d];
  if (p.has_shared) {
    float sg = sigmoid_f(bf16_to_f32(shared_gate[size_t(t) * p.ld_sgate]));
    acc = fma(sg, bf16_to_f32(shared_out[size_t(t) * p.ld_shared + d]), acc);
  }
  out[size_t(t) * p.ld_out + d] = f32_to_bf16(acc);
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

// High-CTA BF16 router (+ stacked shared_expert_gate) GEMV: 1 TG of 128 threads per row, weight reused across tokens.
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
    const float f0 = as_type<float>(wv.x << 16);
    const float f1 = as_type<float>(wv.x & 0xffff0000u);
    const float f2 = as_type<float>(wv.y << 16);
    const float f3 = as_type<float>(wv.y & 0xffff0000u);
    const float f4 = as_type<float>(wv.z << 16);
    const float f5 = as_type<float>(wv.z & 0xffff0000u);
    const float f6 = as_type<float>(wv.w << 16);
    const float f7 = as_type<float>(wv.w & 0xffff0000u);
    for (int b = 0; b < T; ++b) {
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
  const float w = 2.0f * sigmoid_f(bf16_to_f32(inj[size_t(t) * p.ld_inj + c]) * inv_c);
  const size_t base = (size_t(t) * p.hc_count + c) * p.width;
  device uint16_t* hp = hyper + base;
  device const uint16_t* sp = sub_out + size_t(t) * p.ld_sub;
  device const uint16_t* gp = next_gain + size_t(c) * p.width;
  device uint16_t* op = hc_norm_out + base;
  if (p.width == 2048 && (p.ld_sub & 7) == 0) {
    const uint4 hv = reinterpret_cast<device const uint4*>(hp)[tid];
    const uint4 sv = reinterpret_cast<device const uint4*>(sp)[tid];
    const uint4 nv(
        pack_bf16x2(fma(w, as_type<float>(sv.x << 16), as_type<float>(hv.x << 16)),
                    fma(w, as_type<float>(sv.x & 0xffff0000u), as_type<float>(hv.x & 0xffff0000u))),
        pack_bf16x2(fma(w, as_type<float>(sv.y << 16), as_type<float>(hv.y << 16)),
                    fma(w, as_type<float>(sv.y & 0xffff0000u), as_type<float>(hv.y & 0xffff0000u))),
        pack_bf16x2(fma(w, as_type<float>(sv.z << 16), as_type<float>(hv.z << 16)),
                    fma(w, as_type<float>(sv.z & 0xffff0000u), as_type<float>(hv.z & 0xffff0000u))),
        pack_bf16x2(fma(w, as_type<float>(sv.w << 16), as_type<float>(hv.w << 16)),
                    fma(w, as_type<float>(sv.w & 0xffff0000u), as_type<float>(hv.w & 0xffff0000u))));
    reinterpret_cast<device uint4*>(hp)[tid] = nv;
    const float v0 = as_type<float>(nv.x << 16), v1 = as_type<float>(nv.x & 0xffff0000u);
    const float v2 = as_type<float>(nv.y << 16), v3 = as_type<float>(nv.y & 0xffff0000u);
    const float v4 = as_type<float>(nv.z << 16), v5 = as_type<float>(nv.z & 0xffff0000u);
    const float v6 = as_type<float>(nv.w << 16), v7 = as_type<float>(nv.w & 0xffff0000u);
    const float ss = fma(v0, v0, fma(v1, v1, fma(v2, v2, fma(v3, v3, fma(v4, v4, fma(v5, v5, fma(v6, v6, v7 * v7)))))));
    const float ws = simd_sum(ss);
    threadgroup float red[8];
    if (simd_lane == 0) red[simd_id] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = (red[0] + red[1]) + (red[2] + red[3]) + (red[4] + red[5]) + (red[6] + red[7]);
    const float inv = rsqrt(tot * (1.0f / 2048.0f) + p.eps);
    const uint4 gv = reinterpret_cast<device const uint4*>(gp)[tid];
    const float gb = p.gain_bias;
    const uint4 ov(
        pack_bf16x2(v0 * inv * (gb + as_type<float>(gv.x << 16)), v1 * inv * (gb + as_type<float>(gv.x & 0xffff0000u))),
        pack_bf16x2(v2 * inv * (gb + as_type<float>(gv.y << 16)), v3 * inv * (gb + as_type<float>(gv.y & 0xffff0000u))),
        pack_bf16x2(v4 * inv * (gb + as_type<float>(gv.z << 16)), v5 * inv * (gb + as_type<float>(gv.z & 0xffff0000u))),
        pack_bf16x2(v6 * inv * (gb + as_type<float>(gv.w << 16)), v7 * inv * (gb + as_type<float>(gv.w & 0xffff0000u))));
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
  threadgroup float red[8];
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
  if ((width & 7) == 0 && (ld_out & 7) == 0) {
    const uint32_t tg = (tokens <= 4) ? 32u : 256u;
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
  if (up_w.format != MatrixFormat::kFP8)
    return invalid_argument("qwen4_hc_silu_up_mix_fp8: expected FP8 matrix");
  if (hc_lowrank > 512) return unimplemented("qwen4_hc_silu_up_mix_fp8: hc_lowrank %d > 512", hc_lowrank);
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
  p.seg_num = std::min(up_w.num_segments, 4);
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
    d.kernel_name = (nb == 1) ? "hc_silu_up_mix_fp8_t1_k" : "hc_silu_up_mix_fp8_k";
    d.grid[0] = backend::div_up<uint32_t>(width, 8); d.tg[0] = 128;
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
    d.kernel_name = (nb == 1) ? "router_sgate_bf16_t1_k" : "router_sgate_bf16_k";
    d.grid[0] = static_cast<uint32_t>(n); d.tg[0] = 128;
    d.bufs = bufs; d.num_bufs = 3; d.bytes = bytes; d.num_bytes = 1;
    TS_RETURN_IF_ERROR(mtl::dispatch(s, d));
  }
  return Status::ok();
}

Status qwen4_moe_topk(backend::Stream& s, const uint16_t* router_logits, int ld_logits, int32_t* topk_ids,
                      float* topk_weights, int tokens, int num_experts, int top_k, bool norm_topk_prob) {
  if (tokens <= 0 || num_experts <= 0 || top_k <= 0) return Status::ok();
  if (num_experts > 512 || top_k > 16) return unimplemented("qwen4_moe_topk: limits exceeded");
  struct { int32_t ld_logits, tokens, num_experts, top_k, norm_topk_prob; } p{
      ld_logits, tokens, num_experts, top_k, norm_topk_prob ? 1 : 0};
  mtl::BufferArg bufs[3] = {{0, router_logits}, {1, topk_ids}, {2, topk_weights}};
  mtl::BytesArg bytes[1] = {{3, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib; d.msl_source = kQwen4Msl;
  if (num_experts <= 256) {
    d.kernel_name = "moe_topk_sg_k";
    d.grid[0] = tokens; d.tg[0] = 32;
  } else {
    d.kernel_name = "moe_topk_k";
    d.grid[0] = tokens; d.tg[0] = 256;
  }
  d.bufs = bufs; d.num_bufs = 3; d.bytes = bytes; d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status qwen4_moe_gate_up_silu(backend::Stream& s, const uint16_t* x, int ldx, const Qwen4ExpertsDesc& w,
                              const int32_t* topk_ids, uint16_t* act, int tokens, int top_k,
                              const Qwen4MoeScratch* scratch) {
  if (tokens <= 0 || top_k <= 0) return Status::ok();
  if (scratch) scratch->smallb_packed = false;
  const int moe_ffn = w.n / 2;
  if (w.format == Qwen4ExpertFormat::kNVFP4 && tokens > 16 && scratch && scratch->expert_offsets &&
      scratch->expert_tks && w.num_experts <= 512 && (w.k % 32) == 0 && (ldx & 7) == 0) {
    struct { int32_t total_tk, num_experts; } gp{tokens * top_k, w.num_experts};
    mtl::BufferArg gbufs[3] = {{0, topk_ids}, {1, scratch->expert_offsets}, {2, scratch->expert_tks}};
    mtl::BytesArg gbytes[1] = {{3, &gp, sizeof(gp)}};
    mtl::Dispatch gd;
    gd.library_name = kLib; gd.msl_source = kQwen4Msl; gd.kernel_name = "moe_group_tokens_k";
    gd.grid[0] = 1; gd.tg[0] = 256; gd.bufs = gbufs; gd.num_bufs = 3; gd.bytes = gbytes; gd.num_bytes = 1;
    TS_RETURN_IF_ERROR(mtl::dispatch(s, gd));

    const int m_split = (tokens >= 1024) ? 16 : ((tokens >= 256) ? 8 : 2);
    struct { int32_t ldx, moe_ffn, K, top_k, m_split; } p{ldx, moe_ffn, w.k, top_k, m_split};
    mtl::BufferArg bufs[7] = {
        {0, x}, {1, w.data}, {2, w.scales}, {3, w.global_scales},
        {4, scratch->expert_offsets}, {5, scratch->expert_tks}, {6, act},
    };
    mtl::BytesArg bytes[1] = {{7, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib; d.msl_source = kQwen4Msl;
    d.kernel_name = "moe_gate_up_grouped_sg_k";
    d.grid[0] = backend::div_up<uint32_t>(moe_ffn, 32); d.grid[1] = w.num_experts; d.grid[2] = m_split; d.tg[0] = 128;
    d.bufs = bufs; d.num_bufs = 7; d.bytes = bytes; d.num_bytes = 1;
    return mtl::dispatch(s, d);
  }
  if (w.format == Qwen4ExpertFormat::kNVFP4 && tokens >= 2 && tokens <= 16 && scratch && scratch->expert_offsets &&
      scratch->expert_tks && w.num_experts <= 512 && tokens * top_k < 256 && tokens * top_k <= w.num_experts &&
      w.k <= 2048 && (w.k & 31) == 0 && (ldx & 7) == 0) {
    struct { int32_t total_tk, num_experts; } gp{tokens * top_k, w.num_experts};
    mtl::BufferArg gbufs[3] = {{0, topk_ids}, {1, scratch->expert_offsets}, {2, scratch->expert_tks}};
    mtl::BytesArg gbytes[1] = {{3, &gp, sizeof(gp)}};
    mtl::Dispatch gd;
    gd.library_name = kLib; gd.msl_source = kQwen4Msl;
    if (tokens * top_k <= 64) {
      gd.kernel_name = "moe_pack_smallb_sg_k";
      gd.grid[0] = 1; gd.tg[0] = 32;
    } else {
      gd.kernel_name = "moe_pack_smallb_k";
      gd.grid[0] = 1; gd.tg[0] = 256;
    }
    gd.bufs = gbufs; gd.num_bufs = 3; gd.bytes = gbytes; gd.num_bytes = 1;
    TS_RETURN_IF_ERROR(mtl::dispatch(s, gd));
    scratch->smallb_packed = true;

    struct { int32_t ldx, moe_ffn, K, top_k; } p{ldx, moe_ffn, w.k, top_k};
    mtl::BufferArg bufs[7] = {
        {0, x}, {1, w.data}, {2, w.scales}, {3, w.global_scales},
        {4, scratch->expert_offsets}, {5, scratch->expert_tks}, {6, act},
    };
    mtl::BytesArg bytes[1] = {{7, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib; d.msl_source = kQwen4Msl;
    d.kernel_name = "moe_gate_up_smallb_k";
    d.grid[0] = backend::div_up<uint32_t>(moe_ffn, 16); d.grid[1] = tokens * top_k; d.tg[0] = 256;
    d.bufs = bufs; d.num_bufs = 7; d.bytes = bytes; d.num_bytes = 1;
    return mtl::dispatch(s, d);
  }
  struct { int32_t ldx, format, moe_ffn, K, tokens, top_k; } p{
      ldx, static_cast<int32_t>(w.format), moe_ffn, w.k, tokens, top_k};
  const void* dummy = w.data;
  mtl::BufferArg bufs[6] = {
      {0, x}, {1, w.data}, {2, w.scales ? w.scales : dummy},
      {3, w.global_scales ? static_cast<const void*>(w.global_scales) : dummy},
      {4, topk_ids}, {5, act},
  };
  mtl::BytesArg bytes[1] = {{6, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib; d.msl_source = kQwen4Msl;
  if (w.format == Qwen4ExpertFormat::kNVFP4 && w.k <= 2048 && (w.k % 16) == 0 && (ldx & 7) == 0) {
    d.kernel_name = "moe_gate_up_sub16_k";
    d.grid[0] = backend::div_up<uint32_t>(moe_ffn, 16); d.grid[1] = tokens * top_k; d.tg[0] = 256;
  } else {
    d.kernel_name = "moe_gate_up_k";
    d.grid[0] = backend::div_up<uint32_t>(moe_ffn, 8); d.grid[1] = tokens * top_k; d.tg[0] = 256;
  }
  d.bufs = bufs; d.num_bufs = 6; d.bytes = bytes; d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status qwen4_moe_down_combine(backend::Stream& s, const uint16_t* act, const Qwen4ExpertsDesc& w,
                              const int32_t* topk_ids, const float* topk_weights, const uint16_t* shared_out,
                              int ld_shared, const uint16_t* shared_gate_logit, int ld_sgate, uint16_t* out,
                              int ld_out, int tokens, int top_k, const Qwen4MoeScratch* scratch) {
  if (tokens <= 0 || top_k <= 0) return Status::ok();
  const bool has_shared = (shared_out != nullptr && shared_gate_logit != nullptr);
  if (w.format == Qwen4ExpertFormat::kNVFP4 && tokens > 16 && scratch && scratch->expert_offsets &&
      scratch->expert_tks && scratch->down_accum && w.num_experts <= 512 && (w.k % 32) == 0) {
    const int total_f = tokens * w.n;
    struct { int32_t count; } zp{total_f};
    mtl::BufferArg zbufs[1] = {{0, scratch->down_accum}};
    mtl::BytesArg zbytes[1] = {{1, &zp, sizeof(zp)}};
    mtl::Dispatch zd;
    zd.library_name = kLib; zd.msl_source = kQwen4Msl; zd.kernel_name = "moe_zero_f32_k";
    zd.grid[0] = backend::div_up<uint32_t>(total_f, 256); zd.tg[0] = 256;
    zd.bufs = zbufs; zd.num_bufs = 1; zd.bytes = zbytes; zd.num_bytes = 1;
    TS_RETURN_IF_ERROR(mtl::dispatch(s, zd));

    const int m_split = (tokens >= 1024) ? 16 : ((tokens >= 256) ? 8 : 2);
    struct { int32_t width, moe_ffn, top_k, m_split; } dp{w.n, w.k, top_k, m_split};
    mtl::BufferArg dbufs[8] = {
        {0, act}, {1, w.data}, {2, w.scales}, {3, w.global_scales},
        {4, topk_weights}, {5, scratch->expert_offsets}, {6, scratch->expert_tks}, {7, scratch->down_accum},
    };
    mtl::BytesArg dbytes[1] = {{8, &dp, sizeof(dp)}};
    mtl::Dispatch dd;
    dd.library_name = kLib; dd.msl_source = kQwen4Msl;
    dd.kernel_name = "moe_down_grouped_sg_k";
    dd.grid[0] = backend::div_up<uint32_t>(w.n, 64); dd.grid[1] = w.num_experts; dd.grid[2] = m_split; dd.tg[0] = 128;
    dd.bufs = dbufs; dd.num_bufs = 8; dd.bytes = dbytes; dd.num_bytes = 1;
    TS_RETURN_IF_ERROR(mtl::dispatch(s, dd));

    const void* dummy = w.data;
    struct { int32_t ld_shared, ld_sgate, ld_out, tokens, width, has_shared; } fp{
        ld_shared, ld_sgate, ld_out, tokens, w.n, has_shared ? 1 : 0};
    mtl::BufferArg fbufs[4] = {
        {0, scratch->down_accum},
        {1, shared_out ? static_cast<const void*>(shared_out) : dummy},
        {2, shared_gate_logit ? static_cast<const void*>(shared_gate_logit) : dummy},
        {3, out},
    };
    mtl::BytesArg fbytes[1] = {{4, &fp, sizeof(fp)}};
    mtl::Dispatch fd;
    fd.library_name = kLib; fd.msl_source = kQwen4Msl; fd.kernel_name = "moe_finalize_shared_k";
    fd.grid[0] = backend::div_up<uint32_t>(w.n, 256); fd.grid[1] = tokens; fd.tg[0] = 256;
    fd.bufs = fbufs; fd.num_bufs = 4; fd.bytes = fbytes; fd.num_bytes = 1;
    return mtl::dispatch(s, fd);
  }
  if (w.format == Qwen4ExpertFormat::kNVFP4 && tokens >= 5 && tokens <= 16 && scratch && scratch->smallb_packed &&
      scratch->expert_offsets && scratch->expert_tks && scratch->down_accum && w.num_experts <= 512 &&
      tokens * top_k < 256 && tokens * top_k <= w.num_experts && w.k <= 1024 && (w.k & 31) == 0) {
    const int total_f = tokens * w.n;
    struct { int32_t count; } zp{total_f};
    mtl::BufferArg zbufs[1] = {{0, scratch->down_accum}};
    mtl::BytesArg zbytes[1] = {{1, &zp, sizeof(zp)}};
    mtl::Dispatch zd;
    zd.library_name = kLib; zd.msl_source = kQwen4Msl; zd.kernel_name = "moe_zero_f32_k";
    zd.grid[0] = backend::div_up<uint32_t>(total_f, 256); zd.tg[0] = 256;
    zd.bufs = zbufs; zd.num_bufs = 1; zd.bytes = zbytes; zd.num_bytes = 1;
    TS_RETURN_IF_ERROR(mtl::dispatch(s, zd));

    struct { int32_t width, moe_ffn, top_k; } dp{w.n, w.k, top_k};
    mtl::BufferArg dbufs[8] = {
        {0, act}, {1, w.data}, {2, w.scales}, {3, w.global_scales},
        {4, topk_weights}, {5, scratch->expert_offsets}, {6, scratch->expert_tks}, {7, scratch->down_accum},
    };
    mtl::BytesArg dbytes[1] = {{8, &dp, sizeof(dp)}};
    mtl::Dispatch dd;
    dd.library_name = kLib; dd.msl_source = kQwen4Msl;
    dd.kernel_name = "moe_down_smallb_k";
    dd.grid[0] = backend::div_up<uint32_t>(w.n, 32); dd.grid[1] = tokens * top_k; dd.tg[0] = 256;
    dd.bufs = dbufs; dd.num_bufs = 8; dd.bytes = dbytes; dd.num_bytes = 1;
    TS_RETURN_IF_ERROR(mtl::dispatch(s, dd));

    const void* dummy = w.data;
    struct { int32_t ld_shared, ld_sgate, ld_out, tokens, width, has_shared; } fp{
        ld_shared, ld_sgate, ld_out, tokens, w.n, has_shared ? 1 : 0};
    mtl::BufferArg fbufs[4] = {
        {0, scratch->down_accum},
        {1, shared_out ? static_cast<const void*>(shared_out) : dummy},
        {2, shared_gate_logit ? static_cast<const void*>(shared_gate_logit) : dummy},
        {3, out},
    };
    mtl::BytesArg fbytes[1] = {{4, &fp, sizeof(fp)}};
    mtl::Dispatch fd;
    fd.library_name = kLib; fd.msl_source = kQwen4Msl; fd.kernel_name = "moe_finalize_shared_k";
    fd.grid[0] = backend::div_up<uint32_t>(w.n, 256); fd.grid[1] = tokens; fd.tg[0] = 256;
    fd.bufs = fbufs; fd.num_bufs = 4; fd.bytes = fbytes; fd.num_bytes = 1;
    return mtl::dispatch(s, fd);
  }
  struct { int32_t format, width, moe_ffn, ld_shared, ld_sgate, ld_out, tokens, top_k, has_shared; } p{
      static_cast<int32_t>(w.format), w.n, w.k, ld_shared, ld_sgate, ld_out, tokens, top_k, has_shared ? 1 : 0};
  const void* dummy = w.data;
  mtl::BufferArg bufs[9] = {
      {0, act}, {1, w.data}, {2, w.scales ? w.scales : dummy},
      {3, w.global_scales ? static_cast<const void*>(w.global_scales) : dummy},
      {4, topk_ids}, {5, topk_weights},
      {6, shared_out ? static_cast<const void*>(shared_out) : dummy},
      {7, shared_gate_logit ? static_cast<const void*>(shared_gate_logit) : dummy},
      {8, out},
  };
  mtl::BytesArg bytes[1] = {{9, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib; d.msl_source = kQwen4Msl;
  if (w.format == Qwen4ExpertFormat::kNVFP4 && top_k * w.k <= 4096 && (w.k % 32) == 0) {
    d.kernel_name = "moe_down_combine_sub8_k";
    d.grid[0] = backend::div_up<uint32_t>(w.n, 32); d.grid[1] = tokens; d.tg[0] = 256;
  } else {
    d.kernel_name = "moe_down_combine_k";
    d.grid[0] = backend::div_up<uint32_t>(w.n, 8); d.grid[1] = tokens; d.tg[0] = 256;
  }
  d.bufs = bufs; d.num_bufs = 9; d.bytes = bytes; d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status qwen4_ngram_gather(backend::Stream& s, const void* table_data, const float* table_scales, int table_dtype,
                          int64_t total_rows, const int64_t* row_ids, uint16_t* out, int tokens, int ngram_heads,
                          int head_dim) {
  if (tokens <= 0 || ngram_heads <= 0 || head_dim <= 0) return Status::ok();
  struct { int64_t total_rows; int32_t table_dtype, tokens, ngram_heads, head_dim, has_scales; } p{
      total_rows, table_dtype, tokens, ngram_heads, head_dim, table_scales ? 1 : 0};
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
