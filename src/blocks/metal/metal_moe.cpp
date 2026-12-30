// Apple Metal implementations of generic Sparse MoE kernels (blocks/moe_ops.h).
#include <algorithm>

#include "backend/metal/metal_backend.h"
#include "blocks/moe_ops.h"
#include "blocks/octane_ops.h"

namespace ts {
namespace blocks {
namespace {

namespace mtl = backend::metal;
constexpr const char* kLib = "moe_ops";

constexpr const char* kMoeMsl = R"msl(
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
constant float kNF4[16] = {
  -1.0f, -0.69619280f, -0.52507305f, -0.39491749f,
  -0.28444138f, -0.18477343f, -0.09105004f, 0.0f,
  0.07958030f, 0.16093020f, 0.24611230f, 0.33791524f,
  0.44070983f, 0.56261700f, 0.72295684f, 1.0f
};
inline float e2m1_f(uint32_t code) { return kE2M1[code & 15u]; }
inline float nf4_f(uint32_t code) { return kNF4[code & 15u]; }
inline float e4m3_raw_f(uint8_t b) {
  uint16_t h = uint16_t(((uint32_t(b) & 0x7fu) << 7) | ((uint32_t(b) & 0x80u) << 8));
  return float(as_type<half>(h));
}
inline float e4m3_f(uint8_t b) {
  return e4m3_raw_f(b) * 256.0f;
}
inline half4 bf16x4_to_h4(uint2 v) {
  return half4(as_type<float4>(uint4(v.x << 16, v.x & 0xffff0000u, v.y << 16, v.y & 0xffff0000u)));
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

// Qwen4 uses all eight entries in each lane. Select the maximum across lanes,
// then the smallest expert index at that probability to preserve tie order.
kernel void moe_topk_256_k(device const uint16_t* logits [[buffer(0)]],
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
    const float lv = (e < 256) ? bf16_to_f32(lp[e]) : -1e38f;
    v[i] = lv;
    mx = max(mx, lv);
  }
  const float gmax = simd_max(mx);
  float esum = 0.0f;
  for (int i = 0; i < 8; ++i) {
    const int e = int(lane) + i * 32;
    const float ev = (e < 256) ? exp(v[i] - gmax) : 0.0f;
    v[i] = ev;
    esum += ev;
  }
  const float inv = 1.0f / simd_sum(esum);
  for (int i = 0; i < 8; ++i) {
    const int e = int(lane) + i * 32;
    v[i] = (e < 256) ? (v[i] * inv) : -2.0f;
  }
  int32_t ids[8];
  float vals[8];
  float w_tot = 0.0f;
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    float bv = -2.0f;
    int32_t be = 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int e = int(lane) + i * 32;
      if (v[i] > bv || (v[i] == bv && e < be)) { bv = v[i]; be = e; }
    }
    const float gv = simd_max(bv);
    const int32_t ge = simd_min(bv == gv ? be : 256);
    #pragma unroll
    for (int i = 0; i < 8; ++i)
      if (int(lane) + i * 32 == ge) v[i] = -2.0f;
    if (lane == 0) { ids[k] = ge; vals[k] = gv; w_tot += gv; }
  }
  if (lane == 0) {
    const float norm = (p.norm_topk_prob && w_tot > 0.0f) ? (1.0f / w_tot) : 1.0f;
    for (int k = 0; k < 8; ++k) {
      topk_ids[size_t(t) * 8 + k] = ids[k];
      topk_weights[size_t(t) * 8 + k] = bf16_to_f32(f32_to_bf16(vals[k] * norm));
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

struct MoeTopkSigBiasP {
  int32_t tokens, num_experts, top_k, has_bias;
  float routed_scaling_factor;
};
// Fast 1-simdgroup (32-thread), zero-barrier, zero-SRAM top-k sigmoid+bias router for num_experts <= 256.
kernel void moe_topk_sigmoid_bias_sg_k(device const uint16_t* logits [[buffer(0)]],
                                       device const float* bias [[buffer(1)]],
                                       device int32_t* out_ids [[buffer(2)]],
                                       device float* out_weights [[buffer(3)]],
                                       constant MoeTopkSigBiasP& p [[buffer(4)]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint bid [[threadgroup_position_in_grid]]) {
  const int t = int(bid);
  if (t >= p.tokens) return;
  device const uint16_t* lp = logits + size_t(t) * p.num_experts;
  float sc[8];
  float sel[8];
  for (int i = 0; i < 8; ++i) {
    const int e = int(lane) + i * 32;
    if (e < p.num_experts) {
      const float s = sigmoid_f(bf16_to_f32(lp[e]));
      sc[i] = s;
      sel[i] = s + (p.has_bias ? bias[e] : 0.0f);
    } else {
      sc[i] = 0.0f;
      sel[i] = -1e38f;
    }
  }
  int32_t ids[16];
  float vals[16];
  float w_tot = 0.0f;
  for (int k = 0; k < p.top_k; ++k) {
    float bv = -1e38f;
    float bs = 0.0f;
    int32_t be = p.num_experts;
    int bi = -1;
    for (int i = 0; i < 8; ++i) {
      const int e = int(lane) + i * 32;
      if (sel[i] > bv || (sel[i] == bv && e < be)) { bv = sel[i]; bs = sc[i]; be = e; bi = i; }
    }
    float gv = bv;
    float gs = bs;
    int32_t ge = be;
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = simd_shuffle_xor(gv, uint16_t(off));
      const float os = simd_shuffle_xor(gs, uint16_t(off));
      const int32_t oe = simd_shuffle_xor(ge, uint16_t(off));
      if (ov > gv || (ov == gv && oe < ge)) { gv = ov; gs = os; ge = oe; }
    }
    if (ge == be && bi >= 0) sel[bi] = -1e38f;
    if (lane == 0) { ids[k] = ge; vals[k] = gs; w_tot += gs; }
  }
  if (lane == 0) {
    const float scale = (w_tot > 0.0f) ? (p.routed_scaling_factor / w_tot) : 0.0f;
    for (int k = 0; k < p.top_k; ++k) {
      out_ids[size_t(t) * p.top_k + k] = ids[k];
      out_weights[size_t(t) * p.top_k + k] = vals[k] * scale;
    }
  }
}

// General 256-thread top-k sigmoid+bias router for num_experts <= 512.
kernel void moe_topk_sigmoid_bias_k(device const uint16_t* logits [[buffer(0)]],
                                    device const float* bias [[buffer(1)]],
                                    device int32_t* out_ids [[buffer(2)]],
                                    device float* out_weights [[buffer(3)]],
                                    constant MoeTopkSigBiasP& p [[buffer(4)]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint bid [[threadgroup_position_in_grid]],
                                    uint simd_lane [[thread_index_in_simdgroup]],
                                    uint simd_id [[simdgroup_index_in_threadgroup]]) {
  const int t = int(bid);
  if (t >= p.tokens) return;
  threadgroup float scores[512];
  threadgroup float sel[512];
  threadgroup float red_v[8];
  threadgroup int32_t red_e[8];
  device const uint16_t* lp = logits + size_t(t) * p.num_experts;
  for (int e = int(tid); e < p.num_experts; e += 256) {
    const float s = sigmoid_f(bf16_to_f32(lp[e]));
    scores[e] = s;
    sel[e] = s + (p.has_bias ? bias[e] : 0.0f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int32_t ids[16];
  float vals[16];
  float w_tot = 0.0f;
  for (int k = 0; k < p.top_k; ++k) {
    float bv = -1e38f;
    int32_t be = p.num_experts;
    for (int e = int(tid); e < p.num_experts; e += 256) {
      const float v = sel[e];
      if (v > bv || (v == bv && e < be)) { bv = v; be = e; }
    }
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = simd_shuffle_xor(bv, uint16_t(off));
      const int32_t oe = simd_shuffle_xor(be, uint16_t(off));
      if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
    }
    if (simd_lane == 0) { red_v[simd_id] = bv; red_e[simd_id] = be; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      float gv = red_v[0];
      int32_t ge = red_e[0];
      for (int w = 1; w < 8; ++w) {
        if (red_v[w] > gv || (red_v[w] == gv && red_e[w] < ge)) { gv = red_v[w]; ge = red_e[w]; }
      }
      sel[ge] = -1e38f;
      ids[k] = ge;
      vals[k] = scores[ge];
      w_tot += scores[ge];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) {
    const float scale = (w_tot > 0.0f) ? (p.routed_scaling_factor / w_tot) : 0.0f;
    for (int k = 0; k < p.top_k; ++k) {
      out_ids[size_t(t) * p.top_k + k] = ids[k];
      out_weights[size_t(t) * p.top_k + k] = vals[k] * scale;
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

inline float row_dot_nf4_g64(device const uint8_t* wc, device const uint8_t* ws, float gs, device const uint16_t* x,
                             int K, int lane) {
  float acc = 0.0f;
  const int nb = K / 64;
  for (int b = lane; b < nb; b += 32) {
    float bs = e4m3_f(ws[b]) * gs;
    device const uint8_t* cp = wc + b * 32;
    device const uint16_t* xp = x + b * 64;
    float s = 0.0f;
    for (int j = 0; j < 32; ++j) {
      uint8_t byte = cp[j];
      s = fma(nf4_f(byte & 0xfu), bf16_to_f32(xp[2 * j]),
              fma(nf4_f((byte >> 4) & 0xfu), bf16_to_f32(xp[2 * j + 1]), s));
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
  } else if (p.format == 3) {
    device const uint8_t* wc = w_data + size_t(e) * N * (p.K / 2);
    device const uint8_t* ws = w_scales + size_t(e) * N * (p.K / 64);
    float gs = w_gscales[e];
    g = row_dot_nf4_g64(wc + size_t(m) * (p.K / 2), ws + size_t(m) * (p.K / 64), gs, xp, p.K, int(simd_lane));
    u = row_dot_nf4_g64(wc + size_t(p.moe_ffn + m) * (p.K / 2), ws + size_t(p.moe_ffn + m) * (p.K / 64), gs, xp, p.K,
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
template <bool Fixed>
kernel void moe_gate_up_sub16_impl(device const uint16_t* x [[buffer(0)]],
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
  const int K = Fixed ? 2048 : p.K;
  const int ffn = Fixed ? 512 : p.moe_ffn;
  const int tk = int(bid.y);
  if (!Fixed && tk >= p.tokens * p.top_k) return;
  const int t = Fixed ? 0 : tk / p.top_k;
  lut_s[tid] = half2(half(kE2M1[tid & 15u]), half(kE2M1[(tid >> 4) & 15u]));
  device const uint4* xp8 = reinterpret_cast<device const uint4*>(x + size_t(t) * p.ldx);
  threadgroup half4* sx4 = reinterpret_cast<threadgroup half4*>(s_x);
  const int K8 = K >> 3;
  for (int c = int(tid); c < K8; c += 256) {
    const uint4 xv = xp8[c];
    sx4[2 * c + 0] = bf16x4_to_h4(uint2(xv.x, xv.y));
    sx4[2 * c + 1] = bf16x4_to_h4(uint2(xv.z, xv.w));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int sub_id = int(simd_id) * 2 + int(simd_lane >> 4);
  const int sub_lane = int(simd_lane & 15u);
  const int m = int(bid.x) * 16 + sub_id;
  if (!Fixed && m >= ffn) return;

  const int e = topk_ids[tk];
  const int N = 2 * ffn;
  const int nb = K / 16;
  device const uint8_t* wc = w_data + size_t(e) * N * (K / 2);
  device const uint8_t* ws = w_scales + size_t(e) * N * nb;
  const float gs256 = w_gscales[e] * 256.0f;

  float acc_g = 0.0f, acc_u = 0.0f;
  if ((nb & 1) == 0) {
    const int nb2 = nb >> 1;
    device const uint4* wg4 = reinterpret_cast<device const uint4*>(wc + size_t(m) * (K / 2));
    device const uint4* wu4 = reinterpret_cast<device const uint4*>(wc + size_t(ffn + m) * (K / 2));
    device const uint16_t* wsg2 = reinterpret_cast<device const uint16_t*>(ws + size_t(m) * nb);
    device const uint16_t* wsu2 = reinterpret_cast<device const uint16_t*>(ws + size_t(ffn + m) * nb);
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
    device const uint2* wg2 = reinterpret_cast<device const uint2*>(wc + size_t(m) * (K / 2));
    device const uint2* wu2 = reinterpret_cast<device const uint2*>(wc + size_t(ffn + m) * (K / 2));
    device const uint8_t* wsg = ws + size_t(m) * nb;
    device const uint8_t* wsu = ws + size_t(ffn + m) * nb;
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
  if (sub_lane == 0) act[size_t(tk) * ffn + m] = f32_to_bf16(silu_f(acc_g) * acc_u);
}

template [[host_name("moe_gate_up_sub16_k")]]
kernel void moe_gate_up_sub16_impl<false>(
    device const uint16_t*, device const uint8_t*, device const uint8_t*, device const float*,
    device const int32_t*, device uint16_t*, constant MoeGuP&, uint2, uint, uint, uint);

template [[host_name("moe_gate_up_sub16_fixed_k")]]
kernel void moe_gate_up_sub16_impl<true>(
    device const uint16_t*, device const uint8_t*, device const uint8_t*, device const float*,
    device const int32_t*, device uint16_t*, constant MoeGuP&, uint2, uint, uint, uint);

// 16-lane sub-SIMD NF4_g64 gate_up + SiLU for M=1 decode (16 rows/TG, 2 rows/SIMD, 1 E4M3 scale per 64 weights).
// Grid: (ceil(moe_ffn / 16), tokens * top_k), TG: 256 (8 SIMDs x 2 sub-groups of 16 lanes).
kernel void moe_gate_up_sub16_nf4g64_k(device const uint16_t* x [[buffer(0)]],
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
  lut_s[tid] = half2(half(kNF4[tid & 15u]), half(kNF4[(tid >> 4) & 15u]));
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
  const int nb_sc = p.K >> 6;
  const int nb2 = p.K >> 5;
  device const uint8_t* wc = w_data + size_t(e) * N * (p.K >> 1);
  device const uint8_t* ws = w_scales + size_t(e) * N * nb_sc;
  const float gs256 = w_gscales[e] * 256.0f;

  device const uint4* wg4 = reinterpret_cast<device const uint4*>(wc + size_t(m) * (p.K >> 1));
  device const uint4* wu4 = reinterpret_cast<device const uint4*>(wc + size_t(p.moe_ffn + m) * (p.K >> 1));
  device const uint8_t* wsg = ws + size_t(m) * nb_sc;
  device const uint8_t* wsu = ws + size_t(p.moe_ffn + m) * nb_sc;
  float acc_g = 0.0f, acc_u = 0.0f;
  for (int b2 = sub_lane; b2 < nb2; b2 += 16) {
    const uint4 pg = wg4[b2];
    const uint4 pu = wu4[b2];
    const float bsg = e4m3_raw_f(wsg[b2 >> 1]) * gs256;
    const float bsu = e4m3_raw_f(wsu[b2 >> 1]) * gs256;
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
    acc_g = fma(bsg, sg0 + sg1, acc_g);
    acc_u = fma(bsu, su0 + su1, acc_u);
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
  threadgroup half s_act[8192];
  threadgroup half2 lut_s[256];
  const int d = int(bid.x) * 8 + int(simd_id);
  const int t = int(bid.y);
  if (t >= p.tokens) return;
  float acc = 0.0f;
  if (p.format == 1 && p.top_k * p.moe_ffn <= 8192 && ((p.top_k * p.moe_ffn) & 7) == 0) {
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
      } else if (p.format == 3) {
        size_t row_idx = size_t(e) * p.width + d;
        val = row_dot_nf4_g64(w_data + row_idx * (p.moe_ffn / 2), w_scales + row_idx * (p.moe_ffn / 64), w_gscales[e],
                              ap, p.moe_ffn, int(simd_lane));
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
    if (p.has_shared == 1) {
      float sg = sigmoid_f(bf16_to_f32(shared_gate[size_t(t) * p.ld_sgate]));
      acc = fma(sg, bf16_to_f32(shared_out[size_t(t) * p.ld_shared + d]), acc);
    } else if (p.has_shared == 2) {
      acc += bf16_to_f32(shared_out[size_t(t) * p.ld_shared + d]);
    }
    out[size_t(t) * p.ld_out + d] = f32_to_bf16(acc);
  }
}

// 8-lane sub-SIMD NVFP4 down_proj + combine for small batches (32 rows/TG, 4 rows/SIMD, 4x fewer s_act loads).
// Grid: (ceil(width / 32), tokens), TG: 256 (8 SIMDs x 4 sub-groups of 8 lanes).
template <bool Fixed>
kernel void moe_down_combine_sub8_impl(device const uint16_t* act [[buffer(0)]],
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
  const int width = Fixed ? 2048 : p.width;
  const int moe_ffn = Fixed ? 512 : p.moe_ffn;
  const int top_k = Fixed ? 8 : p.top_k;
  threadgroup half s_act[Fixed ? 4096 : 8192];
  threadgroup half2 lut_s[256];
  const int t = int(bid.y);
  if (!Fixed && t >= p.tokens) return;
  lut_s[tid] = half2(half(kE2M1[tid & 15u]), half(kE2M1[(tid >> 4) & 15u]));
  device const uint4* ap8 = reinterpret_cast<device const uint4*>(act + size_t(t) * top_k * moe_ffn);
  threadgroup half4* sa4 = reinterpret_cast<threadgroup half4*>(s_act);
  const int tot8 = (top_k * moe_ffn) >> 3;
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
  if (!Fixed && d >= width) return;

  const int nb = moe_ffn / 16;
  const int nb2 = nb >> 1;
  const size_t rc = size_t(moe_ffn / 2);
  const size_t rs = size_t(nb);
  float lane_acc = 0.0f;
  for (int k = 0; k < top_k; ++k) {
    const int tk = t * top_k + k;
    const int e = topk_ids[tk];
    const float w_tok = topk_weights[tk] * w_gscales[e] * 256.0f;
    const size_t row_idx = size_t(e) * width + d;
    device const uint4* wc4 = reinterpret_cast<device const uint4*>(w_data + row_idx * rc);
    device const uint16_t* ws2 = reinterpret_cast<device const uint16_t*>(w_scales + row_idx * rs);
    threadgroup const half4* sak = sa4 + k * (moe_ffn >> 2);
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
    if (p.has_shared == 1) {
      float sg = sigmoid_f(bf16_to_f32(shared_gate[size_t(t) * p.ld_sgate]));
      acc = fma(sg, bf16_to_f32(shared_out[size_t(t) * p.ld_shared + d]), acc);
    } else if (p.has_shared == 2) {
      acc += bf16_to_f32(shared_out[size_t(t) * p.ld_shared + d]);
    }
    out[size_t(t) * p.ld_out + d] = f32_to_bf16(acc);
  }
}

template [[host_name("moe_down_combine_sub8_k")]]
kernel void moe_down_combine_sub8_impl<false>(
    device const uint16_t*, device const uint8_t*, device const uint8_t*, device const float*,
    device const int32_t*, device const float*, device const uint16_t*, device const uint16_t*,
    device uint16_t*, constant MoeDownP&, uint2, uint, uint, uint);

template [[host_name("moe_down_combine_t3_fixed_k")]]
kernel void moe_down_combine_sub8_impl<true>(
    device const uint16_t*, device const uint8_t*, device const uint8_t*, device const float*,
    device const int32_t*, device const float*, device const uint16_t*, device const uint16_t*,
    device uint16_t*, constant MoeDownP&, uint2, uint, uint, uint);

// High-occupancy 1-token NVFP4 down_proj + combine (8 rows/TG, 16 lanes/row, 1 KB SRAM, zero s_act).
// Grid: (width / 8, 1), TG: 128 (4 SIMDs x 2 sub-groups of 16 lanes).
template <bool Fixed>
kernel void moe_down_combine_t1_impl(device const uint16_t* act [[buffer(0)]],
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
  threadgroup half2 lut_s[256];
  lut_s[tid] = half2(half(kE2M1[tid & 15u]), half(kE2M1[(tid >> 4) & 15u]));
  lut_s[tid + 128u] = half2(half(kE2M1[(tid + 128u) & 15u]), half(kE2M1[((tid + 128u) >> 4) & 15u]));
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int sub_id = int(simd_id) * 2 + int(simd_lane >> 4);
  const int sub_lane = int(simd_lane & 15u);
  const int d = int(bid.x) * 8 + sub_id;
  // Qwen4 decode has exactly one 32-weight pair per lane per expert.
  const int width = Fixed ? 2048 : p.width;
  const int ffn = Fixed ? 512 : p.moe_ffn;
  const int top_k = Fixed ? 8 : p.top_k;
  if (d >= width) return;

  const int nb = ffn / 16;
  const int nb2 = nb >> 1;
  const size_t rc = size_t(ffn / 2);
  const size_t rs = size_t(nb);
  float lane_acc = 0.0f;
  for (int k = 0; k < top_k; ++k) {
    const int e = topk_ids[k];
    const float w_tok = topk_weights[k] * w_gscales[e] * 256.0f;
    const size_t row_idx = size_t(e) * width + d;
    device const uint4* wc4 = reinterpret_cast<device const uint4*>(w_data + row_idx * rc);
    device const uint16_t* ws2 = reinterpret_cast<device const uint16_t*>(w_scales + row_idx * rs);
    device const uint4* ap8 = reinterpret_cast<device const uint4*>(act + size_t(k) * ffn);
    for (int b2 = sub_lane; b2 < nb2; b2 += 16) {
      const uint16_t sp = ws2[b2];
      const float bs0 = e4m3_raw_f(uint8_t(sp & 0xffu)) * w_tok;
      const float bs1 = e4m3_raw_f(uint8_t(sp >> 8)) * w_tok;
      const uint4 pk = wc4[b2];
      const uint4 a0 = ap8[b2 * 4 + 0];
      const uint4 a1 = ap8[b2 * 4 + 1];
      const uint4 a2 = ap8[b2 * 4 + 2];
      const uint4 a3 = ap8[b2 * 4 + 3];
      const half4 h0 = bf16x4_to_h4(uint2(a0.x, a0.y));
      const half4 h1 = bf16x4_to_h4(uint2(a0.z, a0.w));
      const half4 h2 = bf16x4_to_h4(uint2(a1.x, a1.y));
      const half4 h3 = bf16x4_to_h4(uint2(a1.z, a1.w));
      const half4 h4 = bf16x4_to_h4(uint2(a2.x, a2.y));
      const half4 h5 = bf16x4_to_h4(uint2(a2.z, a2.w));
      const half4 h6 = bf16x4_to_h4(uint2(a3.x, a3.y));
      const half4 h7 = bf16x4_to_h4(uint2(a3.z, a3.w));
      const float s0 = (float(dot(half4(lut_s[pk.x & 255u], lut_s[(pk.x >> 8) & 255u]), h0)) +
                        float(dot(half4(lut_s[(pk.x >> 16) & 255u], lut_s[(pk.x >> 24) & 255u]), h1))) +
                       (float(dot(half4(lut_s[pk.y & 255u], lut_s[(pk.y >> 8) & 255u]), h2)) +
                        float(dot(half4(lut_s[(pk.y >> 16) & 255u], lut_s[(pk.y >> 24) & 255u]), h3)));
      const float s1 = (float(dot(half4(lut_s[pk.z & 255u], lut_s[(pk.z >> 8) & 255u]), h4)) +
                        float(dot(half4(lut_s[(pk.z >> 16) & 255u], lut_s[(pk.z >> 24) & 255u]), h5))) +
                       (float(dot(half4(lut_s[pk.w & 255u], lut_s[(pk.w >> 8) & 255u]), h6)) +
                        float(dot(half4(lut_s[(pk.w >> 16) & 255u], lut_s[(pk.w >> 24) & 255u]), h7)));
      lane_acc = fma(bs0, s0, fma(bs1, s1, lane_acc));
    }
  }
  lane_acc += simd_shuffle_xor(lane_acc, 8);
  lane_acc += simd_shuffle_xor(lane_acc, 4);
  lane_acc += simd_shuffle_xor(lane_acc, 2);
  lane_acc += simd_shuffle_xor(lane_acc, 1);
  if (sub_lane == 0) {
    float acc = lane_acc;
    if (p.has_shared == 1) {
      float sg = sigmoid_f(bf16_to_f32(shared_gate[0]));
      acc = fma(sg, bf16_to_f32(shared_out[d]), acc);
    } else if (p.has_shared == 2) {
      acc += bf16_to_f32(shared_out[d]);
    }
    out[d] = f32_to_bf16(acc);
  }
}

template [[host_name("moe_down_combine_t1_fast_k")]]
kernel void moe_down_combine_t1_impl<false>(
    device const uint16_t*, device const uint8_t*, device const uint8_t*, device const float*,
    device const int32_t*, device const float*, device const uint16_t*, device const uint16_t*,
    device uint16_t*, constant MoeDownP&, uint2, uint, uint, uint);

template [[host_name("moe_down_combine_t1_fixed_k")]]
kernel void moe_down_combine_t1_impl<true>(
    device const uint16_t*, device const uint8_t*, device const uint8_t*, device const float*,
    device const int32_t*, device const float*, device const uint16_t*, device const uint16_t*,
    device uint16_t*, constant MoeDownP&, uint2, uint, uint, uint);

// 8-lane sub-SIMD NF4_g64 down_proj + combine (32 rows/TG, 4 rows/SIMD, 1 E4M3 scale per 64 weights).
kernel void moe_down_combine_sub8_nf4g64_k(device const uint16_t* act [[buffer(0)]],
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
  threadgroup half s_act[8192];
  threadgroup half2 lut_s[256];
  const int t = int(bid.y);
  if (t >= p.tokens) return;
  lut_s[tid] = half2(half(kNF4[tid & 15u]), half(kNF4[(tid >> 4) & 15u]));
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

  const int nb_sc = p.moe_ffn >> 6;
  const int nb2 = p.moe_ffn >> 5;
  const size_t rc = size_t(p.moe_ffn >> 1);
  const size_t rs = size_t(nb_sc);
  float lane_acc = 0.0f;
  for (int k = 0; k < p.top_k; ++k) {
    const int tk = t * p.top_k + k;
    const int e = topk_ids[tk];
    const float w_tok = topk_weights[tk] * w_gscales[e] * 256.0f;
    const size_t row_idx = size_t(e) * p.width + d;
    device const uint4* wc4 = reinterpret_cast<device const uint4*>(w_data + row_idx * rc);
    device const uint8_t* ws = w_scales + row_idx * rs;
    threadgroup const half4* sak = sa4 + k * (p.moe_ffn >> 2);
    for (int b2 = sub_lane; b2 < nb2; b2 += 8) {
      const float bs = e4m3_raw_f(ws[b2 >> 1]) * w_tok;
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
      lane_acc = fma(bs, s0 + s1, lane_acc);
    }
  }
  lane_acc += simd_shuffle_xor(lane_acc, 4);
  lane_acc += simd_shuffle_xor(lane_acc, 2);
  lane_acc += simd_shuffle_xor(lane_acc, 1);
  if (sub_lane == 0) {
    float acc = lane_acc;
    if (p.has_shared == 1) {
      float sg = sigmoid_f(bf16_to_f32(shared_gate[size_t(t) * p.ld_sgate]));
      acc = fma(sg, bf16_to_f32(shared_out[size_t(t) * p.ld_shared + d]), acc);
    } else if (p.has_shared == 2) {
      acc += bf16_to_f32(shared_out[size_t(t) * p.ld_shared + d]);
    }
    out[size_t(t) * p.ld_out + d] = f32_to_bf16(acc);
  }
}

// High-occupancy 1-token NF4_g64 down_proj + combine (8 rows/TG, 16 lanes/row, 1 KB SRAM, zero s_act).
kernel void moe_down_combine_t1_fast_nf4g64_k(device const uint16_t* act [[buffer(0)]],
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
  threadgroup half2 lut_s[256];
  lut_s[tid] = half2(half(kNF4[tid & 15u]), half(kNF4[(tid >> 4) & 15u]));
  lut_s[tid + 128u] = half2(half(kNF4[(tid + 128u) & 15u]), half(kNF4[((tid + 128u) >> 4) & 15u]));
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int sub_id = int(simd_id) * 2 + int(simd_lane >> 4);
  const int sub_lane = int(simd_lane & 15u);
  const int d = int(bid.x) * 8 + sub_id;
  if (d >= p.width) return;

  const int nb_sc = p.moe_ffn >> 6;
  const int nb2 = p.moe_ffn >> 5;
  const size_t rc = size_t(p.moe_ffn >> 1);
  const size_t rs = size_t(nb_sc);
  float lane_acc = 0.0f;
  for (int k = 0; k < p.top_k; ++k) {
    const int e = topk_ids[k];
    const float w_tok = topk_weights[k] * w_gscales[e] * 256.0f;
    const size_t row_idx = size_t(e) * p.width + d;
    device const uint4* wc4 = reinterpret_cast<device const uint4*>(w_data + row_idx * rc);
    device const uint8_t* ws = w_scales + row_idx * rs;
    device const uint4* ap8 = reinterpret_cast<device const uint4*>(act + size_t(k) * p.moe_ffn);
    for (int b2 = sub_lane; b2 < nb2; b2 += 16) {
      const float bs = e4m3_raw_f(ws[b2 >> 1]) * w_tok;
      const uint4 pk = wc4[b2];
      const uint4 a0 = ap8[b2 * 4 + 0];
      const uint4 a1 = ap8[b2 * 4 + 1];
      const uint4 a2 = ap8[b2 * 4 + 2];
      const uint4 a3 = ap8[b2 * 4 + 3];
      const half4 h0 = bf16x4_to_h4(uint2(a0.x, a0.y));
      const half4 h1 = bf16x4_to_h4(uint2(a0.z, a0.w));
      const half4 h2 = bf16x4_to_h4(uint2(a1.x, a1.y));
      const half4 h3 = bf16x4_to_h4(uint2(a1.z, a1.w));
      const half4 h4 = bf16x4_to_h4(uint2(a2.x, a2.y));
      const half4 h5 = bf16x4_to_h4(uint2(a2.z, a2.w));
      const half4 h6 = bf16x4_to_h4(uint2(a3.x, a3.y));
      const half4 h7 = bf16x4_to_h4(uint2(a3.z, a3.w));
      const float s0 = (float(dot(half4(lut_s[pk.x & 255u], lut_s[(pk.x >> 8) & 255u]), h0)) +
                        float(dot(half4(lut_s[(pk.x >> 16) & 255u], lut_s[(pk.x >> 24) & 255u]), h1))) +
                       (float(dot(half4(lut_s[pk.y & 255u], lut_s[(pk.y >> 8) & 255u]), h2)) +
                        float(dot(half4(lut_s[(pk.y >> 16) & 255u], lut_s[(pk.y >> 24) & 255u]), h3)));
      const float s1 = (float(dot(half4(lut_s[pk.z & 255u], lut_s[(pk.z >> 8) & 255u]), h4)) +
                        float(dot(half4(lut_s[(pk.z >> 16) & 255u], lut_s[(pk.z >> 24) & 255u]), h5))) +
                       (float(dot(half4(lut_s[pk.w & 255u], lut_s[(pk.w >> 8) & 255u]), h6)) +
                        float(dot(half4(lut_s[(pk.w >> 16) & 255u], lut_s[(pk.w >> 24) & 255u]), h7)));
      lane_acc = fma(bs, s0 + s1, lane_acc);
    }
  }
  lane_acc += simd_shuffle_xor(lane_acc, 8);
  lane_acc += simd_shuffle_xor(lane_acc, 4);
  lane_acc += simd_shuffle_xor(lane_acc, 2);
  lane_acc += simd_shuffle_xor(lane_acc, 1);
  if (sub_lane == 0) {
    float acc = lane_acc;
    if (p.has_shared == 1) {
      float sg = sigmoid_f(bf16_to_f32(shared_gate[0]));
      acc = fma(sg, bf16_to_f32(shared_out[d]), acc);
    } else if (p.has_shared == 2) {
      acc += bf16_to_f32(shared_out[d]);
    }
    out[d] = f32_to_bf16(acc);
  }
}


struct GroupTokP { int32_t total_tk, num_experts; };
struct GroupTokCompactP { int32_t total_tk, num_experts, has_active, max_active; };
kernel void moe_group_tokens_k(device const int32_t* topk_ids [[buffer(0)]],
                               device int32_t* expert_offsets [[buffer(1)]],
                               device int32_t* expert_tks [[buffer(2)]],
                               device int32_t* active_experts [[buffer(3)]],
                               constant GroupTokCompactP& p [[buffer(4)]],
                               uint tid [[thread_index_in_threadgroup]]) {
  threadgroup atomic_int counts[4096];
  for (int e = int(tid); e < p.num_experts; e += 256) atomic_store_explicit(&counts[e], 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = int(tid); i < p.total_tk; i += 256) {
    const int e = topk_ids[i];
    if (e >= 0 && e < p.num_experts) atomic_fetch_add_explicit(&counts[e], 1, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    int sum = 0;
    int num_active = 0;
    for (int e = 0; e < p.num_experts; ++e) {
      const int cnt = atomic_load_explicit(&counts[e], memory_order_relaxed);
      expert_offsets[e] = sum;
      atomic_store_explicit(&counts[e], sum, memory_order_relaxed);
      if (p.has_active != 0 && cnt > 0 && num_active < p.max_active) {
        active_experts[num_active++] = e;
      }
      sum += cnt;
    }
    expert_offsets[p.num_experts] = sum;
    if (p.has_active != 0) {
      for (int a = num_active; a < p.max_active; ++a) {
        active_experts[a] = -1;
      }
    }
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
  threadgroup atomic_int counts[4096];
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
// Loads each active expert's weights once per chunk of up to three routed slots.
// Grid: (ceil(moe_ffn / 16), tokens * top_k), TG: 256 (8 SIMDs x 2 sub-groups of 16 lanes).
struct SmallbGuP { int32_t ldx, moe_ffn, K, top_k; };
// Packed groups stage slot indices in threadgroup memory. The T3 leader
// enumerates its ballot in the same order, with private indices per thread.
template <bool Leader, typename SlotPtr>
inline void moe_gate_up_smallb_rows(device const uint16_t* x, device const uint8_t* w_data,
                                   device const uint8_t* w_scales, device const float* w_gscales,
                                   device const int32_t* expert_tks, device uint16_t* act,
                                   constant SmallbGuP& p, uint2 bid, uint tid, uint simd_lane, uint simd_id,
                                   int e, int start, int count, uint peers, SlotPtr s_tk,
                                   threadgroup half (*s_x)[2048], threadgroup half2* lut_s) {
  const int K = Leader ? 2048 : p.K;
  const int ffn = Leader ? 512 : p.moe_ffn;
  const int top_k = Leader ? 8 : p.top_k;
  lut_s[tid] = half2(half(kE2M1[tid & 15u]), half(kE2M1[(tid >> 4) & 15u]));

  const int sub_id = int(simd_id) * 2 + int(simd_lane >> 4);
  const int sub_lane = int(simd_lane & 15u);
  const int m = int(bid.x) * 16 + sub_id;

  const int N = 2 * ffn;
  const int nb = K >> 4;
  const int nb2 = nb >> 1;
  const int K8 = K >> 3;
  device const uint8_t* wc = w_data + size_t(e) * N * (K >> 1);
  device const uint8_t* ws = w_scales + size_t(e) * N * nb;
  const float gs256 = w_gscales[e] * 256.0f;
  const int mr = (m < ffn) ? m : (ffn - 1);
  device const uint4* wg4 = reinterpret_cast<device const uint4*>(wc + size_t(mr) * (K >> 1));
  device const uint4* wu4 = reinterpret_cast<device const uint4*>(wc + size_t(ffn + mr) * (K >> 1));
  device const uint16_t* wsg2 = reinterpret_cast<device const uint16_t*>(ws + size_t(mr) * nb);
  device const uint16_t* wsu2 = reinterpret_cast<device const uint16_t*>(ws + size_t(ffn + mr) * nb);

  for (int c0 = 0; c0 < count; c0 += 3) {
    const int nc = (count - c0 < 3) ? (count - c0) : 3;
    if (!Leader) {
      if (int(tid) < nc) s_tk[tid] = expert_tks[start + c0 + int(tid)];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int c = 0; c < nc; ++c) {
      if (Leader) {
        s_tk[c] = int(ctz(peers));
        peers &= peers - 1u;
      }
      const int tok = s_tk[c] / top_k;
      device const uint4* xp8 = reinterpret_cast<device const uint4*>(x + size_t(tok) * p.ldx);
      threadgroup half4* sx4 = reinterpret_cast<threadgroup half4*>(s_x[c]);
      for (int i = int(tid); i < K8; i += 256) {
        const uint4 xv = xp8[i];
        sx4[2 * i + 0] = bf16x4_to_h4(uint2(xv.x, xv.y));
        sx4[2 * i + 1] = bf16x4_to_h4(uint2(xv.z, xv.w));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (m < ffn) {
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
        if (sub_lane == 0) act[size_t(s_tk[0]) * ffn + m] = f32_to_bf16(silu_f(acc_g) * acc_u);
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
          if (sub_lane == 0) act[size_t(s_tk[c]) * ffn + m] = f32_to_bf16(silu_f(g) * u);
        }
      }
    }
    if (c0 + 3 < count) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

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
  moe_gate_up_smallb_rows<false>(x, w_data, w_scales, w_gscales, expert_tks, act, p, bid, tid, simd_lane,
                                 simd_id, e, start, count, 0u, s_tk, s_x, lut_s);
}

kernel void moe_gate_up_leader_k(device const uint16_t* x [[buffer(0)]],
                                 device const uint8_t* w_data [[buffer(1)]],
                                 device const uint8_t* w_scales [[buffer(2)]],
                                 device const float* w_gscales [[buffer(3)]],
                                 device const int32_t* topk_ids [[buffer(4)]],
                                 device uint16_t* act [[buffer(5)]],
                                 constant SmallbGuP& p [[buffer(6)]],
                                 uint2 bid [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint simd_lane [[thread_index_in_simdgroup]],
                                 uint simd_id [[simdgroup_index_in_threadgroup]]) {
  // All SIMDs see the same 24 slots. Only the first matching slot owns this expert.
  const int e = topk_ids[bid.y];
  if (e < 0 || e >= 256) return;
  const int other = simd_lane < 24 ? topk_ids[simd_lane] : -1;
  uint peers = uint(simd_vote::vote_t(simd_ballot(other == e)));
  if (ctz(peers) != bid.y) return;
  const int count = int(popcount(peers));

  threadgroup half s_x[3][2048];
  threadgroup half2 lut_s[256];
  int s_tk[3];
  moe_gate_up_smallb_rows<true>(x, w_data, w_scales, w_gscales, nullptr, act, p, bid, tid, simd_lane,
                                simd_id, e, 0, count, peers, s_tk, s_x, lut_s);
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

// Small-B (B = 2..16) expert-grouped NF4_g64 gate_up + SiLU.
kernel void moe_gate_up_smallb_nf4g64_k(device const uint16_t* x [[buffer(0)]],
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
  lut_s[tid] = half2(half(kNF4[tid & 15u]), half(kNF4[(tid >> 4) & 15u]));

  const int sub_id = int(simd_id) * 2 + int(simd_lane >> 4);
  const int sub_lane = int(simd_lane & 15u);
  const int m = int(bid.x) * 16 + sub_id;

  const int N = 2 * p.moe_ffn;
  const int nb_sc = p.K >> 6;
  const int nb2 = p.K >> 5;
  const int K8 = p.K >> 3;
  device const uint8_t* wc = w_data + size_t(e) * N * (p.K >> 1);
  device const uint8_t* ws = w_scales + size_t(e) * N * nb_sc;
  const float gs256 = w_gscales[e] * 256.0f;
  const int mr = (m < p.moe_ffn) ? m : (p.moe_ffn - 1);
  device const uint4* wg4 = reinterpret_cast<device const uint4*>(wc + size_t(mr) * (p.K >> 1));
  device const uint4* wu4 = reinterpret_cast<device const uint4*>(wc + size_t(p.moe_ffn + mr) * (p.K >> 1));
  device const uint8_t* wsg = ws + size_t(mr) * nb_sc;
  device const uint8_t* wsu = ws + size_t(p.moe_ffn + mr) * nb_sc;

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
          const float bsg = e4m3_raw_f(wsg[b2 >> 1]) * gs256;
          const float bsu = e4m3_raw_f(wsu[b2 >> 1]) * gs256;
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
          acc_g = fma(bsg, sg0 + sg1, acc_g);
          acc_u = fma(bsu, su0 + su1, acc_u);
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
          const float bsg = e4m3_raw_f(wsg[b2 >> 1]) * gs256;
          const float bsu = e4m3_raw_f(wsu[b2 >> 1]) * gs256;
          const int base = b2 * 8;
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
            acc_g[c] = fma(bsg, sg0, acc_g[c]);
            acc_u[c] = fma(bsu, su0, acc_u[c]);
          }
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
            acc_g[c] = fma(bsg, sg1, acc_g[c]);
            acc_u[c] = fma(bsu, su1, acc_u[c]);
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

// Small-B (B = 2..16) expert-grouped NF4_g64 down_proj.
kernel void moe_down_smallb_nf4g64_k(device const uint16_t* act [[buffer(0)]],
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
  lut_s[tid] = half2(half(kNF4[tid & 15u]), half(kNF4[(tid >> 4) & 15u]));

  const int sub_id = int(simd_id) * 4 + int(simd_lane >> 3);
  const int sub_lane = int(simd_lane & 7u);
  const int d = int(bid.x) * 32 + sub_id;

  const int nb_sc = p.moe_ffn >> 6;
  const int nb2 = p.moe_ffn >> 5;
  const int M8 = p.moe_ffn >> 3;
  const float gs256 = w_gscales[e] * 256.0f;
  const int dr = (d < p.width) ? d : (p.width - 1);
  const size_t row_idx = size_t(e) * p.width + dr;
  device const uint4* wc4 = reinterpret_cast<device const uint4*>(w_data + row_idx * size_t(p.moe_ffn >> 1));
  device const uint8_t* ws = w_scales + row_idx * size_t(nb_sc);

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
        const float bs = e4m3_raw_f(ws[b2 >> 1]);
        const int base = b2 * 8;
        const half4 w0 = half4(lut_s[pk.x & 255u], lut_s[(pk.x >> 8) & 255u]);
        const half4 w1 = half4(lut_s[(pk.x >> 16) & 255u], lut_s[(pk.x >> 24) & 255u]);
        const half4 w2 = half4(lut_s[pk.y & 255u], lut_s[(pk.y >> 8) & 255u]);
        const half4 w3 = half4(lut_s[(pk.y >> 16) & 255u], lut_s[(pk.y >> 24) & 255u]);
        for (int c = 0; c < nc; ++c) {
          threadgroup const half4* sa4 = reinterpret_cast<threadgroup const half4*>(s_act[c]);
          const float s0 = (float(dot(w0, sa4[base + 0])) + float(dot(w1, sa4[base + 1]))) +
                           (float(dot(w2, sa4[base + 2])) + float(dot(w3, sa4[base + 3])));
          acc[c] = fma(bs, s0, acc[c]);
        }
        const half4 w4 = half4(lut_s[pk.z & 255u], lut_s[(pk.z >> 8) & 255u]);
        const half4 w5 = half4(lut_s[(pk.z >> 16) & 255u], lut_s[(pk.z >> 24) & 255u]);
        const half4 w6 = half4(lut_s[pk.w & 255u], lut_s[(pk.w >> 8) & 255u]);
        const half4 w7 = half4(lut_s[(pk.w >> 16) & 255u], lut_s[(pk.w >> 24) & 255u]);
        for (int c = 0; c < nc; ++c) {
          threadgroup const half4* sa4 = reinterpret_cast<threadgroup const half4*>(s_act[c]);
          const float s1 = (float(dot(w4, sa4[base + 4])) + float(dot(w5, sa4[base + 5]))) +
                           (float(dot(w6, sa4[base + 6])) + float(dot(w7, sa4[base + 7])));
          acc[c] = fma(bs, s1, acc[c]);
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
struct GroupedGuP { int32_t ldx, moe_ffn, K, top_k, m_split, has_active, is_nf4; };
kernel void moe_gate_up_grouped_sg_k(device const uint16_t* x [[buffer(0)]],
                                     device const uint8_t* w_codes [[buffer(1)]],
                                     device const uint8_t* w_scales [[buffer(2)]],
                                     device const float* w_gscales [[buffer(3)]],
                                     device const int32_t* expert_offsets [[buffer(4)]],
                                     device const int32_t* expert_tks [[buffer(5)]],
                                     device uint16_t* act [[buffer(6)]],
                                     device const int32_t* active_experts [[buffer(7)]],
                                     constant GroupedGuP& p [[buffer(8)]],
                                     uint3 bid [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
  const int e = (p.has_active != 0) ? active_experts[bid.y] : int(bid.y);
  if (e < 0) return;
  const int start = expert_offsets[e];
  const int end = expert_offsets[e + 1];
  const int b0 = start + int(bid.z) * 32;
  if (b0 >= end) return;

  threadgroup half2 lut_s[256];
  threadgroup int32_t tks_s[32];
  threadgroup union {
    struct {
      half xs[32][40];
      half wg[32][40];
      half wu[32][40];
    } ld;
    struct {
      float og[32][32];
      float ou[32][32];
    } out;
  } sm;
  if (p.is_nf4 != 0) {
    lut_s[tid] = half2(half(kNF4[tid & 15u]), half(kNF4[(tid >> 4) & 15u]));
    lut_s[tid + 128u] = half2(half(kNF4[(tid + 128u) & 15u]), half(kNF4[((tid + 128u) >> 4) & 15u]));
  } else {
    lut_s[tid] = half2(half(kE2M1[tid & 15u]), half(kE2M1[(tid >> 4) & 15u]));
    lut_s[tid + 128u] = half2(half(kE2M1[(tid + 128u) & 15u]), half(kE2M1[((tid + 128u) >> 4) & 15u]));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int n0 = int(bid.x) * 32;
  const int N = 2 * p.moe_ffn;
  const int n_blocks = (p.is_nf4 != 0) ? (p.K >> 6) : (p.K >> 4);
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
        const int sc_blk = (p.is_nf4 != 0) ? (blk >> 2) : blk;
        const half sc = half(e4m3_raw_f(wsr[sc_blk]) * gs256);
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
          simdgroup_load(a0, &sm.ld.xs[wm * 16 + 0][kk], 40);
          simdgroup_load(a1, &sm.ld.xs[wm * 16 + 8][kk], 40);
          #pragma unroll
          for (int j = 0; j < 2; ++j) {
            simdgroup_half8x8 bg, bu;
            simdgroup_load(bg, &sm.ld.wg[wn * 16 + j * 8][kk], 40, ulong2(0, 0), true);
            simdgroup_load(bu, &sm.ld.wu[wn * 16 + j * 8][kk], 40, ulong2(0, 0), true);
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
struct GroupedDownP { int32_t width, moe_ffn, top_k, m_split, has_active, is_nf4; };
inline void grouped_down_add(device atomic_float* dst, int tk, int d, float v, constant GroupedDownP& p) {
  atomic_fetch_add_explicit(&dst[size_t(tk / p.top_k) * p.width + d], v, memory_order_relaxed);
}

// Each routed slot has one writer, independent of its position in the expert's packed list.
inline void grouped_down_add(device float* dst, int tk, int d, float v, constant GroupedDownP& p) {
  dst[size_t(tk) * p.width + d] = v;
}

template <typename Accum>
kernel void moe_down_grouped_impl(device const uint16_t* act [[buffer(0)]],
                                  device const uint8_t* w_codes [[buffer(1)]],
                                  device const uint8_t* w_scales [[buffer(2)]],
                                  device const float* w_gscales [[buffer(3)]],
                                  device const float* topk_weights [[buffer(4)]],
                                  device const int32_t* expert_offsets [[buffer(5)]],
                                  device const int32_t* expert_tks [[buffer(6)]],
                                  device Accum* down_accum [[buffer(7)]],
                                  device const int32_t* active_experts [[buffer(8)]],
                                  constant GroupedDownP& p [[buffer(9)]],
                                  uint3 bid [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
  const int e = (p.has_active != 0) ? active_experts[bid.y] : int(bid.y);
  if (e < 0) return;
  const int start = expert_offsets[e];
  const int end = expert_offsets[e + 1];
  const int b0 = start + int(bid.z) * 32;
  if (b0 >= end) return;

  threadgroup half2 lut_s[256];
  threadgroup int32_t tks_s[32];
  threadgroup union {
    struct {
      half xs[32][40];
      half wd[64][40];
    } ld;
    float out_d[32][64];
  } sm;
  if (p.is_nf4 != 0) {
    lut_s[tid] = half2(half(kNF4[tid & 15u]), half(kNF4[(tid >> 4) & 15u]));
    lut_s[tid + 128u] = half2(half(kNF4[(tid + 128u) & 15u]), half(kNF4[((tid + 128u) >> 4) & 15u]));
  } else {
    lut_s[tid] = half2(half(kE2M1[tid & 15u]), half(kE2M1[(tid >> 4) & 15u]));
    lut_s[tid + 128u] = half2(half(kE2M1[(tid + 128u) & 15u]), half(kE2M1[((tid + 128u) >> 4) & 15u]));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int n0 = int(bid.x) * 64;
  const int n_blocks = (p.is_nf4 != 0) ? (p.moe_ffn >> 6) : (p.moe_ffn >> 4);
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
        const int sc_blk = (p.is_nf4 != 0) ? (blk >> 2) : blk;
        const half sc = half(e4m3_raw_f(wsr[sc_blk]) * gs256);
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
          simdgroup_load(a0, &sm.ld.xs[wm * 16 + 0][kk], 40);
          simdgroup_load(a1, &sm.ld.xs[wm * 16 + 8][kk], 40);
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            simdgroup_half8x8 b;
            simdgroup_load(b, &sm.ld.wd[wn * 32 + j * 8][kk], 40, ulong2(0, 0), true);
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
        grouped_down_add(down_accum, tk, d, topk_weights[tk] * sm.out_d[r][c], p);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

template [[host_name("moe_down_grouped_sg_k")]]
kernel void moe_down_grouped_impl<atomic_float>(
    device const uint16_t*, device const uint8_t*, device const uint8_t*, device const float*, device const float*,
    device const int32_t*, device const int32_t*, device atomic_float*, device const int32_t*, constant GroupedDownP&, uint3, uint);

template [[host_name("moe_down_ordered_sg_k")]]
kernel void moe_down_grouped_impl<float>(
    device const uint16_t*, device const uint8_t*, device const uint8_t*, device const float*, device const float*,
    device const int32_t*, device const int32_t*, device float*, device const int32_t*, constant GroupedDownP&, uint3, uint);

struct FinalizeSharedP { int32_t ld_shared, ld_sgate, ld_out, tokens, width, has_shared; };
template <bool Ordered>
kernel void moe_finalize_shared_impl(device const float* down_accum [[buffer(0)]],
                                  device const uint16_t* shared_out [[buffer(1)]],
                                  device const uint16_t* shared_gate [[buffer(2)]],
                                  device uint16_t* out [[buffer(3)]],
                                  constant FinalizeSharedP& p [[buffer(4)]],
                                  uint2 gid [[thread_position_in_grid]]) {
  const int d = int(gid.x);
  const int t = int(gid.y);
  if (d >= p.width || t >= p.tokens) return;
  float acc = 0.0f;
  if (Ordered) {
    for (int k = 0; k < 8; ++k) acc += down_accum[(size_t(t) * 8 + k) * p.width + d];
  } else {
    acc = down_accum[size_t(t) * p.width + d];
  }
  if (p.has_shared == 1) {
    float sg = sigmoid_f(bf16_to_f32(shared_gate[size_t(t) * p.ld_sgate]));
    acc = fma(sg, bf16_to_f32(shared_out[size_t(t) * p.ld_shared + d]), acc);
  } else if (p.has_shared == 2) {
    acc += bf16_to_f32(shared_out[size_t(t) * p.ld_shared + d]);
  }
  out[size_t(t) * p.ld_out + d] = f32_to_bf16(acc);
}

template [[host_name("moe_finalize_shared_k")]]
kernel void moe_finalize_shared_impl<false>(device const float*, device const uint16_t*, device const uint16_t*,
                                           device uint16_t*, constant FinalizeSharedP&, uint2);
template [[host_name("moe_finalize_ordered_k")]]
kernel void moe_finalize_shared_impl<true>(device const float*, device const uint16_t*, device const uint16_t*,
                                          device uint16_t*, constant FinalizeSharedP&, uint2);

)msl";

}  // namespace

Status moe_topk(backend::Stream& s, const uint16_t* router_logits, int ld_logits, int32_t* topk_ids,
                      float* topk_weights, int tokens, int num_experts, int top_k, bool norm_topk_prob) {
  if (tokens <= 0 || num_experts <= 0 || top_k <= 0) return Status::ok();
  if (num_experts > 512 || top_k > 16) return unimplemented("moe_topk: limits exceeded");
  struct { int32_t ld_logits, tokens, num_experts, top_k, norm_topk_prob; } p{
      ld_logits, tokens, num_experts, top_k, norm_topk_prob ? 1 : 0};
  mtl::BufferArg bufs[3] = {{0, router_logits}, {1, topk_ids}, {2, topk_weights}};
  mtl::BytesArg bytes[1] = {{3, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib; d.msl_source = kMoeMsl;
  if (num_experts <= 256) {
    d.kernel_name = (tokens == 1 || tokens == 3) && num_experts == 256 && top_k == 8
                        ? "moe_topk_256_k" : "moe_topk_sg_k";
    d.grid[0] = tokens; d.tg[0] = 32;
  } else {
    d.kernel_name = "moe_topk_k";
    d.grid[0] = tokens; d.tg[0] = 256;
  }
  d.bufs = bufs; d.num_bufs = 3; d.bytes = bytes; d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status moe_topk_sigmoid_bias(backend::Stream& s, const uint16_t* logits, const float* bias, int tokens,
                                   int num_experts, int top_k, float routed_scaling_factor, int32_t* out_ids,
                                   float* out_weights) {
  if (tokens <= 0 || num_experts <= 0 || top_k <= 0) return Status::ok();
  if (num_experts > 512 || top_k > 16) return unimplemented("moe_topk_sigmoid_bias: limits exceeded");
  struct {
    int32_t tokens, num_experts, top_k, has_bias;
    float routed_scaling_factor;
  } p{tokens, num_experts, top_k, bias ? 1 : 0, routed_scaling_factor};
  const void* dummy = logits;
  mtl::BufferArg bufs[4] = {
      {0, logits},
      {1, bias ? static_cast<const void*>(bias) : dummy},
      {2, out_ids},
      {3, out_weights},
  };
  mtl::BytesArg bytes[1] = {{4, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib; d.msl_source = kMoeMsl;
  if (num_experts <= 256) {
    d.kernel_name = "moe_topk_sigmoid_bias_sg_k";
    d.grid[0] = tokens; d.tg[0] = 32;
  } else {
    d.kernel_name = "moe_topk_sigmoid_bias_k";
    d.grid[0] = tokens; d.tg[0] = 256;
  }
  d.bufs = bufs; d.num_bufs = 4; d.bytes = bytes; d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status moe_gate_up_silu(backend::Stream& s, const uint16_t* x, int ldx, const MoeExpertsDesc& w,
                              const int32_t* topk_ids, uint16_t* act, int tokens, int top_k,
                              const MoeScratch* scratch) {
  if (tokens <= 0 || top_k <= 0) return Status::ok();
  if (w.format == MoeExpertFormat::kOctane) {
    return octane_moe_gate_up_silu(s, x, ldx, w, topk_ids, act, tokens, top_k);
  }
  if (scratch) scratch->smallb_packed = false;
  const int moe_ffn = w.n / 2;
  const bool is_nvfp4 = (w.format == MoeExpertFormat::kNVFP4);
  const bool is_nf4 = (w.format == MoeExpertFormat::kNF4_G64);
  if ((is_nvfp4 || (is_nf4 && (w.k % 64) == 0)) && tokens > 16 && scratch && scratch->expert_offsets &&
      scratch->expert_tks && w.num_experts <= 4096 && (w.k % 32) == 0 && (ldx & 7) == 0) {
    const bool use_active =
        scratch->active_experts != nullptr && w.max_active_experts > 0 && w.max_active_experts < w.num_experts;
    const int grid_y = use_active ? std::min(w.max_active_experts, tokens * top_k) : w.num_experts;
    const void* active_buf = use_active ? static_cast<const void*>(scratch->active_experts)
                                        : static_cast<const void*>(scratch->expert_offsets);
    struct { int32_t total_tk, num_experts, has_active, max_active; } gp{
        tokens * top_k, w.num_experts, use_active ? 1 : 0, grid_y};
    mtl::BufferArg gbufs[4] = {
        {0, topk_ids}, {1, scratch->expert_offsets}, {2, scratch->expert_tks}, {3, active_buf},
    };
    mtl::BytesArg gbytes[1] = {{4, &gp, sizeof(gp)}};
    mtl::Dispatch gd;
    gd.library_name = kLib; gd.msl_source = kMoeMsl; gd.kernel_name = "moe_group_tokens_k";
    gd.grid[0] = 1; gd.tg[0] = 256; gd.bufs = gbufs; gd.num_bufs = 4; gd.bytes = gbytes; gd.num_bytes = 1;
    TS_RETURN_IF_ERROR(mtl::dispatch(s, gd));

    const int eff_experts = (w.max_active_experts > 0) ? std::min(w.num_experts, w.max_active_experts) : w.num_experts;
    const int m_split = std::clamp((tokens * top_k) / std::max(1, eff_experts * 32) + 1, 1, 8);
    struct { int32_t ldx, moe_ffn, K, top_k, m_split, has_active, is_nf4; } p{
        ldx, moe_ffn, w.k, top_k, m_split, use_active ? 1 : 0, is_nf4 ? 1 : 0};
    mtl::BufferArg bufs[8] = {
        {0, x}, {1, w.data}, {2, w.scales}, {3, w.global_scales},
        {4, scratch->expert_offsets}, {5, scratch->expert_tks}, {6, act}, {7, active_buf},
    };
    mtl::BytesArg bytes[1] = {{8, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib; d.msl_source = kMoeMsl;
    d.kernel_name = "moe_gate_up_grouped_sg_k";
    d.grid[0] = backend::div_up<uint32_t>(moe_ffn, 32); d.grid[1] = grid_y; d.grid[2] = m_split; d.tg[0] = 128;
    d.bufs = bufs; d.num_bufs = 8; d.bytes = bytes; d.num_bytes = 1;
    return mtl::dispatch(s, d);
  }
  if ((is_nvfp4 || (is_nf4 && (w.k % 64) == 0)) && tokens >= 2 && tokens <= 16 && scratch && scratch->expert_offsets &&
      scratch->expert_tks && w.num_experts <= 4096 && tokens * top_k < 256 &&
      w.k <= 2048 && (w.k & 31) == 0 && (ldx & 7) == 0) {
    if (is_nvfp4 && tokens == 3 && top_k == 8 && w.k == 2048 && w.n == 1024 && w.num_experts == 256 &&
        (w.max_active_experts <= 0 || w.max_active_experts >= 24)) {
      // T3 down reads the original routes, so leave smallb_packed false.
      struct { int32_t ldx, moe_ffn, K, top_k; } p{ldx, moe_ffn, w.k, top_k};
      mtl::BufferArg bufs[6] = {{0, x}, {1, w.data}, {2, w.scales}, {3, w.global_scales}, {4, topk_ids}, {5, act}};
      mtl::BytesArg bytes[1] = {{6, &p, sizeof(p)}};
      mtl::Dispatch d;
      d.library_name = kLib; d.msl_source = kMoeMsl;
      d.kernel_name = "moe_gate_up_leader_k";
      d.grid[0] = 32;
      d.grid[1] = 24;
      d.tg[0] = 256;
      d.bufs = bufs; d.num_bufs = 6; d.bytes = bytes; d.num_bytes = 1;
      return mtl::dispatch(s, d);
    }
    const int eff_experts = (w.max_active_experts > 0) ? std::min(w.num_experts, w.max_active_experts) : w.num_experts;
    struct { int32_t total_tk, num_experts; } gp{tokens * top_k, w.num_experts};
    mtl::BufferArg gbufs[3] = {{0, topk_ids}, {1, scratch->expert_offsets}, {2, scratch->expert_tks}};
    mtl::BytesArg gbytes[1] = {{3, &gp, sizeof(gp)}};
    mtl::Dispatch gd;
    gd.library_name = kLib; gd.msl_source = kMoeMsl;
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
    d.library_name = kLib; d.msl_source = kMoeMsl;
    d.kernel_name = is_nf4 ? "moe_gate_up_smallb_nf4g64_k" : "moe_gate_up_smallb_k";
    d.grid[0] = backend::div_up<uint32_t>(moe_ffn, 16);
    d.grid[1] = std::min(tokens * top_k, eff_experts);
    d.tg[0] = 256;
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
  d.library_name = kLib; d.msl_source = kMoeMsl;
  if (is_nvfp4 && w.k <= 2048 && (w.k % 16) == 0 && (ldx & 7) == 0) {
    d.kernel_name = tokens == 1 && top_k == 8 && w.k == 2048 && w.n == 1024 && ldx == 2048
                        ? "moe_gate_up_sub16_fixed_k" : "moe_gate_up_sub16_k";
    d.grid[0] = backend::div_up<uint32_t>(moe_ffn, 16); d.grid[1] = tokens * top_k; d.tg[0] = 256;
  } else if (is_nf4 && w.k <= 2048 && (w.k % 64) == 0 && (ldx & 7) == 0) {
    d.kernel_name = "moe_gate_up_sub16_nf4g64_k";
    d.grid[0] = backend::div_up<uint32_t>(moe_ffn, 16); d.grid[1] = tokens * top_k; d.tg[0] = 256;
  } else {
    d.kernel_name = "moe_gate_up_k";
    d.grid[0] = backend::div_up<uint32_t>(moe_ffn, 8); d.grid[1] = tokens * top_k; d.tg[0] = 256;
  }
  d.bufs = bufs; d.num_bufs = 6; d.bytes = bytes; d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status moe_down_combine(backend::Stream& s, const uint16_t* act, const MoeExpertsDesc& w,
                              const int32_t* topk_ids, const float* topk_weights, const uint16_t* shared_out,
                              int ld_shared, const uint16_t* shared_gate_logit, int ld_sgate, uint16_t* out,
                              int ld_out, int tokens, int top_k, const MoeScratch* scratch) {
  if (tokens <= 0 || top_k <= 0) return Status::ok();
  if (w.format == MoeExpertFormat::kOctane) {
    return octane_moe_down_combine(s, act, w, topk_ids, topk_weights, shared_out, ld_shared,
                                   shared_gate_logit, ld_sgate, out, ld_out, tokens, top_k);
  }
  const int32_t shared_mode = shared_out ? (shared_gate_logit ? 1 : 2) : 0;
  const bool is_nvfp4 = (w.format == MoeExpertFormat::kNVFP4);
  const bool is_nf4 = (w.format == MoeExpertFormat::kNF4_G64);
  if ((is_nvfp4 || (is_nf4 && (w.k % 64) == 0)) && tokens > 16 && scratch && scratch->expert_offsets &&
      scratch->expert_tks && scratch->down_accum && w.num_experts <= 4096 && (w.k % 32) == 0) {
    const bool ordered = is_nvfp4 && tokens <= scratch->ordered_tokens && tokens <= 128 &&
                         w.n == 2048 && w.k == 512 && top_k == 8;
    // The packer skips invalid expert IDs. Their slots must contribute zero on every replay.
    const int total_f = tokens * w.n * (ordered ? 8 : 1);
    struct { int32_t count; } zp{total_f};
    mtl::BufferArg zbufs[1] = {{0, scratch->down_accum}};
    mtl::BytesArg zbytes[1] = {{1, &zp, sizeof(zp)}};
    mtl::Dispatch zd;
    zd.library_name = kLib; zd.msl_source = kMoeMsl; zd.kernel_name = "moe_zero_f32_k";
    zd.grid[0] = backend::div_up<uint32_t>(total_f, 256); zd.tg[0] = 256;
    zd.bufs = zbufs; zd.num_bufs = 1; zd.bytes = zbytes; zd.num_bytes = 1;
    TS_RETURN_IF_ERROR(mtl::dispatch(s, zd));

    const bool use_active =
        scratch->active_experts != nullptr && w.max_active_experts > 0 && w.max_active_experts < w.num_experts;
    const int grid_y = use_active ? std::min(w.max_active_experts, tokens * top_k) : w.num_experts;
    const void* active_buf = use_active ? static_cast<const void*>(scratch->active_experts)
                                        : static_cast<const void*>(scratch->expert_offsets);
    const int eff_experts = (w.max_active_experts > 0) ? std::min(w.num_experts, w.max_active_experts) : w.num_experts;
    const int m_split = std::clamp((tokens * top_k) / std::max(1, eff_experts * 32) + 1, 1, 8);
    struct { int32_t width, moe_ffn, top_k, m_split, has_active, is_nf4; } dp{
        w.n, w.k, top_k, m_split, use_active ? 1 : 0, is_nf4 ? 1 : 0};
    mtl::BufferArg dbufs[9] = {
        {0, act}, {1, w.data}, {2, w.scales}, {3, w.global_scales},
        {4, topk_weights}, {5, scratch->expert_offsets}, {6, scratch->expert_tks}, {7, scratch->down_accum},
        {8, active_buf},
    };
    mtl::BytesArg dbytes[1] = {{9, &dp, sizeof(dp)}};
    mtl::Dispatch dd;
    dd.library_name = kLib; dd.msl_source = kMoeMsl;
    dd.kernel_name = ordered ? "moe_down_ordered_sg_k" : "moe_down_grouped_sg_k";
    dd.grid[0] = backend::div_up<uint32_t>(w.n, 64); dd.grid[1] = grid_y; dd.grid[2] = m_split; dd.tg[0] = 128;
    dd.bufs = dbufs; dd.num_bufs = 9; dd.bytes = dbytes; dd.num_bytes = 1;
    TS_RETURN_IF_ERROR(mtl::dispatch(s, dd));

    const void* dummy = w.data;
    struct { int32_t ld_shared, ld_sgate, ld_out, tokens, width, has_shared; } fp{
        ld_shared, ld_sgate, ld_out, tokens, w.n, shared_mode};
    mtl::BufferArg fbufs[4] = {
        {0, scratch->down_accum},
        {1, shared_out ? static_cast<const void*>(shared_out) : dummy},
        {2, shared_gate_logit ? static_cast<const void*>(shared_gate_logit) : dummy},
        {3, out},
    };
    mtl::BytesArg fbytes[1] = {{4, &fp, sizeof(fp)}};
    mtl::Dispatch fd;
    fd.library_name = kLib; fd.msl_source = kMoeMsl;
    fd.kernel_name = ordered ? "moe_finalize_ordered_k" : "moe_finalize_shared_k";
    fd.grid[0] = backend::div_up<uint32_t>(w.n, 256); fd.grid[1] = tokens; fd.tg[0] = 256;
    fd.bufs = fbufs; fd.num_bufs = 4; fd.bytes = fbytes; fd.num_bytes = 1;
    return mtl::dispatch(s, fd);
  }
  if ((is_nvfp4 || (is_nf4 && (w.k % 64) == 0)) && tokens >= 5 && tokens <= 16 &&
      scratch && scratch->smallb_packed &&
      scratch->expert_offsets && scratch->expert_tks && scratch->down_accum && w.num_experts <= 4096 &&
      tokens * top_k < 256 && w.k <= 1024 && (w.k & 31) == 0) {
    const int eff_experts = (w.max_active_experts > 0) ? std::min(w.num_experts, w.max_active_experts) : w.num_experts;
    const int total_f = tokens * w.n;
    struct { int32_t count; } zp{total_f};
    mtl::BufferArg zbufs[1] = {{0, scratch->down_accum}};
    mtl::BytesArg zbytes[1] = {{1, &zp, sizeof(zp)}};
    mtl::Dispatch zd;
    zd.library_name = kLib; zd.msl_source = kMoeMsl; zd.kernel_name = "moe_zero_f32_k";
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
    dd.library_name = kLib; dd.msl_source = kMoeMsl;
    dd.kernel_name = is_nf4 ? "moe_down_smallb_nf4g64_k" : "moe_down_smallb_k";
    dd.grid[0] = backend::div_up<uint32_t>(w.n, 32);
    dd.grid[1] = std::min(tokens * top_k, eff_experts);
    dd.tg[0] = 256;
    dd.bufs = dbufs; dd.num_bufs = 8; dd.bytes = dbytes; dd.num_bytes = 1;
    TS_RETURN_IF_ERROR(mtl::dispatch(s, dd));

    const void* dummy = w.data;
    struct { int32_t ld_shared, ld_sgate, ld_out, tokens, width, has_shared; } fp{
        ld_shared, ld_sgate, ld_out, tokens, w.n, shared_mode};
    mtl::BufferArg fbufs[4] = {
        {0, scratch->down_accum},
        {1, shared_out ? static_cast<const void*>(shared_out) : dummy},
        {2, shared_gate_logit ? static_cast<const void*>(shared_gate_logit) : dummy},
        {3, out},
    };
    mtl::BytesArg fbytes[1] = {{4, &fp, sizeof(fp)}};
    mtl::Dispatch fd;
    fd.library_name = kLib; fd.msl_source = kMoeMsl; fd.kernel_name = "moe_finalize_shared_k";
    fd.grid[0] = backend::div_up<uint32_t>(w.n, 256); fd.grid[1] = tokens; fd.tg[0] = 256;
    fd.bufs = fbufs; fd.num_bufs = 4; fd.bytes = fbytes; fd.num_bytes = 1;
    return mtl::dispatch(s, fd);
  }
  struct { int32_t format, width, moe_ffn, ld_shared, ld_sgate, ld_out, tokens, top_k, has_shared; } p{
      static_cast<int32_t>(w.format), w.n, w.k, ld_shared, ld_sgate, ld_out, tokens, top_k, shared_mode};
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
  d.library_name = kLib; d.msl_source = kMoeMsl;
  if (tokens == 1 && is_nvfp4 && (w.k % 32) == 0 && (w.n % 8) == 0) {
    d.kernel_name = w.k == 512 && w.n == 2048 && top_k == 8
                        ? "moe_down_combine_t1_fixed_k" : "moe_down_combine_t1_fast_k";
    d.grid[0] = backend::div_up<uint32_t>(w.n, 8); d.grid[1] = 1; d.tg[0] = 128;
  } else if (tokens == 1 && is_nf4 && (w.k % 64) == 0 && (w.n % 8) == 0) {
    d.kernel_name = "moe_down_combine_t1_fast_nf4g64_k";
    d.grid[0] = backend::div_up<uint32_t>(w.n, 8); d.grid[1] = 1; d.tg[0] = 128;
  } else if (is_nvfp4 && top_k * w.k <= 8192 && (w.k % 32) == 0) {
    d.kernel_name = tokens == 3 && w.k == 512 && w.n == 2048 && top_k == 8
                        ? "moe_down_combine_t3_fixed_k" : "moe_down_combine_sub8_k";
    d.grid[0] = backend::div_up<uint32_t>(w.n, 32); d.grid[1] = tokens; d.tg[0] = 256;
  } else if (is_nf4 && top_k * w.k <= 8192 && (w.k % 64) == 0) {
    d.kernel_name = "moe_down_combine_sub8_nf4g64_k";
    d.grid[0] = backend::div_up<uint32_t>(w.n, 32); d.grid[1] = tokens; d.tg[0] = 256;
  } else {
    d.kernel_name = "moe_down_combine_k";
    d.grid[0] = backend::div_up<uint32_t>(w.n, 8); d.grid[1] = tokens; d.tg[0] = 256;
  }
  d.bufs = bufs; d.num_bufs = 9; d.bytes = bytes; d.num_bytes = 1;
  return mtl::dispatch(s, d);
}


}  // namespace blocks
}  // namespace ts
