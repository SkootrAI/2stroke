// Apple Metal implementations of DSpark block-diffusion drafter kernels (blocks/dspark_ops.h).
#include <cmath>

#include "backend/metal/metal_backend.h"
#include "blocks/dspark_ops.h"

namespace ts {
namespace blocks {
namespace {

namespace mtl = backend::metal;
constexpr const char* kLib = "dspark_ops";

constexpr const char* kDsparkMsl = R"msl(
#include <metal_stdlib>
using namespace metal;

inline float bf16_to_f32(uint16_t u) { return as_type<float>(uint32_t(u) << 16); }
inline uint16_t f32_to_bf16(float f) {
  uint32_t u = as_type<uint32_t>(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x0040u);
  uint32_t r = 0x7fffu + ((u >> 16) & 1u);
  return uint16_t((u + r) >> 16);
}

// ---- DSpark GPU speculative drafter kernels ----
struct DsparkNormParams {
  int32_t ld_src, ld_dst, width;
  float eps;
};

kernel void dspark_rmsnorm_k(device const uint16_t* src [[buffer(0)]],
                             device uint16_t* dst [[buffer(1)]],
                             device const float* gain [[buffer(2)]],
                             constant DsparkNormParams& p [[buffer(3)]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint simd_lane [[thread_index_in_simdgroup]],
                             uint simd_id [[simdgroup_index_in_threadgroup]],
                             uint bid [[threadgroup_position_in_grid]]) {
  device const uint16_t* srow = src + size_t(bid) * size_t(p.ld_src);
  device uint16_t* drow = dst + size_t(bid) * size_t(p.ld_dst);
  float ss = 0.0f;
  for (int i = int(tid); i < p.width; i += 256) {
    const float v = bf16_to_f32(srow[i]);
    ss = fma(v, v, ss);
  }
  const float ws = simd_sum(ss);
  threadgroup float red[8];
  if (simd_lane == 0) red[simd_id] = ws;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
  const float inv = rsqrt(tot / float(p.width) + p.eps);
  for (int i = int(tid); i < p.width; i += 256) {
    drow[i] = f32_to_bf16(bf16_to_f32(srow[i]) * inv * gain[i]);
  }
}

struct DsparkScatterKvParams {
  int32_t ld_kv, n_kv_heads, head_dim, max_ctx;
  float eps;
  float inv_freq[64];
};

kernel void dspark_scatter_ctx_kv_k(device const uint16_t* k_in [[buffer(0)]],
                                    device const uint16_t* v_in [[buffer(1)]],
                                    device const float* k_norm [[buffer(2)]],
                                    device uint16_t* k_ctx [[buffer(3)]],
                                    device uint16_t* v_ctx [[buffer(4)]],
                                    device const int32_t* tok_indices [[buffer(5)]],
                                    device const int32_t* dst_positions [[buffer(6)]],
                                    constant DsparkScatterKvParams& p [[buffer(7)]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint simd_lane [[thread_index_in_simdgroup]],
                                    uint simd_id [[simdgroup_index_in_threadgroup]],
                                    uint2 bid [[threadgroup_position_in_grid]]) {
  const int idx = int(bid.x);
  const int kh = int(bid.y);
  const int t = tok_indices[idx];
  const int pos = dst_positions[idx];
  if (t < 0 || pos < 0 || (p.max_ctx > 0 && pos >= p.max_ctx)) return;
  const int kv_dim = p.n_kv_heads * p.head_dim;
  const int d = int(tid);
  const int half_d = p.head_dim / 2;

  device const uint16_t* ksrc = k_in + size_t(t) * size_t(p.ld_kv) + size_t(kh * p.head_dim);
  device const uint16_t* vsrc = v_in + size_t(t) * size_t(p.ld_kv) + size_t(kh * p.head_dim);
  device uint16_t* kdst = k_ctx + size_t(pos) * size_t(kv_dim) + size_t(kh * p.head_dim);
  device uint16_t* vdst = v_ctx + size_t(pos) * size_t(kv_dim) + size_t(kh * p.head_dim);

  const float kv = bf16_to_f32(ksrc[d]);
  const float ws = simd_sum(kv * kv);
  threadgroup float red[4];
  threadgroup float sk[128];
  if (simd_lane == 0) red[simd_id] = ws;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = rsqrt((red[0] + red[1] + red[2] + red[3]) / float(p.head_dim) + p.eps);
  sk[d] = kv * inv * k_norm[d];
  vdst[d] = vsrc[d];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (d < half_d) {
    const float angle = float(pos) * p.inv_freq[d];
    const float c = cos(angle);
    const float sn = sin(angle);
    const float a = sk[d];
    const float b = sk[d + half_d];
    kdst[d] = f32_to_bf16(a * c - b * sn);
    kdst[d + half_d] = f32_to_bf16(b * c + a * sn);
  }
}

struct DsparkQkRopeParams {
  int32_t ld_q, ld_kv, ctx_len, n_heads, n_kv_heads, head_dim;
  float eps;
  float inv_freq[64];
};

kernel void dspark_blk_qk_norm_rope_k(device uint16_t* q_blk [[buffer(0)]],
                                      device uint16_t* k_blk [[buffer(1)]],
                                      device const float* q_norm [[buffer(2)]],
                                      device const float* k_norm [[buffer(3)]],
                                      constant DsparkQkRopeParams& p [[buffer(4)]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint simd_lane [[thread_index_in_simdgroup]],
                                      uint simd_id [[simdgroup_index_in_threadgroup]],
                                      uint2 bid [[threadgroup_position_in_grid]]) {
  const int t = int(bid.x);
  const int h = int(bid.y);
  const int d = int(tid);
  const int half_d = p.head_dim / 2;
  const int pos = p.ctx_len + t;
  const bool is_q = (h < p.n_heads);
  device uint16_t* vec = is_q ? (q_blk + size_t(t) * size_t(p.ld_q) + size_t(h * p.head_dim))
                              : (k_blk + size_t(t) * size_t(p.ld_kv) + size_t((h - p.n_heads) * p.head_dim));
  device const float* nw = is_q ? q_norm : k_norm;

  const float v = bf16_to_f32(vec[d]);
  const float ws = simd_sum(v * v);
  threadgroup float red[4];
  threadgroup float sv[128];
  if (simd_lane == 0) red[simd_id] = ws;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = rsqrt((red[0] + red[1] + red[2] + red[3]) / float(p.head_dim) + p.eps);
  sv[d] = v * inv * nw[d];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (d < half_d) {
    const float angle = float(pos) * p.inv_freq[d];
    const float c = cos(angle);
    const float sn = sin(angle);
    const float a = sv[d];
    const float b = sv[d + half_d];
    vec[d] = f32_to_bf16(a * c - b * sn);
    vec[d + half_d] = f32_to_bf16(b * c + a * sn);
  }
}

struct DsparkSdpaParams {
  int32_t ld_q, ld_kv, ld_out, block_size, ctx_len, n_heads, n_kv_heads, head_dim;
  float scale;
};

kernel void dspark_blk_gqa_sdpa_k(device const uint16_t* q_blk [[buffer(0)]],
                                  device const uint16_t* k_blk [[buffer(1)]],
                                  device const uint16_t* v_blk [[buffer(2)]],
                                  device const uint16_t* k_ctx [[buffer(3)]],
                                  device const uint16_t* v_ctx [[buffer(4)]],
                                  device uint16_t* att_out [[buffer(5)]],
                                  constant DsparkSdpaParams& p [[buffer(6)]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint simd_lane [[thread_index_in_simdgroup]],
                                  uint simd_id [[simdgroup_index_in_threadgroup]],
                                  uint2 bid [[threadgroup_position_in_grid]]) {
  const int t = int(bid.x);
  const int qh = int(bid.y);
  const int d = int(tid);
  const int gqa_rep = p.n_heads / p.n_kv_heads;
  const int kh = qh / gqa_rep;
  const int kv_dim = p.n_kv_heads * p.head_dim;
  const int total_k = p.ctx_len + p.block_size;

  const float qv = bf16_to_f32(q_blk[size_t(t) * size_t(p.ld_q) + size_t(qh * p.head_dim + d)]);
  float m_i = -INFINITY;
  float l_i = 0.0f;
  float acc = 0.0f;
  threadgroup float red[2][4];

  for (int kpos = 0; kpos < total_k; ++kpos) {
    float kv, vv;
    if (kpos < p.ctx_len) {
      const size_t off = size_t(kpos) * size_t(kv_dim) + size_t(kh * p.head_dim + d);
      kv = bf16_to_f32(k_ctx[off]);
      vv = bf16_to_f32(v_ctx[off]);
    } else {
      const size_t off = size_t(kpos - p.ctx_len) * size_t(p.ld_kv) + size_t(kh * p.head_dim + d);
      kv = bf16_to_f32(k_blk[off]);
      vv = bf16_to_f32(v_blk[off]);
    }
    const float psum = simd_sum(qv * kv);
    const int pb = kpos & 1;
    if (simd_lane == 0) red[pb][simd_id] = psum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float score = (red[pb][0] + red[pb][1] + red[pb][2] + red[pb][3]) * p.scale;

    const float new_m = max(m_i, score);
    const float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - new_m);
    const float w = exp(score - new_m);
    acc = fma(w, vv, acc * alpha);
    l_i = fma(l_i, alpha, w);
    m_i = new_m;
  }

  att_out[size_t(t) * size_t(p.ld_out) + size_t(qh * p.head_dim + d)] = f32_to_bf16(acc / l_i);
}

// Fast GQA-shared, uint4-vectorized, 8-key-batched block-diffusion SDPA (head_dim == 128, gqa_rep in 2..8).
// Grid: (n_kv_heads, block_size), TG: gqa_rep * 32. Shares 1 KV load across all gqa_rep Q-heads,
// uses 16B uint4 loads (8x wider) and in-warp simd_sum (zero per-token cross-warp dot barriers).
kernel void dspark_blk_gqa_sdpa_fast_k(device const uint16_t* q_blk [[buffer(0)]],
                                       device const uint16_t* k_blk [[buffer(1)]],
                                       device const uint16_t* v_blk [[buffer(2)]],
                                       device const uint16_t* k_ctx [[buffer(3)]],
                                       device const uint16_t* v_ctx [[buffer(4)]],
                                       device uint16_t* att_out [[buffer(5)]],
                                       constant DsparkSdpaParams& p [[buffer(6)]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint2 bid [[threadgroup_position_in_grid]]) {
  const int kh = int(bid.x);
  const int t = int(bid.y);
  const int warp = int(tid >> 5);
  const int lane = int(tid & 31u);
  const int gqa_rep = p.n_heads / p.n_kv_heads;
  const int tg_threads = gqa_rep * 32;
  if (kh >= p.n_kv_heads || t >= p.block_size || warp >= gqa_rep) return;

  const int qh = kh * gqa_rep + warp;
  const int kv_dim = p.n_kv_heads * 128;
  const int total_k = p.ctx_len + p.block_size;

  device const uint16_t* qsrc = q_blk + size_t(t) * size_t(p.ld_q) + size_t(qh * 128);
  const float q0 = bf16_to_f32(qsrc[lane]);
  const float q1 = bf16_to_f32(qsrc[32 + lane]);
  const float q2 = bf16_to_f32(qsrc[64 + lane]);
  const float q3 = bf16_to_f32(qsrc[96 + lane]);

  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  float m_i = -INFINITY;
  float l_i = 0.0f;

  threadgroup float k_s[8][128];
  threadgroup float v_s[8][128];

  for (int kb = 0; kb < total_k; kb += 8) {
    const int ntok = min(8, total_k - kb);
    const int n_vec8 = ntok * 16;  // 16 uint4s (128 BF16) per key
    for (int idx = int(tid); idx < n_vec8; idx += tg_threads) {
      const int j = idx >> 4;
      const int c = (idx & 15) * 8;
      const int kpos = kb + j;
      device const uint16_t* kp_ptr =
          (kpos < p.ctx_len)
              ? (k_ctx + size_t(kpos) * size_t(kv_dim) + size_t(kh * 128 + c))
              : (k_blk + size_t(kpos - p.ctx_len) * size_t(p.ld_kv) + size_t(kh * 128 + c));
      device const uint16_t* vp_ptr =
          (kpos < p.ctx_len)
              ? (v_ctx + size_t(kpos) * size_t(kv_dim) + size_t(kh * 128 + c))
              : (v_blk + size_t(kpos - p.ctx_len) * size_t(p.ld_kv) + size_t(kh * 128 + c));
      const uint4 kv4 = *reinterpret_cast<device const uint4*>(kp_ptr);
      const uint4 vv4 = *reinterpret_cast<device const uint4*>(vp_ptr);
      k_s[j][c + 0] = as_type<float>(kv4.x << 16);
      k_s[j][c + 1] = as_type<float>(kv4.x & 0xffff0000u);
      k_s[j][c + 2] = as_type<float>(kv4.y << 16);
      k_s[j][c + 3] = as_type<float>(kv4.y & 0xffff0000u);
      k_s[j][c + 4] = as_type<float>(kv4.z << 16);
      k_s[j][c + 5] = as_type<float>(kv4.z & 0xffff0000u);
      k_s[j][c + 6] = as_type<float>(kv4.w << 16);
      k_s[j][c + 7] = as_type<float>(kv4.w & 0xffff0000u);
      v_s[j][c + 0] = as_type<float>(vv4.x << 16);
      v_s[j][c + 1] = as_type<float>(vv4.x & 0xffff0000u);
      v_s[j][c + 2] = as_type<float>(vv4.y << 16);
      v_s[j][c + 3] = as_type<float>(vv4.y & 0xffff0000u);
      v_s[j][c + 4] = as_type<float>(vv4.z << 16);
      v_s[j][c + 5] = as_type<float>(vv4.z & 0xffff0000u);
      v_s[j][c + 6] = as_type<float>(vv4.w << 16);
      v_s[j][c + 7] = as_type<float>(vv4.w & 0xffff0000u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int j = 0; j < ntok; ++j) {
      const float dot = fma(q0, k_s[j][lane],
                        fma(q1, k_s[j][32 + lane],
                        fma(q2, k_s[j][64 + lane], q3 * k_s[j][96 + lane])));
      const float score = simd_sum(dot) * p.scale;
      const float new_m = max(m_i, score);
      const float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - new_m);
      const float w = exp(score - new_m);
      o0 = fma(w, v_s[j][lane], o0 * alpha);
      o1 = fma(w, v_s[j][32 + lane], o1 * alpha);
      o2 = fma(w, v_s[j][64 + lane], o2 * alpha);
      o3 = fma(w, v_s[j][96 + lane], o3 * alpha);
      l_i = fma(l_i, alpha, w);
      m_i = new_m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float inv_l = l_i > 0.0f ? (1.0f / l_i) : 0.0f;
  device uint16_t* dst = att_out + size_t(t) * size_t(p.ld_out) + size_t(qh * 128);
  dst[lane] = f32_to_bf16(o0 * inv_l);
  dst[32 + lane] = f32_to_bf16(o1 * inv_l);
  dst[64 + lane] = f32_to_bf16(o2 * inv_l);
  dst[96 + lane] = f32_to_bf16(o3 * inv_l);
}

// 8-stripe split-K variant of dspark_blk_gqa_sdpa_fast_k for ctx_len >= 256 (grid: (n_kv_heads, block_size, 8)).
kernel void dspark_blk_gqa_sdpa_split_k(device const uint16_t* q_blk [[buffer(0)]],
                                        device const uint16_t* k_blk [[buffer(1)]],
                                        device const uint16_t* v_blk [[buffer(2)]],
                                        device const uint16_t* k_ctx [[buffer(3)]],
                                        device const uint16_t* v_ctx [[buffer(4)]],
                                        device float* part_mlo [[buffer(5)]],
                                        constant DsparkSdpaParams& p [[buffer(6)]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint3 bid [[threadgroup_position_in_grid]]) {
  constexpr int kStripes = 8;
  const int kh = int(bid.x);
  const int t = int(bid.y);
  const int stripe = int(bid.z);
  const int warp = int(tid >> 5);
  const int lane = int(tid & 31u);
  const int gqa_rep = p.n_heads / p.n_kv_heads;
  const int tg_threads = gqa_rep * 32;
  if (kh >= p.n_kv_heads || t >= p.block_size || stripe >= kStripes || warp >= gqa_rep) return;

  const int qh = kh * gqa_rep + warp;
  const int kv_dim = p.n_kv_heads * 128;
  const int total_k = p.ctx_len + p.block_size;
  const size_t pb = ((size_t(t) * size_t(p.n_heads) + size_t(qh)) * size_t(kStripes) + size_t(stripe)) * 130u;

  device const uint16_t* qsrc = q_blk + size_t(t) * size_t(p.ld_q) + size_t(qh * 128);
  const float q0 = bf16_to_f32(qsrc[lane]);
  const float q1 = bf16_to_f32(qsrc[32 + lane]);
  const float q2 = bf16_to_f32(qsrc[64 + lane]);
  const float q3 = bf16_to_f32(qsrc[96 + lane]);

  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  float m_i = -INFINITY;
  float l_i = 0.0f;

  threadgroup float k_s[8][128];
  threadgroup float v_s[8][128];

  for (int kb = stripe * 8; kb < total_k; kb += kStripes * 8) {
    const int ntok = min(8, total_k - kb);
    const int n_vec8 = ntok * 16;
    for (int idx = int(tid); idx < n_vec8; idx += tg_threads) {
      const int j = idx >> 4;
      const int c = (idx & 15) * 8;
      const int kpos = kb + j;
      device const uint16_t* kp_ptr =
          (kpos < p.ctx_len)
              ? (k_ctx + size_t(kpos) * size_t(kv_dim) + size_t(kh * 128 + c))
              : (k_blk + size_t(kpos - p.ctx_len) * size_t(p.ld_kv) + size_t(kh * 128 + c));
      device const uint16_t* vp_ptr =
          (kpos < p.ctx_len)
              ? (v_ctx + size_t(kpos) * size_t(kv_dim) + size_t(kh * 128 + c))
              : (v_blk + size_t(kpos - p.ctx_len) * size_t(p.ld_kv) + size_t(kh * 128 + c));
      const uint4 kv4 = *reinterpret_cast<device const uint4*>(kp_ptr);
      const uint4 vv4 = *reinterpret_cast<device const uint4*>(vp_ptr);
      k_s[j][c + 0] = as_type<float>(kv4.x << 16);
      k_s[j][c + 1] = as_type<float>(kv4.x & 0xffff0000u);
      k_s[j][c + 2] = as_type<float>(kv4.y << 16);
      k_s[j][c + 3] = as_type<float>(kv4.y & 0xffff0000u);
      k_s[j][c + 4] = as_type<float>(kv4.z << 16);
      k_s[j][c + 5] = as_type<float>(kv4.z & 0xffff0000u);
      k_s[j][c + 6] = as_type<float>(kv4.w << 16);
      k_s[j][c + 7] = as_type<float>(kv4.w & 0xffff0000u);
      v_s[j][c + 0] = as_type<float>(vv4.x << 16);
      v_s[j][c + 1] = as_type<float>(vv4.x & 0xffff0000u);
      v_s[j][c + 2] = as_type<float>(vv4.y << 16);
      v_s[j][c + 3] = as_type<float>(vv4.y & 0xffff0000u);
      v_s[j][c + 4] = as_type<float>(vv4.z << 16);
      v_s[j][c + 5] = as_type<float>(vv4.z & 0xffff0000u);
      v_s[j][c + 6] = as_type<float>(vv4.w << 16);
      v_s[j][c + 7] = as_type<float>(vv4.w & 0xffff0000u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int j = 0; j < ntok; ++j) {
      const float dot = fma(q0, k_s[j][lane],
                        fma(q1, k_s[j][32 + lane],
                        fma(q2, k_s[j][64 + lane], q3 * k_s[j][96 + lane])));
      const float score = simd_sum(dot) * p.scale;
      const float new_m = max(m_i, score);
      const float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - new_m);
      const float w = exp(score - new_m);
      o0 = fma(w, v_s[j][lane], o0 * alpha);
      o1 = fma(w, v_s[j][32 + lane], o1 * alpha);
      o2 = fma(w, v_s[j][64 + lane], o2 * alpha);
      o3 = fma(w, v_s[j][96 + lane], o3 * alpha);
      l_i = fma(l_i, alpha, w);
      m_i = new_m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (lane == 0) {
    part_mlo[pb + 0] = m_i;
    part_mlo[pb + 1] = l_i;
  }
  part_mlo[pb + 2 + lane] = o0;
  part_mlo[pb + 2 + 32 + lane] = o1;
  part_mlo[pb + 2 + 64 + lane] = o2;
  part_mlo[pb + 2 + 96 + lane] = o3;
}

// Merge 8 split-K stripes for dspark_blk_gqa_sdpa_split_k (grid: (n_heads, block_size), TG: 128).
kernel void dspark_blk_gqa_sdpa_merge_k(device const float* part_mlo [[buffer(0)]],
                                        device uint16_t* att_out [[buffer(1)]],
                                        constant DsparkSdpaParams& p [[buffer(2)]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint2 bid [[threadgroup_position_in_grid]]) {
  constexpr int kStripes = 8;
  const int qh = int(bid.x);
  const int t = int(bid.y);
  const int d = int(tid);
  if (qh >= p.n_heads || t >= p.block_size || d >= 128) return;

  const size_t base = (size_t(t) * size_t(p.n_heads) + size_t(qh)) * size_t(kStripes) * 130u;
  float max_m = -INFINITY;
  for (int s = 0; s < kStripes; ++s) {
    max_m = max(max_m, part_mlo[base + size_t(s) * 130u]);
  }
  float l_tot = 0.0f;
  float o_tot = 0.0f;
  if (max_m > -INFINITY) {
    for (int s = 0; s < kStripes; ++s) {
      const size_t pb = base + size_t(s) * 130u;
      const float ms = part_mlo[pb + 0];
      if (ms > -INFINITY) {
        const float sc = exp(ms - max_m);
        l_tot = fma(part_mlo[pb + 1], sc, l_tot);
        o_tot = fma(part_mlo[pb + 2 + d], sc, o_tot);
      }
    }
  }
  const float inv_l = l_tot > 0.0f ? (1.0f / l_tot) : 0.0f;
  att_out[size_t(t) * size_t(p.ld_out) + size_t(qh * 128 + d)] = f32_to_bf16(o_tot * inv_l);
}

constant float kDsparkE2M1[16] = {
  0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
  -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float dspark_e4m3_to_f32(uint32_t b) {
  uint16_t h = uint16_t(((b & 0x7fu) << 7) | ((b & 0x80u) << 8));
  return float(as_type<half>(h)) * 256.0f;
}

struct DsparkMarkovLookupParams {
  int32_t table_dtype, rows, dim, q8_group_size;
  float gscale;
};

kernel void dspark_markov_w1_lookup_k(device const uint8_t* data [[buffer(0)]],
                                      device const uint8_t* scales [[buffer(1)]],
                                      device const int32_t* tok_id_ptr [[buffer(2)]],
                                      device uint16_t* out [[buffer(3)]],
                                      constant DsparkMarkovLookupParams& p [[buffer(4)]],
                                      uint tid [[thread_index_in_threadgroup]]) {
  const int row = tok_id_ptr[0];
  for (int d = int(tid); d < p.dim; d += 256) {
    if (row < 0 || row >= p.rows) {
      out[d] = 0;
      continue;
    }
    if (p.table_dtype == 2) {
      const uint8_t packed = data[size_t(row) * size_t(p.dim / 2) + size_t(d >> 1)];
      const uint32_t nib = (d & 1) ? ((packed >> 4) & 15u) : (packed & 15u);
      const uint8_t sb = scales[size_t(row) * size_t(p.dim / 16) + size_t(d >> 4)];
      out[d] = f32_to_bf16(kDsparkE2M1[nib] * dspark_e4m3_to_f32(sb) * p.gscale);
    } else if (p.table_dtype == 1) {
      const int groups = p.dim / p.q8_group_size;
      const int8_t qv = reinterpret_cast<device const int8_t*>(data)[size_t(row) * size_t(p.dim) + size_t(d)];
      const float sc = reinterpret_cast<device const float*>(scales)[size_t(row) * size_t(groups) + size_t(d / p.q8_group_size)];
      out[d] = f32_to_bf16(float(qv) * sc);
    } else {
      out[d] = reinterpret_cast<device const uint16_t*>(data)[size_t(row) * size_t(p.dim) + size_t(d)];
    }
  }
}

struct DsparkCaptureLayerParams {
  int32_t ld_src, ld_dst, capture_idx, tokens, width, vec8;
};

kernel void dspark_capture_layer_k(device const uint16_t* src [[buffer(0)]],
                                   device uint16_t* dst [[buffer(1)]],
                                   constant DsparkCaptureLayerParams& p [[buffer(2)]],
                                   uint2 gid [[thread_position_in_grid]]) {
  const int c = int(gid.x);
  const int t = int(gid.y);
  if (t >= p.tokens) return;
  if (p.vec8) {
    const int col = c * 8;
    if (col >= p.width) return;
    device const uint4* sp = reinterpret_cast<device const uint4*>(src + size_t(t) * size_t(p.ld_src) + size_t(col));
    device uint4* dp = reinterpret_cast<device uint4*>(
        dst + size_t(t) * size_t(p.ld_dst) + size_t(p.capture_idx) * size_t(p.width) + size_t(col));
    *dp = *sp;
  } else {
    if (c >= p.width) return;
    dst[size_t(t) * size_t(p.ld_dst) + size_t(p.capture_idx) * size_t(p.width) + size_t(c)] =
        src[size_t(t) * size_t(p.ld_src) + size_t(c)];
  }
}

struct DsparkGatherRowsParams {
  int32_t ld_src, ld_dst, count, width, vec8;
};

kernel void dspark_gather_rows_k(device const uint16_t* src [[buffer(0)]],
                                 device const int32_t* tok_indices [[buffer(1)]],
                                 device uint16_t* dst [[buffer(2)]],
                                 constant DsparkGatherRowsParams& p [[buffer(3)]],
                                 uint2 gid [[thread_position_in_grid]]) {
  const int c = int(gid.x);
  const int i = int(gid.y);
  if (i >= p.count) return;
  const int src_row = tok_indices[i];
  if (p.vec8) {
    const int col = c * 8;
    if (col >= p.width) return;
    device uint4* dp = reinterpret_cast<device uint4*>(dst + size_t(i) * size_t(p.ld_dst) + size_t(col));
    if (src_row >= 0) {
      device const uint4* sp = reinterpret_cast<device const uint4*>(src + size_t(src_row) * size_t(p.ld_src) + size_t(col));
      *dp = *sp;
    } else {
      *dp = uint4(0u);
    }
  } else {
    if (c >= p.width) return;
    dst[size_t(i) * size_t(p.ld_dst) + size_t(c)] =
        (src_row >= 0) ? src[size_t(src_row) * size_t(p.ld_src) + size_t(c)] : uint16_t(0);
  }
}

struct DsparkGroupedConvParams {
  int32_t ld_x, ld_proj, ld_res, ld_out;
  int32_t block_size, hidden, group_size, num_groups, taps, side, has_res;
};

kernel void dspark_grouped_conv_k(device const uint16_t* x [[buffer(0)]],
                                  device const uint16_t* proj [[buffer(1)]],
                                  device const uint16_t* base_kernel [[buffer(2)]],
                                  device const uint16_t* residual [[buffer(3)]],
                                  device uint16_t* out [[buffer(4)]],
                                  constant DsparkGroupedConvParams& p [[buffer(5)]],
                                  uint2 gid [[thread_position_in_grid]]) {
  const int c = int(gid.x);
  const int t = int(gid.y);
  if (c >= p.hidden || t >= p.block_size) return;
  const int g = c / p.group_size;
  const int side_off = p.side * p.taps;
  device const uint16_t* proj_row = proj + size_t(t) * size_t(p.ld_proj);
  float acc = 0.0f;
  for (int k = 0; k < p.taps; ++k) {
    if (t >= k) {
      const float bk = bf16_to_f32(base_kernel[size_t(side_off + k) * size_t(p.hidden) + size_t(c)]);
      const float dk = bf16_to_f32(proj_row[size_t(side_off + k) * size_t(p.num_groups) + size_t(g)]);
      const float xv = bf16_to_f32(x[size_t(t - k) * size_t(p.ld_x) + size_t(c)]);
      acc = fma(bk + dk, xv, acc);
    }
  }
  if (p.has_res) {
    acc += bf16_to_f32(residual[size_t(t) * size_t(p.ld_res) + size_t(c)]);
  }
  out[size_t(t) * size_t(p.ld_out) + size_t(c)] = f32_to_bf16(acc);
}

struct DsparkTopkPartParams {
  int32_t ld, cols, k, n_parts, chunk;
};

// Stage 1: zero-spill parallel top-K over [rows, n_parts] chunks (grid: (n_parts, rows), TG: 256).
// Keeps all candidate arrays in threadgroup memory (never thread-local stack!) and skips >99% of tiles via simd_any.
kernel void dspark_topk_stage1_k(device const float* logits [[buffer(0)]],
                                 device int32_t* part_ids [[buffer(1)]],
                                 device float* part_vals [[buffer(2)]],
                                 constant DsparkTopkPartParams& p [[buffer(3)]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint simd_lane [[thread_index_in_simdgroup]],
                                 uint simd_id [[simdgroup_index_in_threadgroup]],
                                 uint2 bid [[threadgroup_position_in_grid]]) {
  const int part = int(bid.x);
  const int row = int(bid.y);
  const int c0 = part * p.chunk;
  const int c1 = min(p.cols, c0 + p.chunk);

  threadgroup float top_v[32];
  threadgroup int32_t top_i[32];
  threadgroup float cand_v[288];
  threadgroup int32_t cand_i[288];
  threadgroup float red_v[2][8];
  threadgroup int32_t red_i[2][8];
  threadgroup float thresh_v;
  threadgroup int32_t thresh_i;
  threadgroup int thresh_slot;
  threadgroup atomic_uint hit_count;

  if (int(tid) < p.k) {
    top_v[tid] = -INFINITY;
    top_i[tid] = 0x7fffffff;
  }
  if (tid == 0) {
    thresh_v = -INFINITY;
    thresh_i = 0x7fffffff;
    thresh_slot = 0;
    atomic_store_explicit(&hit_count, 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device const float* rptr = logits + size_t(row) * size_t(p.ld);
  for (int base = c0; base < c1; base += 256) {
    const int c = base + int(tid);
    const float v = (c < c1) ? rptr[c] : -INFINITY;
    const bool ok = (c < c1) && ((as_type<uint32_t>(v) & 0x7fffffffu) <= 0x7f800000u);
    const float tv = thresh_v;
    const int32_t ti = thresh_i;
    const bool hit = ok && (v > tv || (v == tv && c < ti));
    if (simd_any(hit)) {
      if (hit) {
        const uint pos = atomic_fetch_add_explicit(&hit_count, 1u, memory_order_relaxed);
        cand_v[pos] = v;
        cand_i[pos] = c;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_hits = atomic_load_explicit(&hit_count, memory_order_relaxed);
    if (n_hits > 0u) {
      if (n_hits <= 32u) {
        if (tid == 0) {
          float mv = thresh_v;
          int32_t mi = thresh_i;
          int ms = thresh_slot;
          for (uint h = 0u; h < n_hits; ++h) {
            const float hv = cand_v[h];
            const int32_t hi = cand_i[h];
            if (hv > mv || (hv == mv && hi < mi)) {
              top_v[ms] = hv;
              top_i[ms] = hi;
              float wv = top_v[0];
              int32_t wi = top_i[0];
              int ws = 0;
              for (int j = 1; j < p.k; ++j) {
                if (top_v[j] < wv || (top_v[j] == wv && top_i[j] > wi)) {
                  wv = top_v[j];
                  wi = top_i[j];
                  ws = j;
                }
              }
              mv = wv;
              mi = wi;
              ms = ws;
            }
          }
          thresh_v = mv;
          thresh_i = mi;
          thresh_slot = ms;
          atomic_store_explicit(&hit_count, 0u, memory_order_relaxed);
        }
      } else {
        // Dense hit tile (e.g. first tile or monotonic adversarial input): parallel TG merge of (n_hits + k) candidates.
        const int total = int(n_hits) + p.k;
        if (int(tid) < p.k) {
          cand_v[n_hits + tid] = top_v[tid];
          cand_i[n_hits + tid] = top_i[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int j = 0; j < p.k; ++j) {
          float bv = -INFINITY;
          int32_t bi = 0x7fffffff;
          int bs = -1;
          for (int idx = int(tid); idx < total; idx += 256) {
            const float cv = cand_v[idx];
            const int32_t ci = cand_i[idx];
            if (cv > bv || (cv == bv && ci < bi)) {
              bv = cv;
              bi = ci;
              bs = idx;
            }
          }
          const float sm = simd_max(bv);
          const int32_t ci = (bv == sm) ? bi : 0x7fffffff;
          const int32_t si = simd_min(ci);
          const int pb = j & 1;
          if (simd_lane == 0) {
            red_v[pb][simd_id] = sm;
            red_i[pb][simd_id] = si;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);

          float win_v = red_v[pb][0];
          int32_t win_i = red_i[pb][0];
          for (int w = 1; w < 8; ++w) {
            const float wv = red_v[pb][w];
            const int32_t wi = red_i[pb][w];
            if (wv > win_v || (wv == win_v && wi < win_i)) {
              win_v = wv;
              win_i = wi;
            }
          }
          if (tid == 0) {
            top_v[j] = win_v;
            top_i[j] = win_i;
          }
          if (bs >= 0 && bi == win_i && win_i != 0x7fffffff) {
            cand_v[bs] = -INFINITY;
            cand_i[bs] = 0x7fffffff;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) {
          thresh_v = top_v[p.k - 1];
          thresh_i = top_i[p.k - 1];
          thresh_slot = p.k - 1;
          atomic_store_explicit(&hit_count, 0u, memory_order_relaxed);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  // Sort when n_parts == 1 (direct output), otherwise write unsorted partition top-K for Stage 2.
  if (p.n_parts == 1) {
    if (tid == 0) {
      for (int a = 0; a < p.k; ++a) {
        int best = a;
        for (int b = a + 1; b < p.k; ++b) {
          if (top_v[b] > top_v[best] || (top_v[b] == top_v[best] && top_i[b] < top_i[best])) best = b;
        }
        if (best != a) {
          const float tv = top_v[a]; top_v[a] = top_v[best]; top_v[best] = tv;
          const int32_t ti = top_i[a]; top_i[a] = top_i[best]; top_i[best] = ti;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (int(tid) < p.k) {
    const size_t dst = (size_t(row) * size_t(p.n_parts) + size_t(part)) * size_t(p.k) + size_t(tid);
    part_vals[dst] = top_v[tid];
    part_ids[dst] = (p.n_parts == 1 && top_i[tid] >= p.cols) ? 0 : top_i[tid];
  }
}

// Stage 2: merge n_parts * k candidates per row in threadgroup memory (grid: (rows), TG: 256).
kernel void dspark_topk_stage2_k(device const int32_t* part_ids [[buffer(0)]],
                                 device const float* part_vals [[buffer(1)]],
                                 device int32_t* out_ids [[buffer(2)]],
                                 device float* out_vals [[buffer(3)]],
                                 constant DsparkTopkPartParams& p [[buffer(4)]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint simd_lane [[thread_index_in_simdgroup]],
                                 uint simd_id [[simdgroup_index_in_threadgroup]],
                                 uint bid [[threadgroup_position_in_grid]]) {
  const int row = int(bid);
  const int total = p.n_parts * p.k;  // <= 64 * 32 = 2048
  threadgroup float cand_v[2048];
  threadgroup int32_t cand_i[2048];
  threadgroup float red_v[2][8];
  threadgroup int32_t red_i[2][8];

  const size_t base = size_t(row) * size_t(total);
  for (int idx = int(tid); idx < total; idx += 256) {
    cand_v[idx] = part_vals[base + size_t(idx)];
    cand_i[idx] = part_ids[base + size_t(idx)];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int j = 0; j < p.k; ++j) {
    float bv = -INFINITY;
    int32_t bi = 0x7fffffff;
    int bs = -1;
    for (int idx = int(tid); idx < total; idx += 256) {
      const float cv = cand_v[idx];
      const int32_t ci = cand_i[idx];
      if (cv > bv || (cv == bv && ci < bi)) {
        bv = cv;
        bi = ci;
        bs = idx;
      }
    }
    const float sm = simd_max(bv);
    const int32_t ci = (bv == sm) ? bi : 0x7fffffff;
    const int32_t si = simd_min(ci);
    const int pb = j & 1;
    if (simd_lane == 0) {
      red_v[pb][simd_id] = sm;
      red_i[pb][simd_id] = si;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float win_v = red_v[pb][0];
    int32_t win_i = red_i[pb][0];
    for (int w = 1; w < 8; ++w) {
      const float wv = red_v[pb][w];
      const int32_t wi = red_i[pb][w];
      if (wv > win_v || (wv == win_v && wi < win_i)) {
        win_v = wv;
        win_i = wi;
      }
    }
    if (tid == 0) {
      out_vals[size_t(row) * size_t(p.k) + size_t(j)] = win_v;
      out_ids[size_t(row) * size_t(p.k) + size_t(j)] = (win_i < p.cols) ? win_i : 0;
    }
    if (bs >= 0 && bi == win_i && win_i != 0x7fffffff) {
      cand_v[bs] = -INFINITY;
      cand_i[bs] = 0x7fffffff;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
)msl";

void fill_inv_freq(float out[64], int head_dim, float rope_theta) {
  const int half_d = head_dim / 2;
  const double theta = static_cast<double>(rope_theta);
  for (int d = 0; d < 64; ++d) {
    out[d] = (d < half_d)
                 ? static_cast<float>(1.0 / std::pow(theta, static_cast<double>(2 * d) / static_cast<double>(head_dim)))
                 : 0.0f;
  }
}

}  // namespace

Status dspark_rmsnorm(backend::Stream& s, const uint16_t* src, int ld_src, uint16_t* dst, int ld_dst,
                      const float* gain_f32, int tokens, int width, float eps) {
  if (tokens <= 0 || width <= 0) return Status::ok();
  struct { int32_t ld_src, ld_dst, width; float eps; } p{ld_src, ld_dst, width, eps};
  mtl::BufferArg bufs[3] = {{0, src}, {1, dst}, {2, gain_f32}};
  mtl::BytesArg bytes[1] = {{3, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib; d.msl_source = kDsparkMsl; d.kernel_name = "dspark_rmsnorm_k";
  d.grid[0] = static_cast<uint32_t>(tokens); d.tg[0] = 256;
  d.bufs = bufs; d.num_bufs = 3; d.bytes = bytes; d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status dspark_rmsnorm_inplace(backend::Stream& s, uint16_t* x, int ldx, const float* gain_f32, int tokens,
                              int width, float eps) {
  return dspark_rmsnorm(s, x, ldx, x, ldx, gain_f32, tokens, width, eps);
}

Status dspark_scatter_ctx_kv(backend::Stream& s, const uint16_t* k_in, const uint16_t* v_in, int ld_kv,
                             const float* k_norm_f32, uint16_t* k_ctx, uint16_t* v_ctx, const int32_t* tok_indices,
                             const int32_t* dst_positions, int count, int n_kv_heads, int head_dim, float eps,
                             float rope_theta, int max_ctx) {
  if (count <= 0) return Status::ok();
  if (n_kv_heads <= 0) return invalid_argument("dspark_scatter_ctx_kv: n_kv_heads must be > 0 (got %d)", n_kv_heads);
  if (head_dim != 128) return invalid_argument("dspark_scatter_ctx_kv: head_dim must be 128 (got %d)", head_dim);
  struct {
    int32_t ld_kv, n_kv_heads, head_dim, max_ctx;
    float eps;
    float inv_freq[64];
  } p{};
  p.ld_kv = ld_kv;
  p.n_kv_heads = n_kv_heads;
  p.head_dim = head_dim;
  p.max_ctx = max_ctx;
  p.eps = eps;
  fill_inv_freq(p.inv_freq, head_dim, rope_theta);
  mtl::BufferArg bufs[7] = {
      {0, k_in}, {1, v_in}, {2, k_norm_f32}, {3, k_ctx}, {4, v_ctx}, {5, tok_indices}, {6, dst_positions},
  };
  mtl::BytesArg bytes[1] = {{7, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib; d.msl_source = kDsparkMsl; d.kernel_name = "dspark_scatter_ctx_kv_k";
  d.grid[0] = static_cast<uint32_t>(count); d.grid[1] = static_cast<uint32_t>(n_kv_heads); d.tg[0] = 128;
  d.bufs = bufs; d.num_bufs = 7; d.bytes = bytes; d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status dspark_blk_qk_norm_rope(backend::Stream& s, uint16_t* q_blk, int ld_q, uint16_t* k_blk, int ld_kv,
                               const float* q_norm_f32, const float* k_norm_f32, int block_size, int ctx_len,
                               int n_heads, int n_kv_heads, int head_dim, float eps, float rope_theta) {
  if (block_size <= 0) return Status::ok();
  if (n_heads <= 0 || n_kv_heads <= 0)
    return invalid_argument("dspark_blk_qk_norm_rope: n_heads/n_kv_heads must be > 0");
  if (head_dim != 128) return invalid_argument("dspark_blk_qk_norm_rope: head_dim must be 128 (got %d)", head_dim);
  struct {
    int32_t ld_q, ld_kv, ctx_len, n_heads, n_kv_heads, head_dim;
    float eps;
    float inv_freq[64];
  } p{};
  p.ld_q = ld_q;
  p.ld_kv = ld_kv;
  p.ctx_len = ctx_len;
  p.n_heads = n_heads;
  p.n_kv_heads = n_kv_heads;
  p.head_dim = head_dim;
  p.eps = eps;
  fill_inv_freq(p.inv_freq, head_dim, rope_theta);
  mtl::BufferArg bufs[4] = {{0, q_blk}, {1, k_blk}, {2, q_norm_f32}, {3, k_norm_f32}};
  mtl::BytesArg bytes[1] = {{4, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib; d.msl_source = kDsparkMsl; d.kernel_name = "dspark_blk_qk_norm_rope_k";
  d.grid[0] = static_cast<uint32_t>(block_size);
  d.grid[1] = static_cast<uint32_t>(n_heads + n_kv_heads);
  d.tg[0] = 128;
  d.bufs = bufs; d.num_bufs = 4; d.bytes = bytes; d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status dspark_blk_gqa_sdpa(backend::Stream& s, const uint16_t* q_blk, int ld_q, const uint16_t* k_blk,
                           const uint16_t* v_blk, int ld_kv, const uint16_t* k_ctx, const uint16_t* v_ctx,
                           uint16_t* att_out, int ld_out, int block_size, int ctx_len, int n_heads, int n_kv_heads,
                           int head_dim) {
  if (block_size <= 0) return Status::ok();
  if (n_heads <= 0 || n_kv_heads <= 0 || (n_heads % n_kv_heads) != 0)
    return invalid_argument("dspark_blk_gqa_sdpa: invalid heads (%d / %d)", n_heads, n_kv_heads);
  if (head_dim != 128) return invalid_argument("dspark_blk_gqa_sdpa: head_dim must be 128 (got %d)", head_dim);
  struct { int32_t ld_q, ld_kv, ld_out, block_size, ctx_len, n_heads, n_kv_heads, head_dim; float scale; } p{
      ld_q, ld_kv, ld_out, block_size, ctx_len, n_heads, n_kv_heads, head_dim,
      1.0f / std::sqrt(static_cast<float>(head_dim))};
  mtl::BufferArg bufs[6] = {{0, q_blk}, {1, k_blk}, {2, v_blk}, {3, k_ctx}, {4, v_ctx}, {5, att_out}};
  mtl::BytesArg bytes[1] = {{6, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib; d.msl_source = kDsparkMsl;
  const int gqa_rep = n_heads / n_kv_heads;
  const bool aligned16 = ((ld_kv & 7) == 0) &&
                         ((reinterpret_cast<uintptr_t>(k_ctx) & 15) == 0) &&
                         ((reinterpret_cast<uintptr_t>(v_ctx) & 15) == 0) &&
                         ((reinterpret_cast<uintptr_t>(k_blk) & 15) == 0) &&
                         ((reinterpret_cast<uintptr_t>(v_blk) & 15) == 0);
  if (gqa_rep >= 2 && gqa_rep <= 8 && aligned16) {
    if (ctx_len + block_size >= 256) {
      const size_t part_bytes =
          static_cast<size_t>(block_size) * static_cast<size_t>(n_heads) * 8u * 130u * sizeof(float);
      void* part_mlo = mtl::scratch_buffer(s, "dspark_sdpa_part", part_bytes);
      if (part_mlo) {
        mtl::BufferArg sbufs[6] = {{0, q_blk}, {1, k_blk}, {2, v_blk}, {3, k_ctx}, {4, v_ctx}, {5, part_mlo}};
        d.kernel_name = "dspark_blk_gqa_sdpa_split_k";
        d.grid[0] = static_cast<uint32_t>(n_kv_heads);
        d.grid[1] = static_cast<uint32_t>(block_size);
        d.grid[2] = 8u;
        d.tg[0] = static_cast<uint32_t>(gqa_rep * 32);
        d.bufs = sbufs;
        d.num_bufs = 6;
        d.bytes = bytes;
        d.num_bytes = 1;
        TS_RETURN_IF_ERROR(mtl::dispatch(s, d));

        mtl::BufferArg mbufs[2] = {{0, part_mlo}, {1, att_out}};
        mtl::BytesArg mbytes[1] = {{2, &p, sizeof(p)}};
        mtl::Dispatch md;
        md.library_name = kLib;
        md.msl_source = kDsparkMsl;
        md.kernel_name = "dspark_blk_gqa_sdpa_merge_k";
        md.grid[0] = static_cast<uint32_t>(n_heads);
        md.grid[1] = static_cast<uint32_t>(block_size);
        md.tg[0] = 128;
        md.bufs = mbufs;
        md.num_bufs = 2;
        md.bytes = mbytes;
        md.num_bytes = 1;
        return mtl::dispatch(s, md);
      }
    }
    d.kernel_name = "dspark_blk_gqa_sdpa_fast_k";
    d.grid[0] = static_cast<uint32_t>(n_kv_heads);
    d.grid[1] = static_cast<uint32_t>(block_size);
    d.tg[0] = static_cast<uint32_t>(gqa_rep * 32);
  } else {
    d.kernel_name = "dspark_blk_gqa_sdpa_k";
    d.grid[0] = static_cast<uint32_t>(block_size);
    d.grid[1] = static_cast<uint32_t>(n_heads);
    d.tg[0] = 128;
  }
  d.bufs = bufs; d.num_bufs = 6; d.bytes = bytes; d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status dspark_markov_w1_lookup(backend::Stream& s, const void* data, const void* scales, float gscale,
                               int table_dtype, int rows, int dim, int q8_group_size, const int32_t* tok_id_ptr,
                               uint16_t* out) {
  if (dim <= 0) return Status::ok();
  struct { int32_t table_dtype, rows, dim, q8_group_size; float gscale; } p{
      table_dtype, rows, dim, q8_group_size > 0 ? q8_group_size : 1, gscale};
  const void* sc_buf = scales ? scales : data;
  mtl::BufferArg bufs[4] = {{0, data}, {1, sc_buf}, {2, tok_id_ptr}, {3, out}};
  mtl::BytesArg bytes[1] = {{4, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib; d.msl_source = kDsparkMsl; d.kernel_name = "dspark_markov_w1_lookup_k";
  d.grid[0] = 1; d.tg[0] = 256;
  d.bufs = bufs; d.num_bufs = 4; d.bytes = bytes; d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status dspark_capture_layer(backend::Stream& s, const uint16_t* src, int ld_src, uint16_t* dst, int ld_dst,
                            int capture_idx, int tokens, int width) {
  if (tokens <= 0 || width <= 0) return Status::ok();
  const bool vec8 = ((width & 7) == 0) && ((ld_src & 7) == 0) && ((ld_dst & 7) == 0) &&
                    ((reinterpret_cast<uintptr_t>(src) & 15u) == 0) &&
                    ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0);
  struct { int32_t ld_src, ld_dst, capture_idx, tokens, width, vec8; } p{
      ld_src, ld_dst, capture_idx, tokens, width, vec8 ? 1 : 0};
  const uint32_t work_x = static_cast<uint32_t>(vec8 ? (width >> 3) : width);
  mtl::BufferArg bufs[2] = {{0, src}, {1, dst}};
  mtl::BytesArg bytes[1] = {{2, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kDsparkMsl;
  d.kernel_name = "dspark_capture_layer_k";
  d.grid[0] = backend::div_up<uint32_t>(work_x, 256u);
  d.grid[1] = static_cast<uint32_t>(tokens);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 2;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status dspark_gather_rows(backend::Stream& s, const uint16_t* src, int ld_src, const int32_t* tok_indices,
                          uint16_t* dst, int ld_dst, int count, int width) {
  if (count <= 0 || width <= 0) return Status::ok();
  if (!src || !tok_indices || !dst) return invalid_argument("dspark_gather_rows: null pointer");
  const bool vec8 = ((width & 7) == 0) && ((ld_src & 7) == 0) && ((ld_dst & 7) == 0) &&
                    ((reinterpret_cast<uintptr_t>(src) & 15u) == 0) &&
                    ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0);
  struct { int32_t ld_src, ld_dst, count, width, vec8; } p{ld_src, ld_dst, count, width, vec8 ? 1 : 0};
  const uint32_t work_x = static_cast<uint32_t>(vec8 ? (width >> 3) : width);
  mtl::BufferArg bufs[3] = {{0, src}, {1, tok_indices}, {2, dst}};
  mtl::BytesArg bytes[1] = {{3, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kDsparkMsl;
  d.kernel_name = "dspark_gather_rows_k";
  d.grid[0] = backend::div_up<uint32_t>(work_x, 256u);
  d.grid[1] = static_cast<uint32_t>(count);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 3;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status dspark_grouped_conv(backend::Stream& s, const uint16_t* x, int ld_x, const uint16_t* proj, int ld_proj,
                           const uint16_t* base_kernel, const uint16_t* residual, int ld_res, uint16_t* out,
                           int ld_out, int block_size, int hidden, int conv_group_size, int conv_taps, int side) {
  if (block_size <= 0 || hidden <= 0) return Status::ok();
  if (!x || !proj || !base_kernel || !out) return invalid_argument("dspark_grouped_conv: null pointer");
  if (out == x) return invalid_argument("dspark_grouped_conv: out must not alias x");
  if (conv_group_size <= 0 || (hidden % conv_group_size) != 0)
    return invalid_argument("dspark_grouped_conv: hidden %d not divisible by group_size %d", hidden, conv_group_size);
  if (conv_taps <= 0 || (side != 0 && side != 1))
    return invalid_argument("dspark_grouped_conv: invalid taps=%d or side=%d", conv_taps, side);
  const int num_groups = hidden / conv_group_size;
  struct {
    int32_t ld_x, ld_proj, ld_res, ld_out;
    int32_t block_size, hidden, group_size, num_groups, taps, side, has_res;
  } p{ld_x,       ld_proj,         residual ? ld_res : ld_out, ld_out, block_size, hidden, conv_group_size,
      num_groups, conv_taps,       side,                       residual ? 1 : 0};
  mtl::BufferArg bufs[5] = {
      {0, x}, {1, proj}, {2, base_kernel}, {3, residual ? residual : out}, {4, out},
  };
  mtl::BytesArg bytes[1] = {{5, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kDsparkMsl;
  d.kernel_name = "dspark_grouped_conv_k";
  d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(hidden), 256u);
  d.grid[1] = static_cast<uint32_t>(block_size);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 5;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status dspark_topk_f32_rows(backend::Stream& s, const float* logits, int rows, int ld, int cols, int k,
                            int32_t* out_ids, float* out_vals) {
  if (rows <= 0) return Status::ok();
  if (!logits || !out_ids || !out_vals) return invalid_argument("dspark_topk_f32_rows: null pointer");
  if (k <= 0 || k > 32) return invalid_argument("dspark_topk_f32_rows: k=%d out of range [1, 32]", k);
  if (cols <= 0 || ld < cols) return invalid_argument("dspark_topk_f32_rows: invalid cols=%d ld=%d", cols, ld);

  int n_parts = (cols > 2048) ? std::min(64, (cols + 1023) / 1024) : 1;
  void* part_ids = nullptr;
  void* part_vals = nullptr;
  if (n_parts > 1) {
    const size_t n_elem = static_cast<size_t>(rows) * static_cast<size_t>(n_parts) * static_cast<size_t>(k);
    part_ids = mtl::scratch_buffer(s, "dspark_topk_ids", n_elem * sizeof(int32_t));
    part_vals = mtl::scratch_buffer(s, "dspark_topk_vals", n_elem * sizeof(float));
    if (!part_ids || !part_vals) n_parts = 1;
  }
  const int chunk = (cols + n_parts - 1) / n_parts;
  struct { int32_t ld, cols, k, n_parts, chunk; } p{ld, cols, k, n_parts, chunk};

  mtl::BufferArg bufs1[3] = {
      {0, logits},
      {1, (n_parts == 1) ? static_cast<void*>(out_ids) : part_ids},
      {2, (n_parts == 1) ? static_cast<void*>(out_vals) : part_vals},
  };
  mtl::BytesArg bytes1[1] = {{3, &p, sizeof(p)}};
  mtl::Dispatch d1;
  d1.library_name = kLib;
  d1.msl_source = kDsparkMsl;
  d1.kernel_name = "dspark_topk_stage1_k";
  d1.grid[0] = static_cast<uint32_t>(n_parts);
  d1.grid[1] = static_cast<uint32_t>(rows);
  d1.tg[0] = 256;
  d1.bufs = bufs1;
  d1.num_bufs = 3;
  d1.bytes = bytes1;
  d1.num_bytes = 1;
  TS_RETURN_IF_ERROR(mtl::dispatch(s, d1));

  if (n_parts == 1) return Status::ok();

  mtl::BufferArg bufs2[4] = {{0, part_ids}, {1, part_vals}, {2, out_ids}, {3, out_vals}};
  mtl::BytesArg bytes2[1] = {{4, &p, sizeof(p)}};
  mtl::Dispatch d2;
  d2.library_name = kLib;
  d2.msl_source = kDsparkMsl;
  d2.kernel_name = "dspark_topk_stage2_k";
  d2.grid[0] = static_cast<uint32_t>(rows);
  d2.tg[0] = 256;
  d2.bufs = bufs2;
  d2.num_bufs = 4;
  d2.bytes = bytes2;
  d2.num_bytes = 1;
  return mtl::dispatch(s, d2);
}

}  // namespace blocks
}  // namespace ts
