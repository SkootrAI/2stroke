// Apple Metal implementations of NemoChonk DSA (>2K sparse attention indexing) kernels.
#include "blocks/nemochonk_dsa.h"

#include <cstdint>

#include "backend/metal/metal_backend.h"
#include "blocks/attn_kv.h"
#include "blocks/kv.h"

namespace ts {
namespace blocks {
namespace {

namespace mtl = backend::metal;
constexpr const char* kLib = "nemochonk_dsa";

constexpr const char* kDsaMsl = R"msl(
#include <metal_stdlib>
using namespace metal;

inline float bf16_to_f32(uint16_t u) { return as_type<float>(uint32_t(u) << 16); }
inline float4 bf16_p4_to_f4(packed_ushort4 v) {
  return as_type<float4>(
      uint4(uint32_t(v.x) << 16, uint32_t(v.y) << 16, uint32_t(v.z) << 16, uint32_t(v.w) << 16));
}
inline uint16_t f32_to_bf16(float f) {
  uint32_t u = as_type<uint32_t>(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x0040u);
  uint32_t r = 0x7fffu + ((u >> 16) & 1u);
  return uint16_t((u + r) >> 16);
}
inline uint32_t float_to_sortable_u32(float f) {
  uint32_t bits = as_type<uint32_t>(f);
  return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

struct StoreKParams {
  int32_t ldk, max_ctx, rows, tokens, max_seqs, index_head_dim;
  int32_t has_tok_row, has_tok_pos, has_row_npast;
};

kernel void dsa_store_k_k(device const uint16_t* k_idx [[buffer(0)]],
                          device uint16_t* k_cache [[buffer(1)]],
                          device const int32_t* tok_row [[buffer(2)]],
                          device const int32_t* tok_pos [[buffer(3)]],
                          device const int32_t* row_seq [[buffer(4)]],
                          device const int32_t* row_npast [[buffer(5)]],
                          constant StoreKParams& p [[buffer(6)]],
                          uint2 gid [[thread_position_in_grid]]) {
  const int d = int(gid.x);
  const int t = int(gid.y);
  if (d >= p.index_head_dim || t >= p.tokens) return;
  const int row = p.has_tok_row ? tok_row[t] : t;
  if (row < 0 || row >= p.rows) return;
  const int seq = row_seq[row];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int pos = p.has_tok_pos ? tok_pos[t] : (p.has_row_npast ? row_npast[row] : -1);
  if (pos < 0 || pos >= p.max_ctx) return;
  const size_t dst = (size_t(seq) * size_t(p.max_ctx) + size_t(pos)) * size_t(p.index_head_dim) + size_t(d);
  k_cache[dst] = k_idx[size_t(t) * size_t(p.ldk) + size_t(d)];
}

struct LayernormStoreKParams {
  int32_t ldk, max_ctx, rows, tokens, max_seqs, index_head_dim;
  int32_t has_weight, has_bias, has_tok_row, has_tok_pos, has_row_npast;
  float eps;
};

// Fused FP32 LayerNorm + store to DSA k_cache[max_seqs, max_ctx, index_head_dim].
// Grid: (tokens), TG: 32 (single simdgroup per token, zero TG memory, zero TG barriers).
kernel void dsa_layernorm_store_k_k(device const uint16_t* k_in [[buffer(0)]],
                                    device const uint16_t* weight [[buffer(1)]],
                                    device const uint16_t* bias [[buffer(2)]],
                                    device uint16_t* k_cache [[buffer(3)]],
                                    device const int32_t* tok_row [[buffer(4)]],
                                    device const int32_t* tok_pos [[buffer(5)]],
                                    device const int32_t* row_seq [[buffer(6)]],
                                    device const int32_t* row_npast [[buffer(7)]],
                                    constant LayernormStoreKParams& p [[buffer(8)]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint bid [[threadgroup_position_in_grid]]) {
  const int t = int(bid);
  if (t >= p.tokens) return;
  const int row = p.has_tok_row ? tok_row[t] : t;
  if (row < 0 || row >= p.rows) return;
  const int seq = row_seq[row];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int pos = p.has_tok_pos ? tok_pos[t] : (p.has_row_npast ? row_npast[row] : -1);
  if (pos < 0 || pos >= p.max_ctx) return;

  device const uint16_t* src = k_in + size_t(t) * size_t(p.ldk);
  device uint16_t* dst = k_cache + (size_t(seq) * size_t(p.max_ctx) + size_t(pos)) * size_t(p.index_head_dim);
  const float inv_dim = 1.0f / float(p.index_head_dim);

  if (p.index_head_dim <= 256) {
    float vals[8];
    int cnt = 0;
    float s1 = 0.0f;
    for (int d = int(lane); d < p.index_head_dim; d += 32) {
      const float v = bf16_to_f32(src[d]);
      vals[cnt++] = v;
      s1 += v;
    }
    const float mean = simd_sum(s1) * inv_dim;
    float s2 = 0.0f;
    for (int i = 0; i < cnt; ++i) {
      const float diff = vals[i] - mean;
      s2 = fma(diff, diff, s2);
    }
    const float inv = rsqrt(simd_sum(s2) * inv_dim + p.eps);
    int idx = 0;
    for (int d = int(lane); d < p.index_head_dim; d += 32) {
      const float w = p.has_weight ? bf16_to_f32(weight[d]) : 1.0f;
      const float b = p.has_bias ? bf16_to_f32(bias[d]) : 0.0f;
      dst[d] = f32_to_bf16(fma((vals[idx++] - mean) * inv, w, b));
    }
    return;
  }

  float s1 = 0.0f;
  for (int d = int(lane); d < p.index_head_dim; d += 32) s1 += bf16_to_f32(src[d]);
  const float mean = simd_sum(s1) * inv_dim;
  float s2 = 0.0f;
  for (int d = int(lane); d < p.index_head_dim; d += 32) {
    const float diff = bf16_to_f32(src[d]) - mean;
    s2 = fma(diff, diff, s2);
  }
  const float inv = rsqrt(simd_sum(s2) * inv_dim + p.eps);
  for (int d = int(lane); d < p.index_head_dim; d += 32) {
    const float w = p.has_weight ? bf16_to_f32(weight[d]) : 1.0f;
    const float b = p.has_bias ? bf16_to_f32(bias[d]) : 0.0f;
    dst[d] = f32_to_bf16(fma((bf16_to_f32(src[d]) - mean) * inv, w, b));
  }
}

struct StoreKvFp16Params {
  uint64_t block_bytes;
  int32_t qkv_ld, k_off, v_off;
  int32_t num_blocks, layers, kv_layer, blocks_per_seq;
  int32_t kv_heads, head_dim, rows, tokens, max_seqs;
  int32_t has_tok_row, has_tok_pos, has_row_npast;
};

kernel void dsa_store_kv_fp16_k(device const uint16_t* qkv [[buffer(0)]],
                                device uint8_t* pool [[buffer(1)]],
                                device const int32_t* table [[buffer(2)]],
                                device const int32_t* tok_row [[buffer(3)]],
                                device const int32_t* tok_pos [[buffer(4)]],
                                device const int32_t* row_seq [[buffer(5)]],
                                device const int32_t* row_npast [[buffer(6)]],
                                constant StoreKvFp16Params& p [[buffer(7)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint2 bid [[threadgroup_position_in_grid]]) {
  const int t = int(bid.x);
  const int g = int(bid.y);
  if (t >= p.tokens || g >= p.kv_heads) return;
  const int row = p.has_tok_row ? tok_row[t] : t;
  if (row < 0 || row >= p.rows) return;
  const int seq = row_seq[row];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int pos = p.has_tok_pos ? tok_pos[t] : (p.has_row_npast ? row_npast[row] : -1);
  if (pos < 0) return;

  const int bidx = pos / 16;
  if (bidx >= p.blocks_per_seq) return;
  const int blk_id = table[(size_t(seq) * size_t(p.layers) + size_t(p.kv_layer)) * size_t(p.blocks_per_seq) + size_t(bidx)];
  if (blk_id < 0 || blk_id >= p.num_blocks) return;
  const int slot = pos % 16;

  device uint8_t* blk = pool + size_t(blk_id) * size_t(p.block_bytes);
  const size_t grp_bytes = size_t(p.head_dim) * 2u;
  device half* k_dst = reinterpret_cast<device half*>(blk + (size_t(g) * 16u + size_t(slot)) * grp_bytes);
  device half* v_dst = reinterpret_cast<device half*>(blk + (size_t(p.kv_heads + g) * 16u + size_t(slot)) * grp_bytes);

  device const uint16_t* qkv_row = qkv + size_t(t) * size_t(p.qkv_ld);
  device const uint16_t* k_src = qkv_row + p.k_off + g * p.head_dim;
  device const uint16_t* v_src = qkv_row + p.v_off + g * p.head_dim;

  for (int d = int(tid); d < p.head_dim; d += 256) {
    k_dst[d] = half(bf16_to_f32(k_src[d]));
    v_dst[d] = half(bf16_to_f32(v_src[d]));
  }
}

struct ScoreTopkParams {
  int32_t ldq, ldw, max_ctx, score_stride, rows, tokens, max_seqs;
  int32_t tok_offset, chunk_tokens, n_index_heads, index_head_dim, dsa_topk;
  int32_t has_tok_row, has_tok_pos, has_row_npast;
};

kernel void dsa_score_topk_k(device const uint16_t* q_idx [[buffer(0)]],
                             device const uint16_t* w_raw [[buffer(1)]],
                             device const uint16_t* k_cache [[buffer(2)]],
                             device uint32_t* scores_scratch [[buffer(3)]],
                             device int32_t* topk_pos [[buffer(4)]],
                             device int32_t* topk_cnt [[buffer(5)]],
                             device const int32_t* tok_row [[buffer(6)]],
                             device const int32_t* tok_pos [[buffer(7)]],
                             device const int32_t* row_seq [[buffer(8)]],
                             device const int32_t* row_npast [[buffer(9)]],
                             constant ScoreTopkParams& p [[buffer(10)]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint simd_lane [[thread_index_in_simdgroup]],
                             uint simd_id [[simdgroup_index_in_threadgroup]],
                             uint bid [[threadgroup_position_in_grid]]) {
  const int local_t = int(bid);
  const int t = p.tok_offset + local_t;
  if (local_t >= p.chunk_tokens || t >= p.tokens) return;

  device int32_t* out_pos = topk_pos + size_t(t) * size_t(p.dsa_topk);
  const int row = p.has_tok_row ? tok_row[t] : t;
  if (row < 0 || row >= p.rows) {
    if (tid == 0) topk_cnt[t] = 0;
    return;
  }
  const int seq = row_seq[row];
  if (seq < 0 || seq >= p.max_seqs) {
    if (tid == 0) topk_cnt[t] = 0;
    return;
  }
  const int pos = p.has_tok_pos ? tok_pos[t] : (p.has_row_npast ? row_npast[row] : -1);
  if (pos < 0) {
    if (tid == 0) topk_cnt[t] = 0;
    return;
  }

  const int L = min(pos + 1, p.max_ctx);
  if (L <= p.dsa_topk) {
    for (int s = int(tid); s < L; s += 256) out_pos[s] = s;
    if (tid == 0) topk_cnt[t] = L;
    return;
  }

  threadgroup float s_w[64];
  threadgroup float s_q[2048];
  threadgroup atomic_uint hist[256];
  threadgroup uint32_t s_chosen_b;
  threadgroup uint32_t s_above;
  threadgroup atomic_uint s_out_cnt;

  const float alpha_idx = rsqrt(float(p.n_index_heads * p.index_head_dim));
  device const uint16_t* w_row = w_raw + size_t(t) * size_t(p.ldw);
  if (int(tid) < p.n_index_heads && tid < 64u) {
    s_w[tid] = alpha_idx * bf16_to_f32(w_row[tid]);
  }
  const int q_elems = p.n_index_heads * p.index_head_dim;
  const bool q_in_smem = (q_elems <= 2048);
  const bool vec4 = ((p.index_head_dim & 3) == 0);
  device const uint16_t* q_row = q_idx + size_t(t) * size_t(p.ldq);
  if (q_in_smem) {
    if (vec4) {
      for (int i4 = int(tid) * 4; i4 < q_elems; i4 += 1024) {
        *reinterpret_cast<threadgroup float4*>(s_q + i4) =
            bf16_p4_to_f4(*reinterpret_cast<device const packed_ushort4*>(q_row + i4));
      }
    } else {
      for (int i = int(tid); i < q_elems; i += 256) s_q[i] = bf16_to_f32(q_row[i]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device const uint16_t* k_seq = k_cache + size_t(seq) * size_t(p.max_ctx) * size_t(p.index_head_dim);
  device uint32_t* sc_row = scores_scratch + size_t(local_t) * size_t(p.score_stride);

  if (vec4) {
    const int d4 = int(simd_lane) * 4;
    const bool act0 = (d4 < p.index_head_dim);
    const bool act1 = (d4 + 128 < p.index_head_dim);
    for (int s = int(simd_id); s < L; s += 8) {
      if (s == pos) {
        if (simd_lane == 0u) sc_row[s] = float_to_sortable_u32(INFINITY);
        continue;
      }
      device const uint16_t* kp = k_seq + size_t(s) * size_t(p.index_head_dim);
      const float4 k0 = act0 ? bf16_p4_to_f4(*reinterpret_cast<device const packed_ushort4*>(kp + d4)) : float4(0.0f);
      const float4 k1 =
          act1 ? bf16_p4_to_f4(*reinterpret_cast<device const packed_ushort4*>(kp + d4 + 128)) : float4(0.0f);

      float total_score = 0.0f;
      for (int h = 0; h < p.n_index_heads; ++h) {
        const int h_off = h * p.index_head_dim;
        float dot_v = 0.0f;
        if (act0) {
          const float4 q0 = q_in_smem
                                ? *reinterpret_cast<threadgroup const float4*>(s_q + h_off + d4)
                                : bf16_p4_to_f4(*reinterpret_cast<device const packed_ushort4*>(q_row + h_off + d4));
          dot_v = dot(q0, k0);
        }
        if (act1) {
          const float4 q1 =
              q_in_smem ? *reinterpret_cast<threadgroup const float4*>(s_q + h_off + d4 + 128)
                        : bf16_p4_to_f4(*reinterpret_cast<device const packed_ushort4*>(q_row + h_off + d4 + 128));
          dot_v += dot(q1, k1);
        }
        dot_v = simd_sum(dot_v);
        if (simd_lane == 0u) {
          const float wh = (h < 64) ? s_w[h] : (alpha_idx * bf16_to_f32(w_row[h]));
          total_score = fma(wh, max(0.0f, dot_v), total_score);
        }
      }
      if (simd_lane == 0u) {
        sc_row[s] = float_to_sortable_u32(total_score);
      }
    }
  } else {
    const int k_iters = (p.index_head_dim + 31) / 32;
    for (int s = int(simd_id); s < L; s += 8) {
      if (s == pos) {
        if (simd_lane == 0u) sc_row[s] = float_to_sortable_u32(INFINITY);
        continue;
      }
      device const uint16_t* kp = k_seq + size_t(s) * size_t(p.index_head_dim);
      float k_reg[8];
      for (int i = 0; i < k_iters && i < 8; ++i) {
        const int d = i * 32 + int(simd_lane);
        k_reg[i] = (d < p.index_head_dim) ? bf16_to_f32(kp[d]) : 0.0f;
      }

      float total_score = 0.0f;
      for (int h = 0; h < p.n_index_heads; ++h) {
        float dot_v = 0.0f;
        const int h_off = h * p.index_head_dim;
        for (int i = 0; i < k_iters && i < 8; ++i) {
          const int d = i * 32 + int(simd_lane);
          if (d < p.index_head_dim) {
            const float qv = q_in_smem ? s_q[h_off + d] : bf16_to_f32(q_row[h_off + d]);
            dot_v = fma(qv, k_reg[i], dot_v);
          }
        }
        dot_v = simd_sum(dot_v);
        if (simd_lane == 0u) {
          const float wh = (h < 64) ? s_w[h] : (alpha_idx * bf16_to_f32(w_row[h]));
          total_score = fma(wh, max(0.0f, dot_v), total_score);
        }
      }
      if (simd_lane == 0u) {
        sc_row[s] = float_to_sortable_u32(total_score);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  uint32_t prefix = 0u;
  uint32_t mask = 0u;
  int remaining = p.dsa_topk;

  for (int pass = 0; pass < 4; ++pass) {
    const uint shift = uint(24 - pass * 8);
    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int s = int(tid); s < L; s += 256) {
      const uint32_t key = sc_row[s];
      if ((key & mask) == prefix) {
        atomic_fetch_add_explicit(&hist[(key >> shift) & 0xffu], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
      uint32_t acc = 0u;
      uint32_t chosen = 0u;
      for (int b = 255; b >= 0; --b) {
        const uint32_t c = atomic_load_explicit(&hist[b], memory_order_relaxed);
        if (acc + c >= uint32_t(remaining)) {
          chosen = uint32_t(b);
          break;
        }
        acc += c;
      }
      s_chosen_b = chosen;
      s_above = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    prefix |= (s_chosen_b << shift);
    mask |= (0xffu << shift);
    remaining -= int(s_above);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint32_t threshold = prefix;
  if (tid == 0u) atomic_store_explicit(&s_out_cnt, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int s = int(tid); s < L; s += 256) {
    if (sc_row[s] > threshold) {
      const uint32_t idx = atomic_fetch_add_explicit(&s_out_cnt, 1u, memory_order_relaxed);
      if (idx < uint32_t(p.dsa_topk)) out_pos[idx] = s;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int s = int(tid); s < L; s += 256) {
    if (sc_row[s] == threshold) {
      const uint32_t idx = atomic_fetch_add_explicit(&s_out_cnt, 1u, memory_order_relaxed);
      if (idx < uint32_t(p.dsa_topk)) out_pos[idx] = s;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    const uint32_t cnt = atomic_load_explicit(&s_out_cnt, memory_order_relaxed);
    topk_cnt[t] = (cnt < uint32_t(p.dsa_topk)) ? int32_t(cnt) : p.dsa_topk;
  }
}

struct SparseAttnFp16Params {
  uint64_t block_bytes;
  int32_t qkv_ld, num_blocks, layers, kv_layer, blocks_per_seq;
  int32_t heads, kv_heads, head_dim, out_ld, rows, tokens, max_seqs, dsa_topk, has_tok_row, start_token;
  float score_scale;
};

kernel void dsa_sparse_attn_fp16_k(device const uint16_t* qkv [[buffer(0)]],
                                   device const uint8_t* pool [[buffer(1)]],
                                   device const int32_t* table [[buffer(2)]],
                                   device const int32_t* topk_pos [[buffer(3)]],
                                   device const int32_t* topk_cnt [[buffer(4)]],
                                   device uint16_t* out [[buffer(5)]],
                                   device const int32_t* tok_row [[buffer(6)]],
                                   device const int32_t* row_seq [[buffer(7)]],
                                   constant SparseAttnFp16Params& p [[buffer(8)]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint simd_lane [[thread_index_in_simdgroup]],
                                   uint simd_id [[simdgroup_index_in_threadgroup]],
                                   uint2 bid [[threadgroup_position_in_grid]]) {
  const int h = int(bid.x);
  const int t = p.start_token + int(bid.y);
  if (h >= p.heads || t >= p.tokens) return;

  const int row = p.has_tok_row ? tok_row[t] : t;
  if (row < 0 || row >= p.rows) return;
  const int seq = row_seq[row];
  if (seq < 0 || seq >= p.max_seqs) return;

  const int cnt = topk_cnt[t];
  if (cnt <= 0) {
    device uint16_t* o_dst = out + size_t(t) * size_t(p.out_ld) + size_t(h * p.head_dim);
    for (int d = int(tid); d < p.head_dim; d += 256) o_dst[d] = 0;
    return;
  }

  threadgroup float q_s[256];
  threadgroup float warp_m[8];
  threadgroup float warp_l[8];
  threadgroup float warp_o[8][256];

  device const uint16_t* q_src = qkv + size_t(t) * size_t(p.qkv_ld) + size_t(h * p.head_dim);
  if (int(tid) < p.head_dim) q_s[tid] = bf16_to_f32(q_src[tid]) * p.score_scale;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int g = h / (p.heads / p.kv_heads);
  device const int32_t* pos_list = topk_pos + size_t(t) * size_t(p.dsa_topk);
  const size_t grp_bytes = size_t(p.head_dim) * 2u;

  float m_w = -INFINITY;
  float l_w = 0.0f;

  if ((p.head_dim & 3) == 0) {
    const int d4 = int(simd_lane) * 4;
    const bool act0 = (d4 < p.head_dim);
    const bool act1 = (d4 + 128 < p.head_dim);
    const float4 q0 = act0 ? *reinterpret_cast<threadgroup const float4*>(q_s + d4) : float4(0.0f);
    const float4 q1 = act1 ? *reinterpret_cast<threadgroup const float4*>(q_s + d4 + 128) : float4(0.0f);
    float4 o0 = float4(0.0f);
    float4 o1 = float4(0.0f);

    for (int idx = int(simd_id); idx < cnt; idx += 8) {
      const int pos = pos_list[idx];
      if (pos < 0) continue;
      const int bidx = pos / 16;
      if (bidx >= p.blocks_per_seq) continue;
      const int blk_id =
          table[(size_t(seq) * size_t(p.layers) + size_t(p.kv_layer)) * size_t(p.blocks_per_seq) + size_t(bidx)];
      if (blk_id < 0 || blk_id >= p.num_blocks) continue;
      const int slot = pos % 16;

      device const uint8_t* blk = pool + size_t(blk_id) * size_t(p.block_bytes);
      device const half* kp = reinterpret_cast<device const half*>(blk + (size_t(g) * 16u + size_t(slot)) * grp_bytes);
      device const half* vp =
          reinterpret_cast<device const half*>(blk + (size_t(p.kv_heads + g) * 16u + size_t(slot)) * grp_bytes);

      float dot_v = 0.0f;
      if (act0) dot_v = dot(q0, float4(*reinterpret_cast<device const half4*>(kp + d4)));
      if (act1) dot_v += dot(q1, float4(*reinterpret_cast<device const half4*>(kp + d4 + 128)));
      const float sc = simd_sum(dot_v);
      const float m_new = max(m_w, sc);
      const float alpha = (m_w == -INFINITY) ? 0.0f : exp(m_w - m_new);
      const float pv = exp(sc - m_new);
      l_w = l_w * alpha + pv;
      m_w = m_new;

      if (act0) o0 = fma(pv, float4(*reinterpret_cast<device const half4*>(vp + d4)), o0 * alpha);
      if (act1) o1 = fma(pv, float4(*reinterpret_cast<device const half4*>(vp + d4 + 128)), o1 * alpha);
    }

    if (simd_lane == 0u) {
      warp_m[simd_id] = m_w;
      warp_l[simd_id] = l_w;
    }
    if (act0) *reinterpret_cast<threadgroup float4*>(&warp_o[simd_id][d4]) = o0;
    if (act1) *reinterpret_cast<threadgroup float4*>(&warp_o[simd_id][d4 + 128]) = o1;
  } else {
    const int d_base = int(simd_lane) * 8;
    const bool lane_active = (d_base < p.head_dim);
    float o_w[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int idx = int(simd_id); idx < cnt; idx += 8) {
      const int pos = pos_list[idx];
      if (pos < 0) continue;
      const int bidx = pos / 16;
      if (bidx >= p.blocks_per_seq) continue;
      const int blk_id =
          table[(size_t(seq) * size_t(p.layers) + size_t(p.kv_layer)) * size_t(p.blocks_per_seq) + size_t(bidx)];
      if (blk_id < 0 || blk_id >= p.num_blocks) continue;
      const int slot = pos % 16;

      device const uint8_t* blk = pool + size_t(blk_id) * size_t(p.block_bytes);
      device const half* kp = reinterpret_cast<device const half*>(blk + (size_t(g) * 16u + size_t(slot)) * grp_bytes);
      device const half* vp =
          reinterpret_cast<device const half*>(blk + (size_t(p.kv_heads + g) * 16u + size_t(slot)) * grp_bytes);

      float dot_v = 0.0f;
      if (lane_active) {
        for (int i = 0; i < 8 && d_base + i < p.head_dim; ++i) {
          dot_v = fma(q_s[d_base + i], float(kp[d_base + i]), dot_v);
        }
      }
      const float sc = simd_sum(dot_v);
      const float m_new = max(m_w, sc);
      const float alpha = (m_w == -INFINITY) ? 0.0f : exp(m_w - m_new);
      const float pv = exp(sc - m_new);
      l_w = l_w * alpha + pv;
      m_w = m_new;

      if (lane_active) {
        for (int i = 0; i < 8 && d_base + i < p.head_dim; ++i) {
          o_w[i] = fma(pv, float(vp[d_base + i]), o_w[i] * alpha);
        }
      }
    }

    if (simd_lane == 0u) {
      warp_m[simd_id] = m_w;
      warp_l[simd_id] = l_w;
    }
    if (lane_active) {
      for (int i = 0; i < 8 && d_base + i < p.head_dim; ++i) warp_o[simd_id][d_base + i] = o_w[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (int(tid) < p.head_dim) {
    float g_m = -INFINITY;
    for (int w = 0; w < 8; ++w) g_m = max(g_m, warp_m[w]);
    float g_l = 0.0f;
    float g_o = 0.0f;
    for (int w = 0; w < 8; ++w) {
      if (warp_l[w] > 0.0f) {
        const float sw = exp(warp_m[w] - g_m);
        g_l = fma(warp_l[w], sw, g_l);
        g_o = fma(warp_o[w][tid], sw, g_o);
      }
    }
    const float out_val = (g_l > 0.0f) ? (g_o / g_l) : 0.0f;
    out[size_t(t) * size_t(p.out_ld) + size_t(h * p.head_dim + int(tid))] = f32_to_bf16(out_val);
  }
}

// Grouped 4-head MQA/GQA sparse attention over paged FP16 KV cache (head_dim <= 256, head_dim % 4 == 0).
// Loads each K and V half4 ONCE and reuses across up to 4 Q heads sharing the same KV head (4x less KV bandwidth).
// Grid: (kv_heads * div_up(heads / kv_heads, 4), tokens), TG: 256.
kernel void dsa_sparse_attn_fp16_g4_k(device const uint16_t* qkv [[buffer(0)]],
                                      device const uint8_t* pool [[buffer(1)]],
                                      device const int32_t* table [[buffer(2)]],
                                      device const int32_t* topk_pos [[buffer(3)]],
                                      device const int32_t* topk_cnt [[buffer(4)]],
                                      device uint16_t* out [[buffer(5)]],
                                      device const int32_t* tok_row [[buffer(6)]],
                                      device const int32_t* row_seq [[buffer(7)]],
                                      constant SparseAttnFp16Params& p [[buffer(8)]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint simd_lane [[thread_index_in_simdgroup]],
                                      uint simd_id [[simdgroup_index_in_threadgroup]],
                                      uint2 bid [[threadgroup_position_in_grid]]) {
  const int gqa_ratio = p.heads / p.kv_heads;
  const int groups_per_kv = (gqa_ratio + 3) >> 2;
  const int g = int(bid.x) / groups_per_kv;
  const int h_sub = (int(bid.x) % groups_per_kv) * 4;
  const int h_base = g * gqa_ratio + h_sub;
  const int nh = min(4, gqa_ratio - h_sub);
  const int t = p.start_token + int(bid.y);
  if (g >= p.kv_heads || nh <= 0 || t >= p.tokens) return;

  const int row = p.has_tok_row ? tok_row[t] : t;
  if (row < 0 || row >= p.rows) return;
  const int seq = row_seq[row];
  if (seq < 0 || seq >= p.max_seqs) return;

  const int cnt = topk_cnt[t];
  if (cnt <= 0) {
    for (int hi = 0; hi < nh; ++hi) {
      device uint16_t* o_dst = out + size_t(t) * size_t(p.out_ld) + size_t((h_base + hi) * p.head_dim);
      for (int d = int(tid); d < p.head_dim; d += 256) o_dst[d] = 0;
    }
    return;
  }

  const int d4 = int(simd_lane) * 4;
  const bool act0 = (d4 < p.head_dim);
  const bool act1 = (d4 + 128 < p.head_dim);
  float4 q0_r[4];
  float4 q1_r[4];
  float m_w[4];
  float l_w[4];
  float4 o0_w[4];
  float4 o1_w[4];
  #pragma unroll
  for (int hi = 0; hi < 4; ++hi) {
    if (hi < nh) {
      device const uint16_t* q_src =
          qkv + size_t(t) * size_t(p.qkv_ld) + size_t((h_base + hi) * p.head_dim);
      q0_r[hi] = act0 ? (bf16_p4_to_f4(*reinterpret_cast<device const packed_ushort4*>(q_src + d4)) * p.score_scale)
                      : float4(0.0f);
      q1_r[hi] =
          act1 ? (bf16_p4_to_f4(*reinterpret_cast<device const packed_ushort4*>(q_src + d4 + 128)) * p.score_scale)
               : float4(0.0f);
    } else {
      q0_r[hi] = float4(0.0f);
      q1_r[hi] = float4(0.0f);
    }
    m_w[hi] = -INFINITY;
    l_w[hi] = 0.0f;
    o0_w[hi] = float4(0.0f);
    o1_w[hi] = float4(0.0f);
  }

  device const int32_t* pos_list = topk_pos + size_t(t) * size_t(p.dsa_topk);
  const size_t grp_bytes = size_t(p.head_dim) * 2u;

  for (int idx = int(simd_id); idx < cnt; idx += 8) {
    const int pos = pos_list[idx];
    if (pos < 0) continue;
    const int bidx = pos / 16;
    if (bidx >= p.blocks_per_seq) continue;
    const int blk_id =
        table[(size_t(seq) * size_t(p.layers) + size_t(p.kv_layer)) * size_t(p.blocks_per_seq) + size_t(bidx)];
    if (blk_id < 0 || blk_id >= p.num_blocks) continue;
    const int slot = pos % 16;

    device const uint8_t* blk = pool + size_t(blk_id) * size_t(p.block_bytes);
    device const half* kp = reinterpret_cast<device const half*>(blk + (size_t(g) * 16u + size_t(slot)) * grp_bytes);
    device const half* vp =
        reinterpret_cast<device const half*>(blk + (size_t(p.kv_heads + g) * 16u + size_t(slot)) * grp_bytes);

    const float4 k0 = act0 ? float4(*reinterpret_cast<device const half4*>(kp + d4)) : float4(0.0f);
    const float4 k1 = act1 ? float4(*reinterpret_cast<device const half4*>(kp + d4 + 128)) : float4(0.0f);
    const float4 v0 = act0 ? float4(*reinterpret_cast<device const half4*>(vp + d4)) : float4(0.0f);
    const float4 v1 = act1 ? float4(*reinterpret_cast<device const half4*>(vp + d4 + 128)) : float4(0.0f);

    #pragma unroll
    for (int hi = 0; hi < 4; ++hi) {
      if (hi >= nh) break;
      float dot_v = 0.0f;
      if (act0) dot_v = dot(q0_r[hi], k0);
      if (act1) dot_v += dot(q1_r[hi], k1);
      const float sc = simd_sum(dot_v);
      const float m_new = max(m_w[hi], sc);
      const float alpha = (m_w[hi] == -INFINITY) ? 0.0f : exp(m_w[hi] - m_new);
      const float pv = exp(sc - m_new);
      l_w[hi] = l_w[hi] * alpha + pv;
      m_w[hi] = m_new;
      if (act0) o0_w[hi] = fma(pv, v0, o0_w[hi] * alpha);
      if (act1) o1_w[hi] = fma(pv, v1, o1_w[hi] * alpha);
    }
  }

  threadgroup float warp_m[8];
  threadgroup float warp_l[8];
  threadgroup float warp_o[8][256];

  for (int hi = 0; hi < nh; ++hi) {
    if (simd_lane == 0u) {
      warp_m[simd_id] = m_w[hi];
      warp_l[simd_id] = l_w[hi];
    }
    if (act0) *reinterpret_cast<threadgroup float4*>(&warp_o[simd_id][d4]) = o0_w[hi];
    if (act1) *reinterpret_cast<threadgroup float4*>(&warp_o[simd_id][d4 + 128]) = o1_w[hi];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (int(tid) < p.head_dim) {
      float g_m = -INFINITY;
      for (int w = 0; w < 8; ++w) g_m = max(g_m, warp_m[w]);
      float g_l = 0.0f;
      float g_o = 0.0f;
      for (int w = 0; w < 8; ++w) {
        if (warp_l[w] > 0.0f) {
          const float sw = exp(warp_m[w] - g_m);
          g_l = fma(warp_l[w], sw, g_l);
          g_o = fma(warp_o[w][tid], sw, g_o);
        }
      }
      const float out_val = (g_l > 0.0f) ? (g_o / g_l) : 0.0f;
      out[size_t(t) * size_t(p.out_ld) + size_t((h_base + hi) * p.head_dim + int(tid))] = f32_to_bf16(out_val);
    }
    if (hi + 1 < nh) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ---- All-codec KV quantization helpers (bit-exact match with metal_attn_gdn.cpp / kv_kernel.h) ----
inline float dsa_kv_exp2i(int e) { return as_type<float>(uint32_t(e + 127) << 23); }

inline uint32_t dsa_kv_m3_encode(float v, int bias, uint32_t max_code) {
  const uint32_t u = as_type<uint32_t>(v);
  int e = int(u >> 23) - 127;
  if (e < 1 - bias) e = 1 - bias;
  const float m = rint(v * dsa_kv_exp2i(3 - e));
  const int code = ((e + bias - 1) << 3) + int(m);
  return code > int(max_code) ? max_code : uint32_t(code);
}

inline float dsa_kv_m3_decode(uint32_t code, int bias) {
  const int field = int(code >> 3), m = int(code & 7u);
  const float v = float(field == 0 ? m : 8 + m);
  return v * dsa_kv_exp2i((field == 0 ? 1 : field) - bias - 3);
}

inline uint32_t dsa_kv_e5m3_encode(float v) { return dsa_kv_m3_encode(v, 19, 0xffu); }
inline float dsa_kv_e5m3_decode(uint32_t b) { return dsa_kv_m3_decode(b, 19); }
inline uint32_t dsa_kv_e4m3_encode(float v) { return dsa_kv_m3_encode(v, 7, 0x7eu); }
inline float dsa_kv_e4m3_decode(uint32_t b) { return dsa_kv_m3_decode(b & 0x7fu, 7); }

inline uint32_t dsa_kv_e2m1_encode(float a) {
  if (a > 5.0f) return 7u;
  if (a < 2.0f) return uint32_t(rint(a * 2.0f));
  if (a < 4.0f) return 4u + uint32_t(rint(a - 2.0f));
  return 6u;
}

inline float dsa_kv_e2m1_decode(uint32_t c) {
  const uint32_t k = c & 7u;
  const float v = k < 4u ? float(k) * 0.5f : (k < 6u ? float(k - 2u) : float(2u * k - 8u));
  return (c & 8u) ? -v : v;
}

inline uint32_t dsa_kv_int4_encode(float x, float scale) {
  if (scale == 0.0f) return 0u;
  float q = clamp(rint(x / scale), -7.0f, 7.0f);
  return uint32_t(int(q)) & 15u;
}

inline float dsa_kv_int4_decode(uint32_t c) { return float(int(c ^ 8u) - 8); }

inline uint32_t dsa_kv_nvfp4_encode(float x, float scale) {
  const uint32_t sign = (as_type<uint32_t>(x) >> 31) << 3;
  return sign | (scale == 0.0f ? 0u : dsa_kv_e2m1_encode(fabs(x) / scale));
}

inline float dsa_kv_fwht32(float x, int ci) {
  const uint32_t h = uint32_t(ci) * 2654435761u;
  if (h & 0x80000000u) x = -x;
  for (uint q = 1; q < 32; q <<= 1) {
    const float other = simd_shuffle_xor(x, q);
    x = (ci & int(q)) ? (other - x) : (x + other);
  }
  return x * 0.1767766952966369f;
}

inline float dsa_kv_run16_max(float a) {
  for (uint q = 1; q < 16; q <<= 1) a = max(a, simd_shuffle_xor(a, q));
  return a;
}

inline float dsa_kv_run16_sum(float e) {
  for (uint q = 1; q < 16; q <<= 1) e += simd_shuffle_xor(e, q);
  return e;
}

struct DsaKvPlace {
  size_t codes;
  size_t bytes;
  size_t f32;
};

inline DsaKvPlace dsa_kv_place(int kv_heads, int k_code_b, int v_code_b, int k_scale_b, int v_scale_b, int k_f32_b,
                               int v_f32_b, bool is_v, int g, int slot) {
  const size_t n = size_t(kv_heads) * 16u;
  const size_t i = size_t(g) * 16u + size_t(slot);
  const size_t codes_end = n * size_t(k_code_b + v_code_b);
  const size_t bytes_end = codes_end + n * size_t(k_scale_b + v_scale_b);
  DsaKvPlace pl;
  pl.codes = is_v ? (n * size_t(k_code_b) + i * size_t(v_code_b)) : (i * size_t(k_code_b));
  pl.bytes = codes_end + (is_v ? (n * size_t(k_scale_b) + i * size_t(v_scale_b)) : (i * size_t(k_scale_b)));
  pl.f32 = bytes_end + (is_v ? (n * size_t(k_f32_b) + i * size_t(v_f32_b)) : (i * size_t(k_f32_b)));
  return pl;
}

struct StoreKvCodecParams {
  uint64_t block_bytes;
  int32_t qkv_ld, k_off, v_off;
  int32_t num_blocks, layers, kv_layer, blocks_per_seq;
  int32_t kv_heads, head_dim, rows, tokens, max_seqs;
  int32_t has_tok_row, has_tok_pos, has_row_npast;
  int32_t k_part, v_part, use_pair_scales, use_hadamard;
  int32_t k_code_b, v_code_b, k_scale_b, v_scale_b, k_f32_b, v_f32_b;
};

kernel void dsa_store_kv_codec_k(device const uint16_t* qkv [[buffer(0)]],
                                 device uint8_t* pool [[buffer(1)]],
                                 device const int32_t* table [[buffer(2)]],
                                 device const int32_t* tok_row [[buffer(3)]],
                                 device const int32_t* tok_pos [[buffer(4)]],
                                 device const int32_t* row_seq [[buffer(5)]],
                                 device const int32_t* row_npast [[buffer(6)]],
                                 device const float* pair_scales [[buffer(7)]],
                                 constant StoreKvCodecParams& p [[buffer(8)]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint2 bid [[threadgroup_position_in_grid]]) {
  const int t = int(bid.x);
  const int g = int(bid.y);
  if (t >= p.tokens || g >= p.kv_heads) return;

  const int row = p.has_tok_row ? tok_row[t] : t;
  if (row < 0 || row >= p.rows) return;
  const int seq = row_seq[row];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int pos = p.has_tok_pos ? tok_pos[t] : (p.has_row_npast ? row_npast[row] : -1);
  if (pos < 0) return;

  const int bidx = pos / 16;
  if (bidx >= p.blocks_per_seq) return;
  const int blk_id =
      table[(size_t(seq) * size_t(p.layers) + size_t(p.kv_layer)) * size_t(p.blocks_per_seq) + size_t(bidx)];
  if (blk_id < 0 || blk_id >= p.num_blocks) return;

  const int d = p.head_dim;
  const int slot = pos % 16;
  device const uint16_t* row_ptr = qkv + size_t(t) * size_t(p.qkv_ld);
  device const uint16_t* k_src = row_ptr + p.k_off + g * d;
  device const uint16_t* v_src = row_ptr + p.v_off + g * d;

  float kx = int(tid) < d ? bf16_to_f32(k_src[tid]) : 0.0f;
  float vx = int(tid) < d ? bf16_to_f32(v_src[tid]) : 0.0f;
  if (int(tid) < d) {
    if (p.use_pair_scales) kx /= pair_scales[tid];
    if (p.use_hadamard) kx = dsa_kv_fwht32(kx, int(tid));
  }

  threadgroup float sk[8], sv[8];
  const uint warp = tid >> 5, lane = tid & 31u;
  const float km = simd_max(int(tid) < d ? fabs(kx) : 0.0f);
  const float vm = simd_max(int(tid) < d ? fabs(vx) : 0.0f);
  if (lane == 0u) { sk[warp] = km; sv[warp] = vm; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (warp == 0u) {
    float ak = lane < 8u ? sk[lane] : 0.0f;
    float av = lane < 8u ? sv[lane] : 0.0f;
    ak = simd_max(ak);
    av = simd_max(av);
    if (lane == 0u) { sk[0] = ak; sv[0] = av; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float k_gmax = sk[0];
  const float v_gmax = sv[0];

  if (int(tid) >= d) return;
  device uint8_t* bptr = pool + size_t(blk_id) * size_t(p.block_bytes);

  // Encode K
  {
    const DsaKvPlace pl =
        dsa_kv_place(p.kv_heads, p.k_code_b, p.v_code_b, p.k_scale_b, p.v_scale_b, p.k_f32_b, p.v_f32_b, false, g, slot);
    if (p.k_part == 0) {
      reinterpret_cast<device half*>(bptr + pl.codes)[tid] = half(kx);
    } else if (p.k_part == 1) {
      const float s = (k_gmax / 127.0f) < dsa_kv_exp2i(-126) ? 0.0f : (k_gmax / 127.0f);
      const int8_t q = s == 0.0f ? int8_t(0) : int8_t(clamp(rint(kx / s), -127.0f, 127.0f));
      bptr[pl.codes + tid] = uint8_t(q);
      if (tid == 0u) *reinterpret_cast<device float*>(bptr + pl.f32) = s;
    } else if (p.k_part == 2) {
      const float rmax = dsa_kv_run16_max(fabs(kx));
      const int b0 = int(dsa_kv_e5m3_encode(rmax / 7.0f));
      int best = b0;
      float best_err = -1.0f;
      for (int k = 1; k >= -8; --k) {
        const int b = b0 + k;
        const bool ok = (b >= 0 && b <= 255);
        const float sc = dsa_kv_e5m3_decode(uint32_t(ok ? b : 0));
        const float diff = kx - sc * dsa_kv_int4_decode(dsa_kv_int4_encode(kx, sc));
        const float err = dsa_kv_run16_sum(diff * diff);
        if (ok && (best_err < 0.0f || err < best_err)) { best = b; best_err = err; }
      }
      const uint32_t c = dsa_kv_int4_encode(kx, dsa_kv_e5m3_decode(uint32_t(best)));
      const uint32_t other = simd_shuffle_xor(c, 1);
      if ((tid & 1u) == 0u) bptr[pl.codes + (tid >> 1)] = uint8_t((c & 15u) | ((other & 15u) << 4));
      if ((tid & 15u) == 0u) bptr[pl.bytes + (tid >> 4)] = uint8_t(best);
    } else {
      const float gs_raw = k_gmax * (1.0f / 2688.0f);
      const float gs = gs_raw < dsa_kv_exp2i(-126) ? 0.0f : gs_raw;
      const float rmax = dsa_kv_run16_max(fabs(kx));
      const int b0 = gs == 0.0f ? 0 : int(dsa_kv_e4m3_encode(rmax / (6.0f * gs)));
      int best = b0;
      float best_err = -1.0f;
      for (int k = 1; k >= -8; --k) {
        const int b = b0 + k;
        const bool ok = (b >= 0 && b <= 0x7e);
        const float bsc = dsa_kv_e4m3_decode(uint32_t(ok ? b : 0));
        const float sc = bsc * gs;
        const float diff = kx - (dsa_kv_e2m1_decode(dsa_kv_nvfp4_encode(kx, sc)) * bsc) * gs;
        const float err = dsa_kv_run16_sum(diff * diff);
        if (ok && (best_err < 0.0f || err < best_err)) { best = b; best_err = err; }
      }
      if (gs == 0.0f) best = 0;
      const uint32_t c = dsa_kv_nvfp4_encode(kx, dsa_kv_e4m3_decode(uint32_t(best)) * gs);
      const uint32_t other = simd_shuffle_xor(c, 1);
      if ((tid & 1u) == 0u) bptr[pl.codes + (tid >> 1)] = uint8_t((c & 15u) | ((other & 15u) << 4));
      if ((tid & 15u) == 0u) bptr[pl.bytes + (tid >> 4)] = uint8_t(best);
      if (tid == 0u) *reinterpret_cast<device float*>(bptr + pl.f32) = gs;
    }
  }

  // Encode V
  {
    const DsaKvPlace pl =
        dsa_kv_place(p.kv_heads, p.k_code_b, p.v_code_b, p.k_scale_b, p.v_scale_b, p.k_f32_b, p.v_f32_b, true, g, slot);
    if (p.v_part == 0) {
      reinterpret_cast<device half*>(bptr + pl.codes)[tid] = half(vx);
    } else if (p.v_part == 1) {
      const float s = (v_gmax / 127.0f) < dsa_kv_exp2i(-126) ? 0.0f : (v_gmax / 127.0f);
      const int8_t q = s == 0.0f ? int8_t(0) : int8_t(clamp(rint(vx / s), -127.0f, 127.0f));
      bptr[pl.codes + tid] = uint8_t(q);
      if (tid == 0u) *reinterpret_cast<device float*>(bptr + pl.f32) = s;
    } else if (p.v_part == 2) {
      const float rmax = dsa_kv_run16_max(fabs(vx));
      const int b0 = int(dsa_kv_e5m3_encode(rmax / 7.0f));
      int best = b0;
      float best_err = -1.0f;
      for (int k = 1; k >= -8; --k) {
        const int b = b0 + k;
        const bool ok = (b >= 0 && b <= 255);
        const float sc = dsa_kv_e5m3_decode(uint32_t(ok ? b : 0));
        const float diff = vx - sc * dsa_kv_int4_decode(dsa_kv_int4_encode(vx, sc));
        const float err = dsa_kv_run16_sum(diff * diff);
        if (ok && (best_err < 0.0f || err < best_err)) { best = b; best_err = err; }
      }
      const uint32_t c = dsa_kv_int4_encode(vx, dsa_kv_e5m3_decode(uint32_t(best)));
      const uint32_t other = simd_shuffle_xor(c, 1);
      if ((tid & 1u) == 0u) bptr[pl.codes + (tid >> 1)] = uint8_t((c & 15u) | ((other & 15u) << 4));
      if ((tid & 15u) == 0u) bptr[pl.bytes + (tid >> 4)] = uint8_t(best);
    } else {
      const float gs_raw = v_gmax * (1.0f / 2688.0f);
      const float gs = gs_raw < dsa_kv_exp2i(-126) ? 0.0f : gs_raw;
      const float rmax = dsa_kv_run16_max(fabs(vx));
      const int b0 = gs == 0.0f ? 0 : int(dsa_kv_e4m3_encode(rmax / (6.0f * gs)));
      int best = b0;
      float best_err = -1.0f;
      for (int k = 1; k >= -8; --k) {
        const int b = b0 + k;
        const bool ok = (b >= 0 && b <= 0x7e);
        const float bsc = dsa_kv_e4m3_decode(uint32_t(ok ? b : 0));
        const float sc = bsc * gs;
        const float diff = vx - (dsa_kv_e2m1_decode(dsa_kv_nvfp4_encode(vx, sc)) * bsc) * gs;
        const float err = dsa_kv_run16_sum(diff * diff);
        if (ok && (best_err < 0.0f || err < best_err)) { best = b; best_err = err; }
      }
      if (gs == 0.0f) best = 0;
      const uint32_t c = dsa_kv_nvfp4_encode(vx, dsa_kv_e4m3_decode(uint32_t(best)) * gs);
      const uint32_t other = simd_shuffle_xor(c, 1);
      if ((tid & 1u) == 0u) bptr[pl.codes + (tid >> 1)] = uint8_t((c & 15u) | ((other & 15u) << 4));
      if ((tid & 15u) == 0u) bptr[pl.bytes + (tid >> 4)] = uint8_t(best);
      if (tid == 0u) *reinterpret_cast<device float*>(bptr + pl.f32) = gs;
    }
  }
}

struct SparseAttnCodecParams {
  uint64_t block_bytes;
  int32_t qkv_ld, num_blocks, layers, kv_layer, blocks_per_seq;
  int32_t heads, kv_heads, head_dim, out_ld, rows, tokens, max_seqs, dsa_topk, has_tok_row, start_token;
  float score_scale;
  int32_t k_part, v_part, use_pair_scales, use_hadamard;
  int32_t k_code_b, v_code_b, k_scale_b, v_scale_b, k_f32_b, v_f32_b;
};

inline void dsa_kv_decode8(device const uint8_t* bptr, DsaKvPlace pl, int part, int lane, thread float (&dst)[8]) {
  if (part == 0) {
    device const half* hp = reinterpret_cast<device const half*>(bptr + pl.codes) + lane * 8;
    const float4 lo = float4(*reinterpret_cast<device const half4*>(hp));
    const float4 hi = float4(*reinterpret_cast<device const half4*>(hp + 4));
    dst[0] = lo.x; dst[1] = lo.y; dst[2] = lo.z; dst[3] = lo.w;
    dst[4] = hi.x; dst[5] = hi.y; dst[6] = hi.z; dst[7] = hi.w;
  } else if (part == 1) {
    device const int8_t* qp = reinterpret_cast<device const int8_t*>(bptr + pl.codes) + lane * 8;
    for (int i = 0; i < 8; ++i) dst[i] = float(qp[i]);
  } else if (part == 2) {
    const uint32_t word = reinterpret_cast<device const uint32_t*>(bptr + pl.codes)[lane];
    const float sc = dsa_kv_e5m3_decode(uint32_t(bptr[pl.bytes + (lane >> 1)]));
    for (int i = 0; i < 8; ++i) dst[i] = dsa_kv_int4_decode((word >> (4 * i)) & 15u) * sc;
  } else {
    const uint32_t word = reinterpret_cast<device const uint32_t*>(bptr + pl.codes)[lane];
    const float sc = dsa_kv_e4m3_decode(uint32_t(bptr[pl.bytes + (lane >> 1)]));
    for (int i = 0; i < 8; ++i) dst[i] = dsa_kv_e2m1_decode((word >> (4 * i)) & 15u) * sc;
  }
}

kernel void dsa_sparse_attn_codec_k(device const uint16_t* qkv [[buffer(0)]],
                                    device const uint8_t* pool [[buffer(1)]],
                                    device const int32_t* table [[buffer(2)]],
                                    device const int32_t* topk_pos [[buffer(3)]],
                                    device const int32_t* topk_cnt [[buffer(4)]],
                                    device uint16_t* out [[buffer(5)]],
                                    device const int32_t* tok_row [[buffer(6)]],
                                    device const int32_t* row_seq [[buffer(7)]],
                                    device const float* pair_scales [[buffer(8)]],
                                    constant SparseAttnCodecParams& p [[buffer(9)]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint simd_lane [[thread_index_in_simdgroup]],
                                    uint simd_id [[simdgroup_index_in_threadgroup]],
                                    uint2 bid [[threadgroup_position_in_grid]]) {
  const int h = int(bid.x);
  const int t = p.start_token + int(bid.y);
  if (h >= p.heads || t >= p.tokens) return;

  const int row = p.has_tok_row ? tok_row[t] : t;
  if (row < 0 || row >= p.rows) return;
  const int seq = row_seq[row];
  if (seq < 0 || seq >= p.max_seqs) return;

  const int cnt = topk_cnt[t];
  if (cnt <= 0) {
    device uint16_t* o_dst = out + size_t(t) * size_t(p.out_ld) + size_t(h * p.head_dim);
    for (int d = int(tid); d < p.head_dim; d += 256) o_dst[d] = 0;
    return;
  }

  threadgroup float q_s[256];
  threadgroup float warp_m[8];
  threadgroup float warp_l[8];
  threadgroup float warp_o[8][256];

  device const uint16_t* q_src = qkv + size_t(t) * size_t(p.qkv_ld) + size_t(h * p.head_dim);
  float qv = (int(tid) < p.head_dim) ? (bf16_to_f32(q_src[tid]) * p.score_scale) : 0.0f;
  if (int(tid) < p.head_dim) {
    if (p.use_pair_scales) qv *= pair_scales[tid];
    if (p.use_hadamard) qv = dsa_kv_fwht32(qv, int(tid));
    q_s[tid] = qv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int g = h / (p.heads / p.kv_heads);
  device const int32_t* pos_list = topk_pos + size_t(t) * size_t(p.dsa_topk);
  const int d_base = int(simd_lane) * 8;
  const bool full_eight = (d_base + 8 <= p.head_dim);

  float m_w = -INFINITY;
  float l_w = 0.0f;
  float o_w[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  for (int idx = int(simd_id); idx < cnt; idx += 8) {
    const int pos = pos_list[idx];
    if (pos < 0) continue;
    const int bidx = pos / 16;
    if (bidx >= p.blocks_per_seq) continue;
    const int blk_id =
        table[(size_t(seq) * size_t(p.layers) + size_t(p.kv_layer)) * size_t(p.blocks_per_seq) + size_t(bidx)];
    if (blk_id < 0 || blk_id >= p.num_blocks) continue;
    const int slot = pos % 16;
    device const uint8_t* blk = pool + size_t(blk_id) * size_t(p.block_bytes);
    const DsaKvPlace kpl =
        dsa_kv_place(p.kv_heads, p.k_code_b, p.v_code_b, p.k_scale_b, p.v_scale_b, p.k_f32_b, p.v_f32_b, false, g, slot);
    const DsaKvPlace vpl =
        dsa_kv_place(p.kv_heads, p.k_code_b, p.v_code_b, p.k_scale_b, p.v_scale_b, p.k_f32_b, p.v_f32_b, true, g, slot);

    float dot = 0.0f;
    if (full_eight) {
      float kv_v[8];
      dsa_kv_decode8(blk, kpl, p.k_part, int(simd_lane), kv_v);
      for (int i = 0; i < 8; ++i) dot = fma(q_s[d_base + i], kv_v[i], dot);
    }
    float sc = simd_sum(dot);
    if (p.k_f32_b > 0) sc *= *reinterpret_cast<device const float*>(blk + kpl.f32);

    const float m_new = max(m_w, sc);
    const float alpha = (m_w == -INFINITY) ? 0.0f : exp(m_w - m_new);
    const float pv_base = exp(sc - m_new);
    l_w = l_w * alpha + pv_base;
    m_w = m_new;

    float pv = pv_base;
    if (p.v_f32_b > 0) pv *= *reinterpret_cast<device const float*>(blk + vpl.f32);
    if (full_eight) {
      float vv[8];
      dsa_kv_decode8(blk, vpl, p.v_part, int(simd_lane), vv);
      for (int i = 0; i < 8; ++i) o_w[i] = fma(pv, vv[i], o_w[i] * alpha);
    }
  }

  if (simd_lane == 0u) {
    warp_m[simd_id] = m_w;
    warp_l[simd_id] = l_w;
  }
  if (full_eight) {
    for (int i = 0; i < 8; ++i) warp_o[simd_id][d_base + i] = o_w[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (int(tid) < p.head_dim) {
    float g_m = -INFINITY;
    for (int w = 0; w < 8; ++w) g_m = max(g_m, warp_m[w]);
    float g_l = 0.0f;
    float g_o = 0.0f;
    for (int w = 0; w < 8; ++w) {
      if (warp_l[w] > 0.0f) {
        const float sw = exp(warp_m[w] - g_m);
        g_l = fma(warp_l[w], sw, g_l);
        g_o = fma(warp_o[w][tid], sw, g_o);
      }
    }
    const float out_val = (g_l > 0.0f) ? (g_o / g_l) : 0.0f;
    out[size_t(t) * size_t(p.out_ld) + size_t(h * p.head_dim + int(tid))] = f32_to_bf16(out_val);
  }
}
)msl";

bool fill_dsa_kv_codec(int codec, int head_dim, const float* pair_scales, int32_t* k_part, int32_t* v_part,
                       int32_t* use_pair, int32_t* use_had, int32_t* k_code_b, int32_t* v_code_b, int32_t* k_scale_b,
                       int32_t* v_scale_b, int32_t* k_f32_b, int32_t* v_f32_b) {
  int32_t kp = 0, vp = 0, up = 0, uh = 0;
  switch (codec) {
    case kKvFp16:
    case kKvPolicyFp16:       kp = 0; vp = 0; up = 0; uh = 0; break;
    case kKvFp16Int8Format:   kp = 0; vp = 1; up = 0; uh = 0; break;
    case kKvInt8PairFormat:   kp = 1; vp = 1; up = 1; uh = 0; break;
    case kKvFp16Int4sFormat:  kp = 0; vp = 2; up = 0; uh = 0; break;
    case kKvFp16Nvfp4sFormat: kp = 0; vp = 3; up = 0; uh = 0; break;
    case kKvInt4:             kp = 2; vp = 2; up = 1; uh = 0; break;
    case kKvNvfp4:            kp = 3; vp = 3; up = 1; uh = 0; break;
    case kKvTurboQuant:       kp = 2; vp = 2; up = 0; uh = 1; break;
    default:                  return false;
  }
  auto code_b = [&](int32_t pt) -> int32_t { return pt == 0 ? (head_dim * 2) : (pt == 1 ? head_dim : (head_dim / 2)); };
  auto scale_b = [&](int32_t pt) -> int32_t { return (pt >= 2) ? (head_dim / 16) : 0; };
  auto f32_b = [&](int32_t pt) -> int32_t { return (pt == 1 || pt == 3) ? 4 : 0; };
  *k_part = kp;
  *v_part = vp;
  *use_pair = (up && pair_scales != nullptr) ? 1 : 0;
  *use_had = uh;
  *k_code_b = code_b(kp);
  *v_code_b = code_b(vp);
  *k_scale_b = scale_b(kp);
  *v_scale_b = scale_b(vp);
  *k_f32_b = f32_b(kp);
  *v_f32_b = f32_b(vp);
  return true;
}

}  // namespace

Status nemochonk_dsa_store_k(backend::Stream& stream, const uint16_t* k_idx, int ldk, uint16_t* k_cache, int max_ctx,
                             const StepView& step, const SeqView& seqs, int index_head_dim) {
  if (step.tokens <= 0 || index_head_dim <= 0) return Status::ok();
  if (!k_idx || !k_cache || !step.row_seq || ldk < index_head_dim || max_ctx <= 0) {
    return invalid_argument("nemochonk_dsa_store_k: invalid arguments (ldk=%d d=%d max_ctx=%d)", ldk, index_head_dim,
                            max_ctx);
  }
  struct {
    int32_t ldk, max_ctx, rows, tokens, max_seqs, index_head_dim;
    int32_t has_tok_row, has_tok_pos, has_row_npast;
  } p{ldk,
      max_ctx,
      step.rows,
      step.tokens,
      seqs.max_seqs,
      index_head_dim,
      step.tok_row ? 1 : 0,
      step.tok_pos ? 1 : 0,
      step.row_npast ? 1 : 0};
  const void* dummy = step.row_seq;
  mtl::BufferArg bufs[6] = {
      {0, k_idx},
      {1, k_cache},
      {2, step.tok_row ? static_cast<const void*>(step.tok_row) : dummy},
      {3, step.tok_pos ? static_cast<const void*>(step.tok_pos) : dummy},
      {4, step.row_seq},
      {5, step.row_npast ? static_cast<const void*>(step.row_npast) : dummy},
  };
  mtl::BytesArg bytes[1] = {{6, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kDsaMsl;
  d.kernel_name = "dsa_store_k_k";
  d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(index_head_dim), 256u);
  d.grid[1] = static_cast<uint32_t>(step.tokens);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 6;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(stream, d);
}

Status nemochonk_dsa_layernorm_store_k(backend::Stream& stream, const uint16_t* k_in, int ldk,
                                       const uint16_t* weight, const uint16_t* bias, float eps, uint16_t* k_cache,
                                       int max_ctx, const StepView& step, const SeqView& seqs, int index_head_dim) {
  if (step.tokens <= 0 || index_head_dim <= 0) return Status::ok();
  if (!k_in || !k_cache || !step.row_seq || ldk < index_head_dim || max_ctx <= 0) {
    return invalid_argument("nemochonk_dsa_layernorm_store_k: invalid arguments (ldk=%d d=%d max_ctx=%d)", ldk,
                            index_head_dim, max_ctx);
  }
  struct {
    int32_t ldk, max_ctx, rows, tokens, max_seqs, index_head_dim;
    int32_t has_weight, has_bias, has_tok_row, has_tok_pos, has_row_npast;
    float eps;
  } p{ldk,
      max_ctx,
      step.rows,
      step.tokens,
      seqs.max_seqs,
      index_head_dim,
      weight ? 1 : 0,
      bias ? 1 : 0,
      step.tok_row ? 1 : 0,
      step.tok_pos ? 1 : 0,
      step.row_npast ? 1 : 0,
      eps};
  const void* dummy = step.row_seq;
  mtl::BufferArg bufs[8] = {
      {0, k_in},
      {1, weight ? static_cast<const void*>(weight) : dummy},
      {2, bias ? static_cast<const void*>(bias) : dummy},
      {3, k_cache},
      {4, step.tok_row ? static_cast<const void*>(step.tok_row) : dummy},
      {5, step.tok_pos ? static_cast<const void*>(step.tok_pos) : dummy},
      {6, step.row_seq},
      {7, step.row_npast ? static_cast<const void*>(step.row_npast) : dummy},
  };
  mtl::BytesArg bytes[1] = {{8, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kDsaMsl;
  d.kernel_name = "dsa_layernorm_store_k_k";
  d.grid[0] = static_cast<uint32_t>(step.tokens);
  d.tg[0] = 32;
  d.bufs = bufs;
  d.num_bufs = 8;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(stream, d);
}

Status nemochonk_dsa_store_kv(backend::Stream& stream, const uint16_t* qkv, int qkv_ld, int k_off, int v_off,
                              const KvView& kv, int kv_layer, const StepView& step, const SeqView& seqs,
                              const float* pair_scales) {
  if (step.tokens <= 0 || kv.heads <= 0 || kv.head_dim <= 0) return Status::ok();
  if (!qkv || !kv.pool || !kv.table || !step.row_seq || kv.head_dim > 256) {
    return invalid_argument("nemochonk_dsa_store_kv: invalid arguments (d=%d codec=%d)", kv.head_dim, kv.codec);
  }
  const void* dummy = step.row_seq;
  if (kv.codec == kKvFp16) {
    struct {
      uint64_t block_bytes;
      int32_t qkv_ld, k_off, v_off;
      int32_t num_blocks, layers, kv_layer, blocks_per_seq;
      int32_t kv_heads, head_dim, rows, tokens, max_seqs;
      int32_t has_tok_row, has_tok_pos, has_row_npast;
    } p{static_cast<uint64_t>(kv.block_bytes),
        qkv_ld,
        k_off,
        v_off,
        kv.num_blocks,
        kv.layers,
        kv_layer,
        kv.blocks_per_seq,
        kv.heads,
        kv.head_dim,
        step.rows,
        step.tokens,
        seqs.max_seqs,
        step.tok_row ? 1 : 0,
        step.tok_pos ? 1 : 0,
        step.row_npast ? 1 : 0};
    mtl::BufferArg bufs[7] = {
        {0, qkv},
        {1, kv.pool},
        {2, kv.table},
        {3, step.tok_row ? static_cast<const void*>(step.tok_row) : dummy},
        {4, step.tok_pos ? static_cast<const void*>(step.tok_pos) : dummy},
        {5, step.row_seq},
        {6, step.row_npast ? static_cast<const void*>(step.row_npast) : dummy},
    };
    mtl::BytesArg bytes[1] = {{7, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kDsaMsl;
    d.kernel_name = "dsa_store_kv_fp16_k";
    d.grid[0] = static_cast<uint32_t>(step.tokens);
    d.grid[1] = static_cast<uint32_t>(kv.heads);
    d.tg[0] = 256;
    d.bufs = bufs;
    d.num_bufs = 7;
    d.bytes = bytes;
    d.num_bytes = 1;
    return mtl::dispatch(stream, d);
  }
  if ((kv.head_dim & 31) != 0) {
    return invalid_argument("nemochonk_dsa_store_kv: compressed codec=%d requires head_dim multiple of 32 (got %d)",
                            kv.codec, kv.head_dim);
  }
  struct {
    uint64_t block_bytes;
    int32_t qkv_ld, k_off, v_off;
    int32_t num_blocks, layers, kv_layer, blocks_per_seq;
    int32_t kv_heads, head_dim, rows, tokens, max_seqs;
    int32_t has_tok_row, has_tok_pos, has_row_npast;
    int32_t k_part, v_part, use_pair_scales, use_hadamard;
    int32_t k_code_b, v_code_b, k_scale_b, v_scale_b, k_f32_b, v_f32_b;
  } p{};
  p.block_bytes = static_cast<uint64_t>(kv.block_bytes);
  p.qkv_ld = qkv_ld;
  p.k_off = k_off;
  p.v_off = v_off;
  p.num_blocks = kv.num_blocks;
  p.layers = kv.layers;
  p.kv_layer = kv_layer;
  p.blocks_per_seq = kv.blocks_per_seq;
  p.kv_heads = kv.heads;
  p.head_dim = kv.head_dim;
  p.rows = step.rows;
  p.tokens = step.tokens;
  p.max_seqs = seqs.max_seqs;
  p.has_tok_row = step.tok_row ? 1 : 0;
  p.has_tok_pos = step.tok_pos ? 1 : 0;
  p.has_row_npast = step.row_npast ? 1 : 0;
  if (!fill_dsa_kv_codec(kv.codec, kv.head_dim, pair_scales, &p.k_part, &p.v_part, &p.use_pair_scales, &p.use_hadamard,
                         &p.k_code_b, &p.v_code_b, &p.k_scale_b, &p.v_scale_b, &p.k_f32_b, &p.v_f32_b)) {
    return invalid_argument("nemochonk_dsa_store_kv: unsupported KV codec=%d", kv.codec);
  }
  mtl::BufferArg bufs[8] = {
      {0, qkv},
      {1, kv.pool},
      {2, kv.table},
      {3, step.tok_row ? static_cast<const void*>(step.tok_row) : dummy},
      {4, step.tok_pos ? static_cast<const void*>(step.tok_pos) : dummy},
      {5, step.row_seq},
      {6, step.row_npast ? static_cast<const void*>(step.row_npast) : dummy},
      {7, pair_scales ? static_cast<const void*>(pair_scales) : dummy},
  };
  mtl::BytesArg bytes[1] = {{8, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kDsaMsl;
  d.kernel_name = "dsa_store_kv_codec_k";
  d.grid[0] = static_cast<uint32_t>(step.tokens);
  d.grid[1] = static_cast<uint32_t>(kv.heads);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 8;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(stream, d);
}

Status nemochonk_dsa_store_kv_fp16(backend::Stream& stream, const uint16_t* qkv, int qkv_ld, int k_off, int v_off,
                                   const KvView& kv, int kv_layer, const StepView& step, const SeqView& seqs) {
  if (kv.codec != kKvFp16) {
    return invalid_argument("nemochonk_dsa_store_kv_fp16: non-FP16 codec=%d", kv.codec);
  }
  return nemochonk_dsa_store_kv(stream, qkv, qkv_ld, k_off, v_off, kv, kv_layer, step, seqs, nullptr);
}

Status nemochonk_dsa_score_topk(backend::Stream& stream, const uint16_t* q_idx, int ldq, const uint16_t* w_raw, int ldw,
                                const uint16_t* k_cache, int max_ctx, uint32_t* scores_scratch, int32_t* topk_pos,
                                int32_t* topk_cnt, const StepView& step, const SeqView& seqs, int tok_offset,
                                int chunk_tokens, int n_index_heads, int index_head_dim, int dsa_topk,
                                int score_stride) {
  if (chunk_tokens <= 0 || step.tokens <= 0) return Status::ok();
  if (!q_idx || !w_raw || !k_cache || !scores_scratch || !topk_pos || !topk_cnt || !step.row_seq || max_ctx <= 0 ||
      n_index_heads <= 0 || index_head_dim <= 0 || index_head_dim > 256 || dsa_topk <= 0 ||
      ldq < n_index_heads * index_head_dim || ldw < n_index_heads) {
    return invalid_argument("nemochonk_dsa_score_topk: invalid arguments (H=%d d=%d topk=%d max_ctx=%d)",
                            n_index_heads, index_head_dim, dsa_topk, max_ctx);
  }
  const int sc_stride = (score_stride > 0) ? score_stride : max_ctx;
  struct {
    int32_t ldq, ldw, max_ctx, score_stride, rows, tokens, max_seqs;
    int32_t tok_offset, chunk_tokens, n_index_heads, index_head_dim, dsa_topk;
    int32_t has_tok_row, has_tok_pos, has_row_npast;
  } p{ldq,
      ldw,
      max_ctx,
      sc_stride,
      step.rows,
      step.tokens,
      seqs.max_seqs,
      tok_offset,
      chunk_tokens,
      n_index_heads,
      index_head_dim,
      dsa_topk,
      step.tok_row ? 1 : 0,
      step.tok_pos ? 1 : 0,
      step.row_npast ? 1 : 0};
  const void* dummy = step.row_seq;
  mtl::BufferArg bufs[10] = {
      {0, q_idx},
      {1, w_raw},
      {2, k_cache},
      {3, scores_scratch},
      {4, topk_pos},
      {5, topk_cnt},
      {6, step.tok_row ? static_cast<const void*>(step.tok_row) : dummy},
      {7, step.tok_pos ? static_cast<const void*>(step.tok_pos) : dummy},
      {8, step.row_seq},
      {9, step.row_npast ? static_cast<const void*>(step.row_npast) : dummy},
  };
  mtl::BytesArg bytes[1] = {{10, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kDsaMsl;
  d.kernel_name = "dsa_score_topk_k";
  d.grid[0] = static_cast<uint32_t>(chunk_tokens);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 10;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(stream, d);
}

Status nemochonk_dsa_sparse_attn(backend::Stream& stream, const uint16_t* qkv, int qkv_ld, const KvView& kv,
                                 int kv_layer, const int32_t* topk_pos, const int32_t* topk_cnt, uint16_t* out,
                                 int out_ld, const StepView& step, const SeqView& seqs, int heads, int dsa_topk,
                                 float score_scale, int start_token, const float* pair_scales) {
  if (step.tokens <= 0 || heads <= 0) return Status::ok();
  if (start_token < 0) {
    return invalid_argument("nemochonk_dsa_sparse_attn: negative start_token=%d", start_token);
  }
  if (start_token >= step.tokens) return Status::ok();
  if (!qkv || !kv.pool || !kv.table || !topk_pos || !topk_cnt || !out || !step.row_seq || kv.head_dim <= 0 ||
      kv.head_dim > 256 || kv.heads <= 0 || (heads % kv.heads) != 0 || dsa_topk <= 0) {
    return invalid_argument("nemochonk_dsa_sparse_attn: invalid arguments (heads=%d kv_heads=%d d=%d codec=%d)", heads,
                            kv.heads, kv.head_dim, kv.codec);
  }
  const int active_tokens = step.tokens - start_token;
  const void* dummy = step.row_seq;
  if (kv.codec == kKvFp16) {
    struct {
      uint64_t block_bytes;
      int32_t qkv_ld, num_blocks, layers, kv_layer, blocks_per_seq;
      int32_t heads, kv_heads, head_dim, out_ld, rows, tokens, max_seqs, dsa_topk, has_tok_row, start_token;
      float score_scale;
    } p{static_cast<uint64_t>(kv.block_bytes),
        qkv_ld,
        kv.num_blocks,
        kv.layers,
        kv_layer,
        kv.blocks_per_seq,
        heads,
        kv.heads,
        kv.head_dim,
        out_ld,
        step.rows,
        step.tokens,
        seqs.max_seqs,
        dsa_topk,
        step.tok_row ? 1 : 0,
        start_token,
        score_scale};
    mtl::BufferArg bufs[8] = {
        {0, qkv},
        {1, kv.pool},
        {2, kv.table},
        {3, topk_pos},
        {4, topk_cnt},
        {5, out},
        {6, step.tok_row ? static_cast<const void*>(step.tok_row) : dummy},
        {7, step.row_seq},
    };
    mtl::BytesArg bytes[1] = {{8, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kDsaMsl;
    const int gqa_ratio = heads / kv.heads;
    const bool use_g4 = (active_tokens >= 4 && gqa_ratio >= 4 && (kv.head_dim & 3) == 0 && kv.head_dim <= 256);
    if (use_g4) {
      d.kernel_name = "dsa_sparse_attn_fp16_g4_k";
      d.grid[0] = static_cast<uint32_t>(kv.heads * ((gqa_ratio + 3) / 4));
    } else {
      d.kernel_name = "dsa_sparse_attn_fp16_k";
      d.grid[0] = static_cast<uint32_t>(heads);
    }
    d.grid[1] = static_cast<uint32_t>(active_tokens);
    d.tg[0] = 256;
    d.bufs = bufs;
    d.num_bufs = 8;
    d.bytes = bytes;
    d.num_bytes = 1;
    return mtl::dispatch(stream, d);
  }
  if ((kv.head_dim & 31) != 0) {
    return invalid_argument("nemochonk_dsa_sparse_attn: compressed codec=%d requires head_dim multiple of 32 (got %d)",
                            kv.codec, kv.head_dim);
  }
  struct {
    uint64_t block_bytes;
    int32_t qkv_ld, num_blocks, layers, kv_layer, blocks_per_seq;
    int32_t heads, kv_heads, head_dim, out_ld, rows, tokens, max_seqs, dsa_topk, has_tok_row, start_token;
    float score_scale;
    int32_t k_part, v_part, use_pair_scales, use_hadamard;
    int32_t k_code_b, v_code_b, k_scale_b, v_scale_b, k_f32_b, v_f32_b;
  } p{};
  p.block_bytes = static_cast<uint64_t>(kv.block_bytes);
  p.qkv_ld = qkv_ld;
  p.num_blocks = kv.num_blocks;
  p.layers = kv.layers;
  p.kv_layer = kv_layer;
  p.blocks_per_seq = kv.blocks_per_seq;
  p.heads = heads;
  p.kv_heads = kv.heads;
  p.head_dim = kv.head_dim;
  p.out_ld = out_ld;
  p.rows = step.rows;
  p.tokens = step.tokens;
  p.max_seqs = seqs.max_seqs;
  p.dsa_topk = dsa_topk;
  p.has_tok_row = step.tok_row ? 1 : 0;
  p.start_token = start_token;
  p.score_scale = score_scale;
  if (!fill_dsa_kv_codec(kv.codec, kv.head_dim, pair_scales, &p.k_part, &p.v_part, &p.use_pair_scales, &p.use_hadamard,
                         &p.k_code_b, &p.v_code_b, &p.k_scale_b, &p.v_scale_b, &p.k_f32_b, &p.v_f32_b)) {
    return invalid_argument("nemochonk_dsa_sparse_attn: unsupported KV codec=%d", kv.codec);
  }
  mtl::BufferArg bufs[9] = {
      {0, qkv},
      {1, kv.pool},
      {2, kv.table},
      {3, topk_pos},
      {4, topk_cnt},
      {5, out},
      {6, step.tok_row ? static_cast<const void*>(step.tok_row) : dummy},
      {7, step.row_seq},
      {8, pair_scales ? static_cast<const void*>(pair_scales) : dummy},
  };
  mtl::BytesArg bytes[1] = {{9, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kDsaMsl;
  d.kernel_name = "dsa_sparse_attn_codec_k";
  d.grid[0] = static_cast<uint32_t>(heads);
  d.grid[1] = static_cast<uint32_t>(active_tokens);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 9;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(stream, d);
}

Status nemochonk_dsa_sparse_attn_fp16(backend::Stream& stream, const uint16_t* qkv, int qkv_ld, const KvView& kv,
                                      int kv_layer, const int32_t* topk_pos, const int32_t* topk_cnt, uint16_t* out,
                                      int out_ld, const StepView& step, const SeqView& seqs, int heads, int dsa_topk,
                                      float score_scale, int start_token) {
  if (kv.codec != kKvFp16) {
    return invalid_argument("nemochonk_dsa_sparse_attn_fp16: non-FP16 codec=%d", kv.codec);
  }
  return nemochonk_dsa_sparse_attn(stream, qkv, qkv_ld, kv, kv_layer, topk_pos, topk_cnt, out, out_ld, step, seqs,
                                   heads, dsa_topk, score_scale, start_token, nullptr);
}

Status nemochonk_dsa_sparse_attn_fp16(backend::Stream& stream, const uint16_t* qkv, int qkv_ld, const KvView& kv,
                                      int kv_layer, const int32_t* topk_pos, const int32_t* topk_cnt, uint16_t* out,
                                      int out_ld, const StepView& step, const SeqView& seqs, int heads, int dsa_topk,
                                      float score_scale) {
  return nemochonk_dsa_sparse_attn_fp16(stream, qkv, qkv_ld, kv, kv_layer, topk_pos, topk_cnt, out, out_ld, step, seqs,
                                        heads, dsa_topk, score_scale, 0);
}

}  // namespace blocks
}  // namespace ts
