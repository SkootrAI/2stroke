// Apple Metal implementations of NemoChonk DSA (>2K sparse attention indexing) kernels.
#include "blocks/nemochonk_dsa.h"

#include <cstdint>

#include "backend/metal/metal_backend.h"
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
  int32_t ldq, ldw, max_ctx, rows, tokens, max_seqs;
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
  device uint32_t* sc_row = scores_scratch + size_t(local_t) * size_t(p.max_ctx);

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

// Grouped 4-head MQA/GQA sparse attention over paged FP16 KV cache (prefill, head_dim <= 128, head_dim % 4 == 0).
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
  const bool lane_active = (d4 < p.head_dim);
  float4 q_r[4];
  float m_w[4];
  float l_w[4];
  float4 o_w[4];
  #pragma unroll
  for (int hi = 0; hi < 4; ++hi) {
    if (hi < nh && lane_active) {
      device const uint16_t* q_src =
          qkv + size_t(t) * size_t(p.qkv_ld) + size_t((h_base + hi) * p.head_dim) + size_t(d4);
      q_r[hi] = bf16_p4_to_f4(*reinterpret_cast<device const packed_ushort4*>(q_src)) * p.score_scale;
    } else {
      q_r[hi] = float4(0.0f);
    }
    m_w[hi] = -INFINITY;
    l_w[hi] = 0.0f;
    o_w[hi] = float4(0.0f);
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

    const float4 k_v = lane_active ? float4(*reinterpret_cast<device const half4*>(kp + d4)) : float4(0.0f);
    const float4 v_v = lane_active ? float4(*reinterpret_cast<device const half4*>(vp + d4)) : float4(0.0f);

    #pragma unroll
    for (int hi = 0; hi < 4; ++hi) {
      if (hi >= nh) break;
      const float sc = simd_sum(dot(q_r[hi], k_v));
      const float m_new = max(m_w[hi], sc);
      const float alpha = (m_w[hi] == -INFINITY) ? 0.0f : exp(m_w[hi] - m_new);
      const float pv = exp(sc - m_new);
      l_w[hi] = l_w[hi] * alpha + pv;
      m_w[hi] = m_new;
      if (lane_active) o_w[hi] = fma(pv, v_v, o_w[hi] * alpha);
    }
  }

  threadgroup float warp_m[8];
  threadgroup float warp_l[8];
  threadgroup float warp_o[8][128];

  for (int hi = 0; hi < nh; ++hi) {
    if (simd_lane == 0u) {
      warp_m[simd_id] = m_w[hi];
      warp_l[simd_id] = l_w[hi];
    }
    if (lane_active) *reinterpret_cast<threadgroup float4*>(&warp_o[simd_id][d4]) = o_w[hi];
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
)msl";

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

Status nemochonk_dsa_store_kv_fp16(backend::Stream& stream, const uint16_t* qkv, int qkv_ld, int k_off, int v_off,
                                   const KvView& kv, int kv_layer, const StepView& step, const SeqView& seqs) {
  if (step.tokens <= 0 || kv.heads <= 0 || kv.head_dim <= 0) return Status::ok();
  if (!qkv || !kv.pool || !kv.table || !step.row_seq || kv.codec != kKvFp16) {
    return invalid_argument("nemochonk_dsa_store_kv_fp16: invalid arguments or non-FP16 codec=%d", kv.codec);
  }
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
  const void* dummy = step.row_seq;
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

Status nemochonk_dsa_score_topk(backend::Stream& stream, const uint16_t* q_idx, int ldq, const uint16_t* w_raw, int ldw,
                                const uint16_t* k_cache, int max_ctx, uint32_t* scores_scratch, int32_t* topk_pos,
                                int32_t* topk_cnt, const StepView& step, const SeqView& seqs, int tok_offset,
                                int chunk_tokens, int n_index_heads, int index_head_dim, int dsa_topk) {
  if (chunk_tokens <= 0 || step.tokens <= 0) return Status::ok();
  if (!q_idx || !w_raw || !k_cache || !scores_scratch || !topk_pos || !topk_cnt || !step.row_seq || max_ctx <= 0 ||
      n_index_heads <= 0 || index_head_dim <= 0 || index_head_dim > 256 || dsa_topk <= 0 ||
      ldq < n_index_heads * index_head_dim || ldw < n_index_heads) {
    return invalid_argument("nemochonk_dsa_score_topk: invalid arguments (H=%d d=%d topk=%d max_ctx=%d)",
                            n_index_heads, index_head_dim, dsa_topk, max_ctx);
  }
  struct {
    int32_t ldq, ldw, max_ctx, rows, tokens, max_seqs;
    int32_t tok_offset, chunk_tokens, n_index_heads, index_head_dim, dsa_topk;
    int32_t has_tok_row, has_tok_pos, has_row_npast;
  } p{ldq,
      ldw,
      max_ctx,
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

Status nemochonk_dsa_sparse_attn_fp16(backend::Stream& stream, const uint16_t* qkv, int qkv_ld, const KvView& kv,
                                      int kv_layer, const int32_t* topk_pos, const int32_t* topk_cnt, uint16_t* out,
                                      int out_ld, const StepView& step, const SeqView& seqs, int heads, int dsa_topk,
                                      float score_scale, int start_token) {
  if (step.tokens <= 0 || heads <= 0) return Status::ok();
  if (start_token < 0) {
    return invalid_argument("nemochonk_dsa_sparse_attn_fp16: negative start_token=%d", start_token);
  }
  if (start_token >= step.tokens) return Status::ok();
  if (!qkv || !kv.pool || !kv.table || !topk_pos || !topk_cnt || !out || !step.row_seq || kv.codec != kKvFp16 ||
      kv.head_dim <= 0 || kv.head_dim > 256 || kv.heads <= 0 || (heads % kv.heads) != 0 || dsa_topk <= 0) {
    return invalid_argument("nemochonk_dsa_sparse_attn_fp16: invalid arguments (heads=%d kv_heads=%d d=%d codec=%d)",
                            heads, kv.heads, kv.head_dim, kv.codec);
  }
  const int active_tokens = step.tokens - start_token;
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
  const void* dummy = step.row_seq;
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
  const bool use_g4 = (active_tokens >= 16 && gqa_ratio >= 4 && (kv.head_dim & 3) == 0 && kv.head_dim <= 128);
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

Status nemochonk_dsa_sparse_attn_fp16(backend::Stream& stream, const uint16_t* qkv, int qkv_ld, const KvView& kv,
                                      int kv_layer, const int32_t* topk_pos, const int32_t* topk_cnt, uint16_t* out,
                                      int out_ld, const StepView& step, const SeqView& seqs, int heads, int dsa_topk,
                                      float score_scale) {
  return nemochonk_dsa_sparse_attn_fp16(stream, qkv, qkv_ld, kv, kv_layer, topk_pos, topk_cnt, out, out_ld, step, seqs,
                                        heads, dsa_topk, score_scale, 0);
}

}  // namespace blocks
}  // namespace ts
