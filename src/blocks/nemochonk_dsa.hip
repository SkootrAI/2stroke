// Clean-room portable HIP/CUDA kernels for NemoChonk DSA (>2K sparse attention indexing).
#include "blocks/nemochonk_dsa.h"

#include <cmath>
#include <cstdint>

#include "blocks/block_device.h"
#include "blocks/kv.h"
#include "blocks/attn_kv.h"
#include "blocks/kv_kernel.h"
#include "blocks/wmma_f16.h"
#include "blocks/wmma_tile.h"

namespace ts {
namespace blocks {
namespace nemochonk_dsa_detail {

TS_DEVICE float load_bf16(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }

TS_DEVICE float unpack_bf16_lo(uint32_t w) { return __uint_as_float(w << 16); }
TS_DEVICE float unpack_bf16_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

TS_DEVICE float block_sum_256(float v, int tid, float* red) {
  const float wsum = ts_warp_sum(v);
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;
  if (lane == 0) red[warp] = wsum;
  ts_barrier();
  float total = 0.0f;
#pragma unroll
  for (int w = 0; w < 256 / TS_WARP_SIZE; ++w) total += red[w];
  ts_barrier();
  return total;
}

TS_DEVICE void unpack_f16x4(ts_u32x2 raw, float (&dst)[4]) {
  dst[0] = ts_half_to_float(ts_bit_cast<ts_half>(static_cast<uint16_t>(raw[0] & 0xffffu)));
  dst[1] = ts_half_to_float(ts_bit_cast<ts_half>(static_cast<uint16_t>(raw[0] >> 16)));
  dst[2] = ts_half_to_float(ts_bit_cast<ts_half>(static_cast<uint16_t>(raw[1] & 0xffffu)));
  dst[3] = ts_half_to_float(ts_bit_cast<ts_half>(static_cast<uint16_t>(raw[1] >> 16)));
}

TS_DEVICE void unpack_f16x8(ts_u32x4 raw, float (&dst)[8]) {
  const ts_half8 h = ts_bit_cast<ts_half8>(raw);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    dst[i] = ts_half_to_float(ts_bit_cast<ts_half>(h[i]));
  }
}

// Order-preserving float -> uint32_t mapping so f1 > f2 iff key1 > key2 (handles +INF/-INF).
TS_DEVICE uint32_t float_to_sortable_u32(float f) {
  const uint32_t bits = __float_as_uint(f);
  return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

TS_DEVICE bool resolve_tok_seq_pos(int t, const int32_t* tok_row, const int32_t* tok_pos, const int32_t* row_seq,
                                   const int32_t* row_npast, int rows, int max_seqs, int* out_seq, int* out_pos) {
  const int row = tok_row ? tok_row[t] : t;
  if (row < 0 || row >= rows) return false;
  const int seq = row_seq[row];
  if (seq < 0 || seq >= max_seqs) return false;
  const int pos = tok_pos ? tok_pos[t] : (row_npast ? row_npast[row] : -1);
  if (pos < 0) return false;
  *out_seq = seq;
  *out_pos = pos;
  return true;
}

// ---- 1. Store normalized indexer keys into per-layer k_cache ----
// Grid: (div_up(index_head_dim, 256), tokens), Block: 256.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) dsa_store_k_kernel(const uint16_t* k_idx, int ldk, uint16_t* k_cache, int max_ctx,
                                                        const int32_t* tok_row, const int32_t* tok_pos,
                                                        const int32_t* row_seq, const int32_t* row_npast, int rows,
                                                        int tokens, int max_seqs, int index_head_dim) {
  const int d = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  const int t = static_cast<int>(ts_block_y());
  if (d >= index_head_dim || t >= tokens) return;

  int seq = 0, pos = 0;
  if (!resolve_tok_seq_pos(t, tok_row, tok_pos, row_seq, row_npast, rows, max_seqs, &seq, &pos)) return;
  if (pos >= max_ctx) return;

  const size_t dst =
      (static_cast<size_t>(seq) * static_cast<size_t>(max_ctx) + static_cast<size_t>(pos)) *
          static_cast<size_t>(index_head_dim) +
      static_cast<size_t>(d);
  k_cache[dst] = k_idx[static_cast<size_t>(t) * static_cast<size_t>(ldk) + static_cast<size_t>(d)];
}

// ---- 1b. Fused LayerNorm + Store Indexer Keys into k_cache ----
// Fast path for index_head_dim == 128 (8-byte aligned): 1 warp per token, zero barriers/SMEM.
// Grid: (div_up(tokens, warps_per_block)), Block: (min(tokens, 8) * 32).
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) dsa_layernorm_store_k_d128_kernel(
    const uint16_t* wk_out, int ldk, const uint16_t* weight, const uint16_t* bias, uint16_t* k_cache, int max_ctx,
    const int32_t* tok_row, const int32_t* tok_pos, const int32_t* row_seq, const int32_t* row_npast, int rows,
    int tokens, int max_seqs, float eps) {
  const int warps_per_block = static_cast<int>(ts_block_dim_x()) / TS_WARP_SIZE;
  const int warp = static_cast<int>(ts_warp());
  const int lane = static_cast<int>(ts_lane());
  const int t = static_cast<int>(ts_block_x()) * warps_per_block + warp;
  if (t >= tokens) return;

  int seq = 0, pos = 0;
  if (!resolve_tok_seq_pos(t, tok_row, tok_pos, row_seq, row_npast, rows, max_seqs, &seq, &pos)) return;
  if (pos >= max_ctx) return;

  const uint16_t* x_row = wk_out + static_cast<size_t>(t) * static_cast<size_t>(ldk);
  const ts_u32x2 xv = reinterpret_cast<const ts_u32x2*>(x_row)[lane];
  const float v0 = unpack_bf16_lo(xv[0]);
  const float v1 = unpack_bf16_hi(xv[0]);
  const float v2 = unpack_bf16_lo(xv[1]);
  const float v3 = unpack_bf16_hi(xv[1]);

  constexpr float kInvDim = 1.0f / 128.0f;
  const float mean = ts_warp_sum((v0 + v1) + (v2 + v3)) * kInvDim;
  const float d0 = v0 - mean;
  const float d1 = v1 - mean;
  const float d2 = v2 - mean;
  const float d3 = v3 - mean;
  const float var = ts_warp_sum(fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)))) * kInvDim;
  const float inv = rsqrtf(var + eps);

  float w0 = 1.0f, w1 = 1.0f, w2 = 1.0f, w3 = 1.0f;
  if (weight) {
    if ((reinterpret_cast<uintptr_t>(weight) & 7u) == 0u) {
      const ts_u32x2 wv = reinterpret_cast<const ts_u32x2*>(weight)[lane];
      w0 = unpack_bf16_lo(wv[0]);
      w1 = unpack_bf16_hi(wv[0]);
      w2 = unpack_bf16_lo(wv[1]);
      w3 = unpack_bf16_hi(wv[1]);
    } else {
      const int d_base = lane * 4;
      w0 = load_bf16(weight[d_base + 0]);
      w1 = load_bf16(weight[d_base + 1]);
      w2 = load_bf16(weight[d_base + 2]);
      w3 = load_bf16(weight[d_base + 3]);
    }
  }

  float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
  if (bias) {
    if ((reinterpret_cast<uintptr_t>(bias) & 7u) == 0u) {
      const ts_u32x2 bv = reinterpret_cast<const ts_u32x2*>(bias)[lane];
      b0 = unpack_bf16_lo(bv[0]);
      b1 = unpack_bf16_hi(bv[0]);
      b2 = unpack_bf16_lo(bv[1]);
      b3 = unpack_bf16_hi(bv[1]);
    } else {
      const int d_base = lane * 4;
      b0 = load_bf16(bias[d_base + 0]);
      b1 = load_bf16(bias[d_base + 1]);
      b2 = load_bf16(bias[d_base + 2]);
      b3 = load_bf16(bias[d_base + 3]);
    }
  }

  const uint32_t o0 = dev::to_bf16(fmaf(d0 * inv, w0, b0)) | (dev::to_bf16(fmaf(d1 * inv, w1, b1)) << 16);
  const uint32_t o1 = dev::to_bf16(fmaf(d2 * inv, w2, b2)) | (dev::to_bf16(fmaf(d3 * inv, w3, b3)) << 16);

  uint16_t* dst_row =
      k_cache + (static_cast<size_t>(seq) * static_cast<size_t>(max_ctx) + static_cast<size_t>(pos)) * 128u;
  reinterpret_cast<ts_u32x2*>(dst_row)[lane] = ts_u32x2{o0, o1};
}

// ---- 1c. Multi-CTA fused dsa.wk BF16 GEMV + LayerNorm + Store Indexer Keys (d=128, tokens<=8) ----
// Grid: (128 / ROWS_PER_CTA), Block: 256 (8 warps).
// Phase 1: Each CTA computes ROWS_PER_CTA output rows of wk[128, width] * x[tokens, ldx] across all
// 256 threads (16-byte vectorized BF16 loads) and stores its BF16 results into tmp_buf[t, row].
// Phase 2: Last CTA to pass the agent-scoped atomic barrier resets done_cnt to 0, reads tmp_buf via
// L2-coherent loads (bypassing stale L1), applies LayerNorm, and writes directly to k_cache.
template <int B, int ROWS_PER_CTA>
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) dsa_wk_layernorm_store_k_d128_kernel(
    const uint16_t* wk, int width, const uint16_t* x, int ldx, const uint16_t* weight, const uint16_t* bias,
    uint16_t* k_cache, int max_ctx, uint16_t* tmp_buf, int ld_tmp, uint32_t* done_cnt, const int32_t* tok_row,
    const int32_t* tok_pos, const int32_t* row_seq, const int32_t* row_npast, int rows, int tokens, int max_seqs,
    float eps) {
  static_assert(TS_WARP_SIZE == 32, "dsa_wk_layernorm_store_k_d128_kernel requires 32-lane warps");
  static_assert(B >= 1 && B <= 8, "dsa_wk_layernorm_store_k_d128_kernel supports B in [1, 8]");
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = static_cast<int>(ts_warp());
  const int lane = static_cast<int>(ts_lane());
  const int row0 = static_cast<int>(ts_block_x()) * ROWS_PER_CTA;

  const uint16_t* w_row[ROWS_PER_CTA];
#pragma unroll
  for (int r = 0; r < ROWS_PER_CTA; ++r) {
    w_row[r] = wk + static_cast<size_t>(row0 + r) * static_cast<size_t>(width);
  }
  const uint16_t* x_row[B];
#pragma unroll
  for (int b = 0; b < B; ++b) {
    const int bb = (b < tokens) ? b : (tokens - 1);
    x_row[b] = x + static_cast<size_t>(bb) * static_cast<size_t>(ldx);
  }

  float acc[ROWS_PER_CTA][B];
#pragma unroll
  for (int r = 0; r < ROWS_PER_CTA; ++r) {
#pragma unroll
    for (int b = 0; b < B; ++b) {
      acc[r][b] = 0.0f;
    }
  }

  for (int k = tid * 8; k < width; k += 256 * 8) {
    float wf[ROWS_PER_CTA][8];
#pragma unroll
    for (int r = 0; r < ROWS_PER_CTA; ++r) {
      const ts_u32x4 wv = *reinterpret_cast<const ts_u32x4*>(w_row[r] + k);
      wf[r][0] = unpack_bf16_lo(wv[0]);
      wf[r][1] = unpack_bf16_hi(wv[0]);
      wf[r][2] = unpack_bf16_lo(wv[1]);
      wf[r][3] = unpack_bf16_hi(wv[1]);
      wf[r][4] = unpack_bf16_lo(wv[2]);
      wf[r][5] = unpack_bf16_hi(wv[2]);
      wf[r][6] = unpack_bf16_lo(wv[3]);
      wf[r][7] = unpack_bf16_hi(wv[3]);
    }
#pragma unroll
    for (int b = 0; b < B; ++b) {
      const ts_u32x4 xv = *reinterpret_cast<const ts_u32x4*>(x_row[b] + k);
      const float x0 = unpack_bf16_lo(xv[0]);
      const float x1 = unpack_bf16_hi(xv[0]);
      const float x2 = unpack_bf16_lo(xv[1]);
      const float x3 = unpack_bf16_hi(xv[1]);
      const float x4 = unpack_bf16_lo(xv[2]);
      const float x5 = unpack_bf16_hi(xv[2]);
      const float x6 = unpack_bf16_lo(xv[3]);
      const float x7 = unpack_bf16_hi(xv[3]);
#pragma unroll
      for (int r = 0; r < ROWS_PER_CTA; ++r) {
        acc[r][b] = fmaf(wf[r][0], x0,
                         fmaf(wf[r][1], x1,
                              fmaf(wf[r][2], x2,
                                   fmaf(wf[r][3], x3,
                                        fmaf(wf[r][4], x4,
                                             fmaf(wf[r][5], x5,
                                                  fmaf(wf[r][6], x6, fmaf(wf[r][7], x7, acc[r][b]))))))));
      }
    }
  }

  TS_SHARED float s_red[ROWS_PER_CTA][B][256 / TS_WARP_SIZE];
  TS_SHARED int s_is_last;

#pragma unroll
  for (int r = 0; r < ROWS_PER_CTA; ++r) {
#pragma unroll
    for (int b = 0; b < B; ++b) {
      const float ws = ts_warp_sum(acc[r][b]);
      if (lane == 0) s_red[r][b][warp] = ws;
    }
  }
  ts_barrier();

  if (tid < tokens) {
#pragma unroll
    for (int r = 0; r < ROWS_PER_CTA; ++r) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 256 / TS_WARP_SIZE; ++w) {
        sum += s_red[r][tid][w];
      }
      tmp_buf[static_cast<size_t>(tid) * static_cast<size_t>(ld_tmp) + static_cast<size_t>(row0 + r)] =
          static_cast<uint16_t>(dev::to_bf16(sum));
    }
  }

  ts_fence_device();
  ts_barrier();
  if (tid == 0) {
    const uint32_t old = ts_atomic_fetch_add_acq_rel(done_cnt, 1u);
    s_is_last = (old == static_cast<uint32_t>(ts_grid_dim_x()) - 1u) ? 1 : 0;
  }
  ts_barrier();
  if (!s_is_last) return;

  if (tid == 0) {
    *done_cnt = 0u;
  }
  ts_fence_agent_acquire();

  if (warp >= tokens) return;
  const int t = warp;
  int seq = 0, pos = 0;
  if (!resolve_tok_seq_pos(t, tok_row, tok_pos, row_seq, row_npast, rows, max_seqs, &seq, &pos)) return;
  if (pos >= max_ctx) return;

  const uint32_t* t_u32 =
      reinterpret_cast<const uint32_t*>(tmp_buf + static_cast<size_t>(t) * static_cast<size_t>(ld_tmp));
  const uint32_t u0 = ts_atomic_load_relaxed(t_u32 + lane * 2 + 0);
  const uint32_t u1 = ts_atomic_load_relaxed(t_u32 + lane * 2 + 1);
  const float v0 = unpack_bf16_lo(u0);
  const float v1 = unpack_bf16_hi(u0);
  const float v2 = unpack_bf16_lo(u1);
  const float v3 = unpack_bf16_hi(u1);

  constexpr float kInvDim = 1.0f / 128.0f;
  const float mean = ts_warp_sum((v0 + v1) + (v2 + v3)) * kInvDim;
  const float d0 = v0 - mean;
  const float d1 = v1 - mean;
  const float d2 = v2 - mean;
  const float d3 = v3 - mean;
  const float var = ts_warp_sum(fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)))) * kInvDim;
  const float inv = rsqrtf(var + eps);

  float w0 = 1.0f, w1 = 1.0f, w2 = 1.0f, w3 = 1.0f;
  if (weight) {
    if ((reinterpret_cast<uintptr_t>(weight) & 7u) == 0u) {
      const ts_u32x2 wv = reinterpret_cast<const ts_u32x2*>(weight)[lane];
      w0 = unpack_bf16_lo(wv[0]);
      w1 = unpack_bf16_hi(wv[0]);
      w2 = unpack_bf16_lo(wv[1]);
      w3 = unpack_bf16_hi(wv[1]);
    } else {
      const int d_base = lane * 4;
      w0 = load_bf16(weight[d_base + 0]);
      w1 = load_bf16(weight[d_base + 1]);
      w2 = load_bf16(weight[d_base + 2]);
      w3 = load_bf16(weight[d_base + 3]);
    }
  }

  float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
  if (bias) {
    if ((reinterpret_cast<uintptr_t>(bias) & 7u) == 0u) {
      const ts_u32x2 bv = reinterpret_cast<const ts_u32x2*>(bias)[lane];
      b0 = unpack_bf16_lo(bv[0]);
      b1 = unpack_bf16_hi(bv[0]);
      b2 = unpack_bf16_lo(bv[1]);
      b3 = unpack_bf16_hi(bv[1]);
    } else {
      const int d_base = lane * 4;
      b0 = load_bf16(bias[d_base + 0]);
      b1 = load_bf16(bias[d_base + 1]);
      b2 = load_bf16(bias[d_base + 2]);
      b3 = load_bf16(bias[d_base + 3]);
    }
  }

  const uint32_t o0 = dev::to_bf16(fmaf(d0 * inv, w0, b0)) | (dev::to_bf16(fmaf(d1 * inv, w1, b1)) << 16);
  const uint32_t o1 = dev::to_bf16(fmaf(d2 * inv, w2, b2)) | (dev::to_bf16(fmaf(d3 * inv, w3, b3)) << 16);

  uint16_t* dst_row =
      k_cache + (static_cast<size_t>(seq) * static_cast<size_t>(max_ctx) + static_cast<size_t>(pos)) * 128u;
  reinterpret_cast<ts_u32x2*>(dst_row)[lane] = ts_u32x2{o0, o1};
}

// General fused LayerNorm + Store Indexer Keys (arbitrary index_head_dim).
// Grid: (tokens), Block: 256.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) dsa_layernorm_store_k_kernel(
    const uint16_t* wk_out, int ldk, const uint16_t* weight, const uint16_t* bias, uint16_t* k_cache, int max_ctx,
    const int32_t* tok_row, const int32_t* tok_pos, const int32_t* row_seq, const int32_t* row_npast, int rows,
    int tokens, int max_seqs, int index_head_dim, float eps) {
  const int t = static_cast<int>(ts_block_x());
  const int tid = static_cast<int>(ts_thread_x());
  if (t >= tokens) return;

  int seq = 0, pos = 0;
  if (!resolve_tok_seq_pos(t, tok_row, tok_pos, row_seq, row_npast, rows, max_seqs, &seq, &pos)) return;
  if (pos >= max_ctx) return;

  const uint16_t* x_row = wk_out + static_cast<size_t>(t) * static_cast<size_t>(ldk);
  uint16_t* dst_row = k_cache + (static_cast<size_t>(seq) * static_cast<size_t>(max_ctx) + static_cast<size_t>(pos)) *
                                    static_cast<size_t>(index_head_dim);
  const float inv_dim = 1.0f / static_cast<float>(index_head_dim);
  TS_SHARED float red[256 / TS_WARP_SIZE];

  if (index_head_dim <= 4096) {
    float vals[16];
    int cnt = 0;
    float s1 = 0.0f;
    for (int d = tid; d < index_head_dim; d += 256) {
      const float v = load_bf16(x_row[d]);
      vals[cnt++] = v;
      s1 += v;
    }
    const float mean = block_sum_256(s1, tid, red) * inv_dim;
    float s2 = 0.0f;
    for (int i = 0; i < cnt; ++i) {
      const float diff = vals[i] - mean;
      s2 = fmaf(diff, diff, s2);
    }
    const float var = block_sum_256(s2, tid, red) * inv_dim;
    const float inv = rsqrtf(var + eps);
    int idx = 0;
    for (int d = tid; d < index_head_dim; d += 256) {
      const float w = weight ? load_bf16(weight[d]) : 1.0f;
      const float b = bias ? load_bf16(bias[d]) : 0.0f;
      dst_row[d] = static_cast<uint16_t>(dev::to_bf16(fmaf((vals[idx++] - mean) * inv, w, b)));
    }
    return;
  }

  float s1 = 0.0f;
  for (int d = tid; d < index_head_dim; d += 256) s1 += load_bf16(x_row[d]);
  const float mean = block_sum_256(s1, tid, red) * inv_dim;
  float s2 = 0.0f;
  for (int d = tid; d < index_head_dim; d += 256) {
    const float diff = load_bf16(x_row[d]) - mean;
    s2 = fmaf(diff, diff, s2);
  }
  const float var = block_sum_256(s2, tid, red) * inv_dim;
  const float inv = rsqrtf(var + eps);
  for (int d = tid; d < index_head_dim; d += 256) {
    const float w = weight ? load_bf16(weight[d]) : 1.0f;
    const float b = bias ? load_bf16(bias[d]) : 0.0f;
    dst_row[d] = static_cast<uint16_t>(dev::to_bf16(fmaf((load_bf16(x_row[d]) - mean) * inv, w, b)));
  }
}

// ---- 2. Store new K and V (NoPE) into paged FP16 KV cache ----
// Grid: (tokens, kv_heads), Block: 256.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) dsa_store_kv_fp16_kernel(
    const uint16_t* qkv, int qkv_ld, int k_off, int v_off, uint8_t* pool, const int32_t* table, int num_blocks,
    int layers, int kv_layer, int blocks_per_seq, size_t block_bytes, int kv_heads, int head_dim,
    const int32_t* tok_row, const int32_t* tok_pos, const int32_t* row_seq, const int32_t* row_npast, int rows,
    int tokens, int max_seqs) {
  const int t = static_cast<int>(ts_block_x());
  const int g = static_cast<int>(ts_block_y());
  const int tid = static_cast<int>(ts_thread_x());
  if (t >= tokens || g >= kv_heads) return;

  int seq = 0, pos = 0;
  if (!resolve_tok_seq_pos(t, tok_row, tok_pos, row_seq, row_npast, rows, max_seqs, &seq, &pos)) return;

  const int bid = kv_block_id(table, num_blocks, layers, kv_layer, blocks_per_seq, seq, pos);
  if (bid < 0) return;
  const int slot = pos % kKvBlockTokens;

  uint8_t* blk = pool + static_cast<size_t>(bid) * block_bytes;
  uint16_t* k_dst = reinterpret_cast<uint16_t*>(blk + KvFp16::group_offset(kv_heads, head_dim, false, g, slot));
  uint16_t* v_dst = reinterpret_cast<uint16_t*>(blk + KvFp16::group_offset(kv_heads, head_dim, true, g, slot));

  const uint16_t* qkv_row = qkv + static_cast<size_t>(t) * static_cast<size_t>(qkv_ld);
  const uint16_t* k_src = qkv_row + k_off + g * head_dim;
  const uint16_t* v_src = qkv_row + v_off + g * head_dim;

  for (int d = tid; d < head_dim; d += 256) {
    k_dst[d] = KvFp16::encode(load_bf16(k_src[d]));
    v_dst[d] = KvFp16::encode(load_bf16(v_src[d]));
  }
}

// Shared 4-pass 8-bit MSB radix selection + compaction from precomputed scores_scratch[0..L).
TS_DEVICE void dsa_radix_select_topk(const uint32_t* sc_row, int L, int dsa_topk, int tid, uint32_t* hist,
                                     uint32_t* s_chosen_b, uint32_t* s_above, uint32_t* s_out_cnt, int32_t* out_pos,
                                     int32_t* topk_cnt_dst) {
  uint32_t prefix = 0u;
  uint32_t mask = 0u;
  int remaining = dsa_topk;

  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - pass * 8;
    hist[tid] = 0u;
    ts_barrier();

    for (int s = tid; s < L; s += 256) {
      const uint32_t key = sc_row[s];
      if ((key & mask) == prefix) {
        atomicAdd(&hist[(key >> shift) & 0xffu], 1u);
      }
    }
    ts_barrier();

    if (tid == 0) {
      uint32_t acc = 0u;
      uint32_t chosen = 0u;
      for (int b = 255; b >= 0; --b) {
        const uint32_t c = hist[b];
        if (acc + c >= static_cast<uint32_t>(remaining)) {
          chosen = static_cast<uint32_t>(b);
          break;
        }
        acc += c;
      }
      *s_chosen_b = chosen;
      *s_above = acc;
    }
    ts_barrier();

    prefix |= (*s_chosen_b << shift);
    mask |= (0xffu << shift);
    remaining -= static_cast<int>(*s_above);
    ts_barrier();
  }

  const uint32_t threshold = prefix;
  if (tid == 0) *s_out_cnt = 0u;
  ts_barrier();

  for (int s = tid; s < L; s += 256) {
    if (sc_row[s] > threshold) {
      const uint32_t idx = atomicAdd(s_out_cnt, 1u);
      if (idx < static_cast<uint32_t>(dsa_topk)) out_pos[idx] = s;
    }
  }
  ts_barrier();

  for (int s = tid; s < L; s += 256) {
    if (sc_row[s] == threshold) {
      const uint32_t idx = atomicAdd(s_out_cnt, 1u);
      if (idx < static_cast<uint32_t>(dsa_topk)) out_pos[idx] = s;
    }
  }
  ts_barrier();

  if (tid == 0) {
    const uint32_t cnt = *s_out_cnt;
    *topk_cnt_dst = (cnt < static_cast<uint32_t>(dsa_topk)) ? static_cast<int32_t>(cnt) : dsa_topk;
  }
}

// ---- 3. DSA Indexer Scoring + Exact 4-Pass Radix Top-K Selection ----
// Grid: (chunk_tokens), Block: 256 (8 warps).
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) dsa_score_topk_kernel(
    const uint16_t* q_idx, int ldq, const uint16_t* w_raw, int ldw, const uint16_t* k_cache, int max_ctx,
    uint32_t* scores_scratch, int score_stride, int32_t* topk_pos, int32_t* topk_cnt, const int32_t* tok_row,
    const int32_t* tok_pos, const int32_t* row_seq, const int32_t* row_npast, int rows, int tokens, int max_seqs,
    int tok_offset, int chunk_tokens, int n_index_heads, int index_head_dim, int dsa_topk) {
  const int local_t = static_cast<int>(ts_block_x());
  const int t = tok_offset + local_t;
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;
  if (local_t >= chunk_tokens || t >= tokens) return;

  int32_t* out_pos = topk_pos + static_cast<size_t>(t) * static_cast<size_t>(dsa_topk);

  int seq = 0, pos = 0;
  if (!resolve_tok_seq_pos(t, tok_row, tok_pos, row_seq, row_npast, rows, max_seqs, &seq, &pos)) {
    if (tid == 0) topk_cnt[t] = 0;
    return;
  }

  const int L = (pos + 1 < max_ctx) ? (pos + 1) : max_ctx;
  if (L <= dsa_topk) {
    // Dense prefix: attention handles pos < dsa_topk directly as 0..L-1 without reading topk_pos.
    if (tid == 0) topk_cnt[t] = L;
    return;
  }

  TS_SHARED float s_w[64];
  TS_SHARED float s_q[2048];
  TS_SHARED uint32_t hist[256];
  TS_SHARED uint32_t s_chosen_b;
  TS_SHARED uint32_t s_above;
  TS_SHARED uint32_t s_out_cnt;

  const float alpha_idx = rsqrtf(static_cast<float>(n_index_heads * index_head_dim));
  const uint16_t* w_row = w_raw + static_cast<size_t>(t) * static_cast<size_t>(ldw);
  if (tid < n_index_heads && tid < 64) {
    s_w[tid] = alpha_idx * load_bf16(w_row[tid]);
  }

  const int q_elems = n_index_heads * index_head_dim;
  const bool q_in_smem = (q_elems <= 2048);
  const uint16_t* q_row = q_idx + static_cast<size_t>(t) * static_cast<size_t>(ldq);
  if (q_in_smem) {
    if (((q_elems & 7) == 0) && ((reinterpret_cast<uintptr_t>(q_row) & 15u) == 0u)) {
      const int n_chunks = q_elems >> 3;
      for (int c = tid; c < n_chunks; c += 256) {
        const ts_u32x4 qv = reinterpret_cast<const ts_u32x4*>(q_row)[c];
        const int base = c << 3;
        s_q[base + 0] = unpack_bf16_lo(qv[0]);
        s_q[base + 1] = unpack_bf16_hi(qv[0]);
        s_q[base + 2] = unpack_bf16_lo(qv[1]);
        s_q[base + 3] = unpack_bf16_hi(qv[1]);
        s_q[base + 4] = unpack_bf16_lo(qv[2]);
        s_q[base + 5] = unpack_bf16_hi(qv[2]);
        s_q[base + 6] = unpack_bf16_lo(qv[3]);
        s_q[base + 7] = unpack_bf16_hi(qv[3]);
      }
    } else {
      for (int i = tid; i < q_elems; i += 256) s_q[i] = load_bf16(q_row[i]);
    }
  }
  ts_barrier();

  const uint16_t* k_seq = k_cache + static_cast<size_t>(seq) * static_cast<size_t>(max_ctx) *
                                        static_cast<size_t>(index_head_dim);
  uint32_t* sc_row = scores_scratch + static_cast<size_t>(local_t) * static_cast<size_t>(score_stride);

  // Pass 1: Score all causal KV positions s in [0, L) (8 warps in parallel; 1 position per warp).
  constexpr int kWarps = 256 / TS_WARP_SIZE;
  if (index_head_dim == 128 && q_in_smem && ((reinterpret_cast<uintptr_t>(k_seq) & 7u) == 0u)) {
    const int d_base = lane * 4;
    if (n_index_heads == 4) {
      // NemoChonk fast path (H=4, d=128): keep all 4 heads' Q and weights in registers.
      const float w0 = s_w[0], w1 = s_w[1], w2 = s_w[2], w3 = s_w[3];
      const float q00 = s_q[0 * 128 + d_base + 0], q01 = s_q[0 * 128 + d_base + 1];
      const float q02 = s_q[0 * 128 + d_base + 2], q03 = s_q[0 * 128 + d_base + 3];
      const float q10 = s_q[1 * 128 + d_base + 0], q11 = s_q[1 * 128 + d_base + 1];
      const float q12 = s_q[1 * 128 + d_base + 2], q13 = s_q[1 * 128 + d_base + 3];
      const float q20 = s_q[2 * 128 + d_base + 0], q21 = s_q[2 * 128 + d_base + 1];
      const float q22 = s_q[2 * 128 + d_base + 2], q23 = s_q[2 * 128 + d_base + 3];
      const float q30 = s_q[3 * 128 + d_base + 0], q31 = s_q[3 * 128 + d_base + 1];
      const float q32 = s_q[3 * 128 + d_base + 2], q33 = s_q[3 * 128 + d_base + 3];

      for (int s = warp; s < L; s += kWarps) {
        if (s == pos) {
          if (lane == 0) sc_row[s] = float_to_sortable_u32(INFINITY);
          continue;
        }
        const uint16_t* kp = k_seq + static_cast<size_t>(s) * 128u;
        const ts_u32x2 kv = reinterpret_cast<const ts_u32x2*>(kp)[lane];
        const float k0 = unpack_bf16_lo(kv[0]);
        const float k1 = unpack_bf16_hi(kv[0]);
        const float k2 = unpack_bf16_lo(kv[1]);
        const float k3 = unpack_bf16_hi(kv[1]);

        const float dot0 = ts_warp_sum(fmaf(q00, k0, fmaf(q01, k1, fmaf(q02, k2, q03 * k3))));
        const float dot1 = ts_warp_sum(fmaf(q10, k0, fmaf(q11, k1, fmaf(q12, k2, q13 * k3))));
        const float dot2 = ts_warp_sum(fmaf(q20, k0, fmaf(q21, k1, fmaf(q22, k2, q23 * k3))));
        const float dot3 = ts_warp_sum(fmaf(q30, k0, fmaf(q31, k1, fmaf(q32, k2, q33 * k3))));

        if (lane == 0) {
          float total_score = fmaf(w0, fmaxf(0.0f, dot0), 0.0f);
          total_score = fmaf(w1, fmaxf(0.0f, dot1), total_score);
          total_score = fmaf(w2, fmaxf(0.0f, dot2), total_score);
          total_score = fmaf(w3, fmaxf(0.0f, dot3), total_score);
          sc_row[s] = float_to_sortable_u32(total_score);
        }
      }
    } else {
      for (int s = warp; s < L; s += kWarps) {
        if (s == pos) {
          if (lane == 0) sc_row[s] = float_to_sortable_u32(INFINITY);
          continue;
        }
        const uint16_t* kp = k_seq + static_cast<size_t>(s) * 128u;
        const ts_u32x2 kv = reinterpret_cast<const ts_u32x2*>(kp)[lane];
        const float k0 = unpack_bf16_lo(kv[0]);
        const float k1 = unpack_bf16_hi(kv[0]);
        const float k2 = unpack_bf16_lo(kv[1]);
        const float k3 = unpack_bf16_hi(kv[1]);

        float total_score = 0.0f;
        for (int h = 0; h < n_index_heads; ++h) {
          const float* qp = s_q + h * 128 + d_base;
          const float dot = ts_warp_sum(fmaf(qp[0], k0, fmaf(qp[1], k1, fmaf(qp[2], k2, qp[3] * k3))));
          if (lane == 0) {
            const float wh = (h < 64) ? s_w[h] : (alpha_idx * load_bf16(w_row[h]));
            total_score = fmaf(wh, fmaxf(0.0f, dot), total_score);
          }
        }
        if (lane == 0) {
          sc_row[s] = float_to_sortable_u32(total_score);
        }
      }
    }
  } else {
    const int k_iters = (index_head_dim + TS_WARP_SIZE - 1) / TS_WARP_SIZE;
    for (int s = warp; s < L; s += kWarps) {
      if (s == pos) {
        // Pin the current token with +INF so it is always selected.
        if (lane == 0) sc_row[s] = float_to_sortable_u32(INFINITY);
        continue;
      }
      const uint16_t* kp = k_seq + static_cast<size_t>(s) * static_cast<size_t>(index_head_dim);
      float k_reg[8];
      for (int i = 0; i < k_iters && i < 8; ++i) {
        const int d = i * TS_WARP_SIZE + lane;
        k_reg[i] = (d < index_head_dim) ? load_bf16(kp[d]) : 0.0f;
      }

      float total_score = 0.0f;
      for (int h = 0; h < n_index_heads; ++h) {
        float dot = 0.0f;
        const int h_off = h * index_head_dim;
        for (int i = 0; i < k_iters && i < 8; ++i) {
          const int d = i * TS_WARP_SIZE + lane;
          if (d < index_head_dim) {
            const float qv = q_in_smem ? s_q[h_off + d] : load_bf16(q_row[h_off + d]);
            dot = fmaf(qv, k_reg[i], dot);
          }
        }
        dot = ts_warp_sum(dot);
        if (lane == 0) {
          const float wh = (h < 64) ? s_w[h] : (alpha_idx * load_bf16(w_row[h]));
          total_score = fmaf(wh, fmaxf(0.0f, dot), total_score);
        }
      }
      if (lane == 0) {
        sc_row[s] = float_to_sortable_u32(total_score);
      }
    }
  }
  ts_barrier();

  // Pass 2 & 3: Exact 4-pass 8-bit MSB radix selection + compaction.
  dsa_radix_select_topk(sc_row, L, dsa_topk, tid, hist, &s_chosen_b, &s_above, &s_out_cnt, out_pos, &topk_cnt[t]);
}

// ---- 3b. Fast dense-prefix topk_cnt fill (when step.kv_len <= dsa_topk) ----
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) dsa_score_dense_cnt_kernel(
    int32_t* topk_cnt, const int32_t* tok_row, const int32_t* tok_pos, const int32_t* row_seq, const int32_t* row_npast,
    int rows, int tokens, int max_seqs, int max_ctx, int tok_offset, int chunk_tokens) {
  const int local_t = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  const int t = tok_offset + local_t;
  if (local_t >= chunk_tokens || t >= tokens) return;
  int seq = 0, pos = 0;
  if (!resolve_tok_seq_pos(t, tok_row, tok_pos, row_seq, row_npast, rows, max_seqs, &seq, &pos)) {
    topk_cnt[t] = 0;
    return;
  }
  const int L = (pos + 1 < max_ctx) ? (pos + 1) : max_ctx;
  topk_cnt[t] = L;
}

// ---- 3c. WMMA/MMA BF16 16x16x16 DSA Indexer Scoring (H_idx=4, D_idx=128, single-seq prefill, gfx11/gfx12/sm_80+) ----
// Grid: (div_up(max_L, 64), div_up(chunk_tokens, 16)), Block: 128 (4 warps).
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) dsa_score_wmma_h4_d128_kernel(
    const uint16_t* q_idx, int ldq, const uint16_t* w_raw, int ldw, const uint16_t* k_cache, int max_ctx,
    uint32_t* scores_scratch, int score_stride, const int32_t* tok_pos, const int32_t* row_seq, const int32_t* row_npast,
    int tokens, int max_seqs, int tok_offset, int chunk_tokens) {
#if defined(TS_TILE_GFX11) || defined(TS_TILE_GFX12) || defined(TS_TILE_CUDA_MMA)
  const int s_blk = static_cast<int>(ts_block_x()) * 64;
  const int t_blk = static_cast<int>(ts_block_y()) * 16;
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;

  const int t_valid = (chunk_tokens - t_blk < 16) ? (chunk_tokens - t_blk) : 16;
  if (t_valid <= 0) return;
  const int seq = row_seq[0];
  if (seq < 0 || seq >= max_seqs) return;

  const int t_last = tok_offset + t_blk + t_valid - 1;
  if (t_last >= tokens) return;
  const int max_pos_blk = tok_pos ? tok_pos[t_last] : (row_npast[0] + t_last);
  const int max_L_blk = (max_pos_blk + 1 < max_ctx) ? (max_pos_blk + 1) : max_ctx;
  if (s_blk >= max_L_blk) return;

  constexpr int kSmemStride = 136;  // 128 + 8 bf16 padding (272B = 16B aligned, avoids 16-way LDS bank conflicts)
  TS_SHARED uint16_t s_q[4][16][kSmemStride];
  TS_SHARED float s_w[4][16];
  TS_SHARED uint16_t s_k[4][16][kSmemStride];

  constexpr float kAlphaIdx = 0.04419417382415922f;  // 1 / sqrt(4 * 128)
  if (tid < 64) {
    const int h = tid >> 4;
    const int tl = tid & 15;
    if (tl < t_valid) {
      const int t = tok_offset + t_blk + tl;
      s_w[h][tl] = kAlphaIdx * load_bf16(w_raw[static_cast<size_t>(t) * static_cast<size_t>(ldw) + h]);
    } else {
      s_w[h][tl] = 0.0f;
    }
  }
  {
    const int tl = tid >> 3;
    const int c_base = tid & 7;
    const int t = tok_offset + t_blk + tl;
    const uint16_t* q_row = q_idx + static_cast<size_t>(t) * static_cast<size_t>(ldq);
    const ts_u32x4 zero4 = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const ts_u32x4* src = reinterpret_cast<const ts_u32x4*>(q_row + h * 128);
      ts_u32x4* dst = reinterpret_cast<ts_u32x4*>(s_q[h][tl]);
      dst[c_base] = (tl < t_valid) ? src[c_base] : zero4;
      dst[c_base + 8] = (tl < t_valid) ? src[c_base + 8] : zero4;
    }
  }
  ts_barrier();

  const int s_warp = s_blk + warp * 16;
  if (s_warp >= max_L_blk) return;

  const uint16_t* k_seq = k_cache + static_cast<size_t>(seq) * static_cast<size_t>(max_ctx) * 128u;
  {
    // Coalesced 512B/wave32 global load of 16 K rows into per-warp padded LDS.
    const ts_u32x4 zero4 = {0u, 0u, 0u, 0u};
    const int kc = lane & 15;
    const int r_off = lane >> 4;
#pragma unroll
    for (int rb = 0; rb < 16; rb += 2) {
      const int kr = rb + r_off;
      const int s_row = s_warp + kr;
      ts_u32x4* dst = reinterpret_cast<ts_u32x4*>(s_k[warp][kr]);
      if (s_row < max_L_blk) {
        const ts_u32x4* src = reinterpret_cast<const ts_u32x4*>(k_seq + static_cast<size_t>(s_row) * 128u);
        dst[kc] = src[kc];
      } else {
        dst[kc] = zero4;
      }
    }
  }
  ts_wave_barrier();

#if defined(TS_TILE_CUDA_MMA)
  tile::Operand k_frag[8];
#pragma unroll
  for (int dk = 0; dk < 8; ++dk) k_frag[dk] = tile::load_a_smem(&s_k[warp][0][dk * 16], kSmemStride, lane);

  tile::float8 score = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    tile::float8 dot = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int dk = 0; dk < 8; ++dk) {
      const tile::Operand q_frag = tile::load_b_smem(&s_q[h][0][dk * 16], kSmemStride, lane);
      dot = tile::mul_add(k_frag[dk], q_frag, dot);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float wh = s_w[h][tile::result_col(lane, e)];
      score[e] = fmaf(wh, fmaxf(0.0f, dot[e]), score[e]);
    }
  }

#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int tl = tile::result_col(lane, e);
    if (tl < t_valid) {
      const int local_t = t_blk + tl;
      const int t = tok_offset + local_t;
      const int pos = tok_pos ? tok_pos[t] : (row_npast[0] + t);
      const int L = (pos + 1 < max_ctx) ? (pos + 1) : max_ctx;
      const int s = s_warp + tile::result_row(lane, e);
      if (s < L) {
        uint32_t* sc_row = scores_scratch + static_cast<size_t>(local_t) * static_cast<size_t>(score_stride);
        sc_row[s] = (s == pos) ? float_to_sortable_u32(INFINITY) : float_to_sortable_u32(score[e]);
      }
    }
  }
#else
  tile::Operand k_frag[8];
#pragma unroll
  for (int dk = 0; dk < 8; ++dk) k_frag[dk] = tile::load(&s_k[warp][lane & 15][dk * 16], lane);

  const int tl = tile::result_col(lane, 0);
  tile::float8 score = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    tile::float8 dot = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int dk = 0; dk < 8; ++dk) {
      const tile::Operand q_frag = tile::load(&s_q[h][lane & 15][dk * 16], lane);
      dot = tile::mul_add(k_frag[dk], q_frag, dot);
    }
    const float wh = s_w[h][tl];
#pragma unroll
    for (int e = 0; e < 8; ++e) score[e] = fmaf(wh, fmaxf(0.0f, dot[e]), score[e]);
  }

  if (tl < t_valid) {
    const int local_t = t_blk + tl;
    const int t = tok_offset + local_t;
    const int pos = tok_pos ? tok_pos[t] : (row_npast[0] + t);
    const int L = (pos + 1 < max_ctx) ? (pos + 1) : max_ctx;
    uint32_t* sc_row = scores_scratch + static_cast<size_t>(local_t) * static_cast<size_t>(score_stride);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int s = s_warp + tile::result_row(lane, e);
      if (s < L) {
        sc_row[s] = (s == pos) ? float_to_sortable_u32(INFINITY) : float_to_sortable_u32(score[e]);
      }
    }
  }
#endif
#else
  (void)q_idx; (void)ldq; (void)w_raw; (void)ldw; (void)k_cache; (void)max_ctx; (void)scores_scratch; (void)score_stride;
  (void)tok_pos; (void)row_seq; (void)row_npast; (void)tokens; (void)max_seqs; (void)tok_offset; (void)chunk_tokens;
#endif
}

// ---- 3d. Radix Top-K Selection Only (from WMMA-precomputed scores_scratch) ----
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) dsa_radix_topk_only_kernel(
    const uint32_t* scores_scratch, int max_ctx, int score_stride, int32_t* topk_pos, int32_t* topk_cnt,
    const int32_t* tok_row, const int32_t* tok_pos, const int32_t* row_seq, const int32_t* row_npast, int rows,
    int tokens, int max_seqs, int tok_offset, int chunk_tokens, int dsa_topk) {
  const int local_t = static_cast<int>(ts_block_x());
  const int t = tok_offset + local_t;
  const int tid = static_cast<int>(ts_thread_x());
  if (local_t >= chunk_tokens || t >= tokens) return;

  int seq = 0, pos = 0;
  if (!resolve_tok_seq_pos(t, tok_row, tok_pos, row_seq, row_npast, rows, max_seqs, &seq, &pos)) {
    if (tid == 0) topk_cnt[t] = 0;
    return;
  }
  const int L = (pos + 1 < max_ctx) ? (pos + 1) : max_ctx;
  if (L <= dsa_topk) {
    if (tid == 0) topk_cnt[t] = L;
    return;
  }

  TS_SHARED uint32_t hist[256];
  TS_SHARED uint32_t s_chosen_b;
  TS_SHARED uint32_t s_above;
  TS_SHARED uint32_t s_out_cnt;
  const uint32_t* sc_row = scores_scratch + static_cast<size_t>(local_t) * static_cast<size_t>(score_stride);
  int32_t* out_pos = topk_pos + static_cast<size_t>(t) * static_cast<size_t>(dsa_topk);
  dsa_radix_select_topk(sc_row, L, dsa_topk, tid, hist, &s_chosen_b, &s_above, &s_out_cnt, out_pos, &topk_cnt[t]);
}

// ---- 4a. MQA Head-Grouped Sparse NoPE Attention over Selected KV Positions (FP16 KV) ----
// Grid: (active_tokens), Block: (min(heads, 16) * 32). Cuts global KV reads by heads-x (12-16x).
// Supports kv_heads == 1, 2 <= heads <= 32, head_dim <= kDimCap (128 or 256).
template <int kDimCap>
TS_GLOBAL void TS_LAUNCH_BOUNDS(512) dsa_sparse_attn_fp16_mqa_grouped_kernel(
    const uint16_t* qkv, int qkv_ld, const uint8_t* pool, const int32_t* table, int num_blocks, int layers,
    int kv_layer, int blocks_per_seq, size_t block_bytes, int heads, int head_dim, const int32_t* topk_pos,
    const int32_t* topk_cnt, uint16_t* out, int out_ld, const int32_t* tok_row, const int32_t* tok_pos,
    const int32_t* row_seq, const int32_t* row_npast, int rows, int tokens, int max_seqs, int dsa_topk,
    float score_scale, int start_token) {
  static_assert(kDimCap == 128 || kDimCap == 256, "kDimCap must be 128 or 256");
  constexpr int kTileK = (kDimCap == 128) ? 32 : 16;
  constexpr int kElemsPerLane = kDimCap / TS_WARP_SIZE;

  const int t = start_token + static_cast<int>(ts_block_x());
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;
  const int n_warps = static_cast<int>(ts_block_dim_x()) / TS_WARP_SIZE;
  if (t >= tokens) return;

  const int row = tok_row ? tok_row[t] : t;
  if (row < 0 || row >= rows) return;
  const int seq = row_seq[row];
  if (seq < 0 || seq >= max_seqs) return;

  const int n_local_heads = (warp < heads) ? ((warp + n_warps < heads) ? 2 : 1) : 0;
  const int cnt = topk_cnt[t];
  if (cnt <= 0) {
    for (int hi = 0; hi < n_local_heads; ++hi) {
      const int h = warp + hi * n_warps;
      uint16_t* o_dst =
          out + static_cast<size_t>(t) * static_cast<size_t>(out_ld) + static_cast<size_t>(h * head_dim);
      for (int d = lane; d < head_dim; d += TS_WARP_SIZE) o_dst[d] = 0;
    }
    return;
  }

  const int tok_pos_val = tok_pos ? tok_pos[t] : (row_npast ? row_npast[row] : -1);
  const bool dense_prefix = (tok_pos_val >= 0 && tok_pos_val + 1 <= dsa_topk);
  const int32_t* pos_list = topk_pos + static_cast<size_t>(t) * static_cast<size_t>(dsa_topk);

  // Load each warp's 1-2 Q heads into registers once at the start.
  float q_reg[2][kElemsPerLane];
  float o_reg[2][kElemsPerLane];
  float m_reg[2] = {-INFINITY, -INFINITY};
  float l_reg[2] = {0.0f, 0.0f};
  const int d_base = lane * kElemsPerLane;

  for (int hi = 0; hi < n_local_heads; ++hi) {
    const int h = warp + hi * n_warps;
    const uint16_t* q_src =
        qkv + static_cast<size_t>(t) * static_cast<size_t>(qkv_ld) + static_cast<size_t>(h * head_dim);
    if constexpr (kDimCap == 128) {
      if (head_dim == 128 && ((reinterpret_cast<uintptr_t>(q_src) & 7u) == 0u)) {
        const ts_u32x2 qv = reinterpret_cast<const ts_u32x2*>(q_src)[lane];
        q_reg[hi][0] = unpack_bf16_lo(qv[0]) * score_scale;
        q_reg[hi][1] = unpack_bf16_hi(qv[0]) * score_scale;
        q_reg[hi][2] = unpack_bf16_lo(qv[1]) * score_scale;
        q_reg[hi][3] = unpack_bf16_hi(qv[1]) * score_scale;
      } else {
#pragma unroll
        for (int i = 0; i < kElemsPerLane; ++i) {
          q_reg[hi][i] = (d_base + i < head_dim) ? (load_bf16(q_src[d_base + i]) * score_scale) : 0.0f;
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < kElemsPerLane; ++i) {
        q_reg[hi][i] = (d_base + i < head_dim) ? (load_bf16(q_src[d_base + i]) * score_scale) : 0.0f;
      }
    }
#pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i) o_reg[hi][i] = 0.0f;
  }

  TS_SHARED ts_u32x4 s_k[kTileK][kDimCap / 8];
  TS_SHARED ts_u32x4 s_v[kTileK][kDimCap / 8];
  TS_SHARED uint8_t s_valid[kTileK];

  for (int base = 0; base < cnt; base += kTileK) {
    const int tile_len = (cnt - base < kTileK) ? (cnt - base) : kTileK;

    // Cooperatively load K and V for this chunk of KV positions ONCE into SMEM.
    for (int j = warp; j < tile_len; j += n_warps) {
      const int pos = dense_prefix ? (base + j) : pos_list[base + j];
      int bid = -1;
      if (pos >= 0) {
        bid = kv_block_id(table, num_blocks, layers, kv_layer, blocks_per_seq, seq, pos);
      }
      if (lane == 0) s_valid[j] = (bid >= 0) ? 1u : 0u;
      if (bid >= 0) {
        const int slot = pos % kKvBlockTokens;
        const uint8_t* blk = pool + static_cast<size_t>(bid) * block_bytes;
        const uint8_t* k_grp = blk + KvFp16::group_offset(1, head_dim, false, 0, slot);
        const uint8_t* v_grp = blk + KvFp16::group_offset(1, head_dim, true, 0, slot);
        if constexpr (kDimCap == 128) {
          if (head_dim == 128) {
            if (lane < 16) {
              s_k[j][lane] = reinterpret_cast<const ts_u32x4*>(k_grp)[lane];
            } else {
              s_v[j][lane - 16] = reinterpret_cast<const ts_u32x4*>(v_grp)[lane - 16];
            }
          } else {
            uint16_t* sk_u16 = reinterpret_cast<uint16_t*>(s_k[j]);
            uint16_t* sv_u16 = reinterpret_cast<uint16_t*>(s_v[j]);
            const uint16_t* k_u16 = reinterpret_cast<const uint16_t*>(k_grp);
            const uint16_t* v_u16 = reinterpret_cast<const uint16_t*>(v_grp);
            for (int d = lane; d < kDimCap; d += TS_WARP_SIZE) {
              sk_u16[d] = (d < head_dim) ? k_u16[d] : 0u;
              sv_u16[d] = (d < head_dim) ? v_u16[d] : 0u;
            }
          }
        } else {
          if (head_dim == 256) {
            s_k[j][lane] = reinterpret_cast<const ts_u32x4*>(k_grp)[lane];
            s_v[j][lane] = reinterpret_cast<const ts_u32x4*>(v_grp)[lane];
          } else {
            uint16_t* sk_u16 = reinterpret_cast<uint16_t*>(s_k[j]);
            uint16_t* sv_u16 = reinterpret_cast<uint16_t*>(s_v[j]);
            const uint16_t* k_u16 = reinterpret_cast<const uint16_t*>(k_grp);
            const uint16_t* v_u16 = reinterpret_cast<const uint16_t*>(v_grp);
            for (int d = lane; d < kDimCap; d += TS_WARP_SIZE) {
              sk_u16[d] = (d < head_dim) ? k_u16[d] : 0u;
              sv_u16[d] = (d < head_dim) ? v_u16[d] : 0u;
            }
          }
        }
      }
    }
    ts_barrier();

    // Compute QK^T and exact FP32 online softmax PV for each warp's head(s).
    for (int j = 0; j < tile_len; ++j) {
      if (!s_valid[j]) continue;

      float k_vals[kElemsPerLane];
      float v_vals[kElemsPerLane];
      if constexpr (kDimCap == 128) {
        unpack_f16x4(reinterpret_cast<const ts_u32x2*>(s_k[j])[lane], k_vals);
        unpack_f16x4(reinterpret_cast<const ts_u32x2*>(s_v[j])[lane], v_vals);
      } else {
        unpack_f16x8(s_k[j][lane], k_vals);
        unpack_f16x8(s_v[j][lane], v_vals);
      }

      for (int hi = 0; hi < n_local_heads; ++hi) {
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < kElemsPerLane; ++i) {
          dot = fmaf(q_reg[hi][i], k_vals[i], dot);
        }
        const float sc = ts_warp_sum(dot);
        const float m_old = m_reg[hi];
        const float m_new = fmaxf(m_old, sc);
        const float alpha = (m_old == -INFINITY) ? 0.0f : ((m_new == m_old) ? 1.0f : expf(m_old - m_new));
        const float p = expf(sc - m_new);
        l_reg[hi] = l_reg[hi] * alpha + p;
        m_reg[hi] = m_new;
#pragma unroll
        for (int i = 0; i < kElemsPerLane; ++i) {
          o_reg[hi][i] = fmaf(p, v_vals[i], o_reg[hi][i] * alpha);
        }
      }
    }
    ts_barrier();
  }

  for (int hi = 0; hi < n_local_heads; ++hi) {
    const int h = warp + hi * n_warps;
    const float inv_l = (l_reg[hi] > 0.0f) ? (1.0f / l_reg[hi]) : 0.0f;
    uint16_t* o_dst =
        out + static_cast<size_t>(t) * static_cast<size_t>(out_ld) + static_cast<size_t>(h * head_dim);
    if constexpr (kDimCap == 128) {
      if (head_dim == 128 && ((reinterpret_cast<uintptr_t>(o_dst) & 7u) == 0u)) {
        const uint32_t o0 = dev::to_bf16(o_reg[hi][0] * inv_l) | (dev::to_bf16(o_reg[hi][1] * inv_l) << 16);
        const uint32_t o1 = dev::to_bf16(o_reg[hi][2] * inv_l) | (dev::to_bf16(o_reg[hi][3] * inv_l) << 16);
        reinterpret_cast<ts_u32x2*>(o_dst)[lane] = ts_u32x2{o0, o1};
        continue;
      }
    }
#pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i) {
      if (d_base + i < head_dim) {
        o_dst[d_base + i] = static_cast<uint16_t>(dev::to_bf16(o_reg[hi][i] * inv_l));
      }
    }
  }
}

// ---- 4b. Sparse NoPE MQA/GQA Attention over Selected KV Positions (FP16 KV, general fallback) ----
// Grid: (heads, active_tokens), Block: 256 (8 warps). Supports head_dim <= 256 (exact for d=256).
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) dsa_sparse_attn_fp16_kernel(
    const uint16_t* qkv, int qkv_ld, const uint8_t* pool, const int32_t* table, int num_blocks, int layers,
    int kv_layer, int blocks_per_seq, size_t block_bytes, int heads, int kv_heads, int head_dim,
    const int32_t* topk_pos, const int32_t* topk_cnt, uint16_t* out, int out_ld, const int32_t* tok_row,
    const int32_t* tok_pos, const int32_t* row_seq, const int32_t* row_npast, int rows, int tokens, int max_seqs,
    int dsa_topk, float score_scale, int start_token) {
  const int h = static_cast<int>(ts_block_x());
  const int t = start_token + static_cast<int>(ts_block_y());
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;
  if (h >= heads || t >= tokens) return;

  const int row = tok_row ? tok_row[t] : t;
  if (row < 0 || row >= rows) return;
  const int seq = row_seq[row];
  if (seq < 0 || seq >= max_seqs) return;

  const int cnt = topk_cnt[t];
  if (cnt <= 0) {
    uint16_t* o_dst = out + static_cast<size_t>(t) * static_cast<size_t>(out_ld) + static_cast<size_t>(h * head_dim);
    for (int d = tid; d < head_dim; d += 256) o_dst[d] = 0;
    return;
  }

  const int tok_pos_val = tok_pos ? tok_pos[t] : (row_npast ? row_npast[row] : -1);
  const bool dense_prefix = (tok_pos_val >= 0 && tok_pos_val + 1 <= dsa_topk);

  constexpr int kWarps = 256 / TS_WARP_SIZE;
  TS_SHARED float q_s[256];
  TS_SHARED float warp_m[kWarps];
  TS_SHARED float warp_l[kWarps];
  TS_SHARED float warp_o[kWarps][256];

  const uint16_t* q_src =
      qkv + static_cast<size_t>(t) * static_cast<size_t>(qkv_ld) + static_cast<size_t>(h * head_dim);
  if (tid < head_dim) q_s[tid] = load_bf16(q_src[tid]) * score_scale;
  ts_barrier();

  const int g = h / (heads / kv_heads);
  const int32_t* pos_list = topk_pos + static_cast<size_t>(t) * static_cast<size_t>(dsa_topk);

  // Each lane holds up to 8 elements of head_dim (d = lane * 8 + 0..7 for head_dim == 256).
  const int d_base = lane * 8;
  const bool lane_active = (d_base < head_dim);
  const bool full_eight = (d_base + 8 <= head_dim);

  float m_w = -INFINITY;
  float l_w = 0.0f;
  float o_w[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  for (int idx = warp; idx < cnt; idx += kWarps) {
    const int pos = dense_prefix ? idx : pos_list[idx];
    if (pos < 0) continue;
    const int bid = kv_block_id(table, num_blocks, layers, kv_layer, blocks_per_seq, seq, pos);
    if (bid < 0) continue;
    const int slot = pos % kKvBlockTokens;
    const uint8_t* blk = pool + static_cast<size_t>(bid) * block_bytes;
    const uint8_t* k_grp = blk + KvFp16::group_offset(kv_heads, head_dim, false, g, slot);
    const uint8_t* v_grp = blk + KvFp16::group_offset(kv_heads, head_dim, true, g, slot);

    float dot = 0.0f;
    if (full_eight) {
      const ts_u32x4 raw = reinterpret_cast<const ts_u32x4*>(k_grp)[lane];
      const ts_half8 kh = ts_bit_cast<ts_half8>(raw);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        dot = fmaf(q_s[d_base + i], ts_half_to_float(ts_bit_cast<ts_half>(kh[i])), dot);
      }
    } else if (lane_active) {
      const ts_half* kp = reinterpret_cast<const ts_half*>(k_grp) + d_base;
      for (int i = 0; i < 8 && d_base + i < head_dim; ++i) {
        dot = fmaf(q_s[d_base + i], ts_half_to_float(kp[i]), dot);
      }
    }
    const float sc = ts_warp_sum(dot);
    const float m_new = fmaxf(m_w, sc);
    const float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - m_new);
    const float p = expf(sc - m_new);
    l_w = l_w * alpha + p;
    m_w = m_new;

    if (full_eight) {
      const ts_u32x4 raw = reinterpret_cast<const ts_u32x4*>(v_grp)[lane];
      const ts_half8 vh = ts_bit_cast<ts_half8>(raw);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        o_w[i] = fmaf(p, ts_half_to_float(ts_bit_cast<ts_half>(vh[i])), o_w[i] * alpha);
      }
    } else if (lane_active) {
      const ts_half* vp = reinterpret_cast<const ts_half*>(v_grp) + d_base;
      for (int i = 0; i < 8 && d_base + i < head_dim; ++i) {
        o_w[i] = fmaf(p, ts_half_to_float(vp[i]), o_w[i] * alpha);
      }
    }
  }

  if (lane == 0) {
    warp_m[warp] = m_w;
    warp_l[warp] = l_w;
  }
  if (full_eight) {
#pragma unroll
    for (int i = 0; i < 8; ++i) warp_o[warp][d_base + i] = o_w[i];
  } else if (lane_active) {
    for (int i = 0; i < 8 && d_base + i < head_dim; ++i) warp_o[warp][d_base + i] = o_w[i];
  }
  ts_barrier();

  if (tid < head_dim) {
    float g_m = -INFINITY;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) g_m = fmaxf(g_m, warp_m[w]);

    float g_l = 0.0f;
    float g_o = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      if (warp_l[w] > 0.0f) {
        const float scale_w = expf(warp_m[w] - g_m);
        g_l = fmaf(warp_l[w], scale_w, g_l);
        g_o = fmaf(warp_o[w][tid], scale_w, g_o);
      }
    }
    const float out_val = (g_l > 0.0f) ? (g_o / g_l) : 0.0f;
    out[static_cast<size_t>(t) * static_cast<size_t>(out_ld) + static_cast<size_t>(h * head_dim + tid)] =
        static_cast<uint16_t>(dev::to_bf16(out_val));
  }
}

// ---- 5. All-Codec Paged KV Store (NoPE) ----
// Grid: (tokens, kv_heads), Block: 256. Supports every served compressed KV policy in kv_kernel.h (head_dim <= 256, multiple of 32).
template <class Policy>
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) dsa_store_kv_codec_kernel(
    const uint16_t* qkv, int qkv_ld, int k_off, int v_off, uint8_t* pool, const int32_t* table, int num_blocks,
    int layers, int kv_layer, int blocks_per_seq, size_t block_bytes, int kv_heads, int head_dim,
    const int32_t* tok_row, const int32_t* tok_pos, const int32_t* row_seq, const int32_t* row_npast, int rows,
    int tokens, int max_seqs, const float* pair_scales) {
  const int t = static_cast<int>(ts_block_x());
  const int g = static_cast<int>(ts_block_y());
  const int tid = static_cast<int>(ts_thread_x());
  if (t >= tokens || g >= kv_heads) return;

  int seq = 0, pos = 0;
  if (!resolve_tok_seq_pos(t, tok_row, tok_pos, row_seq, row_npast, rows, max_seqs, &seq, &pos)) return;
  const int bid = kv_block_id(table, num_blocks, layers, kv_layer, blocks_per_seq, seq, pos);
  if (bid < 0) return;

  const int slot = pos % kKvBlockTokens;
  uint8_t* blk = pool + static_cast<size_t>(bid) * block_bytes;
  const uint16_t* row_ptr = qkv + static_cast<size_t>(t) * static_cast<size_t>(qkv_ld);
  const uint16_t* k_src = row_ptr + k_off + g * head_dim;
  const uint16_t* v_src = row_ptr + v_off + g * head_dim;

  float kx = (tid < head_dim) ? load_bf16(k_src[tid]) : 0.0f;
  float vx = (tid < head_dim) ? load_bf16(v_src[tid]) : 0.0f;
  if (tid < head_dim) {
    if constexpr (Policy::kPairScales) {
      if (pair_scales) kx = Policy::scaled_key(kx, pair_scales[tid]);
    }
    if constexpr (Policy::kHadamard) {
      kx = kv_fwht32(kx, tid);
    }
  }

  TS_SHARED uint32_t sm_kmax[8];
  TS_SHARED uint32_t sm_vmax[8];
  const uint32_t km = kv_wave_max((tid < head_dim) ? kv_abs_bits(kx) : 0u);
  const uint32_t vm = kv_wave_max((tid < head_dim) ? kv_abs_bits(vx) : 0u);
  if ((tid & 31) == 0) {
    sm_kmax[tid >> 5] = km;
    sm_vmax[tid >> 5] = vm;
  }
  ts_barrier();
  uint32_t k_max_bits = 0u, v_max_bits = 0u;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    k_max_bits = kv_umax(k_max_bits, sm_kmax[w]);
    v_max_bits = kv_umax(v_max_bits, sm_vmax[w]);
  }
  if (tid < head_dim) {
    (void)kv_store_lane<Policy>(kx, tid, false, k_max_bits, blk, kv_heads, head_dim, g, slot, nullptr, nullptr, nullptr);
    (void)kv_store_lane<Policy>(vx, tid, true, v_max_bits, blk, kv_heads, head_dim, g, slot, nullptr, nullptr, nullptr);
  }
}

// ---- 6. All-Codec Sparse NoPE MQA/GQA Attention over Selected KV Positions ----
// Grid: (heads, active_tokens), Block: 256. Supports every served compressed KV policy (head_dim <= 256, multiple of 32).
template <class Policy>
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) dsa_sparse_attn_codec_kernel(
    const uint16_t* qkv, int qkv_ld, const uint8_t* pool, const int32_t* table, int num_blocks, int layers,
    int kv_layer, int blocks_per_seq, size_t block_bytes, int heads, int kv_heads, int head_dim,
    const int32_t* topk_pos, const int32_t* topk_cnt, uint16_t* out, int out_ld, const int32_t* tok_row,
    const int32_t* tok_pos, const int32_t* row_seq, const int32_t* row_npast, int rows, int tokens, int max_seqs,
    int dsa_topk, float score_scale, int start_token, const float* pair_scales) {
  const int h = static_cast<int>(ts_block_x());
  const int t = start_token + static_cast<int>(ts_block_y());
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;
  if (h >= heads || t >= tokens) return;

  const int row = tok_row ? tok_row[t] : t;
  if (row < 0 || row >= rows) return;
  const int seq = row_seq[row];
  if (seq < 0 || seq >= max_seqs) return;

  const int cnt = topk_cnt[t];
  if (cnt <= 0) {
    uint16_t* o_dst = out + static_cast<size_t>(t) * static_cast<size_t>(out_ld) + static_cast<size_t>(h * head_dim);
    for (int d = tid; d < head_dim; d += 256) o_dst[d] = 0;
    return;
  }

  const int tok_pos_val = tok_pos ? tok_pos[t] : (row_npast ? row_npast[row] : -1);
  const bool dense_prefix = (tok_pos_val >= 0 && tok_pos_val + 1 <= dsa_topk);

  constexpr int kWarps = 256 / TS_WARP_SIZE;
  TS_SHARED float q_s[256];
  TS_SHARED float warp_m[kWarps];
  TS_SHARED float warp_l[kWarps];
  TS_SHARED float warp_o[kWarps][256];

  const uint16_t* q_src =
      qkv + static_cast<size_t>(t) * static_cast<size_t>(qkv_ld) + static_cast<size_t>(h * head_dim);
  float qv = (tid < head_dim) ? (load_bf16(q_src[tid]) * score_scale) : 0.0f;
  if (tid < head_dim) {
    if constexpr (Policy::kPairScales) {
      if (pair_scales) qv *= pair_scales[tid];
    }
    if constexpr (Policy::kHadamard) {
      qv = kv_fwht32(qv, tid);
    }
    q_s[tid] = qv;
  }
  ts_barrier();

  const int g = h / (heads / kv_heads);
  const int32_t* pos_list = topk_pos + static_cast<size_t>(t) * static_cast<size_t>(dsa_topk);

  const int d_base = lane * 8;
  const bool full_eight = (d_base + 8 <= head_dim);

  float m_w = -INFINITY;
  float l_w = 0.0f;
  float o_w[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  for (int idx = warp; idx < cnt; idx += kWarps) {
    const int pos = dense_prefix ? idx : pos_list[idx];
    if (pos < 0) continue;
    const int bid = kv_block_id(table, num_blocks, layers, kv_layer, blocks_per_seq, seq, pos);
    if (bid < 0) continue;
    const int slot = pos % kKvBlockTokens;
    const uint8_t* blk = pool + static_cast<size_t>(bid) * block_bytes;

    float dot = 0.0f;
    if (full_eight) {
      const blk_half8 kh = Policy::key_eight(blk, kv_heads, head_dim, g, slot, lane);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        dot = fmaf(q_s[d_base + i], ts_half_to_float(ts_bit_cast<ts_half>(kh[i])), dot);
      }
    }
    float sc = ts_warp_sum(dot);
    if constexpr (Policy::kKeyScale) {
      sc *= Policy::key_scale(blk, kv_heads, head_dim, g, slot);
    }
    const float m_new = fmaxf(m_w, sc);
    const float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - m_new);
    const float p = expf(sc - m_new);
    l_w = l_w * alpha + p;
    m_w = m_new;

    float pv = p;
    if constexpr (Policy::kValueScale) {
      pv *= Policy::value_scale(blk, kv_heads, head_dim, g, slot);
    }
    if (full_eight) {
      const blk_half8 vh = Policy::value_eight(blk, kv_heads, head_dim, g, slot, lane);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        o_w[i] = fmaf(pv, ts_half_to_float(ts_bit_cast<ts_half>(vh[i])), o_w[i] * alpha);
      }
    }
  }

  if (lane == 0) {
    warp_m[warp] = m_w;
    warp_l[warp] = l_w;
  }
  if (full_eight) {
#pragma unroll
    for (int i = 0; i < 8; ++i) warp_o[warp][d_base + i] = o_w[i];
  }
  ts_barrier();

  if (tid < head_dim) {
    float g_m = -INFINITY;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) g_m = fmaxf(g_m, warp_m[w]);

    float g_l = 0.0f;
    float g_o = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      if (warp_l[w] > 0.0f) {
        const float scale_w = expf(warp_m[w] - g_m);
        g_l = fmaf(warp_l[w], scale_w, g_l);
        g_o = fmaf(warp_o[w][tid], scale_w, g_o);
      }
    }
    const float out_val = (g_l > 0.0f) ? (g_o / g_l) : 0.0f;
    out[static_cast<size_t>(t) * static_cast<size_t>(out_ld) + static_cast<size_t>(h * head_dim + tid)] =
        static_cast<uint16_t>(dev::to_bf16(out_val));
  }
}

#if !defined(TS_DEVICE_HIP)
// ---- 6b. All-8-Codec CUDA Tensor Core (m16n8k16 FP16) Sparse Attention (d == 256, gqa in [2, 16], sm_80+) ----
// Grid: (active_tokens, kv_heads), Block: 128 (4 warps splitting head_dim=256 into 4x64 dims).
// Cooperatively loads & dequants kTileK=16 KV positions ONCE into FP16 SMEM, uses ldmatrix + mma.sync.aligned.m16n8k16
// for QK^T and PV (with zero SMEM for P and hardware ldmatrix.trans for V).
template <class Policy>
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) dsa_sparse_cuda_mma_codec_kernel(
    const uint16_t* qkv, int qkv_ld, const uint8_t* pool, const int32_t* table, int num_blocks, int layers,
    int kv_layer, int blocks_per_seq, size_t block_bytes, int heads, int kv_heads, const int32_t* topk_pos,
    const int32_t* topk_cnt, uint16_t* out, int out_ld, const int32_t* tok_row, const int32_t* tok_pos,
    const int32_t* row_seq, const int32_t* row_npast, int rows, int tokens, int max_seqs, int dsa_topk,
    float score_scale, int start_token, const float* pair_scales) {
#if defined(TS_TILE_CUDA_MMA)
  const int t = start_token + static_cast<int>(ts_block_x());
  const int g = static_cast<int>(ts_block_y());
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;
  if (t >= tokens || g >= kv_heads) return;

  const int row = tok_row ? tok_row[t] : t;
  if (row < 0 || row >= rows) return;
  const int seq = row_seq[row];
  if (seq < 0 || seq >= max_seqs) return;

  const int gqa = heads / kv_heads;
  const int h_base = g * gqa;
  const int d_warp_base = warp * 64;
  const int cnt = topk_cnt[t];
  if (cnt <= 0) {
    const int h0 = lane >> 2;
    const int h1 = h0 + 8;
    const int c2 = 2 * (lane & 3);
    for (int dt = 0; dt < 4; ++dt) {
      const int d_col = d_warp_base + dt * 16 + c2;
      if (h0 < gqa) {
        uint16_t* o0 = out + static_cast<size_t>(t) * static_cast<size_t>(out_ld) + static_cast<size_t>((h_base + h0) * 256);
        o0[d_col] = 0; o0[d_col + 1] = 0; o0[d_col + 8] = 0; o0[d_col + 9] = 0;
      }
      if (h1 < gqa) {
        uint16_t* o1 = out + static_cast<size_t>(t) * static_cast<size_t>(out_ld) + static_cast<size_t>((h_base + h1) * 256);
        o1[d_col] = 0; o1[d_col + 1] = 0; o1[d_col + 8] = 0; o1[d_col + 9] = 0;
      }
    }
    return;
  }

  const int tok_pos_val = tok_pos ? tok_pos[t] : (row_npast ? row_npast[row] : -1);
  const bool dense_prefix = (tok_pos_val >= 0 && tok_pos_val + 1 <= dsa_topk);
  const int32_t* pos_list = topk_pos + static_cast<size_t>(t) * static_cast<size_t>(dsa_topk);

  TS_SHARED ts_f16 s_k[16][264];      // 8448 B (doubles as Q staging before K-loop)
  TS_SHARED ts_f16 s_v[16][264];      // 8448 B (row-major V, loaded via ldmatrix.trans)
  TS_SHARED float s_score[4][32][8];  // 4096 B
  TS_SHARED uint8_t s_valid[16];

  constexpr float kLog2E = 1.4426950408889634074f;
  const float q_scale = score_scale * kLog2E;

  // Stage Q (with optional pair_scales + block-32 FWHT for turbo4) into s_k[0..15][0..255].
  for (int hi = warp; hi < 16; hi += 4) {
    if (hi < gqa) {
      const uint16_t* q_row =
          qkv + static_cast<size_t>(t) * static_cast<size_t>(qkv_ld) + static_cast<size_t>((h_base + hi) * 256);
#pragma unroll
      for (int b32 = 0; b32 < 8; ++b32) {
        const int c = b32 * 32 + lane;
        float qv = load_bf16(q_row[c]) * q_scale;
        if constexpr (Policy::kPairScales) {
          if (pair_scales) qv *= pair_scales[c];
        }
        if constexpr (Policy::kHadamard) {
          qv = kv_fwht32(qv, c);
        }
        s_k[hi][c] = ts_float_to_half(qv);
      }
    } else {
#pragma unroll
      for (int b32 = 0; b32 < 8; ++b32) s_k[hi][b32 * 32 + lane] = ts_float_to_half(0.0f);
    }
  }
  ts_barrier();

  wmma16::Operand q_reg[4];
#pragma unroll
  for (int dk = 0; dk < 4; ++dk) q_reg[dk] = wmma16::load_a(&s_k[0][d_warp_base + dk * 16], 264, lane);
  ts_barrier();

  wmma16::float8 o_acc[4];
#pragma unroll
  for (int dt = 0; dt < 4; ++dt) o_acc[dt] = wmma16::zero8();
  float m0 = -INFINITY, l0 = 0.0f;
  float m1 = -INFINITY, l1 = 0.0f;

  const int load_row = tid >> 3;  // 0..15
  const int load_col = tid & 7;   // 0..7
  const ts_u32x4 zero4 = {0u, 0u, 0u, 0u};

  for (int base = 0; base < cnt; base += 16) {
    const int tile_len = (cnt - base < 16) ? (cnt - base) : 16;
    int bid = -1;
    int slot = 0;
    if (load_row < tile_len) {
      const int pos = dense_prefix ? (base + load_row) : pos_list[base + load_row];
      if (pos >= 0) {
        bid = kv_block_id(table, num_blocks, layers, kv_layer, blocks_per_seq, seq, pos);
        slot = pos % kKvBlockTokens;
      }
    }
    if (load_col == 0) s_valid[load_row] = (bid >= 0) ? 1u : 0u;

    if (bid >= 0) {
      const uint8_t* blk = pool + static_cast<size_t>(bid) * block_bytes;
      const float ks = Policy::kKeyScale ? Policy::key_scale(blk, kv_heads, 256, g, slot) : 1.0f;
      const float vs = Policy::kValueScale ? Policy::value_scale(blk, kv_heads, 256, g, slot) : 1.0f;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int vec_idx = c * 8 + load_col;
        const int d0 = vec_idx * 8;
        blk_half8 kh = Policy::key_eight(blk, kv_heads, 256, g, slot, vec_idx);
        if constexpr (Policy::kKeyScale) {
#pragma unroll
          for (int i = 0; i < 8; ++i) kh[i] = ts_float_to_half(ts_half_to_float(kh[i]) * ks);
        }
        *reinterpret_cast<ts_u32x4*>(&s_k[load_row][d0]) = ts_bit_cast<ts_u32x4>(kh);

        blk_half8 vh = Policy::value_eight(blk, kv_heads, 256, g, slot, vec_idx);
        if constexpr (Policy::kValueScale) {
#pragma unroll
          for (int i = 0; i < 8; ++i) vh[i] = ts_float_to_half(ts_half_to_float(vh[i]) * vs);
        }
        *reinterpret_cast<ts_u32x4*>(&s_v[load_row][d0]) = ts_bit_cast<ts_u32x4>(vh);
      }
    } else {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int d0 = (c * 8 + load_col) * 8;
        *reinterpret_cast<ts_u32x4*>(&s_k[load_row][d0]) = zero4;
        *reinterpret_cast<ts_u32x4*>(&s_v[load_row][d0]) = zero4;
      }
    }
    ts_barrier();

    wmma16::float8 s_part = wmma16::zero8();
#pragma unroll
    for (int dk = 0; dk < 4; ++dk) {
      const wmma16::Operand b_k = wmma16::load_b(&s_k[0][d_warp_base + dk * 16], 264, lane);
      s_part = wmma16::mul_add(q_reg[dk], b_k, s_part);
    }

#pragma unroll
    for (int e = 0; e < 8; ++e) s_score[warp][lane][e] = s_part[e];
    ts_barrier();

    float s_acc[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float sum_s =
          (s_score[0][lane][e] + s_score[1][lane][e]) + (s_score[2][lane][e] + s_score[3][lane][e]);
      const int j = wmma16::result_col(lane, e);
      s_acc[e] = s_valid[j] ? sum_s : -INFINITY;
    }

    // Row h0 = lane >> 2 (elements 0, 1, 4, 5 across 4 lanes lane & 3 = 0..3)
    float m_t0 = fmaxf(fmaxf(s_acc[0], s_acc[1]), fmaxf(s_acc[4], s_acc[5]));
    m_t0 = fmaxf(m_t0, ts_shfl_xor(m_t0, 1));
    m_t0 = fmaxf(m_t0, ts_shfl_xor(m_t0, 2));

    // Row h1 = (lane >> 2) + 8 (elements 2, 3, 6, 7 across 4 lanes)
    float m_t1 = fmaxf(fmaxf(s_acc[2], s_acc[3]), fmaxf(s_acc[6], s_acc[7]));
    m_t1 = fmaxf(m_t1, ts_shfl_xor(m_t1, 1));
    m_t1 = fmaxf(m_t1, ts_shfl_xor(m_t1, 2));

    float alpha0 = 1.0f, alpha1 = 1.0f;
    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f, p4 = 0.0f, p5 = 0.0f, p6 = 0.0f, p7 = 0.0f;
    if (m_t0 > -INFINITY) {
      const float m_new0 = fmaxf(m0, m_t0);
      alpha0 = (m0 == -INFINITY) ? 0.0f : ((m_new0 == m0) ? 1.0f : exp2f(m0 - m_new0));
      p0 = (s_acc[0] == -INFINITY) ? 0.0f : exp2f(s_acc[0] - m_new0);
      p1 = (s_acc[1] == -INFINITY) ? 0.0f : exp2f(s_acc[1] - m_new0);
      p4 = (s_acc[4] == -INFINITY) ? 0.0f : exp2f(s_acc[4] - m_new0);
      p5 = (s_acc[5] == -INFINITY) ? 0.0f : exp2f(s_acc[5] - m_new0);
      float ls0 = (p0 + p1) + (p4 + p5);
      ls0 += ts_shfl_xor(ls0, 1);
      ls0 += ts_shfl_xor(ls0, 2);
      l0 = l0 * alpha0 + ls0;
      m0 = m_new0;
    }
    if (m_t1 > -INFINITY) {
      const float m_new1 = fmaxf(m1, m_t1);
      alpha1 = (m1 == -INFINITY) ? 0.0f : ((m_new1 == m1) ? 1.0f : exp2f(m1 - m_new1));
      p2 = (s_acc[2] == -INFINITY) ? 0.0f : exp2f(s_acc[2] - m_new1);
      p3 = (s_acc[3] == -INFINITY) ? 0.0f : exp2f(s_acc[3] - m_new1);
      p6 = (s_acc[6] == -INFINITY) ? 0.0f : exp2f(s_acc[6] - m_new1);
      p7 = (s_acc[7] == -INFINITY) ? 0.0f : exp2f(s_acc[7] - m_new1);
      float ls1 = (p2 + p3) + (p6 + p7);
      ls1 += ts_shfl_xor(ls1, 1);
      ls1 += ts_shfl_xor(ls1, 2);
      l1 = l1 * alpha1 + ls1;
      m1 = m_new1;
    }

    if (m_t0 > -INFINITY || m_t1 > -INFINITY) {
      if (alpha0 != 1.0f) {
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
          o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
          o_acc[dt][4] *= alpha0; o_acc[dt][5] *= alpha0;
        }
      }
      if (alpha1 != 1.0f) {
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
          o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
          o_acc[dt][6] *= alpha1; o_acc[dt][7] *= alpha1;
        }
      }
      wmma16::Operand p_frag;
      p_frag.u[0] = ts_bit_cast<uint32_t>(__floats2half2_rn(p0, p1));
      p_frag.u[1] = ts_bit_cast<uint32_t>(__floats2half2_rn(p2, p3));
      p_frag.u[2] = ts_bit_cast<uint32_t>(__floats2half2_rn(p4, p5));
      p_frag.u[3] = ts_bit_cast<uint32_t>(__floats2half2_rn(p6, p7));
#pragma unroll
      for (int dt = 0; dt < 4; ++dt) {
        const wmma16::Operand b_v = wmma16::load_b_transposed(&s_v[0][d_warp_base + dt * 16], 264, lane);
        o_acc[dt] = wmma16::mul_add(p_frag, b_v, o_acc[dt]);
      }
    }
    ts_barrier();
  }

  const int h0 = lane >> 2;
  const int h1 = h0 + 8;
  const int c2 = 2 * (lane & 3);
  const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  if (h0 < gqa) {
    uint16_t* o0 = out + static_cast<size_t>(t) * static_cast<size_t>(out_ld) +
                   static_cast<size_t>((h_base + h0) * 256 + d_warp_base);
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
      const int d_col = dt * 16 + c2;
      o0[d_col + 0] = static_cast<uint16_t>(dev::to_bf16(o_acc[dt][0] * inv_l0));
      o0[d_col + 1] = static_cast<uint16_t>(dev::to_bf16(o_acc[dt][1] * inv_l0));
      o0[d_col + 8] = static_cast<uint16_t>(dev::to_bf16(o_acc[dt][4] * inv_l0));
      o0[d_col + 9] = static_cast<uint16_t>(dev::to_bf16(o_acc[dt][5] * inv_l0));
    }
  }
  if (h1 < gqa) {
    uint16_t* o1 = out + static_cast<size_t>(t) * static_cast<size_t>(out_ld) +
                   static_cast<size_t>((h_base + h1) * 256 + d_warp_base);
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
      const int d_col = dt * 16 + c2;
      o1[d_col + 0] = static_cast<uint16_t>(dev::to_bf16(o_acc[dt][2] * inv_l1));
      o1[d_col + 1] = static_cast<uint16_t>(dev::to_bf16(o_acc[dt][3] * inv_l1));
      o1[d_col + 8] = static_cast<uint16_t>(dev::to_bf16(o_acc[dt][6] * inv_l1));
      o1[d_col + 9] = static_cast<uint16_t>(dev::to_bf16(o_acc[dt][7] * inv_l1));
    }
  }
#else
  (void)qkv; (void)qkv_ld; (void)pool; (void)table; (void)num_blocks; (void)layers; (void)kv_layer;
  (void)blocks_per_seq; (void)block_bytes; (void)heads; (void)kv_heads; (void)topk_pos; (void)topk_cnt;
  (void)out; (void)out_ld; (void)tok_row; (void)tok_pos; (void)row_seq; (void)row_npast; (void)rows;
  (void)tokens; (void)max_seqs; (void)dsa_topk; (void)score_scale; (void)start_token; (void)pair_scales;
#endif
}
#endif  // !TS_DEVICE_HIP

#if defined(TS_DEVICE_HIP)
// ---- 7. All-8-Codec WMMA FP16 Sparse & Decode Attention (d=256, gqa <= 16, gfx11 + gfx12) ----
// Grid: (active_tokens, kv_heads), Block: 128 (4 warps splitting head_dim=256 into 4x64 dims).
// Reuses Policy::key_eight / Policy::value_eight from kv_kernel.h directly into SMEM (zero extra scratch).
template <class Policy>
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) dsa_sparse_wmma_codec_kernel(
    const uint16_t* qkv, int qkv_ld, const uint8_t* pool, const int32_t* table, int num_blocks, int layers,
    int kv_layer, int blocks_per_seq, size_t block_bytes, int heads, int kv_heads, const int32_t* topk_pos,
    const int32_t* topk_cnt, uint16_t* out, int out_ld, const int32_t* tok_row, const int32_t* tok_pos,
    const int32_t* row_seq, const int32_t* row_npast, int rows, int tokens, int max_seqs, int dsa_topk,
    float score_scale, int start_token, const float* pair_scales) {
#if defined(TS_TILE_GFX11) || defined(TS_TILE_GFX12)
  const int t = start_token + static_cast<int>(ts_block_x());
  const int g = static_cast<int>(ts_block_y());
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;
  if (t >= tokens || g >= kv_heads) return;

  const int row = tok_row ? tok_row[t] : t;
  if (row < 0 || row >= rows) return;
  const int seq = row_seq[row];
  if (seq < 0 || seq >= max_seqs) return;

  const int gqa = heads / kv_heads;
  const int h_base = g * gqa;
  const int h = lane & 15;
  const int d_warp_base = warp * 64;
  const int cnt = topk_cnt[t];
  if (cnt <= 0) {
    if (h < gqa) {
      uint16_t* o_row = out + static_cast<size_t>(t) * static_cast<size_t>(out_ld) +
                        static_cast<size_t>((h_base + h) * 256 + d_warp_base);
      const int d_half = (lane >> 4) * 8;
      const ts_u32x4 zero4 = {0u, 0u, 0u, 0u};
#pragma unroll
      for (int dt = 0; dt < 4; ++dt) *reinterpret_cast<ts_u32x4*>(o_row + dt * 16 + d_half) = zero4;
    }
    return;
  }

  const int tok_pos_val = tok_pos ? tok_pos[t] : (row_npast ? row_npast[row] : -1);
  const bool dense_prefix = (tok_pos_val >= 0 && tok_pos_val + 1 <= dsa_topk);
  const int32_t* pos_list = topk_pos + static_cast<size_t>(t) * static_cast<size_t>(dsa_topk);

  TS_SHARED _Float16 s_k[16][264];    // 8448 B (also reused for Q transform staging before K-loop)
  TS_SHARED _Float16 s_vt[256][24];   // 12288 B
  TS_SHARED float s_score[4][32][8];  // 4096 B
  TS_SHARED uint8_t s_valid[16];
#if defined(TS_TILE_GFX11)
  TS_SHARED _Float16 s_p[16][16];     // 512 B for gfx11 p_frag assembly
#endif

  constexpr float kLog2E = 1.4426950408889634074f;
  const float q_scale = score_scale * kLog2E;

  // Stage Q (with optional pair_scales + block-32 FWHT for turbo4) into s_k[0..15][0..255].
  for (int hi = warp; hi < 16; hi += 4) {
    if (hi < gqa) {
      const uint16_t* q_row =
          qkv + static_cast<size_t>(t) * static_cast<size_t>(qkv_ld) + static_cast<size_t>((h_base + hi) * 256);
#pragma unroll
      for (int b32 = 0; b32 < 8; ++b32) {
        const int c = b32 * 32 + lane;
        float qv = load_bf16(q_row[c]) * q_scale;
        if constexpr (Policy::kPairScales) {
          if (pair_scales) qv *= pair_scales[c];
        }
        if constexpr (Policy::kHadamard) {
          qv = kv_fwht32(qv, c);
        }
        s_k[hi][c] = static_cast<_Float16>(qv);
      }
    } else {
#pragma unroll
      for (int b32 = 0; b32 < 8; ++b32) s_k[hi][b32 * 32 + lane] = static_cast<_Float16>(0.0f);
    }
  }
  ts_barrier();

  wmma16::Operand q_reg[4];
#pragma unroll
  for (int dk = 0; dk < 4; ++dk) q_reg[dk] = wmma16::load(&s_k[h][d_warp_base + dk * 16], lane);
  ts_barrier();

  wmma16::float8 o_acc[4];
#pragma unroll
  for (int dt = 0; dt < 4; ++dt) o_acc[dt] = wmma16::float8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float m_old = -INFINITY;
  float l_old = 0.0f;

  const int load_row = tid >> 3;  // 0..15
  const int load_col = tid & 7;   // 0..7
  const ts_u32x4 zero4 = {0u, 0u, 0u, 0u};

  for (int base = 0; base < cnt; base += 16) {
    const int tile_len = (cnt - base < 16) ? (cnt - base) : 16;
    int bid = -1;
    int slot = 0;
    if (load_row < tile_len) {
      const int pos = dense_prefix ? (base + load_row) : pos_list[base + load_row];
      if (pos >= 0) {
        bid = kv_block_id(table, num_blocks, layers, kv_layer, blocks_per_seq, seq, pos);
        slot = pos % kKvBlockTokens;
      }
    }
    if (load_col == 0) s_valid[load_row] = (bid >= 0) ? 1u : 0u;

    if (bid >= 0) {
      const uint8_t* blk = pool + static_cast<size_t>(bid) * block_bytes;
      const float ks = Policy::kKeyScale ? Policy::key_scale(blk, kv_heads, 256, g, slot) : 1.0f;
      const float vs = Policy::kValueScale ? Policy::value_scale(blk, kv_heads, 256, g, slot) : 1.0f;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int vec_idx = c * 8 + load_col;
        const int d0 = vec_idx * 8;
        blk_half8 kh = Policy::key_eight(blk, kv_heads, 256, g, slot, vec_idx);
        if constexpr (Policy::kKeyScale) {
#pragma unroll
          for (int i = 0; i < 8; ++i) kh[i] = static_cast<_Float16>(static_cast<float>(kh[i]) * ks);
        }
        *reinterpret_cast<blk_half8*>(&s_k[load_row][d0]) = kh;

        blk_half8 vh = Policy::value_eight(blk, kv_heads, 256, g, slot, vec_idx);
        if constexpr (Policy::kValueScale) {
#pragma unroll
          for (int i = 0; i < 8; ++i) s_vt[d0 + i][load_row] = static_cast<_Float16>(static_cast<float>(vh[i]) * vs);
        } else {
#pragma unroll
          for (int i = 0; i < 8; ++i) s_vt[d0 + i][load_row] = vh[i];
        }
      }
    } else {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int d0 = (c * 8 + load_col) * 8;
        *reinterpret_cast<ts_u32x4*>(&s_k[load_row][d0]) = zero4;
#pragma unroll
        for (int i = 0; i < 8; ++i) s_vt[d0 + i][load_row] = static_cast<_Float16>(0.0f);
      }
    }
    ts_barrier();

    wmma16::float8 s_part = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int dk = 0; dk < 4; ++dk) {
      const wmma16::Operand a_k = wmma16::load(&s_k[h][d_warp_base + dk * 16], lane);
      s_part = wmma16::mul_add(a_k, q_reg[dk], s_part);
    }

#pragma unroll
    for (int e = 0; e < 8; ++e) s_score[warp][lane][e] = s_part[e];
    ts_barrier();

    wmma16::float8 s_acc;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float sum_s =
          (s_score[0][lane][e] + s_score[1][lane][e]) + (s_score[2][lane][e] + s_score[3][lane][e]);
      const int j = wmma16::result_row(lane, e);
      s_acc[e] = s_valid[j] ? sum_s : -INFINITY;
    }

    float m_loc = fmaxf(fmaxf(fmaxf(s_acc[0], s_acc[1]), fmaxf(s_acc[2], s_acc[3])),
                        fmaxf(fmaxf(s_acc[4], s_acc[5]), fmaxf(s_acc[6], s_acc[7])));
    const float m_tile = fmaxf(m_loc, ts_shfl_xor(m_loc, 16));
    const bool tile_valid = (m_tile > -INFINITY);

#if defined(TS_TILE_GFX12)
    if (tile_valid) {
      const float m_new = fmaxf(m_old, m_tile);
      const float alpha = (m_old == -INFINITY) ? 0.0f : ((m_new == m_old) ? 1.0f : exp2f(m_old - m_new));
      wmma16::half8 p_frag;
      float l_loc = 0.0f;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float pv = (s_acc[e] == -INFINITY) ? 0.0f : exp2f(s_acc[e] - m_new);
        l_loc += pv;
        p_frag[e] = static_cast<_Float16>(pv);
      }
      l_old = l_old * alpha + (l_loc + ts_shfl_xor(l_loc, 16));
      m_old = m_new;
      if (alpha != 1.0f) {
#pragma unroll
        for (int dt = 0; dt < 4; ++dt)
#pragma unroll
          for (int e = 0; e < 8; ++e) o_acc[dt][e] *= alpha;
      }
#pragma unroll
      for (int dt = 0; dt < 4; ++dt) {
        const wmma16::Operand a_vt = wmma16::load(&s_vt[d_warp_base + dt * 16 + h][0], lane);
        o_acc[dt] = wmma16::mul_add(a_vt, p_frag, o_acc[dt]);
      }
    }
#else  // TS_TILE_GFX11
    float alpha = 1.0f;
    if (tile_valid) {
      const float m_new = fmaxf(m_old, m_tile);
      alpha = (m_old == -INFINITY) ? 0.0f : ((m_new == m_old) ? 1.0f : exp2f(m_old - m_new));
      float l_loc = 0.0f;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float pv = (s_acc[e] == -INFINITY) ? 0.0f : exp2f(s_acc[e] - m_new);
        l_loc += pv;
        if (warp == 0) s_p[h][2 * e + (lane >> 4)] = static_cast<_Float16>(pv);
      }
      l_old = l_old * alpha + (l_loc + ts_shfl_xor(l_loc, 16));
      m_old = m_new;
    } else if (warp == 0) {
#pragma unroll
      for (int e = 0; e < 8; ++e) s_p[h][2 * e + (lane >> 4)] = static_cast<_Float16>(0.0f);
    }
    ts_barrier();

    if (tile_valid) {
      const wmma16::Operand p_frag = wmma16::load(&s_p[h][0], lane);
      if (alpha != 1.0f) {
#pragma unroll
        for (int dt = 0; dt < 4; ++dt)
#pragma unroll
          for (int e = 0; e < 8; ++e) o_acc[dt][e] *= alpha;
      }
#pragma unroll
      for (int dt = 0; dt < 4; ++dt) {
        const wmma16::Operand a_vt = wmma16::load(&s_vt[d_warp_base + dt * 16 + h][0], lane);
        o_acc[dt] = wmma16::mul_add(a_vt, p_frag, o_acc[dt]);
      }
    }
#endif
    ts_barrier();
  }

  if (h < gqa) {
    const float inv_l = (l_old > 0.0f) ? (1.0f / l_old) : 0.0f;
    uint16_t* o_row = out + static_cast<size_t>(t) * static_cast<size_t>(out_ld) +
                      static_cast<size_t>((h_base + h) * 256 + d_warp_base);
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        o_row[dt * 16 + wmma16::result_row(lane, e)] = static_cast<uint16_t>(dev::to_bf16(o_acc[dt][e] * inv_l));
      }
    }
  }
#else
  (void)qkv; (void)qkv_ld; (void)pool; (void)table; (void)num_blocks; (void)layers; (void)kv_layer;
  (void)blocks_per_seq; (void)block_bytes; (void)heads; (void)kv_heads; (void)topk_pos; (void)topk_cnt;
  (void)out; (void)out_ld; (void)tok_row; (void)tok_pos; (void)row_seq; (void)row_npast; (void)rows;
  (void)tokens; (void)max_seqs; (void)dsa_topk; (void)score_scale; (void)start_token; (void)pair_scales;
#endif
}
#endif  // TS_DEVICE_HIP

}  // namespace nemochonk_dsa_detail

Status nemochonk_dsa_store_k(backend::Stream& stream, const uint16_t* k_idx, int ldk, uint16_t* k_cache, int max_ctx,
                             const StepView& step, const SeqView& seqs, int index_head_dim) {
  if (step.tokens <= 0 || index_head_dim <= 0) return Status::ok();
  if (!k_idx || !k_cache || !step.row_seq || ldk < index_head_dim || max_ctx <= 0) {
    return invalid_argument("nemochonk_dsa_store_k: invalid arguments (ldk=%d d=%d max_ctx=%d)", ldk, index_head_dim,
                            max_ctx);
  }
  const unsigned bx = static_cast<unsigned>(backend::div_up(index_head_dim, 256));
  return TS_LAUNCH(nemochonk_dsa_detail::dsa_store_k_kernel, dim3(bx, static_cast<unsigned>(step.tokens)), dim3(256), 0,
                   stream, k_idx, ldk, k_cache, max_ctx, step.tok_row, step.tok_pos, step.row_seq, step.row_npast,
                   step.rows, step.tokens, seqs.max_seqs, index_head_dim);
}

Status nemochonk_dsa_layernorm_store_k(backend::Stream& stream, const uint16_t* wk_out, int ldk,
                                       const uint16_t* weight, const uint16_t* bias, float eps, uint16_t* k_cache,
                                       int max_ctx, const StepView& step, const SeqView& seqs, int index_head_dim) {
  if (step.tokens <= 0 || index_head_dim <= 0) return Status::ok();
  if (!wk_out || !k_cache || !step.row_seq || ldk < index_head_dim || max_ctx <= 0) {
    return invalid_argument("nemochonk_dsa_layernorm_store_k: invalid arguments (ldk=%d d=%d max_ctx=%d)", ldk,
                            index_head_dim, max_ctx);
  }
  if (index_head_dim == 128 && ((ldk & 3) == 0) && ((reinterpret_cast<uintptr_t>(wk_out) & 7u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(k_cache) & 7u) == 0u)) {
    const int warps_per_block = (step.tokens < 8) ? step.tokens : 8;
    const unsigned bx = static_cast<unsigned>(backend::div_up(step.tokens, warps_per_block));
    return TS_LAUNCH(nemochonk_dsa_detail::dsa_layernorm_store_k_d128_kernel, dim3(bx),
                     dim3(static_cast<unsigned>(warps_per_block * TS_WARP_SIZE)), 0, stream, wk_out, ldk, weight, bias,
                     k_cache, max_ctx, step.tok_row, step.tok_pos, step.row_seq, step.row_npast, step.rows,
                     step.tokens, seqs.max_seqs, eps);
  }
  return TS_LAUNCH(nemochonk_dsa_detail::dsa_layernorm_store_k_kernel, dim3(static_cast<unsigned>(step.tokens)),
                   dim3(256), 0, stream, wk_out, ldk, weight, bias, k_cache, max_ctx, step.tok_row, step.tok_pos,
                   step.row_seq, step.row_npast, step.rows, step.tokens, seqs.max_seqs, index_head_dim, eps);
}

Status nemochonk_dsa_wk_layernorm_store_k(backend::Stream& stream, const uint16_t* wk, int width, const uint16_t* x,
                                          int ldx, const uint16_t* weight, const uint16_t* bias, float eps,
                                          uint16_t* k_cache, int max_ctx, uint16_t* tmp_buf, int ld_tmp,
                                          uint32_t* done_cnt, const StepView& step, const SeqView& seqs,
                                          int index_head_dim) {
  if (step.tokens <= 0) return Status::ok();
  if (!wk || !x || !k_cache || !tmp_buf || !done_cnt || !step.row_seq || index_head_dim != 128 || step.tokens > 8 ||
      width <= 0 || (width & 63) != 0 || ldx < width || (ldx & 7) != 0 || ld_tmp < 128 || (ld_tmp & 3) != 0 ||
      max_ctx <= 0 || ((reinterpret_cast<uintptr_t>(wk) & 15u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(x) & 15u) != 0u) || ((reinterpret_cast<uintptr_t>(tmp_buf) & 7u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(k_cache) & 7u) != 0u)) {
    return invalid_argument("nemochonk_dsa_wk_layernorm_store_k: invalid arguments (T=%d d=%d width=%d ldx=%d)",
                            step.tokens, index_head_dim, width, ldx);
  }
  if (step.tokens == 1) {
    return TS_LAUNCH((nemochonk_dsa_detail::dsa_wk_layernorm_store_k_d128_kernel<1, 1>), dim3(128u), dim3(256u), 0,
                     stream, wk, width, x, ldx, weight, bias, k_cache, max_ctx, tmp_buf, ld_tmp, done_cnt,
                     step.tok_row, step.tok_pos, step.row_seq, step.row_npast, step.rows, step.tokens, seqs.max_seqs,
                     eps);
  }
  if (step.tokens == 2) {
    return TS_LAUNCH((nemochonk_dsa_detail::dsa_wk_layernorm_store_k_d128_kernel<2, 1>), dim3(128u), dim3(256u), 0,
                     stream, wk, width, x, ldx, weight, bias, k_cache, max_ctx, tmp_buf, ld_tmp, done_cnt,
                     step.tok_row, step.tok_pos, step.row_seq, step.row_npast, step.rows, step.tokens, seqs.max_seqs,
                     eps);
  }
  if (step.tokens <= 4) {
    return TS_LAUNCH((nemochonk_dsa_detail::dsa_wk_layernorm_store_k_d128_kernel<4, 2>), dim3(64u), dim3(256u), 0,
                     stream, wk, width, x, ldx, weight, bias, k_cache, max_ctx, tmp_buf, ld_tmp, done_cnt,
                     step.tok_row, step.tok_pos, step.row_seq, step.row_npast, step.rows, step.tokens, seqs.max_seqs,
                     eps);
  }
  return TS_LAUNCH((nemochonk_dsa_detail::dsa_wk_layernorm_store_k_d128_kernel<8, 2>), dim3(64u), dim3(256u), 0,
                   stream, wk, width, x, ldx, weight, bias, k_cache, max_ctx, tmp_buf, ld_tmp, done_cnt, step.tok_row,
                   step.tok_pos, step.row_seq, step.row_npast, step.rows, step.tokens, seqs.max_seqs, eps);
}

Status nemochonk_dsa_store_kv(backend::Stream& stream, const uint16_t* qkv, int qkv_ld, int k_off, int v_off,
                              const KvView& kv, int kv_layer, const StepView& step, const SeqView& seqs,
                              const float* pair_scales) {
  if (step.tokens <= 0 || kv.heads <= 0 || kv.head_dim <= 0) return Status::ok();
  if (!qkv || !kv.pool || !kv.table || !step.row_seq || kv.head_dim > 256) {
    return invalid_argument("nemochonk_dsa_store_kv: invalid arguments (d=%d codec=%d)", kv.head_dim, kv.codec);
  }
  const dim3 grid(static_cast<unsigned>(step.tokens), static_cast<unsigned>(kv.heads));
  if (kv.codec == kKvFp16) {
    return TS_LAUNCH(nemochonk_dsa_detail::dsa_store_kv_fp16_kernel, grid, dim3(256), 0, stream, qkv, qkv_ld, k_off,
                     v_off, static_cast<uint8_t*>(kv.pool), kv.table, kv.num_blocks, kv.layers, kv_layer,
                     kv.blocks_per_seq, kv.block_bytes, kv.heads, kv.head_dim, step.tok_row, step.tok_pos, step.row_seq,
                     step.row_npast, step.rows, step.tokens, seqs.max_seqs);
  }
  if ((kv.head_dim & 31) != 0) {
    return invalid_argument("nemochonk_dsa_store_kv: compressed codec=%d requires head_dim multiple of 32 (got %d)",
                            kv.codec, kv.head_dim);
  }
  auto launch = [&](auto tag) -> Status {
    using Policy = decltype(tag);
    return TS_LAUNCH(nemochonk_dsa_detail::dsa_store_kv_codec_kernel<Policy>, grid, dim3(256), 0, stream, qkv, qkv_ld,
                     k_off, v_off, static_cast<uint8_t*>(kv.pool), kv.table, kv.num_blocks, kv.layers, kv_layer,
                     kv.blocks_per_seq, kv.block_bytes, kv.heads, kv.head_dim, step.tok_row, step.tok_pos, step.row_seq,
                     step.row_npast, step.rows, step.tokens, seqs.max_seqs, pair_scales);
  };
  switch (kv.codec) {
    case kKvFp16Int8Format:   return launch(KvDevFp16Int8{});
    case kKvInt8PairFormat:   return launch(KvDevInt8Pair{});
    case kKvFp16Int4sFormat:  return launch(KvDevFp16Int4s{});
    case kKvFp16Nvfp4sFormat: return launch(KvDevFp16Nvfp4s{});
    case kKvInt4:             return launch(KvDevInt4{});
    case kKvNvfp4:            return launch(KvDevNvfp4{});
    case kKvTurboQuant:       return launch(KvDevTurbo4{});
    default:
      return invalid_argument("nemochonk_dsa_store_kv: unsupported KV codec=%d", kv.codec);
  }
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
  if (step.kv_len > 0 && step.kv_len <= dsa_topk) {
    return TS_LAUNCH(nemochonk_dsa_detail::dsa_score_dense_cnt_kernel,
                     dim3(static_cast<unsigned>(backend::div_up(chunk_tokens, 256))), dim3(256), 0, stream, topk_cnt,
                     step.tok_row, step.tok_pos, step.row_seq, step.row_npast, step.rows, step.tokens, seqs.max_seqs,
                     max_ctx, tok_offset, chunk_tokens);
  }
  if (step.rows == 1 && !step.decode && chunk_tokens >= 16 && n_index_heads == 4 && index_head_dim == 128 &&
      (ldq & 7) == 0 && (reinterpret_cast<uintptr_t>(q_idx) & 15u) == 0u && step.kv_len > dsa_topk) {
    const int max_L = (step.kv_len < max_ctx) ? step.kv_len : max_ctx;
    const dim3 s_grid(static_cast<unsigned>(backend::div_up(max_L, 64)),
                      static_cast<unsigned>(backend::div_up(chunk_tokens, 16)));
    TS_RETURN_IF_ERROR(TS_LAUNCH(nemochonk_dsa_detail::dsa_score_wmma_h4_d128_kernel, s_grid, dim3(128), 0, stream,
                                 q_idx, ldq, w_raw, ldw, k_cache, max_ctx, scores_scratch, sc_stride, step.tok_pos,
                                 step.row_seq, step.row_npast, step.tokens, seqs.max_seqs, tok_offset, chunk_tokens));
    return TS_LAUNCH(nemochonk_dsa_detail::dsa_radix_topk_only_kernel, dim3(static_cast<unsigned>(chunk_tokens)),
                     dim3(256), 0, stream, scores_scratch, max_ctx, sc_stride, topk_pos, topk_cnt, step.tok_row,
                     step.tok_pos, step.row_seq, step.row_npast, step.rows, step.tokens, seqs.max_seqs, tok_offset,
                     chunk_tokens, dsa_topk);
  }
  return TS_LAUNCH(nemochonk_dsa_detail::dsa_score_topk_kernel, dim3(static_cast<unsigned>(chunk_tokens)), dim3(256), 0,
                   stream, q_idx, ldq, w_raw, ldw, k_cache, max_ctx, scores_scratch, sc_stride, topk_pos, topk_cnt,
                   step.tok_row, step.tok_pos, step.row_seq, step.row_npast, step.rows, step.tokens, seqs.max_seqs,
                   tok_offset, chunk_tokens, n_index_heads, index_head_dim, dsa_topk);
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
#if defined(TS_DEVICE_HIP)
  if (kv.head_dim == 256 && heads >= 2 && (heads / kv.heads) <= 16) {
    const dim3 w_grid(static_cast<unsigned>(active_tokens), static_cast<unsigned>(kv.heads));
    auto launch_wmma = [&](auto tag) -> Status {
      using Policy = decltype(tag);
      return TS_LAUNCH(nemochonk_dsa_detail::dsa_sparse_wmma_codec_kernel<Policy>, w_grid, dim3(128), 0, stream, qkv,
                       qkv_ld, static_cast<const uint8_t*>(kv.pool), kv.table, kv.num_blocks, kv.layers, kv_layer,
                       kv.blocks_per_seq, kv.block_bytes, heads, kv.heads, topk_pos, topk_cnt, out, out_ld,
                       step.tok_row, step.tok_pos, step.row_seq, step.row_npast, step.rows, step.tokens, seqs.max_seqs,
                       dsa_topk, score_scale, start_token, pair_scales);
    };
    switch (kv.codec) {
      case kKvFp16:             return launch_wmma(KvDevFp16{});
      case kKvFp16Int8Format:   return launch_wmma(KvDevFp16Int8{});
      case kKvInt8PairFormat:   return launch_wmma(KvDevInt8Pair{});
      case kKvFp16Int4sFormat:  return launch_wmma(KvDevFp16Int4s{});
      case kKvFp16Nvfp4sFormat: return launch_wmma(KvDevFp16Nvfp4s{});
      case kKvInt4:             return launch_wmma(KvDevInt4{});
      case kKvNvfp4:            return launch_wmma(KvDevNvfp4{});
      case kKvTurboQuant:       return launch_wmma(KvDevTurbo4{});
      default:
        return invalid_argument("nemochonk_dsa_sparse_attn: unsupported KV codec=%d", kv.codec);
    }
  }
#else  // CUDA sm_80+ Tensor Core MMA
  if (kv.head_dim == 256 && heads >= 2 && (heads / kv.heads) <= 16) {
    const dim3 w_grid(static_cast<unsigned>(active_tokens), static_cast<unsigned>(kv.heads));
    auto launch_mma = [&](auto tag) -> Status {
      using Policy = decltype(tag);
      return TS_LAUNCH(nemochonk_dsa_detail::dsa_sparse_cuda_mma_codec_kernel<Policy>, w_grid, dim3(128), 0, stream,
                       qkv, qkv_ld, static_cast<const uint8_t*>(kv.pool), kv.table, kv.num_blocks, kv.layers, kv_layer,
                       kv.blocks_per_seq, kv.block_bytes, heads, kv.heads, topk_pos, topk_cnt, out, out_ld,
                       step.tok_row, step.tok_pos, step.row_seq, step.row_npast, step.rows, step.tokens, seqs.max_seqs,
                       dsa_topk, score_scale, start_token, pair_scales);
    };
    switch (kv.codec) {
      case kKvFp16:             return launch_mma(KvDevFp16{});
      case kKvFp16Int8Format:   return launch_mma(KvDevFp16Int8{});
      case kKvInt8PairFormat:   return launch_mma(KvDevInt8Pair{});
      case kKvFp16Int4sFormat:  return launch_mma(KvDevFp16Int4s{});
      case kKvFp16Nvfp4sFormat: return launch_mma(KvDevFp16Nvfp4s{});
      case kKvInt4:             return launch_mma(KvDevInt4{});
      case kKvNvfp4:            return launch_mma(KvDevNvfp4{});
      case kKvTurboQuant:       return launch_mma(KvDevTurbo4{});
      default:
        return invalid_argument("nemochonk_dsa_sparse_attn: unsupported KV codec=%d", kv.codec);
    }
  }
#endif
  if (kv.codec == kKvFp16) {
    if (kv.heads == 1 && heads >= 2 && heads <= 32) {
      const int n_warps = (heads <= 16) ? heads : 16;
      const dim3 block(static_cast<unsigned>(n_warps * TS_WARP_SIZE));
      const dim3 grid(static_cast<unsigned>(active_tokens));
      if (kv.head_dim <= 128) {
        return TS_LAUNCH(nemochonk_dsa_detail::dsa_sparse_attn_fp16_mqa_grouped_kernel<128>, grid, block, 0, stream,
                         qkv, qkv_ld, static_cast<const uint8_t*>(kv.pool), kv.table, kv.num_blocks, kv.layers,
                         kv_layer, kv.blocks_per_seq, kv.block_bytes, heads, kv.head_dim, topk_pos, topk_cnt, out,
                         out_ld, step.tok_row, step.tok_pos, step.row_seq, step.row_npast, step.rows, step.tokens,
                         seqs.max_seqs, dsa_topk, score_scale, start_token);
      }
      return TS_LAUNCH(nemochonk_dsa_detail::dsa_sparse_attn_fp16_mqa_grouped_kernel<256>, grid, block, 0, stream, qkv,
                       qkv_ld, static_cast<const uint8_t*>(kv.pool), kv.table, kv.num_blocks, kv.layers, kv_layer,
                       kv.blocks_per_seq, kv.block_bytes, heads, kv.head_dim, topk_pos, topk_cnt, out, out_ld,
                       step.tok_row, step.tok_pos, step.row_seq, step.row_npast, step.rows, step.tokens, seqs.max_seqs,
                       dsa_topk, score_scale, start_token);
    }
    return TS_LAUNCH(nemochonk_dsa_detail::dsa_sparse_attn_fp16_kernel,
                     dim3(static_cast<unsigned>(heads), static_cast<unsigned>(active_tokens)), dim3(256), 0, stream,
                     qkv, qkv_ld, static_cast<const uint8_t*>(kv.pool), kv.table, kv.num_blocks, kv.layers, kv_layer,
                     kv.blocks_per_seq, kv.block_bytes, heads, kv.heads, kv.head_dim, topk_pos, topk_cnt, out, out_ld,
                     step.tok_row, step.tok_pos, step.row_seq, step.row_npast, step.rows, step.tokens, seqs.max_seqs,
                     dsa_topk, score_scale, start_token);
  }
  if ((kv.head_dim & 31) != 0) {
    return invalid_argument("nemochonk_dsa_sparse_attn: compressed codec=%d requires head_dim multiple of 32 (got %d)",
                            kv.codec, kv.head_dim);
  }
  const dim3 grid(static_cast<unsigned>(heads), static_cast<unsigned>(active_tokens));
  auto launch = [&](auto tag) -> Status {
    using Policy = decltype(tag);
    return TS_LAUNCH(nemochonk_dsa_detail::dsa_sparse_attn_codec_kernel<Policy>, grid, dim3(256), 0, stream, qkv,
                     qkv_ld, static_cast<const uint8_t*>(kv.pool), kv.table, kv.num_blocks, kv.layers, kv_layer,
                     kv.blocks_per_seq, kv.block_bytes, heads, kv.heads, kv.head_dim, topk_pos, topk_cnt, out, out_ld,
                     step.tok_row, step.tok_pos, step.row_seq, step.row_npast, step.rows, step.tokens, seqs.max_seqs,
                     dsa_topk, score_scale, start_token, pair_scales);
  };
  switch (kv.codec) {
    case kKvFp16Int8Format:   return launch(KvDevFp16Int8{});
    case kKvInt8PairFormat:   return launch(KvDevInt8Pair{});
    case kKvFp16Int4sFormat:  return launch(KvDevFp16Int4s{});
    case kKvFp16Nvfp4sFormat: return launch(KvDevFp16Nvfp4s{});
    case kKvInt4:             return launch(KvDevInt4{});
    case kKvNvfp4:            return launch(KvDevNvfp4{});
    case kKvTurboQuant:       return launch(KvDevTurbo4{});
    default:
      return invalid_argument("nemochonk_dsa_sparse_attn: unsupported KV codec=%d", kv.codec);
  }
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
