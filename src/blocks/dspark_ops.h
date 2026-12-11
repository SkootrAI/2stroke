// DSpark block-diffusion GPU speculative drafter kernels.
#pragma once

#include <cstdint>

#include "backend/backend.h"
#include "core/status.h"

namespace ts {
namespace blocks {

Status dspark_rmsnorm_inplace(backend::Stream& stream, uint16_t* x, int ldx, const float* gain_f32, int tokens,
                              int width, float eps);

// Out-of-place BF16 RMSNorm with F32 gain (dst may alias src when ld_dst == ld_src).
Status dspark_rmsnorm(backend::Stream& stream, const uint16_t* src, int ld_src, uint16_t* dst, int ld_dst,
                      const float* gain_f32, int tokens, int width, float eps);

Status dspark_scatter_ctx_kv(backend::Stream& stream, const uint16_t* k_in, const uint16_t* v_in, int ld_kv,
                             const float* k_norm_f32, uint16_t* k_ctx, uint16_t* v_ctx, const int32_t* tok_indices,
                             const int32_t* dst_positions, int count, int n_kv_heads, int head_dim, float eps,
                             float rope_theta, int max_ctx = 0);

Status dspark_blk_qk_norm_rope(backend::Stream& stream, uint16_t* q_blk, int ld_q, uint16_t* k_blk, int ld_kv,
                               const float* q_norm_f32, const float* k_norm_f32, int block_size, int ctx_len,
                               int n_heads, int n_kv_heads, int head_dim, float eps, float rope_theta);

Status dspark_blk_gqa_sdpa(backend::Stream& stream, const uint16_t* q_blk, int ld_q, const uint16_t* k_blk,
                           const uint16_t* v_blk, int ld_kv, const uint16_t* k_ctx, const uint16_t* v_ctx,
                           uint16_t* att_out, int ld_out, int block_size, int ctx_len, int n_heads, int n_kv_heads,
                           int head_dim);

// Dequantize one row `*tok_id_ptr` from GPU markov_w1 (table_dtype: 0=BF16, 1=Q8, 2=NVFP4) into BF16 out[dim].
Status dspark_markov_w1_lookup(backend::Stream& stream, const void* data, const void* scales, float gscale,
                               int table_dtype, int rows, int dim, int q8_group_size, const int32_t* tok_id_ptr,
                               uint16_t* out);

// Copy T rows of width W BF16 from src[t][0..W) (stride ld_src) into dst[t][capture_idx*W .. (capture_idx+1)*W) (stride ld_dst).
Status dspark_capture_layer(backend::Stream& stream, const uint16_t* src, int ld_src, uint16_t* dst, int ld_dst,
                            int capture_idx, int tokens, int width);

// Gather `count` rows of `width` BF16 elements: dst[i][c] = src[tok_indices[i]][c] (zero if tok_indices[i] < 0).
Status dspark_gather_rows(backend::Stream& stream, const uint16_t* src, int ld_src, const int32_t* tok_indices,
                          uint16_t* dst, int ld_dst, int count, int width);

// DFlash2 GroupedDynamicCausalConv (side: 0 = prepare, 1 = finish).
// x: BF16 [block_size, ld_x]; proj: BF16 [block_size, ld_proj] holding [2, conv_taps, hidden / conv_group_size];
// base_kernel: BF16 [2, conv_taps, hidden]; optional residual: BF16 [block_size, ld_res] (may alias out, not x);
// out: BF16 [block_size, ld_out] (must not alias x).
Status dspark_grouped_conv(backend::Stream& stream, const uint16_t* x, int ld_x, const uint16_t* proj, int ld_proj,
                           const uint16_t* base_kernel, const uint16_t* residual, int ld_res, uint16_t* out,
                           int ld_out, int block_size, int hidden, int conv_group_size, int conv_taps, int side);

// Exact per-row top-K over FP32 logits [rows, ld] across columns [0, cols).
// Writes descending-sorted (out_ids[r * k + j], out_vals[r * k + j]) for 1 <= k <= 32 (ties: smaller index wins).
Status dspark_topk_f32_rows(backend::Stream& stream, const float* logits, int rows, int ld, int cols, int k,
                            int32_t* out_ids, float* out_vals);

}  // namespace blocks
}  // namespace ts
