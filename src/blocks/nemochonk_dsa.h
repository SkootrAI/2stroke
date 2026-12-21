// Clean-room DeepSeek-style Sparse Attention (DSA) indexer and sparse attention kernels
// for NemoChonk-Nano-95B-A7B-Preview (>2K context, dsa_topk = 2048).
#pragma once

#include <cstddef>
#include <cstdint>

#include "backend/backend.h"
#include "blocks/state.h"
#include "blocks/step.h"
#include "core/status.h"

namespace ts {
namespace blocks {

// Store normalized indexer keys k_idx[tokens, ldk] (BF16, width index_head_dim) into
// per-layer k_cache[max_seqs, max_ctx, index_head_dim] (BF16).
Status nemochonk_dsa_store_k(backend::Stream& stream, const uint16_t* k_idx, int ldk, uint16_t* k_cache, int max_ctx,
                             const StepView& step, const SeqView& seqs, int index_head_dim);

// Fused LayerNorm + DSA K-cache store: normalizes wk_out[tokens, ldk] (BF16, width index_head_dim)
// using weight/bias/eps (weight and bias may be null) and writes BF16 keys directly into
// k_cache[max_seqs, max_ctx, index_head_dim].
Status nemochonk_dsa_layernorm_store_k(backend::Stream& stream, const uint16_t* wk_out, int ldk,
                                       const uint16_t* weight, const uint16_t* bias, float eps, uint16_t* k_cache,
                                       int max_ctx, const StepView& step, const SeqView& seqs, int index_head_dim);

#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA)
// Multi-CTA fused dsa.wk BF16 GEMV + LayerNorm + DSA K-cache store for small decode/verify batches
// (tokens in [1, 8], index_head_dim == 128, width % 64 == 0). Uses 64-128 CTAs for full SM/CU
// bandwidth saturation and an agent-scoped last-CTA barrier so LayerNorm + k_cache store runs in
// the same launch without a second kernel dispatch. done_cnt must point to a zero-initialized
// device uint32_t (reset to 0 by the last CTA before returning).
Status nemochonk_dsa_wk_layernorm_store_k(backend::Stream& stream, const uint16_t* wk, int width, const uint16_t* x,
                                          int ldx, const uint16_t* weight, const uint16_t* bias, float eps,
                                          uint16_t* k_cache, int max_ctx, uint16_t* tmp_buf, int ld_tmp,
                                          uint32_t* done_cnt, const StepView& step, const SeqView& seqs,
                                          int index_head_dim);
#endif

// Store new tokens' K and V from qkv[tokens, qkv_ld] (BF16, NoPE) into paged KV cache (any served KV codec).
// Supports both decode and prefill steps. pair_scales is [head_dim] FP32 for pair-scale codecs (else nullptr).
Status nemochonk_dsa_store_kv(backend::Stream& stream, const uint16_t* qkv, int qkv_ld, int k_off, int v_off,
                              const KvView& kv, int kv_layer, const StepView& step, const SeqView& seqs,
                              const float* pair_scales = nullptr);

// Backward-compatible FP16 wrapper.
Status nemochonk_dsa_store_kv_fp16(backend::Stream& stream, const uint16_t* qkv, int qkv_ld, int k_off, int v_off,
                                   const KvView& kv, int kv_layer, const StepView& step, const SeqView& seqs);

// Compute DSA indexer scores and select exact top-K causal KV positions for tokens in
// [tok_offset, tok_offset + chunk_tokens):
//   Score(t, s) = sum_{h=0..H-1} (alpha_idx * w_raw[t, h]) * ReLU(q_idx[t, h] . k_cache[seq, s])
// where alpha_idx = 1 / sqrt(n_index_heads * index_head_dim), s <= pos, and s == pos is pinned.
// scores_scratch must hold at least chunk_tokens * score_stride uint32_t elements (score_stride defaults to max_ctx).
// Writes topk_pos[t, 0..dsa_topk) and topk_cnt[t] = min(dsa_topk, pos + 1).
Status nemochonk_dsa_score_topk(backend::Stream& stream, const uint16_t* q_idx, int ldq, const uint16_t* w_raw, int ldw,
                                const uint16_t* k_cache, int max_ctx, uint32_t* scores_scratch, int32_t* topk_pos,
                                int32_t* topk_cnt, const StepView& step, const SeqView& seqs, int tok_offset,
                                int chunk_tokens, int n_index_heads, int index_head_dim, int dsa_topk,
                                int score_stride = 0);

// Sparse NoPE MQA/GQA attention over paged KV cache (any served KV codec) using selected topk_pos[t, 0..topk_cnt[t]).
// Computes exact FP32 online softmax and writes BF16 output to out[tokens, out_ld].
// Processes tokens in [start_token, step.tokens).
Status nemochonk_dsa_sparse_attn(backend::Stream& stream, const uint16_t* qkv, int qkv_ld, const KvView& kv,
                                 int kv_layer, const int32_t* topk_pos, const int32_t* topk_cnt, uint16_t* out,
                                 int out_ld, const StepView& step, const SeqView& seqs, int heads, int dsa_topk,
                                 float score_scale, int start_token = 0, const float* pair_scales = nullptr);

// Backward-compatible FP16 wrappers.
Status nemochonk_dsa_sparse_attn_fp16(backend::Stream& stream, const uint16_t* qkv, int qkv_ld, const KvView& kv,
                                      int kv_layer, const int32_t* topk_pos, const int32_t* topk_cnt, uint16_t* out,
                                      int out_ld, const StepView& step, const SeqView& seqs, int heads, int dsa_topk,
                                      float score_scale);

Status nemochonk_dsa_sparse_attn_fp16(backend::Stream& stream, const uint16_t* qkv, int qkv_ld, const KvView& kv,
                                      int kv_layer, const int32_t* topk_pos, const int32_t* topk_cnt, uint16_t* out,
                                      int out_ld, const StepView& step, const SeqView& seqs, int heads, int dsa_topk,
                                      float score_scale, int start_token);

}  // namespace blocks
}  // namespace ts
