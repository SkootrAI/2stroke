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

// Store new tokens' K and V from qkv[tokens, qkv_ld] (BF16, NoPE) into paged FP16 KV cache.
// Supports both decode and prefill steps.
Status nemochonk_dsa_store_kv_fp16(backend::Stream& stream, const uint16_t* qkv, int qkv_ld, int k_off, int v_off,
                                   const KvView& kv, int kv_layer, const StepView& step, const SeqView& seqs);

// Compute DSA indexer scores and select exact top-K causal KV positions for tokens in
// [tok_offset, tok_offset + chunk_tokens):
//   Score(t, s) = sum_{h=0..H-1} (alpha_idx * w_raw[t, h]) * ReLU(q_idx[t, h] . k_cache[seq, s])
// where alpha_idx = 1 / sqrt(n_index_heads * index_head_dim), s <= pos, and s == pos is pinned.
// scores_scratch must hold at least chunk_tokens * max_ctx uint32_t elements.
// Writes topk_pos[t, 0..dsa_topk) and topk_cnt[t] = min(dsa_topk, pos + 1).
Status nemochonk_dsa_score_topk(backend::Stream& stream, const uint16_t* q_idx, int ldq, const uint16_t* w_raw, int ldw,
                                const uint16_t* k_cache, int max_ctx, uint32_t* scores_scratch, int32_t* topk_pos,
                                int32_t* topk_cnt, const StepView& step, const SeqView& seqs, int tok_offset,
                                int chunk_tokens, int n_index_heads, int index_head_dim, int dsa_topk);

// Sparse NoPE MQA/GQA attention over paged FP16 KV cache using selected topk_pos[t, 0..topk_cnt[t]).
// Computes exact FP32 online softmax and writes BF16 output to out[tokens, out_ld].
Status nemochonk_dsa_sparse_attn_fp16(backend::Stream& stream, const uint16_t* qkv, int qkv_ld, const KvView& kv,
                                      int kv_layer, const int32_t* topk_pos, const int32_t* topk_cnt, uint16_t* out,
                                      int out_ld, const StepView& step, const SeqView& seqs, int heads, int dsa_topk,
                                      float score_scale);

// Overload that processes only tokens in [start_token, step.tokens), leaving [0, start_token) untouched
// (used when a dense prefix is handled separately by FlashAttention).
Status nemochonk_dsa_sparse_attn_fp16(backend::Stream& stream, const uint16_t* qkv, int qkv_ld, const KvView& kv,
                                      int kv_layer, const int32_t* topk_pos, const int32_t* topk_cnt, uint16_t* out,
                                      int out_ld, const StepView& step, const SeqView& seqs, int heads, int dsa_topk,
                                      float score_scale, int start_token);

}  // namespace blocks
}  // namespace ts
