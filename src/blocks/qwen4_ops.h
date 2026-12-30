// Clean-room GPU kernels for Qwen4 MoE (Qwen4MoeForConditionalGeneration / Qwen4-35B-A3B):
// - 4-stream Gated Residual (Hyper-Connections): expand, grouped RMSNorm, SiLU/scale, stream mix, stream inject
// - Per-Layer N-gram Embedding (PLE): dot-product sqrt-sign sigmoid gate + dilated causal depthwise conv1d
// - Qwen4 router + shared_expert_gate fused BF16 GEMV
// (Shared Sparse MoE expert kernels live in blocks/moe_ops.h.)
#pragma once

#include <cstddef>
#include <cstdint>

#include "backend/backend.h"
#include "blocks/matrix.h"
#include "blocks/step.h"
#include "core/status.h"

namespace ts {
namespace blocks {

// Expand single-stream x[T][ldx] BF16 -> C-stream hyper[T][C*width] BF16 (replicated C times).
Status qwen4_hc_expand(backend::Stream& stream, const uint16_t* x, int ldx, uint16_t* hyper, int tokens, int hc_count,
                       int width);

// Grouped RMSNorm: x[T][C*D] BF16 -> out[T][C*D] BF16.
// Each group c in [0, C) is normalized independently over D elements in FP32, then multiplied by (gain_bias + gain[c*D+d]).
Status qwen4_grouped_rmsnorm(backend::Stream& stream, const uint16_t* x, const uint16_t* gain, uint16_t* out,
                             int tokens, int groups, int group_size, float eps, float gain_bias = 1.0f);

// In-place scaled SiLU: x[i] = silu(x[i] * scale) for i in [0, count), BF16.
Status qwen4_silu_scale_inplace(backend::Stream& stream, uint16_t* x, int count, float scale);

#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA)
// Strided in-place scaled SiLU: x[t * ld + c] = silu(x[t * ld + c] * scale) for t in [0, tokens), c in [0, cols).
Status qwen4_silu_scale_strided(backend::Stream& stream, uint16_t* x, int tokens, int cols, int ld, float scale);
#endif

#if defined(TWOSTROKE_HAVE_HIP)
// Fused strided scaled SiLU + FP8 E4M3FN row quantization on gfx12 (width == 256, 64 threads/block x 4 elems/thread).
Status qwen4_silu_scale_fp8_quant_gfx12(backend::Stream& stream, const uint16_t* hc_down, int ld_down, int tokens,
                                        int width, float scale, uint8_t* out_fp8, float* out_sc);
#endif

// Mix C normalized streams using sigmoid(up_logits):
// out[t][d] = (1/C) * sum_{c=0..C-1} sigmoid(up_logits[t][c*D+d]) * h_norm[t][c*D+d].
Status qwen4_hc_mix_streams(backend::Stream& stream, const uint16_t* h_norm, const uint16_t* up_logits, uint16_t* out,
                            int ld_out, int tokens, int hc_count, int width);

// Inject sublayer output into C-stream hyper residual in-place:
// w_c = 2 * sigmoid(inject_logits[t][c] / C); hyper[t][c*D+d] += w_c * sub_out[t][d].
Status qwen4_hc_inject(backend::Stream& stream, uint16_t* hyper, const uint16_t* sub_out, int ld_sub,
                       const uint16_t* inject_logits, int ld_inj, int tokens, int hc_count, int width);

// Fused HC silu_scale + BF16 up_proj + hc_mix_streams (3 launches -> 1 launch):
// For each (t, d):
//   act[k] = round_bf16(silu(hc_down[t, k] / C))
//   up_c   = round_bf16(dot(up_w[c * width + d, :], act[:]))
//   out[t, d] = (1/C) * sum_{c=0..C-1} sigmoid(up_c) * h_norm[t, c * width + d]
Status qwen4_hc_silu_up_mix(backend::Stream& stream, const uint16_t* h_norm, const uint16_t* hc_down, int ld_down,
                            const uint16_t* up_w, uint16_t* out, int ld_out, int tokens, int hc_count, int width,
                            int hc_lowrank);

// Fused HC silu_scale + FP8 (E4M3FN) up_proj + hc_mix_streams (3 launches -> 1 launch):
// Handles both per-row F32 scales (up_w.scales != nullptr) and segment/scalar F32 scales (up_w.segments).
Status qwen4_hc_silu_up_mix_fp8(backend::Stream& stream, const uint16_t* h_norm, const uint16_t* hc_down, int ld_down,
                                const MatrixDesc& up_w, uint16_t* out, int ld_out, int tokens, int hc_count, int width,
                                int hc_lowrank);

// Fused HC inject + next grouped RMSNorm (2 launches -> 1 launch, eliminates re-reading hyper):
//   w_c = 2 * sigmoid(inject_logits[t, c] / C)
//   hyper[t, c, d] = round_bf16(hyper[t, c, d] + w_c * sub_out[t, d])
//   hc_norm_out[t, c, d] = rmsnorm(hyper[t, c, :], next_gain[c, :], eps, gain_bias)
Status qwen4_hc_inject_rmsnorm(backend::Stream& stream, uint16_t* hyper, const uint16_t* sub_out, int ld_sub,
                               const uint16_t* inject_logits, int ld_inj, const uint16_t* next_gain,
                               uint16_t* hc_norm_out, int tokens, int hc_count, int width, float eps,
                               float gain_bias = 1.0f);
#if defined(TWOSTROKE_HAVE_HIP)
// Optional immutable packed down matrix. On success prefetched identifies its device data
// if queued, or is null. The same weight allocation must outlive stream and graph use.
// Optional hc_norm_fp8[tokens, hc_count*width] + hc_norm_sc[tokens] fuse E4M3FN row quantization
// on gfx12; when launched, *fp8_quantized (if non-null) is set to true.
// On gfx12 with hc_norm_fp8 && hc_norm_sc and tokens >= 16, hc_norm_out may be nullptr to skip BF16 writes.
Status qwen4_hc_inject_rmsnorm(backend::Stream& stream, uint16_t* hyper, const uint16_t* sub_out, int ld_sub,
                               const uint16_t* inject_logits, int ld_inj, const uint16_t* next_gain,
                               uint16_t* hc_norm_out, int tokens, int hc_count, int width, float eps,
                               float gain_bias, const MatrixDesc* next_down, const void*& prefetched,
                               uint8_t* hc_norm_fp8 = nullptr, float* hc_norm_sc = nullptr,
                               bool* fp8_quantized = nullptr);
#endif

#if defined(TWOSTROKE_HAVE_CUDA)
// Only after deferred MoE finalize. Three tokens, four HC streams, width 2048.
Status qwen4_moe_finalize_hc(backend::Stream& stream, uint16_t* hyper, const uint16_t* shared_out, int ld_shared,
                             const uint16_t* inject, int ld_inj, const uint16_t* next_gain, uint16_t* hc_norm_out,
                             float eps, const float* down_accum, const uint16_t* gate, int ld_gate);
#endif

// PLE stream gating:
// For each (t, c): dot = sum_d (key_normed[t,c,d] * query_normed[t,c,d]) / sqrt(D)
// g = sqrt(max(|dot|, 1e-6)) * sign(dot); gv[t,c,d] = sigmoid(g) * value[t,d].
Status qwen4_ple_gate(backend::Stream& stream, const uint16_t* key_normed, const uint16_t* query_normed,
                      const uint16_t* value, int ld_val, uint16_t* gv_out, int tokens, int hc_count, int width);

// Broadcast-add single-stream x[T][ldx] BF16 into all C streams of hyper[T][C*width] BF16 in-place.
Status qwen4_hc_add_broadcast(backend::Stream& stream, uint16_t* hyper, const uint16_t* x, int ldx, int tokens,
                              int hc_count, int width);

#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA)
// Fused HC broadcast-add + grouped RMSNorm (2 launches -> 1 launch, eliminates hyper re-read):
//   hyper[t, c, d] = round_bf16(hyper[t, c, d] + x[t, d])
//   hc_norm_out[t, c, d] = rmsnorm(hyper[t, c, :], gain[c, :], eps, gain_bias)
Status qwen4_hc_add_broadcast_rmsnorm(backend::Stream& stream, uint16_t* hyper, const uint16_t* x, int ldx,
                                      const uint16_t* gain, uint16_t* hc_norm_out, int tokens, int hc_count, int width,
                                      float eps, float gain_bias = 1.0f);
#if defined(TWOSTROKE_HAVE_HIP)
Status qwen4_hc_add_broadcast_rmsnorm(backend::Stream& stream, uint16_t* hyper, const uint16_t* x, int ldx,
                                      const uint16_t* gain, uint16_t* hc_norm_out, int tokens, int hc_count, int width,
                                      float eps, float gain_bias, const MatrixDesc* next_down, const void*& prefetched);
#endif

// Fused gather BF16 rows + grouped RMSNorm (2 launches -> 1 launch, eliminates intermediate HBM roundtrip):
// For each (t, g): src_row = row_indices[t]; x = (0 <= src_row < max_src_rows) ? src[src_row][g*D..(g+1)*D) : 0;
// out[t][g*D+d] = rmsnorm(x, gain[g*D+d], eps, gain_bias).
Status qwen4_gather_grouped_rmsnorm(backend::Stream& stream, const uint16_t* src, const int32_t* row_indices,
                                    int max_src_rows, const uint16_t* gain, uint16_t* out, int tokens, int groups,
                                    int group_size, float eps, float gain_bias = 1.0f);
#endif

// Gather BF16 rows by device index: dst[r][0..row_width) = src[row_indices[r]][0..row_width).
Status qwen4_gather_bf16_rows(backend::Stream& stream, const uint16_t* src, const int32_t* row_indices, uint16_t* dst,
                              int rows, int row_width, int max_src_rows);

// Restore PLE conv1d state from save_steps[b * save_max_steps + (m - 1)] into fixed_data[seq] on speculative rollback.
Status qwen4_restore_ple_state(backend::Stream& stream, void* fixed_data, size_t fixed_stride, const void* save_steps,
                               size_t save_step_stride, size_t ple_state_offset, size_t ple_state_bytes,
                               int save_max_steps, int seq, int row_idx, int m_accepted);

// PLE dilated causal depthwise conv1d (kernel=4, dilation=3, state_len=9) + SiLU + residual add into hyper:
// hyper[t, ch] += gv[t, ch] + silu(conv1d_dilated(gv_normed, conv_w, state))
// Optional save_steps checkpoints updated conv state per step t < save_max_steps for MTP speculative rollback.
Status qwen4_ple_dilated_conv_add(backend::Stream& stream, const uint16_t* gv_normed, const uint16_t* gv,
                                  const uint16_t* conv_weight, void* fixed_data, size_t fixed_stride,
                                  size_t ple_state_offset, uint16_t* hyper, const StepView& step, const SeqView& seqs,
                                  int channels, int kernel_size, int dilation, void* save_steps = nullptr,
                                  size_t save_step_stride = 0, int save_max_steps = 0);

// High-CTA BF16 router (+ optional stacked shared_expert_gate) GEMV for decode / small-B verify (tokens <= 8):
// 1 CTA per output row (e.g. 257 CTAs for 256 experts + 1 shared gate), 128 threads splitting K.
Status qwen4_router_sgate_bf16(backend::Stream& stream, const uint16_t* w, const uint16_t* x, int ldx, uint16_t* y,
                               int ldy, int tokens, int n, int k);

// GPU-resident n-gram table gather (--ngram-offload=gpu):
// table_dtype: 0=BF16, 1=INT8 (per-row F32 scale), 2=FP8_E4M3 (per-row F32 scale),
//              3=U8 per-row packed symmetric INT4, 4=U8 packed symmetric INT6 (block-wise F32 scale),
//              5=U8 block-wise NF4 (block-wise F32 scale).
// row_ids: [tokens * ngram_heads] int64 global row indices into contiguous table [total_rows, head_dim].
// out: [tokens, ngram_heads * head_dim] BF16.
Status qwen4_ngram_gather(backend::Stream& stream, const void* table_data, const float* table_scales, int table_dtype,
                          int64_t total_rows, const int64_t* row_ids, uint16_t* out, int tokens, int ngram_heads,
                          int head_dim, int scale_blocks = 1);

// GPU-resident n-gram hash + per-seq context update (--ngram-offload=gpu):
// Computes [step.tokens * ngram_heads] global row IDs into out_row_ids directly from StepView device arrays,
// then updates prev_ctx[seq * (ngram_size - 1) ..] with the last (ngram_size - 1) tokens of each live row.
// Capturable in HIP/CUDA/Metal graphs so speculative draft+verify collapses into a single graph.
Status qwen4_ngram_hash(backend::Stream& stream, const StepView& step, int64_t* prev_ctx, const int64_t* multipliers,
                        const int64_t* head_vocab_sizes, const int64_t* head_offsets, int64_t eos_token_id,
                        int ngram_size, int heads_per_ngram, int max_seqs, int64_t* out_row_ids);

}  // namespace blocks
}  // namespace ts
