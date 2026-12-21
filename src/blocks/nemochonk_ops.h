// Clean-room GPU compute block for NemoChonk-Nano-95B-A7B-Preview:
// - Wide Residual (3-stream init, fused read+RMSNorm, fused write)
// - Gated Delta Product (GDP): causal depthwise conv1d+SiLU, Householder delta-rule recurrence,
//   Mamba2 gate-before-norm, and speculative state restore
// - Clamped squared-ReLU and single-stream BF16 residual add
// - Latent MoE sigmoid+bias top-K router and MXFP4 (1x32 UE8M0) expert kernels
// - MTP dual-RMSNorm fusion concat and full mean-centered LayerNorm (for DSA)
#pragma once

#include <cstddef>
#include <cstdint>

#include "backend/backend.h"
#include "blocks/step.h"
#include "core/status.h"

namespace ts {
namespace blocks {

// ---- Wide Residual (num_residuals = 3, max_forget = 0.1) ----

// Replicate emb[t, 0..dim) into R[t, s, 0..dim) for s in [0, num_res).
Status nemochonk_wide_init(backend::Stream& stream, const uint16_t* emb, int lde, uint16_t* R, int tokens, int num_res,
                           int dim);

// Fused wide-residual read + BF16 cast + RMSNorm (direct norm_w, not 1 + w):
//   r_s = sigmoid(float(read_logit[s]))
//   x_mix = bf16(sum_s r_s * float(R[t, s, d]))
//   out[t, d] = bf16(x_mix * rsqrt(mean(x_mix^2) + eps) * float(norm_w[d]))
Status nemochonk_wide_read_rmsnorm(backend::Stream& stream, const uint16_t* R, const uint16_t* read_logit,
                                   const uint16_t* norm_w, uint16_t* out, int ldo, int tokens, int num_res, int dim,
                                   float eps);

// Fused wide-residual write:
//   w_s = 2.0f * sigmoid(float(write_logit[s]))
//   rho_s = 1.0f - max_forget * sigmoid(-float(ret_logit[s]))
//   u = float(u1[t, d]) + (u2_opt ? float(u2_opt[t, d]) : 0.0f)
//   R[t, s, d] = bf16(rho_s * float(R[t, s, d]) + w_s * u)
Status nemochonk_wide_write(backend::Stream& stream, uint16_t* R, const uint16_t* u1, int ldu1, const uint16_t* u2_opt,
                            int ldu2, const uint16_t* write_logit, const uint16_t* ret_logit, float max_forget,
                            int tokens, int num_res, int dim);

// Fused wide-residual write followed immediately by wide-residual read + RMSNorm on the updated R:
//   Updates R[t, s, d] identically to nemochonk_wide_write, then computes
//   x_mix = bf16(sum_s sigmoid(read_logit[s]) * float(R[t, s, d])) and
//   out[t, d] = bf16(x_mix * rsqrt(mean(x_mix^2) + eps) * float(norm_w[d])).
//   When out2 != nullptr, simultaneously computes a second read + RMSNorm (read_logit2, norm_w2) into out2.
Status nemochonk_wide_write_read_rmsnorm(backend::Stream& stream, uint16_t* R, const uint16_t* u1, int ldu1,
                                         const uint16_t* u2_opt, int ldu2, const uint16_t* write_logit,
                                         const uint16_t* ret_logit, float max_forget, const uint16_t* read_logit,
                                         const uint16_t* norm_w, uint16_t* out, int ldo, int tokens, int num_res,
                                         int dim, float eps, const uint16_t* read_logit2 = nullptr,
                                         const uint16_t* norm_w2 = nullptr, uint16_t* out2 = nullptr, int ldo2 = 0);

// ---- Gated Delta Product (GDP: J = 3 Householder steps, H = 24, d_qk = 128, d_v = 64, K_c = 4) ----

// Causal depthwise conv1d (no bias, left zero-pad) + SiLU.
// Per-sequence conv state [kernel_size - 1, channels] BF16 at fixed_data + seq * fixed_stride + state_off.
// Supports in-place (x == out) and out-of-place, decode and multi-token prefill/verify, plus optional
// per-step state checkpointing into save_steps for MTP rollback.
Status nemochonk_gdp_conv1d_silu(backend::Stream& stream, const uint16_t* x, int ldx, const uint16_t* weight,
                                 void* fixed_data, size_t fixed_stride, size_t state_off, uint16_t* out, int ldo,
                                 const StepView& step, const SeqView& seqs, int channels, int kernel_size,
                                 void* save_steps = nullptr, size_t save_step_stride = 0, int save_max_steps = 0);

// Gated Delta Product recurrence on FP32 state S[n_heads, d_v, d_qk] at fixed_data + seq * fixed_stride + state_off:
//   - L2 normalize q[t, h] and k[t, h, j] along d_qk in FP32 with eps = 1e-6f.
//   - g = -expf(a_log[h]) * softplus(a[t, h] + dt_bias[h]) (linear for u > 20.0f).
//   - beta[j] = sigmoid(b[t, h, j]).
//   - S *= expf(g) once per token, then J Householder updates:
//       pred = S @ k_hat[j]; delta = beta[j] * (v[j] - pred); S += outer(delta, k_hat[j]).
//   - Readout once after J updates: y_out[t, h] = (1 / sqrt(d_qk)) * (S @ q_hat).
// Supports decode and multi-token prefill/verify, plus optional per-step FP32 state checkpointing in save_steps.
Status nemochonk_gdp_recurrence(backend::Stream& stream, const uint16_t* q, int ldq, const uint16_t* k, int ldk,
                                const uint16_t* v, int ldv, const uint16_t* a, int lda, const uint16_t* b, int ldb,
                                const uint16_t* a_log, const uint16_t* dt_bias, void* fixed_data, size_t fixed_stride,
                                size_t state_off, uint16_t* y_out, int ldy, const StepView& step, const SeqView& seqs,
                                int n_heads, int d_qk, int d_v, int num_householder, void* save_steps = nullptr,
                                size_t save_step_stride = 0, int save_max_steps = 0);

// Mamba2 gate-before-norm: u = y * SiLU(z), then grouped RMSNorm over d_v per head with direct o_norm_w[h * d_v + d].
Status nemochonk_gdp_mamba2_gate_norm(backend::Stream& stream, const uint16_t* y, int ldy, const uint16_t* z, int ldz,
                                      const uint16_t* o_norm_w, uint16_t* out, int ldo, int tokens, int n_heads,
                                      int d_v, float eps);

// Restore GDP state (conv or FP32 SSM state) from save_steps[row_idx * save_max_steps + (m_accepted - 1)] into
// fixed_data[seq] on speculative rollback.
Status nemochonk_restore_gdp_state(backend::Stream& stream, void* fixed_data, size_t fixed_stride,
                                   const void* save_steps, size_t save_step_stride, size_t state_off,
                                   size_t state_bytes, int save_max_steps, int seq, int row_idx, int m_accepted);

// ---- Clamped Squared-ReLU & Residual Helpers ----

// In-place BF16 clamped squared-ReLU: v = max(0, clamp * tanh(x / clamp)); x = bf16(v * v).
Status nemochonk_clamped_sq_relu(backend::Stream& stream, uint16_t* x, int64_t count, float clamp = 16.0f);

// In-place BF16 residual add: dst[t, d] += src[t, d].
Status nemochonk_add_bf16(backend::Stream& stream, uint16_t* dst, int ldd, const uint16_t* src, int lds, int tokens,
                          int dim);

// ---- Latent MoE Routing & MXFP4 (1x32 UE8M0) Expert Kernels ----

// Sigmoid + bias top-K router:
//   s = sigmoid(logits), select topk on (s + router_biases[e]) (tie-break: lower expert id),
//   top_w[t, k] = routed_scale * s_k / sum_j(s_j).
Status nemochonk_moe_topk(backend::Stream& stream, const uint16_t* logits, int ldl, const float* router_biases,
                          int32_t* top_idx, float* top_w, int tokens, int num_experts, int topk, float routed_scale);

// Fused MXFP4 (1x32 UE8M0) W1 projection + clamped squared-ReLU:
//   w1_u8: [E, expert_hidden, latent_dim / 2] (low nibble = even k, high nibble = odd k),
//   w1_scale_u8: [E, expert_hidden, latent_dim / 32] (UE8M0),
//   mid: [tokens * topk, expert_hidden] BF16.
Status nemochonk_mxfp4_moe_w1_act(backend::Stream& stream, const uint16_t* x_lat, int ldx, const uint8_t* w1_u8,
                                  const uint8_t* w1_scale_u8, const int32_t* top_idx, uint16_t* mid, int tokens,
                                  int topk, int expert_hidden, int latent_dim, float clamp = 16.0f);

// Pre-allocate MXFP4 decode/spec reduction scratch outside CUDA/HIP graph capture so warm_graphs()
// captures the fast atomic-reduction decode kernel. No-op on Metal.
Status nemochonk_mxfp4_prealloc(backend::Stream& stream, int max_tokens, int latent_dim);

// Fused MXFP4 (1x32 UE8M0) W2 down-projection + top-K weighted reduction (+ optional RMSNorm when rms_norm_w != null):
//   w2_u8: [E, latent_dim, expert_hidden / 2],
//   w2_scale_u8: [E, latent_dim, expert_hidden / 32],
//   out_lat[t, d] = bf16(sum_{k=0..topk-1} top_w[t, k] * (mid[t, k] @ W2[top_idx[t, k], d]^T)),
//   optionally followed by RMSNorm(out_lat[t], rms_norm_w, rms_eps) over latent_dim.
Status nemochonk_mxfp4_moe_w2_reduce(backend::Stream& stream, const uint16_t* mid, const uint8_t* w2_u8,
                                     const uint8_t* w2_scale_u8, const int32_t* top_idx, const float* top_w,
                                     uint16_t* out_lat, int ldo, int tokens, int topk, int latent_dim,
                                     int expert_hidden, const uint16_t* rms_norm_w = nullptr, float rms_eps = 1e-5f);

#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA) || defined(TWOSTROKE_HAVE_METAL)
// In-place GPU repack of MXFP4 W2 from row-major:
//   w2_u8:       [E, N, K/2]   (low nibble = even k, high nibble = odd k)
//   w2_scale_u8: [E, N, K/32]  (UE8M0)
// to column-major:
//   w2_u8:       [E, K, N/2]   (low nibble = even n, high nibble = odd n)
//   w2_scale_u8: [E, K/32, N]  (UE8M0)
// Uses a temporary GPU scratch buffer (up to ~25.5 MiB on CUDA/HIP for batch_e = 16, or ~13 MiB
// on Metal for batch_e = 8 at N=768, K=4096). Requires (latent_dim % 32) == 0 and (expert_hidden % 32) == 0.
Status nemochonk_mxfp4_repack_w2_colmajor(backend::Stream& stream, uint8_t* w2_u8, uint8_t* w2_scale_u8,
                                          int num_experts, int latent_dim, int expert_hidden);

// Lossless sparse column-major MXFP4 W2 down-projection + top-K weighted reduction (+ optional RMSNorm):
//   w2_col_u8:       [E, K, N/2]   (low nibble = even n, high nibble = odd n)
//   w2_col_scale_u8: [E, K/32, N]  (UE8M0)
// Skips zero activations in mid exactly (0.0000 KL) across decode/verify (tokens < 32 on CUDA/HIP,
// tokens < 16 on Metal), and uses column-major B-tile loading in the grouped prefill kernels.
// Requires (latent_dim % 32) == 0 and (expert_hidden % 32) == 0.
Status nemochonk_mxfp4_moe_w2_reduce_colmajor(backend::Stream& stream, const uint16_t* mid, const uint8_t* w2_col_u8,
                                              const uint8_t* w2_col_scale_u8, const int32_t* top_idx,
                                              const float* top_w, uint16_t* out_lat, int ldo, int tokens, int topk,
                                              int latent_dim, int expert_hidden, const uint16_t* rms_norm_w = nullptr,
                                              float rms_eps = 1e-5f);
#endif

// GGML Q8_0 linear projection to FP32 logits (for Q8_0 output.weight / lm_head):
//   w_q8_0: U8 [out_rows, in_dim / 32, 34] (2-byte FP16 scale + 32 x int8 per block),
//   x: [tokens, ldx] BF16,
//   out: [tokens, ldo] FP32.
Status nemochonk_q8_0_linear_f32(backend::Stream& stream, const uint16_t* x, int ldx, const uint8_t* w_q8_0, float* out,
                                 int ldo, int tokens, int out_rows, int in_dim);

// Split 16B-aligned Q8_0 linear projection to FP32 logits (for repacked output.weight / lm_head):
//   w_codes: [out_rows, in_dim] int8_t (16-byte aligned per row),
//   w_scales: [out_rows, in_dim / 32] uint16_t (FP16 bit pattern per 32-element block),
//   x: [tokens, ldx] BF16,
//   out: [tokens, ldo] FP32.
Status nemochonk_q8_0_split_linear_f32(backend::Stream& stream, const uint16_t* x, int ldx, const int8_t* w_codes,
                                       const uint16_t* w_scales, float* out, int ldo, int tokens, int out_rows,
                                       int in_dim);

// ---- MTP Fusion & LayerNorm (for DSA) ----

// Writes [RMSNorm(e, norm_e, eps), RMSNorm(h, norm_h, eps)] into out_concat[tokens, 2 * dim] BF16.
Status nemochonk_mtp_fuse_norm_concat(backend::Stream& stream, const uint16_t* e, int lde, const uint16_t* h, int ldh,
                                      const uint16_t* norm_e, const uint16_t* norm_h, uint16_t* out_concat, int tokens,
                                      int dim, float eps);

// Fused dual RMSNorm on the same BF16 input x: reads x once, computes inv_rms once, writes out1 (w1) and out2 (w2).
Status nemochonk_dual_rmsnorm_bf16(backend::Stream& stream, const uint16_t* x, const uint16_t* w1, uint16_t* out1,
                                   const uint16_t* w2, uint16_t* out2, int tokens, int ld, int dim, float eps);

// Fused in-place BF16 residual add + RMSNorm:
//   inout_h[t, d] = bf16(inout_h[t, d] + u1[t, d] + (u2_opt ? u2_opt[t, d] : 0))
//   out_norm[t, d] = bf16(inout_h[t, d] * inv_rms * norm_w[d])
Status nemochonk_add_rmsnorm_bf16(backend::Stream& stream, uint16_t* inout_h, const uint16_t* u1,
                                  const uint16_t* u2_opt, const uint16_t* norm_w, uint16_t* out_norm, int tokens,
                                  int ld, int dim, float eps);

// Full mean-centered LayerNorm in FP32: (x - mean) / sqrt(var + eps) * weight + bias.
// weight and bias may be null (defaults to 1.0 and 0.0).
Status nemochonk_layernorm(backend::Stream& stream, const uint16_t* x, int ldx, const uint16_t* weight,
                           const uint16_t* bias, uint16_t* out, int ldo, int tokens, int dim, float eps);

}  // namespace blocks
}  // namespace ts
