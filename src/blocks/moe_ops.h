// Generic Sparse MoE GPU kernels shared across MoE model families (Qwen4, MiniCPM-5, etc.):
// - Softmax top-K router (moe_topk) and sigmoid + bias top-K router (moe_topk_sigmoid_bias)
// - Fused gate+up+SiLU expert GEMV/GEMM (BF16, NVFP4, FP8Block128)
// - Fused down_proj + top-K weighted combine + optional gated/ungated shared expert
#pragma once

#include <cstddef>
#include <cstdint>

#include "backend/backend.h"
#include "core/status.h"

namespace ts {
namespace blocks {

enum class MoeExpertFormat : int {
  kBF16 = 0,
  kNVFP4 = 1,        // per-expert T16 packed codes + T16 E4M3 scales + per-expert F32 global scale S[num_experts]
  kFP8Block128 = 2,  // per-expert F8_E4M3 [E, N, K] + F32 block scales [E, N/128, K/128]
  kNF4_G64 = 3,      // per-expert row-major NF4 packed codes [E, N, K/2] + E4M3 per-64 scales [E, N, K/64] + F32 S[E]
  kOctane = 4,       // per-expert Octane Tile-16x16 2D-WHT L=12 bitstream + OctaneExpertMeta[E]
};

struct MoeExpertsDesc {
  MoeExpertFormat format = MoeExpertFormat::kBF16;
  int num_experts = 0;
  int n = 0;  // output rows per expert (2*moe_ffn for gate_up, width for down)
  int k = 0;  // input cols per expert (width for gate_up, moe_ffn for down)
  const void* data = nullptr;            // [E, ...] device pointer
  const void* scales = nullptr;          // NVFP4: T16 E4M3 [E, ...]; FP8Block128: F32 [E, N/128, K/128]
  const float* global_scales = nullptr;  // NVFP4: F32 [E]
  int max_active_experts = 0;            // optional upper bound on active experts per call (e.g. 160 in 1085-slot LRU)
};

struct MoeScratch {
  int32_t* expert_offsets = nullptr;  // [num_experts + 1]
  int32_t* expert_tks = nullptr;      // [max_tokens * top_k]
  // The compact gfx1151 gate borrows the first 4 KiB before down clears it.
  // Keep this allocation separate from inputs, routing buffers and activations.
  float* down_accum = nullptr;        // [max_tokens * width]
  int32_t* active_experts = nullptr;  // optional [num_experts] compacted non-empty expert IDs (padded with -1)
  mutable bool smallb_packed = false;
  // Nonzero enables ordered sums on supported paths. down_accum must also fit [ordered_tokens * top_k * width].
  int ordered_tokens = 0;
};

// Softmax top-K router: FP32 softmax over num_experts, select top_k (deterministic tie-break: lower id),
// optionally renormalize selected weights to sum to 1 (and round to BF16).
Status moe_topk(backend::Stream& stream, const uint16_t* router_logits, int ld_logits, int32_t* topk_ids,
                float* topk_weights, int tokens, int num_experts, int top_k, bool norm_topk_prob);

// Sigmoid + bias top-K router: FP32 sigmoid over num_experts, select top_k (deterministic tie-break: lower id)
// by (score + bias[e]), then normalize weight = (score / sum_topk_score) * routed_scaling_factor.
Status moe_topk_sigmoid_bias(backend::Stream& s, const uint16_t* logits, const float* bias, int tokens,
                             int num_experts, int top_k, float routed_scaling_factor, int32_t* out_ids,
                             float* out_weights);

// Fused MoE gate_up + SiLU: for each token t and slot s in [0, top_k), expert e = topk_ids[t*top_k+s]:
// act[t*top_k + s, m] = silu(W_gate[e, m, :] . x[t, :]) * (W_up[e, m, :] . x[t, :]).
Status moe_gate_up_silu(backend::Stream& stream, const uint16_t* x, int ldx, const MoeExpertsDesc& w_gate_up,
                        const int32_t* topk_ids, uint16_t* act, int tokens, int top_k,
                        const MoeScratch* scratch = nullptr);

#if defined(TWOSTROKE_HAVE_HIP)
struct Fp8Args;
// Qwen4 four-token verification, eight routes per token. Use disjoint buffers and
// scratch with room for at least 33 offsets and 32 slots. If launched, the next
// down projection must use this same scratch on this stream. Otherwise run the ordinary router and gate.
Status try_moe_verify_router_gate(backend::Stream& s, const Fp8Args& down, const uint16_t* logits, int ld_logits,
                                  int32_t* ids, float* weights, bool norm, const uint16_t* x, int ldx,
                                  const MoeExpertsDesc& gate, uint16_t* act, MoeScratch& scratch, bool& launched);

// Single-row Qwen4. Select eight routes, project the shared expert and compute routed activations.
// Caller provides a separate 2048-word scratch row, valid through the gate launch and graph replays.
// If launched is false on success, no buffers were touched. Run the ordinary router and gate.
Status try_moe_router_gate(backend::Stream& s, const Fp8Args& down, const uint16_t* logits, int ld_logits,
                           int32_t* ids, float* weights, bool norm, const uint16_t* x, const MoeExpertsDesc& gate,
                           uint16_t* act, uint16_t* planes, bool& launched);
#endif

// Fused MoE down_proj + top_k weighted combine + optional shared expert:
// out[t, d] = sum_{slot} topk_weights[t*top_k + slot] * (W_down[e, d, :] . act[t*top_k + slot])
//           + scale * shared_out[t, d], where scale = sigmoid(shared_gate_logit[t]) if shared_gate_logit != nullptr,
//           or 1.0f (ungated) if shared_out != nullptr and shared_gate_logit == nullptr.
Status moe_down_combine(backend::Stream& stream, const uint16_t* act, const MoeExpertsDesc& w_down,
                        const int32_t* topk_ids, const float* topk_weights, const uint16_t* shared_out,
                        int ld_shared, const uint16_t* shared_gate_logit, int ld_sgate, uint16_t* out,
                        int ld_out, int tokens, int top_k, const MoeScratch* scratch = nullptr
#if defined(TWOSTROKE_HAVE_CUDA)
                        // If set true on return, the caller must finalize scratch->down_accum instead of reading out.
                        , bool* deferred_finalize = nullptr,
                        // Only pass scratch->down_accum just cleared by fp8_router_down on this stream.
                        const float* cleared_accum = nullptr
#endif
                        );

}  // namespace blocks
}  // namespace ts
