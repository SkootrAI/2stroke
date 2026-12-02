// Clean-room Gated DeltaNet (GDN) recurrent linear-attention block for hybrid models (e.g. Qwen3.8-27B).
// Runs causal depthwise conv1d + SiLU, L2-normalized delta-rule state update (FP32 state per value head),
// and gated RMSNorm (norm_weight * silu(z)) in two launches per layer.
#pragma once

#include <cstddef>
#include <cstdint>

#include "backend/backend.h"
#include "blocks/step.h"
#include "core/status.h"

namespace ts {
namespace blocks {

struct GdnShape {
  int k_heads = 16;
  int v_heads = 48;
  int head_dim = 128;
  int conv_kernel = 4;
  float rms_eps = 1e-6f;

  int qkv_dim() const { return (2 * k_heads + v_heads) * head_dim; }
  int v_dim() const { return v_heads * head_dim; }
  size_t conv_state_bytes() const { return static_cast<size_t>(conv_kernel - 1) * static_cast<size_t>(qkv_dim()) * 2; }
  size_t ssm_state_bytes() const { return static_cast<size_t>(v_heads) * head_dim * head_dim * 4; }
  size_t layer_state_bytes() const { return ((conv_state_bytes() + 255) / 256 * 256) + ssm_state_bytes(); }
};

struct GdnArgs {
  GdnShape shape;
  StepView step;
  SeqView seqs;
  void* fixed_data = nullptr;    // per-sequence fixed state buffer base
  size_t fixed_stride = 0;       // bytes per sequence in fixed_data
  size_t layer_state_offset = 0; // byte offset of this GDN layer inside a sequence's fixed state
  // Optional per-token state checkpoint buffer for speculative verify (row 0 only).
  // When non-null, post-step state after token t in [0, save_max_steps) is written at
  // save_steps + t * save_step_stride + layer_state_offset.
  void* save_steps = nullptr;
  size_t save_step_stride = 0;
  int save_max_steps = 0;

  // Weights (device pointers)
  const uint16_t* conv_weight = nullptr;  // [qkv_dim][conv_kernel] BF16
  const uint16_t* a_log_bf16 = nullptr;   // [v_heads] BF16 (or FP32 if a_log != nullptr)
  const float* a_log = nullptr;           // [v_heads] FP32 (optional)
  const uint16_t* dt_bias = nullptr;      // [v_heads] BF16 (or FP32 if dt_bias_f32 != nullptr)
  const float* dt_bias_f32 = nullptr;     // [v_heads] FP32 (optional)
  const uint16_t* norm_weight = nullptr;  // [head_dim] BF16 (or FP32 if norm_weight_f32 != nullptr)
  const float* norm_weight_f32 = nullptr; // [head_dim] FP32 (optional)

  // Activations (device pointers, [tokens][ld])
  uint16_t* qkv = nullptr;       // in/out [tokens][qkv_ld] BF16 (conv1d+silu applied in-place)
  int qkv_ld = 0;
  const uint16_t* z = nullptr;   // [tokens][z_ld] BF16 (output gate)
  int z_ld = 0;
  const uint16_t* a = nullptr;   // [tokens][a_ld] BF16 (decay input)
  int a_ld = 0;
  const uint16_t* b = nullptr;   // [tokens][b_ld] BF16 (beta input)
  int b_ld = 0;
  uint16_t* out = nullptr;       // [tokens][out_ld] BF16 (gated RMSNorm output, feeds out_proj)
  int out_ld = 0;
};

Status gdn_forward(backend::Stream& stream, const GdnArgs& args);

// Elementwise in-place sigmoid output gate: y[t, i] = y[t, i] * sigmoid(gate[t, i]), BF16 -> BF16.
Status apply_silu_gate(backend::Stream& stream, uint16_t* y, int ldy, const uint16_t* gate, int ldg, int tokens, int width);

// Fast single-row FP32 argmax: writes argmax over [0, n) of logits into *out_id (device int32).
Status argmax_f32(backend::Stream& stream, const float* logits, int n, int32_t* out_id);

}  // namespace blocks
}  // namespace ts
