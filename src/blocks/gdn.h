// Clean-room Gated DeltaNet (GDN) recurrent linear-attention block for hybrid models (e.g. Qwen3.8-27B).
// Runs causal depthwise conv1d + SiLU, L2-normalized delta-rule state update (BF16 state per value head,
// FP32 register accumulation), and gated RMSNorm (norm_weight * silu(z)) in two launches per layer.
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
  bool gate_sigmoid = false;  // false: silu(z) (Qwen3.5/3.8); true: sigmoid(z) (Qwen4)

  int qkv_dim() const { return (2 * k_heads + v_heads) * head_dim; }
  int v_dim() const { return v_heads * head_dim; }
  size_t conv_state_bytes() const { return static_cast<size_t>(conv_kernel - 1) * static_cast<size_t>(qkv_dim()) * 2; }
  size_t ssm_state_bytes() const { return static_cast<size_t>(v_heads) * head_dim * head_dim * 2; }
  size_t layer_state_bytes() const { return ((conv_state_bytes() + 255) / 256 * 256) + ssm_state_bytes(); }
};

struct GdnArgs {
  GdnShape shape;
  StepView step;
  SeqView seqs;
  void* fixed_data = nullptr;    // per-sequence fixed state buffer base
  size_t fixed_stride = 0;       // bytes per sequence in fixed_data
  size_t layer_state_offset = 0; // byte offset of this GDN layer inside a sequence's fixed state
  // Optional speculative scratch, with save_max_steps strides per batch row.
  // Replay backends store convolution checkpoints and opaque recurrence records
  // for 1..5 proposals plus the anchor. Commit them with gdn_commit_replay.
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
#if defined(TWOSTROKE_HAVE_HIP)
// Full T1 step including convolution. On success with launched == false, no kernel was queued.
Status try_gdn_recur_norm(backend::Stream& stream, const GdnArgs& args, bool& launched);
struct MatrixDesc;
// Optional T1 step plus FP8 projection. The matrix must stay immutable through stream completion and graph replay.
Status try_gdn_prefetch(backend::Stream& stream, const GdnArgs& args, const MatrixDesc& w,
                        uint16_t* y, int ldy, bool& launched);
#endif

// Elementwise in-place sigmoid output gate: y[t, i] = y[t, i] * sigmoid(gate[t, i]), BF16 -> BF16.
Status apply_silu_gate(backend::Stream& stream, uint16_t* y, int ldy, const uint16_t* gate, int ldg, int tokens, int width);

// Fast FP32 argmax over `rows` rows of `logits` ([rows][ld], checking [0, n)) into device `out_ids[rows]`.
Status argmax_f32(backend::Stream& stream, const float* logits, int n, int32_t* out_id);
Status argmax_f32_rows(backend::Stream& stream, const float* logits, int rows, int ld, int n, int32_t* out_ids);

// Device-side int32 matrix transpose: dst[c * rows + r] = src[r * cols + c] for r in [0, rows), c in [0, cols).
Status transpose_i32(backend::Stream& stream, const int32_t* src, int32_t* dst, int rows, int cols);

// Fast sm_80+ BF16 Tensor Core GEMM for tiny-N projections (e.g. GDN in_proj_ab, N <= 256, K % 32 == 0).
Status bf16_tiny_n_mma(backend::Stream& stream, const uint16_t* w, const uint16_t* x, int ldx, uint16_t* y, int ldy,
                       int m, int n, int k);

struct GdnCommitArgs {
  GdnShape shape;
  void* fixed_data = nullptr;
  size_t fixed_stride = 0;
  const void* save_steps = nullptr;
  size_t save_step_stride = 0;
  int save_max_steps = 0;
  int num_gdn_layers = 0;
  int batch = 0;
  int seqs[8] = {};
  int m_steps[8] = {};
};

// Commit accepted speculative verify steps in one fused launch across all GDN layers and batch rows:
// restores conv_state when m_steps[b] - 1 < save_max_steps and replays m_steps[b] rank-1 SSM updates.
bool gdn_supports_commit_replay();
Status gdn_commit_replay(backend::Stream& stream, const GdnCommitArgs& args);

}  // namespace blocks
}  // namespace ts
