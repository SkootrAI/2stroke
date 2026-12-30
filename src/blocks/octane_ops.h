// Clean-room runtime reader and GPU kernels for Octane (kOctane) quantized matrices.
// Supports unified E = 1 dense matrices (via LinearArgs / SwigluArgs) and E >= 1 MoE expert stacks.
#pragma once

#include <cstdint>

#include "backend/backend.h"
#include "blocks/linear.h"
#include "blocks/mlp.h"
#include "blocks/moe_ops.h"
#include "core/status.h"

namespace ts {
namespace blocks {

// 32-byte per-expert metadata stored in `<base>.octane_meta` (U8, shape [E, 32]).
struct alignas(8) OctaneExpertMeta {
  uint64_t bit_offset_bytes;  // byte offset of expert e's tile-row bitstream inside `<base>.octane`
  uint64_t seed_in;           // 64-bit SplitMix64 seed for input Rademacher signs[K] (0 = no input WHT)
  uint64_t seed_out;          // 64-bit SplitMix64 seed for output Rademacher signs[M] (0 = no output WHT)
  uint16_t scale_f16;         // single FP16 scale for expert e
  uint8_t  bpw_quarters;      // quarter-bit rate bq in [8..20] (2.00 .. 5.00 bpw)
  uint8_t  codec_version;     // 1 = Tile-16x16 2D-WHT L=12 State-Carry
  uint8_t  state_bits;        // 12 (L=12, 4096 states)
  uint8_t  tile_m;            // 16
  uint8_t  tile_k;            // 16
  uint8_t  reserved;          // 0
};
static_assert(sizeof(OctaneExpertMeta) == 32, "OctaneExpertMeta must be 32 bytes");

// Dense E = 1 Octane linear: y[t] = W * x[t] (+ residual[t]).
Status octane_linear(backend::Stream& stream, const LinearArgs& args);

// Dense E = 1 Octane SwiGLU: y[t] = silu(W_gate * h[t]) * (W_up * h[t]).
Status octane_swiglu(backend::Stream& stream, const SwigluArgs& args);

// MoE E >= 1 Octane gate_up + SiLU: act[t*top_k + s] = silu(W_gate[e]*x[t]) * (W_up[e]*x[t]).
Status octane_moe_gate_up_silu(backend::Stream& stream, const uint16_t* x, int ldx,
                               const MoeExpertsDesc& w_gate_up, const int32_t* topk_ids,
                               uint16_t* act, int tokens, int top_k);

// MoE E >= 1 Octane down_proj + top-K weighted combine + optional shared expert.
Status octane_moe_down_combine(backend::Stream& stream, const uint16_t* act,
                               const MoeExpertsDesc& w_down, const int32_t* topk_ids,
                               const float* topk_weights, const uint16_t* shared_out, int ld_shared,
                               const uint16_t* shared_gate_logit, int ld_sgate, uint16_t* out,
                               int ld_out, int tokens, int top_k);

// Optional fused hc_inject_rmsnorm arguments for octane_moe_ffn (T=2..6, width=2048, hc_count=4).
struct OctaneHcInjectArgs {
  uint16_t* hyper = nullptr;
  const uint16_t* inject_logits = nullptr;
  int ld_inj = 0;
  const uint16_t* next_gain = nullptr;
  uint16_t* hc_norm_out = nullptr;
  float eps = 1e-6f;
  float gain_bias = 1.0f;
};

// Fused MoE E >= 1 Octane FFN (gate_up + WHT_out/SiLU/WHT_in_down + down + combine).
// Eliminates intermediate `act` HBM roundtrip, `wht_in(down)` launch, and duplicate `group_tokens` in prefill.
Status octane_moe_ffn(backend::Stream& stream, const uint16_t* x, int ldx,
                      const MoeExpertsDesc& w_gate_up, const MoeExpertsDesc& w_down,
                      const int32_t* topk_ids, const float* topk_weights,
                      const uint16_t* shared_out, int ld_shared,
                      const uint16_t* shared_gate_logit, int ld_sgate,
                      uint16_t* out, int ld_out, int tokens, int top_k
#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA)
                      , const OctaneHcInjectArgs* hc_inj = nullptr
#endif
);

}  // namespace blocks
}  // namespace ts
