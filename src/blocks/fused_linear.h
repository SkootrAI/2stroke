// Capability-driven fused linear & megakernel dispatcher across precisions (BF16, FP8, Q8_0, NVFP4, Octane).
// Model families query can_fuse() and invoke fused_* entry points without hardcoding MatrixFormat checks.
#pragma once

#include <cstdint>

#include "backend/backend.h"
#include "blocks/fp8.h"
#include "blocks/matrix.h"
#include "blocks/weight_trait.h"
#include "core/status.h"

namespace ts {
namespace blocks {

// Returns true if the given matrix format/layout supports `op` on `arch` (e.g. "gfx1201", "gfx1151", "sm_120").
bool can_fuse(FusionOp op, const MatrixDesc& m, const char* arch = nullptr);

// Returns true if two matrices both support `op` on `arch` and share the same format.
bool can_fuse_pair(FusionOp op, const MatrixDesc& a, const MatrixDesc& b, const char* arch = nullptr);

// Format-agnostic fused launchers: set launched = true on dispatch, or launched = false with no writes
// so callers cleanly fall back to decomposed ops.
Status fused_hc_packed_mix(backend::Stream& s, const Fp8Args& down, const MatrixDesc& up, uint16_t* out,
                           int ld_out, bool& launched, const void* prefetched = nullptr);

Status fused_out_hc_inject_rmsnorm(backend::Stream& s, const Fp8Args& out, uint16_t* hyper,
                                   const uint16_t* inject_logits, const uint16_t* next_gain,
                                   uint16_t* hc_norm_out, float eps, float gain_bias, bool& launched,
                                   int ld_inj = 4);

Status fused_out_hc_inject_mix(backend::Stream& s, const Fp8Args& out, uint16_t* hyper,
                               const uint16_t* inject_logits, const uint16_t* next_gain,
                               uint16_t* hc_norm_out, float eps, float gain_bias,
                               const Fp8Args& mlp_down, const MatrixDesc& mlp_up,
                               uint16_t* mixed_out, int ld_mixed, bool& launched);

Status fused_shared_gate_router_down(backend::Stream& s, const Fp8Args& glu, const uint16_t* router_sgate,
                                     uint16_t* router_logits, int ld_router, const Fp8Args& down,
                                     int32_t* topk_ids, float* topk_weights, bool norm_topk_prob,
                                     bool& launched);

Status fused_gdn_proj(backend::Stream& s, const Fp8Args& qkvz, const MatrixDesc& ab, uint16_t* y_ab,
                      int ld_ab, bool& launched);

Status fused_bf16_paired_gemv(backend::Stream& s, const Fp8Args& a, const MatrixDesc& bf16, uint16_t* y_bf16,
                              int ld_bf16, bool& launched);

Status fused_hc_silu_up_mix(backend::Stream& s, const uint16_t* h_norm, const uint16_t* hc_down, int ld_down,
                            const MatrixDesc& up_w, uint16_t* out, int ld_out, int tokens, int hc_count,
                            int width, int hc_lowrank, bool& launched);

Status fused_hc_up_mix_prefill(backend::Stream& s, const MatrixDesc& up, const uint16_t* hc_down, int ld_down,
                               const uint16_t* norm, uint16_t* out, int ld_out, int tokens, bool& launched,
                               const uint8_t* x_fp8 = nullptr, const float* x_sc = nullptr,
                               const uint8_t* h_norm_fp8 = nullptr, const float* h_norm_sc = nullptr);

}  // namespace blocks
}  // namespace ts
