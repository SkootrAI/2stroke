// misc kernels: the launchers declared in model/layout.h (namespace ts::kernels::misc) plus the
// pieces other families fuse, as stand-alone launchers (for unfused builds and for tests), and the
// workspace queries. Host header; device building blocks are in misc_device.h.
//
// Launchers of layout.h implemented here (kernels/misc/*.hip):
//   embed, attn_input, mlp_input, final_output, lm_head, reset_sequence.
#pragma once

#include <cstddef>
#include <cstdint>

#include "backend/backend.h"
#include "core/status.h"
#include "blocks/inkling2/layout.h"

namespace ts {
namespace kernels {
namespace misc {

// Bytes of StepBuffers::ws that attn_input / mlp_input use on a gated visit (norm partial sums).
size_t attn_input_workspace_bytes(int tokens);
size_t mlp_input_workspace_bytes(int tokens);

// Non-gated MLP side (the part moe::route fuses):
//   moe_x = bf16(mlp_norm * rms(DepthRead(mlp_query, [blocks..., h])))
// Reads the block roles and buf->h, writes buf->moe_x. Gated visits use mlp_input instead. 1 kernel.
Status mlp_read(backend::Stream& stream, const model::VisitCtx& ctx);

// The post-branch short convs, with the slot's conv history:
//   kAttn: c = f32(bf16((sum_lag taps * z + z) / sqrt(5))) with z = the wo output and the attn frames;
//          buf->h = boundary ? c : f32(x_in) + c.
//   kMlp:  d = bf16((...) / sqrt(5)) with z = the MoE output y and the mlp frames;
//          role x_out = bf16(buf->h + f32(d)) (x_out may be x_in's buffer: x_in is not read).
// z: bf16 [Ttot][2304]. One thread per (batch row, channel) walks the row's tokens in order and writes
// the frames of the last 3 positions. This is the unfused form of what attn::out_proj and
// moe::combine do in their epilogues (misc_device.h: sconv, ConvHistory). 1 kernel.
enum class ConvBranch : int { kAttn = 0, kMlp = 1 };
Status branch_conv(backend::Stream& stream, const model::VisitCtx& ctx, ConvBranch branch, const uint16_t* z);

// Bench hook (not for production): while set, gated attn_input / mlp_input launches write per-workgroup
// realtime stamps (start, wait done, end, kind 0 reader / 1 down / 2 apply) to trace[ticket * 4 ..].
// Graphs captured while it is set keep the pointer.
void debug_set_gate_trace(uint64_t* trace);

}  // namespace misc
}  // namespace kernels
}  // namespace ts
