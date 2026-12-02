// attn::project and attn::out_proj (declared in model/layout.h) are built here from the dense launchers,
// plus the small device helpers the forward pass needs (model_kernels.hip).
//
// Dense projections, per matrix:
//  - decode steps, chunks of <= 16 token rows, and BF16 weights: dense::gemv on the bf16 activations
//    (the launcher splits batches above 16 columns);
//  - Q8G weights and more than 16 token rows (unless disabled): the activations are converted to FP16
//    in StepBuffers::ws (exact for |x| in [6.1e-5, 65504]; the normed inputs and the gated attention
//    output are far inside that range) and dense::gemm_prefill runs the FP16 WMMA GEMM.
// Both write bf16 outputs, the rounding point of the projection outputs and of the attention output o.
//
// attn::project: proj[t] = [wq_side u_q | wk_side u_k | wv_side u_v] at the layout.h 3.1 offsets; plain
// local visits read u[0] for all three (misc::attn_input writes only u[0] there). 3 dense launches.
// attn::out_proj: attn_conv_in = bf16(attn_out . wo^T), then misc::branch_conv (attn_sconv, residual or
// boundary restart) -> buf->h. 2 launches (decode and prefill alike).
#pragma once

#include <cstddef>
#include <cstdint>

#include "backend/backend.h"
#include "core/status.h"
#include "blocks/inkling2/layout.h"

namespace ts {
namespace model {

// Bytes of StepBuffers::ws that project / out_proj use for the FP16 activation copies (prefill GEMM).
size_t project_workspace_bytes(int tokens);
// Process-wide switch for the GEMM path (default on). Off: every dense projection uses dense::gemv.
void set_prefill_gemm(bool enabled);
bool prefill_gemm_enabled();

// Packed input projections of a local layer: [wq_side; wk_side; 32 zero rows; wv_side], 8640 rows, so
// that its output rows land exactly at kProjQ, kProjK and kProjV (the zero rows fill kProjKw..kProjV).
// On visits with one input (plain local visits) attn::project then runs one launch instead of three.
// The registry is keyed by the layer's AttnWeights address; the packed matrix must outlive its use.
void register_packed_qkv(const AttnWeights* layer, const DenseWeights& packed);
void clear_packed_qkv();
constexpr int kPackedQkvRows = kProjVw;  // 8640
// Global layers: [wq_side; wk_side (1056 rows, incl. the dynamic k taps); wv_side (1056)], 8672 rows, no zero
// rows. Decode steps of global and gated visits run it as one segmented GEMV (project_fused).
constexpr int kPackedQkvRowsGlobal = kProjVw + kDynTaps;  // 8672
static_assert(kProjK == kWqSideRows && kProjV == kProjK + kKvDim + kDynTaps, "packed q/k/v rows");
static_assert(kProjK % 32 == 0 && kProjV % 32 == 0, "segment starts of the segmented q/k/v GEMV");

// attn::project, but on visits with distinct q/k/v inputs (global or gated) and at most 16 token rows on
// the GEMV path, one launch over the packed matrix with u[0] / u[1] / u[2] as row segments.
Status project_fused(backend::Stream& stream, const VisitCtx& ctx);
// attn::out_proj; on decode steps of one row one launch: bf16(attn_out . wo^T), then attn_sconv and the residual (or
// the boundary restart) in the GEMV epilogue, h -> buf->h (attn_conv_in is not written). Bit-identical to
// the two-launch form.
// With mlp_read_counter (a zeroed device word) on a plain visit, the GEMV's last block also runs the MLP-side
// read (misc::mlp_read, bit-identical) and *did_mlp_read is set; else the caller runs misc::mlp_read.
Status out_proj_fused(backend::Stream& stream, const VisitCtx& ctx, uint32_t* mlp_read_counter = nullptr,
                      bool* did_mlp_read = nullptr);

namespace kern {
// dst[r][c] = fp16(bf16 src[r][c]) for r < rows, c < cols (cols % 8 == 0, 16-byte aligned rows). 1 kernel.
Status bf16_to_f16(backend::Stream& s, const uint16_t* src, int ld_src, uint16_t* dst, int ld_dst, int rows, int cols);
// End of a step, one thread per batch row b < rows with row_seq[b] >= 0:
//   last_tok[seq] = out_token[b]; tok_log[seq][count[seq]++] = out_token[b] (while count < log_cap);
//   if advance: row_npast[b] += 1 and tok_pos[b] = row_npast[b] (decode: token row b = batch row b).
Status step_end(backend::Stream& s, int rows, const int32_t* row_seq, int32_t* row_npast, int32_t* tok_pos,
                const int32_t* out_token, int32_t* last_tok, int32_t* tok_log, int32_t* tok_count, int log_cap,
                bool advance);
// input_ids[b] = row_seq[b] >= 0 ? last_tok[row_seq[b]] : 0 for b < rows. 1 kernel.
Status gather_inputs(backend::Stream& s, int rows, const int32_t* row_seq, const int32_t* last_tok, int32_t* input_ids);
// An empty kernel (launch-gap measurement).
Status empty(backend::Stream& s);
// *dst = the device wall clock (one thread). 1 kernel.
Status stamp(backend::Stream& s, uint64_t* dst);
// Frequency of the stamp clock of the current device, in Hz.
double wall_clock_hz();
}  // namespace kern

}  // namespace model
}  // namespace ts
