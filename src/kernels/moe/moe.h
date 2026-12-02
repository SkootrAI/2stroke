// MoE kernels for Inkling 2 Mini: router + dispatch, routed experts in the T16 layout
// (NVFP4 layers 0..19, MXFP8 layers 20..23), weighted sum, mlp_sconv and residual.
//
// Two levels of launchers:
//  - Plain-argument launchers (this header): explicit device pointers, used by the visit-level launchers,
//    the tests and tools/bench_moe.
//  - Visit-level launchers declared in model/layout.h (ts::kernels::moe::route / gate_up / down / combine,
//    taking a model::VisitCtx) plus down_combine(VisitCtx) below. They map a visit onto the plain ones.
//
// Paths:
//  - Decode (StepBatch::decode, up to kMaxDecodeTokens token rows): route -> gate_up -> down_combine.
//    3 kernels per visit. The experts are GEMVs over the T16 bands; each workgroup reads one expert's
//    band once for all the tokens of a dispatch tile (<= 16 tokens), so an expert chosen by several
//    tokens of the batch is read once.
//  - Prefill: route -> gate_up -> down -> combine. 4 kernels per visit. gate_up / down are grouped
//    FP16 WMMA GEMMs over tiles of <= 64 tokens of one expert, dequantizing the codes into registers.
//
// Numerics :
//  - Decode experts: the codes become exact FP16 values (E2M1 * 2^-14, E4M3 * 2^-8) and are multiplied
//    with an FP16 copy of the input by v_dot2_f32_f16 (FP32 accumulation); the block scale multiplies
//    each block's partial sum and the global scale the row sum. So the weights are the exact real values
//    E2M1 * blk * gs, not the reference's bf16-rounded weights (moe_format.h, RefMode::kKernel). With a
//    one-hot input the output is the reference's bf16 weight bit for bit (tests/moe).
//  - Prefill experts: weights fp16(code * fp16(blk * gs * 2^k)), i.e. rounded to 11 bits (the reference
//    rounds them to 8), FP16 inputs, FP32 accumulation.
//  - Every output keeps the reference's rounding points: gate/up -> bf16, act -> bf16, o -> bf16, the 8
//    contributions summed in f32 in ascending expert id, y -> bf16; then the conv and residual.
//  - The decode input copies are FP16 rounded from bf16: xh = fp16(x), exact for |x| in [2^-14, 65504]
//    (absolute error <= 2^-25 below); act = fp16(act * 2^8) (|act| < 100), exact down to 2^-22.
//  - Router: FP32 dot products over the bf16 router and bf16 x (exact products, FP32 sums), FP32
//    sigmoid, top-8 of s + bias with lower index winning exact ties, weights 8 s / (sum s + 1e-20) with
//    the sum in ascending expert order.
#pragma once

#include <cstddef>
#include <cstdint>

#include "backend/backend.h"
#include "core/status.h"
#include "blocks/inkling2/layout.h"

namespace ts {
namespace kernels {
namespace moe {

constexpr int kMaxDecodeTokens = 64;  // decode path limit on token rows per step (down_combine's LDS)
constexpr int kMaxDecodeTile = 16;    // decode path limit on MoeDispatch::tile_tokens
constexpr int kMaxPrefillTile = 64;   // prefill path limit on MoeDispatch::tile_tokens

// ---- decode-order FP16 copies ----------------------------------------------------------------------------
// The decode experts read their input as FP16 in "pair order": within each aligned group of 8
// (NVFP4) or 4 (MXFP8) consecutive elements, the order is [0 4 1 5 2 6 3 7] or [0 2 1 3]. That matches
// the order in which two codes of one 32-bit word are turned into one FP16 pair.
constexpr int pair_order_pos(model::ExpertFormat f, int k) {
  return f == model::ExpertFormat::kNvfp4 ? (k & ~7) + ((k & 7) < 4 ? 2 * (k & 3) : 2 * (k & 3) + 1)
                                          : (k & ~3) + ((k & 3) == 0 ? 0 : (k & 3) == 1 ? 2 : (k & 3) == 2 ? 1 : 3);
}
static_assert(pair_order_pos(model::ExpertFormat::kNvfp4, 4) == 1 && pair_order_pos(model::ExpertFormat::kNvfp4, 3) == 6 &&
                  pair_order_pos(model::ExpertFormat::kMxfp8, 1) == 2 && pair_order_pos(model::ExpertFormat::kMxfp8, 6) == 5,
              "pair order");

// ---- route -------------------------------------------------------------------------------------------------
// Optional prologue (non-gated visits):
//   r = DepthRead(query, [blocks[0..nblocks-1]..., h]); x = bf16(norm * (r * rsqrt(mean(r^2) + 1e-6))).
struct DepthReadArgs {
  int nblocks = 0;                                   // completed blocks after the boundary push, 1..4
  const uint16_t* blocks[model::kMaxBlocks] = {};    // bf16 [tokens][2304]
  const float* h = nullptr;                          // f32 [tokens][2304] the partial value
  const float* query = nullptr;                      // f32 [2304] attn_res.mlp_queries.<layer>
  const float* norm = nullptr;                       // f32 [2304] mlp_norm gain
};

struct RouteArgs {
  int tokens = 0;                       // host: token rows (grid sizing); <= the buffers' capacity
  const int32_t* live_tokens = nullptr; // device [1]: token rows >= *live_tokens are not routed (nullptr: all)
  const int32_t* tok_row = nullptr;     // device [tokens]: token rows with tok_row < 0 are not routed (nullptr: all)
  const uint16_t* x = nullptr;          // bf16 [tokens][2304] router / expert input (when depth.query == nullptr)
  DepthReadArgs depth;                  // when depth.query != nullptr: x is computed from it ...
  uint16_t* x_out = nullptr;            // ... and written here (moe_x); may be null if only xh is needed
  const uint16_t* router = nullptr;     // bf16 [128][2304]
  const float* bias = nullptr;          // f32 [128]
  model::ExpertFormat format = model::ExpertFormat::kNvfp4;  // pair order of xh
  uint16_t* xh = nullptr;               // fp16 [tokens][2304] pair-order copy for the decode experts (nullable)
  float* logits = nullptr;              // f32 [tokens][128] scratch (also a test output)
  model::MoeDispatch dispatch;          // outputs; tile_tokens (host) sets the tile size
};
// One kernel. Not-routed token rows get topk_expert = -1 and topk_weight = 0.
Status route(backend::Stream& stream, const RouteArgs& args);
// Workspace for the visit-level route (logits + xh), 256-byte aligned parts.
size_t route_workspace_bytes(int tokens);

// ---- experts, decode ---------------------------------------------------------------------------------------
struct ExpertsDecodeArgs {
  model::ExpertWeights w;               // one layer's experts (T16)
  model::MoeDispatch dispatch;          // from route (tile_tokens <= 16)
  int tokens = 0;                       // host: token rows (sizes grids; <= kMaxDecodeTokens)
  const uint16_t* xh = nullptr;         // fp16 [tokens][2304] pair order (route's xh)
  uint16_t* act = nullptr;              // fp16(act * 256) [tokens * 8][1152] pair order, rows in sorted-pair order
  uint16_t* debug_gate_up = nullptr;    // optional bf16 [tokens * 8][2304] gate/up (stored order), sorted rows
};
// act = bf16(4 tanh(g/4) sigmoid(g) 25 tanh(u/25)) of g, u = bf16(x . W13 rows 2i, 2i+1). 1 kernel.
Status gate_up_decode(backend::Stream& stream, const ExpertsDecodeArgs& args);

// route_x + gate_up_decode for ONE token row as one launch (same results bit for bit): the router logits,
// top-8 selection and the one-token dispatch (written to `dispatch`, as moe::route would), then the
// gate_up GEMVs. sync: 11 device words, zero when allocated; every launch leaves them zero.
struct RouteGateUpArgs {
  model::ExpertWeights w;
  model::MoeDispatch dispatch;          // max_tiles >= 8
  const int32_t* live_tokens = nullptr; // as in RouteArgs
  const int32_t* tok_row = nullptr;     // as in RouteArgs
  const uint16_t* x = nullptr;          // bf16 [1][2304] normed MLP input
  const uint16_t* router = nullptr;     // bf16 [128][2304]
  const float* bias = nullptr;          // [128]
  float* logits = nullptr;              // f32 [1][128]
  uint16_t* xh = nullptr;               // fp16 [1][2304] pair order
  uint16_t* act = nullptr;              // as in ExpertsDecodeArgs
  uint32_t* sync = nullptr;
};
Status route_gate_up_decode(backend::Stream& stream, const RouteGateUpArgs& args);

struct DownCombineArgs {
  model::ExpertWeights w;
  model::MoeDispatch dispatch;
  int tokens = 0;                       // host: token rows (<= kMaxDecodeTokens)
  const int32_t* live_tokens = nullptr; // as in RouteArgs
  const uint16_t* act = nullptr;        // gate_up_decode's act
  uint16_t* y = nullptr;                // optional bf16 [tokens][2304]: y = bf16(sum_j g_j o_j) (MoE output)
  uint16_t* expert_out = nullptr;       // optional bf16 [tokens * 8][2304]: o per pair (row t * 8 + j)
  // mlp_sconv + residual (skipped when conv.data == nullptr):
  //   d = bf16((sum_lag taps[n][lag] z_{p-lag} + y) / sqrt(5)), z_p = y (frame p & 3 updated),
  //   x_out = bf16(h + f32(d)).
  model::ConvStateView conv;
  int slot = 0;
  const float* taps = nullptr;          // f32 [2304][4] mlp_sconv taps, lag order
  const int32_t* tok_row = nullptr;     // [tokens] batch row of each token row (-1: unused)
  const int32_t* row_seq = nullptr;     // [B] sequence slot (-1: inactive)
  const int32_t* tok_pos = nullptr;     // [tokens] absolute position
  const float* h = nullptr;             // f32 [tokens][2304]
  uint16_t* x_out = nullptr;            // bf16 [tokens][2304] (may alias the visit's x_in role)
};
// o = bf16(act . W2^T) per pair, y = bf16(sum_j g_j o_j) (ascending expert id), then conv + residual.
// One workgroup per 16 output channels walks the dispatch tiles, so no atomics: 1 kernel.
Status down_combine_decode(backend::Stream& stream, const DownCombineArgs& args);

// ---- experts, prefill --------------------------------------------------------------------------------------
struct ExpertsPrefillArgs {
  model::ExpertWeights w;
  model::MoeDispatch dispatch;          // tile_tokens <= 64
  int tokens = 0;                       // host
  const uint16_t* x = nullptr;          // bf16 [tokens][2304] moe_x
  uint16_t* act = nullptr;              // bf16 [tokens * 8][1152], rows in sorted-pair order
  uint16_t* expert_out = nullptr;       // bf16 [tokens * 8][2304], row t * 8 + j
};
// Grouped WMMA GEMM, 1 kernel each.
Status gate_up_prefill(backend::Stream& stream, const ExpertsPrefillArgs& args);
Status down_prefill(backend::Stream& stream, const ExpertsPrefillArgs& args);

struct CombineArgs {
  int tokens = 0;                       // host
  int rows = 0;                         // host: batch rows B
  const model::StepBatch* batch = nullptr;  // only the device arrays are read (row_seq, row_npast, row_ntok,
                                            // row_tok0); the host fields may be anything
  model::MoeDispatch dispatch;          // topk_weight
  const uint16_t* expert_out = nullptr; // bf16 [tokens * 8][2304]
  model::ConvStateView conv;
  int slot = 0;
  const float* taps = nullptr;
  const float* h = nullptr;
  uint16_t* x_out = nullptr;
  uint16_t* y = nullptr;                // optional bf16 [tokens][2304] MoE output
};
// Prefill combine: y, conv over [history, chunk] per batch row, residual. 1 kernel.
Status combine_prefill(backend::Stream& stream, const CombineArgs& args);

// ---- visit-level (VisitCtx) --------------------------------------------------------------------------------
// Decode: replaces moe::down + moe::combine (model/layout.h) with one kernel. (On the decode path
// moe::down itself runs this and moe::combine does nothing, so either call sequence works.)
Status down_combine(backend::Stream& stream, const model::VisitCtx& ctx);
// route_x + gate_up of a decode step with ONE token row as one launch (route_gate_up_decode); sync as there.
// Returns kUnavailable (and enqueues nothing) when the step is not such a step.
Status route_gate_up(backend::Stream& stream, const model::VisitCtx& ctx, uint32_t* sync);
// moe::route without the depth-read prologue: reads buf->moe_x on every visit (for engines that run
// misc::mlp_read before it; the fused prologue measured slower).
Status route_x(backend::Stream& stream, const model::VisitCtx& ctx);
// The workspace the visit-level launchers need in StepBuffers::ws.
size_t visit_workspace_bytes(int tokens);

// ---- device-side test / benchmark data ---------------------------------------------------------------------
// Random T16 experts for `experts` experts of one matrix: codes uniform (MXFP8 NaN bytes 0x7f/0xff remapped
// to 0x7e/0xfe), NVFP4 block scales E4M3 with exponent field in [4, 10], MXFP8 scales in [119, 125]; gs
// values in [0.5, 1) * 2^-10 (NVFP4).
Status fill_random_experts(backend::Stream& stream, const model::ExpertMatrix& m, int experts, uint64_t seed);

}  // namespace moe
}  // namespace kernels
}  // namespace ts
