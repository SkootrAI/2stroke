// Visit-level MoE launchers (model/layout.h ts::kernels::moe, plus moe.h down_combine / route_x): map a
// VisitCtx onto the plain launchers.
//
// Path choice: the decode path (GEMV experts, fused down + combine) runs when the batch is a decode
// step with at most kMaxDecodeTokens token rows and dispatch.tile_tokens <= 16; otherwise the prefill
// path (grouped WMMA GEMMs + combine). In the decode path moe::down does the whole of down_combine and
// moe::combine does nothing, so the contract's call sequence route -> gate_up -> down -> combine works
// for both paths (the engine saves a launch by calling down_combine instead of down + combine).
//
// Workspace (StepBuffers::ws): [logits f32 tokens x 128][xh fp16 tokens x 2304], 256-byte aligned parts.
#include "kernels/moe/moe.h"

namespace ts {
namespace kernels {
namespace moe {
namespace {

using model::VisitCtx;

Status check_ctx(const VisitCtx& c, const char* what) {
  if (c.visit < 0 || c.visit >= model::kVisits || !c.layer || !c.batch || !c.buf)
    return invalid_argument("%s: visit, layer, batch and buf are required", what);
  if (c.batch->tokens <= 0 || c.batch->tokens > c.buf->capacity_tokens)
    return invalid_argument("%s: batch tokens %d not in 1..%d", what, c.batch->tokens, c.buf->capacity_tokens);
  if (c.buf->ws.bytes < visit_workspace_bytes(c.batch->tokens) || !c.buf->ws.ptr)
    return invalid_argument("%s: workspace too small (%zu < %zu)", what, c.buf->ws.bytes, visit_workspace_bytes(c.batch->tokens));
  return Status::ok();
}

bool expert_gemv_path(const VisitCtx& c) {
  return c.batch->tokens <= kMaxDecodeTokens && c.buf->dispatch.tile_tokens <= kMaxDecodeTile;
}

bool decode_path(const VisitCtx& c) {
  return c.batch->decode && expert_gemv_path(c);
}

float* ws_logits(const VisitCtx& c) { return static_cast<float*>(c.buf->ws.ptr); }
uint16_t* ws_xh(const VisitCtx& c) {
  const size_t lg = (static_cast<size_t>(c.batch->tokens) * model::kExperts * sizeof(float) + 255) & ~size_t{255};
  return reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(c.buf->ws.ptr) + lg);
}
const int32_t* live_tokens(const VisitCtx& c) { return c.batch->row_tok0 ? c.batch->row_tok0 + c.batch->rows : nullptr; }

Status route_impl(backend::Stream& s, const VisitCtx& c, bool prologue) {
  const model::VisitInfo vi = model::visit_info(c.visit);
  RouteArgs a;
  a.tokens = c.batch->tokens;
  a.live_tokens = live_tokens(c);
  a.tok_row = c.batch->tok_row;
  if (prologue && !vi.gated) {
    a.depth.nblocks = vi.mlp_blocks;
    for (int j = 0; j < vi.mlp_blocks; ++j) a.depth.blocks[j] = c.buf->role[static_cast<int>(vi.blocks[j])];
    a.depth.h = c.buf->h;
    a.depth.query = c.layer->mlp_query;
    a.depth.norm = c.layer->mlp_norm;
    a.x_out = c.buf->moe_x;
  } else {
    a.x = c.buf->moe_x;
  }
  a.router = c.layer->router;
  a.bias = c.layer->router_bias;
  a.format = c.layer->experts.w13.format;
  a.xh = expert_gemv_path(c) ? ws_xh(c) : nullptr;
  a.logits = ws_logits(c);
  a.dispatch = c.buf->dispatch;
  return route(s, a);
}

}  // namespace

size_t visit_workspace_bytes(int tokens) { return route_workspace_bytes(tokens); }

Status route(backend::Stream& stream, const model::VisitCtx& ctx) {
  Status st = check_ctx(ctx, "moe::route");
  return st.is_ok() ? route_impl(stream, ctx, true) : st;
}

Status route_x(backend::Stream& stream, const model::VisitCtx& ctx) {
  Status st = check_ctx(ctx, "moe::route_x");
  return st.is_ok() ? route_impl(stream, ctx, false) : st;
}

Status gate_up(backend::Stream& stream, const model::VisitCtx& ctx) {
  Status st = check_ctx(ctx, "moe::gate_up");
  if (!st.is_ok()) return st;
  if (expert_gemv_path(ctx)) {
    ExpertsDecodeArgs a;
    a.w = ctx.layer->experts;
    a.dispatch = ctx.buf->dispatch;
    a.tokens = ctx.batch->tokens;
    a.xh = ws_xh(ctx);
    a.act = ctx.buf->act;
    return gate_up_decode(stream, a);
  }
  ExpertsPrefillArgs a;
  a.w = ctx.layer->experts;
  a.dispatch = ctx.buf->dispatch;
  a.tokens = ctx.batch->tokens;
  a.x = ctx.buf->moe_x;
  a.act = ctx.buf->act;
  a.expert_out = ctx.buf->expert_out;
  return gate_up_prefill(stream, a);
}

Status route_gate_up(backend::Stream& stream, const model::VisitCtx& ctx, uint32_t* sync) {
  Status st = check_ctx(ctx, "moe::route_gate_up");
  if (!st.is_ok()) return st;
  if (!sync || !decode_path(ctx) || ctx.batch->tokens != 1 || ctx.buf->dispatch.max_tiles < model::kTopK)
    return unavailable("moe::route_gate_up: only for decode steps with one token row");
  RouteGateUpArgs a;
  a.w = ctx.layer->experts;
  a.dispatch = ctx.buf->dispatch;
  a.live_tokens = live_tokens(ctx);
  a.tok_row = ctx.batch->tok_row;
  a.x = ctx.buf->moe_x;
  a.router = ctx.layer->router;
  a.bias = ctx.layer->router_bias;
  a.logits = ws_logits(ctx);
  a.xh = ws_xh(ctx);
  a.act = ctx.buf->act;
  a.sync = sync;
  return route_gate_up_decode(stream, a);
}

Status down_combine(backend::Stream& stream, const model::VisitCtx& ctx) {
  Status st = check_ctx(ctx, "moe::down_combine");
  if (!st.is_ok()) return st;
  if (!decode_path(ctx)) return invalid_argument("moe::down_combine: only for decode steps (<= %d token rows)", kMaxDecodeTokens);
  const model::VisitInfo vi = model::visit_info(ctx.visit);
  DownCombineArgs a;
  a.w = ctx.layer->experts;
  a.dispatch = ctx.buf->dispatch;
  a.tokens = ctx.batch->tokens;
  a.live_tokens = live_tokens(ctx);
  a.act = ctx.buf->act;
#if defined(TWOSTROKE_HAVE_METAL)
  a.expert_out = ctx.buf->expert_out;
#endif
  a.conv = ctx.conv;
  a.slot = vi.slot;
  a.taps = ctx.layer->mlp_sconv_taps;
  a.tok_row = ctx.batch->tok_row;
  a.row_seq = ctx.batch->row_seq;
  a.tok_pos = ctx.batch->tok_pos;
  a.h = ctx.buf->h;
  a.x_out = ctx.buf->role[static_cast<int>(vi.x_out)];
  return down_combine_decode(stream, a);
}

Status down(backend::Stream& stream, const model::VisitCtx& ctx) {
  Status st = check_ctx(ctx, "moe::down");
  if (!st.is_ok()) return st;
  if (decode_path(ctx)) return down_combine(stream, ctx);
  if (expert_gemv_path(ctx)) {
    // Small multi-token chunks (e.g. speculative verify): run the decode GEMV to produce expert_out,
    // then combine_prefill handles the causal multi-token mlp_sconv across the chunk.
    DownCombineArgs a;
    a.w = ctx.layer->experts;
    a.dispatch = ctx.buf->dispatch;
    a.tokens = ctx.batch->tokens;
    a.live_tokens = live_tokens(ctx);
    a.act = ctx.buf->act;
    a.expert_out = ctx.buf->expert_out;
    return down_combine_decode(stream, a);
  }
  ExpertsPrefillArgs a;
  a.w = ctx.layer->experts;
  a.dispatch = ctx.buf->dispatch;
  a.tokens = ctx.batch->tokens;
  a.act = ctx.buf->act;
  a.expert_out = ctx.buf->expert_out;
  return down_prefill(stream, a);
}

Status combine(backend::Stream& stream, const model::VisitCtx& ctx) {
  Status st = check_ctx(ctx, "moe::combine");
  if (!st.is_ok()) return st;
  if (decode_path(ctx)) return Status::ok();  // done by down (down_combine)
  const model::VisitInfo vi = model::visit_info(ctx.visit);
  CombineArgs a;
  a.tokens = ctx.batch->tokens;
  a.rows = ctx.batch->rows;
  a.batch = ctx.batch;
  a.dispatch = ctx.buf->dispatch;
  a.expert_out = ctx.buf->expert_out;
  a.conv = ctx.conv;
  a.slot = vi.slot;
  a.taps = ctx.layer->mlp_sconv_taps;
  a.h = ctx.buf->h;
  a.x_out = ctx.buf->role[static_cast<int>(vi.x_out)];
  return combine_prefill(stream, a);
}

}  // namespace moe
}  // namespace kernels
}  // namespace ts
