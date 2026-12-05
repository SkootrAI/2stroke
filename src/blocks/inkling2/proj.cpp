// attn::project and attn::out_proj (model/layout.h) on the dense launchers. See model/proj.h.
#include "blocks/inkling2/proj.h"

#include <atomic>
#include <map>
#include <mutex>

#include "blocks/nvfp4.h"
#include "kernels/dense/dense.h"
#include "kernels/misc/misc.h"

namespace ts {
namespace model {
namespace {

std::atomic<bool> g_gemm{true};
std::mutex g_packed_mu;
std::map<const AttnWeights*, DenseWeights> g_packed;

bool find_packed(const AttnWeights* w, DenseWeights* out) {
  std::lock_guard<std::mutex> lock(g_packed_mu);
  auto it = g_packed.find(w);
  if (it == g_packed.end()) return false;
  *out = it->second;
  return true;
}

constexpr int kGemvMaxRows = 16;  // up to here a GEMV call covers the step in one launch

size_t align256(size_t n) { return (n + 255) & ~size_t{255}; }

// y[t][0..n) = bf16(W x[t]) for t < T. x: bf16 [T][ldx]; fp16 scratch in ws when the GEMM runs.
Status dense_rows(backend::Stream& s, const kernels::dense::DenseWeights& w, const uint16_t* x, int ldx, int T,
                  uint16_t* y, int ldy, const uint16_t* x16) {
  using namespace kernels::dense;
  if (w.type == WeightType::kNvfp4) {
    blocks::Nvfp4Args a{};
    a.w.n = w.n;
    a.w.k = w.k;
    a.w.format = blocks::MatrixFormat::kNVFP4;
    a.w.data = w.data;
    a.w.scales = w.nvfp4_scales;
    if (w.nvfp4_num_segments > 0) {
      a.w.num_segments = w.nvfp4_num_segments;
      int start = 0;
      for (int i = 0; i < w.nvfp4_num_segments; ++i) {
        a.w.segments[i] = {start, w.nvfp4_seg_end[i], 1, w.nvfp4_seg_scale[i]};
        start = w.nvfp4_seg_end[i];
      }
    } else {
      a.w.segments[0] = {0, w.n, 1, w.nvfp4_gscale};
      a.w.num_segments = 1;
    }
    a.x = x;
    a.ldx = ldx;
    a.tokens = T;
    a.y = y;
    a.y_type = DType::kBF16;
    a.ldy = ldy;
    return T <= blocks::kNvfp4GemvMax ? blocks::nvfp4_gemv(s, a) : blocks::nvfp4_gemm(s, a);
  }
  if (x16 && w.type == WeightType::kQ8 && T > kGemvMaxRows) {
    GemmArgs g;
    g.w = w;
    g.x = x16;
    g.ldx = ldx;
    g.m = T;
    g.y = y;
    g.y_type = DType::kBF16;
    g.ldy = ldy;
    return gemm_prefill(s, g);
  }
  GemvArgs g;
  g.w = w;
  g.x = x;
  g.x_type = DType::kBF16;
  g.ldx = ldx;
  g.batch = T;
  g.y = y;
  g.y_type = DType::kBF16;
  g.ldy = ldy;
  return gemv(s, g);
}

Status check(const VisitCtx& c, const char* who) {
  if (c.visit < 0 || c.visit >= kVisits || !c.layer || !c.batch || !c.buf)
    return invalid_argument("%s: visit, layer, batch and buf are required", who);
  if (c.batch->tokens <= 0 || c.batch->tokens > c.buf->capacity_tokens)
    return invalid_argument("%s: %d tokens, capacity %d", who, c.batch->tokens, c.buf->capacity_tokens);
  return Status::ok();
}

bool use_gemm(const VisitCtx& c, const kernels::dense::DenseWeights& w) {
  return g_gemm.load(std::memory_order_relaxed) && w.type == kernels::dense::WeightType::kQ8 &&
         c.batch->tokens > kGemvMaxRows;
}

}  // namespace

size_t project_workspace_bytes(int tokens) {
  const size_t t = static_cast<size_t>(tokens);
  const size_t a = 3 * align256(t * kHidden * 2);
  const size_t b = align256(t * kQDim * 2);
  return a > b ? a : b;
}

void register_packed_qkv(const AttnWeights* layer, const DenseWeights& packed) {
  std::lock_guard<std::mutex> lock(g_packed_mu);
  g_packed[layer] = packed;
}
void clear_packed_qkv() {
  std::lock_guard<std::mutex> lock(g_packed_mu);
  g_packed.clear();
}

void set_prefill_gemm(bool enabled) { g_gemm.store(enabled); }
bool prefill_gemm_enabled() { return g_gemm.load(); }

}  // namespace model

namespace kernels {
namespace attn {

using namespace ::ts::model;

Status project(backend::Stream& stream, const VisitCtx& ctx) {
  TS_RETURN_IF_ERROR(check(ctx, "attn::project"));
  const VisitInfo vi = visit_info(ctx.visit);
  const AttnWeights& w = ctx.layer->attn;
  StepBuffers& b = *ctx.buf;
  const int T = ctx.batch->tokens;
  if (!b.proj || !b.u[0] || ((vi.global || vi.gated) && (!b.u[1] || !b.u[2])))
    return invalid_argument("attn::project: proj / u buffers are null");
  const bool distinct = vi.global || vi.gated;  // otherwise misc::attn_input wrote u[0] only
  DenseWeights packed;
  if (!distinct && find_packed(&w, &packed)) {
    const uint16_t* x16 = nullptr;
    if (use_gemm(ctx, packed)) {
      if (!b.ws.ptr || b.ws.bytes < project_workspace_bytes(T))
        return invalid_argument("attn::project: workspace %zu < %zu bytes", b.ws.bytes, project_workspace_bytes(T));
      uint16_t* dst = static_cast<uint16_t*>(b.ws.ptr);
      TS_RETURN_IF_ERROR(kern::bf16_to_f16(stream, b.u[0], kHidden, dst, kHidden, T, kHidden));
      x16 = dst;
    }
    return dense_rows(stream, packed, b.u[0], kHidden, T, b.proj, kProjLd, x16);
  }
  const DenseWeights* W[3] = {&w.wq_side, &w.wk_side, &w.wv_side};
  const int off[3] = {kProjQ, kProjK, kProjV};
  const int src[3] = {0, distinct ? 1 : 0, distinct ? 2 : 0};
  const uint16_t* x16[3] = {nullptr, nullptr, nullptr};
  if (use_gemm(ctx, w.wq_side)) {
    if (!b.ws.ptr || b.ws.bytes < project_workspace_bytes(T))
      return invalid_argument("attn::project: workspace %zu < %zu bytes", b.ws.bytes, project_workspace_bytes(T));
    const size_t plane = align256(static_cast<size_t>(T) * kHidden * 2);
    for (int i = 0; i < 3; ++i) {
      if (i > 0 && src[i] == src[i - 1]) {
        x16[i] = x16[i - 1];
        continue;
      }
      uint16_t* dst = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(b.ws.ptr) + plane * src[i]);
      TS_RETURN_IF_ERROR(kern::bf16_to_f16(stream, b.u[src[i]], kHidden, dst, kHidden, T, kHidden));
      x16[i] = dst;
    }
  }
  for (int i = 0; i < 3; ++i)
    TS_RETURN_IF_ERROR(dense_rows(stream, *W[i], b.u[src[i]], kHidden, T, b.proj + off[i], kProjLd, x16[i]));
  return Status::ok();
}

}  // namespace attn
}  // namespace kernels

namespace model {

Status project_fused(backend::Stream& stream, const VisitCtx& ctx) {
  TS_RETURN_IF_ERROR(check(ctx, "model::project_fused"));
  const VisitInfo vi = visit_info(ctx.visit);
  StepBuffers& b = *ctx.buf;
  DenseWeights packed;
  const bool distinct = vi.global || vi.gated;
  if (!distinct || !find_packed(&ctx.layer->attn, &packed) || use_gemm(ctx, packed) || !b.proj || !b.u[0] || !b.u[1] ||
      !b.u[2])
    return kernels::attn::project(stream, ctx);
  using namespace kernels::dense;
  if (packed.type == WeightType::kNvfp4) {
    const int T = ctx.batch->tokens;
    if (T > blocks::kNvfp4GemvMax) return kernels::attn::project(stream, ctx);
    blocks::Nvfp4Args a{};
    a.w.n = packed.n;
    a.w.k = packed.k;
    a.w.format = blocks::MatrixFormat::kNVFP4;
    a.w.data = packed.data;
    a.w.scales = packed.nvfp4_scales;
    a.w.num_segments = packed.nvfp4_num_segments;
    int start = 0;
    for (int i = 0; i < packed.nvfp4_num_segments; ++i) {
      a.w.segments[i] = {start, packed.nvfp4_seg_end[i], 1, packed.nvfp4_seg_scale[i]};
      start = packed.nvfp4_seg_end[i];
    }
    a.x = b.u[0];
    a.ldx = kHidden;
    a.tokens = T;
    a.y = b.proj;
    a.y_type = DType::kBF16;
    a.ldy = kProjLd;
    a.x_seg[0] = b.u[1];
    a.x_seg[1] = b.u[2];
    a.seg_row[0] = kProjK;
    a.seg_row[1] = kProjV;
    return blocks::nvfp4_gemv(stream, a);
  }
  GemvArgs g;
  g.w = packed;
  g.x = b.u[0];
  g.x_type = DType::kBF16;
  g.ldx = kHidden;
  g.batch = ctx.batch->tokens;
  g.y = b.proj;
  g.y_type = DType::kBF16;
  g.ldy = kProjLd;
  g.x_seg[0] = b.u[1];
  g.x_seg[1] = b.u[2];
  g.seg_row[0] = kProjK;
  g.seg_row[1] = kProjV;
  return gemv(stream, g);
}

}  // namespace model

namespace kernels {
namespace attn {

Status out_proj(backend::Stream& stream, const VisitCtx& ctx) {
  TS_RETURN_IF_ERROR(check(ctx, "attn::out_proj"));
  StepBuffers& b = *ctx.buf;
  const int T = ctx.batch->tokens;
  if (!b.attn_out || !b.attn_conv_in) return invalid_argument("attn::out_proj: attn_out / attn_conv_in are null");
  const DenseWeights& wo = ctx.layer->attn.wo;
  const uint16_t* x16 = nullptr;
  if (use_gemm(ctx, wo)) {
    if (!b.ws.ptr || b.ws.bytes < project_workspace_bytes(T))
      return invalid_argument("attn::out_proj: workspace %zu < %zu bytes", b.ws.bytes, project_workspace_bytes(T));
    uint16_t* dst = static_cast<uint16_t*>(b.ws.ptr);
    TS_RETURN_IF_ERROR(kern::bf16_to_f16(stream, b.attn_out, kQDim, dst, kQDim, T, kQDim));
    x16 = dst;
  }
  TS_RETURN_IF_ERROR(dense_rows(stream, wo, b.attn_out, kQDim, T, b.attn_conv_in, kHidden, x16));
  return misc::branch_conv(stream, ctx, misc::ConvBranch::kAttn, b.attn_conv_in);
}

}  // namespace attn
}  // namespace kernels
}  // namespace ts
