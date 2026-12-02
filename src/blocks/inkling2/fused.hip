// Decode fusions of the forward pass (model/proj.h): the wo GEMV with the attn_sconv + residual epilogue,
// and optionally the plain MLP-side read (misc::mlp_read) in the GEMV's last block.
#include "backend/device_compat.h"
#include "kernels/dense/gemv_device.h"
#include "kernels/misc/misc_device.h"
#include "blocks/inkling2/proj.h"

namespace ts {
namespace model {
namespace {

namespace gd = kernels::dense::gemv_detail;
namespace md = kernels::misc::dev;
using kernels::dense::DType;
using kernels::dense::WeightType;

// Per output channel o of batch row b (decode: token row b): z = bf16(wo . attn_out), the attn_sconv over
// the slot's frames, then h = boundary ? c : f32(x_in) + c, and frame p % kConvFrames = z. The same operations, in
// the same order, as misc::branch_conv (kAttn) on the bf16 wo output.
// The plain MLP-side read of token row 0 (misc::mlp_read for one row, the same helpers and order): the depth
// read over [blocks..., h] and the mlp_norm -> out.
struct MlpReadTail {
  const uint16_t* blk[kMaxBlocks];
  int nb;  // < 0: no tail
  const float* query;
  const float* norm;
  uint16_t* out;
  const int32_t* tok_row;
  uint32_t* counter;  // zero at rest; the last block returns it to zero
};

// Every block: release its stores, take a ticket; the last block runs the MLP-side read of row 0.
TS_DEVICE void mlp_read_tail(const MlpReadTail& t, const float* h) {
  if (t.nb < 0) return;
  TS_SHARED float red[md::kRowWarps * kMaxDepthSources];
  TS_SHARED uint32_t ticket;
  ts_fence_device();
  ts_barrier();
  if (ts_thread_x() == 0) ticket = md::atomic_add_acq_rel(t.counter, 1);
  ts_barrier();
  if (ticket != static_cast<uint32_t>(ts_grid_dim_x()) - 1) return;
  ts_fence_device();
  if (ts_thread_x() == 0) *t.counter = 0;
  if (t.tok_row[0] < 0) return;
  float s[kMaxDepthSources][md::kPerThread];
  const Role bl[kMaxBlocks] = {static_cast<Role>(0), static_cast<Role>(1), static_cast<Role>(2), static_cast<Role>(3)};
  const int ns = md::load_sources<kMaxDepthSources>(t.blk, bl, t.nb, 0, nullptr, h, s);
  float r[1][md::kPerThread];
  md::depth_read<1, kMaxDepthSources>(ns, s, t.query, r, red);
  md::norm_store_bf16(r[0], t.norm, t.out, red);
}

struct AttnConvOut {
  static constexpr bool kTail = true;
  struct Args {
    const int32_t* row_seq;
    const int32_t* row_npast;
    uint16_t* conv;
    int max_seqs;
    int slot;
    const float* taps;
    int boundary;
    const uint16_t* x_in;
    float* h;
    MlpReadTail mr;
  };
  static TS_DEVICE void tail(const gd::GemvParams&, const Args& a) { mlp_read_tail(a.mr, a.h); }
  static TS_DEVICE void store(const gd::GemvParams&, const Args& a, int b, int o, float g, float) {
    const int seq = a.row_seq[b];
    if (seq < 0 || seq >= a.max_seqs) return;
    const int p0 = a.row_npast[b];
    const uint16_t zb = md::float_to_bf16(g);  // the GEMV's bf16 output (alpha 1, no epilogue)
    const float z0 = md::bf16_to_float(zb);
    const float4 taps = *reinterpret_cast<const float4*>(a.taps + static_cast<size_t>(o) * 4);
    const md::ConvHistory hist = md::conv_history(ConvStateView{a.conv, a.max_seqs}, seq, a.slot, kConvOffAttn + o);
    const float y = md::round_bf16(md::sconv(taps, z0, hist.read(p0 - 1), hist.read(p0 - 2), hist.read(p0 - 3)));
    const size_t e = static_cast<size_t>(b) * kHidden + o;
    a.h[e] = a.boundary ? y : md::add_rn(md::bf16_to_float(a.x_in[e]), y);
    hist.write(p0, zb);
  }
};

}  // namespace

Status out_proj_fused(backend::Stream& stream, const VisitCtx& ctx, uint32_t* mlp_read_counter, bool* did_mlp_read) {
  if (did_mlp_read) *did_mlp_read = false;
  if (!ctx.layer || !ctx.batch || !ctx.buf || ctx.visit < 0 || ctx.visit >= kVisits)
    return invalid_argument("model::out_proj_fused: visit, layer, batch and buf are required");
  const StepBatch& bt = *ctx.batch;
  const StepBuffers& b = *ctx.buf;
  const kernels::dense::DenseWeights& wo = ctx.layer->attn.wo;
  const VisitInfo vi = visit_info(ctx.visit);
  const bool ok = bt.decode && bt.tokens == 1 && bt.rows == 1 && ctx.conv.data && ctx.layer->attn_sconv_taps && b.h &&
                  b.attn_out && b.attn_conv_in && (vi.boundary || b.role[static_cast<int>(vi.x_in)]) &&
                  (wo.type == WeightType::kQ8 || wo.type == WeightType::kBF16) && bt.row_seq && bt.row_npast;
  if (!ok) return kernels::attn::out_proj(stream, ctx);
  kernels::dense::GemvArgs g;
  g.w = wo;
  g.x = b.attn_out;
  g.x_type = DType::kBF16;
  g.ldx = kQDim;
  g.batch = 1;
  g.y = b.attn_conv_in;  // not written; the plan validates it
  g.y_type = DType::kBF16;
  g.ldy = kHidden;
  gd::ScalarPlan plan;
  TS_RETURN_IF_ERROR(gd::plan_scalar(g, kernels::dense::GemvConfig{}, &plan));
  AttnConvOut::Args a{bt.row_seq, bt.row_npast, ctx.conv.data, ctx.conv.max_seqs, vi.slot, ctx.layer->attn_sconv_taps,
                      vi.boundary ? 1 : 0, b.role[static_cast<int>(vi.x_in)], b.h, MlpReadTail{}};
  a.mr.nb = -1;
  const LayerWeights& L = *ctx.layer;
  if (mlp_read_counter && !vi.gated && L.mlp_query && L.mlp_norm && b.moe_x && bt.tok_row) {
    bool roles_ok = vi.mlp_blocks >= 0 && vi.mlp_blocks <= kMaxBlocks;
    for (int j = 0; roles_ok && j < vi.mlp_blocks; ++j) {
      a.mr.blk[j] = b.role[static_cast<int>(vi.blocks[j])];
      roles_ok = a.mr.blk[j] != nullptr;
    }
    if (roles_ok) {
      a.mr.nb = vi.mlp_blocks;
      a.mr.query = L.mlp_query;
      a.mr.norm = L.mlp_norm;
      a.mr.out = b.moe_x;
      a.mr.tok_row = bt.tok_row;
      a.mr.counter = mlp_read_counter;
      if (did_mlp_read) *did_mlp_read = true;
    }
  }
  if (wo.type == WeightType::kQ8)
    return gd::launch_scalar_typed<WeightType::kQ8, DType::kBF16, 1, AttnConvOut>(stream, plan.p, a, plan.blocks);
  return gd::launch_scalar_typed<WeightType::kBF16, DType::kBF16, 1, AttnConvOut>(stream, plan.p, a, plan.blocks);
}

}  // namespace model
}  // namespace ts
