// misc kernels without cross-workgroup hand-off: embedding, final read, LM head softcap, branch
// convs, sequence reset. (Depth reads with gates: depth.hip.)
#include "backend/device_compat.h"
#include "kernels/dense/dense.h"
#include "kernels/misc/misc.h"
#include "kernels/misc/misc_device.h"

namespace ts {
namespace kernels {
namespace misc {
namespace {

using namespace model;
using dev::kPerThread;
using dev::kRowThreads;

bool aligned256(const void* p) { return (reinterpret_cast<uintptr_t>(p) % kDeviceAlign) == 0; }

Status check_batch(const StepBatch* b, const char* who) {
  if (!b) return invalid_argument("%s: batch is null", who);
  if (b->rows <= 0 || b->tokens <= 0) return invalid_argument("%s: batch rows %d / tokens %d", who, b->rows, b->tokens);
  if (!b->row_seq || !b->row_npast || !b->row_ntok || !b->row_tok0 || !b->tok_row || !b->input_ids)
    return invalid_argument("%s: batch device arrays must be set", who);
  return Status::ok();
}

// ---- embed -------------------------------------------------------------------------------------------
struct EmbedK {
  const uint16_t* table;
  const float* norm;
  const int32_t* tok_row;
  const int32_t* row_seq;
  const int32_t* ids;
  const int32_t* image_row;
  const uint16_t* image_features;
  uint16_t* out;
  SeqTable seqs;
};

TS_GLOBAL void TS_LAUNCH_BOUNDS(kRowThreads) embed_kernel(EmbedK p) {
  TS_SHARED float red[dev::kRowWarps];
  const int t = static_cast<int>(ts_block_x());
  const int b = p.tok_row[t];
  if (b < 0) return;
  uint16_t* out = p.out + static_cast<size_t>(t) * kHidden;
  const int tid = static_cast<int>(ts_thread_x());
  const int img = p.image_row ? p.image_row[t] : -1;
  if (img >= 0) {
    // Placeholder rows take the projector output as is (no embed_norm).
    const uint16_t* src = p.image_features + static_cast<size_t>(img) * kHidden;
    for (int c = tid; c < kHidden; c += kRowThreads) out[c] = src[c];
    return;
  }
  const int id = p.ids[t];
  if (id < 0 || id >= kVocab) {
    if (tid == 0) dev::set_error(p.seqs, p.row_seq[b], kErrBadToken);
    for (int c = tid; c < kHidden; c += kRowThreads) out[c] = 0;
    return;
  }
  float x[kPerThread];
  dev::load_row_bf16(p.table + static_cast<size_t>(id) * kHidden, x);
  dev::norm_store_bf16(x, p.norm, out, red);
}

// ---- final read + norm --------------------------------------------------------------------------------
struct FinalK {
  const uint16_t* sources[kMaxDepthSources];
  const float* query;
  const float* norm;
  const int32_t* row_seq;
  const int32_t* row_logit;
  uint16_t* out;
};

TS_GLOBAL void TS_LAUNCH_BOUNDS(kRowThreads) final_kernel(FinalK p) {
  TS_SHARED float red[dev::kRowWarps * kMaxDepthSources];
  const int b = static_cast<int>(ts_block_x());
  const int t = p.row_logit[b];
  if (p.row_seq[b] < 0 || t < 0) return;
  float s[kMaxDepthSources][kPerThread];
#pragma unroll
  for (int j = 0; j < kMaxDepthSources; ++j)
    dev::load_row_bf16(p.sources[j] + static_cast<size_t>(t) * kHidden, s[j]);
  float y[1][kPerThread];
  dev::depth_read<1, kMaxDepthSources>(kMaxDepthSources, s, p.query, y, red);
  dev::norm_store_bf16(y[0], p.norm, p.out + static_cast<size_t>(b) * kHidden, red);
}

// ---- LM head softcap ----------------------------------------------------------------------------------
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) head_softcap_kernel(const uint16_t* raw, float* logits) {
  const size_t row = ts_block_y();
  for (int i = static_cast<int>(ts_global_x()); i < kVocab; i += static_cast<int>(ts_grid_stride_x())) {
    const float v = dev::bf16_to_float(raw[row * kLogitsLd + i]);
    logits[row * kLogitsLd + i] = dev::softcap(v, kLogitCap);
  }
}

// ---- branch convs ---------------------------------------------------------------------------------------
struct ConvK {
  const int32_t* row_seq;
  const int32_t* row_npast;
  const int32_t* row_ntok;
  const int32_t* row_tok0;
  ConvStateView conv;
  int slot;
  int offset;          // kConvOffAttn or kConvOffMlp
  const float* taps;   // [2304][4] lag order
  const uint16_t* z;   // bf16 [Ttot][2304]
  int branch;          // 0 attn, 1 mlp
  int boundary;
  const uint16_t* x_in;  // attn: bf16 [Ttot][2304] (non-boundary)
  float* h;              // attn: out; mlp: in
  uint16_t* x_out;       // mlp: out
};

constexpr int kConvTokTile = 32;

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) branch_conv_kernel(ConvK p, int write_hist) {
  const int c = static_cast<int>(ts_global_x());
  const int b = static_cast<int>(ts_block_y());
  if (c >= kHidden) return;
  const int seq = p.row_seq[b];
  if (seq < 0 || seq >= p.conv.max_seqs) return;
  const int n = p.row_ntok[b];
  const int t0 = p.row_tok0[b];
  const int p0 = p.row_npast[b];
  const int tz = static_cast<int>(ts_block_z());
  const int i0 = tz * kConvTokTile;
  if (i0 >= n) return;
  const int i1 = write_hist ? n : min(n, i0 + kConvTokTile);
  const float4 taps = *reinterpret_cast<const float4*>(p.taps + static_cast<size_t>(c) * 4);
  const dev::ConvHistory hist = dev::conv_history(p.conv, seq, p.slot, p.offset + c);
  auto read_lag = [&](int idx) -> float {
    if (idx >= 0) return dev::bf16_to_float(p.z[static_cast<size_t>(t0 + idx) * kHidden + c]);
    return hist.read(p0 + idx);
  };
  float z1 = read_lag(i0 - 1);
  float z2 = read_lag(i0 - 2);
  float z3 = read_lag(i0 - 3);
  for (int i = i0; i < i1; ++i) {
    const size_t e = static_cast<size_t>(t0 + i) * kHidden + c;
    const uint16_t zb = p.z[e];
    const float z0 = dev::bf16_to_float(zb);
    const float y = dev::round_bf16(dev::sconv(taps, z0, z1, z2, z3));
    if (p.branch == 0) {
      p.h[e] = p.boundary ? y : dev::add_rn(dev::bf16_to_float(p.x_in[e]), y);
    } else {
      p.x_out[e] = dev::float_to_bf16(dev::add_rn(p.h[e], y));
    }
    if (write_hist && i >= n - kConvFrames) hist.write(p0 + i, zb);  // every chunk position the frames hold (rollback)
    z3 = z2;
    z2 = z1;
    z1 = z0;
  }
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) branch_conv_commit_kernel(ConvK p) {
  const int c = static_cast<int>(ts_global_x());
  const int b = static_cast<int>(ts_block_y());
  if (c >= kHidden) return;
  const int seq = p.row_seq[b];
  if (seq < 0 || seq >= p.conv.max_seqs) return;
  const int n = p.row_ntok[b];
  if (n <= 0) return;
  const int t0 = p.row_tok0[b];
  const int p0 = p.row_npast[b];
  const dev::ConvHistory hist = dev::conv_history(p.conv, seq, p.slot, p.offset + c);
  const int start = max(0, n - kConvFrames);
  for (int i = start; i < n; ++i) {
    hist.write(p0 + i, p.z[static_cast<size_t>(t0 + i) * kHidden + c]);
  }
}

// ---- sequence reset -----------------------------------------------------------------------------------
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) reset_kernel(uint4* conv, size_t n16, uint32_t* error) {
  for (size_t i = ts_global_x(); i < n16; i += ts_grid_stride_x()) conv[i] = make_uint4(0, 0, 0, 0);
  if (ts_global_x() == 0 && error) *error = 0;
}

}  // namespace

Status embed(backend::Stream& stream, const EmbedArgs& a) {
  TS_RETURN_IF_ERROR(check_batch(a.batch, "misc::embed"));
  if (!a.w || !a.w->embed || !a.w->embed_norm) return invalid_argument("misc::embed: embedding weights are null");
  if (!a.out || !aligned256(a.out)) return invalid_argument("misc::embed: out must be set and 256-byte aligned");
  if (a.batch->image_row && !a.image_features)
    return invalid_argument("misc::embed: image_row is set but image_features is null");
  EmbedK p{a.w->embed, a.w->embed_norm, a.batch->tok_row, a.batch->row_seq, a.batch->input_ids,
           a.batch->image_row, a.image_features, a.out, a.seqs};
  return TS_LAUNCH(embed_kernel, dim3(a.batch->tokens), dim3(kRowThreads), 0, stream, p);
}

Status final_output(backend::Stream& stream, const FinalArgs& a) {
  TS_RETURN_IF_ERROR(check_batch(a.batch, "misc::final_output"));
  if (!a.batch->row_logit) return invalid_argument("misc::final_output: batch row_logit is null");
  if (!a.w || !a.w->output_query || !a.w->final_norm) return invalid_argument("misc::final_output: weights are null");
  if (!a.buf || !a.out) return invalid_argument("misc::final_output: buffers are null");
  FinalK p{};
  for (int j = 0; j < kMaxDepthSources; ++j) {
    p.sources[j] = a.buf->role[static_cast<int>(kFinalSources[j])];
    if (!p.sources[j]) return invalid_argument("misc::final_output: a source role is null");
  }
  p.query = a.w->output_query;
  p.norm = a.w->final_norm;
  p.row_seq = a.batch->row_seq;
  p.row_logit = a.batch->row_logit;
  p.out = a.out;
  return TS_LAUNCH(final_kernel, dim3(a.batch->rows), dim3(kRowThreads), 0, stream, p);
}

Status lm_head(backend::Stream& stream, const HeadArgs& a) {
  if (!a.w || !a.y || !a.raw || !a.logits) return invalid_argument("misc::lm_head: null argument");
  if (a.rows <= 0) return invalid_argument("misc::lm_head: rows %d", a.rows);
  const dense::DenseWeights& w = a.w->lm_head;
  if (w.n != kVocab || w.k != kHidden) return invalid_argument("misc::lm_head: head is %d x %d, want %d x %d", w.n, w.k, kVocab, kHidden);
  dense::GemvArgs g;
  g.w = w;
  g.x = a.y;
  g.x_type = dense::DType::kBF16;
  g.ldx = kHidden;
  g.batch = a.rows;
  g.y = a.raw;
  g.y_type = dense::DType::kBF16;
  g.ldy = kLogitsLd;
  TS_RETURN_IF_ERROR(dense::gemv(stream, g));
  const int blocks = static_cast<int>(backend::div_up(kVocab, 256 * 8));
  return TS_LAUNCH(head_softcap_kernel, dim3(blocks, a.rows), dim3(256), 0, stream, a.raw, a.logits);
}

Status branch_conv(backend::Stream& stream, const VisitCtx& ctx, ConvBranch branch, const uint16_t* z) {
  if (!ctx.layer || !ctx.buf || !z) return invalid_argument("misc::branch_conv: null argument");
  TS_RETURN_IF_ERROR(check_batch(ctx.batch, "misc::branch_conv"));
  if (ctx.visit < 0 || ctx.visit >= kVisits) return invalid_argument("misc::branch_conv: visit %d", ctx.visit);
  if (!ctx.conv.data) return invalid_argument("misc::branch_conv: conv state is null");
  const VisitInfo vi = visit_info(ctx.visit);
  ConvK p{};
  p.row_seq = ctx.batch->row_seq;
  p.row_npast = ctx.batch->row_npast;
  p.row_ntok = ctx.batch->row_ntok;
  p.row_tok0 = ctx.batch->row_tok0;
  p.conv = ctx.conv;
  p.slot = vi.slot;
  p.z = z;
  p.branch = static_cast<int>(branch);
  p.boundary = vi.boundary ? 1 : 0;
  p.h = ctx.buf->h;
  if (!p.h) return invalid_argument("misc::branch_conv: buf->h is null");
  if (branch == ConvBranch::kAttn) {
    p.offset = kConvOffAttn;
    p.taps = ctx.layer->attn_sconv_taps;
    p.x_in = ctx.buf->role[static_cast<int>(vi.x_in)];
    if (!vi.boundary && !p.x_in) return invalid_argument("misc::branch_conv: x_in role is null");
  } else {
    p.offset = kConvOffMlp;
    p.taps = ctx.layer->mlp_sconv_taps;
    p.x_out = ctx.buf->role[static_cast<int>(vi.x_out)];
    if (!p.x_out) return invalid_argument("misc::branch_conv: x_out role is null");
  }
  if (!p.taps) return invalid_argument("misc::branch_conv: conv taps are null");
  if (ctx.batch->tokens <= kConvTokTile) {
    return TS_LAUNCH(branch_conv_kernel, dim3(backend::div_up(kHidden, 256), ctx.batch->rows, 1), dim3(256), 0, stream, p, 1);
  }
  const unsigned tz = backend::div_up(ctx.batch->tokens, kConvTokTile);
  TS_RETURN_IF_ERROR(TS_LAUNCH(branch_conv_kernel, dim3(backend::div_up(kHidden, 256), ctx.batch->rows, tz), dim3(256), 0, stream, p, 0));
  return TS_LAUNCH(branch_conv_commit_kernel, dim3(backend::div_up(kHidden, 256), ctx.batch->rows), dim3(256), 0, stream, p);
}

Status reset_sequence(backend::Stream& stream, const ConvStateView& conv, const SeqTable& seqs, int seq) {
  if (!conv.data || seq < 0 || seq >= conv.max_seqs) return invalid_argument("misc::reset_sequence: bad conv view or seq %d", seq);
  if (seqs.error && seq >= seqs.max_seqs) return invalid_argument("misc::reset_sequence: seq %d past the sequence table", seq);
  const size_t elems = static_cast<size_t>(kSlots) * kConvFrames * kConvWidth;
  uint16_t* base = conv.data + conv_index(seq, 0, 0, 0);
  if ((reinterpret_cast<uintptr_t>(base) % 16) != 0) return invalid_argument("misc::reset_sequence: conv state misaligned");
  const size_t n16 = elems / 8;
  return TS_LAUNCH(reset_kernel, dim3(256), dim3(256), 0, stream, reinterpret_cast<uint4*>(base), n16,
                   seqs.error ? seqs.error + seq : nullptr);
}

}  // namespace misc
}  // namespace kernels
}  // namespace ts
