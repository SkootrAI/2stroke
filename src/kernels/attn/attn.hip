// Host launcher of the attention kernels: validates the VisitCtx, resolves the visit's slot and
// layer type, and enqueues the decode or prefill kernels (attn_decode.hip, attn_prefill.hip).
#include "kernels/attn/attn.h"

#include "backend/device_compat.h"
#include "kernels/attn/attn_common.h"
#include "kernels/attn/attn_internal.h"

namespace ts {
namespace kernels {
namespace attn {

using namespace ::ts::model;

namespace {

bool aligned(const void* ptr, size_t a) { return (reinterpret_cast<uintptr_t>(ptr) % a) == 0; }

int decode_max_keys(bool global, int max_kv_len) {
  return global ? max_kv_len : (max_kv_len < kWindow ? max_kv_len : kWindow);
}

Status check_chunk(const AttnConfig& config) {
  const int c = config.decode_chunk;
  if (c != 0 && (c % 16 != 0 || c < kDecodeMinChunk || c > kDecodeMaxChunk))
    return invalid_argument("attn: decode_chunk %d must be a multiple of 16 in [%d, %d]", c, kDecodeMinChunk,
                            kDecodeMaxChunk);
  return Status::ok();
}

}  // namespace

size_t attention_workspace_bytes_with_config(int rows, int max_kv_len, const AttnConfig& config) {
  // the larger of the local and the global visits' needs
  const DecodeSplit a = decode_split(rows, decode_max_keys(false, max_kv_len), config.decode_chunk);
  const DecodeSplit b = decode_split(rows, decode_max_keys(true, max_kv_len), config.decode_chunk);
  const DecodeSplit sp = a.nsplit > b.nsplit ? a : b;
  if (sp.nsplit <= 1 || rows <= 0) return 0;
  return static_cast<size_t>(rows) * kKvHeads * sp.nsplit * 3 * kPartFloats * sizeof(float);
}

size_t attention_workspace_bytes(int rows, int tokens, int max_kv_len) {
  (void)tokens;
  return attention_workspace_bytes_with_config(rows, max_kv_len, AttnConfig{});
}

Status attention_with_config(backend::Stream& stream, const VisitCtx& ctx, const AttnConfig& config) {
  TS_RETURN_IF_ERROR(check_chunk(config));
  if (ctx.visit < 0 || ctx.visit >= kVisits) return invalid_argument("attn: visit %d out of range", ctx.visit);
  if (!ctx.layer || !ctx.batch || !ctx.buf) return invalid_argument("attn: null layer, batch or buffers");
  const StepBatch& bt = *ctx.batch;
  const StepBuffers& buf = *ctx.buf;
  const AttnWeights& w = ctx.layer->attn;
  const VisitInfo vi = visit_info(ctx.visit);
  if (bt.rows <= 0 || bt.tokens <= 0) return invalid_argument("attn: rows %d / tokens %d", bt.rows, bt.tokens);
  if (bt.rows > buf.capacity_rows || bt.tokens > buf.capacity_tokens)
    return invalid_argument("attn: rows %d / tokens %d exceed the buffer capacity %d / %d", bt.rows, bt.tokens,
                            buf.capacity_rows, buf.capacity_tokens);
  if (bt.decode && bt.tokens != bt.rows) return invalid_argument("attn: decode step with tokens != rows");
  if (bt.max_kv_len <= 0) return invalid_argument("attn: max_kv_len %d", bt.max_kv_len);
  if (!bt.row_seq || !bt.row_npast || !bt.row_ntok || !bt.row_tok0 || !bt.tok_row || !bt.tok_pos)
    return invalid_argument("attn: null StepBatch array");
  if (!buf.proj || !buf.attn_out || (!bt.decode && !buf.kv_new))
    return invalid_argument("attn: null proj, attn_out or kv_new");
  if (!aligned(buf.proj, kDeviceAlign) || !aligned(buf.attn_out, kDeviceAlign) ||
      (buf.kv_new && !aligned(buf.kv_new, kDeviceAlign)))
    return invalid_argument("attn: activation buffers must be %zu-byte aligned", kDeviceAlign);
  if (!w.q_clip_scale || !w.rel_clip_scale || !w.rel_table || !w.k_taps || !w.v_taps)
    return invalid_argument("attn: null attention weight vector");
  if (!aligned(w.rel_table, 16) || !aligned(w.k_taps, 16) || !aligned(w.v_taps, 16))
    return invalid_argument("attn: rel_table and taps must be 16-byte aligned");
  const KvCacheView& kv = ctx.kv;
  if (!kv.pool || !aligned(kv.pool, kDeviceAlign) || kv.num_blocks <= 0 || kv.max_seqs <= 0)
    return invalid_argument("attn: bad KV pool");
  if (static_cast<uint8_t>(kv.dtype) > static_cast<uint8_t>(KvDType::kTurbo4)) return invalid_argument("attn: bad KV dtype");
  if (vi.global ? (!kv.global_table || kv.global_blocks <= 0) : !kv.local_table)
    return invalid_argument("attn: null block table for the visit's slot type");
  if (!ctx.conv.data || ctx.conv.max_seqs < kv.max_seqs) return invalid_argument("attn: bad conv state view");
  if (!ctx.seqs.cap || !ctx.seqs.error || ctx.seqs.max_seqs < kv.max_seqs)
    return invalid_argument("attn: bad sequence table");

  detail::Params p{};
  p.row_seq = bt.row_seq;
  p.row_npast = bt.row_npast;
  p.row_ntok = bt.row_ntok;
  p.row_tok0 = bt.row_tok0;
  p.tok_row = bt.tok_row;
  p.tok_pos = bt.tok_pos;
  p.rows = bt.rows;
  p.tokens = bt.tokens;
  p.global = vi.global ? 1 : 0;
  p.slot = vi.slot;
  p.kind_index = slot_kind_index(vi.slot);
  p.q_scale = w.q_clip_scale;
  p.rel_scale = w.rel_clip_scale;
  p.rel_table = w.rel_table;
  p.k_taps = w.k_taps;
  p.v_taps = w.v_taps;
  p.proj = buf.proj;
  p.kv_new = buf.kv_new;
  p.attn_out = buf.attn_out;
  p.pool = static_cast<uint8_t*>(kv.pool);
  p.kv_dtype = kv.dtype;
  p.num_blocks = kv.num_blocks;
  p.max_seqs = kv.max_seqs;
  p.global_blocks = kv.global_blocks;
  p.local_table = kv.local_table;
  p.global_table = kv.global_table;
  p.conv = ctx.conv.data;
  p.cap = ctx.seqs.cap;
  p.error = ctx.seqs.error;

  if (bt.decode) {
    const DecodeSplit sp = decode_split(bt.rows, decode_max_keys(vi.global, bt.max_kv_len), config.decode_chunk);
    p.chunk = sp.chunk;
    p.nsplit = sp.nsplit;
    if (sp.nsplit > 1) {
      const size_t need = attention_workspace_bytes_with_config(bt.rows, bt.max_kv_len, config);
      if (!buf.ws.ptr || buf.ws.bytes < need)
        return invalid_argument("attn: workspace of %zu bytes, %zu needed", buf.ws.bytes, need);
      p.part = static_cast<float*>(buf.ws.ptr);
    }
    TS_RETURN_IF_ERROR(detail::launch_decode(stream, p));
    if (sp.nsplit > 1) TS_RETURN_IF_ERROR(detail::launch_decode_combine(stream, p));
    return Status::ok();
  }
  if (bt.tokens <= 32) {
    const DecodeSplit sp = decode_split(bt.tokens, decode_max_keys(vi.global, bt.max_kv_len), config.decode_chunk);
    const size_t need = sp.nsplit > 1 ? attention_workspace_bytes_with_config(bt.tokens, bt.max_kv_len, config) : 0;
    if (sp.nsplit == 1 || (buf.ws.ptr && buf.ws.bytes >= need)) {
      p.chunk = sp.chunk;
      p.nsplit = sp.nsplit;
      p.part = sp.nsplit > 1 ? static_cast<float*>(buf.ws.ptr) : nullptr;
      TS_RETURN_IF_ERROR(detail::launch_prefill_post(stream, p));
      TS_RETURN_IF_ERROR(detail::launch_verify_attend(stream, p));
      if (sp.nsplit > 1) TS_RETURN_IF_ERROR(detail::launch_verify_combine(stream, p));
      return detail::launch_prefill_commit(stream, p);
    }
  }
  p.chunk = kDecodeMaxChunk;
  p.nsplit = 1;
  TS_RETURN_IF_ERROR(detail::launch_prefill_post(stream, p));
  TS_RETURN_IF_ERROR(detail::launch_prefill_attend(stream, p));
  return detail::launch_prefill_commit(stream, p);
}

Status attention(backend::Stream& stream, const VisitCtx& ctx) { return attention_with_config(stream, ctx, AttnConfig{}); }

}  // namespace attn
}  // namespace kernels
}  // namespace ts
