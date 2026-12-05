#include "blocks/attn_prefill.h"

namespace ts {
namespace blocks {

size_t attn_prefill_workspace_bytes(const AttnShape& s, const AttnOptions& o, int tokens, int kv_len) {
  if (tokens < 1 || kv_len < 1 || s.heads < 1 || s.head_dim < 1) return 0;
  const size_t T = static_cast<size_t>(tokens), H = static_cast<size_t>(s.heads), d = static_cast<size_t>(s.head_dim);
  const size_t q = (T * H * d * 2 + 255) / 256 * 256;
  const int chunk = attn_prefill_chunk(tokens, kv_len, o.chunk);
  int nsplit = backend::div_up(kv_len, chunk);
  if (!o.chunk && kv_len >= 64 && nsplit < 8) nsplit = 8;  // reserve room for small-batch verify splits
  return q + (nsplit > 1 ? T * H * static_cast<size_t>(nsplit) * (d + 4) * sizeof(float) : 0);
}

Status attn_prefill_check(const AttnShape& s, const AttnOptions& o, const AttnPrefillArgs& a) {
  TS_RETURN_IF_ERROR(attn_check_shape(s, o));
  if (a.step.decode || a.step.rows < 1 || a.step.tokens < 1 || a.step.kv_len < 1)
    return invalid_argument("prefill attention: not a prefill step (%d rows, %d tokens, %d keys)", a.step.rows, a.step.tokens,
                            a.step.kv_len);
  if (!a.step.row_seq || !a.step.row_npast || !a.step.row_ntok || !a.step.row_tok0 || !a.step.tok_row || !a.step.tok_pos ||
      !a.seqs.cap || !a.seqs.error || !a.kv.pool || !a.kv.table || !a.qkv || !a.rope || !a.out || !a.workspace)
    return invalid_argument("prefill attention: a needed array is missing");
  if (a.kv.codec != kKvFp16) return unimplemented("prefill attention: KV codec %d is not built", a.kv.codec);
  if (a.kv.heads != s.kv_heads || a.kv.head_dim != s.head_dim || a.kv.block_tokens != kKvBlockTokens ||
      a.kv.block_bytes < static_cast<size_t>(4) * s.kv_heads * kKvBlockTokens * s.head_dim)
    return invalid_argument("prefill attention: KV blocks of %d x %d, %d tokens, %zu bytes", a.kv.heads, a.kv.head_dim,
                            a.kv.block_tokens, a.kv.block_bytes);
  if (a.layer < 0 || a.layer >= a.kv.layers) return invalid_argument("prefill attention: KV layer %d of %d", a.layer, a.kv.layers);
  const int qdim = s.heads * s.head_dim, kdim = s.kv_heads * s.head_dim;
  const int ld = a.qkv_ld ? a.qkv_ld : qdim + 2 * kdim;
  const int ko = a.k_off >= 0 ? a.k_off : qdim, vo = a.v_off >= 0 ? a.v_off : qdim + kdim;
  if (a.q_off < 0 || a.q_off > ld - qdim || ko > ld - kdim || vo > ld - kdim || (a.out_ld != 0 && a.out_ld < qdim))
    return invalid_argument("prefill attention: q, k, v at %d, %d, %d of %d, output stride %d", a.q_off, ko, vo, ld, a.out_ld);
  return Status::ok();
}

std::string attn_prefill_copy(const AttnShape& s, const AttnOptions& o, const AttnPrefillArgs& a) {
  if ((s.heads != 32 && s.heads != 16) || s.kv_heads != 8 || s.head_dim != 128) return "";
  const int qdim = s.heads * 128, kdim = 8 * 128;
  const bool offsets = a.q_off == 0 && (a.k_off < 0 || a.k_off == qdim) && (a.v_off < 0 || a.v_off == qdim + kdim);
  const bool strides = (a.qkv_ld == 0 || a.qkv_ld == qdim + 2 * kdim) && (a.out_ld == 0 || a.out_ld == qdim);
  const bool options = static_cast<float>(o.norm_eps) == 1e-6f && o.norm_gain_bias == 0.0f && o.score_scale == 0 &&
                       !o.v_norm && o.sliding_window == 0 &&
                       (o.rot_dim == 0 || o.rot_dim == s.head_dim) && (o.chunk == 0 || o.chunk == kAttnChunk);
  if (!offsets || !strides || !options || !a.q_gain || !a.k_gain || a.q_codes || a.out_f32 || a.step.pos3 ||
      a.kv.block_bytes != static_cast<size_t>(4) * 8 * kKvBlockTokens * 128)
    return "";
  return s.heads == 32 ? "32x8x128" : "16x8x128";
}

}  // namespace blocks
}  // namespace ts
