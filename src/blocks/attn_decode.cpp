#include "blocks/attn_decode.h"

namespace ts {
namespace blocks {

Status attn_check_shape(const AttnShape& s, const AttnOptions& o) {
  if (s.heads < 1 || s.kv_heads < 1 || s.heads % s.kv_heads != 0)
    return invalid_argument("attention: %d heads, %d KV heads", s.heads, s.kv_heads);
  if (s.head_dim != 128 && s.head_dim != 256 && s.head_dim != 512)
    return unimplemented("attention: head dim %d (128, 256, and 512 are built)", s.head_dim);
  if (s.heads / s.kv_heads > kMaxQueriesPerGroup)
    return unimplemented("attention: %d query heads a KV head (at most %d)", s.heads / s.kv_heads, kMaxQueriesPerGroup);
  if (o.rope_pairs != RopePairs::kHalf) return unimplemented("attention: adjacent rotary pairs are not built");
  if (o.rot_dim != 0 && (o.rot_dim < 2 || o.rot_dim > s.head_dim || o.rot_dim % 2 != 0))
    return invalid_argument("attention: rot_dim %d of head_dim %d (must be even and in 2..head_dim)", o.rot_dim, s.head_dim);
  if (o.output_gate) return unimplemented("attention: the output gate is not built");
  if (!(o.norm_eps >= 0) || !(o.score_scale >= 0))
    return invalid_argument("attention: norm eps %g, score scale %g", o.norm_eps, static_cast<double>(o.score_scale));
  if (o.chunk != 0 && (o.chunk < 64 || o.chunk > kAttnMaxChunk || o.chunk % 64 != 0))
    return invalid_argument("attention: chunk %d", o.chunk);
  return Status::ok();
}

size_t attn_workspace_bytes(const AttnShape& s, const AttnOptions& o, int rows, int kv_len) {
  const int chunk = o.chunk ? o.chunk : kAttnChunk;
  const int nsplit = backend::div_up(kv_len, chunk);
  if (nsplit <= 1 || rows < 1) return 0;
  return static_cast<size_t>(rows) * s.heads * nsplit * (s.head_dim + 4) * sizeof(float);
}

std::string attn_class_name(const AttnShape& s) {
  if (s.kv_heads < 1) return "runtime";
#define TS_ATTN_CLASS(r, d) \
  if (s.heads == s.kv_heads * r && s.head_dim == d) return "d" #d "xq" #r;
#include "blocks/attn_decode_classes.inc"
#undef TS_ATTN_CLASS
  return "runtime";
}

std::string attn_copy(const AttnShape& s, const AttnOptions& o, const AttnArgs& a) {
  if ((s.heads != 32 && s.heads != 16) || s.kv_heads != 8 || s.head_dim != 128) return "";
  const int qdim = s.heads * 128, kdim = 8 * 128;
  const bool offsets = a.q_off == 0 && (a.k_off < 0 || a.k_off == qdim) && (a.v_off < 0 || a.v_off == qdim + kdim);
  const bool strides = (a.qkv_ld == 0 || a.qkv_ld == qdim + 2 * kdim) && (a.out_ld == 0 || a.out_ld == qdim);
  const bool options = static_cast<float>(o.norm_eps) == 1e-6f && o.norm_gain_bias == 0.0f && o.score_scale == 0 &&
                       !o.v_norm && o.sliding_window == 0 &&
                       (o.rot_dim == 0 || o.rot_dim == s.head_dim) && (o.chunk == 0 || o.chunk == kAttnChunk);
  if (!offsets || !strides || !options || !a.q_gain || !a.k_gain || a.q_codes || a.step.pos3 ||
      a.kv.block_bytes != static_cast<size_t>(4) * 8 * kKvBlockTokens * 128)
    return "";
  return s.heads == 32 ? "32x8x128" : "16x8x128";
}

Status attn_check_rows(int rows, int tokens, int max_seqs, const int32_t* row_seq, const int32_t* row_tok0, const int32_t* row_ntok) {
  if (rows < 1 || tokens < 1 || max_seqs < 1 || !row_seq || !row_tok0)
    return invalid_argument("step rows: %d rows, %d tokens, %d slots", rows, tokens, max_seqs);
  for (int b = 0; b < rows; ++b) {
    if (row_seq[b] < 0) continue;
    if (row_seq[b] >= max_seqs) return invalid_argument("step rows: row %d has slot %d of %d", b, row_seq[b], max_seqs);
    const int n = row_ntok ? row_ntok[b] : 1;
    if (n < 1 || n > tokens || row_tok0[b] < 0 || row_tok0[b] > tokens - n)
      return invalid_argument("step rows: row %d has %d tokens at token row %d of %d", b, n, row_tok0[b], tokens);
    for (int a = 0; a < b; ++a) {
      if (row_seq[a] < 0) continue;
      const int m = row_ntok ? row_ntok[a] : 1;
      if (row_seq[a] == row_seq[b] || (row_tok0[a] < row_tok0[b] + n && row_tok0[b] < row_tok0[a] + m))
        return invalid_argument("step rows: rows %d and %d share a slot or a token row", a, b);
    }
  }
  return Status::ok();
}

Status attn_check(const AttnShape& s, const AttnOptions& o, const AttnArgs& a) {
  TS_RETURN_IF_ERROR(attn_check_shape(s, o));
  if (!a.step.decode || a.step.tokens != a.step.rows || a.step.rows < 1 || a.step.kv_len < 1)
    return invalid_argument("attention: not a decode step (%d rows, %d tokens, %d keys)", a.step.rows, a.step.tokens,
                            a.step.kv_len);
  if (!a.step.row_seq || !a.step.row_npast || !a.step.row_tok0 || !a.step.tok_pos || !a.seqs.cap || !a.seqs.error ||
      !a.kv.pool || !a.kv.table || !a.qkv || !a.rope || !a.out)
    return invalid_argument("attention: a needed array is missing");
  if (a.kv.codec != kKvFp16) return unimplemented("attention: KV codec %d is not built", a.kv.codec);
  if (a.kv.heads != s.kv_heads || a.kv.head_dim != s.head_dim || a.kv.block_tokens != kKvBlockTokens ||
      a.kv.block_bytes < static_cast<size_t>(4) * s.kv_heads * kKvBlockTokens * s.head_dim)
    return invalid_argument("attention: KV blocks of %d x %d, %d tokens, %zu bytes", a.kv.heads, a.kv.head_dim,
                            a.kv.block_tokens, a.kv.block_bytes);
  if (a.layer < 0 || a.layer >= a.kv.layers) return invalid_argument("attention: KV layer %d of %d", a.layer, a.kv.layers);
  const int qdim = s.heads * s.head_dim, kdim = s.kv_heads * s.head_dim;
  const int ld = a.qkv_ld ? a.qkv_ld : qdim + 2 * kdim;
  const int ko = a.k_off >= 0 ? a.k_off : qdim, vo = a.v_off >= 0 ? a.v_off : qdim + kdim;
  if (a.q_off < 0 || a.q_off > ld - qdim || ko > ld - kdim || vo > ld - kdim || (a.out_ld != 0 && a.out_ld < qdim))
    return invalid_argument("attention: q, k, v at %d, %d, %d of %d, output stride %d", a.q_off, ko, vo, ld, a.out_ld);
  if (attn_workspace_bytes(s, o, a.step.rows, a.step.kv_len) > 0 && !a.workspace)
    return invalid_argument("attention: no workspace for %d keys", a.step.kv_len);
  return Status::ok();
}

}  // namespace blocks
}  // namespace ts
