#include "blocks/attn_kv.h"

#include "blocks/kv_codecs_split.h"

namespace ts {
namespace blocks {
namespace {

size_t fp16_block_bytes(const AttnShape& s) { return static_cast<size_t>(4) * s.kv_heads * kKvBlockTokens * s.head_dim; }

// The format's own part; then the checks of the FP16 kernels hold for the rest, which does not depend on the format.
template <class Args>
Status check(const AttnShape& s, const Args& a, const AttnKvArgs& kv, Args* fp16) {
  *fp16 = a;
  if (a.kv.codec == kKvFp16) return Status::ok();
  if (s.kv_heads < 1 || s.head_dim < 1) return invalid_argument("attention: %d KV heads of %d", s.kv_heads, s.head_dim);
  const size_t want = attn_kv_block_bytes(a.kv.codec, s.kv_heads, s.head_dim);
  if (want == 0) return unimplemented("attention: KV format %d is not built for a head of %d", a.kv.codec, s.head_dim);
  if (a.kv.block_bytes < want || a.kv.block_bytes % 16 != 0)
    return invalid_argument("attention: KV blocks of %zu bytes, %s needs %zu and a multiple of 16", a.kv.block_bytes,
                            attn_kv_name(a.kv.codec), want);
  if (attn_kv_has_pair_scales(a.kv.codec) != (kv.pair_scales != nullptr))
    return invalid_argument("attention: %s and pair scales do not go together as given", attn_kv_name(a.kv.codec));
  fp16->kv.codec = kKvFp16;
  fp16->kv.block_bytes = fp16_block_bytes(s);
  return Status::ok();
}

}  // namespace

const char* attn_kv_name(int codec) {
  if (codec == kKvFp16) return "fp16";
#define TS_X(id, ns, split, name, pairs) \
  if (codec == id) return name;
  TS_ATTN_KV_FORMATS(TS_X)
#undef TS_X
  return "";
}

bool attn_kv_has_pair_scales(int codec) {
#define TS_X(id, ns, split, name, pairs) \
  if (codec == id) return pairs;
  TS_ATTN_KV_FORMATS(TS_X)
#undef TS_X
  return false;
}

size_t attn_kv_block_bytes(int codec, int kv_heads, int d) {
  if (kv_heads < 1 || d < 1) return 0;
  if (codec == kKvFp16) return static_cast<size_t>(4) * kv_heads * kKvBlockTokens * d;
#define TS_X(id, ns, split, name, pairs) \
  if (codec == id) return split::supports(d) ? split::block_bytes(kv_heads, d) : 0;
  TS_ATTN_KV_FORMATS(TS_X)
#undef TS_X
  return 0;
}

// The FP16 copies' conditions for all but the blocks, whose size must be the one the format's copies are made for.
std::string attn_kv_copy(const AttnShape& s, const AttnOptions& o, const AttnArgs& a) {
  AttnArgs fp16 = a;
  fp16.kv.block_bytes = fp16_block_bytes(s);
  return a.kv.block_bytes == (attn_kv_block_bytes(a.kv.codec, s.kv_heads, s.head_dim) + 255) / 256 * 256 ? attn_copy(s, o, fp16) : "";
}
std::string attn_prefill_kv_copy(const AttnShape& s, const AttnOptions& o, const AttnPrefillArgs& a) {
  AttnPrefillArgs fp16 = a;
  fp16.kv.block_bytes = fp16_block_bytes(s);
  return a.kv.block_bytes == (attn_kv_block_bytes(a.kv.codec, s.kv_heads, s.head_dim) + 255) / 256 * 256 ? attn_prefill_copy(s, o, fp16) : "";
}

Status attn_decode_kv_check(const AttnShape& s, const AttnOptions& o, const AttnArgs& a, const AttnKvArgs& kv) {
  AttnArgs fp16;
  TS_RETURN_IF_ERROR(check(s, a, kv, &fp16));
  return attn_check(s, o, fp16);
}

Status attn_prefill_kv_check(const AttnShape& s, const AttnOptions& o, const AttnPrefillArgs& a, const AttnKvArgs& kv) {
  AttnPrefillArgs fp16;
  TS_RETURN_IF_ERROR(check(s, a, kv, &fp16));
  return attn_prefill_check(s, o, fp16);
}

}  // namespace blocks
}  // namespace ts
