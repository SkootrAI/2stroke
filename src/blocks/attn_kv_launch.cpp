// The launch of the KV formats; attn_kv.cpp has what needs no kernels.
#include "blocks/attn_kv.h"

// The library of the engine has no test-only format.
#if defined(TS_KV_WITH_POLICY)
#define TS_KV_LAUNCHED(X) TS_ATTN_KV_FORMATS(X)
#else
#define TS_KV_LAUNCHED(X) TS_ATTN_KV_SERVED(X)
#endif

namespace ts {
namespace blocks {
namespace {

// What to launch: a copy's name, or "" for the build for any size.
Status pick(const AttnOptions& o, const std::string& copy, std::string* use) {
  if (o.build == AttnBuild::kClass) return unimplemented("attention: compressed KV has no compiled classes");
  if (o.build == AttnBuild::kCopy && copy.empty()) return unimplemented("attention: no exact copy for this step");
  *use = o.build == AttnBuild::kRuntime ? "" : copy;
  return Status::ok();
}

}  // namespace

Status attn_decode_kv(backend::Stream& stream, const AttnShape& s, const AttnOptions& o, const AttnArgs& a, const AttnKvArgs& kv) {
  if (a.kv.codec == kKvFp16) return attn_decode(stream, s, o, a);
  TS_RETURN_IF_ERROR(attn_decode_kv_check(s, o, a, kv));
  std::string copy;
  TS_RETURN_IF_ERROR(pick(o, attn_kv_copy(s, o, a), &copy));
#define TS_X(id, ns, split, name, pairs)                                                                    \
  if (a.kv.codec == id && copy == "32x8x128") return ns::copy_32x8x128::attn_decode_kv(stream, s, o, a, kv); \
  if (a.kv.codec == id && copy == "16x8x128") return ns::copy_16x8x128::attn_decode_kv(stream, s, o, a, kv); \
  if (a.kv.codec == id) return ns::attn_decode_kv(stream, s, o, a, kv);
  TS_KV_LAUNCHED(TS_X)
#undef TS_X
  return unimplemented("attention: KV format %d is not built", a.kv.codec);
}

Status attn_prefill_kv(backend::Stream& stream, const AttnShape& s, const AttnOptions& o, const AttnPrefillArgs& a,
                       const AttnKvArgs& kv) {
  if (a.kv.codec == kKvFp16) return attn_prefill(stream, s, o, a);
  TS_RETURN_IF_ERROR(attn_prefill_kv_check(s, o, a, kv));
  std::string copy;
  TS_RETURN_IF_ERROR(pick(o, attn_prefill_kv_copy(s, o, a), &copy));
#define TS_X(id, ns, split, name, pairs)                                                                    \
  if (a.kv.codec == id && copy == "32x8x128") return ns::prefill_copy_32x8x128::attn_prefill_kv(stream, s, o, a, kv); \
  if (a.kv.codec == id && copy == "16x8x128") return ns::prefill_copy_16x8x128::attn_prefill_kv(stream, s, o, a, kv); \
  if (a.kv.codec == id) return ns::attn_prefill_kv(stream, s, o, a, kv);
  TS_KV_LAUNCHED(TS_X)
#undef TS_X
  return unimplemented("prefill attention: KV format %d is not built", a.kv.codec);
}

}  // namespace blocks
}  // namespace ts
