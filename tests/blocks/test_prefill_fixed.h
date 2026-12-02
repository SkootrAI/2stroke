// The builds of the prefill attention that the tests and the 2 % gate compare (test_prefill_fixed_*.hip). Same interface.
#pragma once

#include "blocks/attn_prefill.h"
#if defined(TS_ATTN_RIG_POLICY)
#include <cstdlib>
#include <cstring>

#include "blocks/attn_kv.h"
#endif

namespace ts {
namespace blocks {
#define TS_PREFILL_FIXED(ns)                                                                          \
  namespace ns {                                                                                      \
  Status attn_prefill(backend::Stream&, const AttnShape&, const AttnOptions&, const AttnPrefillArgs&); \
  }
TS_PREFILL_FIXED(prefill_fixed_32x8x128)
TS_PREFILL_FIXED(prefill_fixed_16x8x128)
#undef TS_PREFILL_FIXED

#if defined(TS_ATTN_RIG_POLICY)
// What every step runs in this program: FP16 through the policy, or with TWOSTROKE_KV_POLICY=fp16 the FP16 kernels; both for any size.
inline int policy_codec() {
  const char* e = std::getenv("TWOSTROKE_KV_POLICY");
  return e && !std::strcmp(e, "fp16") ? static_cast<int>(kKvFp16) : static_cast<int>(kKvPolicyFp16);
}
#endif

enum class PrefillBuild { kRuntime, kCopy, kFixed };  // run-time sizes; what the engine uses for a served shape; the gate's baseline

inline Status prefill_build(PrefillBuild b, backend::Stream& st, const AttnShape& s, AttnOptions o, AttnPrefillArgs a) {
  if (b != PrefillBuild::kRuntime) a.q_codes = nullptr, a.out_f32 = nullptr;  // not in these builds
#if defined(TS_ATTN_RIG_POLICY)  // the same steps with FP16 through the KV policy: the records must not change
  a.kv.codec = policy_codec();
  o.build = AttnBuild::kRuntime;
  return attn_prefill_kv(st, s, o, a);
#endif
  if (b == PrefillBuild::kFixed)
    return s.heads == 32 ? prefill_fixed_32x8x128::attn_prefill(st, s, o, a) : prefill_fixed_16x8x128::attn_prefill(st, s, o, a);
  o.build = b == PrefillBuild::kCopy ? AttnBuild::kCopy : AttnBuild::kRuntime;
  return attn_prefill(st, s, o, a);
}

}  // namespace blocks
}  // namespace ts
