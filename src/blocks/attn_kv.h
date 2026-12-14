// Attention over the KV formats: FP16 runs the kernels of attn_decode.h and attn_prefill.h; a compressed format runs a build of
// the same kernels for that format.
#pragma once

#include "blocks/attn_decode.h"
#include "blocks/attn_prefill.h"

namespace ts {
namespace blocks {

// Numbers of the compressed formats in KvView::codec, after those of KvCodec (kv.h).
enum KvKernelFormat : int {
  kKvPolicyFp16 = 64,  // FP16 through the policy: tests only
  kKvFp16Int8Format = 65,
  kKvInt8PairFormat = 66,
  kKvFp16Int4sFormat = 67,
  kKvFp16Nvfp4sFormat = 68,
};

struct AttnKvArgs {
  const float* pair_scales = nullptr;  // [d] FP32, for a format that has them (kv_pair_scales)
#if defined(TWOSTROKE_HAVE_HIP)
  AttnPrefetch* prefetch = nullptr;
#endif
};

// "fp16", "fp16+int8", ...; "" for a number that is no format.
const char* attn_kv_name(int codec);
// Whether a served format needs AttnKvArgs::pair_scales.
bool attn_kv_has_pair_scales(int codec);
// Bytes of a block of `kv_heads` KV heads of d; 0 for a number that is no format, or a d it does not take.
// A block of a pool is 16-byte aligned: its bytes are rounded up to 16 by who lays the pool out.
size_t attn_kv_block_bytes(int codec, int kv_heads, int d);

// attn_decode() and attn_prefill() for the format in args.kv.codec. The checks are theirs, and the format's own.
Status attn_decode_kv(backend::Stream& stream, const AttnShape& shape, const AttnOptions& options, const AttnArgs& args,
                      const AttnKvArgs& kv = AttnKvArgs());
Status attn_prefill_kv(backend::Stream& stream, const AttnShape& shape, const AttnOptions& options, const AttnPrefillArgs& args,
                       const AttnKvArgs& kv = AttnKvArgs());
// The exact copy that a step of a compressed format would use: "32x8x128", "16x8x128", or "" for the build for any size.
std::string attn_kv_copy(const AttnShape& shape, const AttnOptions& options, const AttnArgs& args);
std::string attn_prefill_kv_copy(const AttnShape& shape, const AttnOptions& options, const AttnPrefillArgs& args);
// What the two check before they launch; also for hosts without a device.
Status attn_decode_kv_check(const AttnShape& shape, const AttnOptions& options, const AttnArgs& args, const AttnKvArgs& kv);
Status attn_prefill_kv_check(const AttnShape& shape, const AttnOptions& options, const AttnPrefillArgs& args, const AttnKvArgs& kv);

// One entry a format: number, namespace of its build (files of their own), what it stores, name, whether it has pair scales.
#define TS_ATTN_KV_SERVED(X)                                             \
  X(kKvFp16Int8Format, kv_fp16_int8, KvFp16Int8, "fp16+int8", false)     \
  X(kKvInt8PairFormat, kv_int8_pair, KvInt8Pair, "int8 pair", true)      \
  X(kKvFp16Int4sFormat, kv_fp16_int4s, KvFp16Int4s, "fp16+int4s", false) \
  X(kKvFp16Nvfp4sFormat, kv_fp16_nvfp4s, KvFp16Nvfp4s, "fp16+nvfp4s", false) \
  X(kKvInt4, kv_int4, KvInt4Full, "int4", true)                          \
  X(kKvNvfp4, kv_nvfp4, KvNvfp4Full, "nvfp4", true)                      \
  X(kKvTurboQuant, kv_turbo4, KvTurbo4, "turboquant", false)
// With the one that only tests use.
#define TS_ATTN_KV_FORMATS(X)                                  \
  X(kKvPolicyFp16, kv_policy_fp16, KvSplitFp16, "fp16 policy", false) \
  TS_ATTN_KV_SERVED(X)

#define TS_KV_DECODE Status attn_decode_kv(backend::Stream&, const AttnShape&, const AttnOptions&, const AttnArgs&, const AttnKvArgs&);
#define TS_KV_PREFILL Status attn_prefill_kv(backend::Stream&, const AttnShape&, const AttnOptions&, const AttnPrefillArgs&, const AttnKvArgs&);
#define TS_X(id, ns, split, name, pairs)                   \
  namespace ns {                                           \
  TS_KV_DECODE TS_KV_PREFILL                               \
  namespace copy_32x8x128 { TS_KV_DECODE }                 \
  namespace copy_16x8x128 { TS_KV_DECODE }                 \
  namespace prefill_copy_32x8x128 { TS_KV_PREFILL }        \
  namespace prefill_copy_16x8x128 { TS_KV_PREFILL }        \
  }
TS_ATTN_KV_FORMATS(TS_X)
#undef TS_X
#undef TS_KV_DECODE
#undef TS_KV_PREFILL

}  // namespace blocks
}  // namespace ts
