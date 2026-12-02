// The KV types a user may ask for and their layouts. Adding one changes this
// table and the attention block's codec, not the core.
#pragma once

#include <string>

#include "blocks/state.h"
#include "core/status.h"

namespace ts {
namespace lm {

// The numbers are the attention's (blocks/kv.h, blocks/attn_kv.h).
enum class KvType : int {
  kFp16 = 0, kBf16 = 1, kInt8 = 2, kInt4 = 3, kNvfp4 = 4, kTurboQuant = 5, kFp8 = 6,
  kFp16Int8 = 65, kInt8Pair = 66, kFp16Int4s = 67, kFp16Nvfp4s = 68,
};

const char* kv_type_name(KvType t);  // "fp16", "fp16+int8", "int8 pair", ..., and the names of types that are not built
// The same for a command line: "int8-pair" for "int8 pair".
Result<KvType> parse_kv_type(const std::string& name);

// The layout of `layers` layers of `heads` KV heads of `head_dim`. kUnimplemented for a type without kernels.
Result<blocks::KvLayout> kv_layout(KvType type, int layers, int heads, int head_dim);

// Refuses a type on a device where its kernels are not tested. FP16 is refused nowhere here.
Status check_kv_device(KvType type, const std::string& arch);

// Rounds a block up to the alignment of device buffers.
constexpr size_t kv_align_block(size_t bytes) { return (bytes + 255) / 256 * 256; }

}  // namespace lm
}  // namespace ts
