#include "lm/kv_type.h"

#include "blocks/attn_kv.h"

namespace ts {
namespace lm {

namespace {
struct Entry {
  KvType type;
  const char* name;
  bool built;
};
constexpr Entry kTypes[] = {
    {KvType::kFp16, "fp16", true},          {KvType::kFp16Int8, "fp16+int8", true},     {KvType::kInt8Pair, "int8 pair", true},
    {KvType::kFp16Int4s, "fp16+int4s", true}, {KvType::kFp16Nvfp4s, "fp16+nvfp4s", true}, {KvType::kBf16, "bf16", false},
    {KvType::kInt8, "int8", false},         {KvType::kInt4, "int4", true},              {KvType::kNvfp4, "nvfp4", true},
    {KvType::kTurboQuant, "turboquant", true}, {KvType::kFp8, "fp8", false},
};
constexpr const char* kArchs[] = {"gfx1201", "gfx1151"};  // of the KV kernel tests
}  // namespace

const char* kv_type_name(KvType t) {
  for (const Entry& e : kTypes)
    if (e.type == t) return e.name;
  return "?";
}

Result<KvType> parse_kv_type(const std::string& name) {
  std::string n = name, known;
  if (n == "int8-pair") n = "int8 pair";
  if (n == "turbo4") n = "turboquant";
  for (const Entry& e : kTypes) {
    if (n == e.name) return e.type;
    if (e.built) known += (known.empty() ? "" : ", ") + std::string(e.name == std::string("int8 pair") ? "int8-pair" : e.name);
  }
  return invalid_argument("unknown KV type '%s' (known: %s)", name.c_str(), known.c_str());
}

Result<blocks::KvLayout> kv_layout(KvType type, int layers, int heads, int head_dim) {
  if (layers < 1 || heads < 1 || head_dim < 1)
    return invalid_argument("KV layout of %d layers, %d heads of %d", layers, heads, head_dim);
  for (const Entry& e : kTypes)
    if (e.type == type && !e.built) return unimplemented("KV type '%s' has no kernels", e.name);
  blocks::KvLayout l;
  l.format = kv_type_name(type);
  l.codec = static_cast<int>(type);
  l.layers = layers;
  l.heads = heads;
  l.head_dim = head_dim;
  l.block_bytes = kv_align_block(blocks::attn_kv_block_bytes(l.codec, heads, head_dim));
  if (l.block_bytes == 0) return unimplemented("KV type '%s' does not take heads of %d", kv_type_name(type), head_dim);
  return l;
}

Status check_kv_device(KvType type, const std::string& arch) {
  if (type == KvType::kFp16) return Status::ok();
  if (arch.rfind("apple_", 0) == 0 || arch.rfind("sm_", 0) == 0) return Status::ok();
  std::string known;
  for (const char* a : kArchs) {
    if (arch == a) return Status::ok();
    known += (known.empty() ? "" : ", ") + std::string(a);
  }
  return unimplemented("KV type '%s' is not offered on %s (it is on %s); fp16 is", kv_type_name(type), arch.c_str(), known.c_str());
}

}  // namespace lm
}  // namespace ts
