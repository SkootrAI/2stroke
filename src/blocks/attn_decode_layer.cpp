#include "blocks/attn_decode_layer.h"

#include "blocks/attn_kv.h"

#include <cmath>
#include <vector>

namespace ts {
namespace blocks {

Status AttnBlock::allocate(backend::Device& device, const AttnShape& shape, const AttnOptions& options, double rope_base,
                           const KvLayout& kv, int max_rows, int max_context) {
  TS_RETURN_IF_ERROR(attn_check_shape(shape, options));
  if ((rope_base != 0.0 && !(rope_base > 1)) || !std::isfinite(rope_base) || max_rows < 1 || max_context < 1)
    return invalid_argument("attention: rope base %g, %d rows, context %d", rope_base, max_rows, max_context);
  if (kv.heads != shape.kv_heads || kv.head_dim != shape.head_dim || kv.block_tokens != kKvBlockTokens)
    return invalid_argument("attention: KV layout of %d x %d, %d tokens a block, shape of %d x %d", kv.heads, kv.head_dim,
                            kv.block_tokens, shape.kv_heads, shape.head_dim);
  const size_t block = attn_kv_block_bytes(kv.codec, shape.kv_heads, shape.head_dim);
  if (block == 0 || kv.block_bytes < block)
    return unimplemented("attention: KV format '%s' with blocks of %zu bytes is not built", kv.format.c_str(), kv.block_bytes);
  const int rot_dim = options.rot_dim ? options.rot_dim : shape.head_dim;
  const std::vector<uint64_t> turns =
      rope_base == 0.0 ? std::vector<uint64_t>(static_cast<size_t>(rot_dim / 2), 0ULL) : rope_turns(rope_base, rot_dim);
  TS_ASSIGN_OR_RETURN(rope_, device.alloc(turns.size() * 8));
  TS_RETURN_IF_ERROR(device.copy_to_device(rope_, 0, turns.data(), turns.size() * 8));  // 1 KiB or less
  const size_t ws = attn_workspace_bytes(shape, options, max_rows, max_context);
  if (ws > 0) {
    TS_ASSIGN_OR_RETURN(workspace_, device.alloc(ws));
  }
  shape_ = shape;
  options_ = options;
  max_rows_ = max_rows;
  max_context_ = max_context;
  return Status::ok();
}

Status AttnBlock::check(const StepView& step) const {
  if (step.rows > max_rows_ || step.kv_len > max_context_)
    return invalid_argument("attention: a step of %d rows and %d keys, made for %d and %d", step.rows, step.kv_len, max_rows_,
                            max_context_);
  return Status::ok();
}

AttnArgs AttnBlock::args(const StepView& step, const SeqView& seqs, const KvView& kv, const AttnLayer& layer,
                         const uint16_t* qkv, int qkv_ld, uint16_t* out, int out_ld) const {
  AttnArgs a;
  a.step = step;
  a.seqs = seqs;
  a.kv = kv;
  a.layer = layer.kv_layer;
  a.qkv = qkv;
  a.qkv_ld = qkv_ld;
  a.q_gain = layer.q_gain;
  a.k_gain = layer.k_gain;
  a.rope = rope_.as<uint64_t>();
  a.workspace = workspace_.as<float>();
  a.out = out;
  a.out_ld = out_ld;
  return a;
}

}  // namespace blocks
}  // namespace ts
