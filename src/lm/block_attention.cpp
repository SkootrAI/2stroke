#include "lm/block_attention.h"

#include <cmath>
#include <vector>

namespace ts {
namespace lm {

Status BlockAttention::allocate(backend::Device& device, backend::Stream&, const AttentionSpec& s, const blocks::KvLayout& kv,
                                const Limits& limits) {
  blocks::AttnShape shape;
  shape.heads = s.heads;
  shape.kv_heads = s.kv_heads;
  shape.head_dim = s.head_dim;
  blocks::AttnOptions o;
  o.norm_eps = s.norm_eps;
  o.norm_gain_bias = s.norm_gain_bias;
  // 0 is the block's own 1 / sqrt(head_dim); its copies of exact shapes are made for that.
  o.score_scale = s.score_scale == static_cast<float>(1.0 / std::sqrt(static_cast<double>(s.head_dim))) ? 0.0f : s.score_scale;
  o.rope_pairs = s.rope_half ? blocks::RopePairs::kHalf : blocks::RopePairs::kAdjacent;
  o.rot_dim = s.rope_dims == s.head_dim ? 0 : s.rope_dims;
  o.v_norm = s.v_norm;
  o.sliding_window = s.sliding_window;
  blocks::KvLayout layer_kv = kv;
  layer_kv.heads = s.kv_heads;
  layer_kv.head_dim = s.head_dim;
  TS_RETURN_IF_ERROR(block_.allocate(device, shape, o, s.rope_theta, layer_kv, limits.max_rows, limits.max_context));
  const int rot_dim = s.rope_dims ? s.rope_dims : s.head_dim;
  std::vector<uint64_t> turns = s.rope_theta == 0.0
                                    ? std::vector<uint64_t>(static_cast<size_t>(rot_dim / 2), 0ULL)
                                    : blocks::rope_turns(s.rope_theta, s.rope_proportional ? s.head_dim : rot_dim);
  if (static_cast<int>(turns.size()) > rot_dim / 2) turns.resize(static_cast<size_t>(rot_dim / 2));
  TS_ASSIGN_OR_RETURN(rope_, device.alloc(turns.size() * 8));
  TS_RETURN_IF_ERROR(device.copy_to_device(rope_, 0, turns.data(), turns.size() * 8));
  TS_ASSIGN_OR_RETURN(workspace_, device.alloc(blocks::attn_prefill_workspace_bytes(shape, o, limits.max_tokens, limits.max_context)));
  codec_ = kv.codec;
  if (blocks::attn_kv_has_pair_scales(codec_)) {
    std::vector<float> flat;
    for (const auto& p : s.pair_scales) {
      if (p.size() != static_cast<size_t>(s.head_dim)) return invalid_argument("attention: %zu pair scales for a head of %d", p.size(), s.head_dim);
      flat.insert(flat.end(), p.begin(), p.end());
    }
    if (s.pair_scales.size() != static_cast<size_t>(kv.layers))
      return invalid_argument("attention: KV format '%s' needs pair scales of %d layers, the model has %zu", kv.format.c_str(), kv.layers, s.pair_scales.size());
    TS_ASSIGN_OR_RETURN(pair_, device.alloc(flat.size() * 4));
    TS_RETURN_IF_ERROR(device.copy_to_device(pair_, 0, flat.data(), flat.size() * 4));
  }
  limits_ = limits;
  return Status::ok();
}

Status BlockAttention::run(backend::Stream& stream, const AttentionArgs& a) {
  if (a.kv.codec != codec_) return internal_error("attention: KV of codec %d, made for %d", a.kv.codec, codec_);
  blocks::AttnKvArgs kv;
  if (pair_.valid()) kv.pair_scales = pair_.as<float>() + static_cast<size_t>(a.kv_layer) * static_cast<size_t>(block_.shape().head_dim);
  if (a.step.decode) TS_RETURN_IF_ERROR(block_.check(a.step));
  if (!a.step.decode || (a.qsa.qk && a.qsa.update_cache)) {
    if (!workspace_.valid() || a.step.tokens > limits_.max_tokens || a.step.kv_len > limits_.max_context)
      return invalid_argument("attention: a prompt step of %d tokens and %d keys, made for %d and %d", a.step.tokens, a.step.kv_len,
                              limits_.max_tokens, limits_.max_context);
    blocks::AttnPrefillArgs p;
    p.step = a.step;
    p.seqs = a.seqs;
    p.kv = a.kv;
    p.kv.heads = block_.shape().kv_heads;
    p.kv.head_dim = block_.shape().head_dim;
    p.layer = a.kv_layer;
    p.qkv = a.qkv;
    p.qkv_ld = a.qkv_ld;
    p.k_off = a.k_off;
    p.v_off = a.v_off;
    p.q_gain = a.q_gain;
    p.k_gain = a.k_gain;
    p.rope = rope_.as<uint64_t>();
    p.workspace = workspace_.data();
    p.out = a.out;
    p.out_ld = a.out_ld;
    p.qsa = a.qsa;
    p.kv_write_only = a.kv_write_only;
    if (!a.step.decode) return blocks::attn_prefill_kv(stream, block_.shape(), block_.options(), p, kv);
    TS_RETURN_IF_ERROR(blocks::attn_qsa_update(stream, block_.options(), p));
  }
  blocks::AttnLayer layer;
  layer.kv_layer = a.kv_layer;
  layer.q_gain = a.q_gain;
  layer.k_gain = a.k_gain;
  blocks::KvView kv_view = a.kv;
  kv_view.heads = block_.shape().kv_heads;
  kv_view.head_dim = block_.shape().head_dim;
  blocks::AttnArgs da = block_.args(a.step, a.seqs, kv_view, layer, a.qkv, a.qkv_ld, a.out, a.out_ld);
  da.k_off = a.k_off;
  da.v_off = a.v_off;
#if defined(TWOSTROKE_HAVE_HIP)
  kv.prefetch = a.prefetch;
#endif
  return blocks::attn_decode_kv(stream, block_.shape(), block_.options(), da, kv);
}

}  // namespace lm
}  // namespace ts
