// lm::Attention over the shared attention blocks: the decode kernel for decode steps, the prefill kernels for prompts. The two
// share the rotary table and the KV format (the layout's); the prefill workspace is for the longest step and the whole context, so it grows with both.
#pragma once

#include "blocks/attn_decode_layer.h"
#include "blocks/attn_kv.h"
#include "lm/attention.h"

namespace ts {
namespace lm {

class BlockAttention final : public Attention {
 public:
  Status allocate(backend::Device& device, backend::Stream& stream, const AttentionSpec& spec, const blocks::KvLayout& kv,
                  const Limits& limits) override;
  Status run(backend::Stream& stream, const AttentionArgs& args) override;
  const float* pair_scales(int kv_layer) const override {
    return pair_.valid()
               ? pair_.as<float>() + static_cast<size_t>(kv_layer) * static_cast<size_t>(block_.shape().head_dim)
               : nullptr;
  }

  size_t prefill_workspace_bytes() const { return workspace_.size(); }

 private:
  blocks::AttnBlock block_;
  int codec_ = 0;
  backend::Buffer rope_, workspace_;  // of prefill
  backend::Buffer pair_;              // [layers][head_dim] FP32, for a KV format that has pair scales
  Limits limits_;
};

}  // namespace lm
}  // namespace ts
