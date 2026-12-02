// The attention block as a model uses it: what one model's layers share (shape, options, rotary table, workspace) and the
// step from the core's views (lm::ForwardArgs: StepView, SeqView, KvView) to a launch. Device memory is taken once, in
// allocate(); decode() only queues.
#pragma once

#include <cstdint>

#include "backend/backend.h"
#include "blocks/attn_decode.h"

namespace ts {
namespace blocks {

struct AttnLayer {                  // what differs from layer to layer
  int kv_layer = 0;                 // index in the KV tables
  const uint16_t* q_gain = nullptr;  // [head_dim] BF16; null: no norm
  const uint16_t* k_gain = nullptr;
};

class AttnBlock {
 public:
  // `kv` is the model's KV layout, checked against the shape. max_rows and max_context as in lm::Limits.
  Status allocate(backend::Device& device, const AttnShape& shape, const AttnOptions& options, double rope_base,
                  const KvLayout& kv, int max_rows, int max_context);

  const AttnShape& shape() const { return shape_; }
  const AttnOptions& options() const { return options_; }
  int qkv_width() const { return (shape_.heads + 2 * shape_.kv_heads) * shape_.head_dim; }
  int out_width() const { return shape_.heads * shape_.head_dim; }
  size_t device_bytes() const { return rope_.size() + workspace_.size(); }

  // The arguments of one layer's decode launch. qkv [T][qkv_ld], out [T][out_ld]; a stride of 0 is the plain width.
  AttnArgs args(const StepView& step, const SeqView& seqs, const KvView& kv, const AttnLayer& layer, const uint16_t* qkv,
                int qkv_ld, uint16_t* out, int out_ld) const;
  // Refuses a step larger than what allocate() took memory for.
  Status check(const StepView& step) const;
  Status decode(backend::Stream& stream, const StepView& step, const SeqView& seqs, const KvView& kv, const AttnLayer& layer,
                const uint16_t* qkv, int qkv_ld, uint16_t* out, int out_ld) const {
    TS_RETURN_IF_ERROR(check(step));
    return attn_decode(stream, shape_, options_, args(step, seqs, kv, layer, qkv, qkv_ld, out, out_ld));
  }

 private:
  AttnShape shape_;
  AttnOptions options_;
  int max_rows_ = 0, max_context_ = 0;
  backend::Buffer rope_, workspace_;
};

}  // namespace blocks
}  // namespace ts
