// The attention of a model as its layers use it: one object a model, made once, that owns its device memory (rotary
// table, workspace). The blocks behind it are the decode and the prefill attention over the paged KV; this interface
// lets a model be assembled and tested before and without them.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "backend/backend.h"
#include "blocks/attn_prefill.h"
#include "blocks/state.h"
#include "blocks/step.h"
#include "core/status.h"
#include "lm/step_blocks.h"

namespace ts {
namespace lm {

struct AttentionSpec {
  int heads = 0, kv_heads = 0, head_dim = 0;  // query head c uses KV head floor(c / (heads / kv_heads))
  double norm_eps = 0;       // of the q and k norms, inside the root
  float norm_gain_bias = 0.0f;  // added to q_gain/k_gain in FP32 (1.0f for 1+w RMSNorm)
  float score_scale = 0;
  double rope_theta = 0;
  int rope_dims = 0;         // rotated channels of a head
  bool rope_proportional = false;  // true: inv_freq uses head_dim as denominator (Gemma 4 global)
  bool v_norm = false;       // scaleless RMSNorm on V per head before KV store
  int sliding_window = 0;    // > 0: attend only to keys with q_pos - k_pos < sliding_window
  // For KV formats that divide keys by fixed numbers: of each layer, [head_dim]. Empty when the model gave none.
  std::vector<std::vector<float>> pair_scales;
  bool rope_half = true;     // pair i = channels (i, i + rope_dims / 2); false: (2i, 2i + 1)
  int qkv_width() const { return (heads + 2 * kv_heads) * head_dim; }
  int out_width() const { return heads * head_dim; }
};

struct AttentionArgs {
  blocks::StepView step;             // decode or prefill
  blocks::SeqView seqs;
  blocks::KvView kv;
  int kv_layer = 0;
  const uint16_t* q_gain = nullptr;  // [head_dim] BF16
  const uint16_t* k_gain = nullptr;
  const uint16_t* qkv = nullptr;     // [T][qkv_ld] BF16: q, then k, then v
  int qkv_ld = 0;
  int k_off = -1, v_off = -1;        // optional offsets in qkv row (-1: default qdim, qdim+kdim)
  uint16_t* out = nullptr;           // [T][out_ld] BF16
  int out_ld = 0;
  blocks::AttnQsaArgs qsa;           // optional QSA block-sparse prefill indexer
  bool kv_write_only = false;        // Prefill only. Store KV without producing attention output.
#if defined(TWOSTROKE_HAVE_HIP)
  blocks::AttnPrefetch* prefetch = nullptr;
#endif
};

class Attention {
 public:
  virtual ~Attention() = default;
  // Once, before the KV pool. Refuses a shape or a KV layout it has no kernel for.
  virtual Status allocate(backend::Device& device, backend::Stream& stream, const AttentionSpec& spec,
                          const blocks::KvLayout& kv, const Limits& limits) = 0;
  // The longest prefill step run() takes; 0: any.
  virtual int max_prefill_tokens() const { return 0; }
  // Queues one layer; can be captured when step.decode.
  virtual Status run(backend::Stream& stream, const AttentionArgs& args) = 0;
  // Device pointer to [head_dim] FP32 pair scales for kv_layer, or nullptr when unused.
  virtual const float* pair_scales(int /*kv_layer*/) const { return nullptr; }
};

using MakeAttention = std::function<Result<std::unique_ptr<Attention>>()>;

}  // namespace lm
}  // namespace ts
