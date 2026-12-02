// What a family's recipe gives the core and the blocks, as values. No kernel calls, no loops over a
// graph, no model name below this line. Sizes come from the folder's config; everything else is compiled.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "blocks/state.h"
#include "engine/engine.h"
#include "engine/model_profile.h"
#include "lm/step_blocks.h"
#include "weights/tensor_plan.h"

namespace ts {
namespace family {

enum class ResidualType { kBf16, kF32 };
enum class RopeLayout { kAdjacent, kHalf };  // pair i = channels (2i, 2i + 1), or (i, i + d/2)
enum class LayerKind { kAttnSwiglu, kGdnSwiglu };  // Attn+SwiGLU (KV) or GDN+SwiGLU (fixed recurrent state)

struct ModelSpec {
  std::string family, name;  // name: the profile's, or the family's for an unknown config
  bool tested = false;
  // Sizes. Head width, heads and width are independent: none is computed from another.
  int width = 0;
  int ffn = 0;
  int heads = 0, kv_heads = 0, head_dim = 0;
  int embed_rows = 0;   // rows of the embedding and the head
  int sample_rows = 0;  // ids the tokenizer has; the rows above are never sampled
  int max_context = 0;
  std::vector<LayerKind> schedule;  // one entry a layer
  bool tied_head = false;
  // Math options.
  double rms_eps = 0;  // inside the root; the q and k norms use the same
  double rope_theta = 0;
  int rope_dims = 0;   // rotated channels of a head
  RopeLayout rope_layout = RopeLayout::kHalf;
  float score_scale = 0;  // 1 / sqrt(head_dim)
  ResidualType residual = ResidualType::kBf16;
  // State and defaults.
  blocks::StateLayout state;
  int prefill_chunk = 2048;
  int max_batch = 16;
  size_t kv_auto_limit = 0;
  std::vector<std::string> notes;  // startup lines

  int layers() const { return static_cast<int>(schedule.size()); }
  int group_of(int head) const { return head / (heads / kv_heads); }  // the KV head of a query head
};

// Serving values: defaults that a user can change.
struct ServeSpec {
  engine::SamplingParams thinking, plain;         // sampling with and without thinking
  std::vector<engine::TokenId> stop_ids;          // end-of-turn ids
  engine::ReplyFormat reply;                      // for ModelInfo::reply
  int max_new_tokens = 0;                         // generation_config.json's, 0 = none
  std::string chat_format;                        // ChatFormat::name() of the recipe's own format
  const engine::ModelProfile* profile = nullptr;  // what off means
  std::vector<std::pair<std::string, engine::TokenId>> token_ids;  // checked against the tokenizer at start
};

// The tensors by place. Pointers are into the plan of the HfModel.
struct DenseLayerTensors {
  const weights::PlanItem *input_norm = nullptr, *post_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
  const weights::PlanMatrix *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr;
  const weights::PlanMatrix *gate = nullptr, *up = nullptr, *down = nullptr;
};
struct DenseManifest {
  const weights::PlanMatrix* embedding = nullptr;
  const weights::PlanMatrix* head = nullptr;  // the embedding when tied
  const weights::PlanItem* final_norm = nullptr;
  std::vector<DenseLayerTensors> layers;
  uint64_t image_bytes = 0;  // device bytes of the plan, as stored
};

}  // namespace family
}  // namespace ts
