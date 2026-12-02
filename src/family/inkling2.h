// The real engine: sched::Scheduler over model::Model on one GPU.
//
// ModelEngineRunner adapts model::Model to sched::ModelRunner:
//  - KV: Model reserves every block of [0, cap) at add_sequence; blocks_for_cap mirrors its count
//    (local rings: min(blocks, 64) per local slot; global slots: every block).
//  - Prefill: one Model::prefill call per scheduler slice (Model chunks it further by prefill_chunk);
//    only the last slice samples.
//  - Decode: Model::decode_set_batch when the row set changes, then one Model::decode_step (a graph
//    replay); the sampled ids are read back from the device token log.
//  - Device errors: the sticky error words come back with the tokens (the same copy for prefill and
//    decode, one more asynchronous copy before the verify round's synchronize) as SampledToken::error.
//  - Logprobs: the sampler kernel can produce them, but Model does not expose its outputs, so they are
//    computed on the host from the step's logits (Model returns them on request). This copies
//    kVocab floats per row per step and is only done for requests that ask for logprobs.
//  - Images (ModelEngineOptions::encoder): set_images encodes them on the scheduler thread with the
//    vision encoder at admission; each prefill slice gets the rows of the placeholders it contains
//    (PrefillOptions::image_features maps the placeholders of one prefill call).
//  - Constrained decoding (ModelEngineOptions::vocab): set_masks uploads the mask rows through
//    Model::set_allow_masks and sets kSampleUseMask in the sequence's sampler params while it is
//    constrained. The constraints are src/constrain Matchers (make_constraint_factory), compiled at
//    submit and cached by schema text.
//  - Reasoning hard off: set_thinking_ban sets kSampleBanThinking in the sequence's sampler
//    params, so prefill, decode and verify samples never pick <|content_thinking|>. create_model_engine turns
//    it on only when ModelInfo::content_thinking is the id the sampler bans; else the scheduler masks the id.
//  - Speculative decoding (ModelEngineOptions::drafter): the
//    model's captures feed the drafter on every prefill chunk and verify step; speculate() runs one
//    Drafter::draft and one Model::verify (greedy drafts, the target samples every position with the
//    row's own parameters: exact for greedy and sampled decoding) and reads the committed tokens from the
//    verify result. Plain decode steps do not capture, so positions a sequence decoded plainly are holes in
//    its drafter context (lossless; only acceptance drops there).
//  - Not supported by Model's API (rejected by the scheduler): logit_bias (no bias upload).
#pragma once

#include <map>
#include <memory>
#include <vector>

#include "core/status.h"
#include "engine/engine.h"
#include "family/family.h"
#include "family/qwen3_blocks.h"
#include "blocks/inkling2/inkling2_mini.h"
#include "sched/scheduler.h"

namespace ts {
namespace vision {
class Encoder;
}
namespace constrain {
class Vocabulary;
}
namespace spec {
class Drafter;
}
namespace weights {
class WeightFile;
}
namespace engine {

class Inkling2MiniRunner final : public sched::ModelRunner {
 public:
  // With a drafter (created over `model`'s weights and stream), the runner turns the model's captures on.
  Inkling2MiniRunner(model::Inkling2MiniModel& model, vision::Encoder* encoder = nullptr, spec::Drafter* drafter = nullptr);

  int max_seqs() const override;
  int max_batch() const override;
  int max_context() const override;
  int prefill_chunk() const override;
  int blocks_total() const override;
  int blocks_free() const override;
  int blocks_for_cap(int cap) const override;
  static int kv_blocks_for_cap(int cap);

  Result<int> add_sequence(int cap) override;
  Status remove_sequence(int seq) override;
  Status set_sampling(int seq, const SamplingParams& params, uint64_t seed) override;
  Status prefill(int seq, const TokenId* ids, int n, bool last, int top_logprobs, sched::SampledToken* out) override;
  Status decode(const std::vector<int>& seqs, const std::vector<int>& top_logprobs,
                std::vector<sched::SampledToken>* out) override;
  Status set_images(int seq, const std::vector<TokenId>& prompt, const std::vector<vision::Image>& images) override;
  int mask_words() const override;
  Status set_masks(const std::vector<int>& seqs, const std::vector<const uint32_t*>& masks) override;
  bool can_ban_thinking() const override { return can_ban_; }
  Status set_thinking_ban(int seq, bool ban) override;
  // Whether the model's <|content_thinking|> id is the one kSampleBanThinking bans. Call before serving.
  void enable_thinking_ban(bool on) { can_ban_ = on; }
  int max_draft() const override;
  Status speculate(const std::vector<int>& seqs, int k, const std::vector<TokenId>& stop_ids,
                   std::vector<std::vector<sched::SampledToken>>* out) override;
  Status init_status() const { return init_; }

  // Captures the decode graphs of every row bucket for KV lengths up to max_len, on throwaway
  // sequences, so no capture lands inside a request. Call before serving.
  Status warm_graphs(int max_len);
  // Runs a speculative round of every draft length 1..max_k for 1..max_rows rows on throwaway sequences, so
  // the verify buffers are allocated and the drafter's graphs captured before serving.
  Status warm_spec(int max_k, int max_rows);

 private:
  Status apply_params(int seq);
  struct SeqImages {
    std::vector<uint16_t> rows;  // [placeholders][kHidden] bf16, in placeholder order
    size_t next = 0;             // rows already given to prefill calls
  };
  model::Inkling2MiniModel& m_;
  vision::Encoder* enc_ = nullptr;
  spec::Drafter* drafter_ = nullptr;
  Status init_;
  std::vector<int> batch_;  // the decode batch set on the model (empty: must be set again)
  std::map<int, model::SampleParams> params_;  // per sequence, without the mask and ban flags
  std::map<int, bool> masked_;                 // sequences whose params carry kSampleUseMask
  std::map<int, bool> banned_;                 // sequences whose params carry kSampleBanThinking
  bool can_ban_ = false;
  std::map<int, SeqImages> images_;
};

// Log-probability of `id` and the `top` best ids (ties: lower id) of one logits row.
void host_logprobs(const float* logits, int vocab, TokenId id, int top, sched::SampledToken* out);

struct Inkling2MiniEngineOptions {
  sched::SchedulerOptions scheduler;
  int warm_graphs_up_to = 0;  // > 0: Inkling2MiniRunner::warm_graphs(this) before serving
  // Images: the vision encoder on the model's device (created before the model; must outlive the
  // engine). Null: requests with images are rejected.
  vision::Encoder* encoder = nullptr;
  // Constrained decoding: the tokenizer's vocabulary. Null: constrained requests are rejected.
  std::shared_ptr<const constrain::Vocabulary> vocab;
  // Speculative decoding: the drafter over the model (create_drafter; must outlive the engine). Null: no
  // speculation (scheduler.spec_tokens is then ignored).
  spec::Drafter* drafter = nullptr;
  bool warm_spec = true;  // with a drafter and spec_tokens > 0: warm_spec(spec_tokens, spec_max_batch)
};

// The DSpark drafter (src/spec_decode) for serving `model`: weights from a drafter .2sw, context state for
// every sequence slot and position, rows up to the model's max_batch, graph replays per (rows, k). Its
// device memory comes after the model's KV pool: about 0.64 GB of weights plus 4 KiB per slot and position
// of max_context (2.1 GB at 16 x 32768) plus 16 MiB per slot; the first verify step adds 0.25 GB.
Result<std::unique_ptr<spec::Drafter>> create_drafter(model::Inkling2MiniModel& model, const weights::WeightFile& file);

// src/constrain Matchers as scheduler constraints: Constraints are compiled once per distinct spec (cached,
// thread-safe) and every request gets its own Matcher.
sched::ConstraintFactory make_constraint_factory(std::shared_ptr<const constrain::Vocabulary> vocab);

// The engine over `model` (which must outlive it).
Result<std::unique_ptr<Engine>> create_inkling2_mini_engine(model::Inkling2MiniModel& model,
                                                            Inkling2MiniEngineOptions options);

}  // namespace engine

namespace family {

Family inkling2_family(Qwen3BlockOptions options);

}  // namespace family
}  // namespace ts
