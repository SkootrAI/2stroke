// sched::ModelRunner over a StepCore: what the scheduler calls for a block-built model. Text only: images and
// speculation keep the interface's refusing defaults.
//
// The scheduler thread drives it. submit() reads max_*(), blocks_total(), blocks_for_cap(), mask_words() and
// can_ban_thinking() from other threads: they do not change after construction.
#pragma once

#include <memory>
#include <vector>

#include "lm/step_core.h"
#include "sched/scheduler.h"

namespace ts {
namespace lm {

// The log-probability of `id` and the `top` best alternatives under the row's raw logits (no penalties, mask or
// temperature), as the Inkling engine reports them: values that are not finite count as -inf, ties go to the lower id.
void host_logprobs(const std::vector<float>& logits, engine::TokenId id, int top, sched::SampledToken* out);

class LmRunner : public sched::ModelRunner {
 public:
  explicit LmRunner(std::unique_ptr<StepCore> core);

  int max_seqs() const override { return core_->options().max_seqs; }
  int max_batch() const override { return core_->options().max_batch; }
  int max_context() const override { return core_->options().max_context; }
  int prefill_chunk() const override { return core_->options().prefill_chunk; }
  int blocks_total() const override { return core_->kv().blocks_total(); }
  int blocks_free() const override { return core_->kv().blocks_free(); }
  int blocks_for_cap(int cap) const override { return core_->kv().blocks_for_cap(cap); }

  Result<int> add_sequence(int cap) override;
  Status remove_sequence(int seq) override;
  Status set_sampling(int seq, const engine::SamplingParams& params, uint64_t seed) override;
  Status prefill(int seq, const engine::TokenId* ids, int n, bool last, int top_logprobs, sched::SampledToken* out) override;
  Status score_prompt_logprobs(int seq, const engine::TokenId* ids, int n, int top_logprobs,
                               std::vector<engine::PromptTokenLogprob>* out) override;
  Status decode(const std::vector<int>& seqs, const std::vector<int>& top_logprobs, std::vector<sched::SampledToken>* out) override;

  bool can_truncate() const override { return core_->can_truncate(); }
  Status truncate(int seq, int n) override { return core_->truncate(seq, n); }
  int mask_words() const override { return core_->model().sampler->mask_words(); }
  Status set_masks(const std::vector<int>& seqs, const std::vector<const uint32_t*>& masks) override;
  bool can_ban_thinking() const override { return core_->model().sampler->can_ban(); }
  Status set_thinking_ban(int seq, bool ban) override;
  int max_draft() const override { return core_->max_draft(); }
  uint64_t graph_captures() const override { return core_->graph_captures(); }
  Status speculate(const std::vector<int>& seqs, int k, const std::vector<engine::TokenId>& stop_ids,
                   std::vector<std::vector<sched::SampledToken>>* out) override;
  Status set_images(int seq, const std::vector<engine::TokenId>& prompt,
                    const std::vector<vision::Image>& images) override;

  StepCore& core() { return *core_; }

 private:
  Status check(int seq) const;
  Status want_logprobs(int seq, int top, bool* host);
  void token(const StepTokens& t, size_t row, int top, sched::SampledToken* out) const;

  std::unique_ptr<StepCore> core_;
  std::vector<SampleParams> params_;  // per slot: what the core has
};

}  // namespace lm
}  // namespace ts
