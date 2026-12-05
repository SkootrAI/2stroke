// lm::Sampler over the block sampler (blocks/sampler/sampler.h): it owns the per-slot history, the workspace and the
// bias arrays (empty: the scheduler refuses logit_bias), and takes the build for the model's shape once.
#pragma once

#include <memory>
#include <vector>

#include "blocks/sampler/sampler.h"
#include "lm/step_blocks.h"

namespace ts {
namespace lm {

class BlockSampler final : public Sampler {
 public:
  // sample_rows is the model's (ModelShape); allocate() refuses another one. At most kMaxBans ban ids, all in
  // [0, sample_rows).
  static Result<std::unique_ptr<BlockSampler>> create(int sample_rows, const std::vector<int32_t>& ban_ids);

  int mask_words() const override;
  bool can_ban() const override { return !ban_ids_.empty(); }
  bool device_logprobs() const override { return true; }
  size_t params_bytes() const override;
  void encode(const SampleParams& params, void* out) const override;
  Status allocate(backend::Device& device, backend::Stream& stream, const Limits& limits, const ModelShape& shape) override;
  Status reset(backend::Stream& stream, int seq) override;
  Status add_prompt(backend::Stream& stream, int seq, const int32_t* ids, int n) override;
  Status sample(backend::Stream& stream, const SampleArgs& args) override;
  bool supports_spec_rng() const override { return true; }
  Status save_rng(backend::Stream& stream) override;
  Status restore_rng(backend::Stream& stream) override;
  Status copy_saved_rng_to_host(backend::Stream& stream, uint64_t* dst, int max_seqs) override;
  Status set_rng_step(backend::Stream& stream, int seq, uint64_t step) override;

  const char* build_name() const { return build_.name; }  // after allocate()

 private:
  BlockSampler(int vocab, const std::vector<int32_t>& ban_ids) : vocab_(vocab), ban_ids_(ban_ids) {}
  Status check_seq(int seq) const;

  backend::Device* dev_ = nullptr;
  int vocab_ = 0;
  int logits_ld_ = 0;
  std::vector<int32_t> ban_ids_;
  Limits limits_;
  blocks::sampler::Build build_{nullptr, nullptr};
  backend::Buffer counts_, seen_, rng_, rng_saved_, h_rng_, bias_ids_, bias_values_, ws_;
};

}  // namespace lm
}  // namespace ts
