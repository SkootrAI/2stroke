#include "lm/lm_engine.h"

#include "blocks/fp8.h"
#include "blocks/nvfp4.h"

#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "core/log.h"
#include "core/timer.h"
#include "lm/lm_runner.h"

namespace ts {
namespace blocks {
// Weak fallbacks so host-only test binaries linking twostroke_lm without device
// block libraries still link cleanly; overridden by nvfp4_gemm.hip / fp8.hip / metal_linear.cpp.
__attribute__((weak)) void nvfp4_warm_cublaslt() {}
__attribute__((weak)) void fp8_warm_cublaslt() {}
}  // namespace blocks

namespace lm {

namespace {

constexpr size_t kMaxCached = 256;

class MatcherConstraint final : public sched::TokenConstraint {
 public:
  MatcherConstraint(std::shared_ptr<const constrain::Constraint> c, std::shared_ptr<const constrain::Vocabulary> v)
      : m_(std::move(c), std::move(v)) {}
  Status fill_mask(uint32_t* mask, size_t words) override { return m_.fill_mask(mask, words); }
  Status advance(engine::TokenId id) override { return m_.advance(id); }

 private:
  constrain::Matcher m_;
};

struct ConstraintCache {
  std::mutex mu;
  std::map<std::string, std::shared_ptr<const constrain::Constraint>> map;
};

}  // namespace

sched::ConstraintFactory make_constraint_factory(std::shared_ptr<const constrain::Vocabulary> vocab,
                                                 const constrain::Options& framing) {
  auto cache = std::make_shared<ConstraintCache>();
  return [cache, vocab, framing](const engine::ConstraintSpec& spec) -> Result<std::unique_ptr<sched::TokenConstraint>> {
    if (!vocab) return invalid_argument("constrained decoding needs the tokenizer vocabulary");
    const std::string key = engine::constraint_key(spec);
    std::shared_ptr<const constrain::Constraint> c;
    {
      std::lock_guard<std::mutex> lock(cache->mu);
      auto it = cache->map.find(key);
      if (it != cache->map.end()) c = it->second;
    }
    if (!c) {
      constrain::Options opt = framing;
      opt.parallel_tool_calls = spec.parallel_tool_calls;
      opt.start = spec.start;
      opt.allow_thinking = framing.allow_thinking && spec.allow_thinking;
      std::vector<constrain::ToolSpec> tools;
      for (const auto& t : spec.tools) tools.push_back({t.name, t.parameters_json});
      TS_ASSIGN_OR_RETURN(c, constrain::Constraint::from_spec(spec, tools, opt));
      if (!c) return invalid_argument("no constraint to build");
      std::lock_guard<std::mutex> lock(cache->mu);
      if (cache->map.size() >= kMaxCached) cache->map.clear();
      cache->map.emplace(key, c);
    }
    return std::unique_ptr<sched::TokenConstraint>(new MatcherConstraint(std::move(c), vocab));
  };
}

Result<sched::SchedulerOptions> lm_scheduler_options(const StepCore& core, const LmEngineOptions& options) {
  sched::SchedulerOptions so = options.scheduler;
  const int words = core.model().sampler->mask_words();
  if (options.vocab && words > 0 && options.vocab->mask_words() > static_cast<size_t>(words))
    return invalid_argument("the tokenizer has %zu ids, the model samples %d", options.vocab->size(), core.shape().sample_rows);
  if (so.info.id.empty()) so.info.id = core.model().id;
  so.info.vocab_size = core.shape().sample_rows;
  so.info.supports_images = core.model().forward->supports_images();
  if (so.info.max_context <= 0 || so.info.max_context > core.options().max_context) so.info.max_context = core.options().max_context;
  so.spec_tokens = std::max(0, std::min(so.spec_tokens, core.max_draft()));
  so.spec_batch_tokens =
      so.spec_batch_tokens >= 0 ? std::min(so.spec_batch_tokens, core.max_draft()) : so.spec_tokens;
  so.spec_max_batch = std::max(1, std::min(so.spec_max_batch, core.spec_max_batch()));
  so.kv_format = core.kv().layout().format;  // part of the prefix-cache key
  if (so.info.end_of_turn < 0 && !so.info.reply.end_of_turn.empty() && so.info.reply.end_of_turn[0] < so.info.vocab_size)
    so.info.end_of_turn = so.info.reply.end_of_turn[0];
  if (options.vocab && !so.make_constraint) {
    if (so.info.reply.max_id() >= so.info.vocab_size)  // another model's format, e.g. the default one
      return invalid_argument("the reply format names id %d, the model samples %d", so.info.reply.max_id(), so.info.vocab_size);
    constrain::Options framing = options.constraint;
    constrain::set_framing(so.info.reply, &framing);
    so.make_constraint = make_constraint_factory(options.vocab, framing);
  }
  return so;
}

Result<std::unique_ptr<engine::Engine>> create_lm_engine(backend::Device& device, LmModel model, LmEngineOptions options) {
  if (model.create_engine) return model.create_engine(device, std::move(options));
  TS_ASSIGN_OR_RETURN(std::unique_ptr<StepCore> core, StepCore::create(device, std::move(model), options.core));
  TS_ASSIGN_OR_RETURN(sched::SchedulerOptions so, lm_scheduler_options(*core, options));
  if (options.warm_graphs_up_to > 0) {
    Timer t;
    blocks::nvfp4_warm_cublaslt();
    blocks::fp8_warm_cublaslt();
    TS_RETURN_IF_ERROR(core->warm_graphs(options.warm_graphs_up_to).with_context("warming decode graphs"));
    TS_LOG_INFO("lm: %zu decode graphs warm in %.1f s", core->graphs(), t.elapsed_s());
  }
  auto runner = std::make_unique<LmRunner>(std::move(core));
  return std::unique_ptr<engine::Engine>(new sched::Scheduler(std::move(runner), std::move(so)));
}

}  // namespace lm
}  // namespace ts
