// The engine of a block-built model: sched::Scheduler over an LmRunner, and the constraint factory. Inkling's are in
// engine/model_engine.*; these take the reply framing and every id as values.
#pragma once

#include <memory>

#include "constrain/constrain.h"
#include "engine/engine.h"
#include "lm/step_core.h"
#include "sched/scheduler.h"

namespace ts {
namespace lm {

struct LmEngineOptions {
  CoreOptions core;
  // info: id (empty: the model's), reply (how replies are framed) and the ids come from the caller's chat format;
  // end_of_turn -1 = the reply format's first;
  // max_context 0 = the model's own. vocab_size, kv_format and supports_images are set here. Speculation is off.
  sched::SchedulerOptions scheduler;
  // Constrained decoding; null: such requests are rejected.
  std::shared_ptr<const constrain::Vocabulary> vocab;
  // Limits of constrained requests. The framing (kind, control ids, end ids) is taken from scheduler.info.reply, and
  // allow_thinking and parallel_tool_calls are set per request.
  constrain::Options constraint;
  int warm_graphs_up_to = 0;  // > 0: capture the decode graphs up to this length at start
};

// Compiles and keeps (by request shape) the constraints of requests. Thread-safe.
sched::ConstraintFactory make_constraint_factory(std::shared_ptr<const constrain::Vocabulary> vocab,
                                                 const constrain::Options& framing);

// The device must outlive the engine.
Result<std::unique_ptr<engine::Engine>> create_lm_engine(backend::Device& device, LmModel model, LmEngineOptions options);

// The scheduler options create_lm_engine uses for a runner that is already made (tests put a runner of their own under
// the scheduler).
Result<sched::SchedulerOptions> lm_scheduler_options(const StepCore& core, const LmEngineOptions& options);

}  // namespace lm
}  // namespace ts
