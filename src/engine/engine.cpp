#include "engine/engine.h"

#include <chrono>
#include <cmath>

namespace ts {
namespace engine {

const char* finish_reason_name(FinishReason reason) {
  switch (reason) {
    case FinishReason::kStop: return "stop";
    case FinishReason::kLength: return "length";
    case FinishReason::kContextLimit: return "context_limit";
    case FinishReason::kCancelled: return "cancelled";
  }
  return "unknown";
}

const char* reasoning_mode_name(ReasoningSpec::Mode mode) {
  switch (mode) {
    case ReasoningSpec::Mode::kOn: return "on";
    case ReasoningSpec::Mode::kOff: return "off";
    case ReasoningSpec::Mode::kHardOff: return "hard-off";
  }
  return "unknown";
}

std::string constraint_key(const ConstraintSpec& spec) {
  std::string key = std::to_string(static_cast<int>(spec.kind));
  key += spec.allow_thinking ? "\x1fT1" : "\x1fT0";
  if (spec.start != ReplyStart::kFormat) key += spec.start == ReplyStart::kThinking ? "R1" : "R2";
  key += '\x1f';
  key += spec.json_schema;
  if (spec.kind == ConstraintSpec::Kind::kToolCall) {
    key += '\x1f';
    key += spec.tool_name;
    key += spec.parallel_tool_calls ? "\x1fP" : "\x1fS";
    for (const auto& t : spec.tools) {
      key += '\x1f';
      key += t.name;
      key += '\x1e';
      key += t.parameters_json;
    }
  }
  return key;
}

void EventQueue::push(Event event) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    events_.push_back(std::move(event));
  }
  cv_.notify_one();
}

bool EventQueue::pop(Event* out, int64_t timeout_ms) {
  std::unique_lock<std::mutex> lock(mutex_);
  auto ready = [this] { return !events_.empty(); };
  if (timeout_ms < 0) {
    cv_.wait(lock, ready);
  } else if (!cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms), ready)) {
    return false;
  }
  *out = std::move(events_.front());
  events_.pop_front();
  if (out->terminal()) terminal_popped_ = true;
  return true;
}

bool EventQueue::try_pop(Event* out) { return pop(out, 0); }

size_t EventQueue::size() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return events_.size();
}

bool EventQueue::drained() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return terminal_popped_;
}

Status validate_sampling(const SamplingParams& p) {
  auto finite = [](float v) { return std::isfinite(v); };
  if (!finite(p.temperature) || p.temperature < 0.0f || p.temperature > 100.0f)
    return invalid_argument("temperature must be in [0, 100], got %g", p.temperature);
  if (!finite(p.top_p) || p.top_p <= 0.0f || p.top_p > 1.0f)
    return invalid_argument("top_p must be in (0, 1], got %g", p.top_p);
  if (p.top_k < 0) return invalid_argument("top_k must be >= 0, got %d", p.top_k);
  if (!finite(p.min_p) || p.min_p < 0.0f || p.min_p > 1.0f)
    return invalid_argument("min_p must be in [0, 1], got %g", p.min_p);
  if (!finite(p.presence_penalty) || p.presence_penalty < -2.0f || p.presence_penalty > 2.0f)
    return invalid_argument("presence_penalty must be in [-2, 2], got %g", p.presence_penalty);
  if (!finite(p.frequency_penalty) || p.frequency_penalty < -2.0f || p.frequency_penalty > 2.0f)
    return invalid_argument("frequency_penalty must be in [-2, 2], got %g", p.frequency_penalty);
  if (!finite(p.repetition_penalty) || p.repetition_penalty <= 0.0f || p.repetition_penalty > 10.0f)
    return invalid_argument("repetition_penalty must be in (0, 10], got %g", p.repetition_penalty);
  if (p.max_tokens < 0 || (p.max_tokens == 0 && !p.echo_prompt_logprobs))
    return invalid_argument("max_tokens must be > 0, got %d", p.max_tokens);
  if (p.top_logprobs < 0 || p.top_logprobs > 20)
    return invalid_argument("top_logprobs must be in [0, 20], got %d", p.top_logprobs);
  if (p.top_logprobs > 0 && !p.logprobs) return invalid_argument("top_logprobs requires logprobs");
  for (const auto& b : p.logit_bias) {
    if (b.first < 0) return invalid_argument("logit_bias: negative token id %d", b.first);
    if (!finite(b.second) || b.second < -100.0f || b.second > 100.0f)
      return invalid_argument("logit_bias for token %d must be in [-100, 100], got %g", b.first, b.second);
  }
  for (TokenId id : p.stop_ids)
    if (id < 0) return invalid_argument("stop id %d is negative", id);
  if (p.speculative < -1 || p.speculative > 1)
    return invalid_argument("speculative must be -1 (default), 0 or 1, got %d", p.speculative);
  return Status::ok();
}

}  // namespace engine
}  // namespace ts
