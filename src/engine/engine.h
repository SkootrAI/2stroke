// The engine API the server uses. The engine owns model, KV cache and scheduler; the server
// tokenizes, submits a Request, and receives a stream of Events per request.
//
// Streaming contract (every implementation, including MockEngine, must keep it):
//  1. submit() validates the request synchronously. Invalid requests fail there with a Status
//     and produce no events.
//  2. After a successful submit(), the request produces zero or more kToken events, one per
//     generated token in generation order, delivered as soon as each token is sampled (with
//     speculative decoding, as soon as the round that verified it ends: a round delivers its
//     accepted tokens one event each, in order).
//  3. Then exactly one terminal event: kFinished (with reason and usage) or kError. Nothing
//     follows a terminal event, and every accepted request gets one, including cancelled ones
//     (kFinished with FinishReason::kCancelled) and those alive at shutdown().
//  4. Events of one request are never delivered concurrently and are delivered in order.
//     Events of different requests may be delivered from different threads at the same time.
//  5. Delivery is either through Request::on_event (called on an engine thread; it must be fast
//     and must not block; it may call cancel()), or, if on_event is empty, through the
//     RequestHandle's EventQueue, which the caller drains from any thread.
//  6. Stop token ids end generation with kStop; the stop token itself is not delivered as a
//     kToken event. Stop *strings* are matched on text by the server (text/chat.h).
#pragma once

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "core/status.h"
#include "engine/reply_format.h"
#include "engine/reply_start.h"
#include "vision/image.h"

namespace ts {
namespace engine {

using RequestId = uint64_t;

struct SamplingParams {
  float temperature = 1.0f;  // 0 = greedy
  float top_p = 1.0f;        // 1 = off
  int top_k = 0;             // 0 = off
  float min_p = 0.0f;        // 0 = off
  float presence_penalty = 0.0f;
  float frequency_penalty = 0.0f;
  float repetition_penalty = 1.0f;  // 1 = off
  uint64_t seed = 0;
  bool has_seed = false;     // false: the engine picks a seed
  std::vector<std::pair<TokenId, float>> logit_bias;
  std::vector<TokenId> stop_ids;  // in addition to the model's end-of-turn token
  bool ignore_eos = false;        // do not stop on the model's end-of-turn token (benchmarks)
  int max_tokens = 256;           // generated tokens, > 0 (or 0 with echo_prompt_logprobs)
  bool logprobs = false;
  int top_logprobs = 0;           // 0..20, requires logprobs
  bool echo_prompt_logprobs = false;  // /v1/completions echo+logprobs prompt scoring
  // Speculative decoding: -1 = the engine's default, 0 = off, 1 = on. Only an engine
  // started with a draft length uses it, and requests it cannot speculate exactly in v1 (penalties,
  // logit_bias, constraints, logprobs, images; truncated sampling unless the engine allows it) decode plainly
  // whatever this says.
  int speculative = -1;
};

// Constrained decoding requested by the client (OpenAI response_format and forced tool calls).
// The server validates the shape and passes it through as data; the engine's grammar sampler
// interprets it. An engine without constrained decoding may ignore it (MockEngine does).
struct ConstraintSpec {
  enum class Kind {
    kNone,
    kJsonObject,  // response_format {"type": "json_object"}: any JSON object
    kJsonSchema,  // response_format {"type": "json_schema"}: json_schema below
    kToolCall,    // tool_choice "required" (tool_name empty: any declared tool) or a named function
  };
  Kind kind = Kind::kNone;
  std::string json_schema;  // kJsonSchema: the schema object, as compact JSON text
  std::string schema_name;  // kJsonSchema: json_schema.name
  bool strict = false;      // kJsonSchema: json_schema.strict
  std::string tool_name;    // kToolCall: the forced function, or "" for any
  // kToolCall: the request's declared tools (name and parameters JSON schema text, "" = none), so the
  // engine can constrain the arguments to the chosen tool's schema.
  struct Tool {
    std::string name;
    std::string parameters_json;
  };
  std::vector<Tool> tools;
  bool parallel_tool_calls = false;  // kToolCall: more calls may follow the first (the server sets it for "required" only)
  // A <|content_thinking|> segment may come first. The scheduler clears it for a hard-off request, so the
  // grammar offers only <|content_text|> at the first header.
  bool allow_thinking = true;
  ReplyStart start = ReplyStart::kFormat;  // the scheduler copies ReasoningSpec::start here
};
// A cache key of everything a compiled constraint depends on (allow_thinking included: hard-off and
// thinking requests never share a compiled constraint).
std::string constraint_key(const ConstraintSpec& spec);

// The resolved reasoning controls of one chat request. The server resolves every client field into this; the
// engine only reads it.
// The prompt is already rendered with the effort, so the engine does not use `effort` to sample.
struct ReasoningSpec {
  enum class Mode {
    kOn,       // thinking allowed (the default)
    kOff,      // a soft off: rendered as effort 0, nothing banned
    kHardOff,  // ban <|content_thinking|> (200008) on every sample, plus the first-header guard
  };
  Mode mode = Mode::kOn;
  double effort = 0.9;    // the resolved effort number, for logs and metrics
  // Thinking-body tokens before a forced close. 0 = no budget. The server has
  // already clamped it to fit max_tokens and the context.
  int budget_tokens = 0;
  bool include = true;    // reasoning text goes to the client (the server's concern)
  // The prompt ends in a chat generation prompt. The engine then tracks the reply's segments (usage
  // reasoning_tokens) and also stops on <|endoftext|> (199999) unless ignore_eos.
  bool chat = false;
  // The declared tool names, each as the token ids the chat template renders. After a forced close (or at
  // the start of a hard-off reply) the header guard also allows these names, so a tool call still works.
  // Only needed with kHardOff or a budget.
  std::vector<std::vector<TokenId>> tool_names;
  // Where the rendered prompt leaves the reply (kInlineThink formats; a segment reply has one start).
  ReplyStart start = ReplyStart::kFormat;
};
const char* reasoning_mode_name(ReasoningSpec::Mode mode);  // "on", "off", "hard-off"

struct Event;

struct Request {
  // Prompt token ids, fully rendered (chat template applied). Image placeholder runs in the
  // prompt are matched to `images` in order.
  std::vector<TokenId> prompt;
  std::vector<vision::Image> images;
  SamplingParams sampling;
  ConstraintSpec constraint;
  // Chat requests only. The default (on, no budget) is today's behaviour. Engines honour kHardOff
  // and budget_tokens, or reject the request at submit() with kInvalidArgument (never ignore them).
  ReasoningSpec reasoning;
  // The first stable_prefix ids of the prompt come out the same in the conversation's next prompt (text/chat_format.h).
  // 0: not known, the whole prompt. Only a runner that can truncate uses it.
  int stable_prefix = 0;
  // Per-request context cap (prompt + generated). 0 = the engine's default cap.
  int max_context = 0;
  // Prefix-cache scope: idle sequences are only reused by requests of the same tenant.
  // Empty: no tenant; such requests neither leave nor reuse a cached prefix unless the engine runs
  // single-tenant. The server takes it from a gateway header or the OpenAI `user` field.
  std::string tenant;
  // Optional caller label for logs and metrics (e.g. the HTTP request id).
  std::string tag;
  // If set, events are delivered here instead of the handle's queue (see contract item 5).
  std::function<void(const Event&)> on_event;
};

enum class FinishReason {
  kStop,          // end-of-turn token or a stop id
  kLength,        // max_tokens reached
  kContextLimit,  // max_context reached
  kCancelled,     // cancel() or shutdown()
};
const char* finish_reason_name(FinishReason reason);

struct TokenLogprob {
  TokenId id = 0;
  float logprob = 0.0f;
};

struct Usage {
  int prompt_tokens = 0;
  int cached_prompt_tokens = 0;  // served from the prefix cache
  int completion_tokens = 0;
  double queue_ms = 0;           // submit -> scheduled
  double time_to_first_token_ms = 0;  // submit -> first kToken event (0 if none)
  double total_ms = 0;           // submit -> finished
  double decode_tokens_per_s = 0;     // completion tokens after the first / decode time
  int spec_rounds = 0;           // speculative rounds (draft + verify) this request took
  int spec_accepted = 0;         // drafted tokens the target accepted in them
  // Thinking-body tokens (the budget unit, summed over segments, the closing <|end_message|> not
  // counted) and whether a budget forced the close. Filled for chat requests (ReasoningSpec::chat).
  int reasoning_tokens = 0;
  bool reasoning_budget_hit = false;
};

struct PromptTokenLogprob {
  float logprob = 0.0f;                 // log-probability of prompt[t] given prompt[0..t-1]
  std::vector<TokenLogprob> top_logprobs;  // top-K alternatives at position t-1, best first
};

struct Event {
  enum class Type { kToken, kFinished, kError };
  Type type = Type::kToken;
  RequestId request = 0;

  // kToken
  TokenId token = 0;
  float logprob = 0.0f;                 // when sampling.logprobs
  std::vector<TokenLogprob> top_logprobs;  // sampling.top_logprobs entries, best first

  // kFinished
  FinishReason finish_reason = FinishReason::kStop;
  TokenId stop_token = -1;  // the stop id that ended generation (kStop), else -1
  Usage usage;
  std::vector<PromptTokenLogprob> prompt_logprobs;  // length prompt.size()-1 when echo_prompt_logprobs

  // kError
  Status error;

  bool terminal() const { return type != Type::kToken; }
};

// Thread-safe FIFO of events for one request. Producers push; one consumer pops.
class EventQueue {
 public:
  void push(Event event);
  // Waits up to timeout_ms (< 0: forever). Returns false on timeout.
  bool pop(Event* out, int64_t timeout_ms = -1);
  bool try_pop(Event* out);
  size_t size() const;
  // True once the terminal event has been popped.
  bool drained() const;

 private:
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<Event> events_;
  bool terminal_popped_ = false;
};

struct RequestHandle {
  RequestId id = 0;
  // Non-null when the request was submitted without on_event.
  std::shared_ptr<EventQueue> events;
};

struct EngineStats {
  int active_requests = 0;   // running (prefill or decode)
  int queued_requests = 0;   // accepted, waiting for a slot
  uint64_t total_requests = 0;
  uint64_t total_prompt_tokens = 0;
  uint64_t total_generated_tokens = 0;
  uint64_t total_cached_prompt_tokens = 0;
  double decode_tokens_per_s = 0;   // aggregate over the last few seconds
  double prefill_tokens_per_s = 0;  // aggregate over the last few seconds
  double mean_time_to_first_token_ms = 0;  // over finished requests
  int kv_blocks_used = 0;
  int kv_blocks_total = 0;
  int prefix_cache_sequences = 0;     // idle sequences kept for prompt continuation
  uint64_t prefix_cache_truncations = 0;  // hits that dropped the end of an idle sequence
  uint64_t prefix_cache_evictions = 0;  // idle sequences removed to make room
  uint64_t spec_rounds = 0;      // speculative rounds (one per row per draft + verify step)
  uint64_t spec_drafted = 0;     // drafted tokens offered to the target
  uint64_t spec_accepted = 0;    // of which accepted
  // Reasoning controls.
  uint64_t reasoning_forced_closes = 0;       // budgets that forced a close
  uint64_t reasoning_tokens = 0;              // thinking-body tokens of finished chat requests
  uint64_t spec_rounds_skipped_reasoning = 0; // speculative rounds declined for a guard, a force or a budget
};

struct ModelInfo {
  std::string id;          // served model name, e.g. "inkling2-mini"
  int max_context = 0;     // largest allowed per-request context
  int vocab_size = 0;      // model embedding rows
  TokenId end_of_turn = -1;
  bool supports_images = false;
  // Reply framing ids. The reasoning controls need them; -1 = unknown, and then hard off
  // and budgets are rejected. They must equal the ids in `reply`.
  TokenId message_model = -1;     // <|message_model|>
  TokenId content_text = -1;      // <|content_text|>
  TokenId content_thinking = -1;  // <|content_thinking|>
  TokenId end_message = -1;       // <|end_message|>
  ReplyFormat reply = inkling_reply_format();  // how replies are framed
};

class Engine {
 public:
  virtual ~Engine() = default;

  virtual const ModelInfo& model_info() const = 0;

  // Thread-safe. Errors: kInvalidArgument (bad sampling params, empty prompt, prompt longer than
  // the context cap), kResourceExhausted (queue full), kUnavailable (shutting down).
  virtual Result<RequestHandle> submit(Request request) = 0;

  // Thread-safe and idempotent; unknown or finished ids are ignored. The request then ends with
  // kFinished / kCancelled promptly (within one decode step or speculative round).
  virtual void cancel(RequestId id) = 0;
  void cancel(const RequestHandle& handle) { cancel(handle.id); }

  virtual EngineStats stats() const = 0;

  // Stops accepting requests, cancels the running ones (each still gets its terminal event) and
  // joins engine threads. Idempotent; called by the destructor.
  virtual void shutdown() = 0;
};

// Checks SamplingParams ranges (shared by all engines). Returns kInvalidArgument with a message
// naming the field.
Status validate_sampling(const SamplingParams& params);

}  // namespace engine
}  // namespace ts
