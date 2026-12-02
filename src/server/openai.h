// OpenAI API request mapping (public API reference: chat completions and legacy completions).
// Turns a parsed JSON body into engine / chat inputs, or into an OpenAI-style error with the
// right HTTP status. Unknown fields are ignored; a JSON null counts as "not given"; fields with
// the wrong type or out-of-range values are errors that name the field ("param").
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "core/env.h"
#include "core/status.h"
#include "engine/engine.h"
#include "engine/model_profile.h"
#include "server/json.h"
#include "text/chat.h"
#include "text/effort_rules.h"

namespace ts {
namespace server {

struct ApiError {
  int http_status = 400;
  std::string type = "invalid_request_error";  // or "authentication_error", "server_error", ...
  std::string message;
  std::string param;  // e.g. "messages[1].content[0].image_url"; empty: null
  std::string code;   // e.g. "invalid_api_key", "model_not_found"; empty: null
};

ApiError bad_request(std::string message, std::string param = std::string(), std::string code = std::string());
// {"error": {"message", "type", "param", "code"}}
json::Value error_json(const ApiError& error);

struct MappingLimits {
  size_t max_messages = 4096;
  size_t max_tools = 256;
  size_t max_stop = 16;
  size_t max_stop_bytes = 512;
  size_t max_images = 16;
  int vocab_size = 0;  // logit_bias / prompt token ids must be below this (0: unchecked)
};

// The OpenAI sampling fields shared by both endpoints.
struct SamplingFields {
  engine::SamplingParams params;
  bool max_tokens_given = false;
  // Which of the model's sampling defaults the request replaces (SamplingDefaults).
  bool temperature_given = false, top_p_given = false, top_k_given = false, min_p_given = false;
  bool presence_given = false, frequency_given = false, repetition_given = false;
  std::vector<std::string> stop;
};

// A model's own sampling defaults (its card) for what a request leaves out. Without them the API's
// defaults hold (temperature 1, nothing else).
struct SamplingDefaults {
  bool set = false;
  engine::SamplingParams thinking;  // also for text completions
  engine::SamplingParams plain;     // thinking off
};
void apply_sampling_defaults(const SamplingFields& fields, const engine::SamplingParams& defaults,
                             engine::SamplingParams* params);

struct ImageRef {
  std::string url;    // data:, http:// or https://
  std::string param;  // where it was in the request, for errors
  bool is_video = false;
  double fps = 1.0;
  int max_frames = 16;
};

// Server settings for the reasoning fields.
struct ReasoningConfig {
  bool default_on = true;               // --default-reasoning=on|off: the mode when no field votes
  std::string default_effort = "high";  // --default-reasoning-effort: a level name or a number in [0, 0.99]
  int default_budget = 0;               // --default-reasoning-budget: 0 = no budget
  int max_budget = 0;                   // --max-reasoning-budget: 0 = unset
  int answer_reserve = 1024;            // --reasoning-answer-reserve
  bool none_is_off = false;             // the string "none" or the number 0 is an off vote (profile, --reasoning-none=off, true-zero)
  bool hard_off = false;                // off bans thinking, also the server default (model profile, --reasoning-off=true-zero)
  bool strict = false;                  // --reasoning-conflicts=strict: conflicting fields are a 400
  // The chat format's effort values. Null: Inkling's (the server fills it from its chat format).
  const text::EffortRules* effort_rules = nullptr;
  const text::EffortRules& efforts() const { return effort_rules ? *effort_rules : text::inkling_effort_rules(); }
};

// Reads the eight reasoning flags into *out (unset flags keep its values). What off and "none" mean comes from the
// model profile unless a flag overrides it. Errors name the flag.
Status reasoning_config_from_flags(const Config& cfg, const engine::ModelProfile& profile, ReasoningConfig* out);

// Logs what off and "none" mean, and warns when true zero is forced on a model that does not support it.
void log_reasoning_policy(const ReasoningConfig& config, const engine::ModelProfile& profile);

// The reasoning controls of one chat request, resolved from its reasoning fields in order of precedence. The
// budget is not clamped yet: that needs the prompt length (plan_reasoning_budget).
struct ReasoningResolution {
  engine::ReasoningSpec spec;
  std::string mode_from = "default";  // the field that decided the mode, or "default"
  std::string budget_param;           // the field the budget came from; "" = server default or none
  std::vector<std::string> lost;      // fields that lost, in table order
  std::vector<std::string> warnings;  // ignored fields (for example an unknown thinking.type)
  bool any_field = false;             // the request sent at least one reasoning field
  bool preserve_thinking = true;      // chat_template_kwargs.preserve_thinking
  bool preserve_thinking_given = false;
};

struct ChatRequest {
  std::string model;
  std::vector<text::Message> messages;
  std::vector<text::ToolDef> tools;
  bool tools_disabled = false;  // tool_choice "none": tools are not shown to the model
  std::vector<ImageRef> images;  // in order of appearance (matches ContentPart::image_index)
  text::RenderOptions render;  // the effort is the resolved one (off renders as "none")
  SamplingFields sampling;
  engine::ConstraintSpec constraint;
  ReasoningResolution reasoning;
  bool stream = false;
  bool include_usage = false;
  std::string user;
};

struct CompletionRequest {
  std::string model;
  bool prompt_is_tokens = false;
  std::string prompt_text;
  std::vector<engine::TokenId> prompt_tokens;
  SamplingFields sampling;
  bool echo = false;
  int logprobs = -1;  // -1: none; 0..5: legacy logprobs (top alternatives count)
  bool stream = false;
  bool include_usage = false;
  std::string user;
};

// Both return false and fill *error on invalid input.
bool parse_chat_request(const json::Value& body, const MappingLimits& limits, ChatRequest* out, ApiError* error);
bool parse_chat_request(const json::Value& body, const MappingLimits& limits, const ReasoningConfig& reasoning,
                        ChatRequest* out, ApiError* error);
bool parse_completion_request(const json::Value& body, const MappingLimits& limits, CompletionRequest* out,
                              ApiError* error);

// The reasoning budget against the output limit and the context.
struct BudgetPlan {
  int budget = 0;         // the effective budget B' (0: none)
  int max_tokens = 0;     // the engine's max_tokens
  bool clamped = false;   // B' < the resolved budget
  bool ban_only = false;  // B' < 1 with a true zero off: ban and guard (soft off: B' = 1)
};
// Tokens a budgeted Inkling reply spends on framing: 2 to open the thinking segment, 3 to close it
// (engine::ReplyFormat::framing_tokens).
constexpr int kReasoningFramingTokens = 5;
// client_max: max_completion_tokens / max_tokens from the request (0: not given). room: context
// cap - prompt length (0: no cap). default_max: the limit the server uses with no client limit
// and no budget. Returns false with a 400 only in strict mode, for a budget from a request field
// that is >= client_max - framing_tokens.
bool plan_reasoning_budget(const ReasoningResolution& r, const ReasoningConfig& config, int client_max, int room,
                           int default_max, BudgetPlan* out, ApiError* error,
                           int framing_tokens = kReasoningFramingTokens);

// The one info line per chat request, for example
// "reasoning mode=off effort=0 budget=0 include=1 from=chat_template_kwargs.enable_thinking lost=reasoning_effort".
std::string reasoning_log_line(const ReasoningResolution& r, const BudgetPlan& plan);

// True if a body sends any reasoning field (for the once-per-process log on /v1/completions).
bool has_reasoning_fields(const json::Value& body);

// OpenAI tool/function names: 1..64 of [A-Za-z0-9_-].
bool valid_function_name(const std::string& name);

}  // namespace server
}  // namespace ts
