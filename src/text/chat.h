// Chat formatting and response parsing for Inkling 2 Mini.
// Covers prompt rendering, the response format and streaming.
//
// Streaming is the primary path. The server feeds generated token ids to a ResponseParser as
// they arrive and forwards the returned deltas as SSE chunks; the non-streaming response is the
// same deltas accumulated (ResponseParser::result()).
//
//   engine token event -> ResponseParser::feed(id) -> ChatDeltas (content / reasoning / tool call)
//                      -> StopStringMatcher (content only) -> SSE "delta" objects
//
// JSON values (tool parameters, tool-call arguments) are carried as JSON text; the server's JSON
// module parses and validates them.
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/span.h"
#include "core/status.h"
#include "engine/reply_start.h"
#include "text/tokenizer.h"

namespace ts {
namespace text {

// Control token ids of Inkling 2 Mini.
namespace token {
constexpr TokenId kEndOfText = 199999;  // pad; treated as an end of turn by the parser
constexpr TokenId kMessageUser = 200000;
constexpr TokenId kMessageModel = 200001;
constexpr TokenId kMessageSystem = 200002;
constexpr TokenId kMessageTool = 200003;
constexpr TokenId kContentText = 200004;
constexpr TokenId kContentImage = 200005;
constexpr TokenId kEndSampling = 200006;  // EOS: ends an assistant turn
constexpr TokenId kContentThinking = 200008;
constexpr TokenId kEndMessage = 200010;
constexpr TokenId kContentToolError = 200022;
constexpr TokenId kContentXml = 200024;
constexpr TokenId kInvokeToolJson = 200049;
constexpr TokenId kImagePlaceholder = 200054;
constexpr TokenId kInvokeToolText = 200057;
}  // namespace token

enum class Role { kSystem, kUser, kAssistant, kTool };

struct ContentPart {
  enum class Type { kText, kImage };
  Type type = Type::kText;
  std::string text;      // for kText
  int image_index = -1;  // for kImage: index into the request's image list, in order of appearance
};

struct ToolCall {
  std::string id;              // OpenAI tool_call id (not rendered; used for tool-name lookup)
  std::string name;            // function name
  std::string arguments_json;  // a JSON object, as text
  // The client sent an object, not a string. A template that prints strings as they are and writes objects itself
  // (Qwen3) needs to know; Inkling writes both the same way.
  bool arguments_object = false;
};

struct Message {
  Role role = Role::kUser;
  // Content: either a plain string (content_is_parts == false) or a list of parts.
  // has_content == false means content was missing/null (renders nothing).
  bool has_content = true;
  bool content_is_parts = false;
  std::string content;
  std::vector<ContentPart> parts;
  std::string name;               // optional header name
  std::string reasoning_content;  // assistant only
  std::vector<ToolCall> tool_calls;  // assistant only
  std::string tool_call_id;       // tool only
};

struct ToolDef {
  std::string type = "function";
  std::string name;
  std::string description;
  std::string parameters_json;  // JSON schema object, as text
};

struct RenderOptions {
  // There is deliberately no add_generation_prompt: the template never appends an open
  // assistant header, and the model generates <|message_model|> itself.
  //
  // Thinking effort. Either a named level: "none", "minimal", "low",
  // "medium", "high", "xhigh", "max" (trimmed, case-sensitive; "" = not given = 0.9), or, when
  // reasoning_effort_number is set, a number in [0, 0.99] (NaN and out-of-range are errors).
  std::string reasoning_effort;
  std::optional<double> reasoning_effort_number;
  // False for an off request. Formats with a thinking switch read it; Inkling renders the effort only.
  bool thinking = true;
  // Thinking of earlier turns in the prompt: unset = as the model's template does, true = all of it, false = none.
  // Formats whose template decides read it (Qwen3); for Inkling the server drops the fields when it is false.
  std::optional<bool> preserve_thinking;
  // LM image tokens per image, in order of appearance: ceil(H/40) * ceil(W/40) (see
  // image_token_count). The template emits one placeholder (id 200054) per image part; render()
  // expands the k-th one to image_token_counts[k] copies. The count must
  // equal the number of image parts.
  std::vector<int> image_token_counts;
};

// ceil(height/40) * ceil(width/40): placeholder tokens for one image.
int image_token_count(uint32_t width, uint32_t height);

// Renders the prompt as text with special tokens written literally. Fails with
// kInvalidArgument on inputs the template rejects (unknown role, image in an assistant message...).
Result<std::string> render(const std::vector<Message>& messages, const std::vector<ToolDef>& tools,
                           const RenderOptions& options);

// Renders and tokenizes in one step, encoding control tokens as specials and all message content
// (user, tool, system, assistant text) with special-token matching OFF. Prefer this over
// encode(render(...)) for anything that contains untrusted text: with matching on, a literal
// "<|end_message|>" in user text becomes a control token, and a literal "<|unused_200054|>"
// becomes an image slot that can steal an image.
Result<std::vector<TokenId>> render_tokens(const std::vector<Message>& messages, const std::vector<ToolDef>& tools,
                                           const RenderOptions& options, const Tokenizer& tokenizer);

// One incremental piece of the parsed response.
struct ChatDelta {
  enum class Kind {
    kContent,        // text: append to message.content
    kReasoning,      // text: append to message.reasoning_content
    kToolCallBegin,  // tool_index, tool_id (generated), tool_name: a new tool call starts
    kToolCallArgs,   // tool_index, text: a fragment of the arguments JSON object
    kToolCallEnd,    // tool_index: the call's arguments are complete
  };
  Kind kind = Kind::kContent;
  std::string text;
  int tool_index = -1;
  std::string tool_id;
  std::string tool_name;
  // kToolCallEnd only: the call was cut off (length limit, cancel) or its body was not valid JSON
  // {name, args}. Such a call is not in ParsedResponse::tool_calls.
  bool incomplete = false;
};

struct ParsedResponse {
  std::string content;
  std::string reasoning_content;
  std::vector<ToolCall> tool_calls;
  // Set if a tool call body was not valid JSON {name, args}; the raw body is then kept in content.
  std::vector<std::string> warnings;
  // The output did not follow the segment grammar (text outside a segment, a control token where
  // none is allowed, a cut-off or invalid tool call). The text is kept; see warnings.
  bool malformed = false;
};

struct ParseOptions {
  // Emit reasoning as kReasoning deltas (false: drop it).
  bool include_reasoning = true;
  // Prefix for generated tool-call ids ("call_" + random suffix).
  std::string tool_id_prefix = "call_";
  uint64_t tool_id_seed = 0;
  // Where the prompt leaves the reply (RenderedPrompt::start); formats with one start ignore it.
  engine::ReplyStart start = engine::ReplyStart::kFormat;
};

// Parses one reply, token by token. A chat format makes it (text/chat_format.h).
class ReplyParser {
 public:
  virtual ~ReplyParser() = default;
  // Feed one generated token; returns the deltas it completes (often zero or one).
  virtual std::vector<ChatDelta> feed(TokenId id) = 0;
  // End of generation: flushes held text and closes an open tool call.
  virtual std::vector<ChatDelta> finish() = 0;
  // Everything parsed so far (deltas accumulated).
  virtual const ParsedResponse& result() const = 0;
};

// Inkling 2's streaming parser for generated tokens. Starts in the assistant role at the
// first generated token. Special tokens switch segments; text is decoded with UTF-8 hold-back, so
// every delta's text is complete UTF-8.
//
// Tool calls: once a body starts as {"name":"<name>","args":{ (JSON whitespace allowed), the
// parser sends kToolCallBegin and then the args object's text as kToolCallArgs fragments as they
// arrive. The call is final only at its <|end_message|> (or EOS): kToolCallEnd then has
// incomplete == false if the whole body parsed as {name, args}, and the call is added to
// result().tool_calls with the streamed args text as arguments_json. A body in another shape
// (other key order), or whose prefix is still incomplete after 1 KiB, is sent as Begin/Args/End
// at its close. A body that never parses is kept
// as content (or, if Begin was already sent, ends with incomplete == true). A body cut off by
// finish() ends with incomplete == true and is never a parsed call; if Begin was not sent yet,
// it sends no delta at all (only result().malformed and a warning record it).
//
// Ids 200006 (EOS) and 199999 (pad, a safety net) end the turn; later ids are ignored. Text
// outside a segment and control ids where the grammar has none are kept as text and set
// result().malformed.
class ResponseParser final : public ReplyParser {
 public:
  ResponseParser(const Tokenizer& tokenizer, const ParseOptions& options = ParseOptions());

  std::vector<ChatDelta> feed(TokenId id) override;
  std::vector<ChatDelta> finish() override;
  const ParsedResponse& result() const override { return result_; }

 private:
  struct State;
  const Tokenizer& tokenizer_;
  ParseOptions options_;
  ParsedResponse result_;
  std::shared_ptr<State> state_;
};

// Non-streaming convenience: parse a whole completion.
Result<ParsedResponse> parse_response(const Tokenizer& tokenizer, Span<const TokenId> ids,
                                      const ParseOptions& options = ParseOptions());

// Stop strings (OpenAI "stop") work on text, after detokenization, so they live here and not in
// the engine (which only knows stop token ids). The matcher holds back the longest suffix of the
// text seen so far that could still be the start of a stop string, so a streamed client never
// sees part of a stop string.
//
//   StopStringMatcher m({"\n\nUser:"});
//   auto r = m.push(delta_text);  // r.text: safe to send; r.stopped: cancel the request
//   at end without a stop: send(m.flush());
class StopStringMatcher {
 public:
  explicit StopStringMatcher(std::vector<std::string> stops);

  struct Output {
    std::string text;       // text that can be emitted now
    bool stopped = false;   // a stop string was found; text ends right before it
    int stop_index = -1;    // which stop string
  };
  Output push(std::string_view text);
  std::string flush();

 private:
  std::vector<std::string> stops_;
  std::string held_;
  bool stopped_ = false;
};

}  // namespace text
}  // namespace ts
