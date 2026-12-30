// ReplyFormat: how a model frames its replies, as a value. The
// scheduler, the ReasoningTracker, the server and the constraint options read it from ModelInfo::reply. Header-only.
#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace ts {
namespace engine {

using TokenId = int32_t;

// The Inkling 2 reply framing ids. text::token and constrain::ControlIds have the same values: static
// checks in server/api_server.cpp and constrain/matcher.cpp.
namespace reply_ids {
constexpr TokenId kFirstControl = 199998;  // ids in [kFirstControl, kControlEnd) are control ids
constexpr TokenId kControlEnd = 200058;
constexpr TokenId kEndOfText = 199999;     // <|endoftext|>: an end of turn for the parser
constexpr TokenId kMessageModel = 200001;
constexpr TokenId kContentText = 200004;
constexpr TokenId kEndSampling = 200006;   // EOS
constexpr TokenId kContentThinking = 200008;
constexpr TokenId kEndMessage = 200010;
constexpr TokenId kContentToolError = 200022;
constexpr TokenId kInvokeToolJson = 200049;
constexpr TokenId kInvokeToolText = 200057;
}  // namespace reply_ids

// An id of -1 and an empty list mean: this format has none.
struct ReplyFormat {
  enum class Kind {
    kSegments,     // header, content-type id, body, end-of-message id (Inkling 2)
    kInlineThink,  // <think> text </think>, then the answer with tool calls between two ids (Qwen3). Only the first
                   // <think> of a reply opens thinking; where the reply starts is per prompt (reply_start.h).
  };
  Kind kind = Kind::kSegments;

  // Both kinds.
  std::vector<TokenId> end_of_turn;      // ids that end the turn; the first is ModelInfo::end_of_turn
  bool stop_on_all_ends = false;         // text completions stop on every end_of_turn id too (else chat only)
  TokenId think_open = -1;               // opens thinking; what a thinking ban bans
  TokenId think_close = -1;              // ends a thinking body
  std::vector<TokenId> forced_close;         // the samples a budget forces, in order
  std::vector<TokenId> budget_close_prefix;  // optional graceful wrap-up tokens prepended before forced_close on budget hit
  int framing_tokens = 0;                    // tokens a budgeted reply spends to open and close its thinking

  // kSegments.
  TokenId first_control = -1;            // ids in [first_control, control_end) are control ids
  TokenId control_end = -1;
  TokenId message_model = -1;            // starts a header
  TokenId content_text = -1;             // opens a text body
  TokenId invoke_tool_json = -1;         // opens a tool call body
  std::vector<TokenId> content_types;    // every id that opens a body, think_open included

  // kInlineThink.
  TokenId tool_open = -1;                // <tool_call> or [TOOL_CALLS]
  TokenId tool_args = -1;                // [ARGS] (Tekken v15: tool_open name tool_args json, no tool_close)
  TokenId tool_close = -1;               // </tool_call> (-1 when tool calls end at end_of_turn or next tool_open)

  bool is_control(TokenId id) const { return id >= first_control && id < control_end; }
  bool is_content_type(TokenId id) const { return has(content_types, id); }
  bool is_end_of_turn(TokenId id) const { return has(end_of_turn, id); }
  // The largest id the format names (the vocabulary must be larger).
  TokenId max_id() const {
    TokenId m = std::max(
        {think_open, think_close, message_model, content_text, invoke_tool_json, tool_open, tool_args, tool_close});
    for (const std::vector<TokenId>* v : {&end_of_turn, &forced_close, &budget_close_prefix, &content_types})
      for (TokenId id : *v) m = std::max(m, id);
    return m;
  }

 private:
  static bool has(const std::vector<TokenId>& v, TokenId id) { return std::find(v.begin(), v.end(), id) != v.end(); }
};

inline ReplyFormat inkling_reply_format() {
  ReplyFormat f;
  f.kind = ReplyFormat::Kind::kSegments;
  f.end_of_turn = {reply_ids::kEndSampling, reply_ids::kEndOfText};
  f.think_open = reply_ids::kContentThinking;
  f.think_close = reply_ids::kEndMessage;
  f.forced_close = {reply_ids::kEndMessage, reply_ids::kMessageModel};
  f.framing_tokens = 5;  // 2 to open the thinking segment, 3 to close it
  f.first_control = reply_ids::kFirstControl;
  f.control_end = reply_ids::kControlEnd;
  f.message_model = reply_ids::kMessageModel;
  f.content_text = reply_ids::kContentText;
  f.invoke_tool_json = reply_ids::kInvokeToolJson;
  f.content_types = {reply_ids::kContentThinking, reply_ids::kContentText, reply_ids::kContentToolError,
                     reply_ids::kInvokeToolText, reply_ids::kInvokeToolJson};
  return f;
}

// Qwen3. A forced close is the plain end of thinking, LF </think> LF LF.
// Its LF is a thinking-body token and counts in the budget; the 3 framing tokens are <think>, </think>, LF LF.
inline ReplyFormat qwen3_reply_format() {
  ReplyFormat f;
  f.kind = ReplyFormat::Kind::kInlineThink;
  f.end_of_turn = {151645, 151643};
  f.stop_on_all_ends = true;
  f.think_open = 151667;
  f.think_close = 151668;
  f.forced_close = {198, 151668, 271};
  f.framing_tokens = 3;
  f.tool_open = 151657;
  f.tool_close = 151658;
  return f;
}

// Qwen4. Same inline-think framing as Qwen3, with 248k-vocab control token ids.
inline ReplyFormat qwen4_reply_format() {
  ReplyFormat f;
  f.kind = ReplyFormat::Kind::kInlineThink;
  f.end_of_turn = {248046, 248044};
  f.stop_on_all_ends = true;
  f.think_open = 248068;
  f.think_close = 248069;
  f.forced_close = {198, 248069, 271};
  f.framing_tokens = 3;
  f.tool_open = 248058;
  f.tool_close = 248059;
  return f;
}

// Gemma 4: <|channel>thought\n...<channel|> followed by the answer, ending on <turn|> (106) or <eos> (1).
inline ReplyFormat gemma4_reply_format() {
  ReplyFormat f;
  f.kind = ReplyFormat::Kind::kInlineThink;
  f.end_of_turn = {106, 1, 50};
  f.stop_on_all_ends = true;
  f.think_open = 100;
  f.think_close = 101;
  f.forced_close = {101};
  f.framing_tokens = 3;
  f.tool_open = 48;
  f.tool_close = 49;
  return f;
}

// NemoChonk (Tekken v15): [THINK]...[/THINK] followed by text or [TOOL_CALLS]name[ARGS]json, ending on </s> (2).
inline ReplyFormat nemochonk_reply_format() {
  ReplyFormat f;
  f.kind = ReplyFormat::Kind::kInlineThink;
  f.end_of_turn = {2};
  f.stop_on_all_ends = true;
  f.think_open = 34;
  f.think_close = 35;
  f.forced_close = {35};
  f.framing_tokens = 2;
  f.tool_open = 9;
  f.tool_args = 32;
  f.tool_close = -1;
  return f;
}

}  // namespace engine
}  // namespace ts
