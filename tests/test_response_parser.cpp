// Streaming response parser and stop strings.
#include <cstdio>
#include <random>

#include "core/test.h"
#include "engine/reasoning_tracker.h"
#include "text/utf8.h"
#include "text_test_util.h"

using namespace ts::text;
using namespace ts::text::testing;

namespace {

const ByteTokenizer& bytes_tok() {
  static ByteTokenizer t;
  return t;
}

struct Run {
  ParsedResponse result;
  std::vector<ChatDelta> deltas;
  // Concatenations of the streamed deltas.
  std::string content, reasoning;
  std::vector<std::string> args;  // by tool index
  std::vector<std::string> names;
  std::vector<bool> ended, incomplete;
};

Run run_ids(const Tokenizer& tok, const std::vector<TokenId>& ids, bool finish = true,
            const ParseOptions& opt = ParseOptions()) {
  ResponseParser p(tok, opt);
  Run r;
  auto take = [&](std::vector<ChatDelta> ds) {
    for (auto& d : ds) {
      CHECK(is_valid_utf8(d.text));
      switch (d.kind) {
        case ChatDelta::Kind::kContent: r.content += d.text; break;
        case ChatDelta::Kind::kReasoning: r.reasoning += d.text; break;
        case ChatDelta::Kind::kToolCallBegin:
          CHECK_EQ(d.tool_index, static_cast<int>(r.args.size()));
          r.args.emplace_back();
          r.names.push_back(d.tool_name);
          r.ended.push_back(false);
          r.incomplete.push_back(false);
          CHECK_EQ(d.tool_id.size(), opt.tool_id_prefix.size() + 24);
          break;
        case ChatDelta::Kind::kToolCallArgs:
          REQUIRE(d.tool_index >= 0 && d.tool_index < static_cast<int>(r.args.size()));
          CHECK(!r.ended[d.tool_index]);
          r.args[d.tool_index] += d.text;
          break;
        case ChatDelta::Kind::kToolCallEnd:
          REQUIRE(d.tool_index >= 0 && d.tool_index < static_cast<int>(r.args.size()));
          r.ended[d.tool_index] = true;
          r.incomplete[d.tool_index] = d.incomplete;
          break;
      }
      r.deltas.push_back(d);
    }
  };
  for (TokenId id : ids) take(p.feed(id));
  if (finish) take(p.finish());
  r.result = p.result();
  return r;
}

Run run_text(const std::string& generated, bool finish = true, const ParseOptions& opt = ParseOptions()) {
  return run_ids(bytes_tok(), bytes_tok().encode(generated), finish, opt);
}

}  // namespace

// The measured cases of the streaming parser.
TEST(parser_spec_cases) {
  Run r = run_text("<|message_model|><|content_text|>A<|end_message|><|message_model|><|content_text|>B<|end_message|>");
  CHECK_EQ(r.result.content, "AB");
  CHECK(!r.result.malformed);
  r = run_text("<|message_model|>NAME<|content_text|> sp <|end_message|>");
  CHECK_EQ(r.result.content, " sp ");
  r = run_text("<|message_model|><|content_text|>partial");
  CHECK_EQ(r.result.content, "partial");
  CHECK(!r.result.malformed);
  // The full turn: thinking, text, tool call, EOS.
  r = run_text(
      "<|message_model|><|content_thinking|>think<|end_message|><|message_model|><|content_text|>Answer A<|end_message|>"
      "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}"
      "<|end_message|><|content_model_end_sampling|>");
  CHECK_EQ(r.result.reasoning_content, "think");
  CHECK_EQ(r.result.content, "Answer A");
  REQUIRE(r.result.tool_calls.size() == 1);
  CHECK_EQ(r.result.tool_calls[0].name, "get_weather");
  CHECK_EQ(r.result.tool_calls[0].arguments_json, "{\"city\":\"Paris\"}");
  CHECK_EQ(r.result.tool_calls[0].id.substr(0, 5), "call_");
  CHECK(!r.result.malformed);
  // Streamed deltas equal the accumulated result.
  CHECK_EQ(r.content, r.result.content);
  CHECK_EQ(r.reasoning, r.result.reasoning_content);
  REQUIRE(r.args.size() == 1);
  CHECK_EQ(r.args[0], "{\"city\":\"Paris\"}");
  CHECK_EQ(r.names[0], "get_weather");
  CHECK(r.ended[0] && !r.incomplete[0]);
  // Content-type mapping: tool error and text tool call go to content.
  r = run_text("<|content_tool_error|>E<|end_message|><|content_invoke_tool_text|>T<|end_message|>");
  CHECK_EQ(r.result.content, "ET");
  // After EOS nothing more is parsed.
  r = run_text("<|message_model|><|content_text|>x<|end_message|><|content_model_end_sampling|>junk");
  CHECK_EQ(r.result.content, "x");
}

// Tool-call arguments stream as they arrive; the call is final at <|end_message|>.
TEST(parser_tool_call_streaming) {
  const std::string turn =
      "<|message_model|>f<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":{\"q\":\"}{\\\"\",\"n\":[1,{\"a\":2}]}}"
      "<|end_message|><|message_model|>g<|content_invoke_tool_json|> { \"name\" : \"g\" , \"args\" : {} } <|end_message|>"
      "<|content_model_end_sampling|>";
  const auto ids = bytes_tok().encode(turn);
  ResponseParser p(bytes_tok());
  std::string args0;
  bool begun_before_end = false;
  bool saw_end = false;
  for (TokenId id : ids) {
    for (const ChatDelta& d : p.feed(id)) {
      if (d.kind == ChatDelta::Kind::kToolCallArgs && d.tool_index == 0) {
        args0 += d.text;
        if (!saw_end) begun_before_end = true;
      }
      if (d.kind == ChatDelta::Kind::kToolCallEnd && d.tool_index == 0) saw_end = true;
    }
  }
  p.finish();
  CHECK(begun_before_end);
  CHECK_EQ(args0, "{\"q\":\"}{\\\"\",\"n\":[1,{\"a\":2}]}");
  const ParsedResponse& r = p.result();
  REQUIRE(r.tool_calls.size() == 2);
  CHECK_EQ(r.tool_calls[0].arguments_json, args0);
  CHECK_EQ(r.tool_calls[1].name, "g");
  CHECK_EQ(r.tool_calls[1].arguments_json, "{}");
  CHECK(r.tool_calls[0].id != r.tool_calls[1].id);
  CHECK(!r.malformed);
}

TEST(parser_tool_call_other_forms) {
  // Keys in another order: not streamed early, still a valid call at the close.
  Run r = run_text("<|content_invoke_tool_json|>{\"args\":{\"b\":1,\"a\":[2]},\"name\":\"f\"}<|end_message|>");
  REQUIRE(r.result.tool_calls.size() == 1);
  CHECK_EQ(r.result.tool_calls[0].name, "f");
  CHECK_EQ(r.result.tool_calls[0].arguments_json, "{\"b\":1,\"a\":[2]}");
  CHECK_EQ(r.args.size(), 1u);
  CHECK_EQ(r.args[0], "{\"b\":1,\"a\":[2]}");
  CHECK(!r.result.malformed);
  // Invalid JSON before the prefix completes: kept as content, flagged.
  r = run_text("<|content_invoke_tool_json|>not json<|end_message|>");
  CHECK(r.result.tool_calls.empty());
  CHECK_EQ(r.result.content, "not json");
  CHECK(r.result.malformed);
  CHECK(r.args.empty());
  // Invalid after streaming began: the call ends as incomplete and is not in the result.
  r = run_text("<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":{\"a\":1} trailing<|end_message|>");
  CHECK(r.result.tool_calls.empty());
  REQUIRE(r.ended.size() == 1);
  CHECK(r.ended[0] && r.incomplete[0]);
  CHECK(r.result.malformed);
  // Cut off (length limit): incomplete, never a parsed call.
  r = run_text("<|message_model|>f<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":{\"city\":\"Par", true);
  CHECK(r.result.tool_calls.empty());
  REQUIRE(r.ended.size() == 1);
  CHECK(r.incomplete[0]);
  CHECK_EQ(r.args[0], "{\"city\":\"Par");
  CHECK(r.result.malformed);
  // Cut off before the name is known: no deltas, but flagged.
  r = run_text("<|content_invoke_tool_json|>{\"na", true);
  CHECK(r.args.empty());
  CHECK(r.result.malformed);
  // A very long name: the early prefix scan gives up (bounded cost), but the call is still
  // parsed at its close and sent as Begin/Args/End.
  const std::string long_name(5000, 'n');
  r = run_text("<|content_invoke_tool_json|>{\"name\":\"" + long_name + "\",\"args\":{\"a\":1}}<|end_message|>");
  REQUIRE(r.result.tool_calls.size() == 1);
  CHECK_EQ(r.result.tool_calls[0].name, long_name);
  CHECK_EQ(r.result.tool_calls[0].arguments_json, "{\"a\":1}");
  REQUIRE(r.names.size() == 1);
  CHECK_EQ(r.names[0], long_name);
  CHECK(r.ended[0] && !r.incomplete[0]);
  CHECK(!r.result.malformed);
  // EOS closes an open body like <|end_message|> (close field -> DONE).
  r = run_text("<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":{}}<|content_model_end_sampling|>");
  CHECK_EQ(r.result.tool_calls.size(), 1u);
}

TEST(parser_malformed_and_options) {
  // Text outside a segment is kept in content and flagged.
  Run r = run_text("hello<|message_model|><|content_text|> world<|end_message|>");
  CHECK_EQ(r.result.content, "hello world");
  CHECK(r.result.malformed);
  // A control token inside a body is text (its literal), flagged.
  r = run_text("<|content_text|>a<|message_user|>b<|end_message|>");
  CHECK_EQ(r.result.content, "a<|message_user|>b");
  CHECK(r.result.malformed);
  // include_reasoning = false drops reasoning entirely.
  ParseOptions no_reason;
  no_reason.include_reasoning = false;
  r = run_text("<|content_thinking|>secret<|end_message|><|content_text|>shown<|end_message|>", true, no_reason);
  CHECK_EQ(r.result.reasoning_content, "");
  CHECK_EQ(r.reasoning, "");
  CHECK_EQ(r.result.content, "shown");
  // A deterministic seed gives deterministic ids; the prefix is used.
  ParseOptions seeded;
  seeded.tool_id_seed = 42;
  seeded.tool_id_prefix = "toolu_";
  const std::string call = "<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":{}}<|end_message|>";
  const Run a = run_text(call, true, seeded), b = run_text(call, true, seeded);
  REQUIRE(a.result.tool_calls.size() == 1 && b.result.tool_calls.size() == 1);
  CHECK_EQ(a.result.tool_calls[0].id, b.result.tool_calls[0].id);
  CHECK_EQ(a.result.tool_calls[0].id.substr(0, 6), "toolu_");
  // Header rows of the 4.4 table: a repeated <|message_model|> drops the buffered name, and
  // <|end_message|> in a header goes back to BETWEEN without output.
  r = run_text("<|message_model|>junk<|message_model|>f<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":{}}<|end_message|>");
  REQUIRE(r.result.tool_calls.size() == 1);
  CHECK_EQ(r.result.content, "");
  r = run_text("<|message_model|>name<|end_message|><|content_text|>t<|end_message|>");
  CHECK_EQ(r.result.content, "t");
  CHECK(!r.result.malformed);
  // The pad token ends the turn too (a 2stroke safety net, not in the reference table).
  r = run_text("<|content_text|>x<|endoftext|>y");
  CHECK_EQ(r.result.content, "x");
}

// UTF-8 split across tokens inside a field: never half a character in a delta; a special token
// that interrupts a character gives U+FFFD.
TEST(parser_utf8_holdback) {
  std::vector<TokenId> ids = {token::kMessageModel, token::kContentText, 'h', 0xF0, 0x9F, 0x98, 0x80, 'i',
                              0xE4, token::kEndMessage, token::kEndSampling};
  Run r = run_ids(bytes_tok(), ids);
  CHECK_EQ(r.result.content, "h\xF0\x9F\x98\x80i\xEF\xBF\xBD");
  for (const ChatDelta& d : r.deltas) CHECK(ts::text::is_valid_utf8(d.text));
  // Cut in the middle of a character: finish() flushes U+FFFD.
  r = run_ids(bytes_tok(), {token::kContentText, 'a', 0xE4, 0xBD});
  CHECK_EQ(r.result.content, "a\xEF\xBF\xBD");
}

// Random token soups: never crash, every delta valid UTF-8, streamed text equals the result.
TEST(parser_random_soup) {
  std::mt19937 rng(11);
  const TokenId specials[] = {token::kMessageModel, token::kContentText, token::kContentThinking, token::kEndMessage,
                              token::kInvokeToolJson, token::kEndSampling, token::kMessageUser, token::kContentToolError};
  const char* frags[] = {"{\"name\":\"f\",\"args\":{", "\"a\":1", "}", "}}", "x", "\xE4\xBD", "\xA0", "\"", "\\"};
  for (int iter = 0; iter < 3000; ++iter) {
    std::vector<TokenId> ids;
    const int n = static_cast<int>(rng() % 30);
    for (int i = 0; i < n; ++i) {
      if (rng() % 3 == 0) {
        ids.push_back(specials[rng() % 8]);
      } else {
        for (unsigned char c : std::string(frags[rng() % 9])) ids.push_back(c);
      }
    }
    Run r = run_ids(bytes_tok(), ids, rng() % 2 == 0);
    CHECK_EQ(r.content, r.result.content);
    CHECK_EQ(r.reasoning, r.result.reasoning_content);
    size_t complete = 0;
    for (size_t k = 0; k < r.ended.size(); ++k) complete += r.ended[k] && !r.incomplete[k];
    CHECK_EQ(complete, r.result.tool_calls.size());
  }
}

// With the real tokenizer: the generated ids of a typical turn.
TEST(parser_model_tokens) {
  REQUIRE_MODEL_TOKENIZER(t);
  const std::string turn =
      "<|message_model|><|content_thinking|>Let me check: \xE6\x97\xA5\xE6\x9C\xAC \xF0\x9F\x98\x80<|end_message|>"
      "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Z\xC3\xBCrich\"}}"
      "<|end_message|><|content_model_end_sampling|>";
  const auto ids = t->encode(turn);
  Run r = run_ids(*t, ids);
  CHECK_EQ(r.result.reasoning_content, "Let me check: \xE6\x97\xA5\xE6\x9C\xAC \xF0\x9F\x98\x80");
  REQUIRE(r.result.tool_calls.size() == 1);
  CHECK_EQ(r.result.tool_calls[0].arguments_json, "{\"city\":\"Z\xC3\xBCrich\"}");
  auto whole = parse_response(*t, ids);
  REQUIRE_OK(whole);
  CHECK_EQ(whole->reasoning_content, r.result.reasoning_content);
}

// ---- stop strings ----

TEST(stop_strings_hold_back_and_match) {
  StopStringMatcher m({"\n\nUser:", "STOP"});
  std::string sent;
  auto o = m.push("Hello");
  sent += o.text;
  CHECK(!o.stopped);
  o = m.push(" wor");
  sent += o.text;
  o = m.push("ld\n");
  sent += o.text;
  CHECK_EQ(sent, "Hello world");  // "\n" held: it could start "\n\nUser:"
  o = m.push("\nUs");
  CHECK_EQ(o.text, "");
  o = m.push("er: hi");
  CHECK(o.stopped);
  CHECK_EQ(o.stop_index, 0);
  CHECK_EQ(o.text, "");
  CHECK(m.push("more").stopped);
  CHECK_EQ(m.flush(), "");
  // A false start is released.
  StopStringMatcher m2({"STOP"});
  sent.clear();
  for (const char* d : {"ST", "O", "P?"}) {
    // "STOP" completes inside the third delta
    o = m2.push(d);
    sent += o.text;
  }
  CHECK(o.stopped);
  CHECK_EQ(sent, "");
  StopStringMatcher m3({"STOP"});
  sent = m3.push("STO").text;
  sent += m3.push("NE").text;
  CHECK_EQ(sent, "STONE");
  CHECK_EQ(m3.push("ST").text, "");
  CHECK_EQ(m3.flush(), "ST");
  // Earliest match wins across stop strings; text before it is sent.
  StopStringMatcher m4({"bc", "ab"});
  o = m4.push("xabc");
  CHECK(o.stopped);
  CHECK_EQ(o.stop_index, 1);
  CHECK_EQ(o.text, "x");
  // No stops: everything passes; empty stop strings are ignored.
  StopStringMatcher m5({""});
  CHECK_EQ(m5.push("abc").text, "abc");
  // UTF-8: the held tail is a character boundary.
  StopStringMatcher m6({"\xC3\xA9t\xC3\xA9"});
  o = m6.push("caf\xC3\xA9");
  CHECK_EQ(o.text, "caf");
  CHECK_EQ(m6.flush(), "\xC3\xA9");
}

// ---- engine::ReasoningTracker against the parser (reasoning controls) ------------------
// The tracker is the engine's copy of the parser's segment grammar. On the same ids, its thinking-body ids
// must be exactly the ids whose bytes the parser put in reasoning.

namespace {

void cross_check(const std::vector<TokenId>& ids) {
  const Tokenizer& tok = bytes_tok();
  ts::engine::ReasoningTracker t;
  std::string body_text;
  for (TokenId id : ids) {
    (void)t.advance(id);
    if (t.last_was_body()) body_text += std::string(tok.token_bytes(id));
    if (t.state() == ts::engine::ReasoningTracker::State::kDone) CHECK(!t.last_was_body());
  }
  ParseOptions opt;
  opt.include_reasoning = true;
  ResponseParser p(tok, opt);
  for (TokenId id : ids) p.feed(id);
  p.finish();
  const std::string& r = p.result().reasoning_content;
  if (r != body_text) {
    std::string s;
    for (TokenId id : ids) s += std::to_string(id) + " ";
    std::fprintf(stderr, "  mismatch on: %s\n", s.c_str());
  }
  CHECK_EQ(r, body_text);
}

}  // namespace

TEST(tracker_matches_parser_on_scripted_streams) {
  using namespace token;
  const std::vector<std::vector<TokenId>> cases = {
      {kMessageModel, kContentThinking, 'a', 'b', kEndMessage, kMessageModel, kContentText, 'c', kEndMessage, kEndSampling},
      {kContentThinking, 'a', kEndMessage, 'x', kMessageModel, kContentThinking, 'b', kEndMessage, kEndSampling},
      {kMessageModel, 'n', 'm', kContentThinking, 'q', kEndOfText, 'z', kMessageModel, kContentThinking, 'y'},
      {kMessageModel, kContentThinking, 'a', kEndSampling, 'b', kMessageModel, kContentThinking, 'c'},
      {kMessageModel, kContentThinking, kMessageUser, 'a', kEndMessage, kMessageModel, 'f', kInvokeToolJson, '{', kEndMessage},
      {kMessageModel, kEndMessage, kEndMessage, kMessageTool, kMessageModel, kContentThinking, 'a'},
      {kMessageModel, kContentXml, kContentThinking, 'a', kEndMessage},
      {kContentToolError, 'e', kEndMessage, kContentThinking, 't', kEndMessage},
  };
  for (const auto& ids : cases) cross_check(ids);
}

TEST(tracker_matches_parser_on_random_streams) {
  // Control ids, the rare ones too, and plain bytes; many control ids, so every transition is hit often.
  const std::vector<TokenId> alphabet = {
      token::kMessageModel, token::kMessageModel, token::kContentThinking, token::kContentThinking, token::kContentText,
      token::kContentToolError, token::kInvokeToolText, token::kInvokeToolJson, token::kEndMessage, token::kEndMessage,
      token::kEndSampling, token::kEndOfText, token::kMessageUser, token::kMessageSystem, token::kContentXml,
      token::kContentImage, 200007, 'a', 'b', '{', '"', ' '};
  std::mt19937 rng(20261122);
  for (int trial = 0; trial < 20000; ++trial) {
    std::vector<TokenId> ids;
    const int n = 1 + static_cast<int>(rng() % 24);
    for (int i = 0; i < n; ++i) ids.push_back(alphabet[rng() % alphabet.size()]);
    cross_check(ids);
  }
}
