// Streaming response parser. It runs on token ids: every control
// marker is one special id, so a marker spelled out of plain tokens stays text.
#include <random>

#include "text/chat.h"
#include "text/template_json.h"

namespace ts {
namespace text {
namespace {

enum class Mode { kBetween, kHeader, kBody, kDone };
enum class Field { kContent, kReasoning, kToolJson };

bool is_content_type(TokenId id) {
  return id == token::kContentThinking || id == token::kContentText || id == token::kContentToolError ||
         id == token::kInvokeToolText || id == token::kInvokeToolJson;
}
bool is_end_of_turn(TokenId id) { return id == token::kEndSampling || id == token::kEndOfText; }

// Longest tool-call body prefix ({"name":"...","args":{) looked for before streaming args.
constexpr size_t kMaxToolPrefixBytes = 1024;

bool is_json_ws(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

// Matches the start of a tool-call body, {"name":"...","args":{ , allowing JSON whitespace.
enum class PrefixMatch { kNeedMore, kMismatch, kMatched };
PrefixMatch match_tool_prefix(const std::string& s, std::string* name, size_t* args_begin) {
  size_t i = 0;
  auto ws = [&] {
    while (i < s.size() && is_json_ws(s[i])) ++i;
  };
  // Literal text; kNeedMore if the body ends inside it.
  auto lit = [&](const char* text) -> PrefixMatch {
    for (const char* p = text; *p; ++p, ++i) {
      if (i >= s.size()) return PrefixMatch::kNeedMore;
      if (s[i] != *p) return PrefixMatch::kMismatch;
    }
    return PrefixMatch::kMatched;
  };
  PrefixMatch r;
  ws();
  if ((r = lit("{")) != PrefixMatch::kMatched) return r;
  ws();
  if ((r = lit("\"name\"")) != PrefixMatch::kMatched) return r;
  ws();
  if ((r = lit(":")) != PrefixMatch::kMatched) return r;
  ws();
  if (i >= s.size()) return PrefixMatch::kNeedMore;
  if (s[i] != '"') return PrefixMatch::kMismatch;
  const size_t str_begin = i++;
  bool esc = false;
  for (;; ++i) {
    if (i >= s.size()) return PrefixMatch::kNeedMore;
    if (esc) {
      esc = false;
    } else if (s[i] == '\\') {
      esc = true;
    } else if (s[i] == '"') {
      break;
    }
  }
  ++i;
  auto parsed = tjson::parse(std::string_view(s).substr(str_begin, i - str_begin));
  if (!parsed.is_ok() || !parsed->is_string()) return PrefixMatch::kMismatch;
  ws();
  if ((r = lit(",")) != PrefixMatch::kMatched) return r;
  ws();
  if ((r = lit("\"args\"")) != PrefixMatch::kMatched) return r;
  ws();
  if ((r = lit(":")) != PrefixMatch::kMatched) return r;
  ws();
  if (i >= s.size()) return PrefixMatch::kNeedMore;
  if (s[i] != '{') return PrefixMatch::kMismatch;
  *name = parsed->str;
  *args_begin = i;
  return PrefixMatch::kMatched;
}

uint64_t splitmix64(uint64_t* state) {
  uint64_t z = (*state += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

// prefix + 24 characters [0-9A-Za-z].
std::string make_tool_id(const std::string& prefix, uint64_t* rng) {
  static const char kAlnum[] = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
  std::string id = prefix;
  for (int k = 0; k < 24; ++k) id += kAlnum[splitmix64(rng) % 62];
  return id;
}

}  // namespace

struct ResponseParser::State {
  explicit State(const Tokenizer& t) : decoder(t) {}

  Mode mode = Mode::kBetween;
  Field field = Field::kContent;
  StreamingDecoder decoder;     // keeps special tokens' literal text
  std::vector<TokenId> name_ids;  // name text after <|message_model|>, held back

  // The open JSON tool-call body.
  enum class ToolPhase { kPrefix, kArgs, kTail, kBuffered };
  std::string body;
  ToolPhase phase = ToolPhase::kPrefix;
  size_t scan = 0;         // next body byte to look at
  size_t args_begin = 0;   // the args object's '{' in body
  size_t args_sent = 0;    // body bytes of args already sent
  int depth = 0;
  bool in_string = false, escape = false;
  bool begun = false;      // kToolCallBegin was sent
  std::string tool_name, tool_id;
  int tool_index = -1;

  int next_tool_index = 0;
  uint64_t rng = 0;
  bool warned_outside = false;
};

ResponseParser::ResponseParser(const Tokenizer& tokenizer, const ParseOptions& options)
    : tokenizer_(tokenizer), options_(options), state_(std::make_shared<State>(tokenizer)) {
  state_->rng = options_.tool_id_seed != 0 ? options_.tool_id_seed
                                           : (static_cast<uint64_t>(std::random_device{}()) << 32) ^
                                                 std::random_device{}();
}

namespace {

void add_text(ParsedResponse* result, const ParseOptions& options, Field field, std::string text,
              std::vector<ChatDelta>* out) {
  if (text.empty()) return;
  ChatDelta d;
  if (field == Field::kReasoning) {
    if (!options.include_reasoning) return;
    d.kind = ChatDelta::Kind::kReasoning;
    result->reasoning_content += text;
  } else {
    d.kind = ChatDelta::Kind::kContent;
    result->content += text;
  }
  d.text = std::move(text);
  out->push_back(std::move(d));
}

void mark_malformed(ParsedResponse* result, const std::string& why) {
  result->malformed = true;
  result->warnings.push_back(why);
}

}  // namespace

std::vector<ChatDelta> ResponseParser::feed(TokenId id) {
  std::vector<ChatDelta> out;
  State& s = *state_;

  // Text of the open tool-call body: track it, and stream the args object once the prefix is known.
  auto tool_text = [&](const std::string& text) {
    s.body += text;
    if (s.phase == State::ToolPhase::kPrefix) {
      std::string name;
      size_t args_begin = 0;
      const PrefixMatch m = match_tool_prefix(s.body, &name, &args_begin);
      // The prefix is rescanned from the start on every token, so stop looking once it is long
      // (a runaway "name" string would otherwise cost O(n^2)). The body is still parsed at its
      // close, and a valid call is then sent as Begin/Args/End.
      if (m == PrefixMatch::kMismatch || (m == PrefixMatch::kNeedMore && s.body.size() > kMaxToolPrefixBytes)) {
        s.phase = State::ToolPhase::kBuffered;
      } else if (m == PrefixMatch::kMatched) {
        s.phase = State::ToolPhase::kArgs;
        s.begun = true;
        s.tool_name = name;
        s.tool_index = s.next_tool_index++;
        s.tool_id = make_tool_id(options_.tool_id_prefix, &s.rng);
        ChatDelta d;
        d.kind = ChatDelta::Kind::kToolCallBegin;
        d.tool_index = s.tool_index;
        d.tool_id = s.tool_id;
        d.tool_name = s.tool_name;
        out.push_back(std::move(d));
        s.args_begin = s.args_sent = s.scan = args_begin;
      }
    }
    if (s.phase == State::ToolPhase::kArgs) {
      size_t end = std::string::npos;
      for (; s.scan < s.body.size(); ++s.scan) {
        const char c = s.body[s.scan];
        if (s.in_string) {
          if (s.escape) s.escape = false;
          else if (c == '\\') s.escape = true;
          else if (c == '"') s.in_string = false;
        } else if (c == '"') {
          s.in_string = true;
        } else if (c == '{' || c == '[') {
          ++s.depth;
        } else if (c == '}' || c == ']') {
          if (--s.depth == 0) {
            end = ++s.scan;
            break;
          }
        }
      }
      const size_t stop = end == std::string::npos ? s.body.size() : end;
      if (stop > s.args_sent) {
        ChatDelta d;
        d.kind = ChatDelta::Kind::kToolCallArgs;
        d.tool_index = s.tool_index;
        d.text = s.body.substr(s.args_sent, stop - s.args_sent);
        out.push_back(std::move(d));
        s.args_sent = stop;
      }
      if (end != std::string::npos) s.phase = State::ToolPhase::kTail;
    }
  };

  // Routes decoded text to the open field.
  auto field_text = [&](std::string text) {
    if (text.empty()) return;
    if (s.field == Field::kToolJson) tool_text(text);
    else add_text(&result_, options_, s.field, std::move(text), &out);
  };

  // The body closed (<|end_message|> or EOS).
  auto close_tool = [&] {
    const std::string body = std::move(s.body);
    s.body.clear();
    ChatDelta end;
    end.kind = ChatDelta::Kind::kToolCallEnd;
    end.tool_index = s.tool_index;
    {
      // The full body decides validity: a JSON object with a string "name" and an object "args".
      auto parsed = tjson::parse(body);
      const tjson::Value* name = parsed.is_ok() ? parsed->find("name") : nullptr;
      const tjson::Value* args = parsed.is_ok() ? parsed->find("args") : nullptr;
      const bool valid = name && name->is_string() && args && args->is_object() &&
                         (!s.begun || (name->str == s.tool_name && s.phase == State::ToolPhase::kTail));
      if (valid) {
        ToolCall call;
        call.name = name->str;
        if (s.begun) {
          call.id = s.tool_id;
          call.arguments_json = body.substr(s.args_begin, s.args_sent - s.args_begin);
        } else {
          // The body did not start as {"name":...,"args":{ (other key order, say): send it now.
          call.id = make_tool_id(options_.tool_id_prefix, &s.rng);
          call.arguments_json = tjson::write(*args, tjson::SortKeys::kNone);
          const int index = s.next_tool_index++;
          ChatDelta b;
          b.kind = ChatDelta::Kind::kToolCallBegin;
          b.tool_index = index;
          b.tool_id = call.id;
          b.tool_name = call.name;
          out.push_back(std::move(b));
          ChatDelta a;
          a.kind = ChatDelta::Kind::kToolCallArgs;
          a.tool_index = index;
          a.text = call.arguments_json;
          out.push_back(std::move(a));
          end.tool_index = index;
        }
        out.push_back(std::move(end));
        result_.tool_calls.push_back(std::move(call));
      } else if (s.begun) {
        mark_malformed(&result_, "tool call body is not valid JSON {name, args}");
        end.incomplete = true;
        out.push_back(std::move(end));
      } else {
        mark_malformed(&result_, "tool call body is not valid JSON {name, args}; kept as content");
        add_text(&result_, options_, Field::kContent, body, &out);
      }
    }
    s.phase = State::ToolPhase::kPrefix;
    s.scan = s.args_begin = s.args_sent = 0;
    s.depth = 0;
    s.in_string = s.escape = false;
    s.begun = false;
    s.tool_index = -1;
  };

  auto close_field = [&] {
    field_text(s.decoder.flush());
    if (s.field == Field::kToolJson) close_tool();
    s.field = Field::kContent;
  };

  auto open_field = [&](TokenId type) {
    s.mode = Mode::kBody;
    s.name_ids.clear();  // a thinking/text name is dropped; a tool's name comes from its body
    if (type == token::kContentThinking) s.field = Field::kReasoning;
    else if (type == token::kInvokeToolJson) s.field = Field::kToolJson;
    else s.field = Field::kContent;
  };

  const bool special = tokenizer_.is_special(id);
  switch (s.mode) {
    case Mode::kDone:
      break;

    case Mode::kBetween:
      if (!special) {
        if (!s.warned_outside) mark_malformed(&result_, "text outside a segment");
        s.warned_outside = true;
        s.field = Field::kContent;
        field_text(s.decoder.push(id));
        break;
      }
      field_text(s.decoder.flush());
      if (id == token::kMessageModel) {
        s.mode = Mode::kHeader;
      } else if (is_content_type(id)) {
        open_field(id);
      } else if (id == token::kEndMessage) {
        // ignored
      } else if (is_end_of_turn(id)) {
        s.mode = Mode::kDone;
      } else {
        mark_malformed(&result_, "unexpected control token " + std::to_string(id));
        field_text(std::string(tokenizer_.token_bytes(id)));
      }
      break;

    case Mode::kHeader:
      if (!special) {
        s.name_ids.push_back(id);
      } else if (id == token::kMessageModel) {
        s.name_ids.clear();
      } else if (is_content_type(id)) {
        open_field(id);
      } else if (id == token::kEndMessage) {
        s.name_ids.clear();
        s.mode = Mode::kBetween;
      } else if (is_end_of_turn(id)) {
        s.name_ids.clear();
        s.mode = Mode::kDone;
      } else {
        mark_malformed(&result_, "unexpected control token " + std::to_string(id) + " in a header");
        s.mode = Mode::kBetween;
        s.field = Field::kContent;
        std::string text = tokenizer_.decode(s.name_ids);
        text += tokenizer_.token_bytes(id);
        s.name_ids.clear();
        field_text(std::move(text));
      }
      break;

    case Mode::kBody:
      if (id == token::kEndMessage) {
        close_field();
        s.mode = Mode::kBetween;
      } else if (is_end_of_turn(id)) {
        close_field();
        s.mode = Mode::kDone;
      } else {
        if (special) mark_malformed(&result_, "control token " + std::to_string(id) + " inside a segment");
        field_text(s.decoder.push(id));  // a special flushes held bytes, then gives its literal text
      }
      break;
  }
  return out;
}

std::vector<ChatDelta> ResponseParser::finish() {
  std::vector<ChatDelta> out;
  State& s = *state_;
  if (s.mode == Mode::kDone) return out;
  // Flush held bytes into the open field (or content), then close a cut-off tool call.
  std::string rest = s.decoder.flush();
  if (s.mode == Mode::kBody && s.field == Field::kToolJson) {
    s.body += rest;
    ChatDelta end;
    end.kind = ChatDelta::Kind::kToolCallEnd;
    end.tool_index = s.tool_index;
    end.incomplete = true;
    mark_malformed(&result_, "tool call cut off before <|end_message|>");
    if (s.begun) {
      if (s.phase == State::ToolPhase::kArgs && s.body.size() > s.args_sent) {
        ChatDelta a;
        a.kind = ChatDelta::Kind::kToolCallArgs;
        a.tool_index = s.tool_index;
        a.text = s.body.substr(s.args_sent);
        out.push_back(std::move(a));
      }
      out.push_back(std::move(end));
    }
  } else if (s.mode != Mode::kHeader) {
    add_text(&result_, options_, s.mode == Mode::kBody ? s.field : Field::kContent, std::move(rest), &out);
  }
  s.mode = Mode::kDone;
  return out;
}

Result<ParsedResponse> parse_response(const Tokenizer& tokenizer, Span<const TokenId> ids, const ParseOptions& options) {
  ResponseParser parser(tokenizer, options);
  for (TokenId id : ids) parser.feed(id);
  parser.finish();
  return parser.result();
}

}  // namespace text
}  // namespace ts
