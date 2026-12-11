#include "text/qwen3_chat.h"

#include <algorithm>
#include <cmath>
#include <random>

#include "core/log.h"
#include "core/sha256.h"
#include "engine/reply_format.h"
#include "text/gemma4_chat.h"
#include "text/minicpm5_chat.h"
#include "text/nanbeige_chat.h"
#include "text/qwen4_chat.h"
#include "text/template_json.h"

namespace ts {
namespace text {
namespace {

const engine::ReplyFormat& ids() {
  static const engine::ReplyFormat f = engine::qwen3_reply_format();
  return f;
}

constexpr char kToolsHead[] =
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>";
constexpr char kToolsTail[] =
    "\n</tools>\n\nFor each function call, return a json object with function name and arguments within "
    "<tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n"
    "</tool_call><|im_end|>\n";

// JSON with ", " and ": ", keys in their order, non-ASCII as it is.
void write_spaced(const tjson::Value& v, std::string* out) {
  if (v.type == tjson::Type::kArray) {
    *out += '[';
    for (size_t i = 0; i < v.array.size(); ++i) {
      if (i) *out += ", ";
      write_spaced(v.array[i], out);
    }
    *out += ']';
  } else if (v.type == tjson::Type::kObject) {
    *out += '{';
    for (size_t i = 0; i < v.object.size(); ++i) {
      if (i) *out += ", ";
      tjson::write_string(v.object[i].first, out);
      *out += ": ";
      write_spaced(v.object[i].second, out);
    }
    *out += '}';
  } else {
    tjson::write(v, tjson::SortKeys::kNone, out);
  }
}

bool starts_with(std::string_view s, std::string_view p) { return s.substr(0, p.size()) == p; }
bool ends_with(std::string_view s, std::string_view p) { return s.size() >= p.size() && s.substr(s.size() - p.size()) == p; }
std::string_view strip_front_lf(std::string_view s) {
  while (!s.empty() && s.front() == '\n') s.remove_prefix(1);
  return s;
}
std::string_view strip_back_lf(std::string_view s) {
  while (!s.empty() && s.back() == '\n') s.remove_suffix(1);
  return s;
}

// A prompt as stretches of template text (matched for control tokens) and of everything else.
class Builder {
 public:
  void markup(std::string_view s) { add(s, true); }
  void text(std::string_view s) { add(s, false); }
  size_t size() const { return total_; }
  // The ids of the first `cut` bytes and of the rest. The cut must touch an added token, so that it splits no stretch.
  std::vector<TokenId> encode(const Tokenizer& t, size_t cut, size_t* prefix_ids) const {
    std::vector<TextPart> head, tail;
    size_t at = 0;
    for (const auto& p : parts_) {
      const std::string_view s = p.first;
      if (at >= cut) {
        tail.push_back({s, p.second});
      } else if (at + s.size() <= cut) {
        head.push_back({s, p.second});
      } else {
        head.push_back({s.substr(0, cut - at), p.second});
        tail.push_back({s.substr(cut - at), p.second});
      }
      at += s.size();
    }
    std::vector<TokenId> out = t.encode_parts(head);
    *prefix_ids = out.size();
    const std::vector<TokenId> rest = t.encode_parts(tail);
    out.insert(out.end(), rest.begin(), rest.end());
    return out;
  }

 private:
  void add(std::string_view s, bool markup) {
    if (s.empty()) return;
    if (!parts_.empty() && parts_.back().second == markup) parts_.back().first += s;
    else parts_.emplace_back(std::string(s), markup);
    total_ += s.size();
  }
  std::vector<std::pair<std::string, bool>> parts_;
  size_t total_ = 0;
};

Result<std::string> content_of(const Message& m) {
  if (!m.has_content) return std::string();
  if (!m.content_is_parts) return m.content;
  std::string s;
  for (const ContentPart& p : m.parts) {
    if (p.type == ContentPart::Type::kText) s += p.text;
  }
  return s;
}

Result<std::string> tool_json(const ToolDef& t) {
  if (t.name.empty()) return invalid_argument("a tool has no name");
  std::string s = "{\"type\": ";
  tjson::write_string(t.type.empty() ? "function" : t.type, &s);
  s += ", \"function\": {\"name\": ";
  tjson::write_string(t.name, &s);
  if (!t.description.empty()) {
    s += ", \"description\": ";
    tjson::write_string(t.description, &s);
  }
  if (!t.parameters_json.empty()) {
    auto v = tjson::parse(t.parameters_json);
    if (!v.is_ok()) return v.status().with_context("tool parameters");
    s += ", \"parameters\": ";
    write_spaced(*v, &s);
  }
  return s + "}}";
}

}  // namespace

Result<RenderedPrompt> Qwen3ChatFormat::render(const std::vector<Message>& messages, const std::vector<ToolDef>& tools,
                                               const RenderOptions& options, const Tokenizer& tokenizer,
                                               bool generation_prompt) const {
  if (messages.empty()) return invalid_argument("there are no messages");
  size_t total_img_parts = 0;
  for (const Message& m : messages) {
    if (!m.content_is_parts) continue;
    for (const ContentPart& p : m.parts)
      if (p.type == ContentPart::Type::kImage) ++total_img_parts;
  }
  if (total_img_parts != options.image_token_counts.size())
    return invalid_argument("%zu image parts but %zu image token counts", total_img_parts, options.image_token_counts.size());
  if (total_img_parts > 0 && (!tokenizer.special_token_id("<|vision_start|>") || !tokenizer.special_token_id("<|image_pad|>") ||
                              !tokenizer.special_token_id("<|vision_end|>")))
    return invalid_argument("this model does not accept images");
  size_t next_image = 0;
  const size_t n = messages.size();
  std::vector<std::string> content(n);
  for (size_t i = 0; i < n; ++i) {
    TS_ASSIGN_OR_RETURN(content[i], content_of(messages[i]));
  }

  Builder b;
  const bool system_first = messages[0].role == Role::kSystem;
  if (!tools.empty()) {
    b.markup("<|im_start|>system\n");
    if (system_first) {
      b.text(content[0]);
      b.markup("\n\n");
    }
    b.markup(kToolsHead);
    for (const ToolDef& t : tools) {
      TS_ASSIGN_OR_RETURN(std::string j, tool_json(t));
      b.markup("\n");
      b.text(j);
    }
    b.markup(kToolsTail);
  } else if (system_first) {
    b.markup("<|im_start|>system\n");
    b.text(content[0]);
    b.markup("<|im_end|>\n");
  }

  // The last real user query: thinking after it is kept by the template.
  size_t last_query = n - 1;
  for (size_t i = n; i-- > 0;) {
    const Message& m = messages[i];
    if (m.role != Role::kUser || (m.content_is_parts && m.parts.empty())) continue;
    if (starts_with(content[i], "<tool_response>") && ends_with(content[i], "</tool_response>")) continue;
    last_query = i;
    break;
  }

  // Bytes that stay the same when messages are added: up to the first turn whose thinking block is printed now and
  // dropped later, or to the open end of a run of tool results.
  size_t stable = SIZE_MAX;
  for (size_t i = system_first ? 1 : 0; i < n; ++i) {
    const Message& m = messages[i];
    const size_t begin = b.size();
    switch (m.role) {
      case Role::kSystem:
      case Role::kUser:
        b.markup(m.role == Role::kUser ? "<|im_start|>user\n" : "<|im_start|>system\n");
        if (m.content_is_parts) {
          for (const ContentPart& p : m.parts) {
            if (p.type == ContentPart::Type::kImage) {
              const int cnt = options.image_token_counts[next_image++];
              b.markup("<|vision_start|>");
              for (int k = 0; k < cnt; ++k) b.markup("<|image_pad|>");
              b.markup("<|vision_end|>");
            } else {
              b.text(p.text);
            }
          }
        } else {
          b.text(content[i]);
        }
        b.markup("<|im_end|>\n");
        break;
      case Role::kAssistant: {
        std::string_view text = content[i], reasoning = m.reasoning_content;
        if (reasoning.empty()) {
          const size_t first = text.find("</think>");
          if (first != std::string_view::npos) {
            const std::string_view before = strip_back_lf(text.substr(0, first));
            const size_t open = before.rfind("<think>");
            reasoning = strip_front_lf(open == std::string_view::npos ? before : before.substr(open + 7));
            text = strip_front_lf(text.substr(text.rfind("</think>") + 8));
          }
        }
        if (options.preserve_thinking && !*options.preserve_thinking) reasoning = {};
        const bool keep_all = options.preserve_thinking && *options.preserve_thinking && !reasoning.empty();
        const bool block = keep_all || (i > last_query && (i + 1 == n || !reasoning.empty()));
        b.markup("<|im_start|>assistant\n");
        if (block) {
          b.markup("<think>\n");
          b.text(strip_back_lf(strip_front_lf(reasoning)));
          b.markup("\n</think>\n\n");
          b.text(strip_front_lf(text));
          if (!keep_all) stable = std::min(stable, begin);
        } else {
          b.text(text);
        }
        for (size_t k = 0; k < m.tool_calls.size(); ++k) {
          const ToolCall& c = m.tool_calls[k];
          std::string args = c.arguments_json;
          if (args.empty()) {
            args = "{}";
          } else if (c.arguments_object) {
            auto v = tjson::parse(args);
            if (!v.is_ok()) return v.status().with_context("tool call arguments");
            args.clear();
            write_spaced(*v, &args);
          }
          if (k > 0 || !text.empty()) b.markup("\n");
          b.markup("<tool_call>\n{\"name\": \"");
          b.text(c.name);
          b.markup("\", \"arguments\": ");
          b.text(args);
          b.markup("}\n</tool_call>");
        }
        b.markup("<|im_end|>\n");
        break;
      }
      case Role::kTool:
        if (i == 0 || messages[i - 1].role != Role::kTool) b.markup("<|im_start|>user");
        b.markup("\n<tool_response>\n");
        b.text(content[i]);
        b.markup("\n</tool_response>");
        if (i + 1 == n) stable = std::min(stable, b.size());  // another result would continue this turn
        if (i + 1 == n || messages[i + 1].role != Role::kTool) b.markup("<|im_end|>\n");
        break;
    }
  }
  stable = std::min(stable, b.size());
  RenderedPrompt p;
  if (generation_prompt) {
    b.markup("<|im_start|>assistant\n");
    if (!options.thinking) {
      b.markup("<think>\n\n</think>\n\n");
      p.start = engine::ReplyStart::kAnswer;
    }
  }
  p.ids = b.encode(tokenizer, stable, &p.stable_prefix);
  return p;
}

std::vector<TokenId> Qwen3ChatFormat::tool_name_ids(const Tokenizer& tokenizer, const std::string& name) const {
  return tokenizer.encode(name, EncodeOptions{false});
}

bool Qwen3ChatFormat::is_markup(const Tokenizer& tokenizer, TokenId id) const {
  if (tokenizer.is_special(id)) return true;
  for (const char* s : {"<think>", "</think>", "<tool_call>", "</tool_call>"})
    if (tokenizer.special_token_id(s) == std::optional<TokenId>(id)) return true;
  return false;
}

// The prompt has no effort: every level but "none" means thinking on, and they all count as the same value.
const EffortRules& Qwen3ChatFormat::effort_rules() const {
  static const EffortRules rules = [] {
    EffortRules r;
    r.levels = {{"none", 0.0}, {"minimal", 1.0}, {"low", 1.0}, {"medium", 1.0}, {"high", 1.0}, {"xhigh", 1.0}, {"max", 1.0}};
    r.max_number = 1.0;
    r.max_number_text = "1";
    return r;
  }();
  return rules;
}

int Qwen3ChatFormat::image_token_count(uint32_t width, uint32_t height) const {
  constexpr int kFactor = 32;
  const double min_px = 65536.0;
  const double max_px = 1024.0 * kFactor * kFactor;
  double w = std::max(1.0, static_cast<double>(width));
  double h = std::max(1.0, static_cast<double>(height));
  int h_bar = std::max(kFactor, static_cast<int>(std::llround(h / kFactor)) * kFactor);
  int w_bar = std::max(kFactor, static_cast<int>(std::llround(w / kFactor)) * kFactor);
  if (static_cast<double>(h_bar) * w_bar > max_px) {
    const double beta = std::sqrt((h * w) / max_px);
    h_bar = std::max(kFactor, static_cast<int>(std::floor(h / beta / kFactor)) * kFactor);
    w_bar = std::max(kFactor, static_cast<int>(std::floor(w / beta / kFactor)) * kFactor);
  } else if (static_cast<double>(h_bar) * w_bar < min_px) {
    const double beta = std::sqrt(min_px / (h * w));
    h_bar = std::max(kFactor, static_cast<int>(std::ceil(h * beta / kFactor)) * kFactor);
    w_bar = std::max(kFactor, static_cast<int>(std::ceil(w * beta / kFactor)) * kFactor);
  }
  return (h_bar / 32) * (w_bar / 32);
}

Status Qwen3ChatFormat::check_tokenizer(const Tokenizer& t) const {
  for (const char* s : {"<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>",
                        "</tool_call>", "<tool_response>", "</tool_response>"})
    if (!t.special_token_id(s)) return invalid_argument("the tokenizer has no %s, which the qwen3 chat format uses", s);
  if (t.encode("\n").empty() || t.encode("\n\n").empty())
    return invalid_argument("the tokenizer cannot encode line feeds for the qwen3 chat format");
  return Status::ok();
}

std::unique_ptr<ReplyParser> Qwen3ChatFormat::make_parser(const Tokenizer& tokenizer, const ParseOptions& options) const {
  return std::make_unique<Qwen3ReplyParser>(tokenizer, options);
}

const ChatFormat& qwen3_chat_format() {
  static const Qwen3ChatFormat format;
  return format;
}

// ---- reply parser -------------------------------------------------------------------------------

namespace {

// Longest start of a call looked for before it is buffered to its end.
constexpr size_t kMaxCallPrefix = 1024;

bool is_json_ws(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

enum class Match { kMore, kNo, kYes };

// {"name": "...", "arguments": {   with JSON white space. On kYes: the name and where the object starts.
Match match_call(std::string_view s, std::string* name, size_t* args) {
  size_t i = 0;
  const auto token = [&](std::string_view word) {
    while (i < s.size() && is_json_ws(s[i])) ++i;
    const size_t n = std::min(word.size(), s.size() - i);
    if (s.substr(i, n) != word.substr(0, n)) return Match::kNo;
    if (n < word.size()) return Match::kMore;
    i += n;
    return Match::kYes;
  };
  for (const char* w : {"{", "\"name\"", ":", "\""})
    if (const Match m = token(w); m != Match::kYes) return m;
  const size_t begin = i - 1;
  for (bool esc = false;; ++i) {
    if (i >= s.size()) return Match::kMore;
    if (esc) esc = false;
    else if (s[i] == '\\') esc = true;
    else if (s[i] == '"') break;
  }
  ++i;
  auto parsed = tjson::parse(s.substr(begin, i - begin));
  if (!parsed.is_ok() || !parsed->is_string()) return Match::kNo;
  for (const char* w : {",", "\"arguments\"", ":", "{"})
    if (const Match m = token(w); m != Match::kYes) return m;
  *name = parsed->str;
  *args = i - 1;
  return Match::kYes;
}

std::string make_id(const std::string& prefix, uint64_t* rng) {
  static const char kAlnum[] = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
  std::mt19937_64 gen(*rng);
  *rng = gen();
  std::string id = prefix;
  for (int k = 0; k < 24; ++k) id += kAlnum[gen() % 62];
  return id;
}

}  // namespace

struct Qwen3ReplyParser::State {
  State(const Tokenizer& t, const ParseOptions& o) : tokenizer(t), options(o), decoder(t) {}

  enum class Mode { kThink, kAnswer, kTool, kDone };
  const Tokenizer& tokenizer;
  ParseOptions options;
  StreamingDecoder decoder;
  Mode mode = Mode::kAnswer;
  bool thought = false;      // the thinking block was opened, or the prompt settled it
  bool skip_lf = false;      // line feeds at this place are framing
  size_t held = 0;           // line feeds seen and not sent yet
  bool after_call = false;   // nothing but line feeds since a tool call
  uint64_t rng = 0;
  int next_index = 0;

  // The open call.
  std::string body;
  enum class Phase { kPrefix, kArgs, kTail, kBuffered } phase = Phase::kPrefix;
  size_t scan = 0, args_begin = 0, args_sent = 0;
  int depth = 0;
  bool in_string = false, escape = false, begun = false;
  std::string name, id;
  int index = -1;

  TokenId im_end = -1, endoftext = -1, think_open = -1, think_close = -1, tool_open = -1, tool_close = -1;
  ParsedResponse* result = nullptr;
  std::vector<ChatDelta>* out = nullptr;

  bool is_eot(TokenId tok) const { return (im_end >= 0 && tok == im_end) || (endoftext >= 0 && tok == endoftext); }

  void warn(const std::string& why) {
    result->malformed = true;
    if (result->warnings.size() < 16) result->warnings.push_back(why);
  }
  void send(ChatDelta::Kind kind, std::string_view text) {
    if (text.empty()) return;
    if (kind == ChatDelta::Kind::kReasoning) {
      if (!options.include_reasoning) return;
      result->reasoning_content += text;
    } else {
      result->content += text;
    }
    if (!out->empty() && out->back().kind == kind) {
      out->back().text += text;
      return;
    }
    ChatDelta d;
    d.kind = kind;
    d.text = text;
    out->push_back(std::move(d));
  }
  ChatDelta::Kind kind() const { return mode == Mode::kThink ? ChatDelta::Kind::kReasoning : ChatDelta::Kind::kContent; }

  // Text of the thinking block or of the answer. Line feeds wait until it is known that text follows them.
  void text(std::string_view s) {
    if (s.empty()) return;
    if (mode == Mode::kTool) return call_text(s);
    if (skip_lf) {
      s = strip_front_lf(s);
      if (s.empty()) return;
      skip_lf = false;
    }
    const std::string_view body_text = strip_back_lf(s);
    const size_t lf = s.size() - body_text.size();
    if (body_text.empty()) {
      held += lf;
      return;
    }
    if (held) send(kind(), std::string(held, '\n'));
    held = lf;
    after_call = false;
    send(kind(), body_text);
  }
  void flush() { text(decoder.flush()); }

  void open_call() {
    flush();
    // The one line feed before a call is framing.
    if (held > 1) send(ChatDelta::Kind::kContent, std::string(held - 1, '\n'));
    held = 0;
    skip_lf = false;
    mode = Mode::kTool;
    body.clear();
    phase = Phase::kPrefix;
    scan = args_begin = args_sent = 0;
    depth = 0;
    in_string = escape = begun = false;
    index = -1;
  }

  void begin_call(std::string call_name) {
    begun = true;
    name = std::move(call_name);
    index = next_index++;
    id = make_id(options.tool_id_prefix, &rng);
    ChatDelta d;
    d.kind = ChatDelta::Kind::kToolCallBegin;
    d.tool_index = index;
    d.tool_id = id;
    d.tool_name = name;
    out->push_back(std::move(d));
  }
  void send_args(std::string_view s) {
    if (s.empty()) return;
    ChatDelta d;
    d.kind = ChatDelta::Kind::kToolCallArgs;
    d.tool_index = index;
    d.text = s;
    out->push_back(std::move(d));
  }
  void end_call(bool incomplete) {
    ChatDelta d;
    d.kind = ChatDelta::Kind::kToolCallEnd;
    d.tool_index = index;
    d.incomplete = incomplete;
    out->push_back(std::move(d));
  }

  void call_text(std::string_view s) {
    body += s;
    if (phase == Phase::kPrefix) {
      std::string n;
      size_t at = 0;
      const Match m = match_call(body, &n, &at);
      // A long unfinished prefix is not looked at again (it would cost quadratic time); the end decides.
      if (m == Match::kNo || (m == Match::kMore && body.size() > kMaxCallPrefix)) phase = Phase::kBuffered;
      if (m == Match::kYes) {
        phase = Phase::kArgs;
        begin_call(std::move(n));
        args_begin = args_sent = scan = at;
      }
    }
    if (phase != Phase::kArgs) return;
    for (; scan < body.size() && phase == Phase::kArgs; ++scan) {
      const char c = body[scan];
      if (in_string) {
        if (escape) escape = false;
        else if (c == '\\') escape = true;
        else if (c == '"') in_string = false;
      } else if (c == '"') {
        in_string = true;
      } else if (c == '{' || c == '[') {
        ++depth;
      } else if ((c == '}' || c == ']') && --depth == 0) {
        phase = Phase::kTail;
      }
    }
    send_args(std::string_view(body).substr(args_sent, scan - args_sent));
    args_sent = scan;
  }

  // </tool_call>, or the end of the turn without one (which the JSON decides alike, so a call is not lost).
  void close_call(bool closed) {
    call_text(decoder.flush());
    auto parsed = tjson::parse(body);
    const tjson::Value* n = parsed.is_ok() ? parsed->find("name") : nullptr;
    const tjson::Value* a = parsed.is_ok() ? parsed->find("arguments") : nullptr;
    const bool valid = closed && n && n->is_string() && a && a->is_object() &&
                       (!begun || (n->str == name && phase == Phase::kTail));
    if (valid) {
      ToolCall call;
      call.name = n->str;
      if (begun) {
        call.arguments_json = body.substr(args_begin, args_sent - args_begin);
      } else {  // another key order
        begin_call(n->str);
        call.arguments_json = tjson::write(*a, tjson::SortKeys::kNone);
        send_args(call.arguments_json);
      }
      call.id = id;
      end_call(false);
      result->tool_calls.push_back(std::move(call));
    } else if (begun) {
      warn(closed ? "tool call body is not valid JSON {name, arguments}" : "tool call cut off before </tool_call>");
      end_call(true);
    } else if (closed) {
      warn("tool call body is not valid JSON {name, arguments}; kept as content");
      send(ChatDelta::Kind::kContent, tokenizer.token_bytes(tool_open));
      send(ChatDelta::Kind::kContent, body);
      send(ChatDelta::Kind::kContent, tokenizer.token_bytes(tool_close));
    } else {
      warn("tool call cut off before </tool_call>");
    }
    mode = Mode::kAnswer;
    after_call = valid || begun;
    body.clear();
  }

  // The end of the reply.
  void finish() {
    if (mode == Mode::kDone) return;
    if (mode == Mode::kTool) {
      close_call(false);
    } else {
      flush();
      // Line feeds at the end: of thinking, framing; after a call, separators; of an answer, text.
      if (mode == Mode::kAnswer && !after_call && held) send(ChatDelta::Kind::kContent, std::string(held, '\n'));
    }
    held = 0;
    mode = Mode::kDone;
  }
};

Qwen3ReplyParser::Qwen3ReplyParser(const Tokenizer& tokenizer, const ParseOptions& options)
    : s_(new State(tokenizer, options)) {
  s_->im_end = tokenizer.special_token_id("<|im_end|>").value_or(ids().end_of_turn[0]);
  s_->endoftext = tokenizer.special_token_id("<|endoftext|>").value_or(ids().end_of_turn[1]);
  s_->think_open = tokenizer.special_token_id("<think>").value_or(ids().think_open);
  s_->think_close = tokenizer.special_token_id("</think>").value_or(ids().think_close);
  s_->tool_open = tokenizer.special_token_id("<tool_call>").value_or(ids().tool_open);
  s_->tool_close = tokenizer.special_token_id("</tool_call>").value_or(ids().tool_close);
  s_->result = &result_;
  s_->rng = options.tool_id_seed != 0 ? options.tool_id_seed
                                      : (static_cast<uint64_t>(std::random_device{}()) << 32) ^ std::random_device{}();
  s_->thought = options.start != engine::ReplyStart::kFormat;
  if (options.start == engine::ReplyStart::kThinking) {
    s_->mode = State::Mode::kThink;
    s_->skip_lf = true;
  }
}

Qwen3ReplyParser::~Qwen3ReplyParser() = default;

std::vector<ChatDelta> Qwen3ReplyParser::feed(TokenId id) {
  std::vector<ChatDelta> out;
  State& s = *s_;
  s.out = &out;
  using Mode = State::Mode;
  if (s.mode == Mode::kDone) return out;
  if (s.is_eot(id)) {
    s.finish();
    return out;
  }
  if (s.mode == Mode::kTool) {
    if (id == s.tool_close) {
      s.close_call(true);
      return out;
    }
  } else if (s.mode == Mode::kThink) {
    if (id == s.think_close) {
      s.flush();
      s.held = 0;  // the line feeds before </think>
      s.mode = Mode::kAnswer;
      s.skip_lf = true;
      return out;
    }
  } else if (id == s.think_open && !s.thought) {
    s.flush();
    s.held = 0;  // line feeds before <think> are framing
    s.thought = true;
    s.mode = Mode::kThink;
    s.skip_lf = true;
    return out;
  } else if (id == s.tool_open) {
    s.open_call();
    return out;
  }
  if (s.tokenizer.is_added(id)) s.warn("unexpected control token " + std::to_string(id));
  s.text(s.decoder.push(id));
  return out;
}

std::vector<ChatDelta> Qwen3ReplyParser::finish() {
  std::vector<ChatDelta> out;
  s_->out = &out;
  s_->finish();
  return out;
}

// ---- template choice ------------------------------------------------------------------------------

namespace {
const struct {
  const char* sha256;
  const ChatFormat& (*format)();
} kTemplates[] = {
    // Qwen3-8B, Qwen3-0.6B and NVIDIA's Qwen3-8B-NVFP4 (4,168 bytes, the same text).
    {"a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8", qwen3_chat_format},
    // Qwen3.8-27B-NVFP4.
    {"c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041", qwen3_chat_format},
    // Qwen4-35B-A3B.
    {"33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0", qwen4_chat_format},
    // MiniCPM5-15B-A2.5B.
    {"eccc632436e249fd22eb8543d70c4459b88829a241563810332a4c811665ce11", minicpm5_chat_format},
    {"f921403fdf57b3c8ee5bfef4c8ede0260a80c89e1e4f51b2bf13f5fbdf707a55", minicpm5_chat_format},
    // Gemma 4 31B IT (NVFP4 and BF16 templates).
    {"94899c0f917d93f6fe81c95744d1e8ddab2d21d39228d2e4aec1fb2a25bff413", gemma4_chat_format},
    {"ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4", gemma4_chat_format},
    // SenseNova-Loop-9B.
    {"a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715", qwen3_chat_format},
    // Nanbeige4.3-3B.
    {"f2b1e2a1be25d277e8c903a2aa4d69ca5fd8a0fcb37d4792088e72426df5b91c", nanbeige_chat_format},
    // Inkling 2 Mini.
    {"53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc", inkling_chat_format},
};
}  // namespace

std::string chat_template_hash(std::string_view template_text) {
  return Sha256::hex(Sha256::of(template_text.data(), template_text.size()));
}

const ChatFormat* chat_format_for_template(std::string_view template_text) {
  const std::string hash = chat_template_hash(template_text);
  for (const auto& t : kTemplates)
    if (hash == t.sha256) return &t.format();
  return nullptr;
}

Result<const ChatFormat*> select_chat_format(std::string_view template_text, const ChatFormat& recipe_format,
                                             bool allow_unknown) {
  if (!template_text.empty())
    if (const ChatFormat* f = chat_format_for_template(template_text)) return f;
  const std::string what = template_text.empty() ? std::string("the model has no chat template")
                                                 : "the chat template (SHA-256 " + chat_template_hash(template_text) + ") is unknown";
  if (!allow_unknown)
    return invalid_argument("%s; %s serves the model with the built-in format '%s'", what.c_str(), kAllowUnknownTemplateFlag,
                            recipe_format.name());
  TS_LOG_WARN("%s; using the built-in format '%s' (%s)", what.c_str(), recipe_format.name(), kAllowUnknownTemplateFlag);
  return &recipe_format;
}

}  // namespace text
}  // namespace ts
