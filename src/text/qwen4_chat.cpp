#include "text/qwen4_chat.h"

#include <algorithm>
#include <cmath>
#include <random>

#include "engine/reply_format.h"
#include "text/qwen3_chat.h"
#include "text/template_json.h"

namespace ts {
namespace text {
namespace {

const engine::ReplyFormat& ids() {
  static const engine::ReplyFormat f = engine::qwen4_reply_format();
  return f;
}

constexpr char kToolsHead[] =
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
constexpr char kToolsTail[] =
    "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
    "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n"
    "</parameter>\n</function>\n</tool_call>";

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

bool is_ascii_space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; }

std::string_view trim_ws(std::string_view s) {
  while (!s.empty() && is_ascii_space(s.front())) s.remove_prefix(1);
  while (!s.empty() && is_ascii_space(s.back())) s.remove_suffix(1);
  return s;
}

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

// Maps RenderOptions to Qwen4's four template effort levels: xhigh, high, low, off.
const char* resolve_qwen4_effort(const RenderOptions& options) {
  if (!options.thinking) return "off";
  const std::string_view e = trim_ws(options.reasoning_effort);
  if (e == "none" || e == "off") return "off";
  if (e == "minimal" || e == "low") return "low";
  if (e == "xhigh" || e == "max") return "xhigh";
  if (e == "medium" || e == "high") return "high";
  if (options.reasoning_effort_number) {
    const double v = *options.reasoning_effort_number;
    if (v <= 0.0) return "off";
    if (v <= 0.35) return "low";
    if (v >= 0.85) return "xhigh";
    return "high";
  }
  return "high";
}

// Parses Qwen4's native XML tool call body:
//   <function=NAME>
//   <parameter=KEY>
//   VALUE
//   </parameter>
//   </function>
// Returns true on success with `name_out` and a valid JSON object string in `args_json_out`.
bool parse_xml_tool_call(std::string_view body, std::string* name_out, std::string* args_json_out) {
  constexpr std::string_view kFnOpen = "<function=";
  constexpr std::string_view kFnClose = "</function>";
  constexpr std::string_view kParamOpen = "<parameter=";
  constexpr std::string_view kParamClose = "</parameter>";

  std::string_view s = trim_ws(body);
  if (s.size() < kFnOpen.size() + 1 + kFnClose.size()) return false;
  if (s.substr(0, kFnOpen.size()) != kFnOpen) return false;
  const size_t name_end = s.find('>', kFnOpen.size());
  if (name_end == std::string_view::npos) return false;
  const std::string_view fn_name = trim_ws(s.substr(kFnOpen.size(), name_end - kFnOpen.size()));
  if (fn_name.empty()) return false;

  const size_t fn_close_pos = s.rfind(kFnClose);
  if (fn_close_pos == std::string_view::npos || fn_close_pos <= name_end) return false;
  // Only whitespace is allowed after </function>.
  if (!trim_ws(s.substr(fn_close_pos + kFnClose.size())).empty()) return false;

  std::string_view params_view = s.substr(name_end + 1, fn_close_pos - (name_end + 1));
  std::string json = "{";
  bool first = true;
  size_t pos = 0;
  while (pos < params_view.size()) {
    while (pos < params_view.size() && is_ascii_space(params_view[pos])) ++pos;
    if (pos >= params_view.size()) break;
    if (params_view.substr(pos, kParamOpen.size()) != kParamOpen) return false;
    const size_t key_start = pos + kParamOpen.size();
    const size_t key_end = params_view.find('>', key_start);
    if (key_end == std::string_view::npos) return false;
    const std::string_view key = trim_ws(params_view.substr(key_start, key_end - key_start));
    if (key.empty()) return false;

    const size_t val_start = key_end + 1;
    const size_t close_pos = params_view.find(kParamClose, val_start);
    if (close_pos == std::string_view::npos) return false;
    std::string_view val = params_view.substr(val_start, close_pos - val_start);
    // Strip the single framing newline after <parameter=KEY> and before </parameter>.
    if (!val.empty() && val.front() == '\r') val.remove_prefix(1);
    if (!val.empty() && val.front() == '\n') val.remove_prefix(1);
    if (!val.empty() && val.back() == '\n') val.remove_suffix(1);
    if (!val.empty() && val.back() == '\r') val.remove_suffix(1);

    if (!first) json += ',';
    first = false;
    tjson::write_string(key, &json);
    json += ':';

    // Non-string JSON literals (object, array, number, bool, null) are preserved as JSON;
    // raw text (including text that happens to look like a quoted string) stays a JSON string.
    const std::string_view val_trimmed = trim_ws(val);
    bool wrote_json = false;
    if (!val_trimmed.empty() && val_trimmed.front() != '"') {
      auto parsed = tjson::parse(val_trimmed);
      if (parsed.is_ok() && parsed->type != tjson::Type::kString) {
        tjson::write(*parsed, tjson::SortKeys::kNone, &json);
        wrote_json = true;
      }
    }
    if (!wrote_json) {
      tjson::write_string(val, &json);
    }

    pos = close_pos + kParamClose.size();
  }
  json += '}';

  *name_out = std::string(fn_name);
  *args_json_out = std::move(json);
  return true;
}

}  // namespace

Result<RenderedPrompt> Qwen4ChatFormat::render(const std::vector<Message>& messages, const std::vector<ToolDef>& tools,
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

  const char* effort = resolve_qwen4_effort(options);
  const bool effort_off = std::string_view(effort) == "off";
  // Qwen4's chat template defaults preserve_thinking to true.
  const bool preserve_thinking = !options.preserve_thinking || *options.preserve_thinking;

  Builder b;
  // Initial system turn: reasoning effort (+ XML tools block when tools are provided).
  b.markup("<|im_start|>system\n");
  b.markup("Reasoning effort is set to ");
  b.markup(effort);
  b.markup(".");
  if (!tools.empty()) {
    b.markup("\n\n");
    b.markup(kToolsHead);
    for (const ToolDef& t : tools) {
      TS_ASSIGN_OR_RETURN(std::string j, tool_json(t));
      b.text(j);
      b.markup("\n");
    }
    b.markup(kToolsTail);
  }
  b.markup("<|im_end|>\n");

  // With preserve_thinking=false, reasoning survives only on and after the last user turn.
  size_t last_user = 0;
  bool has_user = false;
  if (!preserve_thinking) {
    for (size_t i = n; i-- > 0;) {
      if (messages[i].role == Role::kUser) {
        last_user = i;
        has_user = true;
        break;
      }
    }
  }

  size_t stable = SIZE_MAX;
  for (size_t i = 0; i < n; ++i) {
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
        std::string_view text = trim_ws(content[i]);
        std::string_view reasoning = trim_ws(m.reasoning_content);
        if (!preserve_thinking && has_user && i < last_user) {
          reasoning = {};
        } else if (!preserve_thinking && !reasoning.empty()) {
          // A future user turn will drop this reasoning block.
          stable = std::min(stable, begin);
        }
        b.markup("<|im_start|>assistant\n<think>");
        if (effort_off && reasoning.empty()) {
          b.markup("</think>");
        } else {
          b.text(reasoning);
          b.markup("</think>");
        }
        b.text(text);
        for (const ToolCall& c : m.tool_calls) {
          b.markup("<tool_call>\n<function=");
          b.text(c.name);
          b.markup(">\n");
          const std::string_view args_trimmed = trim_ws(c.arguments_json);
          if (!args_trimmed.empty()) {
            auto parsed = tjson::parse(args_trimmed);
            if (!parsed.is_ok() || !parsed->is_object())
              return invalid_argument("tool call arguments must be a JSON object");
            for (const auto& kv : parsed->object) {
              b.markup("<parameter=");
              b.text(kv.first);
              b.markup(">\n");
              if (kv.second.is_string()) {
                b.text(kv.second.str);
              } else {
                std::string j;
                write_spaced(kv.second, &j);
                b.text(j);
              }
              b.markup("\n</parameter>\n");
            }
          }
          b.markup("</function>\n</tool_call>");
        }
        b.markup("<|im_end|>\n");
        break;
      }
      case Role::kTool:
        b.markup("<|im_start|>tool\n");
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
        b.markup("\n<|im_end|>\n");
        break;
    }
  }
  stable = std::min(stable, b.size());
  RenderedPrompt p;
  if (generation_prompt) {
    b.markup("<|im_start|>assistant\n<think>");
    if (effort_off) {
      b.markup("</think>");
      p.start = engine::ReplyStart::kAnswer;
    } else {
      p.start = engine::ReplyStart::kThinking;
    }
  }
  p.ids = b.encode(tokenizer, stable, &p.stable_prefix);
  return p;
}

std::vector<TokenId> Qwen4ChatFormat::tool_name_ids(const Tokenizer& tokenizer, const std::string& name) const {
  return tokenizer.encode(name, EncodeOptions{false});
}

bool Qwen4ChatFormat::is_markup(const Tokenizer& tokenizer, TokenId id) const {
  if (tokenizer.is_special(id)) return true;
  for (const char* s : {"<think>", "</think>", "<tool_call>", "</tool_call>"})
    if (tokenizer.special_token_id(s) == std::optional<TokenId>(id)) return true;
  return false;
}

const EffortRules& Qwen4ChatFormat::effort_rules() const {
  static const EffortRules rules = [] {
    EffortRules r;
    r.levels = {{"none", 0.0}, {"minimal", 0.25}, {"low", 0.25}, {"medium", 0.75}, {"high", 0.75}, {"xhigh", 1.0}, {"max", 1.0}};
    r.max_number = 1.0;
    r.max_number_text = "1";
    return r;
  }();
  return rules;
}

int Qwen4ChatFormat::image_token_count(uint32_t width, uint32_t height) const {
  return qwen3_chat_format().image_token_count(width, height);
}

Status Qwen4ChatFormat::check_tokenizer(const Tokenizer& t) const {
  for (const char* s : {"<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>"})
    if (!t.special_token_id(s)) return invalid_argument("the tokenizer has no %s, which the qwen4 chat format uses", s);
  if (t.encode("\n").empty() || t.encode("\n\n").empty())
    return invalid_argument("the tokenizer cannot encode line feeds for the qwen4 chat format");
  return Status::ok();
}

std::unique_ptr<ReplyParser> Qwen4ChatFormat::make_parser(const Tokenizer& tokenizer, const ParseOptions& options) const {
  return std::make_unique<Qwen4ReplyParser>(tokenizer, options);
}

const ChatFormat& qwen4_chat_format() {
  static const Qwen4ChatFormat format;
  return format;
}

// ---- reply parser -------------------------------------------------------------------------------

struct Qwen4ReplyParser::State {
  enum class Mode { kAnswer, kThink, kTool, kDone };

  const Tokenizer& tokenizer;
  ParseOptions opt;
  ParsedResponse* result = nullptr;
  std::vector<ChatDelta>* out = nullptr;
  TokenId im_end = 0, endoftext = 0, think_open = 0, think_close = 0, tool_open = 0, tool_close = 0;

  Mode mode = Mode::kAnswer;
  bool thought = false;
  bool skip_lf = false;
  bool after_call = false;
  size_t held = 0;
  StreamingDecoder decoder;

  int next_tool = 0;
  uint64_t rng = 0;
  std::string body;

  State(const Tokenizer& t, const ParseOptions& o) : tokenizer(t), opt(o), decoder(t) {}

  bool is_eot(TokenId id) const { return id == im_end || id == endoftext; }

  std::string next_id() {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string id = opt.tool_id_prefix;
    for (int i = 0; i < 2; ++i) {
      rng ^= rng >> 12;
      rng ^= rng << 25;
      rng ^= rng >> 27;
      uint64_t x = rng * 2685821657736338717ULL;
      for (int j = 0; j < 12; ++j) {
        id.push_back(kHex[x & 0xf]);
        x >>= 4;
      }
    }
    return id;
  }

  void warn(std::string msg) {
    result->malformed = true;
    result->warnings.push_back(std::move(msg));
  }

  void send(ChatDelta::Kind kind, std::string s) {
    if (s.empty()) return;
    if (kind == ChatDelta::Kind::kReasoning) {
      if (!opt.include_reasoning) return;
      result->reasoning_content += s;
    } else if (kind == ChatDelta::Kind::kContent) {
      result->content += s;
    }
    if (!out->empty() && out->back().kind == kind) {
      out->back().text += s;
    } else {
      ChatDelta d;
      d.kind = kind;
      d.text = std::move(s);
      out->push_back(std::move(d));
    }
  }

  void text(std::string_view s) {
    if (s.empty()) return;
    if (mode == Mode::kTool) {
      body += s;
      return;
    }
    const ChatDelta::Kind kind = mode == Mode::kThink ? ChatDelta::Kind::kReasoning : ChatDelta::Kind::kContent;
    if (skip_lf) {
      s = strip_front_lf(s);
      if (s.empty()) return;
      skip_lf = false;
    }
    const std::string_view trimmed = strip_back_lf(s);
    const size_t trail = s.size() - trimmed.size();
    if (trimmed.empty()) {
      held += trail;
      return;
    }
    if (held) {
      if (!after_call) send(kind, std::string(held, '\n'));
      held = 0;
    }
    after_call = false;
    send(kind, std::string(trimmed));
    held = trail;
  }

  void flush() { text(decoder.flush()); }

  void open_call() {
    flush();
    if (held > 1 && !after_call) send(ChatDelta::Kind::kContent, std::string(held - 1, '\n'));
    held = 0;
    skip_lf = false;
    mode = Mode::kTool;
    body.clear();
  }

  void emit_tool_call(std::string name, std::string args_json) {
    const int idx = next_tool++;
    const std::string id = next_id();
    {
      ChatDelta d;
      d.kind = ChatDelta::Kind::kToolCallBegin;
      d.tool_index = idx;
      d.tool_id = id;
      d.tool_name = name;
      out->push_back(std::move(d));
    }
    {
      ChatDelta d;
      d.kind = ChatDelta::Kind::kToolCallArgs;
      d.tool_index = idx;
      d.text = args_json;
      out->push_back(std::move(d));
    }
    {
      ChatDelta d;
      d.kind = ChatDelta::Kind::kToolCallEnd;
      d.tool_index = idx;
      d.incomplete = false;
      out->push_back(std::move(d));
    }
    ToolCall call;
    call.id = id;
    call.name = std::move(name);
    call.arguments_json = std::move(args_json);
    result->tool_calls.push_back(std::move(call));
  }

  void close_call(bool closed) {
    body += decoder.flush();
    std::string fn_name;
    std::string args_json;
    bool valid = false;
    if (closed) {
      valid = parse_xml_tool_call(body, &fn_name, &args_json);
      if (!valid) {
        // Fallback to JSON {name, arguments} (e.g. constrained tool_choice).
        auto parsed = tjson::parse(body);
        const tjson::Value* n = parsed.is_ok() ? parsed->find("name") : nullptr;
        const tjson::Value* a = parsed.is_ok() ? parsed->find("arguments") : nullptr;
        if (n && n->is_string() && a && a->is_object()) {
          fn_name = n->str;
          args_json = tjson::write(*a, tjson::SortKeys::kNone);
          valid = true;
        }
      }
    }
    if (valid) {
      emit_tool_call(std::move(fn_name), std::move(args_json));
    } else if (closed) {
      warn("tool call body is not valid Qwen4 XML or JSON; kept as content");
      send(ChatDelta::Kind::kContent, std::string(tokenizer.token_bytes(tool_open)));
      send(ChatDelta::Kind::kContent, body);
      send(ChatDelta::Kind::kContent, std::string(tokenizer.token_bytes(tool_close)));
    } else {
      warn("tool call cut off before </tool_call>");
    }
    mode = Mode::kAnswer;
    after_call = valid;
    body.clear();
  }

  void finish() {
    if (mode == Mode::kDone) return;
    if (mode == Mode::kTool) {
      close_call(false);
    } else {
      flush();
      if (mode == Mode::kAnswer && !after_call && held) send(ChatDelta::Kind::kContent, std::string(held, '\n'));
    }
    held = 0;
    mode = Mode::kDone;
  }
};

Qwen4ReplyParser::Qwen4ReplyParser(const Tokenizer& tokenizer, const ParseOptions& options)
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

Qwen4ReplyParser::~Qwen4ReplyParser() = default;

std::vector<ChatDelta> Qwen4ReplyParser::feed(TokenId id) {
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
      s.held = 0;
      s.mode = Mode::kAnswer;
      s.skip_lf = true;
      return out;
    }
  } else if (id == s.think_open && !s.thought) {
    s.flush();
    s.held = 0;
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

std::vector<ChatDelta> Qwen4ReplyParser::finish() {
  std::vector<ChatDelta> out;
  s_->out = &out;
  s_->finish();
  return out;
}

}  // namespace text
}  // namespace ts
