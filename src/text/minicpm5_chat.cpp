#include "text/minicpm5_chat.h"

#include <algorithm>
#include <random>

#include "engine/reply_format.h"
#include "text/template_json.h"

namespace ts {
namespace text {
namespace {

engine::ReplyFormat make_minicpm5_reply_format() {
  engine::ReplyFormat f;
  f.kind = engine::ReplyFormat::Kind::kInlineThink;
  f.end_of_turn = {130073, 1};  // <|im_end|>, </s>
  f.stop_on_all_ends = true;
  f.think_open = 8;             // <think>
  f.think_close = 9;            // </think>
  f.forced_close = {9};
  f.framing_tokens = 3;
  f.tool_open = 2;              // <tool_call>
  f.tool_close = 3;             // </tool_call>
  return f;
}

const engine::ReplyFormat& ids() {
  static const engine::ReplyFormat f = make_minicpm5_reply_format();
  return f;
}

constexpr char kToolsHead[] =
    "# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>";
constexpr char kToolsTail[] =
    "\n</tools>\n\nTool usage guidelines:\n"
    "- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any <function ... </function>.\n"
    "- When calling a function, return an XML object within <function ... </function> using:\n"
    "<function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n"
    "- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: "
    "<param name=\"param-name\"><![CDATA[...multi-line value...]]></param>";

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

bool needs_cdata(std::string_view s) {
  return s.find('<') != std::string_view::npos || s.find('&') != std::string_view::npos ||
         s.find('\n') != std::string_view::npos;
}

bool extract_attr(std::string_view attrs, std::string_view key, std::string* out) {
  size_t pos = 0;
  while (pos < attrs.size()) {
    while (pos < attrs.size() && is_ascii_space(attrs[pos])) ++pos;
    if (pos >= attrs.size()) break;
    const size_t kstart = pos;
    while (pos < attrs.size() && attrs[pos] != '=' && !is_ascii_space(attrs[pos])) ++pos;
    const std::string_view k = attrs.substr(kstart, pos - kstart);
    while (pos < attrs.size() && is_ascii_space(attrs[pos])) ++pos;
    if (pos >= attrs.size() || attrs[pos] != '=') return false;
    ++pos;
    while (pos < attrs.size() && is_ascii_space(attrs[pos])) ++pos;
    if (pos >= attrs.size() || (attrs[pos] != '"' && attrs[pos] != '\'')) return false;
    const char q = attrs[pos++];
    const size_t vstart = pos;
    while (pos < attrs.size() && attrs[pos] != q) ++pos;
    if (pos >= attrs.size()) return false;
    const std::string_view v = attrs.substr(vstart, pos - vstart);
    ++pos;
    if (k == key) {
      *out = std::string(v);
      return true;
    }
  }
  return false;
}

// Parses MiniCPM5 XML tool call body:
//   <function name="fn"><param name="k">v</param></function>
// with optional <![CDATA[...]]> wrapping parameter values.
bool parse_xml_tool_call(std::string_view body, std::string* name_out, std::string* args_json_out) {
  constexpr std::string_view kFnOpen = "<function";
  constexpr std::string_view kFnClose = "</function>";
  constexpr std::string_view kParamOpen = "<param";
  constexpr std::string_view kParamClose = "</param>";
  constexpr std::string_view kCdataOpen = "<![CDATA[";
  constexpr std::string_view kCdataClose = "]]>";

  std::string_view s = trim_ws(body);
  if (s.size() < kFnOpen.size() + kFnClose.size()) return false;
  if (s.substr(0, kFnOpen.size()) != kFnOpen) return false;
  if (!is_ascii_space(s[kFnOpen.size()]) && s[kFnOpen.size()] != '>') return false;
  const size_t tag_end = s.find('>', kFnOpen.size());
  if (tag_end == std::string_view::npos) return false;
  const std::string_view fn_attrs = s.substr(kFnOpen.size(), tag_end - kFnOpen.size());
  std::string fn_name;
  if (!extract_attr(fn_attrs, "name", &fn_name) || fn_name.empty()) return false;

  const size_t fn_close_pos = s.rfind(kFnClose);
  if (fn_close_pos == std::string_view::npos || fn_close_pos <= tag_end) return false;
  if (!trim_ws(s.substr(fn_close_pos + kFnClose.size())).empty()) return false;

  std::string_view params_view = s.substr(tag_end + 1, fn_close_pos - (tag_end + 1));
  std::string json = "{";
  bool first = true;
  size_t pos = 0;
  while (pos < params_view.size()) {
    while (pos < params_view.size() && is_ascii_space(params_view[pos])) ++pos;
    if (pos >= params_view.size()) break;
    if (params_view.substr(pos, kParamOpen.size()) != kParamOpen) return false;
    const size_t p_tag_end = params_view.find('>', pos + kParamOpen.size());
    if (p_tag_end == std::string_view::npos) return false;
    const std::string_view p_attrs = params_view.substr(pos + kParamOpen.size(), p_tag_end - (pos + kParamOpen.size()));
    std::string key;
    if (!extract_attr(p_attrs, "name", &key) || key.empty()) return false;

    const size_t val_start = p_tag_end + 1;
    size_t close_pos = std::string_view::npos;
    std::string_view val;
    bool was_cdata = false;
    const std::string_view rest = params_view.substr(val_start);
    if (rest.size() >= kCdataOpen.size() && rest.substr(0, kCdataOpen.size()) == kCdataOpen) {
      const size_t cdata_end = rest.find(kCdataClose, kCdataOpen.size());
      if (cdata_end == std::string_view::npos) return false;
      val = rest.substr(kCdataOpen.size(), cdata_end - kCdataOpen.size());
      was_cdata = true;
      const size_t after_cdata = val_start + cdata_end + kCdataClose.size();
      close_pos = params_view.find(kParamClose, after_cdata);
      if (close_pos == std::string_view::npos) return false;
      if (!trim_ws(params_view.substr(after_cdata, close_pos - after_cdata)).empty()) return false;
    } else {
      close_pos = params_view.find(kParamClose, val_start);
      if (close_pos == std::string_view::npos) return false;
      val = params_view.substr(val_start, close_pos - val_start);
    }

    if (!first) json += ',';
    first = false;
    tjson::write_string(key, &json);
    json += ':';

    bool wrote_json = false;
    if (!was_cdata) {
      const std::string_view val_trimmed = trim_ws(val);
      if (!val_trimmed.empty() && val_trimmed.front() != '"') {
        auto parsed = tjson::parse(val_trimmed);
        if (parsed.is_ok() && parsed->type != tjson::Type::kString) {
          tjson::write(*parsed, tjson::SortKeys::kNone, &json);
          wrote_json = true;
        }
      }
    }
    if (!wrote_json) {
      tjson::write_string(val, &json);
    }

    pos = close_pos + kParamClose.size();
  }
  json += '}';

  *name_out = std::move(fn_name);
  *args_json_out = std::move(json);
  return true;
}

}  // namespace

Result<RenderedPrompt> MiniCpm5ChatFormat::render(const std::vector<Message>& messages, const std::vector<ToolDef>& tools,
                                                  const RenderOptions& options, const Tokenizer& tokenizer,
                                                  bool generation_prompt) const {
  if (messages.empty()) return invalid_argument("there are no messages");
  for (const Message& m : messages) {
    if (!m.content_is_parts) continue;
    for (const ContentPart& p : m.parts) {
      if (p.type == ContentPart::Type::kImage) return invalid_argument("this model does not accept images");
    }
  }
  if (!options.image_token_counts.empty())
    return invalid_argument("0 image parts but %zu image token counts", options.image_token_counts.size());

  const size_t n = messages.size();
  std::vector<std::string> content(n);
  for (size_t i = 0; i < n; ++i) {
    TS_ASSIGN_OR_RETURN(content[i], content_of(messages[i]));
  }

  Builder b;
  b.markup("<s>");

  const bool system_first = messages[0].role == Role::kSystem;
  if (!tools.empty()) {
    std::vector<std::string> tool_jsons;
    tool_jsons.reserve(tools.size());
    for (const ToolDef& t : tools) {
      TS_ASSIGN_OR_RETURN(std::string j, tool_json(t));
      tool_jsons.push_back(std::move(j));
    }
    auto emit_tools = [&]() {
      b.markup(kToolsHead);
      for (const std::string& j : tool_jsons) {
        b.markup("\n");
        b.text(j);
      }
      b.markup(kToolsTail);
    };
    b.markup("<|im_start|>system\n");
    if (system_first) {
      constexpr std::string_view kSep = "<tool_def_sep>";
      const size_t sep_pos = content[0].find(kSep);
      if (sep_pos != std::string::npos) {
        b.text(std::string_view(content[0]).substr(0, sep_pos));
        emit_tools();
        b.text(std::string_view(content[0]).substr(sep_pos + kSep.size()));
      } else {
        b.text(content[0]);
        b.markup("\n\n");
        emit_tools();
      }
    } else {
      emit_tools();
    }
    b.markup("<|im_end|>\n");
  } else if (system_first) {
    b.markup("<|im_start|>system\n");
    b.text(content[0]);
    b.markup("<|im_end|>\n");
  }

  size_t stable = SIZE_MAX;
  for (size_t i = system_first ? 1 : 0; i < n; ++i) {
    const Message& m = messages[i];
    switch (m.role) {
      case Role::kSystem:
      case Role::kUser:
        b.markup(m.role == Role::kUser ? "<|im_start|>user\n" : "<|im_start|>system\n");
        b.text(content[i]);
        b.markup("<|im_end|>\n");
        break;
      case Role::kAssistant: {
        std::string_view text = content[i];
        std::string_view reasoning = m.reasoning_content;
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
        if (!reasoning.empty()) {
          b.markup("<|im_start|>assistant\n<think>\n");
          b.text(strip_back_lf(strip_front_lf(reasoning)));
          b.markup("\n</think>\n\n");
          b.text(strip_front_lf(text));
        } else if (text.find("<think>") == std::string_view::npos && text.find("</think>") == std::string_view::npos) {
          b.markup("<|im_start|>assistant\n<think>\n\n</think>\n\n");
          b.text(strip_front_lf(text));
        } else {
          b.markup("<|im_start|>assistant\n");
          b.text(text);
        }
        for (size_t k = 0; k < m.tool_calls.size(); ++k) {
          const ToolCall& c = m.tool_calls[k];
          if ((k == 0 && !text.empty()) || k > 0) b.markup("\n");
          b.markup("<function name=\"");
          b.text(c.name);
          b.markup("\">");
          const std::string_view args_trimmed = trim_ws(c.arguments_json);
          if (!args_trimmed.empty()) {
            auto parsed = tjson::parse(args_trimmed);
            if (!parsed.is_ok() || !parsed->is_object())
              return invalid_argument("tool call arguments must be a JSON object");
            for (const auto& kv : parsed->object) {
              std::string val_str;
              if (kv.second.is_string()) {
                val_str = kv.second.str;
              } else {
                write_spaced(kv.second, &val_str);
              }
              b.markup("<param name=\"");
              b.text(kv.first);
              b.markup("\">");
              if (needs_cdata(val_str)) {
                b.markup("<![CDATA[");
                b.text(val_str);
                b.markup("]]>");
              } else {
                b.text(val_str);
              }
              b.markup("</param>");
            }
          }
          b.markup("</function>");
        }
        b.markup("<|im_end|>\n");
        break;
      }
      case Role::kTool:
        if (i == 0 || messages[i - 1].role != Role::kTool) b.markup("<|im_start|>user");
        b.markup("\n<tool_response>\n");
        b.text(content[i]);
        b.markup("\n</tool_response>");
        if (i + 1 == n) stable = std::min(stable, b.size());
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
    } else {
      b.markup("<think>\n");
      p.start = engine::ReplyStart::kThinking;
    }
  }
  p.ids = b.encode(tokenizer, stable, &p.stable_prefix);
  return p;
}

std::vector<TokenId> MiniCpm5ChatFormat::tool_name_ids(const Tokenizer& tokenizer, const std::string& name) const {
  return tokenizer.encode(name, EncodeOptions{false});
}

bool MiniCpm5ChatFormat::is_markup(const Tokenizer& tokenizer, TokenId id) const {
  if (tokenizer.is_special(id)) return true;
  for (const char* s : {"<think>", "</think>", "<tool_call>", "</tool_call>"})
    if (tokenizer.special_token_id(s) == std::optional<TokenId>(id)) return true;
  return false;
}

const EffortRules& MiniCpm5ChatFormat::effort_rules() const {
  static const EffortRules rules = [] {
    EffortRules r;
    r.levels = {{"none", 0.0}, {"minimal", 1.0}, {"low", 1.0}, {"medium", 1.0}, {"high", 1.0}, {"xhigh", 1.0}, {"max", 1.0}};
    r.max_number = 1.0;
    r.max_number_text = "1";
    return r;
  }();
  return rules;
}

engine::ReplyFormat MiniCpm5ChatFormat::reply_format() const { return ids(); }

int MiniCpm5ChatFormat::image_token_count(uint32_t width, uint32_t height) const {
  (void)width;
  (void)height;
  return 0;
}

Status MiniCpm5ChatFormat::check_tokenizer(const Tokenizer& t) const {
  for (const char* s : {"<s>", "</s>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>",
                        "</tool_call>", "<tool_response>", "</tool_response>"})
    if (!t.special_token_id(s)) return invalid_argument("the tokenizer has no %s, which the minicpm5 chat format uses", s);
  if (t.encode("\n").empty() || t.encode("\n\n").empty())
    return invalid_argument("the tokenizer cannot encode line feeds for the minicpm5 chat format");
  return Status::ok();
}

std::unique_ptr<ReplyParser> MiniCpm5ChatFormat::make_parser(const Tokenizer& tokenizer, const ParseOptions& options) const {
  return std::make_unique<MiniCpm5ReplyParser>(tokenizer, options);
}

const ChatFormat& minicpm5_chat_format() {
  static const MiniCpm5ChatFormat format;
  return format;
}

// ---- reply parser -------------------------------------------------------------------------------

struct MiniCpm5ReplyParser::State {
  enum class Mode { kAnswer, kThink, kTool, kDone };

  const Tokenizer& tokenizer;
  ParseOptions opt;
  ParsedResponse* result = nullptr;
  std::vector<ChatDelta>* out = nullptr;
  TokenId im_end = -1, eos = -1, think_open = -1, think_close = -1;
  TokenId tool_open = -1, tool_close = -1;
  TokenId func_open = -1, func_close = -1, param_open = -1, param_close = -1;

  Mode mode = Mode::kAnswer;
  bool thought = false;
  bool skip_lf = false;
  bool after_call = false;
  bool tool_mode_is_func = false;
  size_t held = 0;
  StreamingDecoder decoder;

  int next_tool = 0;
  uint64_t rng = 0;
  std::string body;

  State(const Tokenizer& t, const ParseOptions& o) : tokenizer(t), opt(o), decoder(t) {}

  bool is_eot(TokenId id) const { return (im_end >= 0 && id == im_end) || (eos >= 0 && id == eos); }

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

  void open_call(bool bare_func) {
    flush();
    if (held > 1 && !after_call) send(ChatDelta::Kind::kContent, std::string(held - 1, '\n'));
    held = 0;
    skip_lf = false;
    mode = Mode::kTool;
    tool_mode_is_func = bare_func;
    body.clear();
    if (bare_func) body = "<function";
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
      if (!valid && !tool_mode_is_func) {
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
      warn("tool call body is not valid MiniCPM5 XML or JSON; kept as content");
      if (tool_mode_is_func) {
        send(ChatDelta::Kind::kContent, body);
      } else {
        send(ChatDelta::Kind::kContent, std::string(tokenizer.token_bytes(tool_open)));
        send(ChatDelta::Kind::kContent, body);
        send(ChatDelta::Kind::kContent, std::string(tokenizer.token_bytes(tool_close)));
      }
    } else {
      warn(tool_mode_is_func ? "tool call cut off before </function>" : "tool call cut off before </tool_call>");
    }
    mode = Mode::kAnswer;
    tool_mode_is_func = false;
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

MiniCpm5ReplyParser::MiniCpm5ReplyParser(const Tokenizer& tokenizer, const ParseOptions& options)
    : s_(new State(tokenizer, options)) {
  s_->im_end = tokenizer.special_token_id("<|im_end|>").value_or(ids().end_of_turn[0]);
  s_->eos = tokenizer.special_token_id("</s>").value_or(ids().end_of_turn[1]);
  s_->think_open = tokenizer.special_token_id("<think>").value_or(ids().think_open);
  s_->think_close = tokenizer.special_token_id("</think>").value_or(ids().think_close);
  s_->tool_open = tokenizer.special_token_id("<tool_call>").value_or(ids().tool_open);
  s_->tool_close = tokenizer.special_token_id("</tool_call>").value_or(ids().tool_close);
  s_->func_open = tokenizer.special_token_id("<function").value_or(-1);
  s_->func_close = tokenizer.special_token_id("</function>").value_or(-1);
  s_->param_open = tokenizer.special_token_id("<param").value_or(-1);
  s_->param_close = tokenizer.special_token_id("</param>").value_or(-1);
  s_->result = &result_;
  s_->rng = options.tool_id_seed != 0 ? options.tool_id_seed
                                      : (static_cast<uint64_t>(std::random_device{}()) << 32) ^ std::random_device{}();
  s_->thought = options.start != engine::ReplyStart::kFormat;
  if (options.start == engine::ReplyStart::kThinking) {
    s_->mode = State::Mode::kThink;
    s_->skip_lf = true;
  }
}

MiniCpm5ReplyParser::~MiniCpm5ReplyParser() = default;

std::vector<ChatDelta> MiniCpm5ReplyParser::feed(TokenId id) {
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
    if (!s.tool_mode_is_func && id == s.tool_close) {
      s.close_call(true);
      return out;
    }
    if (s.tool_mode_is_func && s.func_close >= 0 && id == s.func_close) {
      s.body += s.decoder.flush();
      s.body += "</function>";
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
    s.open_call(false);
    return out;
  } else if (s.func_open >= 0 && id == s.func_open) {
    s.open_call(true);
    return out;
  }
  const bool expected_tool_tok =
      (s.mode == Mode::kTool) &&
      (id == s.func_open || id == s.func_close || id == s.param_open || id == s.param_close);
  if (s.tokenizer.is_added(id) && !expected_tool_tok) s.warn("unexpected control token " + std::to_string(id));
  s.text(s.decoder.push(id));
  return out;
}

std::vector<ChatDelta> MiniCpm5ReplyParser::finish() {
  std::vector<ChatDelta> out;
  s_->out = &out;
  s_->finish();
  return out;
}

}  // namespace text
}  // namespace ts
