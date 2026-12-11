#include "text/nanbeige_chat.h"

#include <algorithm>
#include <cstdint>
#include <random>
#include <string_view>

#include "engine/reply_format.h"
#include "text/template_json.h"

namespace ts {
namespace text {
namespace {

engine::ReplyFormat make_nanbeige_reply_format() {
  engine::ReplyFormat f;
  f.kind = engine::ReplyFormat::Kind::kInlineThink;
  f.end_of_turn = {166101, 166102};  // <|im_end|>, <|endoftext|>
  f.stop_on_all_ends = true;
  f.think_open = 166103;             // <think>
  f.think_close = 166104;            // </think>
  f.forced_close = {166104};         // </think>
  f.framing_tokens = 3;
  f.tool_open = 166105;              // <tool_call>
  f.tool_close = 166106;             // </tool_call>
  return f;
}

const engine::ReplyFormat& ids() {
  static const engine::ReplyFormat f = make_nanbeige_reply_format();
  return f;
}

constexpr char kDefaultSystemPrompt[] =
    "\xe4\xbd\xa0\xe6\x98\xaf\xe5\x8d\x97\xe5\x8c\x97\xe9\x98\x81\xef\xbc\x8c\xe4\xb8\x80\xe6\xac\xbe\xe7\x94\xb1"
    "BOSS\xe7\x9b\xb4\xe8\x81\x98\xe8\x87\xaa\xe4\xb8\xbb\xe7\xa0\x94\xe5\x8f\x91\xe5\xb9\xb6\xe8\xae\xad\xe7\xbb\x83"
    "\xe7\x9a\x84\xe4\xb8\x93\xe4\xb8\x9a\xe5\xa4\xa7\xe8\xaf\xad\xe8\xa8\x80\xe6\xa8\xa1\xe5\x9e\x8b\xe3\x80\x82";

constexpr char kDefaultToolSystemPrompt[] =
    "\xe4\xbd\xa0\xe6\x98\xaf\xe4\xb8\x80\xe4\xbd\x8d\xe5\xb7\xa5\xe5\x85\xb7\xe5\x87\xbd\xe6\x95\xb0\xe8\xb0\x83"
    "\xe7\x94\xa8\xe4\xb8\x93\xe5\xae\xb6\xef\xbc\x8c\xe4\xbd\xa0\xe4\xbc\x9a\xe5\xbe\x97\xe5\x88\xb0\xe4\xb8\x80"
    "\xe4\xb8\xaa\xe9\x97\xae\xe9\xa2\x98\xe5\x92\x8c\xe4\xb8\x80\xe7\xbb\x84\xe5\x8f\xaf\xe8\x83\xbd\xe7\x9a\x84"
    "\xe5\xb7\xa5\xe5\x85\xb7\xe5\x87\xbd\xe6\x95\xb0\xe3\x80\x82\xe6\xa0\xb9\xe6\x8d\xae\xe9\x97\xae\xe9\xa2\x98"
    "\xef\xbc\x8c\xe4\xbd\xa0\xe9\x9c\x80\xe8\xa6\x81\xe8\xbf\x9b\xe8\xa1\x8c\xe4\xb8\x80\xe4\xb8\xaa\xe6\x88\x96"
    "\xe5\xa4\x9a\xe4\xb8\xaa\xe5\x87\xbd\xe6\x95\xb0/\xe5\xb7\xa5\xe5\x85\xb7\xe8\xb0\x83\xe7\x94\xa8\xe4\xbb\xa5"
    "\xe5\xae\x9e\xe7\x8e\xb0\xe7\x9b\xae\xe7\x9a\x84\xef\xbc\x8c\xe8\xaf\xb7\xe5\xb0\xbd\xe9\x87\x8f\xe5\xb0\x9d"
    "\xe8\xaf\x95\xe6\x8e\xa2\xe7\xb4\xa2\xe9\x80\x9a\xe8\xbf\x87\xe5\xb7\xa5\xe5\x85\xb7\xe8\xa7\xa3\xe5\x86\xb3"
    "\xe9\x97\xae\xe9\xa2\x98\xe3\x80\x82\n"
    "\xe5\xa6\x82\xe6\x9e\x9c\xe6\xb2\xa1\xe6\x9c\x89\xe4\xb8\x80\xe4\xb8\xaa\xe5\x87\xbd\xe6\x95\xb0\xe5\x8f\xaf"
    "\xe4\xbb\xa5\xe4\xbd\xbf\xe7\x94\xa8\xef\xbc\x8c\xe8\xaf\xb7\xe7\x9b\xb4\xe6\x8e\xa5\xe4\xbd\xbf\xe7\x94\xa8"
    "\xe8\x87\xaa\xe7\x84\xb6\xe8\xaf\xad\xe8\xa8\x80\xe5\x9b\x9e\xe5\xa4\x8d\xe7\x94\xa8\xe6\x88\xb7\xe3\x80\x82\n"
    "\xe5\xa6\x82\xe6\x9e\x9c\xe7\xbb\x99\xe5\xae\x9a\xe7\x9a\x84\xe9\x97\xae\xe9\xa2\x98\xe7\xbc\xba\xe5\xb0\x91"
    "\xe5\x87\xbd\xe6\x95\xb0\xe6\x89\x80\xe9\x9c\x80\xe7\x9a\x84\xe5\x8f\x82\xe6\x95\xb0\xef\xbc\x8c\xe8\xaf\xb7"
    "\xe4\xbd\xbf\xe7\x94\xa8\xe8\x87\xaa\xe7\x84\xb6\xe8\xaf\xad\xe8\xa8\x80\xe8\xbf\x9b\xe8\xa1\x8c\xe6\x8f\x90"
    "\xe9\x97\xae\xef\xbc\x8c\xe5\x90\x91\xe7\x94\xa8\xe6\x88\xb7\xe8\xaf\xa2\xe9\x97\xae\xe5\xbf\x85\xe8\xa6\x81"
    "\xe4\xbf\xa1\xe6\x81\xaf\xe3\x80\x82\n"
    "\xe5\xa6\x82\xe6\x9e\x9c\xe8\xb0\x83\xe7\x94\xa8\xe7\xbb\x93\xe6\x9e\x9c\xe5\xb7\xb2\xe7\xbb\x8f\xe8\xb6\xb3"
    "\xe5\xa4\x9f\xe5\x9b\x9e\xe7\xad\x94\xe7\x94\xa8\xe6\x88\xb7\xe9\x97\xae\xe9\xa2\x98\xef\xbc\x8c\xe8\xaf\xb7"
    "\xe5\xaf\xb9\xe5\x8e\x86\xe5\x8f\xb2\xe7\xbb\x93\xe6\x9e\x9c\xe8\xbf\x9b\xe8\xa1\x8c\xe6\x80\xbb\xe7\xbb\x93"
    "\xef\xbc\x8c\xe4\xbd\xbf\xe7\x94\xa8\xe8\x87\xaa\xe7\x84\xb6\xe8\xaf\xad\xe8\xa8\x80\xe5\x9b\x9e\xe5\xa4\x8d"
    "\xe7\x94\xa8\xe6\x88\xb7\xe3\x80\x82";

constexpr char kToolsHead[] =
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>";

constexpr char kToolsTail[] =
    "\n</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n"
    "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
    "</parameter>\n</function>\n</tool_call><|im_end|>\n";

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

bool starts_with(std::string_view s, std::string_view p) { return s.size() >= p.size() && s.substr(0, p.size()) == p; }
bool ends_with(std::string_view s, std::string_view p) { return s.size() >= p.size() && s.substr(s.size() - p.size()) == p; }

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

// Parses Nanbeige XML tool call body:
//   <function=NAME>
//   <parameter=KEY>
//   VALUE
//   </parameter>
//   </function>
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

    // Preserve non-string JSON literals (object, array, number, bool, null); keep raw text as string.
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

// Parses JSON fallback: {"name": "...", "arguments": {...}} (or stringified JSON object arguments).
bool parse_json_tool_call(std::string_view body, std::string* name_out, std::string* args_json_out) {
  auto parsed = tjson::parse(trim_ws(body));
  if (!parsed.is_ok() || !parsed->is_object()) return false;
  const tjson::Value* n = parsed->find("name");
  const tjson::Value* a = parsed->find("arguments");
  if (!n || !n->is_string() || n->str.empty()) return false;
  if (!a) {
    *name_out = n->str;
    *args_json_out = "{}";
    return true;
  }
  if (a->is_object()) {
    *name_out = n->str;
    *args_json_out = tjson::write(*a, tjson::SortKeys::kNone);
    return true;
  }
  if (a->is_string()) {
    auto inner = tjson::parse(trim_ws(a->str));
    if (inner.is_ok() && inner->is_object()) {
      *name_out = n->str;
      *args_json_out = tjson::write(*inner, tjson::SortKeys::kNone);
      return true;
    }
  }
  return false;
}

}  // namespace

Result<RenderedPrompt> NanbeigeChatFormat::render(const std::vector<Message>& messages, const std::vector<ToolDef>& tools,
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
  const bool system_first = messages[0].role == Role::kSystem;
  if (!tools.empty()) {
    b.markup("<|im_start|>system\n");
    if (system_first) {
      b.text(content[0]);
      b.markup("\n\n");
    } else {
      b.text(kDefaultToolSystemPrompt);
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
  } else {
    b.markup("<|im_start|>system\n");
    b.text(kDefaultSystemPrompt);
    b.markup("<|im_end|>\n");
  }

  // Last real user query (non-tool-response): controls history thinking drop when preserve_thinking is false.
  size_t last_query = n - 1;
  for (size_t i = n; i-- > 0;) {
    const Message& m = messages[i];
    if (m.role != Role::kUser) continue;
    if (starts_with(content[i], "<tool_response>") && ends_with(content[i], "</tool_response>")) continue;
    last_query = i;
    break;
  }

  const bool drop_old_thinking = options.preserve_thinking && !*options.preserve_thinking;
  size_t stable = SIZE_MAX;
  for (size_t i = system_first ? 1 : 0; i < n; ++i) {
    const Message& m = messages[i];
    const size_t begin = b.size();
    switch (m.role) {
      case Role::kSystem:
        return invalid_argument("system message must be at the beginning");
      case Role::kUser:
        b.markup("<|im_start|>user\n");
        b.text(content[i]);
        b.markup("<|im_end|>\n");
        break;
      case Role::kAssistant: {
        std::string_view text = content[i];
        std::string_view reasoning = m.reasoning_content;
        if (reasoning.empty()) {
          const size_t close_pos = text.find("</think>");
          if (close_pos != std::string_view::npos) {
            const std::string_view before = strip_back_lf(text.substr(0, close_pos));
            const size_t open_pos = before.rfind("<think>");
            reasoning = strip_front_lf(open_pos == std::string_view::npos ? before : before.substr(open_pos + 7));
            text = strip_back_lf(strip_front_lf(text.substr(text.rfind("</think>") + 8)));
          }
        }
        text = trim_ws(text);
        reasoning = trim_ws(reasoning);

        if (drop_old_thinking && i < last_query) {
          b.markup("<|im_start|>assistant\n<think>\n\n</think>\n\n");
          b.text(text);
        } else {
          if (drop_old_thinking && !reasoning.empty()) {
            stable = std::min(stable, begin);
          }
          b.markup("<|im_start|>assistant\n<think>\n");
          b.text(reasoning);
          b.markup("\n</think>\n\n");
          b.text(text);
        }

        for (size_t k = 0; k < m.tool_calls.size(); ++k) {
          const ToolCall& c = m.tool_calls[k];
          if (k == 0) {
            if (!text.empty()) {
              b.markup("\n\n<tool_call>\n<function=");
            } else {
              b.markup("<tool_call>\n<function=");
            }
          } else {
            b.markup("\n<tool_call>\n<function=");
          }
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

std::vector<TokenId> NanbeigeChatFormat::tool_name_ids(const Tokenizer& tokenizer, const std::string& name) const {
  return tokenizer.encode(name, EncodeOptions{false});
}

bool NanbeigeChatFormat::is_markup(const Tokenizer& tokenizer, TokenId id) const {
  if (tokenizer.is_special(id)) return true;
  for (const char* s : {"<think>", "</think>", "<tool_call>", "</tool_call>"})
    if (tokenizer.special_token_id(s) == std::optional<TokenId>(id)) return true;
  return false;
}

const EffortRules& NanbeigeChatFormat::effort_rules() const {
  static const EffortRules rules = [] {
    EffortRules r;
    r.levels = {{"none", 0.0}, {"minimal", 1.0}, {"low", 1.0}, {"medium", 1.0}, {"high", 1.0}, {"xhigh", 1.0}, {"max", 1.0}};
    r.max_number = 1.0;
    r.max_number_text = "1";
    return r;
  }();
  return rules;
}

engine::ReplyFormat NanbeigeChatFormat::reply_format() const { return ids(); }

int NanbeigeChatFormat::image_token_count(uint32_t width, uint32_t height) const {
  (void)width;
  (void)height;
  return 0;
}

Status NanbeigeChatFormat::check_tokenizer(const Tokenizer& t) const {
  for (const char* s :
       {"<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>"})
    if (!t.special_token_id(s))
      return invalid_argument("the tokenizer has no %s, which the nanbeige chat format uses", s);
  if (t.encode("\n").empty() || t.encode("\n\n").empty())
    return invalid_argument("the tokenizer cannot encode line feeds for the nanbeige chat format");
  return Status::ok();
}

std::unique_ptr<ReplyParser> NanbeigeChatFormat::make_parser(const Tokenizer& tokenizer,
                                                             const ParseOptions& options) const {
  return std::make_unique<NanbeigeReplyParser>(tokenizer, options);
}

const ChatFormat& nanbeige_chat_format() {
  static const NanbeigeChatFormat format;
  return format;
}

// ---- reply parser -------------------------------------------------------------------------------

struct NanbeigeReplyParser::State {
  enum class Mode { kAnswer, kThink, kTool, kDone };

  const Tokenizer& tokenizer;
  ParseOptions opt;
  ParsedResponse* result = nullptr;
  std::vector<ChatDelta>* out = nullptr;
  TokenId im_end = -1, endoftext = -1, think_open = -1, think_close = -1;
  TokenId tool_open = -1, tool_close = -1;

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

  bool is_eot(TokenId id) const {
    return (im_end >= 0 && id == im_end) || (endoftext >= 0 && id == endoftext);
  }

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
        valid = parse_json_tool_call(body, &fn_name, &args_json);
      }
    }
    if (valid) {
      emit_tool_call(std::move(fn_name), std::move(args_json));
    } else if (closed) {
      warn("tool call body is not valid Nanbeige XML or JSON; kept as content");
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

NanbeigeReplyParser::NanbeigeReplyParser(const Tokenizer& tokenizer, const ParseOptions& options)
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

NanbeigeReplyParser::~NanbeigeReplyParser() = default;

std::vector<ChatDelta> NanbeigeReplyParser::feed(TokenId id) {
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

std::vector<ChatDelta> NanbeigeReplyParser::finish() {
  std::vector<ChatDelta> out;
  s_->out = &out;
  s_->finish();
  return out;
}

}  // namespace text
}  // namespace ts
