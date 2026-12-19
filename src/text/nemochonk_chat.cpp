#include "text/nemochonk_chat.h"

#include <algorithm>
#include <cmath>
#include <random>

#include "engine/reply_format.h"
#include "text/template_json.h"

namespace ts {
namespace text {
namespace {

constexpr uint32_t kMaxImageSize = 1540;
constexpr uint32_t kEffectivePatch = 28;  // patch_size (14) * spatial_merge_size (2)

const engine::ReplyFormat& ids() {
  static const engine::ReplyFormat f = engine::nemochonk_reply_format();
  return f;
}

bool is_ascii_space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; }

std::string_view trim_ws(std::string_view s) {
  while (!s.empty() && is_ascii_space(s.front())) s.remove_prefix(1);
  while (!s.empty() && is_ascii_space(s.back())) s.remove_suffix(1);
  return s;
}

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

// Maps RenderOptions to NemoChonk's reasoning_effort setting ("low", "high", "max"), or nullptr to omit.
const char* resolve_nemochonk_effort(const RenderOptions& options) {
  if (!options.thinking) return nullptr;
  const std::string_view e = trim_ws(options.reasoning_effort);
  if (e == "none" || e == "off") return nullptr;
  if (e == "minimal" || e == "low") return "low";
  if (e == "medium" || e == "high") return "high";
  if (e == "xhigh" || e == "max") return "max";
  if (options.reasoning_effort_number) {
    const double v = *options.reasoning_effort_number;
    if (v <= 0.0) return nullptr;
    if (v <= 0.35) return "low";
    if (v >= 0.85) return "max";
    return "high";
  }
  return "high";
}

}  // namespace

NemoChonkImageGrid nemochonk_image_grid(uint32_t width, uint32_t height) {
  if (width == 0 || height == 0) return {};
  uint32_t w_p = width;
  uint32_t h_p = height;
  if (w_p > kMaxImageSize || h_p > kMaxImageSize) {
    const double ratio = std::max(static_cast<double>(w_p) / kMaxImageSize, static_cast<double>(h_p) / kMaxImageSize);
    w_p = std::max<uint32_t>(1, static_cast<uint32_t>(std::floor(w_p / ratio)));
    h_p = std::max<uint32_t>(1, static_cast<uint32_t>(std::floor(h_p / ratio)));
  }
  NemoChonkImageGrid g;
  g.w_tok = static_cast<int>((w_p - 1) / kEffectivePatch + 1);
  g.h_tok = static_cast<int>((h_p - 1) / kEffectivePatch + 1);
  return g;
}

std::string nemochonk_image_markup(int w_tok, int h_tok) {
  if (w_tok <= 0 || h_tok <= 0) return {};
  std::string out;
  out.reserve(static_cast<size_t>(h_tok) * (static_cast<size_t>(w_tok) * 5 + 11));
  for (int row = 0; row < h_tok; ++row) {
    for (int col = 0; col < w_tok; ++col) out += "[IMG]";
    out += (row + 1 < h_tok) ? "[IMG_BREAK]" : "[IMG_END]";
  }
  return out;
}

Result<RenderedPrompt> NemoChonkChatFormat::render(const std::vector<Message>& messages,
                                                   const std::vector<ToolDef>& tools, const RenderOptions& options,
                                                   const Tokenizer& tokenizer) const {
  return render(messages, tools, options, tokenizer, Span<const NemoChonkImageGrid>());
}

Result<RenderedPrompt> NemoChonkChatFormat::render(const std::vector<Message>& messages,
                                                   const std::vector<ToolDef>& tools, const RenderOptions& options,
                                                   const Tokenizer& tokenizer,
                                                   Span<const NemoChonkImageGrid> image_grids) const {
  if (messages.empty()) return invalid_argument("there are no messages");

  size_t total_img_parts = 0;
  for (const Message& m : messages) {
    if (!m.content_is_parts) continue;
    for (const ContentPart& p : m.parts)
      if (p.type == ContentPart::Type::kImage) ++total_img_parts;
  }
  const bool use_grids = !image_grids.empty();
  if (use_grids) {
    if (total_img_parts != image_grids.size())
      return invalid_argument("%zu image parts but %zu image grids", total_img_parts, image_grids.size());
  } else if (total_img_parts != options.image_token_counts.size()) {
    return invalid_argument("%zu image parts but %zu image token counts", total_img_parts,
                            options.image_token_counts.size());
  }
  if (total_img_parts > 0 && (!tokenizer.special_token_id("[IMG]") || !tokenizer.special_token_id("[IMG_BREAK]") ||
                              !tokenizer.special_token_id("[IMG_END]"))) {
    return invalid_argument("this model does not accept images");
  }

  const size_t n = messages.size();
  std::vector<std::string> content(n);
  for (size_t i = 0; i < n; ++i) {
    TS_ASSIGN_OR_RETURN(content[i], content_of(messages[i]));
  }

  std::string tools_array_json;
  if (!tools.empty()) {
    tools_array_json = "[";
    for (size_t i = 0; i < tools.size(); ++i) {
      if (i) tools_array_json += ", ";
      TS_ASSIGN_OR_RETURN(std::string tj, tool_json(tools[i]));
      tools_array_json += tj;
    }
    tools_array_json += "]";
  }

  const char* effort = resolve_nemochonk_effort(options);
  const bool preserve_thinking = !options.preserve_thinking || *options.preserve_thinking;

  size_t last_user = 0;
  bool has_user = false;
  for (size_t i = n; i-- > 0;) {
    if (messages[i].role == Role::kUser) {
      last_user = i;
      has_user = true;
      break;
    }
  }

  Builder b;
  b.markup("<s>");

  bool emitted_preamble = false;
  auto emit_preamble = [&]() {
    if (emitted_preamble) return;
    emitted_preamble = true;
    if (!tools_array_json.empty()) {
      b.markup("[AVAILABLE_TOOLS]");
      b.text(tools_array_json);
      b.markup("[/AVAILABLE_TOOLS]");
    }
    if (effort != nullptr) {
      b.markup("[MODEL_SETTINGS]");
      std::string settings = "{\"reasoning_effort\": \"";
      settings += effort;
      settings += "\"}";
      b.text(settings);
      b.markup("[/MODEL_SETTINGS]");
    }
  };

  size_t next_image = 0;
  size_t stable = SIZE_MAX;

  for (size_t i = 0; i < n; ++i) {
    const Message& m = messages[i];
    const size_t begin = b.size();
    switch (m.role) {
      case Role::kSystem:
        b.markup("[SYSTEM_PROMPT]");
        b.text(content[i]);
        b.markup("[/SYSTEM_PROMPT]");
        break;
      case Role::kUser:
        emit_preamble();
        b.markup("[INST]");
        if (m.content_is_parts) {
          for (const ContentPart& p : m.parts) {
            if (p.type == ContentPart::Type::kImage) {
              if (use_grids) {
                const NemoChonkImageGrid g = image_grids[next_image++];
                b.markup(nemochonk_image_markup(g.w_tok, g.h_tok));
              } else {
                const int cnt = options.image_token_counts[next_image++];
                if (cnt > 0) {
                  for (int k = 0; k < cnt; ++k) b.markup("[IMG]");
                  b.markup("[IMG_END]");
                }
              }
            } else {
              b.text(p.text);
            }
          }
        } else {
          b.text(content[i]);
        }
        b.markup("[/INST]");
        break;
      case Role::kAssistant: {
        std::string_view reasoning = m.reasoning_content;
        if (!preserve_thinking && has_user && i < last_user) {
          reasoning = {};
        } else if (!preserve_thinking && !reasoning.empty()) {
          stable = std::min(stable, begin);
        }
        if (!reasoning.empty()) {
          b.markup("[THINK]");
          b.text(reasoning);
          b.markup("[/THINK]");
        }
        if (!content[i].empty()) b.text(content[i]);
        for (const ToolCall& c : m.tool_calls) {
          b.markup("[TOOL_CALLS]");
          b.text(c.name);
          b.markup("[ARGS]");
          const std::string_view args_trimmed = trim_ws(c.arguments_json);
          if (args_trimmed.empty()) {
            b.text("{}");
          } else {
            auto parsed = tjson::parse(args_trimmed);
            if (!parsed.is_ok() || !parsed->is_object())
              return invalid_argument("tool call arguments must be a JSON object");
            b.text(args_trimmed);
          }
        }
        b.markup("</s>");
        break;
      }
      case Role::kTool:
        b.markup("[TOOL_RESULTS]");
        b.text(content[i]);
        b.markup("[/TOOL_RESULTS]");
        break;
    }
  }

  if (!emitted_preamble) emit_preamble();

  const bool force_no_think = (effort == nullptr && messages.back().role != Role::kAssistant);
  if (force_no_think) {
    b.markup("[THINK][/THINK]");
  }

  stable = std::min(stable, b.size());
  RenderedPrompt p;
  p.start = force_no_think ? engine::ReplyStart::kAnswer : engine::ReplyStart::kFormat;
  p.ids = b.encode(tokenizer, stable, &p.stable_prefix);
  return p;
}

std::vector<TokenId> NemoChonkChatFormat::tool_name_ids(const Tokenizer& tokenizer, const std::string& name) const {
  return tokenizer.encode(name, EncodeOptions{false});
}

bool NemoChonkChatFormat::is_markup(const Tokenizer& tokenizer, TokenId id) const {
  if (tokenizer.is_special(id)) return true;
  for (const char* s : {"[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]"})
    if (tokenizer.special_token_id(s) == std::optional<TokenId>(id)) return true;
  return false;
}

const EffortRules& NemoChonkChatFormat::effort_rules() const {
  static const EffortRules rules = [] {
    EffortRules r;
    r.levels = {{"none", 0.0}, {"minimal", 0.25}, {"low", 0.25}, {"medium", 0.75},
                {"high", 0.75}, {"xhigh", 1.0},   {"max", 1.0}};
    r.max_number = 1.0;
    r.max_number_text = "1";
    return r;
  }();
  return rules;
}

int NemoChonkChatFormat::image_token_count(uint32_t width, uint32_t height) const {
  return nemochonk_image_grid(width, height).img_tokens();
}

Status NemoChonkChatFormat::check_tokenizer(const Tokenizer& t) const {
  for (const char* s : {"<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]",
                        "[/TOOL_RESULTS]", "[TOOL_CALLS]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[ARGS]", "[THINK]",
                        "[/THINK]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"}) {
    if (!t.special_token_id(s))
      return invalid_argument("the tokenizer has no %s, which the nemochonk chat format uses", s);
  }
  return Status::ok();
}

std::unique_ptr<ReplyParser> NemoChonkChatFormat::make_parser(const Tokenizer& tokenizer,
                                                              const ParseOptions& options) const {
  return std::make_unique<NemoChonkReplyParser>(tokenizer, options);
}

const ChatFormat& nemochonk_chat_format() {
  static const NemoChonkChatFormat format;
  return format;
}

// ---- reply parser -------------------------------------------------------------------------------

struct NemoChonkReplyParser::State {
  enum class Mode { kAnswer, kThink, kToolName, kToolArgs, kDone };

  const Tokenizer& tokenizer;
  ParseOptions opt;
  ParsedResponse* result = nullptr;
  std::vector<ChatDelta>* out = nullptr;
  TokenId eos = 2;
  TokenId think_open = 34;
  TokenId think_close = 35;
  TokenId tool_open = 9;
  TokenId args_sep = 32;

  Mode mode = Mode::kAnswer;
  bool thought = false;
  StreamingDecoder decoder;

  int next_tool = 0;
  uint64_t rng = 0;
  int cur_tool_idx = -1;
  std::string cur_tool_id;
  std::string tool_name;
  std::string tool_args;
  bool tool_began = false;

  State(const Tokenizer& t, const ParseOptions& o) : tokenizer(t), opt(o), decoder(t) {}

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

  void open_call() {
    const std::string fl = decoder.flush();
    if (!fl.empty()) send(ChatDelta::Kind::kContent, fl);
    mode = Mode::kToolName;
    cur_tool_idx = -1;
    cur_tool_id.clear();
    tool_name.clear();
    tool_args.clear();
    tool_began = false;
  }

  void begin_args() {
    tool_name += decoder.flush();
    const std::string_view trimmed = trim_ws(tool_name);
    tool_name.assign(trimmed.begin(), trimmed.end());
    mode = Mode::kToolArgs;
    if (!tool_name.empty()) {
      cur_tool_idx = next_tool++;
      cur_tool_id = next_id();
      tool_began = true;
      ChatDelta d;
      d.kind = ChatDelta::Kind::kToolCallBegin;
      d.tool_index = cur_tool_idx;
      d.tool_id = cur_tool_id;
      d.tool_name = tool_name;
      out->push_back(std::move(d));
    }
  }

  void close_call(bool ended_cleanly) {
    if (mode == Mode::kToolName) {
      tool_name += decoder.flush();
      warn(ended_cleanly ? "tool call ended before [ARGS]" : "tool call cut off before [ARGS]");
      mode = Mode::kAnswer;
      tool_name.clear();
      tool_args.clear();
      tool_began = false;
      return;
    }
    const std::string fl = decoder.flush();
    if (!fl.empty()) {
      tool_args += fl;
      if (tool_began) {
        ChatDelta d;
        d.kind = ChatDelta::Kind::kToolCallArgs;
        d.tool_index = cur_tool_idx;
        d.text = fl;
        out->push_back(std::move(d));
      }
    }
    bool valid = false;
    if (!tool_name.empty()) {
      const std::string_view trimmed = trim_ws(tool_args);
      auto parsed = tjson::parse(trimmed);
      if (parsed.is_ok() && parsed->is_object()) {
        valid = true;
      }
    }
    if (tool_began) {
      ChatDelta d;
      d.kind = ChatDelta::Kind::kToolCallEnd;
      d.tool_index = cur_tool_idx;
      d.incomplete = !valid;
      out->push_back(std::move(d));
    }
    if (valid) {
      ToolCall call;
      call.id = std::move(cur_tool_id);
      call.name = std::move(tool_name);
      call.arguments_json = std::string(trim_ws(tool_args));
      result->tool_calls.push_back(std::move(call));
    } else if (ended_cleanly) {
      warn("tool call arguments are not a valid JSON object");
    } else {
      warn("tool call cut off before end of turn");
    }
    mode = Mode::kAnswer;
    cur_tool_idx = -1;
    cur_tool_id.clear();
    tool_name.clear();
    tool_args.clear();
    tool_began = false;
  }

  void finish(bool ended_cleanly) {
    if (mode == Mode::kDone) return;
    if (mode == Mode::kToolName || mode == Mode::kToolArgs) {
      close_call(ended_cleanly);
    } else {
      const std::string fl = decoder.flush();
      if (!fl.empty()) {
        send(mode == Mode::kThink ? ChatDelta::Kind::kReasoning : ChatDelta::Kind::kContent, fl);
      }
    }
    mode = Mode::kDone;
  }
};

NemoChonkReplyParser::NemoChonkReplyParser(const Tokenizer& tokenizer, const ParseOptions& options)
    : s_(new State(tokenizer, options)) {
  s_->eos = tokenizer.special_token_id("</s>").value_or(ids().end_of_turn[0]);
  s_->think_open = tokenizer.special_token_id("[THINK]").value_or(ids().think_open);
  s_->think_close = tokenizer.special_token_id("[/THINK]").value_or(ids().think_close);
  s_->tool_open = tokenizer.special_token_id("[TOOL_CALLS]").value_or(ids().tool_open);
  s_->args_sep = tokenizer.special_token_id("[ARGS]").value_or(ids().tool_args);
  s_->result = &result_;
  s_->rng = options.tool_id_seed != 0 ? options.tool_id_seed
                                      : (static_cast<uint64_t>(std::random_device{}()) << 32) ^ std::random_device{}();
  s_->thought = options.start != engine::ReplyStart::kFormat;
  if (options.start == engine::ReplyStart::kThinking) {
    s_->mode = State::Mode::kThink;
  }
}

NemoChonkReplyParser::~NemoChonkReplyParser() = default;

std::vector<ChatDelta> NemoChonkReplyParser::feed(TokenId id) {
  std::vector<ChatDelta> out;
  State& s = *s_;
  s.out = &out;
  using Mode = State::Mode;
  if (s.mode == Mode::kDone) return out;
  if (id == s.eos) {
    s.finish(true);
    return out;
  }
  if (s.mode == Mode::kToolName) {
    if (id == s.args_sep) {
      s.begin_args();
      return out;
    }
    if (id == s.tool_open) {
      s.close_call(true);
      s.open_call();
      return out;
    }
    if (s.tokenizer.is_added(id)) s.warn("unexpected control token " + std::to_string(id));
    s.tool_name += s.decoder.push(id);
    return out;
  }
  if (s.mode == Mode::kToolArgs) {
    if (id == s.tool_open) {
      s.close_call(true);
      s.open_call();
      return out;
    }
    if (s.tokenizer.is_added(id)) s.warn("unexpected control token " + std::to_string(id));
    std::string chunk = s.decoder.push(id);
    if (!chunk.empty()) {
      s.tool_args += chunk;
      if (s.tool_began) {
        ChatDelta d;
        d.kind = ChatDelta::Kind::kToolCallArgs;
        d.tool_index = s.cur_tool_idx;
        d.text = std::move(chunk);
        out.push_back(std::move(d));
      }
    }
    return out;
  }
  if (s.mode == Mode::kThink) {
    if (id == s.think_close) {
      const std::string fl = s.decoder.flush();
      if (!fl.empty()) s.send(ChatDelta::Kind::kReasoning, fl);
      s.mode = Mode::kAnswer;
      return out;
    }
    if (s.tokenizer.is_added(id)) s.warn("unexpected control token " + std::to_string(id));
    s.send(ChatDelta::Kind::kReasoning, s.decoder.push(id));
    return out;
  }
  // Mode::kAnswer
  if (id == s.think_open && !s.thought) {
    const std::string fl = s.decoder.flush();
    if (!fl.empty()) s.send(ChatDelta::Kind::kContent, fl);
    s.thought = true;
    s.mode = Mode::kThink;
    return out;
  }
  if (id == s.tool_open) {
    s.open_call();
    return out;
  }
  if (s.tokenizer.is_added(id)) s.warn("unexpected control token " + std::to_string(id));
  s.send(ChatDelta::Kind::kContent, s.decoder.push(id));
  return out;
}

std::vector<ChatDelta> NemoChonkReplyParser::finish() {
  std::vector<ChatDelta> out;
  s_->out = &out;
  s_->finish(false);
  return out;
}

}  // namespace text
}  // namespace ts
