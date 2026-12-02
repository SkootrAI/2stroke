#include "text/gemma4_chat.h"

#include <algorithm>
#include <cmath>
#include <random>

#include "engine/reply_format.h"
#include "text/template_json.h"

namespace ts {
namespace text {
namespace {

const engine::ReplyFormat& ids() {
  static const engine::ReplyFormat f = engine::gemma4_reply_format();
  return f;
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

std::string trim_ws(std::string_view s) {
  size_t a = 0;
  while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r')) ++a;
  size_t b = s.size();
  while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\n' || s[b - 1] == '\r')) --b;
  return std::string(s.substr(a, b - a));
}

Result<std::string> content_of(const Message& m) {
  if (!m.has_content) return std::string();
  if (!m.content_is_parts) return m.content;
  std::string s;
  for (const ContentPart& p : m.parts) {
    if (p.type == ContentPart::Type::kText) s += p.text;
  }
  return s;
}

void write_gemma_value(const tjson::Value& v, std::string* out) {
  if (v.type == tjson::Type::kString) {
    *out += "<|\"|>";
    *out += v.str;
    *out += "<|\"|>";
  } else if (v.type == tjson::Type::kArray) {
    *out += '[';
    for (size_t i = 0; i < v.array.size(); ++i) {
      if (i) *out += ',';
      write_gemma_value(v.array[i], out);
    }
    *out += ']';
  } else if (v.type == tjson::Type::kObject) {
    *out += '{';
    for (size_t i = 0; i < v.object.size(); ++i) {
      if (i) *out += ',';
      *out += v.object[i].first;
      *out += ':';
      write_gemma_value(v.object[i].second, out);
    }
    *out += '}';
  } else {
    tjson::write(v, tjson::SortKeys::kNone, out);
  }
}

Result<std::string> tool_declaration(const ToolDef& t) {
  if (t.name.empty()) return invalid_argument("a tool has no name");
  std::string s = "declaration:" + t.name + "{";
  bool comma = false;
  if (!t.description.empty()) {
    s += "description:<|\"|>" + t.description + "<|\"|>";
    comma = true;
  }
  if (!t.parameters_json.empty()) {
    auto v = tjson::parse(t.parameters_json);
    if (!v.is_ok()) return v.status().with_context("tool parameters");
    if (comma) s += ',';
    s += "parameters:";
    write_gemma_value(*v, &s);
  }
  s += '}';
  return s;
}

std::string random_call_id(uint64_t* rng) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string s = "call_";
  for (int i = 0; i < 16; ++i) {
    *rng = *rng * 6364136223846793005ULL + 1442695040888963407ULL;
    s += kHex[(*rng >> 60) & 0xf];
  }
  return s;
}

}  // namespace

Result<RenderedPrompt> Gemma4ChatFormat::render(const std::vector<Message>& messages, const std::vector<ToolDef>& tools,
                                                const RenderOptions& options, const Tokenizer& tokenizer) const {
  if (messages.empty()) return invalid_argument("there are no messages");
  size_t total_img_parts = 0;
  for (const Message& m : messages) {
    if (!m.content_is_parts) continue;
    for (const ContentPart& p : m.parts) {
      if (p.type == ContentPart::Type::kImage) ++total_img_parts;
    }
  }
  if (total_img_parts != options.image_token_counts.size()) {
    return invalid_argument("%zu image parts but %zu image token counts", total_img_parts,
                            options.image_token_counts.size());
  }

  size_t next_image = 0;
  Builder b;
  b.markup("<bos>");

  size_t start_idx = 0;
  const bool has_system = messages[0].role == Role::kSystem;
  if (options.thinking || !tools.empty() || has_system) {
    b.markup("<|turn>system\n");
    if (options.thinking) b.markup("<|think|>\n");
    if (has_system) {
      TS_ASSIGN_OR_RETURN(std::string sys, content_of(messages[0]));
      b.text(trim_ws(sys));
      start_idx = 1;
    }
    for (const ToolDef& td : tools) {
      TS_ASSIGN_OR_RETURN(std::string decl, tool_declaration(td));
      b.markup("<|tool>");
      b.text(decl);
      b.markup("<tool|>");
    }
    b.markup("<turn|>\n");
  }

  for (size_t i = start_idx; i < messages.size(); ++i) {
    const Message& m = messages[i];
    if (m.role == Role::kTool) {
      TS_ASSIGN_OR_RETURN(std::string body, content_of(m));
      b.markup("<|tool_response>");
      b.text("response:" + (m.name.empty() ? std::string("unknown") : m.name) + "{result:<|\"|>" + body + "<|\"|>}");
      b.markup("<tool_response|>");
      continue;
    }
    const char* role_str = (m.role == Role::kAssistant) ? "model" : (m.role == Role::kSystem ? "system" : "user");
    b.markup("<|turn>");
    b.markup(role_str);
    b.markup("\n");

    if (m.role == Role::kAssistant && !m.tool_calls.empty()) {
      for (const ToolCall& tc : m.tool_calls) {
        b.markup("<|tool_call>");
        b.text("call:" + tc.name + "{" + tc.arguments_json + "}");
        b.markup("<tool_call|>");
      }
    }

    if (m.content_is_parts) {
      for (const ContentPart& p : m.parts) {
        if (p.type == ContentPart::Type::kImage) {
          const int count = options.image_token_counts[next_image++];
          b.markup("<|image>");
          for (int k = 0; k < count; ++k) b.markup("<|image|>");
          b.markup("<image|>");
        } else if (p.type == ContentPart::Type::kText) {
          b.text(p.text);
        }
      }
    } else if (m.has_content && !m.content.empty()) {
      b.text(m.content);
    }
    b.markup("<turn|>\n");
  }

  const size_t cut = b.size();
  b.markup("<|turn>model\n");
  RenderedPrompt out;
  if (!options.thinking) {
    b.markup("<|channel>thought\n<channel|>");
    out.start = engine::ReplyStart::kAnswer;
  } else {
    out.start = engine::ReplyStart::kFormat;
  }
  out.ids = b.encode(tokenizer, cut, &out.stable_prefix);
  return out;
}

std::unique_ptr<ReplyParser> Gemma4ChatFormat::make_parser(const Tokenizer& tokenizer,
                                                           const ParseOptions& options) const {
  return std::make_unique<Gemma4ReplyParser>(tokenizer, options);
}

std::vector<TokenId> Gemma4ChatFormat::tool_name_ids(const Tokenizer& tokenizer, const std::string& name) const {
  EncodeOptions plain;
  plain.allow_special = false;
  return tokenizer.encode(name, plain);
}

bool Gemma4ChatFormat::is_markup(const Tokenizer& tokenizer, TokenId id) const {
  const auto& f = ids();
  if (f.is_end_of_turn(id) || id == f.think_open || id == f.think_close || id == f.tool_open || id == f.tool_close)
    return true;
  return tokenizer.is_special(id);
}

const EffortRules& Gemma4ChatFormat::effort_rules() const {
  static const EffortRules rules = [] {
    EffortRules r;
    r.levels = {{"none", 0.0}, {"high", 0.9}};
    r.off = "none";
    r.default_level = "high";
    r.max_number = 0.99;
    r.max_number_text = "0.99";
    return r;
  }();
  return rules;
}

int Gemma4ChatFormat::image_token_count(uint32_t width, uint32_t height) const {
  constexpr int kFactor = 48;  // patch_size (16) * pooling_kernel_size (3)
  constexpr int kMaxSoft = 280;
  const double max_px = static_cast<double>(kMaxSoft) * kFactor * kFactor;
  double w = std::max(1.0, static_cast<double>(width));
  double h = std::max(1.0, static_cast<double>(height));
  int h_bar = std::max(kFactor, static_cast<int>(std::llround(h / kFactor)) * kFactor);
  int w_bar = std::max(kFactor, static_cast<int>(std::llround(w / kFactor)) * kFactor);
  if (static_cast<double>(h_bar) * w_bar > max_px) {
    const double beta = std::sqrt((h * w) / max_px);
    h_bar = std::max(kFactor, static_cast<int>(std::floor(h / beta / kFactor)) * kFactor);
    w_bar = std::max(kFactor, static_cast<int>(std::floor(w / beta / kFactor)) * kFactor);
  }
  while ((h_bar / kFactor) * (w_bar / kFactor) > kMaxSoft) {
    if (h_bar >= w_bar && h_bar > kFactor) h_bar -= kFactor;
    else if (w_bar > kFactor) w_bar -= kFactor;
    else break;
  }
  return (h_bar / kFactor) * (w_bar / kFactor);
}

Status Gemma4ChatFormat::check_tokenizer(const Tokenizer& tokenizer) const {
  const struct {
    const char* tok;
    TokenId want;
  } req[] = {
      {"<eos>", 1}, {"<bos>", 2}, {"<|channel>", 100}, {"<channel|>", 101}, {"<|turn>", 105}, {"<turn|>", 106},
  };
  for (const auto& r : req) {
    const auto got = tokenizer.special_token_id(r.tok);
    if (got != std::optional<TokenId>(r.want)) {
      return invalid_argument("gemma4 tokenizer: expected %s to have id %d, got %d", r.tok, r.want, got.value_or(-1));
    }
  }
  return Status::ok();
}

const ChatFormat& gemma4_chat_format() {
  static const Gemma4ChatFormat format;
  return format;
}

// ---- Gemma4ReplyParser -----------------------------------------------------------------------------

struct Gemma4ReplyParser::State {
  enum class Mode { kStart, kChannelHeader, kThink, kAnswer, kTool, kDone };
  const Tokenizer& tokenizer;
  StreamingDecoder decoder;
  TokenId turn_end = 106;
  TokenId eos = 1;
  TokenId tool_resp = 50;
  TokenId channel_open = 100;
  TokenId channel_close = 101;
  TokenId tool_open = 48;
  TokenId tool_close = 49;
  Mode mode = Mode::kStart;
  bool thought = false;
  bool skip_leading_lf = false;
  std::string header_buf;
  std::string tool_buf;
  ParsedResponse* result = nullptr;
  std::vector<ChatDelta>* out = nullptr;
  uint64_t rng = 0;

  explicit State(const Tokenizer& t) : tokenizer(t), decoder(t) {}

  bool is_eot(TokenId id) const { return id == turn_end || id == eos || id == tool_resp; }

  void emit_text(std::string s) {
    if (s.empty()) return;
    if (mode == Mode::kThink) {
      if (skip_leading_lf) {
        size_t i = 0;
        while (i < s.size() && s[i] == '\n') ++i;
        s.erase(0, i);
        if (!s.empty()) skip_leading_lf = false;
      }
      if (s.empty()) return;
      result->reasoning_content += s;
      ChatDelta d;
      d.kind = ChatDelta::Kind::kReasoning;
      d.text = std::move(s);
      out->push_back(std::move(d));
    } else {
      if (skip_leading_lf) {
        size_t i = 0;
        while (i < s.size() && s[i] == '\n') ++i;
        s.erase(0, i);
        if (!s.empty()) skip_leading_lf = false;
      }
      if (s.empty()) return;
      result->content += s;
      ChatDelta d;
      d.kind = ChatDelta::Kind::kContent;
      d.text = std::move(s);
      out->push_back(std::move(d));
    }
  }

  void close_tool() {
    std::string raw = std::move(tool_buf);
    tool_buf.clear();
    // Parse "call:name{args}" best-effort.
    if (raw.compare(0, 5, "call:") == 0) {
      const size_t brace = raw.find('{', 5);
      if (brace != std::string::npos && !raw.empty() && raw.back() == '}') {
        ToolCall tc;
        tc.id = random_call_id(&rng);
        tc.name = raw.substr(5, brace - 5);
        tc.arguments_json = raw.substr(brace, raw.size() - brace);
        const int idx = static_cast<int>(result->tool_calls.size());
        result->tool_calls.push_back(tc);
        ChatDelta b;
        b.kind = ChatDelta::Kind::kToolCallBegin;
        b.tool_index = idx;
        b.tool_id = tc.id;
        b.tool_name = tc.name;
        out->push_back(std::move(b));
        ChatDelta a;
        a.kind = ChatDelta::Kind::kToolCallArgs;
        a.tool_index = idx;
        a.text = tc.arguments_json;
        out->push_back(std::move(a));
        ChatDelta e;
        e.kind = ChatDelta::Kind::kToolCallEnd;
        e.tool_index = idx;
        out->push_back(std::move(e));
        mode = Mode::kAnswer;
        return;
      }
    }
    mode = Mode::kAnswer;
    emit_text(raw);
  }

  void finish() {
    if (mode == Mode::kDone) return;
    std::string tail = decoder.flush();
    if (!tail.empty()) {
      if (mode == Mode::kTool) tool_buf += tail;
      else if (mode == Mode::kChannelHeader) header_buf += tail;
      else emit_text(std::move(tail));
    }
    if (mode == Mode::kTool && !tool_buf.empty()) close_tool();
    mode = Mode::kDone;
  }
};

Gemma4ReplyParser::Gemma4ReplyParser(const Tokenizer& tokenizer, const ParseOptions& options)
    : s_(std::make_unique<State>(tokenizer)) {
  s_->turn_end = tokenizer.special_token_id("<turn|>").value_or(106);
  s_->eos = tokenizer.special_token_id("<eos>").value_or(1);
  s_->tool_resp = tokenizer.special_token_id("<|tool_response>").value_or(50);
  s_->channel_open = tokenizer.special_token_id("<|channel>").value_or(100);
  s_->channel_close = tokenizer.special_token_id("<channel|>").value_or(101);
  s_->tool_open = tokenizer.special_token_id("<|tool_call>").value_or(48);
  s_->tool_close = tokenizer.special_token_id("<tool_call|>").value_or(49);
  s_->result = &result_;
  s_->rng = options.tool_id_seed != 0 ? options.tool_id_seed
                                      : (static_cast<uint64_t>(std::random_device{}()) << 32) ^ std::random_device{}();
  if (options.start == engine::ReplyStart::kAnswer) {
    s_->mode = State::Mode::kAnswer;
    s_->thought = true;
  } else if (options.start == engine::ReplyStart::kThinking) {
    s_->mode = State::Mode::kThink;
    s_->thought = true;
    s_->skip_leading_lf = true;
  }
}

Gemma4ReplyParser::~Gemma4ReplyParser() = default;

std::vector<ChatDelta> Gemma4ReplyParser::feed(TokenId id) {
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
      s.close_tool();
      return out;
    }
    s.tool_buf += s.decoder.push(id);
    return out;
  }
  if (s.mode == Mode::kThink || s.mode == Mode::kChannelHeader) {
    if (id == s.channel_close) {
      s.header_buf.clear();
      s.mode = Mode::kAnswer;
      s.skip_leading_lf = true;
      return out;
    }
    std::string piece = s.decoder.push(id);
    if (s.mode == Mode::kChannelHeader) {
      s.header_buf += piece;
      const size_t nl = s.header_buf.find('\n');
      if (nl != std::string::npos) {
        std::string rest = s.header_buf.substr(nl + 1);
        s.header_buf.clear();
        s.mode = Mode::kThink;
        if (!rest.empty()) s.emit_text(std::move(rest));
      }
      return out;
    }
    s.emit_text(std::move(piece));
    return out;
  }
  if (id == s.channel_open && !s.thought) {
    s.thought = true;
    s.header_buf.clear();
    s.mode = Mode::kChannelHeader;
    return out;
  }
  if (id == s.tool_open) {
    s.tool_buf.clear();
    s.mode = Mode::kTool;
    return out;
  }
  if (s.mode == Mode::kStart) s.mode = Mode::kAnswer;
  s.emit_text(s.decoder.push(id));
  return out;
}

std::vector<ChatDelta> Gemma4ReplyParser::finish() {
  std::vector<ChatDelta> out;
  s_->out = &out;
  s_->finish();
  return out;
}

}  // namespace text
}  // namespace ts
