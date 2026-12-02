#include "support/stub_text.h"

#include <cstring>
#include <map>
#include <memory>

#include "engine/mock_engine.h"
#include "server/json.h"
#include "text/chat.h"

namespace ts {
namespace stub {

namespace {

struct Vocab {
  std::string bytes[256];
  std::map<text::TokenId, std::string> pieces;    // mock reply pieces
  std::map<text::TokenId, std::string> specials;  // control tokens
  std::map<std::string, text::TokenId, std::less<>> special_ids;

  Vocab() {
    for (int i = 0; i < 256; ++i) bytes[i] = std::string(1, static_cast<char>(i));
    for (text::TokenId id = 1000;; ++id) {
      std::string t = engine::MockEngine::token_text(id);
      if (t.empty()) break;
      pieces[id] = t;
    }
    const std::pair<text::TokenId, const char*> names[] = {
        {199999, "<|endoftext|>"},       {200000, "<|message_user|>"},       {200001, "<|message_model|>"},
        {200002, "<|message_system|>"},  {200003, "<|message_tool|>"},       {200004, "<|content_text|>"},
        {200005, "<|content_image|>"},   {200006, "<|content_model_end_sampling|>"},
        {200008, "<|content_thinking|>"}, {200010, "<|end_message|>"},      {200022, "<|content_tool_error|>"},
        {200024, "<|content_xml|>"},     {200049, "<|content_invoke_tool_json|>"},
        {200054, "<|unused_200054|>"},   {200057, "<|content_invoke_tool_text|>"}};
    for (const auto& n : names) {
      specials[n.first] = n.second;
      special_ids[n.second] = n.first;
    }
  }
};

const Vocab& vocab() {
  static const Vocab v;
  return v;
}

// Length of a trailing incomplete (but so far valid) UTF-8 sequence in s, 0..3.
size_t incomplete_tail(const std::string& s) {
  const size_t n = s.size();
  for (size_t k = 1; k <= 3 && k <= n; ++k) {
    const unsigned char c = static_cast<unsigned char>(s[n - k]);
    if ((c & 0xC0) == 0x80) continue;  // continuation: look further back
    size_t want = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
    return want > k ? k : 0;
  }
  return 0;
}

uint64_t splitmix(uint64_t* state) {
  uint64_t z = (*state += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

}  // namespace

void append_bytes(std::string_view text, std::vector<text::TokenId>* out) {
  for (char c : text) out->push_back(static_cast<unsigned char>(c));
}

std::vector<text::TokenId> StubTokenizer::encode(std::string_view text, const text::EncodeOptions& options) const {
  std::vector<text::TokenId> out;
  size_t i = 0;
  while (i < text.size()) {
    if (options.allow_special && text.compare(i, 2, "<|") == 0) {
      const size_t end = text.find("|>", i + 2);
      if (end != std::string_view::npos) {
        auto it = vocab().special_ids.find(text.substr(i, end + 2 - i));
        if (it != vocab().special_ids.end()) {
          out.push_back(it->second);
          i = end + 2;
          continue;
        }
      }
    }
    out.push_back(static_cast<unsigned char>(text[i]));
    ++i;
  }
  return out;
}

std::string StubTokenizer::decode(Span<const text::TokenId> ids, const text::DecodeOptions& options) const {
  std::string raw;
  for (text::TokenId id : ids) {
    if (options.skip_special && is_special(id)) continue;
    raw += std::string(token_bytes(id));
  }
  return json::sanitize_utf8(raw);
}

std::string_view StubTokenizer::token_bytes(text::TokenId id) const {
  const Vocab& v = vocab();
  if (id >= 0 && id < 256) return v.bytes[id];
  auto p = v.pieces.find(id);
  if (p != v.pieces.end()) return p->second;
  auto s = v.specials.find(id);
  if (s != v.specials.end()) return s->second;
  return std::string_view();
}

std::optional<text::TokenId> StubTokenizer::special_token_id(std::string_view name) const {
  auto it = vocab().special_ids.find(name);
  if (it == vocab().special_ids.end()) return std::nullopt;
  return it->second;
}

bool StubTokenizer::is_special(text::TokenId id) const { return vocab().specials.count(id) != 0; }

std::vector<text::TokenId> tool_call_script(const std::string& name, const std::string& args_json) {
  std::vector<text::TokenId> s = {kMessageModel, kContentThinking};
  append_bytes("Calling the tool.", &s);
  s.push_back(kEndMessage);
  s.push_back(kMessageModel);
  append_bytes(name, &s);
  s.push_back(kInvokeToolJson);
  append_bytes("{\"name\":" + json::quote(name) + ",\"args\":" + args_json + "}", &s);
  s.push_back(kEndMessage);
  s.push_back(kEndSampling);
  return s;
}

std::vector<text::TokenId> text_script(const std::string& text) {
  std::vector<text::TokenId> s = {kMessageModel, kContentText};
  append_bytes(text, &s);
  s.push_back(kEndMessage);
  s.push_back(kEndSampling);
  return s;
}

std::string fake_png(uint32_t width, uint32_t height) {
  std::string png("\x89PNG\r\n\x1a\n", 8);
  png += std::string("\0\0\0\x0d", 4);
  png += "IHDR";
  for (uint32_t v : {width, height})
    for (int shift = 24; shift >= 0; shift -= 8) png.push_back(static_cast<char>((v >> shift) & 0xFF));
  png += std::string("\x08\x02\0\0\0", 5);  // 8-bit RGB
  png += std::string("\0\0\0\0", 4);        // CRC (not checked by the stub)
  return png;
}

}  // namespace stub

// ---- text:: definitions (stubs) ----------------------------------------------------------------

namespace text {

int image_token_count(uint32_t width, uint32_t height) {
  return static_cast<int>(((height + 39) / 40) * ((width + 39) / 40));
}

Result<std::string> render(const std::vector<Message>&, const std::vector<ToolDef>&, const RenderOptions&) {
  return unimplemented("stub: render() is not provided; use render_tokens()");
}

Result<std::vector<TokenId>> render_tokens(const std::vector<Message>& messages, const std::vector<ToolDef>& tools,
                                           const RenderOptions& options, const Tokenizer&) {
  std::vector<TokenId> out;
  auto segment = [&](TokenId header, const std::string& name, TokenId kind, const std::string& body) {
    out.push_back(header);
    stub::append_bytes(name, &out);
    out.push_back(kind);
    stub::append_bytes(body, &out);
    out.push_back(stub::kEndMessage);
  };
  if (!tools.empty()) {
    std::string decl = "[";
    for (size_t i = 0; i < tools.size(); ++i) {
      if (i) decl += ",";
      decl += "{\"name\":" + json::quote(tools[i].name) + ",\"description\":" + json::quote(tools[i].description) +
              ",\"parameters\":" + (tools[i].parameters_json.empty() ? "{}" : tools[i].parameters_json) + "}";
    }
    decl += "]";
    segment(stub::kMessageSystem, "tool_declare", stub::kContentXml, decl);
  }
  std::string effort = "0.9";  // the real template's numbers
  if (options.reasoning_effort_number) {
    const double e = *options.reasoning_effort_number;
    if (!(e >= 0 && e <= 0.99)) return invalid_argument("reasoning effort out of range");
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%g", e);
    effort = buf;
  } else if (!options.reasoning_effort.empty()) {
    static const std::pair<const char*, const char*> kLevels[] = {{"none", "0"},    {"minimal", "0.1"}, {"low", "0.2"},
                                                                  {"medium", "0.7"}, {"high", "0.9"},  {"xhigh", "0.99"},
                                                                  {"max", "0.99"}};
    bool found = false;
    for (const auto& l : kLevels)
      if (options.reasoning_effort == l.first) {
        effort = l.second;
        found = true;
      }
    if (!found) return invalid_argument("unknown reasoning effort '%s'", options.reasoning_effort.c_str());
  }
  segment(stub::kMessageSystem, "", stub::kContentText, "Thinking effort level: " + effort);

  size_t image_parts = 0;
  for (const Message& m : messages) {
    const TokenId header = m.role == Role::kUser ? stub::kMessageUser
                           : m.role == Role::kSystem ? stub::kMessageSystem
                           : m.role == Role::kTool ? stub::kMessageTool
                                                   : stub::kMessageModel;
    if (m.role == Role::kAssistant) {
      if (!m.reasoning_content.empty()) segment(header, "", stub::kContentThinking, m.reasoning_content);
      if (m.has_content && !m.content.empty()) segment(header, "", stub::kContentText, m.content);
      for (const ToolCall& c : m.tool_calls)
        segment(header, c.name, stub::kInvokeToolJson, "{\"name\":" + json::quote(c.name) + ",\"args\":" + c.arguments_json + "}");
      out.push_back(stub::kEndSampling);
      continue;
    }
    if (!m.content_is_parts) {
      segment(header, m.name, stub::kContentText, m.has_content ? m.content : std::string());
      continue;
    }
    for (const ContentPart& p : m.parts) {
      if (p.type == ContentPart::Type::kText) {
        segment(header, m.name, stub::kContentText, p.text);
      } else {
        if (m.role != Role::kUser) return invalid_argument("images are only allowed in user messages");
        if (image_parts >= options.image_token_counts.size())
          return invalid_argument("image_token_counts has %zu entries, but there are more image parts",
                                  options.image_token_counts.size());
        out.push_back(header);
        out.push_back(200005);
        for (int k = 0; k < options.image_token_counts[image_parts]; ++k) out.push_back(stub::kImagePlaceholder);
        out.push_back(stub::kEndMessage);
        ++image_parts;
      }
    }
  }
  if (image_parts != options.image_token_counts.size())
    return invalid_argument("image_token_counts has %zu entries for %zu image parts", options.image_token_counts.size(),
                            image_parts);
  return out;
}

struct ResponseParser::State {
  enum class Seg { kNone, kHeader, kText, kThinking, kToolJson, kDone };
  Seg seg = Seg::kNone;
  std::string name;     // header name text
  std::string pending;  // incomplete UTF-8 of the current text segment
  std::string body;     // tool-call body
  int next_tool = 0;
  uint64_t rng = 0;

  void emit_text(ParsedResponse* result, const ParseOptions& opt, bool reasoning, const std::string& bytes,
                 bool final_flush, std::vector<ChatDelta>* out) {
    pending += bytes;
    const size_t keep = final_flush ? 0 : stub::incomplete_tail(pending);
    std::string ready = json::sanitize_utf8(pending.substr(0, pending.size() - keep));
    pending.erase(0, pending.size() - keep);
    if (ready.empty()) return;
    ChatDelta d;
    d.text = ready;
    if (reasoning) {
      if (!opt.include_reasoning) return;
      result->reasoning_content += ready;
      d.kind = ChatDelta::Kind::kReasoning;
    } else {
      result->content += ready;
      d.kind = ChatDelta::Kind::kContent;
    }
    out->push_back(d);
  }

  void close_segment(ParsedResponse* result, const ParseOptions& opt, std::vector<ChatDelta>* out) {
    if (seg == Seg::kText || seg == Seg::kThinking || seg == Seg::kNone) {
      emit_text(result, opt, seg == Seg::kThinking, std::string(), true, out);
    } else if (seg == Seg::kToolJson) {
      auto parsed = json::parse(body);
      const json::Value* fname = parsed.is_ok() ? parsed->find("name") : nullptr;
      const json::Value* args = parsed.is_ok() ? parsed->find("args") : nullptr;
      if (!fname || !fname->is_string() || !args || !args->is_object()) {
        result->warnings.push_back("tool call body is not {name, args}");
        result->content += body;
        ChatDelta d;
        d.kind = ChatDelta::Kind::kContent;
        d.text = body;
        out->push_back(d);
      } else {
        const int index = next_tool++;
        ChatDelta begin;
        begin.kind = ChatDelta::Kind::kToolCallBegin;
        begin.tool_index = index;
        begin.tool_id = opt.tool_id_prefix;
        static const char kAlnum[] = "abcdefghijklmnopqrstuvwxyz0123456789";
        for (int k = 0; k < 24; ++k) begin.tool_id.push_back(kAlnum[stub::splitmix(&rng) % 36]);
        begin.tool_name = fname->as_string();
        out->push_back(begin);
        const std::string a = json::serialize(*args);
        // Stream the arguments in small pieces, as the real parser does while text arrives.
        for (size_t i = 0; i < a.size(); i += 7) {
          ChatDelta d;
          d.kind = ChatDelta::Kind::kToolCallArgs;
          d.tool_index = index;
          d.text = a.substr(i, 7);
          out->push_back(d);
        }
        ChatDelta end;
        end.kind = ChatDelta::Kind::kToolCallEnd;
        end.tool_index = index;
        out->push_back(end);
        result->tool_calls.push_back(ToolCall{begin.tool_id, begin.tool_name, a});
      }
      body.clear();
    }
    pending.clear();
    name.clear();
  }
};

ResponseParser::ResponseParser(const Tokenizer& tokenizer, const ParseOptions& options)
    : tokenizer_(tokenizer), options_(options), state_(std::make_shared<State>()) {
  state_->rng = options.tool_id_seed;
}

std::vector<ChatDelta> ResponseParser::feed(TokenId id) {
  using Seg = State::Seg;
  State& st = *state_;
  std::vector<ChatDelta> out;
  if (st.seg == Seg::kDone) return out;
  if (tokenizer_.is_special(id)) {
    switch (id) {
      case stub::kMessageModel:
        st.close_segment(&result_, options_, &out);
        st.seg = Seg::kHeader;
        break;
      case stub::kContentText:
      case 200022:
      case 200057:
        if (st.seg != Seg::kHeader) st.close_segment(&result_, options_, &out);
        st.seg = Seg::kText;
        st.name.clear();
        break;
      case stub::kContentThinking:
        if (st.seg != Seg::kHeader) st.close_segment(&result_, options_, &out);
        st.seg = Seg::kThinking;
        st.name.clear();
        break;
      case stub::kInvokeToolJson:
        if (st.seg != Seg::kHeader) st.close_segment(&result_, options_, &out);
        st.seg = Seg::kToolJson;
        break;
      case stub::kEndMessage:
        st.close_segment(&result_, options_, &out);
        st.seg = Seg::kNone;
        break;
      case stub::kEndSampling:
      case 199999:
        st.close_segment(&result_, options_, &out);
        st.seg = Seg::kDone;
        break;
      default:
        break;  // other control tokens carry no text
    }
    return out;
  }
  const std::string bytes(tokenizer_.token_bytes(id));
  switch (st.seg) {
    case Seg::kHeader: st.name += bytes; break;
    case Seg::kToolJson: st.body += bytes; break;
    case Seg::kThinking: st.emit_text(&result_, options_, true, bytes, false, &out); break;
    case Seg::kText:
    case Seg::kNone: st.emit_text(&result_, options_, false, bytes, false, &out); break;
    case Seg::kDone: break;
  }
  return out;
}

std::vector<ChatDelta> ResponseParser::finish() {
  std::vector<ChatDelta> out;
  State& st = *state_;
  if (st.seg != State::Seg::kDone) st.close_segment(&result_, options_, &out);
  st.seg = State::Seg::kDone;
  return out;
}

StreamingDecoder::StreamingDecoder(const Tokenizer& tokenizer, const DecodeOptions& options)
    : tokenizer_(tokenizer), options_(options) {}

std::string StreamingDecoder::push(TokenId id) {
  if (tokenizer_.is_special(id)) {
    std::string out = json::sanitize_utf8(pending_);
    pending_.clear();
    if (!options_.skip_special) out += std::string(tokenizer_.token_bytes(id));
    return out;
  }
  pending_ += std::string(tokenizer_.token_bytes(id));
  const size_t keep = stub::incomplete_tail(pending_);
  std::string ready = json::sanitize_utf8(pending_.substr(0, pending_.size() - keep));
  pending_.erase(0, pending_.size() - keep);
  return ready;
}

std::string StreamingDecoder::flush() {
  std::string out = json::sanitize_utf8(pending_);
  pending_.clear();
  return out;
}

void StreamingDecoder::reset() { pending_.clear(); }

StopStringMatcher::StopStringMatcher(std::vector<std::string> stops) : stops_(std::move(stops)) {}

StopStringMatcher::Output StopStringMatcher::push(std::string_view text) {
  Output out;
  if (stopped_) {
    out.stopped = true;
    return out;
  }
  held_.append(text.data(), text.size());
  size_t best = std::string::npos;
  int which = -1;
  for (size_t i = 0; i < stops_.size(); ++i) {
    const size_t at = held_.find(stops_[i]);
    if (at != std::string::npos && at < best) {
      best = at;
      which = static_cast<int>(i);
    }
  }
  if (which >= 0) {
    out.text = held_.substr(0, best);
    out.stopped = true;
    out.stop_index = which;
    stopped_ = true;
    held_.clear();
    return out;
  }
  // Hold back the longest suffix that is a prefix of some stop string.
  size_t hold = 0;
  for (const std::string& s : stops_) {
    for (size_t k = std::min(s.size() - 1, held_.size()); k > hold; --k) {
      if (held_.compare(held_.size() - k, k, s, 0, k) == 0) {
        hold = k;
        break;
      }
    }
  }
  out.text = held_.substr(0, held_.size() - hold);
  held_.erase(0, held_.size() - hold);
  return out;
}

std::string StopStringMatcher::flush() {
  std::string out;
  out.swap(held_);
  return out;
}

}  // namespace text

}  // namespace ts
