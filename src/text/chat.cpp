// Chat template renderer for Inkling 2 Mini.
#include "text/chat.h"

#include <cmath>

#include "text/template_json.h"

namespace ts {
namespace text {
namespace {

const char* literal(TokenId id) {
  switch (id) {
    case token::kMessageUser: return "<|message_user|>";
    case token::kMessageModel: return "<|message_model|>";
    case token::kMessageSystem: return "<|message_system|>";
    case token::kMessageTool: return "<|message_tool|>";
    case token::kContentText: return "<|content_text|>";
    case token::kContentImage: return "<|content_image|>";
    case token::kEndSampling: return "<|content_model_end_sampling|>";
    case token::kContentThinking: return "<|content_thinking|>";
    case token::kEndMessage: return "<|end_message|>";
    case token::kContentXml: return "<|content_xml|>";
    case token::kInvokeToolJson: return "<|content_invoke_tool_json|>";
    case token::kImagePlaceholder: return "<|unused_200054|>";
    default: return nullptr;
  }
}
const TokenId kRenderedSpecials[] = {
    token::kMessageUser,  token::kMessageModel,     token::kMessageSystem, token::kMessageTool,
    token::kContentText,  token::kContentImage,     token::kEndSampling,   token::kContentThinking,
    token::kEndMessage,   token::kContentXml,       token::kInvokeToolJson, token::kImagePlaceholder};

// Receives the rendered prompt as control tokens and literal text.
class Sink {
 public:
  virtual ~Sink() = default;
  virtual void special(TokenId id) = 0;
  virtual void text(std::string_view s) = 0;
};

class TextSink final : public Sink {
 public:
  void special(TokenId id) override { out.append(literal(id)); }
  void text(std::string_view s) override { out.append(s); }
  std::string out;
};

// Control tokens become their ids; text is encoded with special-token matching off, so content
// can never turn into a control token or an image slot.
class TokenSink final : public Sink {
 public:
  explicit TokenSink(const Tokenizer& t) : tokenizer_(t) {}
  void special(TokenId id) override {
    flush();
    out.push_back(id);
  }
  void text(std::string_view s) override { pending_.append(s); }
  void flush() {
    if (pending_.empty()) return;
    EncodeOptions opt;
    opt.allow_special = false;
    const std::vector<TokenId> ids = tokenizer_.encode(pending_, opt);
    out.insert(out.end(), ids.begin(), ids.end());
    pending_.clear();
  }
  std::vector<TokenId> out;

 private:
  const Tokenizer& tokenizer_;
  std::string pending_;
};

std::string trim_ascii(const std::string& s) {
  const char* ws = " \t\n\v\f\r";
  const size_t b = s.find_first_not_of(ws);
  if (b == std::string::npos) return "";
  const size_t e = s.find_last_not_of(ws);
  return s.substr(b, e - b + 1);
}

Result<std::string> effort_number_text(const RenderOptions& options) {
  if (options.reasoning_effort_number) {
    const double x = *options.reasoning_effort_number;
    if (std::isnan(x)) return invalid_argument("reasoning_effort must not be NaN");
    if (x < 0.0 || x > 0.99) return invalid_argument("reasoning_effort %g is outside [0, 0.99]", x);
    if (x == 0.0) return std::string("0");  // also -0.0
    return tjson::python_float_repr(x);
  }
  if (options.reasoning_effort.empty()) return std::string("0.9");  // not given
  const std::string key = trim_ascii(options.reasoning_effort);
  static const struct {
    const char* name;
    const char* number;
  } kLevels[] = {{"none", "0"},    {"minimal", "0.1"}, {"low", "0.2"},  {"medium", "0.7"},
                 {"high", "0.9"},  {"xhigh", "0.99"},  {"max", "0.99"}};
  for (const auto& l : kLevels)
    if (key == l.name) return std::string(l.number);
  return invalid_argument("unknown reasoning_effort \"%s\"", options.reasoning_effort.c_str());
}

// Parses a JSON text field. Empty or all-whitespace text counts as missing (null).
Result<tjson::Value> parse_field(const std::string& json_text, const char* what) {
  if (trim_ascii(json_text).empty()) return tjson::Value();
  auto v = tjson::parse(json_text);
  if (!v.is_ok()) return v.status().with_context(what);
  return v;
}

Status tool_declaration(const std::vector<ToolDef>& tools, Sink* sink) {
  std::string body = "[";
  for (size_t i = 0; i < tools.size(); ++i) {
    const ToolDef& t = tools[i];
    if (t.name.empty()) return invalid_argument("tool %zu has no name", i);
    TS_ASSIGN_OR_RETURN(tjson::Value params, parse_field(t.parameters_json, "tool parameters"));
    if (!params.truthy()) {
      params = tjson::Value();
      params.type = tjson::Type::kObject;  // missing or empty -> {}
    }
    // Keys in sorted order: description, name, parameters, type.
    if (i) body += ',';
    body += "{\"description\":";
    tjson::write_string(t.description, &body);
    body += ",\"name\":";
    tjson::write_string(t.name, &body);
    body += ",\"parameters\":";
    tjson::write(params, tjson::SortKeys::kRecursive, &body);
    body += ",\"type\":";
    tjson::write_string(t.type.empty() ? "function" : t.type, &body);
    body += '}';
  }
  body += ']';
  sink->special(token::kMessageSystem);
  sink->text("tool_declare");
  sink->special(token::kContentXml);
  sink->text(body);
  sink->special(token::kEndMessage);
  return Status::ok();
}

Result<std::string> tool_call_body(const ToolCall& call) {
  TS_ASSIGN_OR_RETURN(tjson::Value args, parse_field(call.arguments_json, "tool call arguments"));
  std::string body = "{\"name\":";
  tjson::write_string(call.name, &body);
  body += ",\"args\":";
  if (!args.truthy()) {
    body += "{}";  // any falsy value renders as an empty mapping
  } else if (args.is_string()) {
    return invalid_argument("tool call %s: arguments must be a JSON object, not a JSON string", call.name.c_str());
  } else if (!args.is_object()) {
    return invalid_argument("tool call %s: arguments must be a JSON object", call.name.c_str());
  } else {
    tjson::write(args, tjson::SortKeys::kTopLevel, &body);  // only top-level keys are sorted
  }
  body += '}';
  return body;
}

class Renderer {
 public:
  Renderer(const std::vector<Message>& messages, const std::vector<ToolDef>& tools, const RenderOptions& options,
           Sink* sink)
      : messages_(messages), tools_(tools), options_(options), sink_(sink) {}

  Status run() {
    TS_ASSIGN_OR_RETURN(effort_, effort_number_text(options_));
    TS_RETURN_IF_ERROR(check_images());
    if (!tools_.empty()) TS_RETURN_IF_ERROR(tool_declaration(tools_, sink_));
    bool effort_done = false;
    for (size_t i = 0; i < messages_.size(); ++i) {
      if (!effort_done && messages_[i].role != Role::kSystem) {
        emit_effort();
        effort_done = true;
      }
      TS_RETURN_IF_ERROR(render_message(messages_[i], i));
    }
    if (!effort_done) emit_effort();
    return Status::ok();
  }

 private:
  Status check_images() {
    size_t count = 0;
    for (size_t i = 0; i < messages_.size(); ++i) {
      const Message& m = messages_[i];
      if (!m.has_content || !m.content_is_parts) continue;
      for (const ContentPart& p : m.parts) {
        if (p.type != ContentPart::Type::kImage) continue;
        if (m.role != Role::kUser && m.role != Role::kTool)
          return invalid_argument("message %zu: images are allowed only in user and tool messages", i);
        ++count;
      }
    }
    if (count != options_.image_token_counts.size())
      return invalid_argument("%zu image parts but %zu image token counts", count, options_.image_token_counts.size());
    for (int c : options_.image_token_counts)
      if (c <= 0) return invalid_argument("image token count %d must be positive", c);
    return Status::ok();
  }

  void emit_effort() {
    sink_->special(token::kMessageSystem);
    sink_->special(token::kContentText);
    sink_->text("Thinking effort level: " + effort_);
    sink_->special(token::kEndMessage);
  }

  void header(TokenId role, const std::string& name) {
    sink_->special(role);
    if (!name.empty()) sink_->text(name);
  }

  void segment(TokenId role, const std::string& name, TokenId type, std::string_view body) {
    header(role, name);
    sink_->special(type);
    if (!body.empty()) sink_->text(body);
    sink_->special(token::kEndMessage);
  }

  // The tool header name: the message's own name, else the names of all assistant tool calls in
  // the whole conversation whose id equals tool_call_id (each match appended).
  std::string tool_header_name(const Message& m) const {
    if (!m.name.empty()) return m.name;
    std::string name;
    if (m.tool_call_id.empty()) return name;
    for (const Message& other : messages_) {
      if (other.role != Role::kAssistant) continue;
      for (const ToolCall& c : other.tool_calls)
        if (c.id == m.tool_call_id) name += c.name;
    }
    return name;
  }

  Status render_message(const Message& m, size_t index) {
    TokenId role = token::kMessageUser;
    std::string name;
    switch (m.role) {
      case Role::kUser: role = token::kMessageUser; break;
      case Role::kSystem: role = token::kMessageSystem; break;
      case Role::kAssistant:
        role = token::kMessageModel;
        name = m.name;
        break;
      case Role::kTool:
        role = token::kMessageTool;
        name = tool_header_name(m);
        break;
      default: return invalid_argument("message %zu: unknown role", index);
    }
    const bool assistant = m.role == Role::kAssistant;

    // Validate tool calls before anything of this message is emitted.
    std::vector<std::string> call_bodies;
    if (assistant) {
      for (const ToolCall& c : m.tool_calls) {
        if (c.name.empty()) return invalid_argument("message %zu: tool call function name must be a string", index);
        if (!m.name.empty() && c.name != m.name)
          return invalid_argument("message %zu: tool call %s does not match the message name %s", index,
                                  c.name.c_str(), m.name.c_str());
        auto body = tool_call_body(c);
        if (!body.is_ok()) return body.status().with_context("message " + std::to_string(index));
        call_bodies.push_back(std::move(body).value());
      }
    }

    // a. Reasoning.
    if (assistant && !m.reasoning_content.empty())
      segment(role, name, token::kContentThinking, m.reasoning_content);

    // b. Content.
    if (m.has_content) {
      if (!m.content_is_parts) {
        const bool skip = assistant && m.content.empty() && (!m.tool_calls.empty() || !m.reasoning_content.empty());
        if (!skip) segment(role, name, token::kContentText, m.content);
      } else {
        for (const ContentPart& p : m.parts) {
          if (p.type == ContentPart::Type::kText) {
            segment(role, name, token::kContentText, p.text);
          } else {
            header(role, name);
            sink_->special(token::kContentImage);
            const int n = options_.image_token_counts[next_image_++];
            for (int k = 0; k < n; ++k) sink_->special(token::kImagePlaceholder);
            sink_->special(token::kEndMessage);
          }
        }
      }
    }

    // c. Tool calls: always under <|message_model|> + function name.
    if (assistant) {
      for (size_t k = 0; k < m.tool_calls.size(); ++k)
        segment(token::kMessageModel, m.tool_calls[k].name, token::kInvokeToolJson, call_bodies[k]);
      // d. End of turn.
      sink_->special(token::kEndSampling);
    }
    return Status::ok();
  }

  const std::vector<Message>& messages_;
  const std::vector<ToolDef>& tools_;
  const RenderOptions& options_;
  Sink* sink_;
  std::string effort_;
  size_t next_image_ = 0;
};

}  // namespace

int image_token_count(uint32_t width, uint32_t height) {
  const uint64_t rows = (static_cast<uint64_t>(height) + 39) / 40;
  const uint64_t cols = (static_cast<uint64_t>(width) + 39) / 40;
  const uint64_t n = rows * cols;
  return n > static_cast<uint64_t>(INT32_MAX) ? INT32_MAX : static_cast<int>(n);
}

Result<std::string> render(const std::vector<Message>& messages, const std::vector<ToolDef>& tools,
                           const RenderOptions& options) {
  TextSink sink;
  TS_RETURN_IF_ERROR(Renderer(messages, tools, options, &sink).run());
  return std::move(sink.out);
}

Result<std::vector<TokenId>> render_tokens(const std::vector<Message>& messages, const std::vector<ToolDef>& tools,
                                           const RenderOptions& options, const Tokenizer& tokenizer) {
  for (TokenId id : kRenderedSpecials) {
    const auto found = tokenizer.special_token_id(literal(id));
    if (!found || *found != id)
      return invalid_argument("the tokenizer does not have %s as id %d (not an Inkling 2 Mini tokenizer)", literal(id),
                              id);
  }
  TokenSink sink(tokenizer);
  TS_RETURN_IF_ERROR(Renderer(messages, tools, options, &sink).run());
  sink.flush();
  return std::move(sink.out);
}

}  // namespace text
}  // namespace ts
