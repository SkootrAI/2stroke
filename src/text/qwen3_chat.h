// Qwen3's chat format: the prompt renderer,
// the streaming reply parser, and the choice of a chat format by the hash of a model folder's template.
#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "text/chat_format.h"

namespace ts {
namespace text {

class Qwen3ChatFormat final : public ChatFormat {
 public:
  const char* name() const override { return "qwen3"; }
  // With the generation prompt, as the server needs it. Text of users, tools and earlier replies is never matched for
  // control tokens. A list content is the concatenation of its text parts (the template would drop it); an image is an
  // error. RenderOptions: thinking and preserve_thinking; the effort has no place in this prompt.
  Result<RenderedPrompt> render(const std::vector<Message>& messages, const std::vector<ToolDef>& tools,
                                const RenderOptions& options, const Tokenizer& tokenizer) const override {
    return render(messages, tools, options, tokenizer, true);
  }
  // The same with a choice (tests against the reference's renders without one).
  Result<RenderedPrompt> render(const std::vector<Message>& messages, const std::vector<ToolDef>& tools,
                                const RenderOptions& options, const Tokenizer& tokenizer, bool generation_prompt) const;
  std::unique_ptr<ReplyParser> make_parser(const Tokenizer& tokenizer, const ParseOptions& options) const override;
  std::vector<TokenId> tool_name_ids(const Tokenizer& tokenizer, const std::string& name) const override;
  bool is_markup(const Tokenizer& tokenizer, TokenId id) const override;
  const EffortRules& effort_rules() const override;
  bool prompt_switches_thinking() const override { return true; }
  engine::ReplyFormat reply_format() const override { return engine::qwen3_reply_format(); }
  int image_token_count(uint32_t width, uint32_t height) const override;
  Status check_tokenizer(const Tokenizer& tokenizer) const override;
};

const ChatFormat& qwen3_chat_format();

// Parses one Qwen3 reply, by ids. Reasoning is the text of the first <think> block without the line
// feeds around it; the content is what follows, without the line feeds after </think> and without the one before a
// tool call. A later <think>, and any control id where the format has none, is text and sets malformed. Calls stream
// as in ResponseParser (text/chat.h), with the body {"name": ..., "arguments": {...}}; a body that is not such an object
// is kept as content with its two markers. The end-of-turn ids end the reply; later ids are ignored.
class Qwen3ReplyParser final : public ReplyParser {
 public:
  Qwen3ReplyParser(const Tokenizer& tokenizer, const ParseOptions& options = ParseOptions());
  ~Qwen3ReplyParser() override;
  std::vector<ChatDelta> feed(TokenId id) override;
  std::vector<ChatDelta> finish() override;
  const ParsedResponse& result() const override { return result_; }

 private:
  struct State;
  ParsedResponse result_;
  std::unique_ptr<State> s_;
};

// The server flag that lets a folder with an unknown chat template load.
constexpr const char* kAllowUnknownTemplateFlag = "--allow-unknown-template";

// SHA-256 (hex) of a template's text, and the format written for that template; nullptr if there is none.
std::string chat_template_hash(std::string_view template_text);
const ChatFormat* chat_format_for_template(std::string_view template_text);

// The format for a folder's template. An unknown or missing template is refused, naming its hash and the flag, unless
// allow_unknown: then the recipe's own format is used, with one warning line. Never reads the template's content.
Result<const ChatFormat*> select_chat_format(std::string_view template_text, const ChatFormat& recipe_format,
                                             bool allow_unknown);

}  // namespace text
}  // namespace ts
