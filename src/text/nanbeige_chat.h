// Nanbeige4.3 chat format: prompt renderer and streaming XML/JSON tool-call reply parser.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "text/chat_format.h"

namespace ts {
namespace text {

class NanbeigeChatFormat final : public ChatFormat {
 public:
  const char* name() const override { return "nanbeige"; }
  Result<RenderedPrompt> render(const std::vector<Message>& messages, const std::vector<ToolDef>& tools,
                                const RenderOptions& options, const Tokenizer& tokenizer) const override {
    return render(messages, tools, options, tokenizer, true);
  }
  Result<RenderedPrompt> render(const std::vector<Message>& messages, const std::vector<ToolDef>& tools,
                                const RenderOptions& options, const Tokenizer& tokenizer, bool generation_prompt) const;
  std::unique_ptr<ReplyParser> make_parser(const Tokenizer& tokenizer, const ParseOptions& options) const override;
  std::vector<TokenId> tool_name_ids(const Tokenizer& tokenizer, const std::string& name) const override;
  bool is_markup(const Tokenizer& tokenizer, TokenId id) const override;
  const EffortRules& effort_rules() const override;
  bool prompt_switches_thinking() const override { return true; }
  engine::ReplyFormat reply_format() const override;
  int image_token_count(uint32_t width, uint32_t height) const override;
  Status check_tokenizer(const Tokenizer& tokenizer) const override;
};

const ChatFormat& nanbeige_chat_format();

// Parses one Nanbeige reply, by token ids. Reasoning lives inside <think>\n...\n</think>\n\n.
// Tool calls are parsed from <tool_call>\n<function=name>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call>,
// with a JSON {"name": ..., "arguments": ...} fallback.
class NanbeigeReplyParser final : public ReplyParser {
 public:
  NanbeigeReplyParser(const Tokenizer& tokenizer, const ParseOptions& options = ParseOptions());
  ~NanbeigeReplyParser() override;
  std::vector<ChatDelta> feed(TokenId id) override;
  std::vector<ChatDelta> finish() override;
  const ParsedResponse& result() const override { return result_; }

 private:
  struct State;
  ParsedResponse result_;
  std::unique_ptr<State> s_;
};

}  // namespace text
}  // namespace ts
