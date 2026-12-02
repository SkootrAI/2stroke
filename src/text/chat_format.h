// ChatFormat: how one model's chat prompts are rendered and its replies parsed
// The server uses only this interface. A format is stateless and
// thread-safe; the parser it makes belongs to one reply.
//
// Inkling 2's format is inline and calls render_tokens() and ResponseParser, so a program that uses it links
// whichever text implementation it has (the text module or the test stub).
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "core/status.h"
#include "engine/reply_format.h"
#include "text/chat.h"
#include "text/effort_rules.h"
#include "text/tokenizer.h"

namespace ts {
namespace text {

struct RenderedPrompt {
  std::vector<TokenId> ids;
  // The first stable_prefix ids come out the same when the conversation is rendered again with more messages (and the
  // same options): the end of the last message. A generation prompt or a block that history drops is not in it.
  size_t stable_prefix = 0;
  engine::ReplyStart start = engine::ReplyStart::kFormat;  // where the prompt leaves the reply
};

class ChatFormat {
 public:
  virtual ~ChatFormat() = default;

  virtual const char* name() const = 0;
  // Message content is never matched for control tokens.
  virtual Result<RenderedPrompt> render(const std::vector<Message>& messages, const std::vector<ToolDef>& tools,
                                        const RenderOptions& options, const Tokenizer& tokenizer) const = 0;
  // The tokenizer must outlive the parser.
  virtual std::unique_ptr<ReplyParser> make_parser(const Tokenizer& tokenizer, const ParseOptions& options) const = 0;
  // A tool name as the ids a reply writes it with (engine::ReasoningSpec::tool_names).
  virtual std::vector<TokenId> tool_name_ids(const Tokenizer& tokenizer, const std::string& name) const = 0;
  // A reply id that is framing, not text (no logprobs entry). Not always Tokenizer::is_special: some models frame
  // replies with added tokens that are not special.
  virtual bool is_markup(const Tokenizer& tokenizer, TokenId id) const = 0;
  virtual const EffortRules& effort_rules() const = 0;
  // The prompt itself turns thinking off (RenderOptions::thinking): a request whose thinking is taken away after it was
  // rendered must be rendered again.
  virtual bool prompt_switches_thinking() const { return false; }
  // How the replies are framed (engine::ModelInfo::reply). Inkling's unless the format says otherwise.
  virtual engine::ReplyFormat reply_format() const { return engine::inkling_reply_format(); }
  // Number of prompt placeholder tokens an image of (width, height) occupies.
  virtual int image_token_count(uint32_t width, uint32_t height) const { return text::image_token_count(width, height); }
  // The ids this format uses are the tokenizer's ids of the same texts. Called once, before serving.
  virtual Status check_tokenizer(const Tokenizer& tokenizer) const {
    (void)tokenizer;
    return Status::ok();
  }
};

class InklingChatFormat final : public ChatFormat {
 public:
  const char* name() const override { return "inkling2"; }
  Result<RenderedPrompt> render(const std::vector<Message>& messages, const std::vector<ToolDef>& tools,
                                const RenderOptions& options, const Tokenizer& tokenizer) const override {
    auto ids = render_tokens(messages, tools, options, tokenizer);
    if (!ids.is_ok()) return ids.status();
    RenderedPrompt p;
    p.ids = std::move(ids).value();
    p.stable_prefix = p.ids.size();  // no generation prompt, and history keeps everything
    return p;
  }
  std::unique_ptr<ReplyParser> make_parser(const Tokenizer& tokenizer, const ParseOptions& options) const override {
    return std::make_unique<ResponseParser>(tokenizer, options);
  }
  std::vector<TokenId> tool_name_ids(const Tokenizer& tokenizer, const std::string& name) const override {
    EncodeOptions plain;
    plain.allow_special = false;  // a name is text, as in the rendered prompt
    return tokenizer.encode(name, plain);
  }
  bool is_markup(const Tokenizer& tokenizer, TokenId id) const override { return tokenizer.is_special(id); }
  const EffortRules& effort_rules() const override { return inkling_effort_rules(); }
};

inline const ChatFormat& inkling_chat_format() {
  static const InklingChatFormat format;
  return format;
}

}  // namespace text
}  // namespace ts
