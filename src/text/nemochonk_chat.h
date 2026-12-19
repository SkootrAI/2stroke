// NemoChonk (Tekken v15) chat format: prompt renderer and streaming reply parser.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/span.h"
#include "text/chat_format.h"

namespace ts {
namespace text {

struct NemoChonkImageGrid {
  int w_tok = 0;
  int h_tok = 0;
  int img_tokens() const { return w_tok * h_tok; }
  int total_tokens() const { return h_tok > 0 ? (w_tok + 1) * h_tok : 0; }
};

// Computes (w_tok, h_tok) for NemoChonk's Pixtral-style vision encoder (max_size = 1540, P_eff = 28).
NemoChonkImageGrid nemochonk_image_grid(uint32_t width, uint32_t height);

// Expands a 2D image grid into ([IMG]*w_tok + [IMG_BREAK])*(h_tok-1) + [IMG]*w_tok + [IMG_END].
std::string nemochonk_image_markup(int w_tok, int h_tok);

class NemoChonkChatFormat final : public ChatFormat {
 public:
  const char* name() const override { return "nemochonk"; }
  Result<RenderedPrompt> render(const std::vector<Message>& messages, const std::vector<ToolDef>& tools,
                                const RenderOptions& options, const Tokenizer& tokenizer) const override;
  // Overload with explicit (w_tok, h_tok) grids for 2D [IMG]/[IMG_BREAK]/[IMG_END] layout.
  Result<RenderedPrompt> render(const std::vector<Message>& messages, const std::vector<ToolDef>& tools,
                                const RenderOptions& options, const Tokenizer& tokenizer,
                                Span<const NemoChonkImageGrid> image_grids) const;
  std::unique_ptr<ReplyParser> make_parser(const Tokenizer& tokenizer, const ParseOptions& options) const override;
  std::vector<TokenId> tool_name_ids(const Tokenizer& tokenizer, const std::string& name) const override;
  bool is_markup(const Tokenizer& tokenizer, TokenId id) const override;
  const EffortRules& effort_rules() const override;
  engine::ReplyFormat reply_format() const override { return engine::nemochonk_reply_format(); }
  int image_token_count(uint32_t width, uint32_t height) const override;
  Status check_tokenizer(const Tokenizer& tokenizer) const override;
};

const ChatFormat& nemochonk_chat_format();

// Parses one NemoChonk (Tekken v15) reply by token ids.
// Reasoning lives inside [THINK]...[/THINK]. Tool calls have the form
// [TOOL_CALLS]<name>[ARGS]<json>, with multiple back-to-back calls separated by [TOOL_CALLS]
// and terminated by </s>.
class NemoChonkReplyParser final : public ReplyParser {
 public:
  NemoChonkReplyParser(const Tokenizer& tokenizer, const ParseOptions& options = ParseOptions());
  ~NemoChonkReplyParser() override;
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
