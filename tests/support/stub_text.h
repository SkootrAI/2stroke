// Stand-ins for the text module, for server tests and the mock server only.
//
// stub_text.cpp DEFINES the functions declared in text/tokenizer.h and text/chat.h
// (render_tokens, ResponseParser, StreamingDecoder, StopStringMatcher, image_token_count). Link
// it only into binaries that do not link the real text library (twostroke_text), or the symbols
// collide. stub_vision.cpp does the same for vision::decode.
//
// StubTokenizer vocabulary:
//   0..255           one byte each
//   1000..           MockEngine's reply pieces (MockEngine::token_text)
//   199999..200057   the Inkling 2 Mini control tokens used by the chat format
// The rendered prompt follows the shape of the chat format (segments, effort, tools, image
// placeholders), but it is not the real template; the response parser implements the segment
// grammar of the tool-call format, including <|content_invoke_tool_json|> tool calls.
#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "text/tokenizer.h"

namespace ts {
namespace stub {

constexpr text::TokenId kMessageUser = 200000;
constexpr text::TokenId kMessageModel = 200001;
constexpr text::TokenId kMessageSystem = 200002;
constexpr text::TokenId kMessageTool = 200003;
constexpr text::TokenId kContentText = 200004;
constexpr text::TokenId kEndSampling = 200006;
constexpr text::TokenId kContentThinking = 200008;
constexpr text::TokenId kEndMessage = 200010;
constexpr text::TokenId kContentXml = 200024;
constexpr text::TokenId kInvokeToolJson = 200049;
constexpr text::TokenId kImagePlaceholder = 200054;

class StubTokenizer final : public text::Tokenizer {
 public:
  std::vector<text::TokenId> encode(std::string_view text, const text::EncodeOptions& options) const override;
  std::string decode(Span<const text::TokenId> ids, const text::DecodeOptions& options) const override;
  std::string_view token_bytes(text::TokenId id) const override;
  size_t vocab_size() const override { return 200058; }
  std::optional<text::TokenId> special_token_id(std::string_view name) const override;
  bool is_special(text::TokenId id) const override;
};

// Appends the byte tokens of `text` (ids 0..255).
void append_bytes(std::string_view text, std::vector<text::TokenId>* out);

// A model reply that calls a tool: reasoning, then
//   <|message_model|>NAME<|content_invoke_tool_json|>{"name":NAME,"args":ARGS}<|end_message|>
// then end of turn. For MockEngineOptions::script.
std::vector<text::TokenId> tool_call_script(const std::string& name, const std::string& args_json);
// A plain text reply: <|message_model|><|content_text|>TEXT<|end_message|><|content_model_end_sampling|>
std::vector<text::TokenId> text_script(const std::string& text);

// A minimal PNG header (signature + IHDR) of the given size; the vision::decode stub accepts it.
std::string fake_png(uint32_t width, uint32_t height);

}  // namespace stub
}  // namespace ts
