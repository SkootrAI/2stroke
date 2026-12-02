// libFuzzer target: JSON body -> OpenAI request mapping (src/server/openai.h) and the data: URL
// / base64 decoders (src/server/media.h). Nothing may crash; accepted requests must satisfy the
// engine's own sampling validation.
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>

#include "engine/engine.h"
#include "server/json.h"
#include "server/media.h"
#include "server/openai.h"

using namespace ts;
using namespace ts::server;

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  const std::string_view text(reinterpret_cast<const char*>(data), size);
  auto d = parse_data_url(text, 1u << 16);
  if (d.is_ok() && d->data.size() > (1u << 16)) std::abort();
  auto b = base64_decode(text, 1u << 16);
  if (b.is_ok() && base64_decode(base64_encode(*b), 1u << 16).value_or("x") != *b) std::abort();

  auto v = json::parse(text);
  if (!v.is_ok()) return 0;
  MappingLimits limits;
  limits.vocab_size = 201024;
  ChatRequest chat;
  ApiError err;
  if (parse_chat_request(*v, limits, &chat, &err)) {
    if (!engine::validate_sampling(chat.sampling.params).is_ok()) std::abort();
    for (const auto& m : chat.messages)
      for (const auto& p : m.parts)
        if (p.type == text::ContentPart::Type::kImage &&
            (p.image_index < 0 || static_cast<size_t>(p.image_index) >= chat.images.size()))
          std::abort();
    for (const auto& m : chat.messages)
      for (const auto& c : m.tool_calls)
        if (!json::parse(c.arguments_json).is_ok()) std::abort();
  } else if (err.message.empty() || err.http_status < 400) {
    std::abort();
  }
  CompletionRequest comp;
  if (parse_completion_request(*v, limits, &comp, &err)) {
    if (!engine::validate_sampling(comp.sampling.params).is_ok()) std::abort();
    if (!comp.prompt_is_tokens && comp.prompt_text.empty()) std::abort();
  }
  (void)json::serialize(error_json(err));
  return 0;
}
