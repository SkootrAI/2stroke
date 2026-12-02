// MockEngine: an Engine with no model, for server and client development. It keeps the full
// streaming contract of engine.h (ordering, one terminal event, cancel, shutdown) and realistic
// timing: a queue delay when all slots are busy, a prefill delay proportional to the prompt
// length, then one token every decode_interval_ms.
//
// The default reply has the real model's shape, with the real special-token ids:
//   <|message_model|><|content_thinking|> reasoning <|end_message|>
//   <|message_model|><|content_text|> answer <|end_message|><|content_model_end_sampling|>
// The text token ids are mock ids (not the real vocabulary); MockEngine::token_text() gives
// their bytes. Some code points are split across two tokens on purpose (UTF-8 hold-back test).
//
// Reasoning controls: a hard-off or budgeted request is steered by the same
// ReasoningTracker as the real scheduler. The script stands for what the model would like to say:
//  - A forced close emits 200010 and 200001, and the rest of that thinking segment is dropped from the script
//    (with the 200001 that follows it). The script then goes on.
//  - A banned <|content_thinking|> drops that thinking segment from the script.
//  - A token the header guard does not allow is replaced by <|content_text|> (200004); at the start of a reply 200001 is inserted before it.
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "engine/engine.h"

namespace ts {
namespace engine {

struct MockEngineOptions {
  std::string model_id = "2stroke-mock";
  int max_context = 8192;
  double prefill_tokens_per_s = 2300.0;  // prefill delay = prompt length / this
  double decode_interval_ms = 8.0;       // ~120 tok/s per request
  int max_active = 8;                    // requests decoding at once; the rest queue
  int max_queued = 256;                  // submit() fails with kResourceExhausted beyond this
  // Reply tokens. Empty: the default reply described above. The engine stops at the model's
  // end-of-turn id (200006) or when the script runs out (reported as kStop).
  std::vector<TokenId> script;
  // Per-request reply tokens, used instead of `script` when set and not empty (called under submit()).
  std::function<std::vector<TokenId>(const Request&)> script_for;
  // Reply with the prompt's token ids instead of the script.
  bool echo_prompt = false;
  // Fault injection: end every request with a kError event after this many tokens (-1: off).
  // Lets the server test mid-stream errors.
  int fail_after_tokens = -1;
  // The engine's clock jumps to the next due time instead of waiting for it, so every time it reports is exact.
  bool virtual_time = false;
};

class MockEngine final : public Engine {
 public:
  static constexpr TokenId kEndOfTurn = 200006;  // <|content_model_end_sampling|>

  explicit MockEngine(MockEngineOptions options = MockEngineOptions());
  ~MockEngine() override;

  const ModelInfo& model_info() const override;
  Result<RequestHandle> submit(Request request) override;
  using Engine::cancel;
  void cancel(RequestId id) override;
  EngineStats stats() const override;
  void shutdown() override;

  // The default reply's token ids.
  static const std::vector<TokenId>& default_script();
  // Bytes of a token id produced by the mock (special tokens as their literal text, e.g.
  // "<|end_message|>"). Empty for ids the mock does not know.
  static std::string token_text(TokenId id);
  static bool is_special(TokenId id);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace engine
}  // namespace ts
