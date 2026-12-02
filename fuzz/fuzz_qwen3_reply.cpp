// libFuzzer target: Qwen3's reply parser (src/text/qwen3_chat.h) on any sequence of ids, next to the ReasoningTracker.
// The first byte gives the start and the options; every other byte is one id: 0xF0.. and up are the format's control ids
// and line feeds, the rest are single bytes (so a fuzzer can write JSON).
// Properties: the deltas add up to result(); every text is valid UTF-8; a call begins, gets its arguments and ends in
// that order, and is in result() exactly when it is complete, with valid JSON arguments; parser and tracker agree on
// what thinking is; nothing comes after the end; the budget holds and its forced ids are always allowed.
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "engine/reasoning_tracker.h"
#include "text/qwen3_chat.h"
#include "text/template_json.h"
#include "text/utf8.h"

using namespace ts::text;
namespace engine = ts::engine;

namespace {

void require(bool ok) {
  if (!ok) std::abort();
}

class Tok final : public Tokenizer {
 public:
  Tok() {
    for (int i = 0; i < 256; ++i) bytes_[i] = std::string(1, static_cast<char>(i));
    added_ = {{151643, "<|endoftext|>"}, {151645, "<|im_end|>"}, {151657, "<tool_call>"}, {151658, "</tool_call>"},
              {151667, "<think>"},       {151668, "</think>"},   {151659, "<|fim_prefix|>"}, {151644, "<|im_start|>"}};
  }
  std::vector<TokenId> encode(std::string_view s, const EncodeOptions&) const override { return {s.begin(), s.end()}; }
  std::string decode(ts::Span<const TokenId>, const DecodeOptions&) const override { return {}; }
  std::string_view token_bytes(TokenId id) const override {
    if (id >= 0 && id < 256) return bytes_[id];
    if (id == 271) return "\n\n";
    const auto it = added_.find(id);
    return it == added_.end() ? std::string_view() : std::string_view(it->second);
  }
  size_t vocab_size() const override { return 151669; }
  std::optional<TokenId> special_token_id(std::string_view) const override { return std::nullopt; }
  bool is_special(TokenId id) const override { return id >= 151643 && id <= 151656; }
  bool is_added(TokenId id) const override { return added_.count(id) != 0; }

 private:
  std::string bytes_[256];
  std::map<TokenId, std::string> added_;
};

TokenId id_of(uint8_t b) {
  static const TokenId kMarks[16] = {151667, 151668, 151657, 151658, 151645, 151643, 271, '\n', 151659, 151644, 151667, 151668, 151657, 151658, 999999, -1};
  return b >= 0xF0 ? kMarks[b - 0xF0] : b;
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (size == 0) return 0;
  static const Tok tok;
  ParseOptions o;
  o.start = static_cast<engine::ReplyStart>(data[0] % 3);
  o.include_reasoning = !(data[0] & 0x40);
  o.tool_id_seed = 1;
  const bool with_budget = data[0] & 0x20;
  const int budget = with_budget ? 1 + ((data[0] >> 2) & 7) : 0;
  Qwen3ReplyParser p(tok, o);
  engine::ReasoningTracker counter(engine::qwen3_reply_format(), o.start);
  engine::ReasoningSpec spec;
  spec.budget_tokens = budget;
  spec.start = o.start;
  engine::ReasoningTracker control = engine::ReasoningTracker::for_spec(spec, engine::qwen3_reply_format());

  std::string content, reasoning, thinking;
  struct Call {
    std::string name, args;
    bool ended = false, incomplete = false;
  };
  std::vector<Call> calls;
  bool over = false;
  const auto take = [&](const std::vector<ChatDelta>& ds) {
    require(!over || ds.empty());
    for (const ChatDelta& d : ds) {
      require(is_valid_utf8(d.text) && is_valid_utf8(d.tool_name));
      switch (d.kind) {
        case ChatDelta::Kind::kContent: content += d.text; break;
        case ChatDelta::Kind::kReasoning: reasoning += d.text; break;
        case ChatDelta::Kind::kToolCallBegin:
          require(d.tool_index == static_cast<int>(calls.size()) && (calls.empty() || calls.back().ended) && !d.tool_id.empty());
          calls.push_back({d.tool_name, "", false, false});
          break;
        case ChatDelta::Kind::kToolCallArgs:
          require(d.tool_index + 1 == static_cast<int>(calls.size()) && !calls.back().ended && !d.text.empty());
          calls.back().args += d.text;
          break;
        case ChatDelta::Kind::kToolCallEnd:
          require(d.tool_index + 1 == static_cast<int>(calls.size()) && !calls.back().ended);
          calls.back().ended = true;
          calls.back().incomplete = d.incomplete;
          break;
      }
    }
  };
  for (size_t i = 1; i < size; ++i) {
    TokenId id = id_of(data[i]);
    // What a sampler with the mask and the ban would do with a token that is not allowed.
    const engine::ReasoningStep st = control.next_step();
    if (st.kind == engine::ReasoningStep::Kind::kForce) id = st.force;
    else if (!control.allows(id)) id = 'x';
    require(control.advance(id));
    counter.advance(id);
    if (counter.last_was_body()) thinking += tok.token_bytes(id);
    take(p.feed(id));
    if (counter.state() == engine::ReasoningTracker::State::kDone) over = true;
  }
  take(p.finish());
  over = true;
  take(p.finish());
  require(p.result().content == content && p.result().reasoning_content == reasoning);
  require(control.body_tokens() == counter.body_tokens());
  if (budget > 0) require(control.body_tokens() <= budget);
  size_t complete = 0;
  for (const Call& c : calls) {
    require(c.ended);
    if (c.incomplete) continue;
    const ToolCall& r = p.result().tool_calls.at(complete++);
    require(r.name == c.name && r.arguments_json == c.args);
    auto v = tjson::parse(c.args);
    require(v.is_ok() && v->is_object());
  }
  require(complete == p.result().tool_calls.size());
  if (o.include_reasoning) {
    const std::string text = utf8_lossy(thinking);
    const size_t b = text.find_first_not_of('\n'), e = text.find_last_not_of('\n');
    require(reasoning == (b == std::string::npos ? std::string() : text.substr(b, e - b + 1)));
  } else {
    require(reasoning.empty());
  }
  return 0;
}
