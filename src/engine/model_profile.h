// What a model supports, as data. The engine rule is: an explicit reasoning off means no thinking.
// A model that cannot do that well opts out here, on measured results. Add a field only when a model needs it.
#pragma once

namespace ts {
namespace engine {

struct ModelProfile {
  const char* name = "";
  bool true_zero = true;    // works with no reasoning; false: an explicit off falls back to a soft off (effort 0)
  bool none_is_off = true;  // reasoning_effort "none" is an explicit off; false: it is only the lowest effort
};

// Inkling 2 Mini was not trained to answer with no reasoning: with thinking banned it skips tool calls.
// Its "none" is effort 0, which still thinks.
constexpr ModelProfile kInkling2Mini{"inkling2-mini", false, false};

// Qwen3 was trained with a thinking switch: off is the empty block in the prompt, and "none" is off (its card).
constexpr ModelProfile kQwen3{"qwen3", true, true};

}  // namespace engine
}  // namespace ts
