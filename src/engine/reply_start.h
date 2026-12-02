// Where a reply starts, which the rendered prompt decides. Header-only, no dependencies: the chat
// formats, the engine and the constraints share it.
#pragma once

namespace ts {
namespace engine {

enum class ReplyStart {
  kFormat,    // at the format's own beginning (the model may open its thinking)
  kThinking,  // the prompt ends inside an open thinking block
  kAnswer,    // the prompt already closed the thinking block: the reply is the answer
};

}  // namespace engine
}  // namespace ts
