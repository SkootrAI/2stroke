// Shared helpers for the constrain tests: a synthetic vocabulary, an independent JSON-schema
// validator (it does not use the constrain grammar) and a random constrained token walk.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "constrain/constrain.h"
#include "server/json.h"

namespace ts {
namespace constrain {
namespace testutil {

struct SynthVocab {
  std::shared_ptr<const Vocabulary> vocab;
  std::vector<std::string> bytes;
  std::vector<uint8_t> special;
  ControlIds ids;
};
// Ids 0..255 are the single bytes, then a few hundred JSON-ish fragments (multi-byte, partial
// UTF-8, quotes inside tokens, whitespace runs), then the six control tokens.
const SynthVocab& synth();
Options raw_options(const SynthVocab& v);   // raw framing, end id = ids.end_sampling
Options chat_options(const SynthVocab& v);  // chat framing with v.ids

// Validates `v` against `schema` (root = the document $ref resolves in). Returns "" if valid, else
// the reason. Absent additionalProperties allows anything, as the JSON Schema spec says.
std::string validate(const json::Value& v, const json::Value& schema, const json::Value& root);
std::string validate_text(const std::string& doc, const std::string& schema_json);

struct WalkOptions {
  uint64_t seed = 1;
  int soft_budget = 60;   // tokens before the walk steers toward ending
  int hard_cap = 3000;    // a walk longer than this is a failure
  bool cross_check = false;  // compare every id's mask bit with a second matcher's allowed()
};
struct WalkResult {
  bool finished = false;
  std::string error;                // set on a broken invariant
  std::vector<std::string> bodies;  // each JSON body (tool calls: the whole {"name":..,"args":..})
  std::vector<TokenId> tokens;
  int steps = 0;
};
WalkResult random_walk(const std::shared_ptr<const Constraint>& c, const std::shared_ptr<const Vocabulary>& vocab,
                       const std::vector<std::string>& bytes, const WalkOptions& o);

// Code points of a UTF-8 string.
size_t code_points(const std::string& s);

}  // namespace testutil
}  // namespace constrain
}  // namespace ts
