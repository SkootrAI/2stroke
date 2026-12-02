// libFuzzer target: JSON-schema and tool-call constraint compilation (src/constrain) on untrusted
// schema text (response_format.json_schema.schema, tools[].function.parameters), then a short
// constrained walk on the synthetic test vocabulary. Nothing may crash; compile errors must be
// kInvalidArgument / kResourceExhausted; along the walk every mask is non-empty, mask() and
// allowed() agree on the chosen id, and advance() accepts it.
//
// Input: byte 0 picks the entry point and the walk seed, the rest is the schema text.
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "constrain/constrain.h"
#include "constrain/test_util.h"

using namespace ts;
using namespace ts::constrain;

namespace {

void walk(const std::shared_ptr<const Constraint>& c, uint64_t seed) {
  const testutil::SynthVocab& v = testutil::synth();
  Matcher m(c, v.vocab);
  const size_t n = v.vocab->size();
  std::vector<TokenId> ids;
  uint64_t x = seed * 0x9E3779B97F4A7C15ull + 1;
  for (int step = 0; step < 64 && !m.done(); ++step) {
    const uint32_t* mask = m.mask();
    if (!mask) std::abort();  // only null once done
    ids.clear();
    for (size_t id = 0; id < n; ++id)
      if ((mask[id >> 5] >> (id & 31)) & 1u) ids.push_back(static_cast<TokenId>(id));
    if (ids.empty()) std::abort();  // a reachable state always allows something
    x ^= x << 13, x ^= x >> 7, x ^= x << 17;
    // Prefer ending tokens late in the walk so complete documents are reached too.
    TokenId pick = ids[x % ids.size()];
    if (step > 32) {
      for (TokenId id : ids)
        if (id == v.ids.end_message || id == v.ids.end_sampling || id == '}' || id == ']' || id == '"') pick = id;
    }
    if (!m.allowed(pick)) std::abort();
    if (!m.advance(pick).is_ok()) std::abort();
  }
}

void check(const Result<std::shared_ptr<const Constraint>>& r, uint64_t seed) {
  if (!r.is_ok()) {
    const StatusCode c = r.status().code();
    if (c != StatusCode::kInvalidArgument && c != StatusCode::kResourceExhausted) std::abort();
    return;
  }
  if (!r.value()) std::abort();
  walk(r.value(), seed);
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (size < 1) return 0;
  const uint8_t mode = data[0];
  const std::string schema(reinterpret_cast<const char*>(data) + 1, size - 1);
  const testutil::SynthVocab& v = testutil::synth();
  Options o = (mode & 1) ? testutil::raw_options(v) : testutil::chat_options(v);
  o.parallel_tool_calls = (mode & 4) != 0;
  if (mode & 2) {
    std::vector<ToolSpec> tools = {{"f", schema}, {"g", ""}};
    check(Constraint::tool_call(tools, (mode & 8) ? "f" : "", testutil::chat_options(v)), mode >> 4);
  } else {
    check(Constraint::json_schema(schema, o), mode >> 4);
  }
  return 0;
}
