// libFuzzer target: the JSON parser and serializer (src/server/json.h).
// Properties checked on every input:
//  - parse never crashes and respects its limits;
//  - an accepted document serializes to valid UTF-8 without raw newlines, parses again, means
//    the same (numbers compared by value), and serializes to the same text again;
//  - sanitize_utf8 always yields valid UTF-8 and is the identity exactly on valid input.
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>

#include "server/json.h"

using namespace ts::json;

namespace {

bool same(const Value& a, const Value& b) {
  if (a.is_number() && b.is_number()) {
    const Number& x = a.as_number();
    const Number& y = b.as_number();
    if (x.kind != Number::Kind::kDouble && y.kind != Number::Kind::kDouble) {
      if (x.kind != y.kind) return false;
      return x.kind == Number::Kind::kInt ? x.i == y.i : x.u == y.u;
    }
    return x.d == y.d;  // a double may come back as an integer ("1e2" -> 100)
  }
  if (a.type() != b.type()) return false;
  if (a.is_array()) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
      if (!same(a.as_array()[i], b.as_array()[i])) return false;
    return true;
  }
  if (a.is_object()) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
      if (a.as_object()[i].key != b.as_object()[i].key) return false;
      if (!same(a.as_object()[i].value, b.as_object()[i].value)) return false;
    }
    return true;
  }
  return a == b;
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  const std::string_view text(reinterpret_cast<const char*>(data), size);

  const std::string clean = sanitize_utf8(text);
  if (!valid_utf8(clean)) std::abort();
  if (valid_utf8(text) != (clean == text)) std::abort();

  ParseOptions o;
  o.max_depth = 64;
  o.max_values = 1u << 16;
  auto r = parse(text, o);
  if (!r.is_ok()) return 0;
  const std::string once = serialize(*r);
  if (!valid_utf8(once)) std::abort();
  if (once.find('\n') != std::string::npos || once.find('\r') != std::string::npos) std::abort();
  auto again = parse(once, o);
  if (!again.is_ok()) std::abort();
  if (!same(*r, *again)) std::abort();
  if (serialize(*again) != once) std::abort();
  return 0;
}
