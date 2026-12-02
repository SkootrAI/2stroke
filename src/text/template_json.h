// Small JSON reader and writer local to the text module (internal header).
//
// It serves two jobs:
//  - reading the model's tokenizer.json (bounded by ParseLimits);
//  - writing the JSON bodies of the chat template exactly as the chat template does:
//    raw UTF-8, no HTML escaping, Python-style float text, NaN/Infinity, compact separators,
//    and top-level or recursive key sorting.
// It follows the template's host-language semantics, not strict RFC 8259: NaN, Infinity and
// -Infinity are accepted, a duplicate key keeps its first position and takes the last value, and
// integers keep their exact digits (they never pass through a double).
//
// The HTTP server has its own strict parser for untrusted requests; this one is not that.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/status.h"

namespace ts {
namespace text {
namespace tjson {

enum class Type { kNull, kBool, kInt, kFloat, kString, kArray, kObject };

struct Value {
  Type type = Type::kNull;
  bool boolean = false;
  double number = 0;  // kFloat
  std::string str;    // kString: the text; kInt: the decimal digits (with '-' if negative)
  std::vector<Value> array;
  std::vector<std::pair<std::string, Value>> object;  // insertion order

  bool is_object() const { return type == Type::kObject; }
  bool is_string() const { return type == Type::kString; }
  bool is_array() const { return type == Type::kArray; }
  // Member lookup; nullptr if this is not an object or the key is absent.
  const Value* find(std::string_view key) const;
  // Python truthiness: null, false, 0, 0.0, "", [] and {} are false.
  bool truthy() const;
};

struct ParseLimits {
  size_t max_depth = 256;
  size_t max_values = SIZE_MAX;  // objects, arrays and scalars, all levels together
};

// Parses one JSON value (surrounding whitespace allowed). Errors are kInvalidArgument with the
// byte offset. A lone surrogate escape (\uD800 without its pair) decodes to U+FFFD.
Result<Value> parse(std::string_view text, const ParseLimits& limits = ParseLimits());

enum class SortKeys { kNone, kTopLevel, kRecursive };

// Compact JSON (separators "," and ":"), as the template writes it.
void write(const Value& value, SortKeys sort, std::string* out);
std::string write(const Value& value, SortKeys sort);

// Appends `s` as a quoted JSON string with the template's escapes: \" \\ \n \r \t \b \f, and
// \u00xx (lowercase hex) for the other control characters below U+0020. Everything else,
// including non-ASCII, '/', '<', '&' and U+007F, is written raw.
void write_string(std::string_view s, std::string* out);

// A double as Python's repr() writes it: shortest round-trip digits, fixed notation for
// 1e-4 <= |x| < 1e16 (with ".0" when there is no fraction), otherwise "1e-05" / "1.5e+300"
// style. NaN -> "NaN", infinities -> "Infinity" / "-Infinity" (JSON writer spelling).
std::string python_float_repr(double x);

}  // namespace tjson
}  // namespace text
}  // namespace ts
