// JSON (RFC 8259) parser and serializer for the HTTP server. Input is untrusted, so the parser is
// strict and bounded:
//  - UTF-8 is validated (no overlongs, no surrogates, nothing above U+10FFFF); \u escapes must
//    form valid code points (a lone surrogate is an error).
//  - Nesting depth, total value count and input size are limited (ParseOptions).
//  - Only the RFC grammar is accepted: no comments, no trailing commas, no NaN/Infinity, no
//    leading zeros, no BOM, and nothing but whitespace after the top-level value.
//  - Duplicate object keys are rejected by default, so a key never has two meanings.
// Numbers keep their integer value exactly when they are written without a fraction or exponent
// and fit in int64 (or uint64 for large positive values); other numbers are doubles. Numbers
// outside the double range are rejected.
//
// Serialization is compact, writes object members in insertion order, escapes only what JSON
// requires (plus DEL), replaces invalid UTF-8 in strings by U+FFFD, and writes non-finite
// doubles as null. Doubles are written in the shortest form that parses back to the same value.
#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "core/status.h"

namespace ts {
namespace json {

enum class Type { kNull, kBool, kNumber, kString, kArray, kObject };
const char* type_name(Type type);

class Value;
struct Member;
using Array = std::vector<Value>;
using Object = std::vector<Member>;

struct Number {
  enum class Kind { kInt, kUint, kDouble };
  Kind kind = Kind::kInt;
  int64_t i = 0;   // kInt
  uint64_t u = 0;  // kUint (only for values > INT64_MAX)
  double d = 0;    // always set (the nearest double for integers)
};

class Value {
 public:
  Value() = default;  // null
  Value(std::nullptr_t) {}                                  // NOLINT: implicit by design
  Value(bool b) : data_(b) {}                               // NOLINT
  Value(int v) : Value(static_cast<int64_t>(v)) {}          // NOLINT
  Value(int64_t v);                                         // NOLINT
  Value(uint64_t v);                                        // NOLINT
  Value(double v);                                          // NOLINT
  Value(const char* s) : data_(std::string(s)) {}           // NOLINT
  Value(std::string s) : data_(std::move(s)) {}             // NOLINT
  Value(std::string_view s) : data_(std::string(s)) {}      // NOLINT
  Value(Array a) : data_(std::move(a)) {}                   // NOLINT
  Value(Object o) : data_(std::move(o)) {}                  // NOLINT
  Value(Number n) : data_(n) {}                             // NOLINT

  static Value array() { return Value(Array()); }
  static Value object() { return Value(Object()); }

  Type type() const { return static_cast<Type>(data_.index()); }
  bool is_null() const { return type() == Type::kNull; }
  bool is_bool() const { return type() == Type::kBool; }
  bool is_number() const { return type() == Type::kNumber; }
  bool is_string() const { return type() == Type::kString; }
  bool is_array() const { return type() == Type::kArray; }
  bool is_object() const { return type() == Type::kObject; }
  // A number written as an integer (no fraction/exponent) that fits int64 or uint64.
  bool is_integer() const;

  // Accessors; calling the wrong one is a bug (asserts in debug, returns a default otherwise).
  bool as_bool() const;
  const Number& as_number() const;
  double as_double() const;  // any number
  // Integer value; false if not an integer or out of range for the target type.
  bool get_int64(int64_t* out) const;
  bool get_uint64(uint64_t* out) const;
  const std::string& as_string() const;
  const Array& as_array() const;
  Array& as_array();
  const Object& as_object() const;
  Object& as_object();

  // Object helpers. find() returns null when this is not an object or the key is absent.
  const Value* find(std::string_view key) const;
  Value* find(std::string_view key);
  // Sets (replacing an existing member) and returns the member value. Turns null into an object.
  Value& set(std::string key, Value value);
  // Array helper: appends. Turns null into an array.
  Value& push_back(Value value);

  size_t size() const;  // array items / object members, else 0

  bool operator==(const Value& other) const;
  bool operator!=(const Value& other) const { return !(*this == other); }

 private:
  std::variant<std::nullptr_t, bool, Number, std::string, Array, Object> data_;
};

struct Member {
  std::string key;
  Value value;
};

struct ParseOptions {
  size_t max_depth = 128;             // nesting of arrays/objects
  size_t max_values = 1u << 20;       // total values (limits memory: ~40 bytes per value)
  size_t max_bytes = 64u << 20;       // input size
  bool reject_duplicate_keys = true;
};

// Errors are kInvalidArgument (syntax, bad UTF-8, duplicate keys; the message gives the byte
// offset) or kResourceExhausted (a limit was hit).
Result<Value> parse(std::string_view text, const ParseOptions& options = ParseOptions());

std::string serialize(const Value& value);
void serialize_to(const Value& value, std::string* out);

// Appends `s` as a quoted JSON string.
void append_quoted(std::string_view s, std::string* out);
std::string quote(std::string_view s);

// True if `s` is well-formed UTF-8 (RFC 3629).
bool valid_utf8(std::string_view s);
// Replaces each maximal invalid subsequence by U+FFFD.
std::string sanitize_utf8(std::string_view s);

// Shortest round-trip text for a finite double ("1", "0.1", "1e+100", "-0.0"); "null" if not
// finite.
std::string format_double(double d);

}  // namespace json
}  // namespace ts
