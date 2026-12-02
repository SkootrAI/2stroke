#include "server/json.h"

#include <algorithm>
#include <cassert>
#include <charconv>
#include <cmath>
#include <cstring>
#include <limits>

namespace ts {
namespace json {

const char* type_name(Type type) {
  switch (type) {
    case Type::kNull: return "null";
    case Type::kBool: return "boolean";
    case Type::kNumber: return "number";
    case Type::kString: return "string";
    case Type::kArray: return "array";
    case Type::kObject: return "object";
  }
  return "unknown";
}

// ---- Value -------------------------------------------------------------------------------------

Value::Value(int64_t v) {
  Number n;
  n.kind = Number::Kind::kInt;
  n.i = v;
  n.d = static_cast<double>(v);
  data_ = n;
}

Value::Value(uint64_t v) {
  Number n;
  if (v <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
    n.kind = Number::Kind::kInt;
    n.i = static_cast<int64_t>(v);
  } else {
    n.kind = Number::Kind::kUint;
    n.u = v;
  }
  n.d = static_cast<double>(v);
  data_ = n;
}

Value::Value(double v) {
  Number n;
  n.kind = Number::Kind::kDouble;
  n.d = v;
  data_ = n;
}

bool Value::is_integer() const { return is_number() && as_number().kind != Number::Kind::kDouble; }

bool Value::as_bool() const {
  assert(is_bool());
  const bool* b = std::get_if<bool>(&data_);
  return b ? *b : false;
}

const Number& Value::as_number() const {
  assert(is_number());
  static const Number kZero;
  const Number* n = std::get_if<Number>(&data_);
  return n ? *n : kZero;
}

double Value::as_double() const { return as_number().d; }

bool Value::get_int64(int64_t* out) const {
  if (!is_number()) return false;
  const Number& n = as_number();
  if (n.kind != Number::Kind::kInt) return false;
  *out = n.i;
  return true;
}

bool Value::get_uint64(uint64_t* out) const {
  if (!is_number()) return false;
  const Number& n = as_number();
  if (n.kind == Number::Kind::kUint) {
    *out = n.u;
    return true;
  }
  if (n.kind == Number::Kind::kInt && n.i >= 0) {
    *out = static_cast<uint64_t>(n.i);
    return true;
  }
  return false;
}

const std::string& Value::as_string() const {
  assert(is_string());
  static const std::string kEmpty;
  const std::string* s = std::get_if<std::string>(&data_);
  return s ? *s : kEmpty;
}

const Array& Value::as_array() const {
  assert(is_array());
  static const Array kEmpty;
  const Array* a = std::get_if<Array>(&data_);
  return a ? *a : kEmpty;
}

Array& Value::as_array() {
  if (is_null()) data_ = Array();
  assert(is_array());
  return std::get<Array>(data_);
}

const Object& Value::as_object() const {
  assert(is_object());
  static const Object kEmpty;
  const Object* o = std::get_if<Object>(&data_);
  return o ? *o : kEmpty;
}

Object& Value::as_object() {
  if (is_null()) data_ = Object();
  assert(is_object());
  return std::get<Object>(data_);
}

const Value* Value::find(std::string_view key) const {
  const Object* o = std::get_if<Object>(&data_);
  if (!o) return nullptr;
  for (const Member& m : *o)
    if (m.key == key) return &m.value;
  return nullptr;
}

Value* Value::find(std::string_view key) {
  return const_cast<Value*>(static_cast<const Value*>(this)->find(key));
}

Value& Value::set(std::string key, Value value) {
  Object& o = as_object();
  for (Member& m : o) {
    if (m.key == key) {
      m.value = std::move(value);
      return m.value;
    }
  }
  o.push_back(Member{std::move(key), std::move(value)});
  return o.back().value;
}

Value& Value::push_back(Value value) {
  Array& a = as_array();
  a.push_back(std::move(value));
  return a.back();
}

size_t Value::size() const {
  if (const Array* a = std::get_if<Array>(&data_)) return a->size();
  if (const Object* o = std::get_if<Object>(&data_)) return o->size();
  return 0;
}

bool Value::operator==(const Value& other) const {
  if (type() != other.type()) return false;
  switch (type()) {
    case Type::kNull: return true;
    case Type::kBool: return as_bool() == other.as_bool();
    case Type::kNumber: {
      const Number& a = as_number();
      const Number& b = other.as_number();
      if (a.kind != b.kind) return false;
      if (a.kind == Number::Kind::kInt) return a.i == b.i;
      if (a.kind == Number::Kind::kUint) return a.u == b.u;
      return a.d == b.d || (std::isnan(a.d) && std::isnan(b.d));
    }
    case Type::kString: return as_string() == other.as_string();
    case Type::kArray: {
      const Array& a = as_array();
      const Array& b = other.as_array();
      if (a.size() != b.size()) return false;
      for (size_t i = 0; i < a.size(); ++i)
        if (a[i] != b[i]) return false;
      return true;
    }
    case Type::kObject: {
      const Object& a = as_object();
      const Object& b = other.as_object();
      if (a.size() != b.size()) return false;
      for (size_t i = 0; i < a.size(); ++i)
        if (a[i].key != b[i].key || a[i].value != b[i].value) return false;
      return true;
    }
  }
  return false;
}

// ---- UTF-8 -------------------------------------------------------------------------------------

namespace {

// Length of the valid UTF-8 sequence starting at s[i], or 0 if it is invalid there.
size_t utf8_sequence_length(std::string_view s, size_t i) {
  const unsigned char c = static_cast<unsigned char>(s[i]);
  const size_t n = s.size() - i;
  auto cont = [&](size_t k) { return k < n && (static_cast<unsigned char>(s[i + k]) & 0xC0) == 0x80; };
  if (c < 0x80) return 1;
  if (c < 0xC2) return 0;  // continuation byte or overlong 2-byte lead
  if (c < 0xE0) return cont(1) ? 2 : 0;
  if (c < 0xF0) {
    if (!cont(1) || !cont(2)) return 0;
    const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
    if (c == 0xE0 && c1 < 0xA0) return 0;   // overlong
    if (c == 0xED && c1 >= 0xA0) return 0;  // surrogate
    return 3;
  }
  if (c < 0xF5) {
    if (!cont(1) || !cont(2) || !cont(3)) return 0;
    const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
    if (c == 0xF0 && c1 < 0x90) return 0;   // overlong
    if (c == 0xF4 && c1 >= 0x90) return 0;  // > U+10FFFF
    return 4;
  }
  return 0;
}

// For U+FFFD replacement: length of the maximal prefix of a possible sequence at s[i] (>= 1).
size_t invalid_run_length(std::string_view s, size_t i) {
  const unsigned char c = static_cast<unsigned char>(s[i]);
  size_t want = 0;
  unsigned char lo = 0x80, hi = 0xBF;
  if (c >= 0xC2 && c < 0xE0) {
    want = 2;
  } else if (c >= 0xE0 && c < 0xF0) {
    want = 3;
    if (c == 0xE0) lo = 0xA0;
    if (c == 0xED) hi = 0x9F;
  } else if (c >= 0xF0 && c < 0xF5) {
    want = 4;
    if (c == 0xF0) lo = 0x90;
    if (c == 0xF4) hi = 0x8F;
  } else {
    return 1;
  }
  size_t k = 1;
  while (k < want && i + k < s.size()) {
    const unsigned char b = static_cast<unsigned char>(s[i + k]);
    if (k == 1 ? (b < lo || b > hi) : (b & 0xC0) != 0x80) break;
    ++k;
  }
  return k;
}

void append_utf8(uint32_t cp, std::string* out) {
  if (cp < 0x80) {
    out->push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    out->push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    out->push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out->push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out->push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
}

}  // namespace

bool valid_utf8(std::string_view s) {
  size_t i = 0;
  while (i < s.size()) {
    // Fast path for ASCII.
    if (static_cast<unsigned char>(s[i]) < 0x80) {
      ++i;
      continue;
    }
    const size_t n = utf8_sequence_length(s, i);
    if (n == 0) return false;
    i += n;
  }
  return true;
}

std::string sanitize_utf8(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  size_t i = 0;
  while (i < s.size()) {
    const size_t n = utf8_sequence_length(s, i);
    if (n) {
      out.append(s.data() + i, n);
      i += n;
    } else {
      out += "\xEF\xBF\xBD";
      i += invalid_run_length(s, i);
    }
  }
  return out;
}

// ---- serializer --------------------------------------------------------------------------------

std::string format_double(double d) {
  if (!std::isfinite(d)) return "null";
  // "-0" would parse back as the integer 0 and lose the sign.
  if (d == 0 && std::signbit(d)) return "-0.0";
  char buf[64];
  auto r = std::to_chars(buf, buf + sizeof(buf), d);
  if (r.ec != std::errc()) return "null";
  return std::string(buf, r.ptr);
}

void append_quoted(std::string_view s, std::string* out) {
  static const char kHex[] = "0123456789abcdef";
  out->push_back('"');
  size_t i = 0;
  while (i < s.size()) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c >= 0x80) {
      const size_t n = utf8_sequence_length(s, i);
      if (n) {
        out->append(s.data() + i, n);
        i += n;
      } else {
        *out += "\xEF\xBF\xBD";
        i += invalid_run_length(s, i);
      }
      continue;
    }
    switch (c) {
      case '"': *out += "\\\""; break;
      case '\\': *out += "\\\\"; break;
      case '\n': *out += "\\n"; break;
      case '\r': *out += "\\r"; break;
      case '\t': *out += "\\t"; break;
      case '\b': *out += "\\b"; break;
      case '\f': *out += "\\f"; break;
      default:
        if (c < 0x20 || c == 0x7F) {
          *out += "\\u00";
          out->push_back(kHex[c >> 4]);
          out->push_back(kHex[c & 15]);
        } else {
          out->push_back(static_cast<char>(c));
        }
    }
    ++i;
  }
  out->push_back('"');
}

std::string quote(std::string_view s) {
  std::string out;
  append_quoted(s, &out);
  return out;
}

void serialize_to(const Value& v, std::string* out) {
  switch (v.type()) {
    case Type::kNull: *out += "null"; return;
    case Type::kBool: *out += v.as_bool() ? "true" : "false"; return;
    case Type::kNumber: {
      const Number& n = v.as_number();
      if (n.kind == Number::Kind::kInt) {
        *out += std::to_string(n.i);
      } else if (n.kind == Number::Kind::kUint) {
        *out += std::to_string(n.u);
      } else {
        *out += format_double(n.d);
      }
      return;
    }
    case Type::kString: append_quoted(v.as_string(), out); return;
    case Type::kArray: {
      out->push_back('[');
      bool first = true;
      for (const Value& item : v.as_array()) {
        if (!first) out->push_back(',');
        first = false;
        serialize_to(item, out);
      }
      out->push_back(']');
      return;
    }
    case Type::kObject: {
      out->push_back('{');
      bool first = true;
      for (const Member& m : v.as_object()) {
        if (!first) out->push_back(',');
        first = false;
        append_quoted(m.key, out);
        out->push_back(':');
        serialize_to(m.value, out);
      }
      out->push_back('}');
      return;
    }
  }
}

std::string serialize(const Value& value) {
  std::string out;
  serialize_to(value, &out);
  return out;
}

// ---- parser ------------------------------------------------------------------------------------

namespace {

class Parser {
 public:
  Parser(std::string_view text, const ParseOptions& options) : s_(text), opt_(options) {}

  Result<Value> run() {
    if (s_.size() > opt_.max_bytes)
      return resource_exhausted("JSON input is %zu bytes; the limit is %zu", s_.size(), opt_.max_bytes);
    skip_ws();
    Value v;
    if (!parse_value(&v, 0)) return error_;
    skip_ws();
    if (pos_ != s_.size()) return syntax("unexpected data after the top-level value");
    return v;
  }

 private:
  bool fail(Status s) {
    if (error_.is_ok()) error_ = std::move(s);
    return false;
  }
  Status syntax(const char* what) {
    return invalid_argument("JSON: %s at byte %zu", what, pos_);
  }
  bool fail_syntax(const char* what) { return fail(syntax(what)); }

  void skip_ws() {
    while (pos_ < s_.size()) {
      const char c = s_[pos_];
      if (c != ' ' && c != '\t' && c != '\n' && c != '\r') break;
      ++pos_;
    }
  }

  bool count_value() {
    if (++values_ > opt_.max_values)
      return fail(resource_exhausted("JSON has more than %zu values", opt_.max_values));
    return true;
  }

  bool parse_value(Value* out, size_t depth) {
    if (!count_value()) return false;
    if (pos_ >= s_.size()) return fail_syntax("unexpected end of input");
    const char c = s_[pos_];
    switch (c) {
      case '{': return parse_object(out, depth + 1);
      case '[': return parse_array(out, depth + 1);
      case '"': {
        std::string str;
        if (!parse_string(&str)) return false;
        *out = Value(std::move(str));
        return true;
      }
      case 't': return parse_literal("true", Value(true), out);
      case 'f': return parse_literal("false", Value(false), out);
      case 'n': return parse_literal("null", Value(), out);
      default:
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number(out);
        return fail_syntax("unexpected character");
    }
  }

  bool parse_literal(const char* word, Value v, Value* out) {
    const size_t n = std::strlen(word);
    if (s_.compare(pos_, n, word) != 0) return fail_syntax("invalid literal");
    pos_ += n;
    *out = std::move(v);
    return true;
  }

  bool parse_number(Value* out) {
    const size_t start = pos_;
    bool integral = true;
    if (s_[pos_] == '-') ++pos_;
    if (pos_ >= s_.size()) return fail_syntax("truncated number");
    if (s_[pos_] == '0') {
      ++pos_;
      if (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') return fail_syntax("leading zero in number");
    } else if (s_[pos_] >= '1' && s_[pos_] <= '9') {
      while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
    } else {
      return fail_syntax("invalid number");
    }
    if (pos_ < s_.size() && s_[pos_] == '.') {
      integral = false;
      ++pos_;
      if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') return fail_syntax("digit expected after '.'");
      while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
    }
    if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
      integral = false;
      ++pos_;
      if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
      if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') return fail_syntax("digit expected in exponent");
      while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
    }
    const char* first = s_.data() + start;
    const char* last = s_.data() + pos_;
    if (integral) {
      int64_t i = 0;
      auto r = std::from_chars(first, last, i);
      if (r.ec == std::errc() && r.ptr == last) {
        *out = Value(i);
        return true;
      }
      if (*first != '-') {
        uint64_t u = 0;
        r = std::from_chars(first, last, u);
        if (r.ec == std::errc() && r.ptr == last) {
          *out = Value(u);
          return true;
        }
      }
      // Too large for 64 bits: fall through to double.
    }
    double d = 0;
    auto r = std::from_chars(first, last, d);
    if (r.ec == std::errc::result_out_of_range) {
      // from_chars reports underflow as out of range too; tiny values become (signed) zero.
      if (!looks_like_underflow(first, last)) return fail(invalid_argument("JSON: number out of range at byte %zu", start));
      d = *first == '-' ? -0.0 : 0.0;
    } else if (r.ec != std::errc() || r.ptr != last) {
      return fail(invalid_argument("JSON: invalid number at byte %zu", start));
    }
    if (!std::isfinite(d)) return fail(invalid_argument("JSON: number out of range at byte %zu", start));
    *out = Value(d);
    return true;
  }

  // An out-of-range number is an underflow when its exponent is negative enough that the value
  // is below the smallest double: decide from the decimal exponent.
  static bool looks_like_underflow(const char* first, const char* last) {
    // decimal exponent of the leading significant digit
    const char* p = first;
    if (*p == '-') ++p;
    long lead = 0;           // position of the first non-zero digit relative to the decimal point
    bool seen_nonzero = false;
    long int_digits = 0;
    long frac_zeros = 0;
    while (p < last && *p >= '0' && *p <= '9') {
      if (*p != '0' || seen_nonzero) {
        seen_nonzero = true;
        ++int_digits;
      }
      ++p;
    }
    if (p < last && *p == '.') {
      ++p;
      while (p < last && *p >= '0' && *p <= '9') {
        if (!seen_nonzero) {
          if (*p == '0') ++frac_zeros;
          else seen_nonzero = true;
        }
        ++p;
      }
    }
    if (!seen_nonzero) return true;  // zero
    lead = int_digits > 0 ? int_digits - 1 : -(frac_zeros + 1);
    long exp = 0;
    if (p < last && (*p == 'e' || *p == 'E')) {
      ++p;
      bool neg = false;
      if (p < last && (*p == '+' || *p == '-')) neg = *p++ == '-';
      while (p < last && *p >= '0' && *p <= '9') {
        if (exp < 100000000) exp = exp * 10 + (*p - '0');
        ++p;
      }
      if (neg) exp = -exp;
    }
    return lead + exp < 0;
  }

  static int hex_value(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  }

  bool parse_hex4(uint32_t* out) {
    if (s_.size() - pos_ < 4) return fail_syntax("truncated \\u escape");
    uint32_t v = 0;
    for (int k = 0; k < 4; ++k) {
      const int h = hex_value(s_[pos_ + k]);
      if (h < 0) return fail_syntax("invalid \\u escape");
      v = (v << 4) | static_cast<uint32_t>(h);
    }
    pos_ += 4;
    *out = v;
    return true;
  }

  bool parse_string(std::string* out) {
    ++pos_;  // opening quote
    for (;;) {
      // Copy a run of plain ASCII at once.
      size_t run = pos_;
      while (run < s_.size()) {
        const unsigned char c = static_cast<unsigned char>(s_[run]);
        if (c == '"' || c == '\\' || c < 0x20 || c >= 0x80) break;
        ++run;
      }
      out->append(s_.data() + pos_, run - pos_);
      pos_ = run;
      if (pos_ >= s_.size()) return fail_syntax("unterminated string");
      const unsigned char c = static_cast<unsigned char>(s_[pos_]);
      if (c == '"') {
        ++pos_;
        return true;
      }
      if (c < 0x20) return fail_syntax("control character in string");
      if (c >= 0x80) {
        const size_t n = utf8_sequence_length(s_, pos_);
        if (n == 0) return fail_syntax("invalid UTF-8 in string");
        out->append(s_.data() + pos_, n);
        pos_ += n;
        continue;
      }
      // backslash
      ++pos_;
      if (pos_ >= s_.size()) return fail_syntax("unterminated escape");
      const char e = s_[pos_++];
      switch (e) {
        case '"': out->push_back('"'); break;
        case '\\': out->push_back('\\'); break;
        case '/': out->push_back('/'); break;
        case 'b': out->push_back('\b'); break;
        case 'f': out->push_back('\f'); break;
        case 'n': out->push_back('\n'); break;
        case 'r': out->push_back('\r'); break;
        case 't': out->push_back('\t'); break;
        case 'u': {
          uint32_t cp = 0;
          if (!parse_hex4(&cp)) return false;
          if (cp >= 0xDC00 && cp <= 0xDFFF) return fail_syntax("lone low surrogate in \\u escape");
          if (cp >= 0xD800 && cp <= 0xDBFF) {
            if (s_.size() - pos_ < 2 || s_[pos_] != '\\' || s_[pos_ + 1] != 'u')
              return fail_syntax("lone high surrogate in \\u escape");
            pos_ += 2;
            uint32_t lo = 0;
            if (!parse_hex4(&lo)) return false;
            if (lo < 0xDC00 || lo > 0xDFFF) return fail_syntax("invalid surrogate pair in \\u escape");
            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
          }
          append_utf8(cp, out);
          break;
        }
        default: --pos_; return fail_syntax("invalid escape");
      }
    }
  }

  bool parse_array(Value* out, size_t depth) {
    if (depth > opt_.max_depth) return fail(resource_exhausted("JSON nesting deeper than %zu", opt_.max_depth));
    ++pos_;
    Array items;
    skip_ws();
    if (pos_ < s_.size() && s_[pos_] == ']') {
      ++pos_;
      *out = Value(std::move(items));
      return true;
    }
    for (;;) {
      skip_ws();
      items.emplace_back();
      if (!parse_value(&items.back(), depth)) return false;
      skip_ws();
      if (pos_ >= s_.size()) return fail_syntax("unterminated array");
      if (s_[pos_] == ',') {
        ++pos_;
        continue;
      }
      if (s_[pos_] == ']') {
        ++pos_;
        *out = Value(std::move(items));
        return true;
      }
      return fail_syntax("',' or ']' expected");
    }
  }

  bool parse_object(Value* out, size_t depth) {
    if (depth > opt_.max_depth) return fail(resource_exhausted("JSON nesting deeper than %zu", opt_.max_depth));
    ++pos_;
    Object members;
    skip_ws();
    if (pos_ < s_.size() && s_[pos_] == '}') {
      ++pos_;
      *out = Value(std::move(members));
      return true;
    }
    for (;;) {
      skip_ws();
      if (pos_ >= s_.size() || s_[pos_] != '"') return fail_syntax("string key expected");
      Member m;
      if (!parse_string(&m.key)) return false;
      skip_ws();
      if (pos_ >= s_.size() || s_[pos_] != ':') return fail_syntax("':' expected");
      ++pos_;
      skip_ws();
      if (!parse_value(&m.value, depth)) return false;
      members.push_back(std::move(m));
      skip_ws();
      if (pos_ >= s_.size()) return fail_syntax("unterminated object");
      if (s_[pos_] == ',') {
        ++pos_;
        continue;
      }
      if (s_[pos_] == '}') {
        ++pos_;
        if (opt_.reject_duplicate_keys && !check_unique(members)) return false;
        *out = Value(std::move(members));
        return true;
      }
      return fail_syntax("',' or '}' expected");
    }
  }

  bool check_unique(const Object& members) {
    if (members.size() < 2) return true;
    if (members.size() <= 16) {
      for (size_t i = 0; i < members.size(); ++i)
        for (size_t j = i + 1; j < members.size(); ++j)
          if (members[i].key == members[j].key) return dup(members[i].key);
      return true;
    }
    std::vector<std::string_view> keys;
    keys.reserve(members.size());
    for (const Member& m : members) keys.emplace_back(m.key);
    std::sort(keys.begin(), keys.end());
    for (size_t i = 1; i < keys.size(); ++i)
      if (keys[i] == keys[i - 1]) return dup(std::string(keys[i]));
    return true;
  }

  bool dup(const std::string& key) {
    std::string shown = key.size() > 64 ? key.substr(0, 64) + "..." : key;
    return fail(invalid_argument("JSON: duplicate key %s in object ending at byte %zu", quote(shown).c_str(), pos_));
  }

  std::string_view s_;
  const ParseOptions& opt_;
  size_t pos_ = 0;
  size_t values_ = 0;
  Status error_;
};

}  // namespace

Result<Value> parse(std::string_view text, const ParseOptions& options) {
  Parser p(text, options);
  return p.run();
}

}  // namespace json
}  // namespace ts
