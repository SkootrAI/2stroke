#include "text/template_json.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <system_error>
#include <unordered_map>

#include "text/utf8.h"

namespace ts {
namespace text {
namespace tjson {

const Value* Value::find(std::string_view key) const {
  if (type != Type::kObject) return nullptr;
  for (const auto& kv : object)
    if (kv.first == key) return &kv.second;
  return nullptr;
}

bool Value::truthy() const {
  switch (type) {
    case Type::kNull: return false;
    case Type::kBool: return boolean;
    case Type::kInt: return str != "0";
    case Type::kFloat: return number != 0.0;  // NaN is truthy, as in Python
    case Type::kString: return !str.empty();
    case Type::kArray: return !array.empty();
    case Type::kObject: return !object.empty();
  }
  return false;
}

namespace {

class Parser {
 public:
  Parser(std::string_view text, const ParseLimits& limits) : s_(text), limits_(limits) {}

  Result<Value> run() {
    Value v;
    skip_ws();
    TS_RETURN_IF_ERROR(parse_value(&v, 0));
    skip_ws();
    if (pos_ != s_.size()) return error("trailing characters");
    return v;
  }

 private:
  Status error(const char* what) const {
    return invalid_argument("json: %s at byte %zu", what, pos_);
  }

  void skip_ws() {
    while (pos_ < s_.size()) {
      const char c = s_[pos_];
      if (c != ' ' && c != '\t' && c != '\n' && c != '\r') break;
      ++pos_;
    }
  }

  bool consume(std::string_view word) {
    if (s_.substr(pos_, word.size()) != word) return false;
    pos_ += word.size();
    return true;
  }

  Status parse_value(Value* v, size_t depth) {
    if (depth > limits_.max_depth) return error("nesting too deep");
    if (++values_ > limits_.max_values) return error("too many values");
    if (pos_ >= s_.size()) return error("unexpected end");
    const char c = s_[pos_];
    switch (c) {
      case '{': return parse_object(v, depth);
      case '[': return parse_array(v, depth);
      case '"':
        v->type = Type::kString;
        return parse_string(&v->str);
      case 't':
        if (!consume("true")) return error("bad literal");
        v->type = Type::kBool;
        v->boolean = true;
        return Status::ok();
      case 'f':
        if (!consume("false")) return error("bad literal");
        v->type = Type::kBool;
        v->boolean = false;
        return Status::ok();
      case 'n':
        if (!consume("null")) return error("bad literal");
        v->type = Type::kNull;
        return Status::ok();
      case 'N':
        if (!consume("NaN")) return error("bad literal");
        v->type = Type::kFloat;
        v->number = std::nan("");
        return Status::ok();
      case 'I':
        if (!consume("Infinity")) return error("bad literal");
        v->type = Type::kFloat;
        v->number = HUGE_VAL;
        return Status::ok();
      default:
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number(v);
        return error("unexpected character");
    }
  }

  Status parse_object(Value* v, size_t depth) {
    v->type = Type::kObject;
    std::unordered_map<std::string, size_t> index;
    ++pos_;  // '{'
    skip_ws();
    if (pos_ < s_.size() && s_[pos_] == '}') {
      ++pos_;
      return Status::ok();
    }
    while (true) {
      skip_ws();
      if (pos_ >= s_.size() || s_[pos_] != '"') return error("expected object key");
      std::string key;
      TS_RETURN_IF_ERROR(parse_string(&key));
      skip_ws();
      if (pos_ >= s_.size() || s_[pos_] != ':') return error("expected ':'");
      ++pos_;
      skip_ws();
      Value member;
      TS_RETURN_IF_ERROR(parse_value(&member, depth + 1));
      // A duplicate key keeps its first position and takes the last value (Python dict).
      // Small objects are scanned; large ones (the 200k-entry vocab) use an index.
      constexpr size_t kIndexFrom = 32;
      size_t found = SIZE_MAX;
      if (v->object.size() < kIndexFrom) {
        for (size_t i = 0; i < v->object.size(); ++i)
          if (v->object[i].first == key) found = i;
      } else {
        if (index.empty())
          for (size_t i = 0; i < v->object.size(); ++i) index.emplace(v->object[i].first, i);
        const auto it = index.find(key);
        if (it != index.end()) found = it->second;
      }
      if (found != SIZE_MAX) {
        v->object[found].second = std::move(member);
      } else {
        if (!index.empty()) index.emplace(key, v->object.size());
        v->object.emplace_back(std::move(key), std::move(member));
      }
      skip_ws();
      if (pos_ >= s_.size()) return error("unexpected end in object");
      if (s_[pos_] == ',') {
        ++pos_;
        continue;
      }
      if (s_[pos_] == '}') {
        ++pos_;
        return Status::ok();
      }
      return error("expected ',' or '}'");
    }
  }

  Status parse_array(Value* v, size_t depth) {
    v->type = Type::kArray;
    ++pos_;  // '['
    skip_ws();
    if (pos_ < s_.size() && s_[pos_] == ']') {
      ++pos_;
      return Status::ok();
    }
    while (true) {
      skip_ws();
      v->array.emplace_back();
      TS_RETURN_IF_ERROR(parse_value(&v->array.back(), depth + 1));
      skip_ws();
      if (pos_ >= s_.size()) return error("unexpected end in array");
      if (s_[pos_] == ',') {
        ++pos_;
        continue;
      }
      if (s_[pos_] == ']') {
        ++pos_;
        return Status::ok();
      }
      return error("expected ',' or ']'");
    }
  }

  bool hex4(uint32_t* out) {
    if (s_.size() - pos_ < 4) return false;
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
      const char c = s_[pos_ + i];
      v <<= 4;
      if (c >= '0' && c <= '9') v |= c - '0';
      else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
      else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
      else return false;
    }
    pos_ += 4;
    *out = v;
    return true;
  }

  Status parse_string(std::string* out) {
    ++pos_;  // '"'
    while (true) {
      // Copy a run of plain characters at once.
      size_t j = pos_;
      while (j < s_.size() && s_[j] != '"' && s_[j] != '\\' && static_cast<unsigned char>(s_[j]) >= 0x20) ++j;
      out->append(s_.data() + pos_, j - pos_);
      pos_ = j;
      if (pos_ >= s_.size()) return error("unterminated string");
      const char c = s_[pos_];
      if (c == '"') {
        ++pos_;
        return Status::ok();
      }
      if (c != '\\') return error("control character in string");
      ++pos_;
      if (pos_ >= s_.size()) return error("unterminated escape");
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
          if (!hex4(&cp)) return error("bad \\u escape");
          if (cp >= 0xD800 && cp <= 0xDBFF && s_.substr(pos_, 2) == "\\u") {
            const size_t save = pos_;
            pos_ += 2;
            uint32_t lo = 0;
            if (hex4(&lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
              cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
            } else {
              pos_ = save;  // lone high surrogate; the next escape is parsed on its own
            }
          }
          append_utf8(cp, out);  // lone surrogates become U+FFFD
          break;
        }
        default: return error("bad escape");
      }
    }
  }

  Status parse_number(Value* v) {
    const size_t start = pos_;
    if (s_[pos_] == '-') {
      ++pos_;
      if (consume("Infinity")) {
        v->type = Type::kFloat;
        v->number = -HUGE_VAL;
        return Status::ok();
      }
    }
    if (pos_ >= s_.size()) return error("bad number");
    if (s_[pos_] == '0') {
      ++pos_;
    } else if (s_[pos_] >= '1' && s_[pos_] <= '9') {
      while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
    } else {
      return error("bad number");
    }
    bool is_float = false;
    if (pos_ < s_.size() && s_[pos_] == '.') {
      is_float = true;
      ++pos_;
      const size_t d = pos_;
      while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
      if (pos_ == d) return error("bad fraction");
    }
    if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
      is_float = true;
      ++pos_;
      if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
      const size_t d = pos_;
      while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
      if (pos_ == d) return error("bad exponent");
    }
    const std::string text(s_.substr(start, pos_ - start));
    if (is_float) {
      v->type = Type::kFloat;
      v->number = std::strtod(text.c_str(), nullptr);  // overflow gives +-inf, as in Python
    } else {
      v->type = Type::kInt;
      v->str = text == "-0" ? "0" : text;
    }
    return Status::ok();
  }

  std::string_view s_;
  ParseLimits limits_;
  size_t values_ = 0;
  size_t pos_ = 0;
};

void write_value(const Value& v, SortKeys sort, bool top, std::string* out) {
  switch (v.type) {
    case Type::kNull: out->append("null"); return;
    case Type::kBool: out->append(v.boolean ? "true" : "false"); return;
    case Type::kInt: out->append(v.str); return;
    case Type::kFloat: out->append(python_float_repr(v.number)); return;
    case Type::kString: write_string(v.str, out); return;
    case Type::kArray: {
      out->push_back('[');
      for (size_t i = 0; i < v.array.size(); ++i) {
        if (i) out->push_back(',');
        write_value(v.array[i], sort, false, out);
      }
      out->push_back(']');
      return;
    }
    case Type::kObject: {
      const bool sorted = sort == SortKeys::kRecursive || (sort == SortKeys::kTopLevel && top);
      std::vector<const std::pair<std::string, Value>*> members;
      members.reserve(v.object.size());
      for (const auto& kv : v.object) members.push_back(&kv);
      // Byte order of UTF-8 equals code-point order, which is Python's str order.
      if (sorted)
        std::stable_sort(members.begin(), members.end(),
                         [](const auto* a, const auto* b) { return a->first < b->first; });
      out->push_back('{');
      for (size_t i = 0; i < members.size(); ++i) {
        if (i) out->push_back(',');
        write_string(members[i]->first, out);
        out->push_back(':');
        write_value(members[i]->second, sort, false, out);
      }
      out->push_back('}');
      return;
    }
  }
}

}  // namespace

Result<Value> parse(std::string_view text, const ParseLimits& limits) { return Parser(text, limits).run(); }

void write(const Value& value, SortKeys sort, std::string* out) { write_value(value, sort, true, out); }

std::string write(const Value& value, SortKeys sort) {
  std::string out;
  write(value, sort, &out);
  return out;
}

void write_string(std::string_view s, std::string* out) {
  static const char kHex[] = "0123456789abcdef";
  out->push_back('"');
  size_t run = 0;
  for (size_t i = 0; i < s.size(); ++i) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c >= 0x20 && c != '"' && c != '\\') continue;
    out->append(s.data() + run, i - run);
    run = i + 1;
    switch (c) {
      case '"': out->append("\\\""); break;
      case '\\': out->append("\\\\"); break;
      case '\n': out->append("\\n"); break;
      case '\r': out->append("\\r"); break;
      case '\t': out->append("\\t"); break;
      case '\b': out->append("\\b"); break;
      case '\f': out->append("\\f"); break;
      default:
        out->append("\\u00");
        out->push_back(kHex[c >> 4]);
        out->push_back(kHex[c & 15]);
    }
  }
  out->append(s.data() + run, s.size() - run);
  out->push_back('"');
}

std::string python_float_repr(double x) {
  if (std::isnan(x)) return "NaN";
  if (std::isinf(x)) return x > 0 ? "Infinity" : "-Infinity";
  // Shortest round-trip digits in scientific form, e.g. "1.5e+300", "-1e-05", "0e+00".
  char buf[64];
  const auto r = std::to_chars(buf, buf + sizeof(buf), x, std::chars_format::scientific);
  std::string sci(buf, r.ptr);
  const size_t epos = sci.find('e');
  std::string mant = sci.substr(0, epos);
  const int exp10 = std::atoi(sci.c_str() + epos + 1);
  bool neg = false;
  if (!mant.empty() && mant[0] == '-') {
    neg = true;
    mant.erase(0, 1);
  }
  std::string digits;
  for (char c : mant)
    if (c != '.') digits.push_back(c);
  std::string out = neg ? "-" : "";
  if (exp10 >= -4 && exp10 < 16) {
    // Fixed notation: the point goes after digit (exp10 + 1).
    const int point = exp10 + 1;
    if (point <= 0) {
      out += "0.";
      out.append(static_cast<size_t>(-point), '0');
      out += digits;
    } else if (static_cast<size_t>(point) >= digits.size()) {
      out += digits;
      out.append(static_cast<size_t>(point) - digits.size(), '0');
      out += ".0";
    } else {
      out += digits.substr(0, point);
      out += '.';
      out += digits.substr(point);
    }
    return out;
  }
  out += digits.substr(0, 1);
  if (digits.size() > 1) {
    out += '.';
    out += digits.substr(1);
  }
  out += 'e';
  out += exp10 < 0 ? '-' : '+';
  const int a = exp10 < 0 ? -exp10 : exp10;
  if (a < 10) out += '0';
  out += std::to_string(a);
  return out;
}

}  // namespace tjson
}  // namespace text
}  // namespace ts
