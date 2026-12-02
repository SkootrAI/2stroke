#include "constrain/internal.h"
#include "constrain/test_util.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <regex>

#if defined(TWOSTROKE_HAVE_ICU)
#include <unicode/uregex.h>
#include <unicode/ustring.h>
#endif

namespace ts {
namespace constrain {
namespace testutil {

namespace {

std::vector<std::string> fragments() {
  return {
      "{\"", "\"}", "\":", "\":\"", "\",\"", "\",", "\"]", "[\"", "},{", "}", "{", "[", "]", "[]", "{}", "[{", "}]",
      "\":{\"", "\":[", "\": ", "\" :", ", ", ",\n", "\n", "\n  ", "  ", "    ", " ", "\t", "\r\n", "true", "false",
      "null", "nul", "tr", "fa", "lse", "ue", "123", "0", "0.", "0.5", ".5", "-1", "-", "e+", "e-", "E", "1e5", "42",
      "99", "100", "2024", "-0", "007", "name", "age", "\"name\"", "\"name\":", "\"age\":", "\"tags\":", "hello",
      " world", "world", "the", " the", "a", "ab", "abc", "\"a", "abc\"", "12\"", "x\"", "\"x\"", "\"\"", "\\",
      "\\\"", "\\n", "\\u00", "\\u", "41", "e9", "\\/", "é", "\xC3", "\xA9", "日本", "\xE6\x97", "\xA5", "\xF0\x9F",
      "\x98\x80", "😀", "\xED\xA0\x80", "\xC0\xAF", "\x01", "\x7F", "2024-", "01-", "-01", "T12:", "00:00", ":00Z",
      "Z", "+02:00", "12:34:56", "1999-12-31", "@", ".com", "user", "example", "http", "://", "550e8400",
      "-e29b-", "41d4", "a716", "446655440000", "192.", "168.", "0.1", "255", "id", "\"id\":", "\"type\":",
      "\"items\":", "type", "items", "value", "\"value\":", "kind", "\"kind\":\"", "red", "\"red\"", "green", "blue",
      "\"blue\"}", "location", "\"location\":\"", "unit", "celsius", "fahrenheit", "get_weather", "get", "_weather",
      "search", "\"query\":\"", "query", "{\"name\":\"", "\",\"args\":{", "\",\"args\":", "}}", "\"}}", "args",
      "abcdefghijklmnopqrstuvwxyzabcdefghijklmn", "                ", "\n\n", "\"\n", " \"", "\" ", "\",\n  \"",
      "\": \"", "1.25", "3.14159", "10", "1000", "-5", "e", ".", "+", "/", "ü", "ß", "中", "文",
  };
}

}  // namespace

const SynthVocab& synth() {
  static const SynthVocab v = [] {
    SynthVocab s;
    for (int b = 0; b < 256; ++b) {
      s.bytes.push_back(std::string(1, static_cast<char>(b)));
      s.special.push_back(0);
    }
    for (const std::string& f : fragments()) {
      if (std::find(s.bytes.begin(), s.bytes.end(), f) != s.bytes.end()) continue;
      s.bytes.push_back(f);
      s.special.push_back(0);
    }
    auto add_special = [&](const char* name) {
      s.bytes.push_back(name);
      s.special.push_back(1);
      return static_cast<TokenId>(s.bytes.size() - 1);
    };
    s.ids.message_model = add_special("<|message_model|>");
    s.ids.content_text = add_special("<|content_text|>");
    s.ids.end_sampling = add_special("<|content_model_end_sampling|>");
    s.ids.content_thinking = add_special("<|content_thinking|>");
    s.ids.end_message = add_special("<|end_message|>");
    s.ids.invoke_tool_json = add_special("<|content_invoke_tool_json|>");
    // An empty normal token is never allowed.
    s.bytes.push_back("");
    s.special.push_back(0);
    s.vocab = Vocabulary::build(s.bytes, s.special).value();
    return s;
  }();
  return v;
}

Options raw_options(const SynthVocab& v) {
  Options o;
  o.framing = Options::Framing::kRaw;
  o.ids = v.ids;
  o.end_ids = {v.ids.end_sampling};
  return o;
}

Options chat_options(const SynthVocab& v) {
  Options o;
  o.ids = v.ids;
  return o;
}

size_t code_points(const std::string& s) {
  size_t n = 0;
  for (char c : s) n += (static_cast<uint8_t>(c) & 0xC0) != 0x80;
  return n;
}

// ---- the independent validator ---------------------------------------------------------------------------
namespace {

bool pattern_matches(const std::string& pattern, const std::string& s) {
#if defined(TWOSTROKE_HAVE_ICU)
  auto to16 = [](const std::string& u8) {
    std::u16string out(u8.size() + 1, u'\0');
    int32_t len = 0;
    UErrorCode e = U_ZERO_ERROR;
    u_strFromUTF8(reinterpret_cast<UChar*>(&out[0]), static_cast<int32_t>(out.size()), &len, u8.data(),
                  static_cast<int32_t>(u8.size()), &e);
    out.resize(U_SUCCESS(e) ? static_cast<size_t>(len) : 0);
    return out;
  };
  const std::u16string p16 = to16(pattern), s16 = to16(s);
  UErrorCode err = U_ZERO_ERROR;
  UParseError pe;
  URegularExpression* re = uregex_open(reinterpret_cast<const UChar*>(p16.data()), static_cast<int32_t>(p16.size()), 0, &pe, &err);
  if (U_FAILURE(err)) return false;
  uregex_setText(re, reinterpret_cast<const UChar*>(s16.data()), static_cast<int32_t>(s16.size()), &err);
  const bool found = uregex_find(re, 0, &err);
  uregex_close(re);
  return U_SUCCESS(err) && found;
#else
  return std::regex_search(s, std::regex(pattern, std::regex::ECMAScript));
#endif
}

bool all_digits(const std::string& s, size_t a, size_t n) {
  if (a + n > s.size()) return false;
  for (size_t i = a; i < a + n; ++i)
    if (s[i] < '0' || s[i] > '9') return false;
  return true;
}

int num_at(const std::string& s, size_t a, size_t n) { return std::stoi(s.substr(a, n)); }

bool valid_date(const std::string& s, size_t a) {
  if (!(all_digits(s, a, 4) && s.size() > a + 9 && s[a + 4] == '-' && all_digits(s, a + 5, 2) && s[a + 7] == '-' &&
        all_digits(s, a + 8, 2)))
    return false;
  const int m = num_at(s, a + 5, 2), d = num_at(s, a + 8, 2);
  return m >= 1 && m <= 12 && d >= 1 && d <= 31;
}

bool valid_time(const std::string& s, size_t a) {
  if (!(all_digits(s, a, 2) && s.size() > a + 7 && s[a + 2] == ':' && all_digits(s, a + 3, 2) && s[a + 5] == ':' &&
        all_digits(s, a + 6, 2)))
    return false;
  if (num_at(s, a, 2) > 23 || num_at(s, a + 3, 2) > 59 || num_at(s, a + 6, 2) > 59) return false;
  size_t i = a + 8;
  if (i < s.size() && s[i] == '.') {
    size_t j = i + 1;
    while (j < s.size() && s[j] >= '0' && s[j] <= '9') ++j;
    if (j == i + 1 || j - i - 1 > 9) return false;
    i = j;
  }
  if (i < s.size() && s[i] == 'Z') return i + 1 == s.size();
  if (i < s.size() && (s[i] == '+' || s[i] == '-'))
    return i + 6 == s.size() && all_digits(s, i + 1, 2) && s[i + 3] == ':' && all_digits(s, i + 4, 2) &&
           num_at(s, i + 1, 2) <= 23 && num_at(s, i + 4, 2) <= 59;
  return false;
}

bool valid_format(const std::string& f, const std::string& s) {
  if (f == "date") return s.size() == 10 && valid_date(s, 0);
  if (f == "time") return valid_time(s, 0);
  if (f == "date-time") return s.size() > 11 && valid_date(s, 0) && s[10] == 'T' && valid_time(s, 11);
  if (f == "uuid") {
    if (s.size() != 36) return false;
    for (size_t i = 0; i < 36; ++i) {
      if (i == 8 || i == 13 || i == 18 || i == 23) {
        if (s[i] != '-') return false;
      } else if (!std::isxdigit(static_cast<unsigned char>(s[i]))) {
        return false;
      }
    }
    return true;
  }
  if (f == "ipv4") {
    int parts = 0;
    size_t i = 0;
    while (parts < 4) {
      size_t j = i;
      while (j < s.size() && s[j] >= '0' && s[j] <= '9') ++j;
      if (j == i || j - i > 3 || (j - i > 1 && s[i] == '0') || std::stoi(s.substr(i, j - i)) > 255) return false;
      ++parts;
      if (parts < 4) {
        if (j >= s.size() || s[j] != '.') return false;
        i = j + 1;
      } else {
        return j == s.size();
      }
    }
    return false;
  }
  if (f == "email") {
    const size_t at = s.find('@');
    if (at == std::string::npos || at == 0 || at > 64 || s.find('@', at + 1) != std::string::npos) return false;
    const std::string dom = s.substr(at + 1);
    const size_t dot = dom.rfind('.');
    if (dot == std::string::npos || dot == 0 || dom.size() - dot - 1 < 2) return false;
    for (size_t i = dot + 1; i < dom.size(); ++i)
      if (!std::isalpha(static_cast<unsigned char>(dom[i]))) return false;
    return true;
  }
  if (f == "hostname") {
    if (s.empty()) return false;
    size_t i = 0;
    while (i <= s.size()) {
      size_t j = s.find('.', i);
      if (j == std::string::npos) j = s.size();
      if (j == i) return false;
      for (size_t k = i; k < j; ++k)
        if (!std::isalnum(static_cast<unsigned char>(s[k])) && s[k] != '-') return false;
      if (s[i] == '-' || s[j - 1] == '-') return false;
      i = j + 1;
    }
    return true;
  }
  if (f == "uri") {
    const size_t c = s.find(':');
    if (c == std::string::npos || c == 0 || !std::isalpha(static_cast<unsigned char>(s[0])) || c + 1 == s.size())
      return false;
    for (size_t i = c + 1; i < s.size(); ++i) {
      const unsigned char ch = static_cast<unsigned char>(s[i]);
      if (ch == ' ' || ch == '<' || ch == '>' || (ch >= 0x09 && ch <= 0x0D)) return false;
    }
    return true;
  }
  return true;  // annotation-only formats
}

bool type_ok(const json::Value& v, const std::string& t) {
  if (t == "null") return v.is_null();
  if (t == "boolean") return v.is_bool();
  if (t == "string") return v.is_string();
  if (t == "object") return v.is_object();
  if (t == "array") return v.is_array();
  if (t == "number") return v.is_number();
  if (t == "integer") return v.is_number() && v.as_double() == std::floor(v.as_double());
  return false;
}

const json::Value* resolve(const json::Value& root, const std::string& ref) {
  const json::Value* v = &root;
  size_t i = 1;
  while (i < ref.size()) {
    size_t j = ref.find('/', i + 1);
    if (j == std::string::npos) j = ref.size();
    std::string t = ref.substr(i + 1, j - i - 1);
    std::string d;
    for (size_t k = 0; k < t.size(); ++k) {
      if (t[k] == '~' && k + 1 < t.size()) {
        d += t[k + 1] == '0' ? '~' : '/';
        ++k;
      } else if (t[k] == '%' && k + 2 < t.size()) {
        d += static_cast<char>(std::stoi(t.substr(k + 1, 2), nullptr, 16));
        k += 2;
      } else {
        d += t[k];
      }
    }
    if (v->is_array()) v = &v->as_array()[static_cast<size_t>(std::stoul(d))];
    else v = v->find(d);
    if (!v) return nullptr;
    i = j;
  }
  return v;
}

double num(const json::Value& v) { return v.as_double(); }

}  // namespace

std::string validate(const json::Value& v, const json::Value& s, const json::Value& root) {
  if (s.is_bool()) return s.as_bool() ? "" : "false schema";
  if (const json::Value* r = s.find("$ref")) {
    const json::Value* t = resolve(root, r->as_string());
    if (!t) return "unresolved ref";
    return validate(v, *t, root);
  }
  if (const json::Value* a = s.find("allOf"))
    for (const json::Value& x : a->as_array()) {
      std::string e = validate(v, x, root);
      if (!e.empty()) return "allOf: " + e;
    }
  if (const json::Value* a = s.find("anyOf")) {
    bool ok = false;
    for (const json::Value& x : a->as_array()) ok = ok || validate(v, x, root).empty();
    if (!ok) return "anyOf: no alternative matches";
  }
  if (const json::Value* a = s.find("oneOf")) {
    int n = 0;
    for (const json::Value& x : a->as_array()) n += validate(v, x, root).empty();
    if (n != 1) return "oneOf: " + std::to_string(n) + " alternatives match";
  }
  const json::Value* nullable = s.find("nullable");
  if (nullable && nullable->is_bool() && nullable->as_bool() && v.is_null()) return "";
  if (const json::Value* t = s.find("type")) {
    bool ok = false;
    if (t->is_string()) ok = type_ok(v, t->as_string());
    else
      for (const json::Value& x : t->as_array()) ok = ok || type_ok(v, x.as_string());
    if (!ok) return "type mismatch: " + json::serialize(v);
  }
  if (const json::Value* e = s.find("enum")) {
    bool ok = false;
    for (const json::Value& x : e->as_array()) {
      ok = ok || x == v;
      if (x.is_number() && v.is_number() && x.as_double() == v.as_double()) ok = true;
    }
    if (!ok) return "not in enum: " + json::serialize(v);
  }
  if (const json::Value* c = s.find("const")) {
    if (!(*c == v) && !(c->is_number() && v.is_number() && c->as_double() == v.as_double()))
      return "not const: " + json::serialize(v);
  }
  if (v.is_number()) {
    const double d = v.as_double();
    const json::Value* x;
    if ((x = s.find("minimum")) && d < num(*x)) return "below minimum";
    if ((x = s.find("maximum")) && d > num(*x)) return "above maximum";
    if ((x = s.find("exclusiveMinimum")) && x->is_number() && d <= num(*x)) return "not above exclusiveMinimum";
    if ((x = s.find("exclusiveMaximum")) && x->is_number() && d >= num(*x)) return "not below exclusiveMaximum";
    if ((x = s.find("multipleOf")) && std::fmod(d, num(*x)) != 0) return "not a multiple";
    if ((x = s.find("format")) && x->is_string()) {
      const std::string& f = x->as_string();
      if (f == "int32" && (d < -2147483648.0 || d > 2147483647.0)) return "not int32";
      if (f == "uint32" && (d < 0 || d > 4294967295.0)) return "not uint32";
    }
  }
  if (v.is_string()) {
    const std::string& str = v.as_string();
    const size_t cp = code_points(str);
    const json::Value* x;
    if ((x = s.find("minLength")) && cp < static_cast<size_t>(num(*x))) return "shorter than minLength";
    if ((x = s.find("maxLength")) && cp > static_cast<size_t>(num(*x))) return "longer than maxLength";
    if ((x = s.find("pattern")) && !pattern_matches(x->as_string(), str)) return "pattern mismatch: " + str;
    if ((x = s.find("format")) && x->is_string() && !valid_format(x->as_string(), str))
      return "format " + x->as_string() + " mismatch: " + str;
  }
  if (v.is_object()) {
    const json::Value* props = s.find("properties");
    const json::Value* add = s.find("additionalProperties");
    if (const json::Value* req = s.find("required"))
      for (const json::Value& r : req->as_array())
        if (!v.find(r.as_string())) return "missing required " + r.as_string();
    for (const json::Member& m : v.as_object()) {
      const json::Value* ps = props ? props->find(m.key) : nullptr;
      if (ps) {
        std::string e = validate(m.value, *ps, root);
        if (!e.empty()) return m.key + ": " + e;
      } else if (add) {
        std::string e = validate(m.value, *add, root);
        if (!e.empty()) return "additional " + m.key + ": " + e;
      }
    }
    const json::Value* x;
    if ((x = s.find("minProperties")) && v.size() < static_cast<size_t>(num(*x))) return "too few properties";
    if ((x = s.find("maxProperties")) && v.size() > static_cast<size_t>(num(*x))) return "too many properties";
  }
  if (v.is_array()) {
    const json::Array& a = v.as_array();
    const json::Value* prefix = s.find("prefixItems");
    const json::Value* items = s.find("items");
    const json::Value* rest = items;
    if (items && items->is_array()) {
      prefix = items;
      rest = s.find("additionalItems");
    }
    for (size_t i = 0; i < a.size(); ++i) {
      const json::Value* is = nullptr;
      if (prefix && i < prefix->size()) is = &prefix->as_array()[i];
      else is = rest;
      if (!is) continue;
      std::string e = validate(a[i], *is, root);
      if (!e.empty()) return "[" + std::to_string(i) + "]: " + e;
    }
    const json::Value* x;
    if ((x = s.find("minItems")) && a.size() < static_cast<size_t>(num(*x))) return "too few items";
    if ((x = s.find("maxItems")) && a.size() > static_cast<size_t>(num(*x))) return "too many items";
  }
  return "";
}

std::string validate_text(const std::string& doc, const std::string& schema_json) {
  auto d = json::parse(doc);
  if (!d.is_ok()) return "does not parse: " + d.status().message() + " in " + doc;
  auto s = json::parse(schema_json);
  if (!s.is_ok()) return "schema does not parse";
  std::string e = validate(d.value(), s.value(), s.value());
  return e.empty() ? e : e + " in " + doc;
}

// ---- random walks -------------------------------------------------------------------------------------------
WalkResult random_walk(const std::shared_ptr<const Constraint>& c, const std::shared_ptr<const Vocabulary>& vocab,
                       const std::vector<std::string>& bytes, const WalkOptions& o) {
  WalkResult r;
  Matcher m(c, vocab);
  std::unique_ptr<Matcher> shadow;
  if (o.cross_check) {
    shadow = std::make_unique<Matcher>(c, vocab);
  }
  std::mt19937_64 rng(o.seed);
  const ControlIds& ids = c->options().ids;
  std::vector<TokenId> allowed;
  const size_t words = vocab->mask_words();
  const size_t n = vocab->size();
  while (!m.done()) {
    if (r.steps >= o.hard_cap) {
      r.error = "walk did not finish within " + std::to_string(o.hard_cap) + " tokens; body so far: " + m.body();
      return r;
    }
    const uint32_t* mask = m.mask();
    if (!mask) {
      r.error = "mask() is null before done()";
      return r;
    }
    allowed.clear();
    for (size_t w = 0; w < words; ++w)
      for (uint32_t bits = mask[w]; bits; bits &= bits - 1) {
        const size_t id = w * 32 + static_cast<size_t>(__builtin_ctz(bits));
        if (id >= n) {
          r.error = "mask bit set beyond the vocabulary";
          return r;
        }
        allowed.push_back(static_cast<TokenId>(id));
      }
    if (allowed.empty()) {
      r.error = "empty mask in a reachable state; body so far: '" + m.body() + "'";
      return r;
    }
    if (shadow) {
      size_t k = 0;
      for (size_t id = 0; id < n; ++id) {
        const bool in_mask = k < allowed.size() && allowed[k] == static_cast<TokenId>(id);
        if (in_mask) ++k;
        if (shadow->allowed(static_cast<TokenId>(id)) != in_mask) {
          r.error = "mask and allowed() disagree on id " + std::to_string(id) + " ('" + bytes[id] + "'), mask " +
                    (in_mask ? "allows" : "forbids") + " it; body so far: '" + m.body() + "'";
          return r;
        }
      }
    }
    TokenId pick = -1;
    if (r.steps >= o.soft_budget) {
      // Steer toward the end: end tokens, then tokens with a closer (the shortest), then the shortest.
      for (TokenId id : allowed)
        if (id == ids.end_message || id == ids.end_sampling || id == ids.invoke_tool_json ||
            (id == ids.content_text))
          pick = id;
      for (TokenId e : c->options().end_ids)
        if (std::binary_search(allowed.begin(), allowed.end(), e)) pick = e;
      if (pick < 0) {
        std::vector<TokenId> best;
        size_t best_len = SIZE_MAX;
        for (TokenId id : allowed) {
          const std::string& b = bytes[static_cast<size_t>(id)];
          const bool closer = b.find_first_of("\"}]") != std::string::npos && b.find_first_of("{[") == std::string::npos;
          if (closer && b.size() < best_len) {
            best.clear();
            best_len = b.size();
          }
          if (closer && b.size() == best_len) best.push_back(id);
        }
        if (best.empty() || (rng() % 4 == 0 && r.steps < o.soft_budget * 4)) {
          best.clear();
          best_len = SIZE_MAX;
          for (TokenId id : allowed) {
            const std::string& b = bytes[static_cast<size_t>(id)];
            if (b.find_first_of("{[") != std::string::npos && allowed.size() > 1) continue;
            if (b.size() < best_len) {
              best.clear();
              best_len = b.size();
            }
            if (b.size() == best_len) best.push_back(id);
          }
          if (best.empty()) best = allowed;
        }
        pick = best[rng() % best.size()];
      }
    } else {
      pick = allowed[rng() % allowed.size()];
    }
    // Capture the body before an end token resets or completes it.
    const bool ending = m.can_end() && vocab->index().special[static_cast<size_t>(pick)] &&
                        pick != ids.content_thinking && !(pick == ids.invoke_tool_json);
    if (ending) r.bodies.push_back(m.body());
    Status st = m.advance(pick);
    if (!st.is_ok()) {
      r.error = "advance rejected an id from the mask: " + st.message();
      return r;
    }
    if (shadow) {
      Status s2 = shadow->advance(pick);
      if (!s2.is_ok()) {
        r.error = "shadow advance failed: " + s2.message();
        return r;
      }
    }
    r.tokens.push_back(pick);
    ++r.steps;
  }
  r.finished = true;
  return r;
}

}  // namespace testutil
}  // namespace constrain
}  // namespace ts
