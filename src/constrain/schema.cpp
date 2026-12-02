// JSON schema -> grammar nodes (internal.h), and pass 2 over the finished grammar.
//
// Supported keywords (everything else that constrains values is rejected by name):
//   type (a name or a list), enum, const, nullable (OpenAPI), $ref to "#..." JSON pointers
//   ($defs / definitions, recursion allowed), anyOf / oneOf (alternatives must differ in their
//   first byte, see below), allOf with one member, properties, required, additionalProperties,
//   minProperties, maxProperties, items, prefixItems, additionalItems (with a list `items`),
//   minItems, maxItems, minLength, maxLength, pattern, format, minimum, maximum,
//   exclusiveMinimum, exclusiveMaximum (number or draft-4 boolean form), multipleOf 1.
// Annotations (title, description, default, examples, $schema, $id, $comment, ...) and unknown
// keywords are ignored, as JSON Schema treats unknown keywords as annotations.
//
// Choices that make the generated language a subset of the schema's (always valid output):
//  - additionalProperties absent: with declared properties, only those are generated; without
//    any, the object takes any keys (true or a schema allow undeclared keys either way).
//  - With prefixItems / a list `items` and no rule for later items, no later items are generated.
//  - enum / const values are generated in compact serialization.
//
// The machine picks the alternative of a union by the first byte of the value, so unions whose
// alternatives can start with the same byte are merged when that is exact (literal sets; an
// integer inside an unbounded number) and rejected otherwise.
#include <algorithm>
#include <cmath>
#include <map>
#include <set>

#include "constrain/internal.h"
#include "server/json.h"

namespace ts {
namespace constrain {
namespace detail {

// ---- literal tries --------------------------------------------------------------------------------------
bool LitTrie::add(std::string_view s, int32_t value) {
  int32_t n = 0;
  std::vector<int32_t> path = {0};
  for (char ch : s) {
    const uint8_t b = static_cast<uint8_t>(ch);
    int32_t c = child(n, b);
    if (c < 0) {
      c = static_cast<int32_t>(nodes.size());
      nodes.emplace_back();
      auto& kids = nodes[static_cast<size_t>(n)].kids;
      auto it = std::lower_bound(kids.begin(), kids.end(), std::make_pair(b, int32_t(-1)));
      kids.insert(it, {b, c});
    }
    n = c;
    path.push_back(n);
  }
  if (nodes[static_cast<size_t>(n)].value >= 0) return false;
  nodes[static_cast<size_t>(n)].value = value;
  if (value >= 0 && value < 64)
    for (int32_t p : path) nodes[static_cast<size_t>(p)].sub |= 1ull << value;
  return true;
}

void LitTrie::all_strings(std::vector<std::string>* out) const {
  std::string cur;
  struct It {
    int32_t node;
    size_t kid;
  };
  std::vector<It> st = {{0, 0}};
  if (nodes[0].value >= 0) out->push_back(cur);
  while (!st.empty()) {
    It& it = st.back();
    const N& n = nodes[static_cast<size_t>(it.node)];
    if (it.kid == n.kids.size()) {
      st.pop_back();
      if (!cur.empty()) cur.pop_back();
      continue;
    }
    const auto k = n.kids[it.kid++];
    cur.push_back(static_cast<char>(k.first));
    if (nodes[static_cast<size_t>(k.second)].value >= 0) out->push_back(cur);
    st.push_back({k.second, 0});
  }
}

int32_t Grammar::add_literal(const std::vector<std::string>& values, const std::string& where) {
  LitTrie t;
  int32_t v = 0;
  for (const std::string& s : values)
    if (t.add(s, v)) ++v;
  tries.push_back(std::move(t));
  Node n;
  n.kind = NodeKind::kLiteral;
  n.where = where;
  n.trie = static_cast<int32_t>(tries.size()) - 1;
  return add(std::move(n));
}

void make_any(Grammar* g) {
  if (g->any >= 0) return;
  Node u;
  u.kind = NodeKind::kUnion;
  u.where = "(any)";
  g->any = g->add(u);
  Node o;
  o.kind = NodeKind::kObject;
  o.where = "(any object)";
  o.extra = true;
  o.additional = g->any;
  g->any_object = g->add(o);
  Node a;
  a.kind = NodeKind::kArray;
  a.where = "(any array)";
  a.items = g->any;
  g->any_array = g->add(a);
  Node s;
  s.kind = NodeKind::kString;
  s.where = "(any string)";
  g->free_string = g->add(s);
  Node num;
  num.kind = NodeKind::kNumber;
  num.where = "(any number)";
  g->number = g->add(num);
  const int32_t lits = g->add_literal({"true", "false", "null"}, "(any literal)");
  g->nodes[static_cast<size_t>(g->any)].alts = {g->any_object, g->any_array, g->free_string, g->number, lits};
}

// ---- schema compilation -------------------------------------------------------------------------------
namespace {

constexpr int kMaxProps = 64;
constexpr int kMaxBoundedDfaStates = 20000;
constexpr double kIntLimit = 999999999999999999.0;  // 18 digits (machine.cpp kIntDigitsInteger)
constexpr double kNumLimit = 9999999999999998.0;    // 16 integer digits (kIntDigitsNumber)

Status bad(const std::string& where, const std::string& what) {
  return Status(StatusCode::kInvalidArgument, "constrain: schema at " + where + ": " + what);
}

std::string ptr_escape(const std::string& k) {
  std::string o;
  for (char c : k) {
    if (c == '~') o += "~0";
    else if (c == '/') o += "~1";
    else o += c;
  }
  return o;
}

bool is_annotation(const std::string& k) {
  static const std::set<std::string> a = {
      "title", "description", "default", "examples", "$schema", "$id", "$comment", "$defs", "definitions",
      "deprecated", "readOnly", "writeOnly", "$anchor", "$vocabulary", "contentMediaType", "contentEncoding",
      "contentSchema", "discriminator", "example", "externalDocs", "xml", "name", "strict", "nullable"};
  return a.count(k) || (k.size() > 2 && k[0] == 'x' && k[1] == '-');
}

const char* unsupported_keyword(const std::string& k) {
  static const std::map<std::string, const char*> u = {
      {"not", "'not'"},
      {"if", "'if' / 'then' / 'else'"},
      {"then", "'if' / 'then' / 'else'"},
      {"else", "'if' / 'then' / 'else'"},
      {"dependentRequired", "'dependentRequired'"},
      {"dependentSchemas", "'dependentSchemas'"},
      {"dependencies", "'dependencies'"},
      {"patternProperties", "'patternProperties'"},
      {"propertyNames", "'propertyNames'"},
      {"unevaluatedProperties", "'unevaluatedProperties'"},
      {"unevaluatedItems", "'unevaluatedItems'"},
      {"contains", "'contains'"},
      {"minContains", "'minContains'"},
      {"maxContains", "'maxContains'"},
      {"$dynamicRef", "'$dynamicRef'"},
      {"$recursiveRef", "'$recursiveRef'"},
      {"$dynamicAnchor", "'$dynamicAnchor'"},
      {"$recursiveAnchor", "'$recursiveAnchor'"},
  };
  auto it = u.find(k);
  return it == u.end() ? nullptr : it->second;
}

enum TypeBit : unsigned { kTNull = 1, kTBool = 2, kTInt = 4, kTNum = 8, kTStr = 16, kTObj = 32, kTArr = 64 };

unsigned json_type_bits(const json::Value& v) {
  switch (v.type()) {
    case json::Type::kNull: return kTNull;
    case json::Type::kBool: return kTBool;
    case json::Type::kNumber: {
      if (v.is_integer()) return kTInt | kTNum;
      const double d = v.as_double();
      return d == std::floor(d) ? (kTInt | kTNum) : kTNum;
    }
    case json::Type::kString: return kTStr;
    case json::Type::kArray: return kTArr;
    case json::Type::kObject: return kTObj;
  }
  return 0;
}

bool plain_key(const std::string& s) {
  for (char c : s)
    if (!string_plain_byte(static_cast<uint8_t>(c))) return false;
  return true;
}

class Compiler {
 public:
  Compiler(Grammar* g, const json::Value& root, std::string prefix) : g_(g), root_(root), prefix_(std::move(prefix)) {}

  Result<int32_t> compile(const json::Value& s, const std::string& where) {
    if (++depth_ > 256) return bad(where, "schema nesting deeper than 256");
    auto r = compile_inner(s, where);
    --depth_;
    return r;
  }

 private:
  Result<int32_t> compile_inner(const json::Value& s, const std::string& where) {
    if (s.is_bool()) {
      if (s.as_bool()) return g_->any;
      return bad(where, "the schema 'false' matches nothing");
    }
    if (!s.is_object()) return bad(where, "a schema must be an object or a boolean");
    // Keywords we cannot enforce.
    for (const json::Member& m : s.as_object()) {
      if (const char* u = unsupported_keyword(m.key)) return bad(where, std::string("unsupported keyword ") + u);
      if (m.key == "uniqueItems" && m.value.is_bool() && m.value.as_bool())
        return bad(where, "unsupported keyword 'uniqueItems': true");
    }
    std::vector<std::string> validation;  // keywords other than annotations and composition
    for (const json::Member& m : s.as_object())
      if (!is_annotation(m.key) && m.key != "$ref" && m.key != "anyOf" && m.key != "oneOf" && m.key != "allOf")
        validation.push_back(m.key);
    const json::Value* ref = s.find("$ref");
    const json::Value* any_of = s.find("anyOf");
    const json::Value* one_of = s.find("oneOf");
    const json::Value* all_of = s.find("allOf");
    const int compositions = (ref != nullptr) + (any_of != nullptr) + (one_of != nullptr) + (all_of != nullptr);
    if (compositions > 1) return bad(where, "more than one of $ref / anyOf / oneOf / allOf in one schema");
    if (compositions == 1 && !validation.empty())
      return bad(where, "keyword '" + validation[0] + "' next to $ref / anyOf / oneOf / allOf (unsupported)");
    int32_t out = -1;
    if (ref) {
      TS_ASSIGN_OR_RETURN(out, compile_ref(*ref, where));
    } else if (all_of) {
      if (!all_of->is_array() || all_of->size() != 1)
        return bad(where + "/allOf", "allOf is supported with exactly one member");
      TS_ASSIGN_OR_RETURN(out, compile(all_of->as_array()[0], where + "/allOf/0"));
    } else if (any_of || one_of) {
      const json::Value& list = any_of ? *any_of : *one_of;
      const std::string w = where + (any_of ? "/anyOf" : "/oneOf");
      if (!list.is_array() || list.size() == 0) return bad(w, "must be a non-empty array");
      Node u;
      u.kind = NodeKind::kUnion;
      u.where = w;
      u.one_of = one_of != nullptr;
      for (size_t i = 0; i < list.size(); ++i) {
        int32_t a = -1;
        TS_ASSIGN_OR_RETURN(a, compile(list.as_array()[i], w + "/" + std::to_string(i)));
        u.alts.push_back(a);
      }
      out = g_->add(std::move(u));
    } else {
      TS_ASSIGN_OR_RETURN(out, compile_typed(s, where));
    }
    const json::Value* nullable = s.find("nullable");
    if (nullable && nullable->is_bool() && nullable->as_bool()) {
      Node u;
      u.kind = NodeKind::kUnion;
      u.where = where;
      u.alts = {out, g_->add_literal({"null"}, where + "/nullable")};
      out = g_->add(std::move(u));
    }
    return out;
  }

  Result<int32_t> compile_ref(const json::Value& ref, const std::string& where) {
    if (!ref.is_string()) return bad(where + "/$ref", "must be a string");
    const std::string& r = ref.as_string();
    if (r.empty() || r[0] != '#') return bad(where + "/$ref", "only local references (\"#...\") are supported: '" + r + "'");
    auto it = refs_.find(r);
    if (it != refs_.end()) return it->second;
    // Resolve the JSON pointer.
    const json::Value* v = &root_;
    std::string path = r.substr(1);
    size_t i = 0;
    if (!path.empty() && path[0] != '/') return bad(where + "/$ref", "anchors are not supported: '" + r + "'");
    while (i < path.size()) {
      size_t j = path.find('/', i + 1);
      if (j == std::string::npos) j = path.size();
      std::string tok = path.substr(i + 1, j - i - 1);
      std::string dec;
      for (size_t k = 0; k < tok.size(); ++k) {
        if (tok[k] == '~' && k + 1 < tok.size() && (tok[k + 1] == '0' || tok[k + 1] == '1')) {
          dec += tok[k + 1] == '0' ? '~' : '/';
          ++k;
        } else if (tok[k] == '%' && k + 2 < tok.size() && std::isxdigit(static_cast<unsigned char>(tok[k + 1])) &&
                   std::isxdigit(static_cast<unsigned char>(tok[k + 2]))) {
          dec += static_cast<char>(std::stoi(tok.substr(k + 1, 2), nullptr, 16));
          k += 2;
        } else {
          dec += tok[k];
        }
      }
      if (v->is_object()) {
        v = v->find(dec);
      } else if (v->is_array()) {
        char* end = nullptr;
        const long idx = std::strtol(dec.c_str(), &end, 10);
        v = (end && *end == 0 && !dec.empty() && idx >= 0 && static_cast<size_t>(idx) < v->size())
                ? &v->as_array()[static_cast<size_t>(idx)]
                : nullptr;
      } else {
        v = nullptr;
      }
      if (!v) return bad(where + "/$ref", "unresolved reference '" + r + "'");
      i = j;
    }
    // A placeholder union with one alternative lets the target refer back to itself.
    Node ph;
    ph.kind = NodeKind::kUnion;
    ph.where = prefix_ + r.substr(1);
    const int32_t id = g_->add(std::move(ph));
    refs_[r] = id;
    int32_t target = -1;
    TS_ASSIGN_OR_RETURN(target, compile(*v, prefix_ + r.substr(1)));
    g_->nodes[static_cast<size_t>(id)].alts = {target};
    return id;
  }

  Result<unsigned> type_bits(const json::Value& s, const std::string& where) {
    const json::Value* t = s.find("type");
    if (!t) {
      unsigned bits = 0;
      for (const json::Member& m : s.as_object()) {
        const std::string& k = m.key;
        if (k == "properties" || k == "required" || k == "additionalProperties" || k == "minProperties" ||
            k == "maxProperties")
          bits |= kTObj;
        else if (k == "items" || k == "prefixItems" || k == "additionalItems" || k == "minItems" || k == "maxItems")
          bits |= kTArr;
        else if (k == "minLength" || k == "maxLength" || k == "pattern" || k == "format")
          bits |= kTStr;
        else if (k == "minimum" || k == "maximum" || k == "exclusiveMinimum" || k == "exclusiveMaximum" ||
                 k == "multipleOf")
          bits |= kTNum;
      }
      return bits ? bits : (kTNull | kTBool | kTNum | kTStr | kTObj | kTArr);
    }
    std::vector<const json::Value*> names;
    if (t->is_string()) {
      names.push_back(t);
    } else if (t->is_array()) {
      for (const json::Value& v : t->as_array()) names.push_back(&v);
    } else {
      return bad(where + "/type", "must be a string or an array of strings");
    }
    unsigned bits = 0;
    for (const json::Value* n : names) {
      if (!n->is_string()) return bad(where + "/type", "must be a string or an array of strings");
      const std::string& x = n->as_string();
      if (x == "null") bits |= kTNull;
      else if (x == "boolean") bits |= kTBool;
      else if (x == "integer") bits |= kTInt;
      else if (x == "number") bits |= kTNum;
      else if (x == "string") bits |= kTStr;
      else if (x == "object") bits |= kTObj;
      else if (x == "array") bits |= kTArr;
      else return bad(where + "/type", "unknown type '" + x + "'");
    }
    if (bits == 0) return bad(where + "/type", "an empty type list matches nothing");
    return bits;
  }

  Result<int32_t> compile_typed(const json::Value& s, const std::string& where) {
    unsigned bits = 0;
    TS_ASSIGN_OR_RETURN(bits, type_bits(s, where));
    const json::Value* en = s.find("enum");
    const json::Value* cn = s.find("const");
    if (en || cn) {
      std::vector<const json::Value*> vals;
      if (en) {
        if (!en->is_array()) return bad(where + "/enum", "must be an array");
        for (const json::Value& v : en->as_array())
          if (!cn || v == *cn) vals.push_back(&v);
      } else {
        vals.push_back(cn);
      }
      std::vector<std::string> lits;
      for (const json::Value* v : vals) {
        if (!(json_type_bits(*v) & bits)) continue;
        if (v->is_number() && !(bits & kTNum) && !v->is_integer()) {
          // An integral double for an integer type: write it as an integer.
          lits.push_back(json::serialize(json::Value(static_cast<int64_t>(v->as_double()))));
          continue;
        }
        lits.push_back(json::serialize(*v));
      }
      if (lits.empty()) return bad(where, en ? "no enum value matches the schema's type" : "the const value does not match the schema's type");
      return g_->add_literal(lits, where + (cn ? "/const" : "/enum"));
    }
    if (bits & kTNum) bits &= ~kTInt;
    std::vector<int32_t> alts;
    std::vector<std::string> lits;
    if (bits & kTBool) {
      lits.push_back("true");
      lits.push_back("false");
    }
    if (bits & kTNull) lits.push_back("null");
    if (!lits.empty()) alts.push_back(g_->add_literal(lits, where));
    if (bits & (kTInt | kTNum)) {
      int32_t n = -1;
      TS_ASSIGN_OR_RETURN(n, compile_number(s, where, (bits & kTInt) != 0));
      alts.push_back(n);
    }
    if (bits & kTStr) {
      int32_t n = -1;
      TS_ASSIGN_OR_RETURN(n, compile_string(s, where));
      alts.push_back(n);
    }
    if (bits & kTObj) {
      int32_t n = -1;
      TS_ASSIGN_OR_RETURN(n, compile_object(s, where));
      alts.push_back(n);
    }
    if (bits & kTArr) {
      int32_t n = -1;
      TS_ASSIGN_OR_RETURN(n, compile_array(s, where));
      alts.push_back(n);
    }
    if (alts.size() == 1) return alts[0];
    Node u;
    u.kind = NodeKind::kUnion;
    u.where = where;
    u.alts = alts;
    return g_->add(std::move(u));
  }

  Result<int64_t> count(const json::Value& s, const char* key, const std::string& where, int64_t dflt) {
    const json::Value* v = s.find(key);
    if (!v) return dflt;
    int64_t x = 0;
    if (!v->is_number()) return bad(where + "/" + key, "must be a non-negative integer");
    if (!v->get_int64(&x)) {
      const double d = v->as_double();
      if (d != std::floor(d) || d < 0) return bad(where + "/" + key, "must be a non-negative integer");
      x = d > 1e9 ? static_cast<int64_t>(1e9) : static_cast<int64_t>(d);
    }
    if (x < 0) return bad(where + "/" + key, "must be a non-negative integer");
    return std::min<int64_t>(x, kInf);
  }

  Result<int32_t> compile_number(const json::Value& s, const std::string& where, bool integer) {
    Node n;
    n.kind = integer ? NodeKind::kInteger : NodeKind::kNumber;
    n.where = where;
    if (const json::Value* m = s.find("multipleOf")) {
      if (!m->is_number() || m->as_double() != 1.0)
        return bad(where + "/multipleOf", "only multipleOf 1 is supported");
      n.kind = NodeKind::kInteger;
      integer = true;
    }
    auto num = [&](const char* k, double* out) -> Result<bool> {
      const json::Value* v = s.find(k);
      if (!v || v->is_bool()) return false;
      if (!v->is_number()) return bad(where + "/" + k, "must be a number");
      *out = v->as_double();
      return true;
    };
    double mn = 0, mx = 0, emn = 0, emx = 0;
    bool has_mn = false, has_mx = false, has_emn = false, has_emx = false;
    TS_ASSIGN_OR_RETURN(has_mn, num("minimum", &mn));
    TS_ASSIGN_OR_RETURN(has_mx, num("maximum", &mx));
    TS_ASSIGN_OR_RETURN(has_emn, num("exclusiveMinimum", &emn));
    TS_ASSIGN_OR_RETURN(has_emx, num("exclusiveMaximum", &emx));
    // Draft 4: boolean exclusiveMinimum / exclusiveMaximum modify minimum / maximum.
    if (const json::Value* b = s.find("exclusiveMinimum"); b && b->is_bool() && b->as_bool() && has_mn) {
      has_emn = true;
      emn = mn;
      has_mn = false;
    }
    if (const json::Value* b = s.find("exclusiveMaximum"); b && b->is_bool() && b->as_bool() && has_mx) {
      has_emx = true;
      emx = mx;
      has_mx = false;
    }
    if (const json::Value* f = s.find("format"); f && f->is_string()) {
      const std::string& x = f->as_string();
      double lo = 0, hi = 0;
      bool known = true;
      if (x == "int32") lo = -2147483648.0, hi = 2147483647.0;
      else if (x == "uint32") lo = 0, hi = 4294967295.0;
      else if (x == "int64") lo = -kIntLimit, hi = kIntLimit;
      else if (x == "uint64") lo = 0, hi = kIntLimit;
      else if (x == "float" || x == "double") known = false, lo = hi = 0;
      else return bad(where + "/format", "unsupported number format '" + x + "' (int32, int64, uint32, uint64, float, double)");
      if (known) {
        integer = true;
        n.kind = integer ? NodeKind::kInteger : NodeKind::kNumber;
        if (!has_mn || mn < lo) mn = lo, has_mn = true;
        if (!has_mx || mx > hi) mx = hi, has_mx = true;
      }
    }
    if (integer) {
      int64_t lo = static_cast<int64_t>(-kIntLimit), hi = static_cast<int64_t>(kIntLimit);
      bool hl = false, hh = false;
      auto clamp = [](double d) { return std::max(-kIntLimit, std::min(kIntLimit, d)); };
      if (has_mn) lo = std::max(lo, static_cast<int64_t>(clamp(std::ceil(mn)))), hl = true;
      if (has_emn) lo = std::max(lo, static_cast<int64_t>(clamp(std::floor(emn) + 1))), hl = true;
      if (has_mx) hi = std::min(hi, static_cast<int64_t>(clamp(std::floor(mx)))), hh = true;
      if (has_emx) hi = std::min(hi, static_cast<int64_t>(clamp(std::ceil(emx) - 1))), hh = true;
      if ((has_mn && mn > kIntLimit) || (has_emn && emn >= kIntLimit) || (has_mx && mx < -kIntLimit) ||
          (has_emx && emx <= -kIntLimit))
        return bad(where, "integer bounds outside +-(10^18 - 1), the longest integers generated");
      if (lo > hi) return bad(where, "no integer satisfies the bounds");
      n.has_lo = hl;
      n.has_hi = hh;
      n.ilo = lo;
      n.ihi = hi;
      return g_->add(std::move(n));
    }
    if (has_mn) n.has_lo = true, n.lo = mn;
    if (has_emn && (!n.has_lo || emn >= n.lo)) n.has_lo = true, n.lo = emn, n.lo_ex = true;
    if (has_mx) n.has_hi = true, n.hi = mx;
    if (has_emx && (!n.has_hi || emx <= n.hi)) n.has_hi = true, n.hi = emx, n.hi_ex = true;
    if ((n.has_lo && n.lo >= kNumLimit) || (n.has_hi && n.hi <= -kNumLimit))
      return bad(where, "number bounds beyond 10^16, the largest numbers generated with bounds");
    if (n.has_lo && n.has_hi) {
      if (n.lo > n.hi || (n.lo == n.hi && (n.lo_ex || n.hi_ex))) return bad(where, "no number satisfies the bounds");
      if ((n.lo_ex || n.hi_ex) && n.hi - n.lo < 1e-12 * std::max(1.0, std::fabs(n.lo)))
        return bad(where, "the bounds leave a range too narrow for 16 fraction digits");
    }
    return g_->add(std::move(n));
  }

  Result<int32_t> compile_string(const json::Value& s, const std::string& where) {
    Node n;
    n.kind = NodeKind::kString;
    n.where = where;
    int64_t mn = 0, mx = kInf;
    TS_ASSIGN_OR_RETURN(mn, count(s, "minLength", where, 0));
    TS_ASSIGN_OR_RETURN(mx, count(s, "maxLength", where, kInf));
    if (mn > mx) return bad(where, "minLength > maxLength");
    n.min_len = static_cast<int32_t>(mn);
    n.max_len = static_cast<int32_t>(mx);
    const json::Value* pat = s.find("pattern");
    const json::Value* fmt = s.find("format");
    if (pat && fmt && fmt->is_string() && format_pattern(fmt->as_string()))
      return bad(where, "'pattern' together with 'format' is unsupported");
    if (pat) {
      if (!pat->is_string()) return bad(where + "/pattern", "must be a string");
      TS_ASSIGN_OR_RETURN(n.dfa, compile_regex(pat->as_string(), g_, where + "/pattern"));
    } else if (fmt) {
      if (!fmt->is_string()) return bad(where + "/format", "must be a string");
      const char* p = format_pattern(fmt->as_string());
      if (!p)
        return bad(where + "/format",
                   "unsupported string format '" + fmt->as_string() +
                       "' (supported: date, time, date-time, uuid, email, ipv4, hostname, uri)");
      TS_ASSIGN_OR_RETURN(n.dfa, compile_regex(p, g_, where + "/format"));
    }
    if (n.dfa >= 0 && (n.min_len > 0 || n.max_len < kInf)) {
      TS_ASSIGN_OR_RETURN(n.dfa, bounded_dfa(n.dfa, n.min_len, n.max_len, where));
      n.min_len = 0;
      n.max_len = kInf;
    }
    return g_->add(std::move(n));
  }

  // The product of a pattern DFA with a code point counter: lengths become part of the DFA, so
  // the walk never runs into a string that cannot end.
  Result<int32_t> bounded_dfa(int32_t di, int32_t lo, int32_t hi, const std::string& where) {
    const Dfa d = g_->dfas[static_cast<size_t>(di)];
    const int32_t cap = hi < kInf ? hi : lo;
    std::map<std::pair<int32_t, int32_t>, int32_t> ids;
    std::vector<std::pair<int32_t, int32_t>> states;
    Dfa out;
    out.start = 0;
    ids[{d.start, 0}] = 0;
    states.push_back({d.start, 0});
    for (size_t k = 0; k < states.size(); ++k) {
      if (states.size() > static_cast<size_t>(kMaxBoundedDfaStates))
        return bad(where, "pattern/format with these length bounds is too complex (automaton too large)");
      if (static_cast<int64_t>(states.size()) > g_->dfa_states_left)
        return bad(where, "pattern/format with these length bounds is too complex (the schema's patterns together "
                          "need too many automaton states)");
      const auto st = states[k];
      out.base_state.push_back(st.first);
      out.count.push_back(st.second);
      out.accept.push_back(d.accept[static_cast<size_t>(st.first)] && st.second >= lo ? 1 : 0);
      out.next.resize(out.next.size() + 256, -1);
      for (int b = 0; b < 256; ++b) {
        const int32_t t = d.next[static_cast<size_t>(st.first) * 256 + static_cast<size_t>(b)];
        if (t < 0) continue;
        int32_t c = st.second + ((b & 0xC0) != 0x80 ? 1 : 0);
        if (hi < kInf && c > hi) continue;
        if (hi >= kInf) c = std::min(c, cap);
        auto key = std::make_pair(t, c);
        auto it = ids.find(key);
        int32_t id;
        if (it == ids.end()) {
          id = static_cast<int32_t>(states.size());
          ids[key] = id;
          states.push_back(key);
        } else {
          id = it->second;
        }
        out.next[k * 256 + static_cast<size_t>(b)] = id;
      }
    }
    out.base = di;
    out.lo = lo;
    out.hi = hi;
    if (!prune_dfa(&out)) return bad(where, "no string matches the pattern/format within minLength/maxLength");
    g_->dfa_states_left -= out.states();
    g_->dfas.push_back(std::move(out));
    return static_cast<int32_t>(g_->dfas.size()) - 1;
  }

  Result<int32_t> compile_object(const json::Value& s, const std::string& where) {
    Node n;
    n.kind = NodeKind::kObject;
    n.where = where;
    const json::Value* props = s.find("properties");
    if (props && !props->is_object()) return bad(where + "/properties", "must be an object");
    const json::Value* add = s.find("additionalProperties");
    if (add) {
      if (add->is_bool()) {
        n.extra = add->as_bool();
        n.additional = n.extra ? g_->any : -1;
      } else {
        n.extra = true;
        TS_ASSIGN_OR_RETURN(n.additional, compile(*add, where + "/additionalProperties"));
      }
    }
    // additionalProperties absent: with no declared properties, any object (as the schema says);
    // with declared properties, only those are generated (a subset, always valid).
    if (!add && (!props || props->size() == 0)) {
      n.extra = true;
      n.additional = g_->any;
    }
    LitTrie keys;
    if (props) {
      if (props->size() > static_cast<size_t>(kMaxProps))
        return bad(where + "/properties", "more than 64 properties are unsupported");
      for (const json::Member& m : props->as_object()) {
        const std::string w = where + "/properties/" + ptr_escape(m.key);
        if (!plain_key(m.key)) return bad(w, "property names that need escaping in JSON are unsupported");
        Prop p;
        p.name = m.key;
        TS_ASSIGN_OR_RETURN(p.node, compile(m.value, w));
        keys.add(p.name, static_cast<int32_t>(n.props.size()));
        n.props.push_back(std::move(p));
      }
    }
    if (const json::Value* req = s.find("required")) {
      if (!req->is_array()) return bad(where + "/required", "must be an array of strings");
      for (const json::Value& r : req->as_array()) {
        if (!r.is_string()) return bad(where + "/required", "must be an array of strings");
        size_t i = 0;
        while (i < n.props.size() && n.props[i].name != r.as_string()) ++i;
        if (i == n.props.size()) {
          // additionalProperties absent: the key is allowed by the schema, with any value.
          if (!n.extra && add)
            return bad(where + "/required", "required property '" + r.as_string() + "' is not in properties");
          if (!plain_key(r.as_string()))
            return bad(where + "/required", "property names that need escaping in JSON are unsupported");
          if (n.props.size() >= static_cast<size_t>(kMaxProps))
            return bad(where, "more than 64 properties are unsupported");
          Prop p;
          p.name = r.as_string();
          p.node = n.extra ? n.additional : g_->any;
          keys.add(p.name, static_cast<int32_t>(n.props.size()));
          n.props.push_back(std::move(p));
        }
        n.props[i].required = true;
      }
    }
    for (size_t i = 0; i < n.props.size(); ++i) {
      n.declared |= 1ull << i;
      if (n.props[i].required) n.required |= 1ull << i;
    }
    int64_t mn = 0, mx = kInf;
    TS_ASSIGN_OR_RETURN(mn, count(s, "minProperties", where, 0));
    TS_ASSIGN_OR_RETURN(mx, count(s, "maxProperties", where, kInf));
    n.min_props = static_cast<int32_t>(mn);
    n.max_props = static_cast<int32_t>(mx);
    if (mn > mx) return bad(where, "minProperties > maxProperties");
    if (__builtin_popcountll(n.required) > mx) return bad(where, "more required properties than maxProperties");
    if (!n.extra && mn > static_cast<int64_t>(n.props.size()))
      return bad(where, "minProperties exceeds the properties that may be generated");
    if (!n.props.empty()) {
      g_->tries.push_back(std::move(keys));
      n.keys = static_cast<int32_t>(g_->tries.size()) - 1;
    }
    return g_->add(std::move(n));
  }

  Result<int32_t> compile_array(const json::Value& s, const std::string& where) {
    Node n;
    n.kind = NodeKind::kArray;
    n.where = where;
    const json::Value* prefix = s.find("prefixItems");
    const json::Value* items = s.find("items");
    const json::Value* more = nullptr;
    std::string more_where;
    if (items && items->is_array()) {  // draft 4-7 tuple form
      if (prefix) return bad(where, "'prefixItems' together with a list 'items'");
      prefix = items;
      more = s.find("additionalItems");
      more_where = where + "/additionalItems";
    } else {
      more = items;
      more_where = where + "/items";
    }
    if (prefix) {
      if (!prefix->is_array()) return bad(where + "/prefixItems", "must be an array");
      for (size_t i = 0; i < prefix->size(); ++i) {
        int32_t p = -1;
        TS_ASSIGN_OR_RETURN(p, compile(prefix->as_array()[i], where + "/prefixItems/" + std::to_string(i)));
        n.prefix.push_back(p);
      }
    }
    if (more) {
      if (more->is_bool() && !more->as_bool()) {
        n.items = -1;
      } else {
        TS_ASSIGN_OR_RETURN(n.items, compile(*more, more_where));
      }
    } else {
      n.items = prefix ? -1 : g_->any;
    }
    int64_t mn = 0, mx = kInf;
    TS_ASSIGN_OR_RETURN(mn, count(s, "minItems", where, 0));
    TS_ASSIGN_OR_RETURN(mx, count(s, "maxItems", where, kInf));
    if (mn > mx) return bad(where, "minItems > maxItems");
    if (n.items < 0 && mn > static_cast<int64_t>(n.prefix.size()))
      return bad(where, "minItems exceeds the items that may be generated");
    n.min_items = static_cast<int32_t>(mn);
    n.max_items = static_cast<int32_t>(mx);
    return g_->add(std::move(n));
  }

  Grammar* g_;
  const json::Value& root_;
  std::string prefix_;
  std::map<std::string, int32_t> refs_;
  int depth_ = 0;
};

}  // namespace

Result<int32_t> compile_schema(std::string_view schema_json, Grammar* g, const std::string& where_prefix) {
  make_any(g);
  json::ParseOptions po;
  po.max_bytes = 4u << 20;
  auto parsed = json::parse(schema_json, po);
  if (!parsed.is_ok())
    return Status(StatusCode::kInvalidArgument,
                  "constrain: schema " + where_prefix + " is not valid JSON: " + parsed.status().message());
  const json::Value root = std::move(parsed).value();
  Compiler c(g, root, where_prefix);
  return c.compile(root, where_prefix.empty() ? "#" : where_prefix);
}

// ---- pass 2 ---------------------------------------------------------------------------------------------
namespace {

// The non-union nodes a node stands for.
// The non-union nodes a union resolves to, in first-seen order. `done` marks nodes already walked in
// this resolution (listed in `touched`, so the caller can clear them): a union reached twice through a
// shared sub-union is walked once, so a DAG of unions costs linear time, not exponential.
Status terminals(const Grammar& g, int32_t node, std::vector<int32_t>* out, std::vector<uint8_t>* on_path,
                 std::vector<uint8_t>* done, std::vector<int32_t>* touched) {
  const size_t k = static_cast<size_t>(node);
  if ((*done)[k]) return Status::ok();
  const Node& n = g.nodes[k];
  if (n.kind != NodeKind::kUnion) {
    (*done)[k] = 1;
    touched->push_back(node);
    out->push_back(node);
    return Status::ok();
  }
  if ((*on_path)[k])
    return Status(StatusCode::kInvalidArgument, "constrain: schema at " + n.where + " refers to itself without consuming input");
  (*on_path)[k] = 1;
  for (int32_t a : n.alts) TS_RETURN_IF_ERROR(terminals(g, a, out, on_path, done, touched));
  (*on_path)[k] = 0;
  (*done)[k] = 1;
  touched->push_back(node);
  return Status::ok();
}

ByteSet first_of(const Grammar& g, const Node& n) {
  ByteSet s;
  switch (n.kind) {
    case NodeKind::kObject: s.set('{'); break;
    case NodeKind::kArray: s.set('['); break;
    case NodeKind::kString: s.set('"'); break;
    case NodeKind::kNumber:
    case NodeKind::kInteger:
      s.set('-');
      for (int c = '0'; c <= '9'; ++c) s.set(static_cast<uint8_t>(c));
      break;
    case NodeKind::kLiteral:
      for (const auto& k : g.tries[static_cast<size_t>(n.trie)].nodes[0].kids) s.set(k.first);
      break;
    case NodeKind::kSeq:
      if (!n.seq.empty()) {
        if (n.seq[0].node < 0) s.set(static_cast<uint8_t>(n.seq[0].lit[0]));
        else s = g.nodes[static_cast<size_t>(n.seq[0].node)].first;
      }
      break;
    case NodeKind::kUnion:
      for (int32_t a : n.alts) s |= g.nodes[static_cast<size_t>(a)].first;
      break;
  }
  return s;
}

int32_t compute_min_depth(const Grammar& g, const Node& n) {
  auto md = [&](int32_t i) { return i < 0 ? kInf : g.nodes[static_cast<size_t>(i)].min_depth; };
  switch (n.kind) {
    case NodeKind::kString:
    case NodeKind::kNumber:
    case NodeKind::kInteger:
    case NodeKind::kLiteral:
      return 0;
    case NodeKind::kUnion: {
      int32_t m = kInf;
      for (int32_t a : n.alts) m = std::min(m, md(a));
      return m;
    }
    case NodeKind::kSeq: {
      int32_t m = 0;
      for (const SeqItem& it : n.seq)
        if (it.node >= 0) m = std::max(m, md(it.node));
      return m;
    }
    case NodeKind::kObject: {
      int32_t m = 0;
      std::vector<int32_t> optional;
      for (const Prop& p : n.props) {
        if (p.required) m = std::max(m, md(p.node));
        else optional.push_back(md(p.node));
      }
      const int need = n.min_props - __builtin_popcountll(n.required);
      if (need > 0) {
        if (n.extra)
          for (int k = 0; k < need; ++k) optional.push_back(md(n.additional));
        std::sort(optional.begin(), optional.end());
        if (static_cast<int>(optional.size()) < need) return kInf;
        m = std::max(m, optional[static_cast<size_t>(need - 1)]);
      }
      return m >= kInf ? kInf : m + 1;
    }
    case NodeKind::kArray: {
      int32_t m = 0;
      for (int32_t i = 0; i < n.min_items; ++i) {
        const int32_t it = n.item_node(i);
        m = std::max(m, md(it));
        if (i >= static_cast<int32_t>(n.prefix.size())) break;  // later items are all `items`
      }
      return m >= kInf ? kInf : m + 1;
    }
  }
  return kInf;
}

bool number_contains(const Node& num, const Node& in) {  // every value of `in` (an integer node) is in num
  if (!num.has_lo && !num.has_hi) return true;
  if (num.has_lo && (!in.has_lo || (num.lo_ex ? !(static_cast<double>(in.ilo) > num.lo) : !(static_cast<double>(in.ilo) >= num.lo))))
    return false;
  if (num.has_hi && (!in.has_hi || (num.hi_ex ? !(static_cast<double>(in.ihi) < num.hi) : !(static_cast<double>(in.ihi) <= num.hi))))
    return false;
  return true;
}

const char* kind_name(NodeKind k) {
  switch (k) {
    case NodeKind::kObject: return "an object";
    case NodeKind::kArray: return "an array";
    case NodeKind::kString: return "a string";
    case NodeKind::kNumber: return "a number";
    case NodeKind::kInteger: return "an integer";
    case NodeKind::kLiteral: return "an enum/const/literal";
    case NodeKind::kSeq: return "a sequence";
    case NodeKind::kUnion: return "a union";
  }
  return "?";
}

}  // namespace

Status finish_grammar(Grammar* g, const std::vector<int32_t>& roots) {
  // Unions: resolve to terminals, merge what is exact, reject what overlaps.
  const size_t initial = g->nodes.size();
  // Cleared after each walk through `touched` (not reassigned per union: that is quadratic in the node count).
  std::vector<uint8_t> on_path, done;
  std::vector<int32_t> touched;
  for (size_t i = 0; i < initial; ++i) {
    if (g->nodes[i].kind != NodeKind::kUnion) continue;
    if (on_path.size() < g->nodes.size()) {  // merged literals are added below; unions can point at them
      on_path.resize(g->nodes.size(), 0);
      done.resize(g->nodes.size(), 0);
    }
    std::vector<int32_t> terms;
    TS_RETURN_IF_ERROR(terminals(*g, static_cast<int32_t>(i), &terms, &on_path, &done, &touched));
    for (int32_t t : touched) done[static_cast<size_t>(t)] = 0;
    touched.clear();
    std::vector<int32_t> literals, kept;
    for (int32_t t : terms) {
      if (g->nodes[static_cast<size_t>(t)].kind == NodeKind::kLiteral) literals.push_back(t);
      else kept.push_back(t);
    }
    if (literals.size() > 1) {
      std::vector<std::string> all;
      for (int32_t t : literals) g->tries[static_cast<size_t>(g->nodes[static_cast<size_t>(t)].trie)].all_strings(&all);
      if (g->nodes[i].one_of) {
        std::set<std::string> uniq(all.begin(), all.end());
        if (uniq.size() != all.size())
          return Status(StatusCode::kInvalidArgument,
                        "constrain: schema at " + g->nodes[i].where + ": oneOf alternatives share a literal value");
      }
      kept.push_back(g->add_literal(all, g->nodes[i].where));
    } else if (literals.size() == 1) {
      kept.push_back(literals[0]);
    }
    // An integer alternative inside an unbounded-enough number alternative is the number.
    if (!g->nodes[i].one_of) {
      for (size_t a = 0; a < kept.size(); ++a) {
        const Node& na = g->nodes[static_cast<size_t>(kept[a])];
        if (na.kind != NodeKind::kNumber) continue;
        kept.erase(std::remove_if(kept.begin(), kept.end(),
                                  [&](int32_t t) {
                                    const Node& nt = g->nodes[static_cast<size_t>(t)];
                                    return nt.kind == NodeKind::kInteger && number_contains(na, nt);
                                  }),
                   kept.end());
        break;
      }
    }
    std::vector<int32_t> table(256, -1);
    for (int32_t t : kept) {
      const ByteSet fs = first_of(*g, g->nodes[static_cast<size_t>(t)]);
      for (int b = 0; b < 256; ++b) {
        if (!fs.has(static_cast<uint8_t>(b))) continue;
        if (table[static_cast<size_t>(b)] >= 0 && table[static_cast<size_t>(b)] != t) {
          const Node& x = g->nodes[static_cast<size_t>(table[static_cast<size_t>(b)])];
          const Node& y = g->nodes[static_cast<size_t>(t)];
          std::string bs = b >= 0x20 && b < 0x7F ? std::string("'") + static_cast<char>(b) + "'" : std::to_string(b);
          return Status(StatusCode::kInvalidArgument,
                        "constrain: schema at " + g->nodes[i].where + ": alternatives " + x.where + " (" +
                            kind_name(x.kind) + ") and " + y.where + " (" + kind_name(y.kind) +
                            ") can both start with " + bs +
                            " (unsupported: anyOf/oneOf/type alternatives must differ in JSON type, except enums and "
                            "integer-in-number)");
        }
        table[static_cast<size_t>(b)] = t;
      }
    }
    g->nodes[i].table = std::move(table);
    g->nodes[i].alts = kept;  // flattened: first bytes and depth from the terminals
  }
  // First bytes, then minimum depths, to a fixpoint (unions and sequences may be recursive).
  for (bool changed = true; changed;) {
    changed = false;
    for (Node& n : g->nodes) {
      ByteSet s = first_of(*g, n);
      if (s.w[0] != n.first.w[0] || s.w[1] != n.first.w[1] || s.w[2] != n.first.w[2] || s.w[3] != n.first.w[3]) {
        n.first = s;
        changed = true;
      }
    }
  }
  for (bool changed = true; changed;) {
    changed = false;
    for (Node& n : g->nodes) {
      const int32_t m = compute_min_depth(*g, n);
      if (m < n.min_depth) {
        n.min_depth = m;
        changed = true;
      }
    }
  }
  for (Node& n : g->nodes) {
    if (n.kind != NodeKind::kObject) continue;
    n.fits.assign(static_cast<size_t>(g->max_depth) + 1, 0);
    for (int r = 0; r <= g->max_depth; ++r)
      for (size_t p = 0; p < n.props.size(); ++p)
        if (g->nodes[static_cast<size_t>(n.props[p].node)].min_depth <= r) n.fits[static_cast<size_t>(r)] |= 1ull << p;
  }
  for (int32_t r : roots) {
    const Node& n = g->nodes[static_cast<size_t>(r)];
    if (n.min_depth > g->max_depth)
      return Status(StatusCode::kInvalidArgument,
                    "constrain: schema at " + n.where + " has no instance within " + std::to_string(g->max_depth) +
                        " nesting levels (a required recursion without a base case?)");
  }
  return Status::ok();
}

}  // namespace detail
}  // namespace constrain
}  // namespace ts
