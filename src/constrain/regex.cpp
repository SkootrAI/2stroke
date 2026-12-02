// String patterns: a subset of ECMAScript regular expressions compiled to a byte DFA.
//
// Supported: literals (UTF-8), '.', classes [...] / [^...] with ranges, \d \D \w \W \s \S, the
// escapes \t \n \r \f \v \0 \xHH \uXXXX and escaped punctuation, groups (...), (?:...), (?<name>...),
// alternation, quantifiers * + ? {n} {n,} {n,m} (a lazy '?' suffix is accepted: same language),
// and ^ / $ at the very start / end of the pattern. JSON-schema patterns are unanchored, so a
// missing ^ or $ adds "any characters" on that side.
// Not supported (an error naming the feature): lookaround, backreferences, \b \B, \p{...}, flags,
// anchors elsewhere, top-level alternation next to an anchor.
//
// Character sets are sets of code points. Every set is intersected with the code points a JSON
// string can hold without an escape (U+0020..U+10FFFF without '"', '\' and surrogates), because
// generated pattern strings carry no escapes. Sets become UTF-8 byte-range sequences, the NFA is
// built over bytes and made deterministic by subset construction; states that cannot reach an
// accepting state are cut so a walk never runs into a dead end.
#include <algorithm>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "constrain/internal.h"

namespace ts {
namespace constrain {
namespace detail {

namespace {

using Range = std::pair<uint32_t, uint32_t>;
using Set = std::vector<Range>;

constexpr size_t kMaxNfaStates = 200000;
constexpr int kMaxDfaStates = 4000;
constexpr int kMaxRepeat = 1000;
constexpr int kMaxGroupDepth = 64;  // nested '(' (the parser and the NFA builder recurse per level)

Set normalize(Set s) {
  std::sort(s.begin(), s.end());
  Set out;
  for (const Range& r : s) {
    if (r.first > r.second) continue;
    if (!out.empty() && r.first <= out.back().second + 1)
      out.back().second = std::max(out.back().second, r.second);
    else
      out.push_back(r);
  }
  return out;
}

const Set& universe() {
  static const Set u = {{0x20, 0x21}, {0x23, 0x5B}, {0x5D, 0xD7FF}, {0xE000, 0x10FFFF}};
  return u;
}

Set intersect(const Set& a, const Set& b) {
  Set out;
  size_t i = 0, j = 0;
  while (i < a.size() && j < b.size()) {
    const uint32_t lo = std::max(a[i].first, b[j].first), hi = std::min(a[i].second, b[j].second);
    if (lo <= hi) out.push_back({lo, hi});
    if (a[i].second < b[j].second)
      ++i;
    else
      ++j;
  }
  return out;
}

Set complement(const Set& s) {  // within [0, 0x10FFFF]
  Set out;
  uint32_t next = 0;
  for (const Range& r : normalize(s)) {
    if (r.first > next) out.push_back({next, r.first - 1});
    next = r.second + 1;
  }
  if (next <= 0x10FFFF) out.push_back({next, 0x10FFFF});
  return out;
}

const Set& ecma_space() {
  static const Set s = normalize({{0x09, 0x0D}, {0x20, 0x20}, {0xA0, 0xA0}, {0x1680, 0x1680}, {0x2000, 0x200A},
                                  {0x2028, 0x2029}, {0x202F, 0x202F}, {0x205F, 0x205F}, {0x3000, 0x3000},
                                  {0xFEFF, 0xFEFF}});
  return s;
}
const Set& word_set() {
  static const Set s = {{'0', '9'}, {'A', 'Z'}, {'_', '_'}, {'a', 'z'}};
  return s;
}

// ---- UTF-8 byte-range sequences for a code point range ---------------------------------------------
using ByteSeq = std::vector<std::pair<uint8_t, uint8_t>>;

int encode(uint32_t c, uint8_t* out) {
  if (c < 0x80) {
    out[0] = static_cast<uint8_t>(c);
    return 1;
  }
  if (c < 0x800) {
    out[0] = static_cast<uint8_t>(0xC0 | (c >> 6));
    out[1] = static_cast<uint8_t>(0x80 | (c & 0x3F));
    return 2;
  }
  if (c < 0x10000) {
    out[0] = static_cast<uint8_t>(0xE0 | (c >> 12));
    out[1] = static_cast<uint8_t>(0x80 | ((c >> 6) & 0x3F));
    out[2] = static_cast<uint8_t>(0x80 | (c & 0x3F));
    return 3;
  }
  out[0] = static_cast<uint8_t>(0xF0 | (c >> 18));
  out[1] = static_cast<uint8_t>(0x80 | ((c >> 12) & 0x3F));
  out[2] = static_cast<uint8_t>(0x80 | ((c >> 6) & 0x3F));
  out[3] = static_cast<uint8_t>(0x80 | (c & 0x3F));
  return 4;
}

void utf8_seqs(uint32_t lo, uint32_t hi, std::vector<ByteSeq>* out) {
  static const uint32_t bounds[] = {0x7F, 0x7FF, 0xFFFF};
  for (uint32_t bnd : bounds) {
    if (lo <= bnd && hi > bnd) {
      utf8_seqs(lo, bnd, out);
      utf8_seqs(bnd + 1, hi, out);
      return;
    }
  }
  const int len = lo < 0x80 ? 1 : lo < 0x800 ? 2 : lo < 0x10000 ? 3 : 4;
  // Split until, at every continuation position where lo and hi differ above it, lo's lower bits
  // are all zero and hi's all one: then the range is a product of per-byte ranges.
  for (int i = 1; i < len; ++i) {
    const uint32_t m = (1u << (6 * i)) - 1;
    if ((lo & ~m) != (hi & ~m)) {
      if ((lo & m) != 0) {
        utf8_seqs(lo, lo | m, out);
        utf8_seqs((lo | m) + 1, hi, out);
        return;
      }
      if ((hi & m) != m) {
        utf8_seqs(lo, (hi & ~m) - 1, out);
        utf8_seqs(hi & ~m, hi, out);
        return;
      }
    }
  }
  uint8_t a[4], b[4];
  encode(lo, a);
  encode(hi, b);
  ByteSeq s;
  for (int i = 0; i < len; ++i) s.push_back({a[i], b[i]});
  out->push_back(std::move(s));
}

// ---- parser -------------------------------------------------------------------------------------------
struct Ast {
  enum Kind { kEmpty, kSet, kCat, kAlt, kRep } kind = kEmpty;
  Set set;
  std::vector<int> kids;
  int min = 0, max = 0;  // kRep; max -1 = unbounded
};

class Parser {
 public:
  Parser(std::string_view p, const std::string& where) : p_(p), where_(where) {}

  Result<int> parse() {
    size_t begin = 0, end = p_.size();
    bool anchored_start = false, anchored_end = false;
    if (begin < end && p_[begin] == '^') {
      anchored_start = true;
      ++begin;
    }
    if (end > begin && p_[end - 1] == '$' && !escaped_at(end - 1)) {
      anchored_end = true;
      --end;
    }
    p_ = p_.substr(0, end);
    i_ = begin;
    if ((anchored_start || anchored_end) && top_level_alternation()) {
      return err("a top-level '|' next to ^ or $ (write ^(a|b)$)");
    }
    int body = 0;
    TS_ASSIGN_OR_RETURN(body, parse_alt());
    if (i_ != p_.size()) return err("unbalanced ')'");
    std::vector<int> parts;
    if (!anchored_start) parts.push_back(any_star());
    parts.push_back(body);
    if (!anchored_end) parts.push_back(any_star());
    Ast cat;
    cat.kind = Ast::kCat;
    cat.kids = parts;
    return add(std::move(cat));
  }

  std::vector<Ast> nodes;

 private:
  Status err(const std::string& what) const {
    return Status(StatusCode::kInvalidArgument,
                  "constrain: unsupported pattern at " + where_ + ": " + what + " (pattern '" + std::string(p_) + "')");
  }
  int add(Ast a) {
    nodes.push_back(std::move(a));
    return static_cast<int>(nodes.size()) - 1;
  }
  int any_star() {
    Ast s;
    s.kind = Ast::kSet;
    s.set = universe();
    const int si = add(std::move(s));
    Ast r;
    r.kind = Ast::kRep;
    r.kids = {si};
    r.min = 0;
    r.max = -1;
    return add(std::move(r));
  }
  bool escaped_at(size_t pos) const {
    size_t n = 0;
    while (pos > n && p_[pos - n - 1] == '\\') ++n;
    return n % 2 == 1;
  }
  bool top_level_alternation() const {
    int depth = 0;
    bool in_class = false;
    for (size_t i = i_; i < p_.size(); ++i) {
      const char c = p_[i];
      if (c == '\\') {
        ++i;
        continue;
      }
      if (in_class) {
        if (c == ']') in_class = false;
        continue;
      }
      if (c == '[') in_class = true;
      else if (c == '(') ++depth;
      else if (c == ')') --depth;
      else if (c == '|' && depth == 0) return true;
    }
    return false;
  }
  bool at_end() const { return i_ >= p_.size(); }
  char peek() const { return p_[i_]; }

  Result<int> parse_alt() {
    std::vector<int> alts;
    for (;;) {
      int c = 0;
      TS_ASSIGN_OR_RETURN(c, parse_cat());
      alts.push_back(c);
      if (!at_end() && peek() == '|') {
        ++i_;
        continue;
      }
      break;
    }
    if (alts.size() == 1) return alts[0];
    Ast a;
    a.kind = Ast::kAlt;
    a.kids = alts;
    return add(std::move(a));
  }

  Result<int> parse_cat() {
    std::vector<int> parts;
    while (!at_end() && peek() != '|' && peek() != ')') {
      int r = 0;
      TS_ASSIGN_OR_RETURN(r, parse_repeat());
      parts.push_back(r);
    }
    if (parts.size() == 1) return parts[0];
    Ast a;
    a.kind = parts.empty() ? Ast::kEmpty : Ast::kCat;
    a.kids = parts;
    return add(std::move(a));
  }

  Result<bool> parse_int(int* out) {
    if (at_end() || peek() < '0' || peek() > '9') return false;
    long v = 0;
    while (!at_end() && peek() >= '0' && peek() <= '9') {
      v = v * 10 + (peek() - '0');
      if (v > kMaxRepeat) return err("a repeat count above " + std::to_string(kMaxRepeat));
      ++i_;
    }
    *out = static_cast<int>(v);
    return true;
  }

  Result<int> parse_repeat() {
    int atom = 0;
    TS_ASSIGN_OR_RETURN(atom, parse_atom());
    while (!at_end()) {
      int mn = 0, mx = 0;
      const char c = peek();
      if (c == '*') {
        mn = 0, mx = -1, ++i_;
      } else if (c == '+') {
        mn = 1, mx = -1, ++i_;
      } else if (c == '?') {
        mn = 0, mx = 1, ++i_;
      } else if (c == '{') {
        ++i_;
        bool ok = false;
        TS_ASSIGN_OR_RETURN(ok, parse_int(&mn));
        if (!ok) return err("'{' that is not a {n}, {n,} or {n,m} quantifier");
        mx = mn;
        if (!at_end() && peek() == ',') {
          ++i_;
          bool has_max = false;
          TS_ASSIGN_OR_RETURN(has_max, parse_int(&mx));
          if (!has_max) mx = -1;
        }
        if (at_end() || peek() != '}') return err("an unterminated {n,m} quantifier");
        ++i_;
        if (mx >= 0 && mx < mn) return err("a {n,m} quantifier with m < n");
      } else {
        break;
      }
      if (!at_end() && peek() == '?') ++i_;  // lazy: the same language
      if (!at_end() && (peek() == '*' || peek() == '+' || peek() == '?' || peek() == '{'))
        return err("a quantifier on a quantifier");
      Ast r;
      r.kind = Ast::kRep;
      r.kids = {atom};
      r.min = mn;
      r.max = mx;
      atom = add(std::move(r));
    }
    return atom;
  }

  Result<uint32_t> utf8_char() {
    const uint8_t b0 = static_cast<uint8_t>(p_[i_]);
    int len = b0 < 0x80 ? 1 : (b0 >> 5) == 6 ? 2 : (b0 >> 4) == 14 ? 3 : (b0 >> 3) == 30 ? 4 : 0;
    if (len == 0 || i_ + static_cast<size_t>(len) > p_.size()) return err("invalid UTF-8");
    uint32_t c = len == 1 ? b0 : len == 2 ? (b0 & 0x1F) : len == 3 ? (b0 & 0x0F) : (b0 & 0x07);
    for (int k = 1; k < len; ++k) c = (c << 6) | (static_cast<uint8_t>(p_[i_ + static_cast<size_t>(k)]) & 0x3F);
    i_ += static_cast<size_t>(len);
    return c;
  }

  // An escape after '\' (i_ at the escaped char). Returns a set.
  Result<Set> parse_escape(bool in_class) {
    if (at_end()) return err("a trailing '\\'");
    const char c = peek();
    ++i_;
    auto hex = [&](int n) -> Result<uint32_t> {
      uint32_t v = 0;
      for (int k = 0; k < n; ++k) {
        if (at_end()) return err("a short \\x or \\u escape");
        const char h = peek();
        int d = (h >= '0' && h <= '9') ? h - '0' : (h >= 'a' && h <= 'f') ? h - 'a' + 10 : (h >= 'A' && h <= 'F') ? h - 'A' + 10 : -1;
        if (d < 0) return err("a bad hex digit in an escape");
        v = v * 16 + static_cast<uint32_t>(d);
        ++i_;
      }
      return v;
    };
    switch (c) {
      case 'd': return Set{{'0', '9'}};
      case 'D': return complement({{'0', '9'}});
      case 'w': return word_set();
      case 'W': return complement(word_set());
      case 's': return ecma_space();
      case 'S': return complement(ecma_space());
      case 't': return Set{{9, 9}};
      case 'n': return Set{{10, 10}};
      case 'r': return Set{{13, 13}};
      case 'f': return Set{{12, 12}};
      case 'v': return Set{{11, 11}};
      case '0': return Set{{0, 0}};
      case 'x': {
        uint32_t v = 0;
        TS_ASSIGN_OR_RETURN(v, hex(2));
        return Set{{v, v}};
      }
      case 'u': {
        uint32_t v = 0;
        TS_ASSIGN_OR_RETURN(v, hex(4));
        return Set{{v, v}};
      }
      case 'b':
        if (in_class) return Set{{8, 8}};
        return err("\\b (word boundary)");
      case 'B': return err("\\B (word boundary)");
      case 'p': case 'P': return err("\\p{...} (Unicode properties)");
      default:
        if (c >= '1' && c <= '9') return err("a backreference");
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) return err(std::string("the escape \\") + c);
        {
          --i_;
          uint32_t cp = 0;
          TS_ASSIGN_OR_RETURN(cp, utf8_char());
          return Set{{cp, cp}};
        }
    }
  }

  Result<Set> parse_class() {  // after '['
    bool negate = false;
    if (!at_end() && peek() == '^') {
      negate = true;
      ++i_;
    }
    Set s;
    bool first = true;
    for (;;) {
      if (at_end()) return err("an unterminated '['");
      if (peek() == ']' && !first) {
        ++i_;
        break;
      }
      first = false;
      Set item;
      bool single = false;
      uint32_t lo = 0;
      if (peek() == '\\') {
        ++i_;
        TS_ASSIGN_OR_RETURN(item, parse_escape(true));
        single = item.size() == 1 && item[0].first == item[0].second;
        if (single) lo = item[0].first;
      } else {
        TS_ASSIGN_OR_RETURN(lo, utf8_char());
        item = {{lo, lo}};
        single = true;
      }
      if (single && i_ + 1 < p_.size() && peek() == '-' && p_[i_ + 1] != ']') {
        ++i_;
        uint32_t hi = 0;
        if (peek() == '\\') {
          ++i_;
          Set h;
          TS_ASSIGN_OR_RETURN(h, parse_escape(true));
          if (h.size() != 1 || h[0].first != h[0].second) return err("a class range ending in a class escape");
          hi = h[0].first;
        } else {
          TS_ASSIGN_OR_RETURN(hi, utf8_char());
        }
        if (hi < lo) return err("a class range out of order");
        item = {{lo, hi}};
      }
      s.insert(s.end(), item.begin(), item.end());
    }
    s = normalize(s);
    return negate ? complement(s) : s;
  }

  Result<int> parse_atom() {
    if (at_end()) return err("an empty atom");
    const char c = peek();
    Ast a;
    a.kind = Ast::kSet;
    switch (c) {
      case '(': {
        ++i_;
        if (!at_end() && peek() == '?') {
          ++i_;
          if (!at_end() && peek() == ':') {
            ++i_;
          } else if (!at_end() && peek() == '<' && i_ + 1 < p_.size() && p_[i_ + 1] != '=' && p_[i_ + 1] != '!') {
            while (!at_end() && peek() != '>') ++i_;
            if (at_end()) return err("an unterminated group name");
            ++i_;
          } else {
            return err("lookaround or group flags '(?'");
          }
        }
        if (++group_depth_ > kMaxGroupDepth)
          return err("groups nested deeper than " + std::to_string(kMaxGroupDepth));
        int inner = 0;
        TS_ASSIGN_OR_RETURN(inner, parse_alt());
        --group_depth_;
        if (at_end() || peek() != ')') return err("an unterminated '('");
        ++i_;
        return inner;
      }
      case '[': {
        ++i_;
        TS_ASSIGN_OR_RETURN(a.set, parse_class());
        break;
      }
      case '.':
        ++i_;
        a.set = complement({{0x0A, 0x0A}, {0x0D, 0x0D}, {0x2028, 0x2029}});
        break;
      case '\\': {
        ++i_;
        TS_ASSIGN_OR_RETURN(a.set, parse_escape(false));
        break;
      }
      case '^': case '$': return err("an anchor that is not at the start or end of the pattern");
      case '*': case '+': case '?': case '{': return err("a quantifier with nothing to repeat");
      case ')': return err("unbalanced ')'");
      default: {
        uint32_t cp = 0;
        TS_ASSIGN_OR_RETURN(cp, utf8_char());
        a.set = {{cp, cp}};
      }
    }
    a.set = intersect(normalize(a.set), universe());
    return add(std::move(a));
  }

  std::string_view p_;
  std::string where_;
  size_t i_ = 0;
  int group_depth_ = 0;
};

// ---- NFA ------------------------------------------------------------------------------------------------
struct Nfa {
  struct Edge {
    uint8_t lo, hi;
    int to;
  };
  struct State {
    std::vector<int> eps;
    std::vector<Edge> edges;
  };
  std::vector<State> st;
  bool overflow = false;
  int add() {
    if (st.size() >= kMaxNfaStates) overflow = true;
    st.emplace_back();
    return static_cast<int>(st.size()) - 1;
  }
};

struct Frag {
  int s, e;
};

Frag build(const std::vector<Ast>& ast, int id, Nfa* nfa) {
  const Ast& a = ast[static_cast<size_t>(id)];
  if (nfa->overflow) return Frag{0, 0};
  switch (a.kind) {
    case Ast::kEmpty: {
      const int s = nfa->add(), e = nfa->add();
      nfa->st[static_cast<size_t>(s)].eps.push_back(e);
      return Frag{s, e};
    }
    case Ast::kSet: {
      const int s = nfa->add(), e = nfa->add();
      std::vector<ByteSeq> seqs;
      for (const Range& r : a.set) utf8_seqs(r.first, r.second, &seqs);
      for (const ByteSeq& q : seqs) {
        int cur = s;
        for (size_t k = 0; k < q.size(); ++k) {
          const int to = k + 1 == q.size() ? e : nfa->add();
          nfa->st[static_cast<size_t>(cur)].edges.push_back(Nfa::Edge{q[k].first, q[k].second, to});
          cur = to;
        }
      }
      return Frag{s, e};
    }
    case Ast::kCat: {
      Frag f = build(ast, a.kids[0], nfa);
      for (size_t k = 1; k < a.kids.size(); ++k) {
        const Frag g = build(ast, a.kids[k], nfa);
        if (nfa->overflow) return f;
        nfa->st[static_cast<size_t>(f.e)].eps.push_back(g.s);
        f.e = g.e;
      }
      return f;
    }
    case Ast::kAlt: {
      const int s = nfa->add(), e = nfa->add();
      for (int k : a.kids) {
        const Frag g = build(ast, k, nfa);
        if (nfa->overflow) return Frag{s, e};
        nfa->st[static_cast<size_t>(s)].eps.push_back(g.s);
        nfa->st[static_cast<size_t>(g.e)].eps.push_back(e);
      }
      return Frag{s, e};
    }
    case Ast::kRep: {
      const int s = nfa->add();
      int cur = s;
      for (int k = 0; k < a.min && !nfa->overflow; ++k) {
        const Frag g = build(ast, a.kids[0], nfa);
        nfa->st[static_cast<size_t>(cur)].eps.push_back(g.s);
        cur = g.e;
      }
      const int e = nfa->add();
      if (a.max < 0) {
        const Frag g = build(ast, a.kids[0], nfa);
        if (nfa->overflow) return Frag{s, e};
        nfa->st[static_cast<size_t>(cur)].eps.push_back(g.s);
        nfa->st[static_cast<size_t>(g.e)].eps.push_back(cur);
        nfa->st[static_cast<size_t>(cur)].eps.push_back(e);
      } else {
        for (int k = a.min; k < a.max && !nfa->overflow; ++k) {
          const Frag g = build(ast, a.kids[0], nfa);
          nfa->st[static_cast<size_t>(cur)].eps.push_back(g.s);
          nfa->st[static_cast<size_t>(cur)].eps.push_back(e);
          cur = g.e;
        }
        nfa->st[static_cast<size_t>(cur)].eps.push_back(e);
      }
      return Frag{s, e};
    }
  }
  return Frag{0, 0};
}

void closure(const Nfa& nfa, std::vector<int>* set, std::vector<uint8_t>* seen) {
  std::vector<int> stack(set->begin(), set->end());
  for (int s : *set) (*seen)[static_cast<size_t>(s)] = 1;
  while (!stack.empty()) {
    const int s = stack.back();
    stack.pop_back();
    for (int t : nfa.st[static_cast<size_t>(s)].eps) {
      if (!(*seen)[static_cast<size_t>(t)]) {
        (*seen)[static_cast<size_t>(t)] = 1;
        set->push_back(t);
        stack.push_back(t);
      }
    }
  }
  for (int s : *set) (*seen)[static_cast<size_t>(s)] = 0;
  std::sort(set->begin(), set->end());
}

}  // namespace

bool prune_dfa(Dfa* dp) {
  Dfa& d = *dp;
  // Distances to acceptance (reverse BFS); unreachable states are dead and their edges cut.
  const int n = d.states();
  std::vector<std::vector<int>> rev(static_cast<size_t>(n));
  for (int s = 0; s < n; ++s)
    for (int b = 0; b < 256; ++b) {
      const int t = d.next[static_cast<size_t>(s) * 256 + static_cast<size_t>(b)];
      if (t >= 0) rev[static_cast<size_t>(t)].push_back(s);
    }
  d.dist.assign(static_cast<size_t>(n), kInf);
  std::vector<int> q;
  for (int s = 0; s < n; ++s)
    if (d.accept[static_cast<size_t>(s)]) {
      d.dist[static_cast<size_t>(s)] = 0;
      q.push_back(s);
    }
  for (size_t h = 0; h < q.size(); ++h)
    for (int p : rev[static_cast<size_t>(q[h])])
      if (d.dist[static_cast<size_t>(p)] == kInf) {
        d.dist[static_cast<size_t>(p)] = d.dist[static_cast<size_t>(q[h])] + 1;
        q.push_back(p);
      }
  for (int s = 0; s < n; ++s)
    for (int b = 0; b < 256; ++b) {
      int32_t& t = d.next[static_cast<size_t>(s) * 256 + static_cast<size_t>(b)];
      if (t >= 0 && d.dist[static_cast<size_t>(t)] == kInf) t = -1;
    }
  d.max_dist = 0;
  for (int s = 0; s < n; ++s)
    if (d.dist[static_cast<size_t>(s)] < kInf) d.max_dist = std::max(d.max_dist, d.dist[static_cast<size_t>(s)]);
  return d.dist[static_cast<size_t>(d.start)] != kInf;
}

Result<int> compile_regex(std::string_view pattern, Grammar* g, const std::string& where) {
  if (auto known = g->regex_ids.find(pattern); known != g->regex_ids.end()) return known->second;
  Parser parser(pattern, where);
  int root = 0;
  TS_ASSIGN_OR_RETURN(root, parser.parse());
  Nfa nfa;
  const Frag f = build(parser.nodes, root, &nfa);
  const Status too_complex(StatusCode::kInvalidArgument,
                           "constrain: pattern at " + where + " is too complex (too many automaton states)");
  const Status too_complex_total(StatusCode::kInvalidArgument,
                                 "constrain: pattern at " + where +
                                     " is too complex (the schema's patterns together need too many automaton states)");
  if (nfa.overflow) return too_complex;
  int64_t work = 0;

  std::vector<uint8_t> seen(nfa.st.size(), 0);
  std::map<std::vector<int>, int> ids;
  std::vector<std::vector<int>> sets;
  Dfa d;
  d.start = 0;
  std::vector<int> s0 = {f.s};
  closure(nfa, &s0, &seen);
  ids[s0] = 0;
  sets.push_back(s0);
  std::vector<std::vector<int>> targets(256);
  for (size_t k = 0; k < sets.size(); ++k) {
    if (static_cast<int>(sets.size()) > kMaxDfaStates) return too_complex;
    if (static_cast<int64_t>(sets.size()) > g->dfa_states_left || work > g->subset_work_left) return too_complex_total;
    for (auto& t : targets) t.clear();
    bool accept = false;
    for (int s : sets[k]) {
      if (s == f.e) accept = true;
      ++work;
      for (const Nfa::Edge& e : nfa.st[static_cast<size_t>(s)].edges) {
        work += e.hi - e.lo + 1;
        for (int b = e.lo; b <= e.hi; ++b) targets[static_cast<size_t>(b)].push_back(e.to);
      }
    }
    d.accept.push_back(accept ? 1 : 0);
    d.next.resize(d.next.size() + 256, -1);
    const std::vector<int>* prev_raw = nullptr;
    int prev_id = -1;
    for (int b = 0; b < 256; ++b) {
      std::vector<int>& t = targets[static_cast<size_t>(b)];
      if (t.empty()) continue;
      int id = -1;
      if (prev_raw && *prev_raw == t) {
        id = prev_id;
      } else {
        std::vector<int> c = t;
        std::sort(c.begin(), c.end());
        c.erase(std::unique(c.begin(), c.end()), c.end());
        closure(nfa, &c, &seen);
        work += static_cast<int64_t>(c.size());
        if (work > g->subset_work_left) return too_complex_total;
        auto it = ids.find(c);
        if (it == ids.end()) {
          id = static_cast<int>(sets.size());
          ids.emplace(c, id);
          sets.push_back(std::move(c));
        } else {
          id = it->second;
        }
        prev_raw = &t;
        prev_id = id;
      }
      d.next[k * 256 + static_cast<size_t>(b)] = id;
    }
  }
  if (!prune_dfa(&d))
    return Status(StatusCode::kInvalidArgument,
                  "constrain: pattern at " + where +
                      " matches no string that can be written without escapes ('\"', '\\' and control characters are excluded)");
  g->dfa_states_left -= d.states();
  g->subset_work_left -= work;
  g->dfas.push_back(std::move(d));
  const int id = static_cast<int>(g->dfas.size()) - 1;
  g->regex_ids.emplace(std::string(pattern), id);
  return id;
}

const char* format_pattern(std::string_view format) {
  static const std::pair<const char*, const char*> table[] = {
      {"date", "^[0-9]{4}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])$"},
      {"time", "^([01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9](\\.[0-9]{1,9})?(Z|[+-]([01][0-9]|2[0-3]):[0-5][0-9])$"},
      {"date-time",
       "^[0-9]{4}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])T([01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9](\\.[0-9]{1,9})?"
       "(Z|[+-]([01][0-9]|2[0-3]):[0-5][0-9])$"},
      {"uuid", "^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"},
      {"email", "^[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9-]+(\\.[A-Za-z0-9-]+)*\\.[A-Za-z]{2,24}$"},
      {"ipv4", "^((25[0-5]|2[0-4][0-9]|1[0-9][0-9]|[1-9]?[0-9])\\.){3}(25[0-5]|2[0-4][0-9]|1[0-9][0-9]|[1-9]?[0-9])$"},
      {"hostname", "^[A-Za-z0-9](-*[A-Za-z0-9])*(\\.[A-Za-z0-9](-*[A-Za-z0-9])*)*$"},
      {"uri", "^[A-Za-z][A-Za-z0-9+.-]*:[^\\s<>]+$"},
  };
  for (const auto& e : table)
    if (format == e.first) return e.second;
  return nullptr;
}

}  // namespace detail
}  // namespace constrain
}  // namespace ts
