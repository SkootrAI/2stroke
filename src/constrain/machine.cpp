// The byte-level pushdown machine (internal.h). One step consumes one byte of the JSON body.
//
// A state is the index of the top frame of a persistent stack: a step never changes a frame, it
// appends new ones (a changed copy of the top, a pushed child) and returns the new top, so every
// earlier state stays valid. The mask walk uses this to try every vocabulary byte path without
// undo logic, and cuts the pools back (release) when it backs out of a trie subtree.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

#include "constrain/internal.h"

namespace ts {
namespace constrain {
namespace detail {

namespace {

constexpr int32_t kRefeed = -2;  // the frame is complete and does not take the byte: give it to the parent

// Number phases.
enum : uint8_t { kNStart, kNMinus, kNZero, kNInt, kNDot, kNFrac, kNE, kNESign, kNExp };
constexpr int kIntDigitsInteger = 18;  // always fits int64
constexpr int kIntDigitsNumber = 16;
constexpr int kFracDigits = 16;
constexpr int kExpDigits = 2;  // |exponent| <= 99: never outside the double range

// Object phases.
enum : uint8_t { kOAfterOpen = 1, kOInKey, kOAfterKey, kOAfterValue, kOAfterComma };
// Array phases.
enum : uint8_t { kAAfterOpen = 1, kAAfterValue, kAAfterComma };

int hexval(uint8_t b) {
  if (b >= '0' && b <= '9') return b - '0';
  if (b >= 'a' && b <= 'f') return b - 'a' + 10;
  if (b >= 'A' && b <= 'F') return b - 'A' + 10;
  return -1;
}

bool is_digit(uint8_t b) { return b >= '0' && b <= '9'; }

long double pow10l_int(int e) {
  long double r = 1;
  for (int i = 0; i < e; ++i) r *= 10;
  return r;
}

}  // namespace

int32_t Machine::start(int32_t node) {
  Frame r;
  r.kind = kFRoot;
  r.st = 1;
  r.node = node;
  if (g_.nodes[static_cast<size_t>(node)].tight) r.ws = static_cast<decltype(r.ws)>(g_.ws_limit);
  const int32_t ri = push(r);
  Frame v;
  v.kind = kFValue;
  v.parent = ri;
  v.node = node;
  return push(v);
}

int32_t Machine::step(int32_t top, uint8_t b) {
  while (top >= 0) {
    const int32_t r = step_frame(top, b);
    if (r != kRefeed) return r;
    top = pool_[static_cast<size_t>(top)].parent;
  }
  return -1;
}

bool Machine::fits(int32_t node, int depth) const {
  return g_.nodes[static_cast<size_t>(node)].min_depth <= g_.max_depth - depth;
}

int32_t Machine::step_frame(int32_t idx, uint8_t b) {
  Frame f = pool_[static_cast<size_t>(idx)];
  switch (f.kind) {
    case kFRoot:
      if (f.st == 1 && is_ws(b) && f.ws < g_.ws_limit) {
        ++f.ws;
        return push(f);
      }
      return -1;
    case kFValue:
      if (is_ws(b) && !g_.nodes[static_cast<size_t>(f.node)].tight) {
        if (f.ws >= g_.ws_limit) return -1;
        ++f.ws;
        return push(f);
      }
      return open_value(f.parent, f.depth, f.node, b);
    case kFObj: return step_obj(idx, f, b);
    case kFArr: return step_arr(idx, f, b);
    case kFStr: return step_str(f, b);
    case kFNum: return step_num(f, b);
    case kFLit: return step_lit(f, b);
    case kFSeq: return step_seq(idx, f, b);
    default: return -1;
  }
}

int32_t Machine::open_value(int32_t parent, uint16_t depth, int32_t node, uint8_t b) {
  const Node& n = g_.nodes[static_cast<size_t>(node)];
  int32_t alt = node;
  if (n.kind == NodeKind::kUnion) {
    alt = n.table.empty() ? -1 : n.table[b];
    if (alt < 0) return -1;
  } else if (!n.first.has(b)) {
    return -1;
  }
  if (!fits(alt, depth)) return -1;
  const Node& a = g_.nodes[static_cast<size_t>(alt)];
  Frame f;
  f.parent = parent;
  f.node = alt;
  f.depth = depth;
  switch (a.kind) {
    case NodeKind::kObject:
      f.kind = kFObj;
      f.st = kOAfterOpen;
      f.depth = static_cast<uint16_t>(depth + 1);
      return push(f);
    case NodeKind::kArray:
      f.kind = kFArr;
      f.st = kAAfterOpen;
      f.depth = static_cast<uint16_t>(depth + 1);
      return push(f);
    case NodeKind::kString:
      f.kind = kFStr;
      f.pos = a.dfa >= 0 ? g_.dfas[static_cast<size_t>(a.dfa)].start : 0;
      return push(f);
    case NodeKind::kNumber:
    case NodeKind::kInteger:
      f.kind = kFNum;
      f.st = kNStart;
      return step_num(f, b);
    case NodeKind::kLiteral:
      f.kind = kFLit;
      f.pos = 0;
      return step_lit(f, b);
    case NodeKind::kSeq:
      f.kind = kFSeq;
      return step_seq(-1, f, b);
    default:
      return -1;
  }
}

// ---- objects ------------------------------------------------------------------------------------------
namespace {
uint64_t avail_props(const Grammar& g, const Node& n, const Frame& f) {
  const int r = g.max_depth - f.depth;
  const uint64_t fit = (r >= 0 && r < static_cast<int>(n.fits.size())) ? n.fits[static_cast<size_t>(r)]
                                                                      : (r < 0 ? 0 : n.declared);
  uint64_t avail = n.declared & ~f.a & fit;
  // With maxProperties, the required properties still missing must keep their places.
  if (n.max_props < kInf && f.n + __builtin_popcountll(n.required & ~f.a) >= n.max_props) avail &= n.required;
  return avail;
}
// Undeclared keys may be added now (allowed, their value fits, and no required property loses its place).
bool extra_ok(const Grammar& g, const Node& n, const Frame& f) {
  if (!n.extra) return false;
  if (g.nodes[static_cast<size_t>(n.additional)].min_depth > g.max_depth - f.depth) return false;
  return n.max_props >= kInf || f.n + __builtin_popcountll(n.required & ~f.a) < n.max_props;
}
}  // namespace

bool Machine::obj_can_add(const Node& n, const Frame& f) const {
  if (f.n >= n.max_props) return false;
  if (avail_props(g_, n, f) != 0) return true;
  return extra_ok(g_, n, f);
}

bool Machine::obj_can_close(const Node& n, const Frame& f) const {
  return (n.required & ~f.a) == 0 && f.n >= n.min_props;
}

int32_t Machine::start_key(const Frame& from) {
  const Node& n = g_.nodes[static_cast<size_t>(from.node)];
  Frame f = from;
  f.st = kOInKey;
  f.ws = 0;
  f.u8 = 0;
  f.pos = n.keys >= 0 ? 0 : -1;
  f.b = kFnvBasis;
  return push(f);
}

int32_t Machine::step_obj(int32_t, const Frame& cur, uint8_t b) {
  const Node& n = g_.nodes[static_cast<size_t>(cur.node)];
  Frame f = cur;
  if (f.st != kOInKey && is_ws(b)) {
    if (f.ws >= g_.ws_limit) return -1;
    ++f.ws;
    return push(f);
  }
  switch (f.st) {
    case kOAfterOpen:
      if (b == '"' && obj_can_add(n, f)) return start_key(f);
      if (b == '}' && obj_can_close(n, f)) return f.parent;
      return -1;
    case kOAfterComma:
      if (b == '"') return start_key(f);
      return -1;
    case kOInKey: {
      const bool extra = extra_ok(g_, n, f);
      const uint64_t avail = avail_props(g_, n, f);
      const LitTrie* t = n.keys >= 0 ? &g_.tries[static_cast<size_t>(n.keys)] : nullptr;
      if (b == '"') {
        if (f.u8 != kU8Start) return -1;
        const int32_t p = (t && f.pos >= 0) ? t->nodes[static_cast<size_t>(f.pos)].value : -1;
        if (p >= 0) {
          if (!((avail >> p) & 1)) return -1;  // a duplicate, or its value does not fit the depth left
          f.a |= 1ull << p;
          f.pos = p;
        } else {
          if (!extra) return -1;
          for (int32_t k = f.keys; k >= 0; k = keys_[static_cast<size_t>(k)].next)
            if (keys_[static_cast<size_t>(k)].hash == f.b) return -1;  // duplicate key
          keys_.push_back(KeyLink{f.b, f.keys});
          f.keys = static_cast<int32_t>(keys_.size()) - 1;
          f.pos = -1;
        }
        ++f.n;
        f.st = kOAfterKey;
        f.ws = 0;
        f.u8 = 0;
        f.b = 0;
        return push(f);
      }
      if (!string_plain_byte(b)) return -1;  // no escapes in keys: the raw bytes are the key
      const int u = utf8_step(f.u8, b);
      if (u < 0) return -1;
      f.u8 = static_cast<uint8_t>(u);
      f.b = fnv1a(f.b, b);
      if (f.pos >= 0) f.pos = t->child(f.pos, b);
      if (!extra && (f.pos < 0 || !(t->nodes[static_cast<size_t>(f.pos)].sub & avail))) return -1;
      return push(f);
    }
    case kOAfterKey:
      if (b == ':') {
        f.st = kOAfterValue;
        f.ws = 0;
        const int32_t o = push(f);
        Frame v;
        v.kind = kFValue;
        v.parent = o;
        v.node = f.pos >= 0 ? n.props[static_cast<size_t>(f.pos)].node : n.additional;
        v.depth = f.depth;
        return push(v);
      }
      return -1;
    case kOAfterValue:
      if (b == ',' && obj_can_add(n, f)) {
        f.st = kOAfterComma;
        f.ws = 0;
        return push(f);
      }
      if (b == '}' && obj_can_close(n, f)) return f.parent;
      return -1;
    default:
      return -1;
  }
}

// ---- arrays -------------------------------------------------------------------------------------------
int32_t Machine::step_arr(int32_t, const Frame& cur, uint8_t b) {
  const Node& n = g_.nodes[static_cast<size_t>(cur.node)];
  Frame f = cur;
  if (is_ws(b)) {
    if (f.ws >= g_.ws_limit) return -1;
    ++f.ws;
    return push(f);
  }
  const int32_t item = f.n < n.max_items ? n.item_node(f.n) : -1;
  const bool can_item = item >= 0 && fits(item, f.depth);
  switch (f.st) {
    case kAAfterOpen:
    case kAAfterComma: {
      if (f.st == kAAfterOpen && b == ']') return f.n >= n.min_items ? f.parent : -1;
      if (!can_item) return -1;
      f.st = kAAfterValue;
      f.ws = 0;
      ++f.n;
      const int32_t o = push(f);
      return open_value(o, f.depth, item, b);
    }
    case kAAfterValue:
      if (b == ',' && can_item) {
        f.st = kAAfterComma;
        f.ws = 0;
        return push(f);
      }
      if (b == ']' && f.n >= n.min_items) return f.parent;
      return -1;
    default:
      return -1;
  }
}

// ---- strings ------------------------------------------------------------------------------------------
int32_t Machine::step_str(const Frame& cur, uint8_t b) {
  const Node& n = g_.nodes[static_cast<size_t>(cur.node)];
  Frame f = cur;
  if (f.aux == 0) {
    const Dfa* d = n.dfa >= 0 ? &g_.dfas[static_cast<size_t>(n.dfa)] : nullptr;
    if (b == '"') {
      if (f.u8 != kU8Start || f.n < n.min_len) return -1;
      if (d && !d->accept[static_cast<size_t>(f.pos)]) return -1;
      return f.parent;
    }
    if (b == '\\') {
      if (d || f.u8 != kU8Start || f.n >= n.max_len) return -1;
      f.aux = 1;
      ++f.n;
      return push(f);
    }
    if (b < 0x20) return -1;
    const int u = utf8_step(f.u8, b);
    if (u < 0) return -1;
    const bool lead = f.u8 == kU8Start;
    const int32_t nn = lead ? f.n + 1 : f.n;
    if (nn > n.max_len) return -1;
    if (d) {
      const int32_t s = d->next[static_cast<size_t>(f.pos) * 256 + b];
      if (s < 0) return -1;
      if (n.max_len < kInf && static_cast<int64_t>(nn) + d->dist[static_cast<size_t>(s)] > n.max_len) return -1;
      f.pos = s;
    }
    f.u8 = static_cast<uint8_t>(u);
    f.n = nn;
    return push(f);
  }
  if (f.aux == 1) {
    switch (b) {
      case '"': case '\\': case '/': case 'b': case 'f': case 'n': case 'r': case 't':
        f.aux = 0;
        return push(f);
      case 'u':
        f.aux = 2;
        f.off = 0;
        return push(f);
      default:
        return -1;
    }
  }
  // \uXXXX: digits 1..4 at aux 2..5. Surrogates (D800-DFFF) are never generated: a pair would
  // need the second escape to match, and a lone one is rejected by strict parsers.
  const int h = hexval(b);
  if (h < 0) return -1;
  const uint32_t v = f.off * 16 + static_cast<uint32_t>(h);
  if (f.aux == 3 && (v & 0xF8u) == 0xD8u) return -1;
  f.off = v;
  f.aux = f.aux == 5 ? 0 : static_cast<uint8_t>(f.aux + 1);
  return push(f);
}

// ---- numbers ------------------------------------------------------------------------------------------
bool Machine::number_complete(const Frame& f) const {
  if (f.st != kNZero && f.st != kNInt && f.st != kNFrac && f.st != kNExp) return false;
  const Node& n = g_.nodes[static_cast<size_t>(f.node)];
  if (!n.has_lo && !n.has_hi) return true;
  const bool neg = f.flags & 1;
  if (n.kind == NodeKind::kInteger) {
    const int64_t v = neg ? -static_cast<int64_t>(f.a) : static_cast<int64_t>(f.a);
    return (!n.has_lo || v >= n.ilo) && (!n.has_hi || v <= n.ihi);
  }
  // Exactly the value a parser computes: the decimal text through strtod.
  char buf[64];
  const int fd = static_cast<int>(f.off & 0xFF);
  if (fd > 0)
    std::snprintf(buf, sizeof buf, "%s%llu.%0*llu", neg ? "-" : "", static_cast<unsigned long long>(f.a), fd,
                  static_cast<unsigned long long>(f.b));
  else
    std::snprintf(buf, sizeof buf, "%s%llu", neg ? "-" : "", static_cast<unsigned long long>(f.a));
  const double v = std::strtod(buf, nullptr);
  if (n.has_lo && (n.lo_ex ? !(v > n.lo) : !(v >= n.lo))) return false;
  if (n.has_hi && (n.hi_ex ? !(v < n.hi) : !(v <= n.hi))) return false;
  return true;
}

// Can a number that starts with this prefix still end inside the bounds? Exact for integers;
// for numbers an interval estimate (the final check, number_complete, is exact).
bool Machine::number_viable(const Node& n, bool neg, int phase, uint64_t m, int idig, uint64_t frac,
                            int fdig) const {
  const bool integer = n.kind == NodeKind::kInteger;
  const int cap = integer ? kIntDigitsInteger : kIntDigitsNumber;
  // Can a value with |value| in [x, y] (in [x, y) when `open`: more digits may follow, so the far
  // end itself is never reached) satisfy the bounds?
  auto overlaps = [&](long double x, long double y, bool open) {
    long double lo = neg ? -y : x, hi = neg ? -x : y;
    if (integer) {
      const long double ilo = n.has_lo ? static_cast<long double>(n.ilo) : -1e30L;
      const long double ihi = n.has_hi ? static_cast<long double>(n.ihi) : 1e30L;
      return lo <= ihi && hi >= ilo;
    }
    const bool lo_open = open && neg, hi_open = open && !neg;
    if (n.has_hi && ((n.hi_ex || lo_open) ? !(lo < n.hi) : !(lo <= n.hi))) return false;
    if (n.has_lo && ((n.lo_ex || hi_open) ? !(hi > n.lo) : !(hi >= n.lo))) return false;
    return true;
  };
  switch (phase) {
    case kNMinus:
      return overlaps(0, pow10l_int(cap), true);
    case kNZero:
      return overlaps(0, integer ? 0 : 1, !integer);
    case kNInt: {
      const long double mm = static_cast<long double>(m);
      for (int j = 0; j + idig <= cap; ++j) {
        const long double s = pow10l_int(j);
        const long double x = mm * s;
        const long double y = integer ? (mm + 1) * s - 1 : (mm + 1) * s;
        if (overlaps(x, y, !integer)) return true;
      }
      return false;
    }
    case kNDot:
      return overlaps(static_cast<long double>(m), static_cast<long double>(m) + 1, true);
    case kNFrac: {
      const long double scale = pow10l_int(fdig);
      const long double v = static_cast<long double>(m) + static_cast<long double>(frac) / scale;
      return fdig < kFracDigits ? overlaps(v, v + 1 / scale, true) : overlaps(v, v, false);
    }
    default:
      return true;
  }
}

int32_t Machine::step_num(const Frame& cur, uint8_t b) {
  const Node& n = g_.nodes[static_cast<size_t>(cur.node)];
  const bool integer = n.kind == NodeKind::kInteger;
  const bool bounded = n.has_lo || n.has_hi;
  const int cap_i = integer ? kIntDigitsInteger : kIntDigitsNumber;
  Frame f = cur;
  int fd = static_cast<int>(f.off & 0xFF), ed = static_cast<int>(f.off >> 8);
  const bool digit = is_digit(b);
  const uint64_t d = digit ? static_cast<uint64_t>(b - '0') : 0;
  auto refeed = [&]() { return number_complete(cur) ? kRefeed : -1; };
  auto done = [&](uint8_t phase) -> int32_t {
    f.st = phase;
    f.off = static_cast<uint32_t>(fd) | (static_cast<uint32_t>(ed) << 8);
    if (bounded && !number_viable(n, f.flags & 1, phase, f.a, f.n, f.b, fd)) return -1;
    return push(f);
  };
  switch (f.st) {
    case kNStart:
      if (b == '-') {
        f.flags |= 1;
        return done(kNMinus);
      }
      if (!digit) return -1;
      [[fallthrough]];
    case kNMinus:
      if (!digit) return -1;
      f.a = d;
      f.n = 1;
      return done(d == 0 ? kNZero : kNInt);
    case kNZero:
    case kNInt:
      if (digit && f.st == kNInt) {
        if (f.n >= cap_i) return refeed();
        f.a = f.a * 10 + d;
        ++f.n;
        return done(kNInt);
      }
      if (b == '.' && !integer) return done(kNDot);
      if ((b == 'e' || b == 'E') && !integer && !bounded) return done(kNE);
      return refeed();
    case kNDot:
      if (!digit) return -1;
      f.b = d;
      fd = 1;
      return done(kNFrac);
    case kNFrac:
      if (digit) {
        if (fd >= kFracDigits) return refeed();
        f.b = f.b * 10 + d;
        ++fd;
        return done(kNFrac);
      }
      if ((b == 'e' || b == 'E') && !bounded) return done(kNE);
      return refeed();
    case kNE:
      if (b == '+' || b == '-') return done(kNESign);
      if (!digit) return -1;
      ed = 1;
      return done(kNExp);
    case kNESign:
      if (!digit) return -1;
      ed = 1;
      return done(kNExp);
    case kNExp:
      if (digit && ed < kExpDigits) {
        ++ed;
        return done(kNExp);
      }
      return refeed();
    default:
      return -1;
  }
}

// ---- literals and sequences -----------------------------------------------------------------------------
int32_t Machine::step_lit(const Frame& cur, uint8_t b) {
  const Node& n = g_.nodes[static_cast<size_t>(cur.node)];
  const LitTrie& t = g_.tries[static_cast<size_t>(n.trie)];
  const int32_t c = t.child(cur.pos, b);
  if (c >= 0) {
    const LitTrie::N& cn = t.nodes[static_cast<size_t>(c)];
    if (cn.value >= 0 && cn.kids.empty()) return cur.parent;
    Frame f = cur;
    f.pos = c;
    return push(f);
  }
  return t.nodes[static_cast<size_t>(cur.pos)].value >= 0 ? kRefeed : -1;
}

int32_t Machine::step_seq(int32_t, const Frame& cur, uint8_t b) {
  const Node& n = g_.nodes[static_cast<size_t>(cur.node)];
  if (cur.pos >= static_cast<int32_t>(n.seq.size())) return kRefeed;
  const SeqItem& it = n.seq[static_cast<size_t>(cur.pos)];
  Frame f = cur;
  if (it.node < 0) {
    if (b != static_cast<uint8_t>(it.lit[f.off])) return -1;
    if (++f.off == it.lit.size()) {
      ++f.pos;
      f.off = 0;
      if (f.pos == static_cast<int32_t>(n.seq.size())) return f.parent;
    }
    return push(f);
  }
  ++f.pos;
  f.off = 0;
  const int32_t o = push(f);
  return open_value(o, f.depth, it.node, b);
}

bool Machine::lazily_complete(const Frame& f) const {
  const Node& n = g_.nodes[static_cast<size_t>(f.node)];
  switch (f.kind) {
    case kFNum: return number_complete(f);
    case kFLit: return g_.tries[static_cast<size_t>(n.trie)].nodes[static_cast<size_t>(f.pos)].value >= 0;
    case kFSeq: return f.pos >= static_cast<int32_t>(n.seq.size());
    default: return false;
  }
}

bool Machine::can_end(int32_t top) const {
  for (int32_t i = top; i >= 0;) {
    const Frame& f = pool_[static_cast<size_t>(i)];
    if (f.kind == kFRoot) return f.st == 1;
    if (!lazily_complete(f)) return false;
    i = f.parent;
  }
  return false;
}

int Machine::fast_string(int32_t top, int32_t* budget) const {
  const Frame& f = pool_[static_cast<size_t>(top)];
  const Node& n = g_.nodes[static_cast<size_t>(f.node)];
  *budget = kInf;
  if (f.kind == kFStr && f.aux == 0 && n.dfa < 0) {
    if (n.max_len < kInf) *budget = n.max_len - f.n;
    return f.u8;
  }
  if (f.kind == kFObj && f.st == kOInKey && extra_ok(g_, n, f)) return f.u8;
  return -1;
}

bool Machine::dfa_string(int32_t top, int32_t* dfa, int32_t* state) const {
  const Frame& f = pool_[static_cast<size_t>(top)];
  if (f.kind != kFStr || f.aux != 0) return false;
  const Node& n = g_.nodes[static_cast<size_t>(f.node)];
  if (n.dfa < 0 || n.max_len < kInf) return false;
  *dfa = n.dfa;
  *state = f.pos;
  return true;
}

int32_t Machine::compact(int32_t top) {
  std::vector<int32_t> chain;
  for (int32_t i = top; i >= 0; i = pool_[static_cast<size_t>(i)].parent) chain.push_back(i);
  std::vector<Frame> pool;
  std::vector<KeyLink> keys;
  std::unordered_map<int32_t, int32_t> key_map;
  auto copy_keys = [&](int32_t k) {
    // Copies the chain at k (sharing what is already copied); returns its new head.
    std::vector<int32_t> todo;
    for (int32_t i = k; i >= 0 && !key_map.count(i); i = keys_[static_cast<size_t>(i)].next) todo.push_back(i);
    for (size_t j = todo.size(); j-- > 0;) {
      const KeyLink& l = keys_[static_cast<size_t>(todo[j])];
      const int32_t next = l.next >= 0 ? key_map[l.next] : -1;
      keys.push_back(KeyLink{l.hash, next});
      key_map[todo[j]] = static_cast<int32_t>(keys.size()) - 1;
    }
    return k >= 0 ? key_map[k] : -1;
  };
  int32_t parent = -1;
  for (size_t j = chain.size(); j-- > 0;) {
    Frame f = pool_[static_cast<size_t>(chain[j])];
    f.parent = parent;
    f.keys = copy_keys(f.keys);
    pool.push_back(f);
    parent = static_cast<int32_t>(pool.size()) - 1;
  }
  pool_.swap(pool);
  keys_.swap(keys);
  return parent;
}

void Machine::state_key(int32_t top, std::string* out) const {
  out->clear();
  for (int32_t i = top; i >= 0;) {
    Frame f = pool_[static_cast<size_t>(i)];
    i = f.parent;
    f.parent = 0;
    const Node& n = g_.nodes[static_cast<size_t>(f.node)];
    if (f.kind == kFStr && n.min_len == 0 && n.max_len == kInf) f.n = 0;  // the count matters only with bounds
    const int32_t k = f.keys;
    f.keys = 0;
    out->append(reinterpret_cast<const char*>(&f), sizeof f);
    for (int32_t j = k; j >= 0; j = keys_[static_cast<size_t>(j)].next)
      out->append(reinterpret_cast<const char*>(&keys_[static_cast<size_t>(j)].hash), sizeof(uint64_t));
    out->push_back('|');
  }
}

}  // namespace detail
}  // namespace constrain
}  // namespace ts
