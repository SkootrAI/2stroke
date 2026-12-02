// Internal structures of the constrain module: the compiled grammar, the byte-level pushdown
// machine and the vocabulary index. Not a public interface (src/constrain only, and tests).
#pragma once

#include <climits>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "constrain/constrain.h"
#include "core/status.h"

namespace ts {
namespace constrain {
namespace detail {

// ---- UTF-8 well-formedness (RFC 3629), one byte at a time ----------------------------------------
enum : uint8_t { kU8Start = 0, kU8Need1, kU8Need2, kU8Need3, kU8E0, kU8ED, kU8F0, kU8F4, kU8States };

// Next decoder state, or -1 if `b` cannot follow in well-formed UTF-8.
inline int utf8_step(int st, uint8_t b) {
  const bool cont = b >= 0x80 && b <= 0xBF;
  switch (st) {
    case kU8Start:
      if (b < 0x80) return kU8Start;
      if (b >= 0xC2 && b <= 0xDF) return kU8Need1;
      if (b == 0xE0) return kU8E0;
      if (b == 0xED) return kU8ED;
      if (b >= 0xE1 && b <= 0xEF) return kU8Need2;
      if (b == 0xF0) return kU8F0;
      if (b >= 0xF1 && b <= 0xF3) return kU8Need3;
      if (b == 0xF4) return kU8F4;
      return -1;
    case kU8Need1: return cont ? kU8Start : -1;
    case kU8Need2: return cont ? kU8Need1 : -1;
    case kU8Need3: return cont ? kU8Need2 : -1;
    case kU8E0: return (b >= 0xA0 && b <= 0xBF) ? kU8Need1 : -1;
    case kU8ED: return (b >= 0x80 && b <= 0x9F) ? kU8Need1 : -1;
    case kU8F0: return (b >= 0x90 && b <= 0xBF) ? kU8Need2 : -1;
    case kU8F4: return (b >= 0x80 && b <= 0x8F) ? kU8Need2 : -1;
    default: return -1;
  }
}

// A byte that may appear raw inside a JSON string (RFC 8259: not '"', not '\', not a control).
inline bool string_plain_byte(uint8_t b) { return b >= 0x20 && b != '"' && b != '\\'; }
inline bool is_ws(uint8_t b) { return b == ' ' || b == '\n' || b == '\r' || b == '\t'; }

inline uint64_t fnv1a(uint64_t h, uint8_t b) { return (h ^ b) * 1099511628211ull; }
constexpr uint64_t kFnvBasis = 14695981039346656037ull;

struct ByteSet {
  uint64_t w[4] = {0, 0, 0, 0};
  void set(uint8_t b) { w[b >> 6] |= 1ull << (b & 63); }
  bool has(uint8_t b) const { return (w[b >> 6] >> (b & 63)) & 1; }
  bool empty() const { return !(w[0] | w[1] | w[2] | w[3]); }
  ByteSet& operator|=(const ByteSet& o) {
    for (int i = 0; i < 4; ++i) w[i] |= o.w[i];
    return *this;
  }
  bool intersects(const ByteSet& o) const {
    for (int i = 0; i < 4; ++i)
      if (w[i] & o.w[i]) return true;
    return false;
  }
};

// ---- small byte tries: enum/const literal sets, object key names, tool names ----------------------
struct LitTrie {
  struct N {
    std::vector<std::pair<uint8_t, int32_t>> kids;  // sorted by byte
    int32_t value = -1;                             // terminal: the literal's index
    uint64_t sub = 0;                               // key tries: bit p = property p ends in this subtree
  };
  std::vector<N> nodes = std::vector<N>(1);
  // Adds `s` with `value`; false if `s` is already present.
  bool add(std::string_view s, int32_t value);
  int32_t child(int32_t n, uint8_t b) const {
    for (const auto& k : nodes[n].kids)
      if (k.first == b) return k.second;
    return -1;
  }
  void all_strings(std::vector<std::string>* out) const;
};

constexpr int kInf = INT_MAX / 4;

// ---- DFA over bytes (string patterns and formats) -----------------------------------------------------
struct Dfa {
  std::vector<int32_t> next;   // [states][256], -1 = no transition (dead states are pruned)
  std::vector<uint8_t> accept;
  std::vector<int32_t> dist;   // fewest bytes from a state to an accepting state
  int32_t start = 0;
  int32_t max_dist = 0;        // largest finite dist (prune_dfa)
  // A pattern DFA with length bounds folded in (schema.cpp bounded_dfa): per state, the state of
  // the base DFA and the code points counted (saturated at lo when hi is unbounded).
  int32_t base = -1;
  int32_t lo = 0, hi = kInf;
  std::vector<int32_t> base_state, count;
  int states() const { return static_cast<int>(accept.size()); }
};

// Compiles a pattern (an ECMAScript regex subset, unanchored unless ^/$) into g->dfas; returns its
// index. Characters that a JSON string cannot hold raw ('"', '\', controls) and surrogates are
// never matched: generated strings carry no escapes. Errors name `where`.
struct Grammar;
Result<int> compile_regex(std::string_view pattern, Grammar* g, const std::string& where);
// Fills d->dist and cuts the edges into states that cannot reach acceptance; false if d->start
// cannot reach it.
bool prune_dfa(Dfa* d);
// The pattern this module uses for a JSON-schema "format", or nullptr if the format is unsupported.
const char* format_pattern(std::string_view format);

// ---- the compiled grammar ---------------------------------------------------------------------------
enum class NodeKind : uint8_t { kUnion, kObject, kArray, kString, kNumber, kInteger, kLiteral, kSeq };

struct Prop {
  std::string name;
  int32_t node = -1;
  bool required = false;
};

struct SeqItem {
  std::string lit;      // literal bytes, or
  int32_t node = -1;    // a value
};

struct Node {
  NodeKind kind = NodeKind::kUnion;
  std::string where;   // JSON pointer of the schema (errors)
  ByteSet first;       // bytes a value of this node may start with (after pass 2)
  int32_t min_depth = kInf;  // containers needed by the smallest instance (kInf: none is finite)
  // kUnion
  std::vector<int32_t> alts;
  bool one_of = false;
  std::vector<int32_t> table;  // [256] alt per first byte, -1 = none (after pass 2)
  // kObject
  std::vector<Prop> props;
  int32_t keys = -1;            // LitTrie of property names (raw bytes, no quotes)
  bool extra = false;           // undeclared keys allowed (their values: `additional`)
  int32_t additional = -1;
  uint64_t declared = 0, required = 0;
  int32_t min_props = 0, max_props = kInf;
  std::vector<uint64_t> fits;   // [remaining depth] props whose value fits in that many levels
  // kArray
  std::vector<int32_t> prefix;
  int32_t items = -1;           // after the prefix; -1 = no more items
  int32_t min_items = 0, max_items = kInf;
  // kString
  int32_t min_len = 0, max_len = kInf;  // code points
  int32_t dfa = -1;
  // kNumber / kInteger
  bool has_lo = false, has_hi = false, lo_ex = false, hi_ex = false;
  double lo = 0, hi = 0;
  int64_t ilo = 0, ihi = 0;     // kInteger: inclusive, set when has_lo / has_hi
  // kLiteral
  int32_t trie = -1;
  // kSeq
  std::vector<SeqItem> seq;
  bool tight = false;           // as a document: no white space around it (the rest of the grammar keeps its own)

  bool free_string() const { return kind == NodeKind::kString && min_len == 0 && max_len == kInf && dfa < 0; }
  int32_t item_node(int32_t i) const { return i < static_cast<int32_t>(prefix.size()) ? prefix[i] : items; }
};

struct Grammar {
  std::vector<Node> nodes;
  std::vector<LitTrie> tries;
  std::vector<Dfa> dfas;
  int ws_limit = 0;
  int max_depth = 32;
  // Canonical nodes (built by make_any): any value, any object, any array, free string, number.
  int32_t any = -1, any_object = -1, any_array = -1, free_string = -1, number = -1;
  // Pattern / format automata are compiled once per distinct pattern (regex_ids), and all of one
  // grammar's (every pattern of every tool of a request) share a budget: DFA states (256 int32 next
  // entries each) and subset-construction work (NFA states visited). Schemas are untrusted input
  // compiled on the request's thread; without it a 4 kB schema of 64 patterns took 50 s.
  std::map<std::string, int, std::less<>> regex_ids;
  int64_t dfa_states_left = 32768;
  int64_t subset_work_left = 16000000;

  int32_t add(Node n) {
    nodes.push_back(std::move(n));
    return static_cast<int32_t>(nodes.size()) - 1;
  }
  int32_t add_literal(const std::vector<std::string>& values, const std::string& where);
};

// Schema compilation (schema.cpp). compile_schema adds the schema's nodes to g and returns the
// root node; finish_grammar runs pass 2 (union tables, first bytes, depth/finiteness) once all
// roots are in.
void make_any(Grammar* g);
Result<int32_t> compile_schema(std::string_view schema_json, Grammar* g, const std::string& where_prefix);
Status finish_grammar(Grammar* g, const std::vector<int32_t>& roots);

// ---- the machine: a pushdown automaton over persistent stack frames ----------------------------------
enum FrameKind : uint8_t { kFRoot, kFValue, kFObj, kFArr, kFStr, kFNum, kFLit, kFSeq };

struct Frame {
  int32_t parent = -1;
  int32_t node = -1;
  uint8_t kind = 0, st = 0, ws = 0, u8 = 0;
  uint16_t depth = 0;  // open containers including this one
  uint8_t aux = 0, flags = 0;
  int32_t n = 0;       // count: properties, items, code points, integer digits
  int32_t pos = 0;     // literal trie node, DFA state, property index, sequence item
  int32_t keys = -1;   // object: chain of undeclared key hashes
  uint32_t off = 0;    // sequence literal offset, \u value, fraction/exponent digit counts
  uint64_t a = 0;      // object: used properties; number: integer magnitude
  uint64_t b = 0;      // object: hash of the key being read; number: fraction digits
};
static_assert(sizeof(Frame) == 48, "Frame layout");

struct KeyLink {
  uint64_t hash;
  int32_t next;
};

class Machine {
 public:
  explicit Machine(const Grammar& g) : g_(g) {}
  // A fresh document: a root frame with a pending value of `node`.
  int32_t start(int32_t node);
  // The state after one more byte, or -1 if the byte is rejected. Frames are never modified:
  // a step appends new frames, so earlier states stay valid until release() or compact().
  int32_t step(int32_t top, uint8_t b);
  // The bytes so far form a complete document.
  bool can_end(int32_t top) const;
  // If `top` is inside a free JSON string (or an object key with undeclared keys allowed), and
  // not inside an escape: its UTF-8 decoder state, so every token made of plain string bytes that
  // continues valid UTF-8 is allowed. Otherwise -1.
  // *budget: code points the string may still take (kInf when unbounded).
  int fast_string(int32_t top, int32_t* budget) const;
  // If `top` is inside a pattern/format string (no escapes possible there): its DFA and state.
  bool dfa_string(int32_t top, int32_t* dfa, int32_t* state) const;

  struct Mark {
    size_t frames, keys;
  };
  Mark mark() const { return Mark{pool_.size(), keys_.size()}; }
  void release(Mark m) {
    pool_.resize(m.frames);
    keys_.resize(m.keys);
  }
  // Copies the chain of `top` into fresh pools and returns its new index.
  int32_t compact(int32_t top);
  size_t pool_size() const { return pool_.size(); }
  // A byte string that identifies the state (the mask cache key).
  void state_key(int32_t top, std::string* out) const;
  const Frame& frame(int32_t i) const { return pool_[static_cast<size_t>(i)]; }

 private:
  int32_t push(const Frame& f) {
    pool_.push_back(f);
    return static_cast<int32_t>(pool_.size()) - 1;
  }
  int32_t step_frame(int32_t idx, uint8_t b);
  int32_t open_value(int32_t parent, uint16_t depth, int32_t node, uint8_t b);
  int32_t step_obj(int32_t idx, const Frame& f, uint8_t b);
  int32_t step_arr(int32_t idx, const Frame& f, uint8_t b);
  int32_t step_str(const Frame& f, uint8_t b);
  int32_t step_num(const Frame& f, uint8_t b);
  int32_t step_lit(const Frame& f, uint8_t b);
  int32_t step_seq(int32_t idx, const Frame& f, uint8_t b);
  int32_t start_key(const Frame& f);
  bool lazily_complete(const Frame& f) const;
  bool number_complete(const Frame& f) const;
  bool number_viable(const Node& n, bool neg, int phase, uint64_t m, int idig, uint64_t frac, int fdig) const;
  bool obj_can_add(const Node& n, const Frame& f) const;
  bool obj_can_close(const Node& n, const Frame& f) const;
  bool fits(int32_t node, int depth) const;

  const Grammar& g_;
  std::vector<Frame> pool_;
  std::vector<KeyLink> keys_;
};

// ---- vocabulary index --------------------------------------------------------------------------------
struct Trie {
  // Nodes in DFS order; node 0 is the root (empty prefix).
  std::vector<uint32_t> edge_begin;  // [nodes + 1]
  std::vector<uint8_t> edge_byte;    // [edges]
  std::vector<uint32_t> edge_child;  // [edges]
  std::vector<uint32_t> tok_begin;   // [nodes + 1]
  std::vector<int32_t> toks;
  size_t nodes() const { return edge_begin.empty() ? 0 : edge_begin.size() - 1; }
  void build(const std::vector<std::string>& bytes, const std::vector<int32_t>& ids);
};

struct VocabIndex {
  uint64_t serial = 0;  // unique per built vocabulary (cache keys)
  size_t size = 0;
  size_t words = 0;
  std::vector<std::string> bytes;
  std::vector<uint8_t> special;
  Trie full;         // every normal token
  Trie str_special;  // normal tokens with a byte that cannot be plain string content
  std::vector<uint32_t> safe[kU8States];  // per UTF-8 state: tokens of plain string bytes that continue it
  std::vector<uint32_t> normal;           // every normal token
  // Plain-string tokens by length: plain_le[k] has those with at most k code points (lead bytes),
  // k <= plain_le.size() - 1; max_plain_cp is the longest such token.
  std::vector<std::vector<uint32_t>> plain_le;
  int32_t max_plain_cp = 0;
  std::vector<int32_t> lf;  // normal tokens that are one or two line feeds
};

// ORs into out the plain-byte tokens that the DFA can read from `state` without dying (they keep
// the string open and completable). A DFS of the vocabulary trie with table lookups only.
void dfa_plain_mask(const Dfa& d, int32_t state, const VocabIndex& v, uint32_t* out, uint64_t* steps);

inline void set_bit(uint32_t* m, int32_t id) { m[id >> 5] |= 1u << (id & 31); }
inline bool get_bit(const uint32_t* m, int32_t id) { return (m[id >> 5] >> (id & 31)) & 1u; }

}  // namespace detail
}  // namespace constrain
}  // namespace ts
