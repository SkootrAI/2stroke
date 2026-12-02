// Vocabulary index: byte tries over the token strings and precomputed masks (internal.h).
#include <algorithm>
#include <atomic>
#include <numeric>

#include "constrain/internal.h"
#include "text/tokenizer.h"

namespace ts {
namespace constrain {

namespace detail {

void Trie::build(const std::vector<std::string>& bytes, const std::vector<int32_t>& ids) {
  std::vector<int32_t> order = ids;
  std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
    const int c = bytes[static_cast<size_t>(a)].compare(bytes[static_cast<size_t>(b)]);
    return c != 0 ? c < 0 : a < b;
  });
  // Nodes are created in preorder: sorted strings share their prefix path with the previous one.
  std::vector<uint32_t> parent = {0};
  std::vector<uint8_t> pbyte = {0};
  std::vector<uint32_t> node_of(order.size());
  std::vector<uint32_t> path = {0};
  const std::string* prev = nullptr;
  for (size_t k = 0; k < order.size(); ++k) {
    const std::string& s = bytes[static_cast<size_t>(order[k])];
    size_t l = 0;
    if (prev) {
      const size_t m = std::min(prev->size(), s.size());
      while (l < m && (*prev)[l] == s[l]) ++l;
    }
    path.resize(l + 1);
    for (size_t i = l; i < s.size(); ++i) {
      parent.push_back(path[i]);
      pbyte.push_back(static_cast<uint8_t>(s[i]));
      path.push_back(static_cast<uint32_t>(parent.size()) - 1);
    }
    node_of[k] = path[s.size()];
    prev = &s;
  }
  const size_t n = parent.size();
  edge_begin.assign(n + 1, 0);
  for (size_t i = 1; i < n; ++i) ++edge_begin[parent[i] + 1];
  for (size_t i = 0; i < n; ++i) edge_begin[i + 1] += edge_begin[i];
  edge_byte.assign(n > 0 ? n - 1 : 0, 0);
  edge_child.assign(edge_byte.size(), 0);
  std::vector<uint32_t> fill(edge_begin.begin(), edge_begin.end() - 1);
  for (size_t i = 1; i < n; ++i) {
    const uint32_t e = fill[parent[i]]++;
    edge_byte[e] = pbyte[i];
    edge_child[e] = static_cast<uint32_t>(i);
  }
  tok_begin.assign(n + 1, 0);
  for (size_t k = 0; k < order.size(); ++k) ++tok_begin[node_of[k] + 1];
  for (size_t i = 0; i < n; ++i) tok_begin[i + 1] += tok_begin[i];
  toks.assign(order.size(), 0);
  std::vector<uint32_t> tf(tok_begin.begin(), tok_begin.end() - 1);
  for (size_t k = 0; k < order.size(); ++k) toks[tf[node_of[k]]++] = order[k];
}

void dfa_plain_mask(const Dfa& d, int32_t state, const VocabIndex& v, uint32_t* out, uint64_t* steps) {
  const Trie& t = v.full;
  struct It {
    uint32_t node, e;
    int32_t state;
  };
  std::vector<It> st;
  st.reserve(64);
  st.push_back(It{0, t.edge_begin[0], state});
  uint64_t n = 0;
  while (!st.empty()) {
    It& it = st.back();
    if (it.e == t.edge_begin[it.node + 1]) {
      st.pop_back();
      continue;
    }
    const uint32_t e = it.e++;
    const uint8_t b = t.edge_byte[e];
    ++n;
    if (!string_plain_byte(b)) continue;
    const int32_t s = d.next[static_cast<size_t>(it.state) * 256 + b];
    if (s < 0) continue;
    const uint32_t c = t.edge_child[e];
    for (uint32_t k = t.tok_begin[c]; k < t.tok_begin[c + 1]; ++k) set_bit(out, t.toks[k]);
    if (t.edge_begin[c] != t.edge_begin[c + 1]) st.push_back(It{c, t.edge_begin[c], s});
  }
  if (steps) *steps += n;
}

}  // namespace detail

Result<std::shared_ptr<const Vocabulary>> Vocabulary::build(const std::vector<std::string>& token_bytes,
                                                            const std::vector<uint8_t>& special) {
  if (token_bytes.size() != special.size())
    return Status(StatusCode::kInvalidArgument, "constrain: token_bytes and special differ in size");
  if (token_bytes.empty()) return Status(StatusCode::kInvalidArgument, "constrain: empty vocabulary");
  auto idx = std::make_unique<detail::VocabIndex>();
  static std::atomic<uint64_t> serial{0};
  idx->serial = ++serial;
  idx->size = token_bytes.size();
  idx->words = (idx->size + 31) / 32;
  idx->bytes = token_bytes;
  idx->special = special;
  std::vector<int32_t> normal, str_special;
  std::vector<int32_t> plain_cp(token_bytes.size(), -1);
  idx->normal.assign(idx->words, 0);
  for (int u = 0; u < detail::kU8States; ++u) idx->safe[u].assign(idx->words, 0);
  for (size_t i = 0; i < token_bytes.size(); ++i) {
    const std::string& s = token_bytes[i];
    if (special[i] || s.empty()) continue;
    const int32_t id = static_cast<int32_t>(i);
    normal.push_back(id);
    if (s == "\n" || s == "\n\n") idx->lf.push_back(id);
    detail::set_bit(idx->normal.data(), id);
    bool plain = true;
    for (char c : s) plain = plain && detail::string_plain_byte(static_cast<uint8_t>(c));
    if (!plain) {
      str_special.push_back(id);
      continue;
    }
    int32_t cps = 0;
    for (char c : s) cps += (static_cast<uint8_t>(c) & 0xC0) != 0x80 ? 1 : 0;
    plain_cp[i] = cps;
    idx->max_plain_cp = std::max(idx->max_plain_cp, cps);
    for (int u = 0; u < detail::kU8States; ++u) {
      int st = u;
      for (char c : s) {
        st = detail::utf8_step(st, static_cast<uint8_t>(c));
        if (st < 0) break;
      }
      if (st >= 0) detail::set_bit(idx->safe[u].data(), id);
    }
  }
  // Length-bounded string masks (cumulative), up to kMaxLenMasks code points.
  constexpr int32_t kMaxLenMasks = 256;
  const int32_t k_max = std::min(idx->max_plain_cp, kMaxLenMasks);
  idx->plain_le.assign(static_cast<size_t>(k_max) + 1, std::vector<uint32_t>(idx->words, 0));
  for (size_t i = 0; i < plain_cp.size(); ++i)
    if (plain_cp[i] >= 0 && plain_cp[i] <= k_max) detail::set_bit(idx->plain_le[static_cast<size_t>(plain_cp[i])].data(), static_cast<int32_t>(i));
  for (int32_t k = 1; k <= k_max; ++k)
    for (size_t w = 0; w < idx->words; ++w) idx->plain_le[static_cast<size_t>(k)][w] |= idx->plain_le[static_cast<size_t>(k) - 1][w];
  idx->full.build(token_bytes, normal);
  idx->str_special.build(token_bytes, str_special);
  std::shared_ptr<Vocabulary> v(new Vocabulary());
  v->index_ = std::move(idx);
  return std::shared_ptr<const Vocabulary>(std::move(v));
}

Result<std::shared_ptr<const Vocabulary>> Vocabulary::from_tokenizer(const text::Tokenizer& tokenizer) {
  const size_t n = tokenizer.vocab_size();
  std::vector<std::string> bytes(n);
  std::vector<uint8_t> special(n, 0);
  for (size_t i = 0; i < n; ++i) {
    const auto id = static_cast<text::TokenId>(i);
    bytes[i] = std::string(tokenizer.token_bytes(id));
    special[i] = tokenizer.is_added(id) ? 1 : 0;
  }
  return build(bytes, special);
}

Vocabulary::~Vocabulary() = default;

size_t Vocabulary::size() const { return index_->size; }

}  // namespace constrain
}  // namespace ts
