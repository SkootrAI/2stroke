// Constraint (compilation entry points), ByteAcceptor and Matcher (the per-request state).
//
// The mask of a JSON state is a depth-first walk of the vocabulary trie: each trie edge is one
// machine step from the parent's state; a subtree is cut as soon as a byte is rejected, and every
// token that ends at a reached node is allowed. Machine states are persistent, so the walk backs
// out of a subtree by cutting the frame pools back to a mark. Inside a string that any plain
// bytes may continue (no pattern), the plain-byte tokens come from precomputed masks and only the
// tokens with a quote, backslash or control byte are walked.
#include <algorithm>
#include <chrono>
#include <cstring>
#include <deque>
#include <mutex>
#include <unordered_map>

#include "constrain/internal.h"
#include "engine/engine.h"
#include "server/json.h"

namespace ts {
namespace constrain {

using detail::Grammar;
using detail::Machine;
using detail::Node;
using detail::NodeKind;

namespace {

static_assert(ControlIds().message_model == engine::reply_ids::kMessageModel);
static_assert(ControlIds().content_text == engine::reply_ids::kContentText);
static_assert(ControlIds().end_sampling == engine::reply_ids::kEndSampling);
static_assert(ControlIds().content_thinking == engine::reply_ids::kContentThinking);
static_assert(ControlIds().end_message == engine::reply_ids::kEndMessage);
static_assert(ControlIds().invoke_tool_json == engine::reply_ids::kInvokeToolJson);

Status check_options(const Options& o) {
  if (o.framing == Options::Framing::kInlineThink &&
      (o.end_ids.empty() || o.inline_ids.think_open < 0 || o.inline_ids.think_close < 0))
    return Status(StatusCode::kInvalidArgument, "constrain: the inline-think framing needs its think and end ids");
  if (o.max_depth < 1 || o.max_depth > 128)
    return Status(StatusCode::kInvalidArgument, "constrain: max_depth must be in [1, 128]");
  if (o.max_whitespace < 0 || o.max_whitespace > 64)
    return Status(StatusCode::kInvalidArgument, "constrain: max_whitespace must be in [0, 64]");
  if (o.framing == Options::Framing::kRaw && o.end_ids.empty())
    return Status(StatusCode::kInvalidArgument, "constrain: raw framing needs at least one end id");
  return Status::ok();
}

std::unique_ptr<Grammar> new_grammar(const Options& o, bool tool) {
  auto g = std::make_unique<Grammar>();
  // Inkling's tool arguments are compact; a Qwen3 reply writes them with single spaces.
  g->ws_limit = tool ? (o.framing == Options::Framing::kInlineThink ? 1 : 0) : o.max_whitespace;
  g->max_depth = o.max_depth;
  detail::make_any(g.get());
  return g;
}

}  // namespace

struct Constraint::DfaCache {
  std::mutex mu;
  std::unordered_map<std::string, std::vector<uint32_t>> masks;  // key: vocabulary, dfa, state
};

Constraint::~Constraint() = default;

void set_framing(const engine::ReplyFormat& format, Options* options) {
  if (format.kind == engine::ReplyFormat::Kind::kInlineThink) {
    options->framing = Options::Framing::kInlineThink;
    options->inline_ids = {format.think_open, format.think_close, format.tool_open, format.tool_close, format.tool_args};
    options->end_ids = format.end_of_turn;
    return;
  }
  options->framing = Options::Framing::kChat;
  options->ids.message_model = format.message_model;
  options->ids.content_text = format.content_text;
  options->ids.end_sampling = format.end_of_turn.empty() ? -1 : format.end_of_turn[0];
  options->ids.content_thinking = format.think_open;
  options->ids.end_message = format.think_close;
  options->ids.invoke_tool_json = format.invoke_tool_json;
}

void Constraint::or_dfa_mask(const Vocabulary& vocab, int32_t dfa, int32_t state, uint32_t* out,
                             uint64_t* steps) const {
  const size_t words = vocab.mask_words();
  std::string key(16, '\0');
  const uint64_t serial = vocab.index().serial;
  std::memcpy(&key[0], &serial, 8);
  std::memcpy(&key[8], &dfa, 4);
  std::memcpy(&key[12], &state, 4);
  {
    std::lock_guard<std::mutex> lock(dfa_cache_->mu);
    auto it = dfa_cache_->masks.find(key);
    if (it != dfa_cache_->masks.end()) {
      for (size_t w = 0; w < words; ++w) out[w] |= it->second[w];
      return;
    }
  }
  std::vector<uint32_t> m(words, 0);
  detail::dfa_plain_mask(grammar_->dfas[static_cast<size_t>(dfa)], state, vocab.index(), m.data(), steps);
  for (size_t w = 0; w < words; ++w) out[w] |= m[w];
  std::lock_guard<std::mutex> lock(dfa_cache_->mu);
  if (dfa_cache_->masks.size() < kDfaMaskCache) dfa_cache_->masks.emplace(std::move(key), std::move(m));
}

Result<std::shared_ptr<const Constraint>> Constraint::json_object(const Options& options) {
  TS_RETURN_IF_ERROR(check_options(options));
  std::shared_ptr<Constraint> c(new Constraint());
  c->dfa_cache_ = std::make_unique<DfaCache>();
  c->options_ = options;
  c->grammar_ = new_grammar(options, false);
  c->json_seq_ = c->grammar_->any_object;
  TS_RETURN_IF_ERROR(detail::finish_grammar(c->grammar_.get(), {c->json_seq_}));
  return std::shared_ptr<const Constraint>(std::move(c));
}

Result<std::shared_ptr<const Constraint>> Constraint::json_schema(std::string_view schema_json,
                                                                  const Options& options) {
  TS_RETURN_IF_ERROR(check_options(options));
  std::shared_ptr<Constraint> c(new Constraint());
  c->dfa_cache_ = std::make_unique<DfaCache>();
  c->options_ = options;
  c->grammar_ = new_grammar(options, false);
  TS_ASSIGN_OR_RETURN(c->json_seq_, detail::compile_schema(schema_json, c->grammar_.get(), "#"));
  TS_RETURN_IF_ERROR(detail::finish_grammar(c->grammar_.get(), {c->json_seq_}));
  return std::shared_ptr<const Constraint>(std::move(c));
}

Result<std::shared_ptr<const Constraint>> Constraint::tool_call(const std::vector<ToolSpec>& tools,
                                                                std::string_view forced_name,
                                                                const Options& options) {
  TS_RETURN_IF_ERROR(check_options(options));
  const bool inl = options.framing == Options::Framing::kInlineThink;
  const bool inl_split = inl && options.inline_ids.tool_args >= 0;
  if (inl && (options.inline_ids.tool_open < 0 || (!inl_split && options.inline_ids.tool_close < 0)))
    return Status(StatusCode::kInvalidArgument, "constrain: the model has no tool call ids");
  if (tools.empty()) return Status(StatusCode::kInvalidArgument, "constrain: a tool call needs at least one tool");
  for (size_t i = 0; i < tools.size(); ++i) {
    const std::string& n = tools[i].name;
    if (n.empty()) return Status(StatusCode::kInvalidArgument, "constrain: a tool has an empty name");
    if (!json::valid_utf8(n)) return Status(StatusCode::kInvalidArgument, "constrain: tool name is not valid UTF-8");
    for (char ch : n)
      if (!detail::string_plain_byte(static_cast<uint8_t>(ch)))
        return Status(StatusCode::kInvalidArgument,
                      "constrain: tool name '" + n + "' has a character that needs escaping in JSON (unsupported)");
    for (size_t j = 0; j < i; ++j)
      if (tools[j].name == n) return Status(StatusCode::kInvalidArgument, "constrain: duplicate tool name '" + n + "'");
  }
  std::vector<const ToolSpec*> sel;
  for (const ToolSpec& t : tools)
    if (forced_name.empty() || t.name == forced_name) sel.push_back(&t);
  if (sel.empty())
    return Status(StatusCode::kInvalidArgument,
                  "constrain: tool_choice names '" + std::string(forced_name) + "', which is not in tools");
  std::shared_ptr<Constraint> c(new Constraint());
  c->dfa_cache_ = std::make_unique<DfaCache>();
  c->options_ = options;
  c->is_tool_ = true;
  c->grammar_ = new_grammar(options, true);
  Grammar* g = c->grammar_.get();
  std::vector<int32_t> roots;
  for (const ToolSpec* t : sel) {
    const std::string where = "tools[" + t->name + "].parameters#";
    if (t->parameters_json.empty()) {
      roots.push_back(g->add_literal({"{}"}, where));
      continue;
    }
    int32_t r = -1;
    TS_ASSIGN_OR_RETURN(r, detail::compile_schema(t->parameters_json, g, where));
    roots.push_back(r);
  }
  TS_RETURN_IF_ERROR(detail::finish_grammar(g, roots));
  // The arguments are a JSON object: take the object alternative of each root.
  for (size_t i = 0; i < sel.size(); ++i) {
    int32_t r = roots[i];
    const Node& n = g->nodes[static_cast<size_t>(r)];
    if (n.kind == NodeKind::kUnion) r = n.table.empty() ? -1 : n.table['{'];
    if (r < 0 || !(g->nodes[static_cast<size_t>(r)].kind == NodeKind::kObject ||
                   g->nodes[static_cast<size_t>(r)].kind == NodeKind::kLiteral))
      return Status(StatusCode::kInvalidArgument,
                    "constrain: tools[" + sel[i]->name + "].parameters does not describe a JSON object");
    if (g->nodes[static_cast<size_t>(r)].kind == NodeKind::kLiteral) {
      // An enum/const of objects (or "{}"): keep the object values only.
      std::vector<std::string> all, objs;
      g->tries[static_cast<size_t>(g->nodes[static_cast<size_t>(r)].trie)].all_strings(&all);
      for (const std::string& s : all)
        if (!s.empty() && s[0] == '{') objs.push_back(s);
      if (objs.empty())
        return Status(StatusCode::kInvalidArgument,
                      "constrain: tools[" + sel[i]->name + "].parameters does not describe a JSON object");
      r = g->add_literal(objs, g->nodes[static_cast<size_t>(r)].where);
    }
    Node seq;
    seq.kind = NodeKind::kSeq;
    seq.where = "tools[" + sel[i]->name + "]";
    if (inl_split) {
      // Tekken v15: [TOOL_CALLS]<name>[ARGS]<json_object> with no wrapper around the arguments object.
      detail::SeqItem b;
      b.node = r;
      seq.seq = {b};
      seq.tight = true;
    } else {
      detail::SeqItem a, b, e;
      // kInlineThink: the part up to the colon is the name literal (it picks the tool); the space before the value and
      // the LF before </tool_call> belong to the body, so that a token may join them to the braces.
      a.lit = inl ? std::string(" ") : "{\"name\":" + json::quote(sel[i]->name) + ",\"args\":";
      b.node = r;
      e.lit = inl ? "}\n" : "}";
      seq.seq = {a, b, e};
      seq.tight = inl;
    }
    c->tool_seq_.push_back(g->add(std::move(seq)));
    c->tool_names_.push_back(sel[i]->name);
  }
  std::vector<std::string> heads = c->tool_names_;
  if (inl && !inl_split)
    for (std::string& n : heads) n = "\n{\"name\": " + json::quote(n) + ", \"arguments\":";
  c->name_seq_ = g->add_literal(heads, "(tool names)");
  if (inl) g->nodes[static_cast<size_t>(c->name_seq_)].tight = true;
  c->tool_heads_ = std::move(heads);
  std::vector<int32_t> all_roots = c->tool_seq_;
  all_roots.push_back(c->name_seq_);
  TS_RETURN_IF_ERROR(detail::finish_grammar(g, all_roots));
  return std::shared_ptr<const Constraint>(std::move(c));
}

Result<std::shared_ptr<const Constraint>> Constraint::from_spec(const engine::ConstraintSpec& spec,
                                                                const std::vector<ToolSpec>& tools,
                                                                const Options& options) {
  using K = engine::ConstraintSpec::Kind;
  switch (spec.kind) {
    case K::kNone: return std::shared_ptr<const Constraint>();
    case K::kJsonObject: return json_object(options);
    case K::kJsonSchema: return json_schema(spec.json_schema, options);
    case K::kToolCall: return tool_call(tools, spec.tool_name, options);
  }
  return Status(StatusCode::kInvalidArgument, "constrain: unknown constraint kind");
}

// ---- ByteAcceptor ---------------------------------------------------------------------------------------
ByteAcceptor::ByteAcceptor(std::shared_ptr<const Constraint> constraint, int tool) : c_(std::move(constraint)) {
  seq_ = c_->is_tool_call() ? c_->tool_seq_[static_cast<size_t>(tool)] : c_->json_seq_;
  m_ = std::make_unique<Machine>(c_->grammar());
  reset();
}

ByteAcceptor::~ByteAcceptor() = default;

void ByteAcceptor::reset() {
  m_->release(Machine::Mark{0, 0});
  top_ = m_->start(seq_);
}

bool ByteAcceptor::feed(std::string_view bytes) {
  const Machine::Mark mk = m_->mark();
  int32_t s = top_;
  for (char ch : bytes) {
    s = m_->step(s, static_cast<uint8_t>(ch));
    if (s < 0) {
      m_->release(mk);
      return false;
    }
  }
  top_ = m_->compact(s);
  return true;
}

bool ByteAcceptor::can_end() const { return m_->can_end(top_); }

// ---- Matcher --------------------------------------------------------------------------------------------
struct Matcher::Cache {
  std::unordered_map<std::string, std::vector<uint32_t>> map;
  std::deque<std::string> order;
  std::string key;
};

Matcher::Matcher(std::shared_ptr<const Constraint> constraint, std::shared_ptr<const Vocabulary> vocab)
    : c_(std::move(constraint)), v_(std::move(vocab)) {
  m_ = std::make_unique<Machine>(c_->grammar());
  mask_.assign(v_->mask_words(), 0);
  cache_ = std::make_unique<Cache>();
  reset();
}

Matcher::~Matcher() = default;

void Matcher::reset() {
  thought_ = after_think_ = false;
  lf_ = 0;
  calls_ = 0;
  body_.clear();
  mask_valid_ = false;
  m_->release(Machine::Mark{0, 0});
  top_ = -1;
  phase_ = kHeader;
  if (c_->options().framing == Options::Framing::kRaw) {
    if (c_->is_tool_call()) start_name();
    else start_body(c_->json_seq_);
  } else if (inline_framing()) {
    thought_ = c_->options().start != engine::ReplyStart::kFormat;
    if (c_->options().start == engine::ReplyStart::kThinking) phase_ = kThink;
    else answer_start();
  }
}

// kInlineThink: waits for the first id of the answer.
void Matcher::answer_start() {
  if (c_->is_tool_call()) phase_ = kHeader;
  else start_body(c_->json_seq_);
}

bool Matcher::is_lf(TokenId id, size_t max_len) const {
  const detail::VocabIndex& v = v_->index();
  if (id < 0 || static_cast<size_t>(id) >= v.size || v.special[static_cast<size_t>(id)]) return false;
  const std::string& b = v.bytes[static_cast<size_t>(id)];
  return !b.empty() && b.size() <= max_len && b.find_first_not_of('\n') == std::string::npos;
}

void Matcher::start_body(int seq) {
  m_->release(Machine::Mark{0, 0});
  top_ = m_->start(seq);
  body_.clear();
  phase_ = kBody;
}

void Matcher::start_name() {
  m_->release(Machine::Mark{0, 0});
  top_ = m_->start(c_->name_seq_);
  body_.clear();
  phase_ = kName;
}

bool Matcher::thinking_allowed() const {
  return c_->options().framing != Options::Framing::kRaw && c_->options().allow_thinking && !thought_ && calls_ == 0;
}

bool Matcher::done() const { return phase_ == kDone; }

bool Matcher::can_end() const { return (phase_ == kBody || phase_ == kName) && m_->can_end(top_); }

void Matcher::walk(int32_t top, uint32_t* out) {
  const detail::VocabIndex& v = v_->index();
  const size_t words = v.words;
  int32_t budget = detail::kInf;
  const int u = m_->fast_string(top, &budget);
  const detail::Trie* t = &v.full;
  int32_t dfa = -1, dstate = -1;
  if (u < 0 && m_->dfa_string(top, &dfa, &dstate)) {
    // A length-bounded pattern far from both bounds behaves like its base DFA: once lo code
    // points are written and the room left exceeds the longest token plus the longest way to
    // acceptance, every token the base DFA survives keeps the string completable. The base masks
    // are shared by all counts, so the walk is paid once per base state, not per length.
    const detail::Dfa& d = c_->grammar().dfas[static_cast<size_t>(dfa)];
    if (d.base >= 0) {
      const int32_t cnt = d.count[static_cast<size_t>(dstate)];
      const detail::Dfa& bd = c_->grammar().dfas[static_cast<size_t>(d.base)];
      if (cnt >= d.lo && (d.hi >= detail::kInf || static_cast<int64_t>(d.hi) - cnt >=
                                                       static_cast<int64_t>(v.max_plain_cp) + bd.max_dist)) {
        dstate = d.base_state[static_cast<size_t>(dstate)];
        dfa = d.base;
      }
    }
    c_->or_dfa_mask(*v_, dfa, dstate, out, &stats_.trie_steps);
    t = &v.str_special;
  }
  if (u >= 0) {
    const uint32_t* safe = v.safe[u].data();
    if (budget >= v.max_plain_cp) {
      for (size_t w = 0; w < words; ++w) out[w] |= safe[w];
      t = &v.str_special;
    } else if (budget < static_cast<int32_t>(v.plain_le.size())) {
      const uint32_t* le = v.plain_le[static_cast<size_t>(std::max(budget, 0))].data();
      for (size_t w = 0; w < words; ++w) out[w] |= safe[w] & le[w];
      t = &v.str_special;
    }
  }
  struct It {
    uint32_t node, e;
    int32_t state;
    Machine::Mark mark;
  };
  std::vector<It> st;
  st.reserve(64);
  st.push_back(It{0, t->edge_begin[0], top, m_->mark()});
  uint64_t steps = 0;
  while (!st.empty()) {
    It& it = st.back();
    if (it.e == t->edge_begin[it.node + 1]) {
      m_->release(it.mark);
      st.pop_back();
      continue;
    }
    const uint32_t e = it.e++;
    const int32_t from = it.state;
    const Machine::Mark mk = m_->mark();
    const int32_t s = m_->step(from, t->edge_byte[e]);
    ++steps;
    if (s < 0) {
      m_->release(mk);
      continue;
    }
    const uint32_t c = t->edge_child[e];
    for (uint32_t k = t->tok_begin[c]; k < t->tok_begin[c + 1]; ++k) detail::set_bit(out, t->toks[k]);
    if (t->edge_begin[c] != t->edge_begin[c + 1])
      st.push_back(It{c, t->edge_begin[c], s, mk});
    else
      m_->release(mk);
  }
  stats_.trie_steps += steps;
}

void Matcher::compute_mask(uint32_t* out) {
  const detail::VocabIndex& v = v_->index();
  const size_t words = v.words;
  std::memset(out, 0, words * sizeof(uint32_t));
  const ControlIds& ids = c_->options().ids;
  auto allow = [&](TokenId id) {
    if (id >= 0 && static_cast<size_t>(id) < v.size) detail::set_bit(out, id);
  };
  const bool chat = c_->options().framing == Options::Framing::kChat;
  const bool inl = inline_framing();
  const InlineThinkIds& in = c_->options().inline_ids;
  auto allow_lf = [&](size_t max_len) {
    for (TokenId id : v.lf) if (is_lf(id, max_len)) allow(id);
  };
  if (inl) {
    if (phase_ == kHeader) {
      allow(in.tool_open);
      if (calls_ > 0) {
        for (TokenId e : c_->options().end_ids) allow(e);
      }
      if (thinking_allowed()) allow(in.think_open);
      if (lf_allowed()) allow_lf(2 - static_cast<size_t>(lf_));
      return;
    }
    if (phase_ == kThink) {
      std::memcpy(out, v.normal.data(), words * sizeof(uint32_t));
      allow(in.think_close);
      return;
    }
    if (phase_ == kAfterBody) {
      for (TokenId e : c_->options().end_ids) allow(e);
      if (c_->options().parallel_tool_calls) allow_lf(1);
      return;
    }
  }
  switch (phase_) {
    case kHeader: allow(ids.message_model); return;
    case kKind:
      allow(ids.content_text);
      if (thinking_allowed()) allow(ids.content_thinking);
      return;
    case kThink:
      std::memcpy(out, v.normal.data(), words * sizeof(uint32_t));
      allow(ids.end_message);
      return;
    case kAfterBody:
      allow(ids.end_sampling);
      if (c_->is_tool_call() && c_->options().parallel_tool_calls) allow(ids.message_model);
      return;
    case kDone: return;
    case kName:
    case kBody: break;
  }
  bool cached = false;
  if (c_->options().max_mask_cache > 0) {
    std::string& key = cache_->key;
    m_->state_key(top_, &key);
    key.push_back(static_cast<char>(phase_));
    auto it = cache_->map.find(key);
    if (it != cache_->map.end()) {
      std::memcpy(out, it->second.data(), words * sizeof(uint32_t));
      ++stats_.cache_hits;
      cached = true;
    }
  }
  if (!cached) {
    walk(top_, out);
    if (c_->options().max_mask_cache > 0) {
      if (cache_->order.size() >= static_cast<size_t>(c_->options().max_mask_cache)) {
        cache_->map.erase(cache_->order.front());
        cache_->order.pop_front();
      }
      cache_->map.emplace(cache_->key, std::vector<uint32_t>(out, out + words));
      cache_->order.push_back(cache_->key);
    }
  }
  const bool end = m_->can_end(top_);
  if (inl) {
    if (phase_ == kName) {
      if (split_inline_tool() && end) allow(in.tool_args);
      return;
    }
    if (c_->is_tool_call()) {
      if (end) {
        if (in.tool_close >= 0) {
          allow(in.tool_close);
        } else {
          for (TokenId e : c_->options().end_ids) allow(e);
          if (c_->options().parallel_tool_calls) allow(in.tool_open);
        }
      }
      return;
    }
    if (body_.empty()) {
      if (thinking_allowed()) allow(in.think_open);
      if (lf_allowed()) allow_lf(2 - static_cast<size_t>(lf_));
    }
    if (end)
      for (TokenId e : c_->options().end_ids) allow(e);
    return;
  }
  if (phase_ == kName) {
    if (body_.empty() && thinking_allowed()) allow(ids.content_thinking);
    if (end) allow(ids.invoke_tool_json);
  } else if (end) {
    if (chat) allow(ids.end_message);
    else
      for (TokenId e : c_->options().end_ids) allow(e);
  }
}

const uint32_t* Matcher::mask() {
  if (phase_ == kDone) return nullptr;
  if (!mask_valid_) {
    const auto t0 = std::chrono::steady_clock::now();
    compute_mask(mask_.data());
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    ++stats_.masks;
    stats_.mask_us += us;
    stats_.max_mask_us = std::max(stats_.max_mask_us, us);
    mask_valid_ = true;
  }
  return mask_.data();
}

Status Matcher::fill_mask(uint32_t* out, size_t words) {
  if (words < v_->mask_words())
    return Status(StatusCode::kInvalidArgument, "constrain: fill_mask buffer is smaller than the vocabulary mask");
  const uint32_t* m = mask();
  if (!m) return Status(StatusCode::kOutOfRange, "constrain: the constrained output is complete (done)");
  std::memcpy(out, m, v_->mask_words() * sizeof(uint32_t));
  if (words > v_->mask_words()) std::memset(out + v_->mask_words(), 0, (words - v_->mask_words()) * sizeof(uint32_t));
  return Status::ok();
}

bool Matcher::step_token(TokenId id, int32_t* top) const {
  const detail::VocabIndex& v = v_->index();
  if (id < 0 || static_cast<size_t>(id) >= v.size || v.special[static_cast<size_t>(id)]) return false;
  const std::string& bytes = v.bytes[static_cast<size_t>(id)];
  if (bytes.empty()) return false;
  int32_t s = top_;
  for (char ch : bytes) {
    s = m_->step(s, static_cast<uint8_t>(ch));
    if (s < 0) return false;
  }
  *top = s;
  return true;
}

void Matcher::commit(int32_t top) { top_ = m_->compact(top); }

bool Matcher::allowed(TokenId id) const {
  if (mask_valid_) return id >= 0 && static_cast<size_t>(id) < v_->size() && detail::get_bit(mask_.data(), id);
  const ControlIds& ids = c_->options().ids;
  const bool chat = c_->options().framing == Options::Framing::kChat;
  const detail::VocabIndex& v = v_->index();
  if (id < 0 || static_cast<size_t>(id) >= v.size) return false;
  if (inline_framing()) {
    const InlineThinkIds& in = c_->options().inline_ids;
    const std::vector<TokenId>& ends = c_->options().end_ids;
    const bool is_end = std::find(ends.begin(), ends.end(), id) != ends.end();
    const bool normal = !v.special[static_cast<size_t>(id)] && !v.bytes[static_cast<size_t>(id)].empty();
    const bool lf = lf_allowed() && is_lf(id, 2 - static_cast<size_t>(lf_));
    switch (phase_) {
      case kHeader: return id == in.tool_open || (calls_ > 0 && is_end) || (id == in.think_open && thinking_allowed()) || lf;
      case kThink: return id == in.think_close || normal;
      case kAfterBody: return is_end || (c_->options().parallel_tool_calls && is_lf(id, 1));
      case kDone: return false;
      default: break;
    }
    if (phase_ == kName && split_inline_tool() && id == in.tool_args) return m_->can_end(top_);
    if (phase_ == kBody) {
      if (!c_->is_tool_call() && body_.empty() && ((id == in.think_open && thinking_allowed()) || lf)) return true;
      if (m_->can_end(top_)) {
        if (!c_->is_tool_call()) {
          if (is_end) return true;
        } else if (in.tool_close >= 0) {
          if (id == in.tool_close) return true;
        } else {
          if (is_end || (c_->options().parallel_tool_calls && id == in.tool_open)) return true;
        }
      }
    }
    if (!normal) return false;
    const Machine::Mark mk = m_->mark();
    int32_t s = -1;
    const bool ok = step_token(id, &s);
    m_->release(mk);
    return ok;
  }
  switch (phase_) {
    case kHeader: return id == ids.message_model;
    case kKind: return id == ids.content_text || (id == ids.content_thinking && thinking_allowed());
    case kThink: return id == ids.end_message || (!v.special[static_cast<size_t>(id)] && !v.bytes[static_cast<size_t>(id)].empty());
    case kAfterBody:
      return id == ids.end_sampling || (id == ids.message_model && c_->is_tool_call() && c_->options().parallel_tool_calls);
    case kDone: return false;
    case kName:
    case kBody: break;
  }
  if (v.special[static_cast<size_t>(id)]) {
    const bool end = m_->can_end(top_);
    if (phase_ == kName)
      return (id == ids.content_thinking && body_.empty() && thinking_allowed()) || (id == ids.invoke_tool_json && end);
    if (!end) return false;
    if (chat) return id == ids.end_message;
    return std::find(c_->options().end_ids.begin(), c_->options().end_ids.end(), id) != c_->options().end_ids.end();
  }
  const Machine::Mark mk = m_->mark();
  int32_t s = -1;
  const bool ok = step_token(id, &s);
  m_->release(mk);
  return ok;
}

Status Matcher::advance(TokenId id) {
  if (!allowed(id))
    return Status(StatusCode::kInvalidArgument,
                  "constrain: token " + std::to_string(id) + " is not allowed by the constraint here");
  const ControlIds& ids = c_->options().ids;
  const detail::VocabIndex& v = v_->index();
  mask_valid_ = false;
  if (inline_framing()) {
    const InlineThinkIds& in = c_->options().inline_ids;
    if (phase_ == kThink) {
      if (id == in.think_close) {
        after_think_ = true;
        answer_start();
      }
      return Status::ok();
    }
    if ((phase_ == kHeader || phase_ == kBody) && id == in.think_open) {
      thought_ = true;
      phase_ = kThink;
      return Status::ok();
    }
    if ((phase_ == kHeader || (phase_ == kBody && !c_->is_tool_call() && body_.empty())) && lf_allowed() && is_lf(id, 2)) {
      lf_ += static_cast<int>(v.bytes[static_cast<size_t>(id)].size());
      return Status::ok();
    }
    if (phase_ == kHeader) {  // tool_open, or an end id after >=1 completed call + trailing LF
      if (calls_ > 0 && id != in.tool_open) {
        phase_ = kDone;
        return Status::ok();
      }
      after_think_ = false;
      start_name();
      return Status::ok();
    }
    if (phase_ == kAfterBody) {
      phase_ = v.special[static_cast<size_t>(id)] ? kDone : kHeader;
      return Status::ok();
    }
    if (phase_ == kName && split_inline_tool() && id == in.tool_args) {
      const auto& names = c_->tool_names();
      const size_t t = static_cast<size_t>(std::find(names.begin(), names.end(), body_) - names.begin());
      if (t >= names.size()) return Status(StatusCode::kInternal, "constrain: tool name '" + body_ + "' not found");
      start_body(c_->tool_seq_[t]);
      return Status::ok();
    }
    if (phase_ == kBody && v.special[static_cast<size_t>(id)]) {  // tool_close, tool_open (parallel), or an end id
      ++calls_;
      if (c_->is_tool_call() && in.tool_close < 0 && id == in.tool_open) {
        after_think_ = false;
        start_name();
      } else {
        phase_ = (c_->is_tool_call() && in.tool_close >= 0) ? kAfterBody : kDone;
      }
      return Status::ok();
    }
    int32_t s = -1;
    if (!step_token(id, &s)) return Status(StatusCode::kInternal, "constrain: allowed token rejected by the machine");
    commit(s);
    body_ += v.bytes[static_cast<size_t>(id)];
    if (phase_ == kName && !split_inline_tool()) {
      const auto& heads = c_->tool_heads_;
      const size_t t = static_cast<size_t>(std::find(heads.begin(), heads.end(), body_) - heads.begin());
      if (t < heads.size()) start_body(c_->tool_seq_[t]);
    }
    return Status::ok();
  }
  switch (phase_) {
    case kHeader:
      if (c_->is_tool_call()) start_name();
      else phase_ = kKind;
      return Status::ok();
    case kKind:
      if (id == ids.content_thinking) phase_ = kThink;
      else start_body(c_->json_seq_);
      return Status::ok();
    case kThink:
      if (id == ids.end_message) {
        thought_ = true;
        phase_ = kHeader;
      }
      return Status::ok();
    case kAfterBody:
      if (id == ids.end_sampling) phase_ = kDone;
      else start_name();
      return Status::ok();
    case kDone: return Status(StatusCode::kInvalidArgument, "constrain: advance after done");
    case kName:
    case kBody: break;
  }
  if (v.special[static_cast<size_t>(id)]) {
    if (phase_ == kName) {
      if (id == ids.content_thinking) {
        phase_ = kThink;
        return Status::ok();
      }
      const auto& names = c_->tool_names();
      const size_t t = static_cast<size_t>(std::find(names.begin(), names.end(), body_) - names.begin());
      if (t >= names.size()) return Status(StatusCode::kInternal, "constrain: tool name '" + body_ + "' not found");
      start_body(c_->tool_seq_[t]);
      return Status::ok();
    }
    ++calls_ ;
    phase_ = c_->options().framing == Options::Framing::kChat ? kAfterBody : kDone;
    return Status::ok();
  }
  int32_t s = -1;
  if (!step_token(id, &s)) return Status(StatusCode::kInternal, "constrain: allowed token rejected by the machine");
  commit(s);
  body_ += v.bytes[static_cast<size_t>(id)];
  return Status::ok();
}

}  // namespace constrain
}  // namespace ts
