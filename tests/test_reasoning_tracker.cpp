// engine::ReasoningTracker:
// segment states, thinking-body counts, the forced close at B, the header guard sets and the masks.
#include <vector>

#include "core/test.h"
#include "engine/reasoning_tracker.h"

using namespace ts;
using namespace ts::engine;
using Step = ReasoningStep;
using St = ReasoningTracker::State;

namespace {

constexpr TokenId kMM = reply_ids::kMessageModel;      // 200001
constexpr TokenId kText = reply_ids::kContentText;     // 200004
constexpr TokenId kEos = reply_ids::kEndSampling;      // 200006
constexpr TokenId kThink = reply_ids::kContentThinking;  // 200008
constexpr TokenId kEnd = reply_ids::kEndMessage;       // 200010
constexpr TokenId kTool = reply_ids::kInvokeToolJson;  // 200049
constexpr TokenId kPad = reply_ids::kEndOfText;        // 199999
constexpr int kVocab = 200058;
constexpr size_t kWords = (kVocab + 31) / 32;

void feed(ReasoningTracker& t, const std::vector<TokenId>& ids) {
  for (TokenId id : ids) CHECK(t.advance(id));
}

bool bit(const std::vector<uint32_t>& m, TokenId id) { return (m[static_cast<size_t>(id) >> 5] >> (id & 31)) & 1u; }
int popcount(const std::vector<uint32_t>& m) {
  int n = 0;
  for (uint32_t w : m) n += __builtin_popcount(w);
  return n;
}
std::vector<uint32_t> mask_of(const Step& st) {
  std::vector<uint32_t> m(kWords, ~0u);
  ReasoningTracker::and_mask(st, m.data(), m.size(), kVocab);
  return m;
}

}  // namespace

TEST(tracker_counts_one_and_several_segments) {
  ReasoningTracker t;
  CHECK(!t.controls());
  feed(t, {kMM, kThink, 10, 11, 12, kEnd});
  CHECK_EQ(t.body_tokens(), 3);
  CHECK(t.state() == St::kBetween);
  feed(t, {kMM, kText, 20, 21, kEnd});
  CHECK_EQ(t.body_tokens(), 3);  // text is not counted
  feed(t, {kMM, kThink, 30, 31, kEnd, kMM, kText, 40, kEnd, kEos});
  CHECK_EQ(t.body_tokens(), 5);  // summed over segments, the closing 200010 not counted
  CHECK(t.state() == St::kDone);
  feed(t, {kMM, kThink, 1, 2, 3});
  CHECK_EQ(t.body_tokens(), 5);  // nothing after the end of turn
  CHECK(!t.wants_ban());
  CHECK(!t.budget_hit());
  CHECK_EQ(t.budget_left(), INT_MAX);
}

TEST(tracker_thinking_then_tool_and_bare_open) {
  ReasoningTracker t;
  feed(t, {kMM, kThink, 5, 6, kEnd, kMM, 300, 301, kTool, 7, 8, 9, kEnd, kEos});
  CHECK_EQ(t.body_tokens(), 2);
  // A bare 200008 from Between opens a thinking body (as the parser does).
  ReasoningTracker b;
  feed(b, {kThink, 1, 2, kEnd});
  CHECK_EQ(b.body_tokens(), 2);
  // Header name ids, then a content type: the names are not body tokens.
  ReasoningTracker h;
  feed(h, {kMM, 50, 51});
  CHECK(h.state() == St::kHeader);
  feed(h, {kThink, 52});
  CHECK_EQ(h.body_tokens(), 1);
  CHECK(h.last_was_body());
  CHECK(h.advance(kEnd));
  CHECK(!h.last_was_body());
}

TEST(tracker_end_of_turn_inside_a_body) {
  ReasoningTracker t;
  feed(t, {kMM, kThink, 1, 2, kEos});
  CHECK(t.state() == St::kDone);
  CHECK_EQ(t.body_tokens(), 2);
  ReasoningTracker p;
  feed(p, {kMM, kThink, 1, kPad, 2, 3});
  CHECK(p.state() == St::kDone);  // 199999 ends the turn too
  CHECK_EQ(p.body_tokens(), 1);
  // A control id inside a body is body text (malformed, but counted, as the parser keeps it).
  ReasoningTracker c;
  feed(c, {kMM, kThink, 1, 200000, 2, kEnd});
  CHECK_EQ(c.body_tokens(), 3);
}

TEST(tracker_forced_close_at_b) {
  for (int B : {1, 2, 7}) {
    ReasoningTracker t(false, B);
    CHECK(t.controls());
    feed(t, {kMM, kThink});
    for (int i = 0; i < B; ++i) {
      CHECK(t.next_step().kind == Step::Kind::kFree);
      CHECK_EQ(t.budget_left(), B - i);
      CHECK(!t.wants_ban());
      CHECK(t.advance(100 + i));
    }
    CHECK_EQ(t.body_tokens(), B);
    CHECK(t.budget_hit());
    CHECK(t.wants_ban());
    CHECK(t.needs_guard());
    CHECK_EQ(t.budget_left(), INT_MAX);
    Step s = t.next_step();
    CHECK(s.kind == Step::Kind::kForce);
    CHECK_EQ(s.force, kEnd);
    CHECK(!t.allows(500));
    CHECK(!t.allows(kEos));
    CHECK(t.advance(kEnd));
    s = t.next_step();
    CHECK(s.kind == Step::Kind::kForce);
    CHECK_EQ(s.force, kMM);
    CHECK(t.advance(kMM));
    // The header guard: no tools, so only <|content_text|>.
    s = t.next_step();
    CHECK(s.kind == Step::Kind::kGuard);
    CHECK(s.allow == std::vector<TokenId>({kText}));
    CHECK(!t.allows(kThink));
    CHECK(!t.allows(kEnd));
    CHECK(!t.allows(kEos));
    CHECK(!t.allows(300));
    CHECK(t.advance(kText));
    CHECK(t.next_step().kind == Step::Kind::kFree);
    CHECK(!t.needs_guard());
    // The ban holds for the rest of the request.
    feed(t, {1, 2, kEnd, kMM});
    CHECK(!t.allows(kThink));
    CHECK(t.allows(kText));
    CHECK_EQ(t.body_tokens(), B);
  }
}

TEST(tracker_budget_summed_over_segments_and_violation) {
  ReasoningTracker t(false, 3);
  feed(t, {kMM, kThink, 1, 2, kEnd, kMM, kText, 9, kEnd, kMM, kThink});
  CHECK_EQ(t.budget_left(), 1);
  CHECK(t.advance(3));
  CHECK(t.budget_hit());
  // A sample that ignores the force is reported (the FSM follows it anyway).
  CHECK(!t.advance(4));
}

TEST(tracker_hard_off_guard_sets) {
  // No tools: {200001}, then {200004}.
  ReasoningTracker t(true, 0);
  CHECK(t.wants_ban());
  CHECK(t.needs_guard());
  Step s = t.next_step();
  CHECK(s.kind == Step::Kind::kGuard);
  CHECK(s.allow == std::vector<TokenId>({kMM}));
  CHECK(!t.allows(kThink));
  CHECK(!t.allows(kText));
  CHECK(t.advance(kMM));
  s = t.next_step();
  CHECK(s.allow == std::vector<TokenId>({kText}));
  CHECK(!t.allows(kEnd));
  CHECK(!t.allows(kEos));
  CHECK(!t.allows(kThink));
  CHECK(!t.allows(200022));
  CHECK(t.advance(kText));
  CHECK(!t.needs_guard());
  CHECK(t.allows(kEnd));
  CHECK(!t.allows(kThink));
  // Later headers are not guarded.
  feed(t, {5, kEnd, kMM});
  CHECK(!t.needs_guard());
  CHECK(t.allows(kEnd));
  CHECK_EQ(t.body_tokens(), 0);

  // Tools: {200004} + the declared names, {200049} after a complete one. One name is a prefix of another.
  ReasoningTracker u(true, 0, {{300, 301}, {300, 301, 302}, {400}});
  CHECK(u.advance(kMM));
  CHECK(u.next_step().allow == std::vector<TokenId>({kText, 300, 400}));
  CHECK(!u.allows(kTool));
  CHECK(u.advance(300));
  CHECK(u.next_step().allow == std::vector<TokenId>({kText, 301}));  // text still opens: no trap
  CHECK(!u.allows(kTool));
  CHECK(!u.allows(kEnd));
  CHECK(!u.allows(kThink));
  CHECK(u.advance(301));
  CHECK(u.next_step().allow == std::vector<TokenId>({kText, kTool, 302}));
  CHECK(u.advance(302));
  CHECK(u.next_step().allow == std::vector<TokenId>({kText, kTool}));  // the header is bounded
  CHECK(u.needs_guard());
  CHECK(u.advance(kTool));
  CHECK(!u.needs_guard());
  // The same guard after a forced close.
  ReasoningTracker b(false, 1, {{400}});
  feed(b, {kMM, kThink, 1, kEnd, kMM});
  CHECK(b.next_step().allow == std::vector<TokenId>({kText, 400}));
  feed(b, {400, kTool});
  CHECK(!b.needs_guard());
}

TEST(tracker_max_safe_draft) {
  CHECK_EQ(ReasoningTracker().max_safe_draft(), INT_MAX);
  // From every state, a round of max_safe_draft + 1 tokens that thinks as early as it can never reaches B.
  const std::vector<std::vector<TokenId>> prefixes = {{}, {kMM}, {kMM, kThink, 1}, {kMM, kText, 5}, {kMM, kText, 5, kEnd}};
  for (int B : {2, 3, 4, 9})
    for (const auto& p : prefixes) {
      ReasoningTracker t(false, B);
      feed(t, p);
      const bool body = t.state() == St::kThinkBody;
      const bool other = t.state() == St::kOtherBody;
      CHECK_EQ(t.max_safe_draft(), other ? t.budget_left() : t.budget_left() - 2);
      std::vector<TokenId> round;
      if (other) round.push_back(kEnd);
      if (!body) round.push_back(kThink);  // a bare open is one token from Between
      for (int i = 0; i <= t.max_safe_draft(); ++i) (void)t.advance(static_cast<size_t>(i) < round.size() ? round[static_cast<size_t>(i)] : 7);
      CHECK(!t.budget_hit());
    }
}

TEST(tracker_masks) {
  // Force: one bit.
  Step f;
  f.kind = Step::Kind::kForce;
  f.force = kEnd;
  auto m = mask_of(f);
  CHECK_EQ(popcount(m), 1);
  CHECK(bit(m, kEnd));
  // Guard without names: one control id.
  Step g;
  g.kind = Step::Kind::kGuard;
  g.allow = {kText};
  m = mask_of(g);
  CHECK_EQ(popcount(m), 1);
  CHECK(bit(m, kText));
  // Guard with names, ids >= vocab dropped.
  g.allow = {kText, 5, 31, kVocab};
  m = mask_of(g);
  CHECK_EQ(popcount(m), 3);
  CHECK(bit(m, 5));
  CHECK(bit(m, 31));
  CHECK(!bit(m, kThink));
  // ANDed with an existing mask (a constraint): only the common ids stay.
  std::vector<uint32_t> c(kWords, 0u);
  c[kText >> 5] |= 1u << (kText & 31);
  c[0] |= (1u << 5) | (1u << 6);
  c[kThink >> 5] |= 1u << (kThink & 31);
  ReasoningTracker::and_mask(g, c.data(), c.size(), kVocab);
  CHECK_EQ(popcount(c), 2);
  CHECK(bit(c, kText));
  CHECK(bit(c, 5));
  // Free: the mask is left as it is.
  std::vector<uint32_t> any(kWords, 7u);
  ReasoningTracker::and_mask(Step(), any.data(), any.size(), kVocab);
  CHECK_EQ(any[100], 7u);
}

TEST(tracker_framing_check) {
  ModelInfo info;
  info.vocab_size = kVocab;
  CHECK(!framing_matches(info));
  info.message_model = kMM;
  info.content_text = kText;
  info.content_thinking = kThink;
  info.end_message = kEnd;
  CHECK(framing_matches(info));
  info.content_thinking = 200009;
  CHECK(!framing_matches(info));
  ReasoningSpec s;
  s.mode = ReasoningSpec::Mode::kHardOff;
  CHECK(ReasoningTracker::for_spec(s).wants_ban());
  s.mode = ReasoningSpec::Mode::kOff;  // the hint: no ban, no guard
  CHECK(!ReasoningTracker::for_spec(s).controls());
  s.budget_tokens = 4;
  CHECK_EQ(ReasoningTracker::for_spec(s).budget_left(), 4);
}

TEST(constraint_key_keeps_thinking_and_hard_off_apart) {
  for (ConstraintSpec::Kind kind :
       {ConstraintSpec::Kind::kJsonObject, ConstraintSpec::Kind::kJsonSchema, ConstraintSpec::Kind::kToolCall}) {
    ConstraintSpec a;
    a.kind = kind;
    a.json_schema = "{}";
    a.tools.push_back({"f", "{}"});
    ConstraintSpec b = a;
    CHECK_EQ(constraint_key(a), constraint_key(b));
    b.allow_thinking = false;
    CHECK_NE(constraint_key(a), constraint_key(b));
  }
}

TEST(tracker_budget_close_prefix_inline_and_fallback) {
  ReplyFormat fmt = ts::engine::nemochonk_reply_format();
  fmt.budget_close_prefix = {501, 502, 503};

  // Budget large enough (> 3 + 0 + 8 = 11): forces prefix tokens then think_close, fitting exact budget.
  ReasoningTracker t(false, 16, {}, fmt, ts::engine::ReplyStart::kThinking);
  CHECK_EQ(t.budget_left(), 13);
  for (int i = 0; i < 13; ++i) {
    CHECK(t.next_step().kind == Step::Kind::kFree);
    CHECK(t.advance(100 + i));
  }
  CHECK(t.budget_hit());
  for (TokenId want : std::vector<TokenId>{501, 502, 503, fmt.think_close}) {
    Step st = t.next_step();
    CHECK(st.kind == Step::Kind::kForce);
    CHECK_EQ(st.force, want);
    CHECK(t.advance(want));
  }
  CHECK_EQ(t.body_tokens(), 16);
  CHECK(t.state() == St::kOtherBody);
  CHECK(t.next_step().kind == Step::Kind::kFree);

  // Tiny budget (<= prefix + 8): falls back to bare forced_close without prefix.
  ReasoningTracker small(false, 6, {}, fmt, ts::engine::ReplyStart::kThinking);
  CHECK_EQ(small.budget_left(), 6);
  for (int i = 0; i < 6; ++i) CHECK(small.advance(200 + i));
  CHECK(small.budget_hit());
  CHECK(small.next_step().kind == Step::Kind::kForce);
  CHECK_EQ(small.next_step().force, fmt.think_close);

  // Hard off ignores budget_close_prefix and closes immediately with bare think_close.
  ReasoningTracker off(true, 0, {}, fmt, ts::engine::ReplyStart::kThinking);
  CHECK(off.next_step().kind == Step::Kind::kForce);
  CHECK_EQ(off.next_step().force, fmt.think_close);
}

TEST(tracker_budget_close_prefix_segments) {
  ReplyFormat fmt = ts::engine::inkling_reply_format();
  fmt.budget_close_prefix = {601, 602};

  ReasoningTracker t(false, 16, {}, fmt);
  feed(t, {kMM, kThink});
  CHECK_EQ(t.budget_left(), 14);
  for (int i = 0; i < 14; ++i) {
    CHECK(t.next_step().kind == Step::Kind::kFree);
    CHECK(t.advance(10 + i));
  }
  CHECK(t.budget_hit());
  for (TokenId want : std::vector<TokenId>{601, 602, kEnd, kMM}) {
    Step st = t.next_step();
    CHECK(st.kind == Step::Kind::kForce);
    CHECK_EQ(st.force, want);
    CHECK(t.advance(want));
  }
  CHECK_EQ(t.body_tokens(), 16);
  CHECK(t.state() == St::kHeader);
  CHECK(t.next_step().kind == Step::Kind::kGuard);
}
