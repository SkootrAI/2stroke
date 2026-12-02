// engine::ReplyFormat: the default is Inkling's, the tracker follows the ids of its format, and the Qwen framing
// can be written as a value.
#include <vector>

#include "core/test.h"
#include "engine/reasoning_tracker.h"

using namespace ts;
using namespace ts::engine;
using St = ReasoningTracker::State;

TEST(reply_format_default_is_inkling) {
  const ReplyFormat f = ModelInfo().reply;
  CHECK(f.kind == ReplyFormat::Kind::kSegments);
  CHECK(!f.stop_on_all_ends);
  CHECK(f.end_of_turn == (std::vector<TokenId>{200006, 199999}));
  CHECK(f.forced_close == (std::vector<TokenId>{200010, 200001}));
  CHECK_EQ(f.framing_tokens, 5);
  CHECK_EQ(f.max_id(), 200057);
  for (TokenId id = 199990; id < 200070; ++id) {
    CHECK_EQ(f.is_control(id), ReasoningTracker::is_control(id));
    CHECK_EQ(f.is_content_type(id), ReasoningTracker::is_content_type(id));
    CHECK_EQ(f.is_end_of_turn(id), ReasoningTracker::is_end_of_turn(id));
  }
  for (TokenId id : {-1, 0, 5, 151667}) CHECK(!f.is_control(id) && !f.is_content_type(id) && !f.is_end_of_turn(id));
}

TEST(reply_format_tracker_uses_its_ids) {
  ReplyFormat f;  // a segment grammar with other ids and a longer close
  f.end_of_turn = {106, 107};
  f.think_open = 103;
  f.think_close = 104;
  f.forced_close = {50, 104, 101};
  f.first_control = 100;
  f.control_end = 110;
  f.message_model = 101;
  f.content_text = 102;
  f.invoke_tool_json = 105;
  f.content_types = {102, 103, 105};
  ReasoningTracker t(false, 2, {{7, 8}}, f);
  for (TokenId id : {101, 103, 1, 2}) CHECK(t.advance(id));
  CHECK(t.budget_hit());
  for (TokenId id : f.forced_close) {
    CHECK(t.next_step().kind == ReasoningStep::Kind::kForce);
    CHECK_EQ(t.next_step().force, id);
    CHECK(t.advance(id));
  }
  CHECK(t.state() == St::kHeader);
  CHECK(t.next_step().allow == (std::vector<TokenId>{102, 7}));
  CHECK(!t.allows(103));
  CHECK(t.advance(7));
  CHECK(t.advance(8));
  CHECK(t.next_step().allow == (std::vector<TokenId>{102, 105}));
  CHECK(t.advance(105));
  CHECK(t.advance(107));
  CHECK(t.state() == St::kDone);
}

namespace {
constexpr TokenId kOpen = 151667, kClose = 151668, kTool = 151657, kToolEnd = 151658, kEnd = 151645, kLf = 198, kLf2 = 271;

ReasoningTracker inline_tracker(bool off, int budget, ReplyStart start = ReplyStart::kFormat) {
  ReasoningSpec s;
  s.mode = off ? ReasoningSpec::Mode::kHardOff : ReasoningSpec::Mode::kOn;
  s.budget_tokens = budget;
  s.start = start;
  return ReasoningTracker::for_spec(s, qwen3_reply_format());
}
}  // namespace

TEST(reply_format_inline_think_matches) {
  const ReplyFormat f = qwen3_reply_format();
  CHECK_EQ(f.max_id(), 151668);
  CHECK(f.is_end_of_turn(151645) && f.is_end_of_turn(151643) && !f.is_end_of_turn(200006));
  ModelInfo info;
  info.vocab_size = 151936;
  info.reply = f;
  CHECK(framing_matches(info));
  info.vocab_size = 151668;
  CHECK(!framing_matches(info));
  info.vocab_size = 151936;
  info.reply.forced_close = {198};
  CHECK(!framing_matches(info));
}

TEST(inline_tracker_counts) {
  ReasoningTracker t = inline_tracker(false, 0);
  CHECK(!t.controls());
  for (TokenId id : {kOpen, 1, 2, kTool, 3}) CHECK(t.advance(id));  // a tool id inside thinking is thinking
  CHECK(t.state() == St::kThinkBody);
  CHECK_EQ(t.body_tokens(), 4);
  CHECK(t.advance(kClose));
  CHECK(!t.last_was_body());
  for (TokenId id : {kLf2, 5, kOpen, 6, kClose}) CHECK(t.advance(id));  // later marks are text
  CHECK_EQ(t.body_tokens(), 4);
  CHECK(t.advance(kEnd));
  CHECK(t.state() == St::kDone);
  CHECK(t.advance(kOpen));
  CHECK_EQ(t.body_tokens(), 4);
  // The first block may come after text, but not inside a call.
  t = inline_tracker(false, 0);
  for (TokenId id : {kLf, kTool, kOpen, 7, kToolEnd, kOpen, 8, kClose}) CHECK(t.advance(id));
  CHECK_EQ(t.body_tokens(), 1);
  // The prompt decides the start.
  t = inline_tracker(false, 0, ReplyStart::kThinking);
  for (TokenId id : {1, 2, kClose, 3}) CHECK(t.advance(id));
  CHECK_EQ(t.body_tokens(), 2);
  t = inline_tracker(false, 0, ReplyStart::kAnswer);
  for (TokenId id : {1, kOpen, 3, kClose}) CHECK(t.advance(id));
  CHECK_EQ(t.body_tokens(), 0);
}

TEST(inline_tracker_hard_off_is_the_ban) {
  for (ReplyStart start : {ReplyStart::kAnswer, ReplyStart::kFormat}) {
    ReasoningTracker t = inline_tracker(true, 0, start);
    CHECK(t.controls() && t.wants_ban() && !t.needs_guard());
    CHECK(t.next_step().kind == ReasoningStep::Kind::kFree);
    CHECK(!t.allows(kOpen));
    for (TokenId id : {1, kTool, 2, kToolEnd, kEnd}) CHECK(t.advance(id));
    CHECK(!inline_tracker(true, 0, start).advance(kOpen));
  }
  ReasoningTracker t = inline_tracker(true, 0, ReplyStart::kThinking);  // opened by the prompt: closed at once
  for (TokenId id : {kLf, kClose, kLf2}) {
    CHECK_EQ(t.next_step().force, id);
    CHECK(t.advance(id));
  }
  CHECK(t.next_step().kind == ReasoningStep::Kind::kFree);
}

TEST(inline_tracker_budget) {
  for (int budget = 1; budget <= 6; ++budget) {
    for (ReplyStart start : {ReplyStart::kFormat, ReplyStart::kThinking}) {
      ReasoningTracker t = inline_tracker(false, budget, start);
      CHECK_EQ(t.wants_ban(), budget == 1 && start == ReplyStart::kThinking);
      if (start == ReplyStart::kFormat) CHECK(t.advance(kOpen));
      int free = 0;
      while (t.next_step().kind == ReasoningStep::Kind::kFree) {
        CHECK(!t.budget_hit());
        CHECK(t.advance(100 + free));
        ++free;
        REQUIRE(free < 20);
      }
      CHECK_EQ(free, budget - 1);
      CHECK(t.budget_hit() && t.wants_ban() && t.needs_guard());
      for (TokenId id : {kLf, kClose, kLf2}) {
        CHECK(t.next_step().kind == ReasoningStep::Kind::kForce);
        CHECK_EQ(t.next_step().force, id);
        CHECK(!t.allows(id + 1));
        CHECK(t.advance(id));
      }
      CHECK_EQ(t.body_tokens(), budget);
      CHECK(t.state() == St::kOtherBody);
      CHECK(t.next_step().kind == ReasoningStep::Kind::kFree);
      CHECK(!t.allows(kOpen));
    }
  }
  // Thinking that ends by itself, or never starts: no second block.
  ReasoningTracker t = inline_tracker(false, 10);
  for (TokenId id : {kOpen, 1, kClose}) CHECK(t.advance(id));
  CHECK(!t.budget_hit() && t.wants_ban());
  t = inline_tracker(false, 10);
  CHECK(t.advance(5));
  CHECK(!t.allows(kOpen));
  // A draft never reaches the budget.
  t = inline_tracker(false, 10);
  CHECK(t.advance(kOpen));
  CHECK(t.max_safe_draft() + 1 < 9);
}

TEST(reply_format_empty_ids_do_not_match) {
  ModelInfo info;
  info.vocab_size = 1000;
  info.reply = ReplyFormat();
  CHECK(!framing_matches(info));
}
