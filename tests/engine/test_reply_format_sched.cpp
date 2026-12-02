// The scheduler reads ModelInfo::reply: which end-of-turn ids stop, and what is refused.
#include <memory>
#include <vector>

#include "core/test.h"
#include "engine/fake_runner.h"
#include "engine/reasoning_tracker.h"
#include "sched/scheduler.h"

using namespace ts;
using namespace ts::engine;
using ts::test_engine::FakeConfig;
using ts::test_engine::FakeLog;
using ts::test_engine::FakeRunner;

namespace {
constexpr TokenId kEnd1 = 151645, kEnd2 = 151643;

ReplyFormat inline_format(bool all) {
  ReplyFormat f;
  f.kind = ReplyFormat::Kind::kInlineThink;
  f.end_of_turn = {kEnd1, kEnd2};
  f.stop_on_all_ends = all;
  f.think_open = 151667;
  f.think_close = 151668;
  f.forced_close = {198, 151668, 271};
  return f;
}

std::unique_ptr<sched::Scheduler> make(const ReplyFormat& f) {
  FakeConfig c;
  c.mask_words = 6252;
  c.script = [](const std::vector<int32_t>& h) { return std::vector<int32_t>{h.size() < 13 ? 42 : kEnd2}; };
  sched::SchedulerOptions o;
  o.info.vocab_size = 151936;
  o.info.end_of_turn = kEnd1;
  o.info.reply = f;
  return std::make_unique<sched::Scheduler>(std::make_unique<FakeRunner>(c, std::make_shared<FakeLog>()), o);
}

Request request(bool chat) {
  Request r;
  r.prompt.assign(10, 5);
  r.sampling.temperature = 0.0f;
  r.sampling.max_tokens = 8;
  r.reasoning.chat = chat;
  return r;
}

Event last(sched::Scheduler& s, Request r) {
  auto h = s.submit(std::move(r));
  REQUIRE_OK(h.status());
  Event e;
  for (;;) {
    REQUIRE(h->events->pop(&e, 10000));
    if (e.terminal()) return e;
  }
}
}  // namespace

TEST(reply_format_sched_end_ids) {
  for (bool all : {false, true}) {
    auto s = make(inline_format(all));
    const Event chat = last(*s, request(true));
    CHECK(chat.finish_reason == FinishReason::kStop);
    CHECK_EQ(chat.stop_token, kEnd2);
    const Event text = last(*s, request(false));
    CHECK(text.finish_reason == (all ? FinishReason::kStop : FinishReason::kLength));
    Request eos = request(true);
    eos.sampling.ignore_eos = true;
    CHECK(last(*s, eos).finish_reason == FinishReason::kLength);
  }
}

TEST(reply_format_sched_inline_budget_and_off) {
  for (bool can_ban : {true, false}) {
    FakeConfig c;
    c.mask_words = 6252;
    c.can_ban = can_ban;
    c.ban_id = 151667;
    // Thinks for ever: <think> first, then 42; after a forced close it would like to think again.
    c.script = [](const std::vector<int32_t>& h) -> std::vector<int32_t> {
      if (h.back() == 5 || h.back() == 271) return {151667, 43};
      if (h.back() == 43) return {kEnd1};
      return {42};
    };
    sched::SchedulerOptions o;
    o.info.vocab_size = 151936;
    o.info.end_of_turn = kEnd1;
    o.info.reply = qwen3_reply_format();
    sched::Scheduler s(std::make_unique<FakeRunner>(c, std::make_shared<FakeLog>()), o);
    const auto run = [&](Request r, std::vector<TokenId>* ids) {
      r.sampling.max_tokens = 64;
      auto h = s.submit(std::move(r));
      REQUIRE_OK(h.status());
      Event e;
      for (;;) {
        REQUIRE(h->events->pop(&e, 10000));
        if (e.terminal()) return e;
        ids->push_back(e.token);
      }
    };
    std::vector<TokenId> ids;
    Request r = request(true);
    r.reasoning.budget_tokens = 4;
    Event e = run(r, &ids);
    CHECK(ids == (std::vector<TokenId>{151667, 42, 42, 42, 198, 151668, 271, 43, kEnd1}) ||
          ids == (std::vector<TokenId>{151667, 42, 42, 42, 198, 151668, 271, 43}));
    CHECK(e.finish_reason == FinishReason::kStop);
    CHECK_EQ(e.error.message(), std::string());
    CHECK_EQ(e.usage.reasoning_tokens, 4);
    CHECK(e.usage.reasoning_budget_hit);
    ids.clear();
    r = request(true);
    r.reasoning.mode = ReasoningSpec::Mode::kHardOff;
    r.reasoning.start = ReplyStart::kAnswer;
    e = run(r, &ids);
    REQUIRE(!ids.empty());
    CHECK_EQ(ids[0], 43);
    CHECK_EQ(e.usage.reasoning_tokens, 0);
  }
}

TEST(reply_format_sched_refuses_unmatched_ids) {
  ReplyFormat f = inline_format(true);
  f.forced_close.clear();
  auto s = make(f);
  Request r = request(true);
  r.reasoning.budget_tokens = 4;
  CHECK(s->submit(r).status().code() == StatusCode::kInvalidArgument);
}
