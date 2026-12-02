// Reasoning controls in sched::Scheduler on the
// fake runner, whose script plays a chat model with ranked choices: hard off (ban, first-header guard), budgets
// (forced close, mask lifecycle, ban), speculation around them, constraints, rotation, <|endoftext|>, the mask
// fallback and the submit() checks.
#include <algorithm>
#include <atomic>
#include <memory>
#include <string>
#include <vector>

#include "core/test.h"
#include "core/timer.h"
#include "engine/fake_runner.h"
#include "engine/reasoning_tracker.h"
#include "sched/scheduler.h"

using namespace ts;
using namespace ts::engine;
using ts::test_engine::FakeConfig;
using ts::test_engine::FakeLog;
using ts::test_engine::FakeRunner;

namespace {

constexpr TokenId kPad = 199999, kMM = 200001, kText = 200004, kEot = 200006, kThink = 200008, kEnd = 200010;
constexpr int kFakeMaskWords = 6252;

// The scripted model. A reply is the ids after the first kGenPrompt id. It opens a thinking segment at every
// header it can (n_think of them, think_len ids each), then text segments of text_len ids, then ends. In the
// first header and after a thinking segment its second choices are <|end_message|> and the end of turn, so
// only an allow-list guard gives it an answer once thinking is banned.
struct Model {
  int n_think = 100;
  int think_len = 1000;
  int n_text = 1;
  int text_len = 6;
  int pad_after = -1;  // >= 0: <|endoftext|> after this many ids of a thinking body
};
constexpr TokenId kGenPrompt = 99;  // the last prompt id; make_request's other ids are >= 100

std::vector<int32_t> play(const Model& m, const std::vector<int32_t>& hist) {
  size_t start = hist.size();
  while (start > 0 && hist[start - 1] != kGenPrompt) --start;
  enum { kBetween, kHeader, kThinking, kAnswer } at = kBetween;
  int thinks = 0, texts = 0, n = 0;
  for (size_t i = start; i < hist.size(); ++i) {
    const int32_t id = hist[i];
    if (id == kMM && at == kBetween) at = kHeader;
    else if (id == kThink) at = kThinking, ++thinks, n = 0;
    else if (id == kText) at = kAnswer, ++texts, n = 0;
    else if (id == kEnd) at = kBetween;
    else ++n;
  }
  switch (at) {
    case kBetween:
      if (texts >= m.n_text) return {kEot};
      return {kMM};
    case kHeader:
      if (thinks < m.n_think && texts > 0) return {kThink, kText};  // a later header: no trap
      if (thinks < m.n_think) return {kThink, kEnd, kEot, kText};
      return {kText};
    case kThinking:
      if (m.pad_after >= 0 && n >= m.pad_after) return {kPad};
      if (n >= m.think_len) return {kEnd};
      return {};  // the hash id
    case kAnswer:
      if (n >= m.text_len) return {kEnd};
      return {};
  }
  return {};
}

FakeConfig config(const Model& m) {
  FakeConfig c;
  c.mask_words = kFakeMaskWords;
  c.script = [m](const std::vector<int32_t>& h) { return play(m, h); };
  return c;
}

struct Rig {
  std::shared_ptr<FakeLog> log = std::make_shared<FakeLog>();
  std::unique_ptr<sched::Scheduler> engine;
  explicit Rig(FakeConfig c, sched::SchedulerOptions o = sched::SchedulerOptions(), bool framing = true) {
    o.info.id = "fake";
    o.info.vocab_size = 200058;
    o.info.end_of_turn = kEot;
    if (framing) {
      o.info.message_model = kMM;
      o.info.content_text = kText;
      o.info.content_thinking = kThink;
      o.info.end_message = kEnd;
    }
    o.info.max_context = c.max_context;
    engine = std::make_unique<sched::Scheduler>(std::make_unique<FakeRunner>(c, log), o);
  }
};

Request make_request(int prompt_len, int max_tokens, int salt = 0) {
  Request r;
  for (int i = 0; i + 1 < prompt_len; ++i) r.prompt.push_back(100 + (i * 7 + salt * 13) % 800);
  r.prompt.push_back(kGenPrompt);
  r.sampling.temperature = 0.0f;
  r.sampling.max_tokens = max_tokens;
  r.reasoning.chat = true;
  return r;
}
Request hard_off(Request r) {
  r.reasoning.mode = ReasoningSpec::Mode::kHardOff;
  return r;
}
Request budget(Request r, int b) {
  r.reasoning.budget_tokens = b;
  return r;
}

struct Outcome {
  std::vector<TokenId> tokens;
  Event end;
  bool ok = false;  // a terminal event came
};
Outcome wait(const Result<RequestHandle>& h) {
  Outcome o;
  REQUIRE_OK(h.status());
  Timer t;
  Event e;
  while (t.elapsed_ms() < 10000) {
    if (!h->events->pop(&e, 50)) continue;
    if (e.type == Event::Type::kToken) {
      o.tokens.push_back(e.token);
      continue;
    }
    o.end = e;
    o.ok = true;
    break;
  }
  CHECK(o.ok);
  return o;
}
Outcome run(Rig& rig, Request r) { return wait(rig.engine->submit(std::move(r))); }

std::vector<std::string> grep(Rig& rig, const std::string& prefix) {
  std::vector<std::string> out;
  for (const std::string& op : rig.log->snapshot())
    if (op.compare(0, prefix.size(), prefix) == 0) out.push_back(op);
  return out;
}
int index_of(const std::vector<std::string>& ops, const std::string& prefix, int from = 0) {
  for (size_t i = static_cast<size_t>(from); i < ops.size(); ++i)
    if (ops[i].compare(0, prefix.size(), prefix) == 0) return static_cast<int>(i);
  return -1;
}
int count(const std::vector<TokenId>& v, TokenId id) { return static_cast<int>(std::count(v.begin(), v.end(), id)); }
std::vector<TokenId> head(const std::vector<TokenId>& v, size_t n) {
  return std::vector<TokenId>(v.begin(), v.begin() + static_cast<long>(std::min(n, v.size())));
}

}  // namespace

// ---- nothing changes without the controls ------------------------------------------------------------------

TEST(reasoning_default_and_hint_are_inert) {
  Model m;
  m.n_think = 1;
  m.think_len = 4;
  std::vector<std::string> ops[3];
  std::vector<TokenId> tokens[3];
  for (int i = 0; i < 3; ++i) {
    Rig rig(config(m));
    Request r = make_request(20, 200);
    if (i == 1) r.reasoning.mode = ReasoningSpec::Mode::kOff;  // a soft off
    if (i == 2) r.reasoning = ReasoningSpec();                 // not a chat request
    Outcome o = run(rig, r);
    tokens[i] = o.tokens;
    CHECK(o.end.finish_reason == FinishReason::kStop);
    CHECK_EQ(o.end.usage.reasoning_tokens, i == 2 ? 0 : 4);  // counted for chat only
    CHECK(!o.end.usage.reasoning_budget_hit);
    rig.engine->shutdown();
    ops[i] = rig.log->snapshot();
    CHECK(grep(rig, "mask").empty());
    CHECK(grep(rig, "ban").empty());
    CHECK_EQ(rig.log->errors, 0);
  }
  CHECK(tokens[0] == tokens[1]);
  CHECK(tokens[0] == tokens[2]);
  CHECK(ops[0] == ops[1]);
  CHECK(ops[0] == ops[2]);
  // Such requests need neither framing ids nor masks.
  Rig bare(FakeConfig(), sched::SchedulerOptions(), false);
  Request r = make_request(20, 5);
  CHECK(bare.engine->submit(r).is_ok());
  r.reasoning.mode = ReasoningSpec::Mode::kOff;
  CHECK(bare.engine->submit(r).is_ok());
}

TEST(reasoning_submit_rejections) {
  Model m;
  Rig noframing(config(m), sched::SchedulerOptions(), false);
  CHECK(noframing.engine->submit(hard_off(make_request(20, 50))).status().code() == StatusCode::kInvalidArgument);
  CHECK(noframing.engine->submit(budget(make_request(20, 50), 5)).status().code() == StatusCode::kInvalidArgument);
  FakeConfig c = config(m);
  c.mask_words = 0;
  Rig nomask(c);
  CHECK(nomask.engine->submit(hard_off(make_request(20, 50))).status().code() == StatusCode::kInvalidArgument);
  CHECK(nomask.engine->submit(budget(make_request(20, 50), 5)).status().code() == StatusCode::kInvalidArgument);
  CHECK(nomask.engine->submit(budget(make_request(20, 50), -1)).status().code() == StatusCode::kInvalidArgument);
  // An id mismatch.
  sched::SchedulerOptions o;
  o.info.message_model = kMM;
  o.info.content_text = kText;
  o.info.content_thinking = 200009;
  o.info.end_message = kEnd;
  Rig mismatch(config(m), o, false);
  CHECK(mismatch.engine->submit(hard_off(make_request(20, 50))).status().code() == StatusCode::kInvalidArgument);
}

// ---- hard off ------------------------------------------------------------------------------------------------

TEST(reasoning_hard_off_guard_then_free) {
  Model m;
  Rig rig(config(m));
  Outcome o = run(rig, hard_off(make_request(20, 200)));
  REQUIRE(o.tokens.size() == 9u);
  CHECK(head(o.tokens, 2) == std::vector<TokenId>({kMM, kText}));
  CHECK_EQ(o.tokens.back(), kEnd);
  CHECK_EQ(count(o.tokens, kThink), 0);
  CHECK(o.end.finish_reason == FinishReason::kStop);
  CHECK_EQ(o.end.stop_token, kEot);
  CHECK_EQ(o.end.usage.reasoning_tokens, 0);
  const auto ops = rig.log->snapshot();
  // The ban comes before the prefill that samples; the guard is two one-id masks, then the mask comes off.
  CHECK(index_of(ops, "ban 0 1") >= 0);
  CHECK_LT(index_of(ops, "ban 0 1"), index_of(ops, "pf 0 20 1"));
  CHECK(grep(rig, "mask ") == std::vector<std::string>({"mask 1 1", "mask 1 1", "mask 1 -"}));
  CHECK_EQ(rig.log->errors, 0);
  // Without the guard the model's next choice in the header is <|end_message|>: the script really is a trap.
  CHECK(play(m, {kGenPrompt, kMM}) == std::vector<int32_t>({kThink, kEnd, kEot, kText}));
  // With tools, the header also allows the declared names (here two, with one first id each).
  Rig tools(config(m));
  Request t = hard_off(make_request(20, 200));
  t.reasoning.tool_names = {{300, 301}, {400}};
  Outcome to = run(tools, t);
  CHECK(head(to.tokens, 2) == std::vector<TokenId>({kMM, kText}));
  CHECK(grep(tools, "mask ") == std::vector<std::string>({"mask 1 1", "mask 1 3", "mask 1 -"}));
}

TEST(reasoning_hard_off_again_after_prefix_reuse) {
  Model m;
  sched::SchedulerOptions o;
  o.single_tenant = true;
  Rig rig(config(m), o);
  Request a = hard_off(make_request(100, 200));
  Outcome first = run(rig, a);
  Request b = hard_off(make_request(1, 200));
  b.prompt = a.prompt;
  b.prompt.insert(b.prompt.end(), first.tokens.begin(), first.tokens.end());
  b.prompt.push_back(kEot);
  b.prompt.insert(b.prompt.end(), {300, 301, kGenPrompt});
  Outcome second = run(rig, b);
  CHECK_EQ(second.end.usage.cached_prompt_tokens, static_cast<int>(a.prompt.size() + first.tokens.size()));
  CHECK_EQ(count(second.tokens, kThink), 0);
  CHECK(head(second.tokens, 2) == std::vector<TokenId>({kMM, kText}));
  CHECK_EQ(grep(rig, "ban 0 1").size(), 2u);  // on again for the reused sequence
  // A later plain request on the same sequence is neither banned nor masked.
  Request c = make_request(1, 60);
  c.prompt = b.prompt;
  c.prompt.insert(c.prompt.end(), second.tokens.begin(), second.tokens.end());
  c.prompt.push_back(kEot);
  c.prompt.insert(c.prompt.end(), {302, kGenPrompt});
  Outcome third = run(rig, c);
  CHECK_GT(third.end.usage.cached_prompt_tokens, 0);
  CHECK(head(third.tokens, 2) == std::vector<TokenId>({kMM, kThink}));
  CHECK_EQ(third.end.usage.reasoning_tokens, 58);
  CHECK_EQ(grep(rig, "ban 0 1").size(), 2u);
  CHECK_EQ(rig.log->errors, 0);
}

TEST(reasoning_hard_off_speculates_after_the_guard) {
  Model m;
  m.n_text = 3;  // the later headers draft (and would sample) 200008
  m.text_len = 8;
  Rig plain(config(m));
  Outcome want = run(plain, hard_off(make_request(20, 300)));
  FakeConfig c = config(m);
  c.max_draft = 8;
  c.draft_miss = 0;
  sched::SchedulerOptions o;
  o.spec_tokens = 4;
  Rig rig(c, o);
  Outcome got = run(rig, hard_off(make_request(20, 300)));
  CHECK(got.tokens == want.tokens);
  CHECK_EQ(count(got.tokens, kText), 3);
  CHECK_EQ(count(got.tokens, kThink), 0);
  CHECK_GT(got.end.usage.spec_rounds, 0);
  const auto ops = rig.log->snapshot();
  // No round while the guard runs or while the row still carries its mask: a plain, unmasked step comes first.
  const int off = index_of(ops, "mask 1 -");
  const int spec = index_of(ops, "spec ");
  REQUIRE(off >= 0 && spec >= 0);
  CHECK_LT(off, spec);
  CHECK_EQ(ops[static_cast<size_t>(off) + 1], std::string("dec 1"));
  CHECK_EQ(rig.log->errors, 0);  // the fake's verify rejects a masked row, as the real one does
  CHECK_GT(rig.engine->stats().spec_rounds_skipped_reasoning, 0u);
}

// ---- budgets ---------------------------------------------------------------------------------------------------

TEST(reasoning_budget_forced_close) {
  Model m;  // would think for 1000 ids
  Rig free_rig(config(m));
  const Outcome unbounded = run(free_rig, make_request(20, 60));
  for (int B : {1, 2, 5, 33}) {
    Rig rig(config(m));  // the budget row is alone in the batch
    Outcome o = run(rig, budget(make_request(20, 200), B));
    const size_t b = static_cast<size_t>(B);
    REQUIRE(o.tokens.size() == 2 + b + 3 + 6 + 1);
    // Thinking is the model's own until B, then 200010, 200001 and <|content_text|>, then a full answer.
    CHECK(head(o.tokens, 2 + b) == head(unbounded.tokens, 2 + b));
    CHECK_EQ(o.tokens[2 + b], kEnd);
    CHECK_EQ(o.tokens[3 + b], kMM);
    CHECK_EQ(o.tokens[4 + b], kText);
    CHECK_EQ(o.tokens.back(), kEnd);  // the stale mask is gone: the row ends by itself
    CHECK(o.end.finish_reason == FinishReason::kStop);
    CHECK_EQ(o.end.stop_token, kEot);
    CHECK_EQ(o.end.usage.reasoning_tokens, B);
    CHECK(o.end.usage.reasoning_budget_hit);
    CHECK_EQ(o.end.usage.completion_tokens, static_cast<int>(o.tokens.size()));
    // Three one-id masks (200010, 200001, the guard), then the mask comes off; one ban.
    CHECK(grep(rig, "mask ") == std::vector<std::string>({"mask 1 1", "mask 1 1", "mask 1 1", "mask 1 -"}));
    CHECK(grep(rig, "ban ") == std::vector<std::string>({"ban 0 1"}));
    CHECK_EQ(rig.log->errors, 0);
    const EngineStats s = rig.engine->stats();
    CHECK_EQ(s.reasoning_forced_closes, 1u);
    CHECK_EQ(s.reasoning_tokens, static_cast<uint64_t>(B));
  }
}

TEST(reasoning_budget_not_reached_and_summed) {
  Model m;
  m.n_think = 2;
  m.think_len = 4;
  Rig rig(config(m));
  Outcome o = run(rig, budget(make_request(20, 200), 50));
  CHECK_EQ(o.end.usage.reasoning_tokens, 8);
  CHECK(!o.end.usage.reasoning_budget_hit);
  CHECK(grep(rig, "mask ").empty());
  CHECK(grep(rig, "ban ").empty());
  // Two segments of 4, B = 6: the second one is cut after 2 ids, and no third one opens.
  m.n_think = 100;
  Rig cut(config(m));
  Outcome c = run(cut, budget(make_request(20, 200), 6));
  CHECK_EQ(c.end.usage.reasoning_tokens, 6);
  CHECK_EQ(count(c.tokens, kThink), 2);
  CHECK_EQ(count(c.tokens, kText), 1);
  CHECK(c.end.finish_reason == FinishReason::kStop);
}

TEST(reasoning_budget_limits_inside_the_close) {
  // max_tokens runs out during the close: kLength, as any other reply.
  Model m;
  Rig rig(config(m));
  for (int extra = 0; extra < 3; ++extra) {
    Outcome o = run(rig, budget(make_request(20, 2 + 5 + extra), 5));
    CHECK(o.end.finish_reason == FinishReason::kLength);
    CHECK_EQ(o.tokens.size(), static_cast<size_t>(7 + extra));
    CHECK(o.end.usage.reasoning_budget_hit);
  }
}

TEST(reasoning_budget_forced_ids_are_in_the_idle_history) {
  Model m;
  sched::SchedulerOptions o;
  o.single_tenant = true;
  Rig rig(config(m), o);
  Request a = budget(make_request(100, 200), 5);
  Outcome first = run(rig, a);
  Request b = make_request(1, 40);
  b.prompt = a.prompt;
  b.prompt.insert(b.prompt.end(), first.tokens.begin(), first.tokens.end());
  b.prompt.push_back(kEot);
  b.prompt.insert(b.prompt.end(), {300, 301, kGenPrompt});
  Outcome second = run(rig, b);
  CHECK_EQ(second.end.usage.cached_prompt_tokens, static_cast<int>(a.prompt.size() + first.tokens.size()));
  CHECK(head(second.tokens, 2) == std::vector<TokenId>({kMM, kThink}));  // the ban did not stick
  // The same continuation on a fresh engine: the KV held exactly those ids.
  Rig fresh(config(m));
  CHECK(run(fresh, b).tokens == second.tokens);
  CHECK_EQ(rig.log->errors, 0);
}

TEST(reasoning_budget_rows_next_to_others) {
  // A budget row, a plain row and a hard-off row in one batch, and rotation with one row per step: every
  // request gets what it gets alone.
  Model m;
  m.think_len = 12;
  m.n_think = 1;
  auto reqs = [] {
    return std::vector<Request>{budget(make_request(20, 200, 1), 5), make_request(25, 200, 2), hard_off(make_request(30, 200, 3)),
                                budget(make_request(22, 200, 4), 1)};
  };
  std::vector<std::vector<TokenId>> solo;
  for (Request& r : reqs()) {
    Rig rig(config(m));
    solo.push_back(run(rig, r).tokens);
  }
  for (int max_batch : {16, 1, 2}) {
    FakeConfig c = config(m);
    c.max_batch = max_batch;
    Rig rig(c);
    std::vector<Result<RequestHandle>> hs;
    for (Request& r : reqs()) hs.push_back(rig.engine->submit(r));
    for (size_t i = 0; i < hs.size(); ++i) CHECK(wait(hs[i]).tokens == solo[i]);
    CHECK_EQ(rig.log->errors, 0);
  }
}

TEST(reasoning_budget_speculation_never_crosses_b) {
  for (int n_think : {1, 3}) {
    Model m;
    m.n_think = n_think;
    m.think_len = n_think == 1 ? 100 : 9;  // several short segments: the count sums over them
    m.text_len = 20;
    for (int B : {1, 2, 3, 5, 6, 7, 11, 14, 19, 24, 60}) {
      Rig plain(config(m));
      Outcome want = run(plain, budget(make_request(20, 300), B));
      for (int k : {1, 2, 4, 8}) {
        for (int miss : {0, 3}) {
          FakeConfig c = config(m);
          c.max_draft = 8;
          c.draft_miss = miss;
          sched::SchedulerOptions o;
          o.spec_tokens = k;
          Rig rig(c, o);
          Outcome got = run(rig, budget(make_request(20, 300), B));
          CHECK(got.tokens == want.tokens);
          CHECK_LE(got.end.usage.reasoning_tokens, B);
          CHECK_EQ(got.end.usage.reasoning_tokens, want.end.usage.reasoning_tokens);
          CHECK_EQ(rig.log->errors, 0);
          CHECK_GT(got.end.usage.spec_rounds, 0);  // the answer speculates
          // A row with B <= k + 1 never speculates before its close, in any tracker state.
          const auto ops = rig.log->snapshot();
          if (B <= k + 1) {
            REQUIRE(index_of(ops, "mask 1 -") >= 0);
            CHECK_LT(index_of(ops, "mask 1 -"), index_of(ops, "spec "));
          }
        }
      }
    }
  }
}

TEST(reasoning_budget_row_declines_for_the_whole_batch) {
  // Rounds are all or nothing: while one row is near its budget, the other decodes plainly too.
  Model m;
  m.think_len = 60;
  m.n_think = 1;
  FakeConfig c = config(m);
  c.max_draft = 8;
  sched::SchedulerOptions o;
  o.spec_tokens = 4;
  o.spec_max_batch = 4;
  Rig rig(c, o);
  auto h1 = rig.engine->submit(budget(make_request(20, 300), 3));
  auto h2 = rig.engine->submit(make_request(24, 300, 5));
  Outcome a = wait(h1), b = wait(h2);
  CHECK_EQ(a.end.usage.reasoning_tokens, 3);
  CHECK_EQ(b.end.usage.reasoning_tokens, 60);
  CHECK_EQ(rig.log->errors, 0);
  CHECK_GT(rig.engine->stats().spec_rounds_skipped_reasoning, 0u);
}

TEST(reasoning_header_cannot_trap_the_reply) {
  // With thinking banned, the model would rather write its answer (or an undeclared name) in the header, and in
  // a declared name it would rather go on writing. Every reply must still open one body and end by itself.
  for (bool name : {false, true}) {
    for (int b : {0, 4}) {
      for (int spec : {0, 4}) {
        FakeConfig c;
        c.mask_words = kFakeMaskWords;
        c.max_draft = spec;
        c.script = [name](const std::vector<int32_t>& hist) -> std::vector<int32_t> {
          size_t at = hist.size();  // the last control id of the reply
          while (at > 0 && hist[at - 1] != kGenPrompt && hist[at - 1] < 199998) --at;
          const int32_t last = at > 0 ? hist[at - 1] : kGenPrompt;
          const int n = static_cast<int>(hist.size() - at);  // ids after it
          if (last == kMM && name && n == 0) return {kThink, 300, kText};
          if (last == kMM) return {kThink, 700 + n, 200049, kEnd, kEot, kText};
          if (last == kThink) return {};
          if (last == kText || last == 200049) return n < 5 ? std::vector<int32_t>{} : std::vector<int32_t>{kEnd};
          if (last == kEnd) return {kEot};
          return {kMM};
        };
        sched::SchedulerOptions o;
        o.spec_tokens = spec;
        Rig rig(c, o);
        Request r = make_request(20, 200);
        r.reasoning.tool_names = {{300, 301}};
        Outcome x = run(rig, b > 0 ? budget(r, b) : hard_off(r));
        CHECK(x.end.finish_reason == FinishReason::kStop);
        CHECK_EQ(count(x.tokens, kText) + count(x.tokens, 200049), 1);
        // The header: no undeclared name; a declared name either ends in its call or becomes text.
        const auto mm = std::find(x.tokens.rbegin(), x.tokens.rend(), kMM).base();
        const std::vector<TokenId> header(mm, std::min(mm + 3, x.tokens.end()));
        if (name) CHECK(header[0] == 300 && header[1] == kText);
        else CHECK_EQ(header[0], kText);
        CHECK_EQ(rig.log->errors, 0);
      }
    }
  }
}

TEST(reasoning_natural_close_near_b_keeps_speculation) {
  // The model closes its thinking 2 tokens before B: the answer still speculates, with shorter rounds.
  for (int B : {21, 22, 60}) {
    Model m;
    m.n_think = 1;
    m.think_len = 20;
    m.text_len = 300;
    Rig plain(config(m));
    const Outcome want = run(plain, budget(make_request(20, 600), B));
    FakeConfig c = config(m);
    c.max_draft = 8;
    c.draft_miss = 0;
    sched::SchedulerOptions o;
    o.spec_tokens = 4;
    Rig rig(c, o);
    const Outcome got = run(rig, budget(make_request(20, 600), B));
    CHECK(got.tokens == want.tokens);
    CHECK(!got.end.usage.reasoning_budget_hit);
    CHECK_GE(got.end.usage.spec_rounds, 50);
    CHECK_LE(rig.engine->stats().spec_rounds_skipped_reasoning, 30u);
    CHECK_EQ(rig.log->errors, 0);
  }
}

// ---- constraints, <|endoftext|>, fallback ----------------------------------------------------------------------

namespace {

// Allows every id, or only `only`; counts the ids it was advanced with.
class OpenConstraint final : public sched::TokenConstraint {
 public:
  OpenConstraint(TokenId only, std::atomic<int>* advanced) : only_(only), advanced_(advanced) {}
  Status fill_mask(uint32_t* mask, size_t words) override {
    std::fill(mask, mask + words, only_ < 0 ? ~0u : 0u);
    if (only_ >= 0) mask[static_cast<size_t>(only_) >> 5] |= 1u << (only_ & 31);
    return Status::ok();
  }
  Status advance(TokenId) override {
    advanced_->fetch_add(1);
    return Status::ok();
  }

 private:
  TokenId only_;
  std::atomic<int>* advanced_;
};

}  // namespace

TEST(reasoning_with_a_constraint) {
  Model m;
  std::atomic<int> advanced{0};
  std::atomic<int> allow_thinking{-1};
  sched::SchedulerOptions o;
  o.make_constraint = [&](const ConstraintSpec& s) -> Result<std::unique_ptr<sched::TokenConstraint>> {
    allow_thinking = s.allow_thinking;
    return std::unique_ptr<sched::TokenConstraint>(new OpenConstraint(s.schema_name == "only500" ? 500 : -1, &advanced));
  };
  Rig rig(config(m), o);
  Request r = budget(make_request(20, 200), 4);
  r.constraint.kind = ConstraintSpec::Kind::kJsonObject;
  Outcome out = run(rig, r);
  CHECK_EQ(allow_thinking.load(), 1);
  CHECK_EQ(out.end.usage.reasoning_tokens, 4);
  CHECK(out.end.finish_reason == FinishReason::kStop);
  CHECK_EQ(advanced.load(), static_cast<int>(out.tokens.size()) + 1);  // every id, the stop id too
  // The row stays masked for its whole life (the constraint's mask between the forced ones).
  int forced = 0;
  for (const std::string& op : grep(rig, "mask ")) {
    CHECK(op != "mask 1 -");
    forced += op == "mask 1 1";
  }
  CHECK_EQ(forced, 3);
  // Hard off tells the grammar that no thinking segment may come.
  Request h = hard_off(make_request(20, 200, 2));
  h.constraint.kind = ConstraintSpec::Kind::kJsonObject;
  CHECK_EQ(count(run(rig, h).tokens, kThink), 0);
  CHECK_EQ(allow_thinking.load(), 0);
  // An empty AND fails only its own request.
  Request bad = hard_off(make_request(20, 200, 3));
  bad.constraint.kind = ConstraintSpec::Kind::kJsonSchema;
  bad.constraint.schema_name = "only500";
  auto hb = rig.engine->submit(bad);
  auto hg = rig.engine->submit(hard_off(make_request(20, 200, 4)));
  Outcome be = wait(hb);
  CHECK(be.end.type == Event::Type::kError);
  CHECK(be.end.error.code() == StatusCode::kInternal);
  CHECK(wait(hg).end.finish_reason == FinishReason::kStop);
}

TEST(reasoning_endoftext_stops_a_chat_reply) {
  Model m;
  m.pad_after = 3;
  Rig rig(config(m));
  Outcome o = run(rig, make_request(20, 100));
  CHECK(o.end.finish_reason == FinishReason::kStop);
  CHECK_EQ(o.end.stop_token, kPad);
  CHECK_EQ(o.tokens.size(), 5u);
  CHECK_EQ(o.end.usage.reasoning_tokens, 3);
  // Not for a request that is not chat, and not with ignore_eos.
  Request plain = make_request(20, 10);
  plain.reasoning = ReasoningSpec();
  CHECK(run(rig, plain).end.finish_reason == FinishReason::kLength);
  Request eos = make_request(20, 10);
  eos.sampling.ignore_eos = true;
  CHECK(run(rig, eos).end.finish_reason == FinishReason::kLength);
}

TEST(reasoning_fallback_without_a_ban) {
  // A runner with masks but no ban flag: 200008 is masked out of every sample instead.
  Model m;
  m.n_text = 2;
  FakeConfig c = config(m);
  c.can_ban = false;
  c.max_draft = 4;
  sched::SchedulerOptions o;
  o.spec_tokens = 4;
  Rig rig(c, o);
  Rig ref(config(m));
  Outcome off = run(rig, hard_off(make_request(20, 200)));
  CHECK(off.tokens == run(ref, hard_off(make_request(20, 200))).tokens);
  CHECK_EQ(count(off.tokens, kThink), 0);
  CHECK_EQ(off.end.usage.spec_rounds, 0);
  CHECK(grep(rig, "ban ").empty());
  CHECK_EQ(grep(rig, "mask 1 -").size(), 0u);
  CHECK_EQ(grep(rig, "mask ").size(), off.tokens.size() + 1);  // one per sample
  Outcome b = run(rig, budget(make_request(20, 200), 5));
  CHECK(b.tokens == run(ref, budget(make_request(20, 200), 5)).tokens);
  CHECK_EQ(b.end.usage.reasoning_tokens, 5);
  CHECK_EQ(rig.log->errors, 0);
}
