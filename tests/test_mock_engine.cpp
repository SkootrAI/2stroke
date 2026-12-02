// MockEngine must keep the streaming contract in engine/engine.h. These tests double as the
// contract tests a real engine should pass later.
#include <atomic>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "core/test.h"
#include "core/timer.h"
#include "engine/mock_engine.h"

using namespace ts::engine;

namespace {

MockEngineOptions fast_options() {
  MockEngineOptions o;
  o.decode_interval_ms = 1.0;
  o.prefill_tokens_per_s = 100000.0;
  return o;
}

Request make_request(int prompt_len = 8) {
  Request r;
  for (int i = 0; i < prompt_len; ++i) r.prompt.push_back(1000 + i);
  r.sampling.max_tokens = 1000;
  return r;
}

// Drains a queue until the terminal event, with a safety timeout.
std::vector<Event> drain(EventQueue& q, int timeout_ms = 5000) {
  std::vector<Event> out;
  ts::Timer t;
  Event e;
  while (t.elapsed_ms() < timeout_ms) {
    if (!q.pop(&e, 100)) continue;
    out.push_back(e);
    if (e.terminal()) break;
  }
  return out;
}

int count_terminal(const std::vector<Event>& events) {
  int n = 0;
  for (const auto& e : events) n += e.terminal();
  return n;
}

bool valid_utf8(const std::string& s) {
  size_t i = 0;
  while (i < s.size()) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    size_t len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
    if (len == 0 || i + len > s.size()) return false;
    for (size_t k = 1; k < len; ++k)
      if ((static_cast<unsigned char>(s[i + k]) >> 6) != 2) return false;
    i += len;
  }
  return true;
}

}  // namespace

TEST(mock_engine_queue_stream_matches_script) {
  MockEngine engine(fast_options());
  auto h = engine.submit(make_request());
  REQUIRE_OK(h);
  REQUIRE(h->events != nullptr);
  auto events = drain(*h->events);
  REQUIRE(!events.empty());
  CHECK_EQ(count_terminal(events), 1);
  CHECK(events.back().terminal());
  CHECK(h->events->drained());

  const auto& script = MockEngine::default_script();
  REQUIRE(script.back() == MockEngine::kEndOfTurn);
  REQUIRE(events.size() == script.size());  // all but the end-of-turn token, plus the terminal event
  for (size_t i = 0; i + 1 < events.size(); ++i) {
    CHECK(events[i].type == Event::Type::kToken);
    CHECK_EQ(events[i].token, script[i]);
    CHECK_EQ(events[i].request, h->id);
  }
  const Event& fin = events.back();
  CHECK(fin.type == Event::Type::kFinished);
  CHECK(fin.finish_reason == FinishReason::kStop);
  CHECK_EQ(fin.stop_token, MockEngine::kEndOfTurn);
  CHECK_EQ(fin.usage.prompt_tokens, 8);
  CHECK_EQ(fin.usage.completion_tokens, static_cast<int>(script.size()) - 1);
  CHECK_GT(fin.usage.time_to_first_token_ms, 0.0);
  CHECK_GE(fin.usage.total_ms, fin.usage.time_to_first_token_ms);
  CHECK_GT(fin.usage.decode_tokens_per_s, 0.0);
}

TEST(mock_engine_stream_text_is_valid_utf8_when_reassembled) {
  // Concatenating the streamed tokens' bytes gives valid UTF-8 even though single tokens are not.
  std::string text;
  bool some_token_invalid = false;
  for (TokenId id : MockEngine::default_script()) {
    if (MockEngine::is_special(id)) continue;
    const std::string piece = MockEngine::token_text(id);
    CHECK(!piece.empty());
    some_token_invalid |= !valid_utf8(piece);
    text += piece;
  }
  CHECK(some_token_invalid);  // the mock exercises UTF-8 hold-back
  CHECK(valid_utf8(text));
  CHECK(text.find("caf\xC3\xA9") != std::string::npos);
  CHECK_EQ(MockEngine::token_text(200010), std::string("<|end_message|>"));
  CHECK(MockEngine::token_text(5).empty());
}

TEST(mock_engine_callback_mode_ordering_and_timing) {
  MockEngineOptions o = fast_options();
  o.decode_interval_ms = 4.0;
  o.prefill_tokens_per_s = 1000.0;  // 50 tokens -> ~50 ms prefill
  MockEngine engine(o);
  std::mutex m;
  std::vector<Event> events;
  std::vector<int64_t> times;
  std::atomic<bool> done{false};
  std::atomic<int> concurrent{0};
  std::atomic<int> max_concurrent{0};
  Request r = make_request(50);
  r.sampling.max_tokens = 10;
  r.on_event = [&](const Event& e) {
    const int c = concurrent.fetch_add(1) + 1;
    if (c > max_concurrent.load()) max_concurrent.store(c);
    {
      std::lock_guard<std::mutex> lock(m);
      events.push_back(e);
      times.push_back(ts::now_ns());
    }
    concurrent.fetch_sub(1);
    if (e.terminal()) done.store(true);
  };
  const int64_t t0 = ts::now_ns();
  auto h = engine.submit(std::move(r));
  REQUIRE_OK(h);
  CHECK(h->events == nullptr);
  ts::Timer t;
  while (!done.load() && t.elapsed_ms() < 5000) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  std::lock_guard<std::mutex> lock(m);
  REQUIRE(events.size() == 11);
  CHECK_EQ(max_concurrent.load(), 1);
  CHECK(events.back().finish_reason == FinishReason::kLength);
  CHECK_EQ(events.back().usage.completion_tokens, 10);
  // Token k is never early: not before the prefill delay plus k intervals. (Each delivery may be late by any amount, so
  // the time between two deliveries has no bound. mock_engine_virtual_time_pacing checks the schedule itself.)
  for (int k = 0; k < 10; ++k) CHECK_GE(times[static_cast<size_t>(k)] - t0, int64_t{50 + 4 * k} * 1000000);
}

TEST(mock_engine_virtual_time_pacing) {
  MockEngineOptions o = fast_options();
  o.decode_interval_ms = 4.0;
  o.prefill_tokens_per_s = 1000.0;
  o.virtual_time = true;
  MockEngine engine(o);
  Request r = make_request(50);
  r.sampling.max_tokens = 10;
  auto h = engine.submit(std::move(r));
  REQUIRE_OK(h);
  Event e;
  int tokens = 0;
  for (;;) {
    REQUIRE(h->events->pop(&e, 5000));
    if (e.terminal()) break;
    ++tokens;
  }
  CHECK_EQ(tokens, 10);
  // Exactly the prefill delay, then one token per interval.
  auto near = [](double a, double b) { return a > b - 1e-6 && a < b + 1e-6; };
  CHECK(near(e.usage.queue_ms, 0.0));
  CHECK(near(e.usage.time_to_first_token_ms, 50.0));
  CHECK(near(e.usage.total_ms, 50.0 + 9 * 4.0));
  CHECK(near(e.usage.decode_tokens_per_s, 250.0));
}

TEST(mock_engine_cancel_mid_stream) {
  MockEngineOptions o = fast_options();
  o.decode_interval_ms = 5.0;
  MockEngine engine(o);
  auto h = engine.submit(make_request());
  REQUIRE_OK(h);
  Event e;
  int tokens = 0;
  while (tokens < 3 && h->events->pop(&e, 2000)) {
    REQUIRE(!e.terminal());
    ++tokens;
  }
  engine.cancel(h->id);
  engine.cancel(h->id);  // idempotent
  auto rest = drain(*h->events);
  REQUIRE(!rest.empty());
  CHECK_EQ(count_terminal(rest), 1);
  CHECK(rest.back().finish_reason == FinishReason::kCancelled);
  CHECK_LT(static_cast<int>(rest.size()), 5);  // stopped promptly
  CHECK_EQ(rest.back().usage.completion_tokens, tokens + static_cast<int>(rest.size()) - 1);
  engine.cancel(h->id);      // after finish: ignored
  engine.cancel(987654321);  // unknown: ignored
}

TEST(mock_engine_cancel_from_callback) {
  MockEngine engine(fast_options());
  std::atomic<int> tokens{0}, terminals{0};
  std::atomic<RequestId> id{0};
  FinishReason reason = FinishReason::kStop;
  Request r = make_request();
  r.on_event = [&](const Event& e) {
    if (e.terminal()) {
      reason = e.finish_reason;
      terminals.fetch_add(1);
    } else if (tokens.fetch_add(1) + 1 == 2) {
      while (id.load() == 0) std::this_thread::yield();
      engine.cancel(id.load());
    }
  };
  auto h = engine.submit(std::move(r));
  REQUIRE_OK(h);
  id.store(h->id);
  ts::Timer t;
  while (terminals.load() == 0 && t.elapsed_ms() < 5000) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  CHECK_EQ(terminals.load(), 1);
  CHECK(reason == FinishReason::kCancelled);
  CHECK_LE(tokens.load(), 3);
}

TEST(mock_engine_stop_ids_and_context_limit) {
  MockEngine engine(fast_options());
  const auto& script = MockEngine::default_script();
  Request r = make_request();
  r.sampling.stop_ids = {script[4]};
  auto h = engine.submit(std::move(r));
  REQUIRE_OK(h);
  auto ev = drain(*h->events);
  REQUIRE(ev.size() == 5);  // 4 tokens + finished; the stop token is not delivered
  CHECK(ev.back().finish_reason == FinishReason::kStop);
  CHECK_EQ(ev.back().stop_token, script[4]);

  Request c = make_request(10);
  c.max_context = 16;
  auto hc = engine.submit(std::move(c));
  REQUIRE_OK(hc);
  auto evc = drain(*hc->events);
  REQUIRE(evc.size() == 7);  // 6 tokens fill the 16-token context
  CHECK(evc.back().finish_reason == FinishReason::kContextLimit);
}

TEST(mock_engine_rejects_invalid_requests) {
  MockEngine engine(fast_options());
  Request empty;
  CHECK(engine.submit(empty).status().code() == ts::StatusCode::kInvalidArgument);
  Request bad = make_request();
  bad.sampling.top_p = 0.0f;
  CHECK(engine.submit(bad).status().code() == ts::StatusCode::kInvalidArgument);
  Request bad2 = make_request();
  bad2.sampling.max_tokens = 0;
  CHECK(engine.submit(bad2).status().code() == ts::StatusCode::kInvalidArgument);
  Request bad3 = make_request();
  bad3.sampling.top_logprobs = 3;  // without logprobs
  CHECK(!engine.submit(bad3).is_ok());
  Request long_prompt = make_request(100);
  long_prompt.max_context = 50;
  CHECK(engine.submit(long_prompt).status().code() == ts::StatusCode::kInvalidArgument);
  Request oob = make_request();
  oob.prompt.push_back(-1);
  CHECK(!engine.submit(oob).is_ok());
  CHECK_EQ(engine.stats().total_requests, 0u);
}

TEST(mock_engine_concurrent_requests_queue_and_finish) {
  MockEngineOptions o = fast_options();
  o.max_active = 3;
  MockEngine engine(o);
  const int n = 12;
  std::vector<RequestHandle> handles;
  std::vector<std::thread> submitters;
  std::mutex hm;
  for (int i = 0; i < n; ++i) {
    submitters.emplace_back([&, i] {
      Request r = make_request(4 + i);
      r.sampling.max_tokens = 5 + i;
      auto h = engine.submit(std::move(r));
      std::lock_guard<std::mutex> lock(hm);
      if (h.is_ok()) handles.push_back(*h);
    });
  }
  for (auto& t : submitters) t.join();
  REQUIRE(handles.size() == static_cast<size_t>(n));
  const EngineStats mid = engine.stats();
  CHECK_LE(mid.active_requests, 3);
  int total_tokens = 0;
  for (auto& h : handles) {
    auto ev = drain(*h.events);
    CHECK_EQ(count_terminal(ev), 1);
    REQUIRE(!ev.empty());
    CHECK(ev.back().finish_reason == FinishReason::kLength);
    CHECK_EQ(static_cast<int>(ev.size()) - 1, ev.back().usage.completion_tokens);
    total_tokens += ev.back().usage.completion_tokens;
  }
  const EngineStats s = engine.stats();
  CHECK_EQ(s.total_requests, static_cast<uint64_t>(n));
  CHECK_EQ(s.total_generated_tokens, static_cast<uint64_t>(total_tokens));
  CHECK_EQ(s.active_requests + s.queued_requests, 0);
  CHECK_GT(s.mean_time_to_first_token_ms, 0.0);
}

TEST(mock_engine_queued_requests_start_when_slots_free_together) {
  // All running requests finish in the same step; the queued ones must still be admitted.
  MockEngineOptions o = fast_options();
  o.max_active = 2;
  MockEngine engine(o);
  std::vector<RequestHandle> handles;
  for (int i = 0; i < 6; ++i) {
    Request r = make_request();
    r.sampling.max_tokens = 4;
    auto h = engine.submit(std::move(r));
    REQUIRE_OK(h);
    handles.push_back(*h);
  }
  for (auto& h : handles) {
    auto ev = drain(*h.events, 2000);
    REQUIRE(!ev.empty());
    CHECK(ev.back().terminal());
    CHECK(ev.back().finish_reason == FinishReason::kLength);
  }
}

TEST(mock_engine_shutdown_terminates_every_request) {
  MockEngineOptions o = fast_options();
  o.decode_interval_ms = 50.0;
  o.max_active = 1;
  auto engine = std::make_unique<MockEngine>(o);
  std::vector<RequestHandle> handles;
  for (int i = 0; i < 4; ++i) {
    auto h = engine->submit(make_request());
    REQUIRE_OK(h);
    handles.push_back(*h);
  }
  engine->shutdown();
  CHECK(engine->submit(make_request()).status().code() == ts::StatusCode::kUnavailable);
  engine->shutdown();  // idempotent
  engine.reset();
  for (auto& h : handles) {
    auto ev = drain(*h.events, 1000);
    CHECK_EQ(count_terminal(ev), 1);
    REQUIRE(!ev.empty());
    CHECK(ev.back().finish_reason == FinishReason::kCancelled);
  }
}

TEST(mock_engine_echo_and_logprobs) {
  MockEngineOptions o = fast_options();
  o.echo_prompt = true;
  MockEngine engine(o);
  Request r = make_request(6);
  r.sampling.logprobs = true;
  r.sampling.top_logprobs = 3;
  const auto prompt = r.prompt;
  auto h = engine.submit(std::move(r));
  REQUIRE_OK(h);
  auto ev = drain(*h->events);
  REQUIRE(ev.size() == 7);
  for (size_t i = 0; i < 6; ++i) {
    CHECK_EQ(ev[i].token, prompt[i]);
    REQUIRE(ev[i].top_logprobs.size() == 3);
    CHECK_EQ(ev[i].top_logprobs[0].id, ev[i].token);
    CHECK_LE(ev[i].logprob, 0.0f);
    CHECK_GE(ev[i].top_logprobs[0].logprob, ev[i].top_logprobs[1].logprob);
  }
  CHECK(ev.back().finish_reason == FinishReason::kStop);
}

TEST(mock_engine_injected_error_is_terminal) {
  MockEngineOptions o = fast_options();
  o.fail_after_tokens = 3;
  MockEngine engine(o);
  auto h = engine.submit(make_request());
  REQUIRE_OK(h);
  auto ev = drain(*h->events);
  REQUIRE(ev.size() == 4);
  for (int i = 0; i < 3; ++i) CHECK(ev[i].type == Event::Type::kToken);
  CHECK(ev.back().type == Event::Type::kError);
  CHECK(ev.back().error.code() == ts::StatusCode::kInternal);
  CHECK_EQ(count_terminal(ev), 1);
  engine.cancel(*h);  // handle overload; already finished, ignored
}

TEST(engine_validate_sampling_ranges) {
  SamplingParams p;
  CHECK_OK(validate_sampling(p));
  p.temperature = -1.0f;
  CHECK(!validate_sampling(p).is_ok());
  p = SamplingParams();
  p.logit_bias = {{5, 200.0f}};
  CHECK(!validate_sampling(p).is_ok());
  p = SamplingParams();
  p.min_p = 0.05f;
  p.top_k = 40;
  p.repetition_penalty = 1.1f;
  CHECK_OK(validate_sampling(p));
  CHECK_EQ(std::string(finish_reason_name(FinishReason::kLength)), std::string("length"));
}

// ---- reasoning controls ------------------------------------------------------------------

namespace {

constexpr TokenId kMM = 200001, kText = 200004, kEos = 200006, kThink = 200008, kEnd = 200010, kTool = 200049;

struct Reply {
  std::vector<TokenId> tokens;
  Event end;
};
Reply run_script(std::vector<TokenId> script, const ReasoningSpec& spec, int max_tokens = 1000) {
  MockEngineOptions o = fast_options();
  o.script = std::move(script);
  MockEngine e(o);
  Request r = make_request();
  r.reasoning = spec;
  r.reasoning.chat = true;
  r.sampling.max_tokens = max_tokens;
  auto h = e.submit(r);
  Reply out;
  for (const Event& ev : drain(*h->events)) {
    if (ev.type == Event::Type::kToken) out.tokens.push_back(ev.token);
    else out.end = ev;
  }
  return out;
}
ReasoningSpec hard_off_spec(bool tools = false) {
  ReasoningSpec s;
  s.mode = ReasoningSpec::Mode::kHardOff;
  if (tools) s.tool_names = {{50}};
  return s;
}
ReasoningSpec budget_spec(int b) {
  ReasoningSpec s;
  s.budget_tokens = b;
  return s;
}
using Ids = std::vector<TokenId>;

}  // namespace

TEST(mock_reasoning_counts) {
  Reply r = run_script({}, ReasoningSpec());
  CHECK_EQ(r.end.usage.reasoning_tokens, 7);
  CHECK(!r.end.usage.reasoning_budget_hit);
  // Several segments, and thinking followed by a tool call.
  r = run_script({kMM, kThink, 1, 2, kEnd, kMM, kText, 3, kEnd, kMM, kThink, 4, kEnd, kMM, 5, kTool, 6, kEnd, kEos}, ReasoningSpec());
  CHECK_EQ(r.end.usage.reasoning_tokens, 3);
  // <|endoftext|> inside a thinking body ends a chat reply.
  r = run_script({kMM, kThink, 1, 199999, 2, kEos}, ReasoningSpec());
  CHECK_EQ(r.end.stop_token, 199999);
  CHECK(r.tokens == Ids({kMM, kThink, 1}));
}

TEST(mock_reasoning_budget) {
  const Ids script = {kMM, kThink, 1, 2, 3, 4, 5, kEnd, kMM, kText, 20, 21, kEnd, kEos};
  Reply r = run_script(script, budget_spec(3));
  CHECK(r.tokens == Ids({kMM, kThink, 1, 2, 3, kEnd, kMM, kText, 20, 21, kEnd}));
  CHECK_EQ(r.end.usage.reasoning_tokens, 3);
  CHECK(r.end.usage.reasoning_budget_hit);
  CHECK(r.end.finish_reason == FinishReason::kStop);
  // The body is exactly B long; B larger than the body.
  CHECK(run_script(script, budget_spec(5)).tokens == Ids(script.begin(), script.end() - 1));
  CHECK(run_script(script, budget_spec(6)).tokens == Ids(script.begin(), script.end() - 1));
  // A second thinking segment after the close is dropped; a tool call is not.
  r = run_script({kMM, kThink, 1, 2, 3, kEnd, kMM, kThink, 4, kEnd, kMM, kText, 5, kEnd, kEos}, budget_spec(2));
  CHECK(r.tokens == Ids({kMM, kThink, 1, 2, kEnd, kMM, kText, 5, kEnd}));
  ReasoningSpec tools = budget_spec(2);
  tools.tool_names = {{50}};
  r = run_script({kMM, kThink, 1, 2, 3, kEnd, kMM, 50, kTool, 6, kEnd, kEos}, tools);
  CHECK(r.tokens == Ids({kMM, kThink, 1, 2, kEnd, kMM, 50, kTool, 6, kEnd}));
}

TEST(mock_reasoning_hard_off) {
  Reply r = run_script({kMM, kThink, 1, 2, kEnd, kMM, kText, 5, kEnd, kEos}, hard_off_spec());
  CHECK(r.tokens == Ids({kMM, kText, 5, kEnd}));
  CHECK_EQ(r.end.usage.reasoning_tokens, 0);
  // A header followed by 200010, 200006, 200022 or (no tools) a tool name: the guard opens a text body.
  for (TokenId trap : {kEnd, kEos, TokenId(200022), TokenId(50)}) {
    r = run_script({kMM, trap, 7, kEnd, kEos}, hard_off_spec());
    CHECK(r.tokens == Ids({kMM, kText, 7, kEnd}));
  }
  // With tools a declared name goes through. A name that does not end in a tool call becomes text.
  r = run_script({kMM, 50, kTool, 7, kEnd, kEos}, hard_off_spec(true));
  CHECK(r.tokens == Ids({kMM, 50, kTool, 7, kEnd}));
  r = run_script({kMM, 50, kEnd, 7, kEnd, kEos}, hard_off_spec(true));
  CHECK(r.tokens == Ids({kMM, 50, kText, 7, kEnd}));
  // An undeclared name does not start.
  r = run_script({kMM, 51, kTool, 7, kEnd, kEos}, hard_off_spec(true));
  CHECK_EQ(r.tokens[1], kText);
  // A reply that opens a body without a header gets one.
  r = run_script({kText, 7, kEnd, kEos}, hard_off_spec());
  CHECK(r.tokens == Ids({kMM, kText, 7, kEnd}));
  // A soft off changes nothing.
  ReasoningSpec hint;
  hint.mode = ReasoningSpec::Mode::kOff;
  CHECK(run_script({kMM, kEnd, kEos}, hint).tokens == Ids({kMM, kEnd}));
}

TEST(mock_reasoning_script_per_request) {
  MockEngineOptions o = fast_options();
  o.script_for = [](const Request& r) { return r.prompt.size() == 8 ? Ids({kMM, kText, 9, kEnd, kEos}) : Ids(); };
  MockEngine e(o);
  auto tokens = [&](int n) {
    Ids t;
    auto h = e.submit(make_request(n));
    for (const Event& ev : drain(*h->events))
      if (ev.type == Event::Type::kToken) t.push_back(ev.token);
    return t;
  };
  CHECK(tokens(8) == Ids({kMM, kText, 9, kEnd}));
  CHECK_EQ(tokens(9).size(), MockEngine::default_script().size() - 1);
}
