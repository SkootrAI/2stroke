// Speculative decoding in sched::Scheduler on the fake runner: rounds give the same tokens,
// finish reasons and usage as plain decoding for every max_tokens and context cap around round boundaries;
// stop ids mid-round; cancellation; the prefix cache after a speculative request; the v1 fallbacks; the
// truncated-sampling switch (spec_truncated); the static batch rule; the per-request switch.
#include <atomic>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "core/test.h"
#include "core/timer.h"
#include "engine/fake_runner.h"
#include "sched/adapt_spec.h"
#include "sched/scheduler.h"

using namespace ts;
using namespace ts::engine;
using ts::test_engine::FakeConfig;
using ts::test_engine::FakeLog;
using ts::test_engine::FakeRunner;

namespace {

constexpr TokenId kEot = 200006;

struct Rig {
  std::shared_ptr<FakeLog> log = std::make_shared<FakeLog>();
  std::unique_ptr<sched::Scheduler> engine;
  Rig(int spec_tokens, int spec_max_batch = 4, FakeConfig c = FakeConfig(), sched::SchedulerOptions o = sched::SchedulerOptions()) {
    c.max_draft = 8;
    o.info.id = "fake";
    o.info.vocab_size = 200058;
    o.info.end_of_turn = kEot;
    if (o.info.max_context == 0) o.info.max_context = c.max_context;
    o.spec_tokens = spec_tokens;
    o.spec_max_batch = spec_max_batch;
    engine = std::make_unique<sched::Scheduler>(std::make_unique<FakeRunner>(c, log), o);
  }
  int spec_ops(int min_rows = 1) {
    int n = 0;
    for (const auto& op : log->snapshot())
      if (op.compare(0, 5, "spec ") == 0 && std::stoi(op.substr(5)) >= min_rows) ++n;
    return n;
  }
};

Request make_request(int prompt_len, int max_tokens, int salt = 0) {
  Request r;
  for (int i = 0; i < prompt_len; ++i) r.prompt.push_back(100 + (i * 7 + salt * 13) % 800);
  r.sampling.temperature = 0.0f;
  r.sampling.max_tokens = max_tokens;
  return r;
}

std::vector<Event> drain(EventQueue& q, int timeout_ms = 10000) {
  std::vector<Event> out;
  Timer t;
  Event e;
  while (t.elapsed_ms() < timeout_ms) {
    if (!q.pop(&e, 50)) continue;
    out.push_back(e);
    if (e.terminal()) break;
  }
  return out;
}

std::vector<TokenId> tokens_of(const std::vector<Event>& ev) {
  std::vector<TokenId> t;
  for (const Event& e : ev)
    if (e.type == Event::Type::kToken) t.push_back(e.token);
  return t;
}

struct Outcome {
  std::vector<TokenId> tokens;
  FinishReason reason = FinishReason::kStop;
  TokenId stop_token = -1;
  int completion = 0;
  int rounds = 0;
  bool shape_ok = false;
};

Outcome run(Rig& rig, const Request& r) {
  Outcome o;
  auto h = rig.engine->submit(r);
  if (!h.is_ok()) return o;
  auto ev = drain(*h->events);
  if (ev.empty() || !ev.back().terminal()) return o;
  o.shape_ok = true;
  for (size_t i = 0; i + 1 < ev.size(); ++i) o.shape_ok = o.shape_ok && ev[i].type == Event::Type::kToken && ev[i].request == h->id;
  o.tokens = tokens_of(ev);
  o.reason = ev.back().finish_reason;
  o.stop_token = ev.back().stop_token;
  o.completion = ev.back().usage.completion_tokens;
  o.rounds = ev.back().usage.spec_rounds;
  return o;
}

bool same(const Outcome& a, const Outcome& b) {
  return a.shape_ok && b.shape_ok && a.tokens == b.tokens && a.reason == b.reason && a.stop_token == b.stop_token &&
         a.completion == b.completion;
}

}  // namespace

TEST(spec_rounds_equal_plain_for_every_limit) {
  Rig plain(0), spec(4);
  int rounds = 0;
  for (int max_tokens = 1; max_tokens <= 24; ++max_tokens) {
    for (int salt = 0; salt < 3; ++salt) {
      Request r = make_request(17 + salt, max_tokens, salt);
      const Outcome a = run(plain, r), b = run(spec, r);
      CHECK(same(a, b));
      CHECK_EQ(static_cast<int>(b.tokens.size()), max_tokens);
      CHECK(b.reason == FinishReason::kLength);
      rounds += b.rounds;
      // sampled with a seed: the fake samples like the device (hash of history, seed, RNG position)
      r.sampling.temperature = 0.8f;
      r.sampling.has_seed = true;
      r.sampling.seed = 1234 + static_cast<uint64_t>(salt);
      CHECK(same(run(plain, r), run(spec, r)));
    }
  }
  CHECK_GT(rounds, 0);
  CHECK_EQ(plain.spec_ops(), 0);
  CHECK_EQ(plain.log->errors, 0);
  CHECK_EQ(spec.log->errors, 0);
  const EngineStats st = spec.engine->stats();
  CHECK_GT(st.spec_rounds, 0u);
  CHECK_GT(st.spec_accepted, 0u);
  CHECK_LT(st.spec_accepted, st.spec_drafted);
}

TEST(spec_context_cap_exact) {
  Rig plain(0), spec(6);
  for (int ctx = 22; ctx <= 40; ++ctx) {
    Request r = make_request(20, 1000);
    r.max_context = ctx;
    const Outcome a = run(plain, r), b = run(spec, r);
    CHECK(same(a, b));
    CHECK(b.reason == FinishReason::kContextLimit);
    CHECK_EQ(static_cast<int>(b.tokens.size()), ctx - 20);
  }
  CHECK_GT(spec.spec_ops(), 0);
  CHECK_EQ(spec.log->errors, 0);
}

TEST(spec_stop_ids_mid_round) {
  Rig plain(0), spec(8);
  const Outcome ref = run(plain, make_request(30, 40));
  REQUIRE(ref.tokens.size() == 40u);
  for (int at = 1; at < 20; ++at) {
    Request r = make_request(30, 40);
    r.sampling.stop_ids = {ref.tokens[static_cast<size_t>(at)]};
    const Outcome a = run(plain, r), b = run(spec, r);
    CHECK(same(a, b));
    CHECK(b.reason == FinishReason::kStop);
    CHECK_EQ(b.stop_token, ref.tokens[static_cast<size_t>(at)]);
  }
  // the end-of-turn id (a history ending in the trigger id 7 samples it), and ignore_eos delivering it
  Request e = make_request(30, 12);
  e.prompt.back() = 7;
  const Outcome eot = run(spec, e);
  CHECK(eot.tokens.empty());
  CHECK_EQ(eot.stop_token, kEot);
  CHECK_EQ(spec.log->errors, 0);
}

TEST(spec_too_many_stop_ids_decodes_plainly) {
  Rig spec(4);
  Request r = make_request(20, 30);
  for (int i = 0; i < 8; ++i) r.sampling.stop_ids.push_back(190000 + i);  // + end of turn = 9 > 8
  const Outcome o = run(spec, r);
  CHECK_EQ(o.tokens.size(), 30u);
  CHECK_EQ(spec.spec_ops(), 0);
  r.sampling.stop_ids.pop_back();
  run(spec, r);
  CHECK_GT(spec.spec_ops(), 0);
}

TEST(spec_fallbacks_and_switch) {
  struct Case {
    const char* name;
    void (*edit)(Request*);
    bool speculates;
  };
  const Case cases[] = {
      {"default", [](Request*) {}, true},
      {"off", [](Request* r) { r->sampling.speculative = 0; }, false},
      {"on", [](Request* r) { r->sampling.speculative = 1; }, true},
      {"presence", [](Request* r) { r->sampling.presence_penalty = 0.5f; }, false},
      {"frequency", [](Request* r) { r->sampling.frequency_penalty = 0.5f; }, false},
      {"repetition", [](Request* r) { r->sampling.repetition_penalty = 1.1f; }, false},
      {"logprobs", [](Request* r) { r->sampling.logprobs = true; }, false},
      {"seed", [](Request* r) { r->sampling.has_seed = true; r->sampling.seed = 3; }, true},
      {"sampled", [](Request* r) { r->sampling.temperature = 0.7f; }, true},
  };
  for (const Case& c : cases) {
    Rig rig(4);
    Request r = make_request(20, 30);
    c.edit(&r);
    const Outcome o = run(rig, r);
    CHECK_EQ(o.tokens.size(), 30u);
    if ((rig.spec_ops() > 0) != c.speculates) test::report_failure(__FILE__, __LINE__, std::string("case ") + c.name);
    CHECK_EQ(o.rounds > 0, c.speculates);
  }
  // server default off: only requests that ask speculate
  sched::SchedulerOptions o;
  o.spec_default = false;
  Rig off(4, 4, FakeConfig(), o);
  run(off, make_request(20, 30));
  CHECK_EQ(off.spec_ops(), 0);
  Request on = make_request(20, 30);
  on.sampling.speculative = 1;
  run(off, on);
  CHECK_GT(off.spec_ops(), 0);
  // images: plain decoding in v1
  FakeConfig ic;
  ic.images = true;
  sched::SchedulerOptions io;
  io.info.supports_images = true;
  Rig img(4, 4, ic, io);
  Request im = make_request(20, 30);
  im.sampling.speculative = 1;
  vision::Image pic;
  pic.width = pic.height = 32;
  pic.rgb.assign(32 * 32 * 3, 7);
  im.images.push_back(pic);
  const Outcome io_out = run(img, im);
  CHECK_EQ(io_out.tokens.size(), 30u);
  CHECK_EQ(img.spec_ops(), 0);
  // no draft length: the switch does nothing
  Rig none(0);
  run(none, on);
  CHECK_EQ(none.spec_ops(), 0);
}

// Truncated sampling (top-k / top-p / min-p at T > 0) speculates with spec_truncated (the default) and decodes
// plainly with spec_truncated = false; untruncated sampling and greedy
// speculate either way.
TEST(spec_truncated_sampling_switch) {
  CHECK(sched::SchedulerOptions().spec_truncated);  // the default
  struct Case {
    const char* name;
    void (*edit)(Request*);
    bool truncated;
  };
  const Case cases[] = {
      {"greedy", [](Request*) {}, false},
      {"greedy with top-k / top-p / min-p",
       [](Request* r) { r->sampling.top_k = 40; r->sampling.top_p = 0.9f; r->sampling.min_p = 0.05f; }, false},
      {"temperature only", [](Request* r) { r->sampling.temperature = 0.7f; }, false},
      {"temperature, top-k = vocab",
       [](Request* r) { r->sampling.temperature = 0.7f; r->sampling.top_k = 200058; }, false},
      {"temperature, top-p 1, min-p 0",
       [](Request* r) { r->sampling.temperature = 1.0f; r->sampling.top_p = 1.0f; r->sampling.min_p = 0.0f; }, false},
      {"top-k", [](Request* r) { r->sampling.temperature = 0.7f; r->sampling.top_k = 40; }, true},
      {"top-k 1", [](Request* r) { r->sampling.temperature = 1.0f; r->sampling.top_k = 1; }, true},
      {"top-p", [](Request* r) { r->sampling.temperature = 0.7f; r->sampling.top_p = 0.9f; }, true},
      {"min-p", [](Request* r) { r->sampling.temperature = 0.7f; r->sampling.min_p = 0.05f; }, true},
      {"top-k and top-p",
       [](Request* r) { r->sampling.temperature = 0.7f; r->sampling.top_k = 40; r->sampling.top_p = 0.9f; }, true},
  };
  for (bool allow : {false, true}) {
    for (bool ask : {false, true}) {  // server default, or the request asks for speculation
      for (const Case& c : cases) {
        sched::SchedulerOptions o;
        o.spec_truncated = allow;
        Rig rig(4, 4, FakeConfig(), o);
        Request r = make_request(20, 30);
        c.edit(&r);
        if (ask) r.sampling.speculative = 1;
        const Outcome out = run(rig, r);
        const bool speculates = allow || !c.truncated;
        CHECK_EQ(out.tokens.size(), 30u);
        if ((rig.spec_ops() > 0) != speculates)
          test::report_failure(__FILE__, __LINE__,
                               std::string("case ") + c.name + (allow ? ", spec_truncated" : ", spec_truncated = false") +
                                   (ask ? ", speculative 1" : ", speculative -1"));
        CHECK_EQ(out.rounds > 0, speculates);
      }
    }
  }
  // the server default off and the request asks: a truncated request speculates under the default
  // spec_truncated and decodes plainly with spec_truncated = false
  for (bool allow : {true, false}) {
    sched::SchedulerOptions off;
    off.spec_default = false;
    off.spec_truncated = allow;
    Rig rig(4, 4, FakeConfig(), off);
    Request r = make_request(20, 30);
    r.sampling.temperature = 0.7f;
    r.sampling.top_p = 0.9f;
    r.sampling.speculative = 1;
    run(rig, r);
    CHECK_EQ(rig.spec_ops() > 0, allow);
  }
  // a default-constructed SchedulerOptions speculates for a truncated request (the flag's default)
  {
    Rig rig(4, 4, FakeConfig(), sched::SchedulerOptions());
    Request r = make_request(20, 30);
    r.sampling.temperature = 0.7f;
    r.sampling.top_k = 40;
    r.sampling.top_p = 0.9f;
    const Outcome out = run(rig, r);
    CHECK_EQ(out.tokens.size(), 30u);
    CHECK(rig.spec_ops() > 0);
  }
}

TEST(spec_constraint_falls_back) {
  constexpr int kWords = 6252;
  FakeConfig c;
  c.mask_words = kWords;
  sched::SchedulerOptions o;
  struct Allow final : sched::TokenConstraint {
    Status fill_mask(uint32_t* mask, size_t words) override {
      std::fill(mask, mask + words, ~0u);
      return Status::ok();
    }
    Status advance(TokenId) override { return Status::ok(); }
  };
  o.make_constraint = [](const ConstraintSpec&) -> Result<std::unique_ptr<sched::TokenConstraint>> {
    return std::unique_ptr<sched::TokenConstraint>(new Allow());
  };
  Rig rig(4, 4, c, o);
  Request r = make_request(20, 25);
  r.constraint.kind = ConstraintSpec::Kind::kJsonObject;
  const Outcome a = run(rig, r);
  CHECK_EQ(a.tokens.size(), 25u);
  CHECK_EQ(rig.spec_ops(), 0);
  CHECK_EQ(rig.log->errors, 0);
}

TEST(spec_static_batch_rule) {
  FakeConfig c;
  c.decode_ms = 1.0;
  Rig rig(4, /*spec_max_batch=*/1, c);
  auto h1 = rig.engine->submit(make_request(20, 60, 1));
  auto h2 = rig.engine->submit(make_request(21, 60, 2));
  auto e1 = drain(*h1->events), e2 = drain(*h2->events);
  CHECK_EQ(tokens_of(e1).size(), 60u);
  CHECK_EQ(tokens_of(e2).size(), 60u);
  CHECK_EQ(rig.spec_ops(2), 0);  // never with two decoding requests
  // the same requests alone give the same tokens
  Rig solo(0);
  CHECK(tokens_of(e1) == run(solo, make_request(20, 60, 1)).tokens);
  CHECK(tokens_of(e2) == run(solo, make_request(21, 60, 2)).tokens);
  // with room for both, rounds take both rows
  Rig two(4, 2, c);
  auto g1 = two.engine->submit(make_request(20, 60, 1));
  auto g2 = two.engine->submit(make_request(21, 60, 2));
  CHECK(tokens_of(drain(*g1->events)) == tokens_of(e1));
  CHECK(tokens_of(drain(*g2->events)) == tokens_of(e2));
  CHECK_GT(two.spec_ops(2), 0);
  CHECK_EQ(two.log->errors, 0);
}

TEST(spec_mixed_batch_decodes_plainly) {
  // One request falls back (logprobs): while both decode, the iteration is a plain step for both.
  FakeConfig c;
  c.decode_ms = 1.0;
  Rig rig(4, 4, c);
  Request lp = make_request(20, 40, 1);
  lp.sampling.logprobs = true;
  auto h1 = rig.engine->submit(lp);
  auto h2 = rig.engine->submit(make_request(21, 40, 2));
  CHECK_EQ(tokens_of(drain(*h1->events)).size(), 40u);
  CHECK_EQ(tokens_of(drain(*h2->events)).size(), 40u);
  CHECK_EQ(rig.spec_ops(2), 0);
  CHECK_EQ(rig.log->errors, 0);
}

TEST(spec_cancel_from_callback_is_exact) {
  for (int at = 1; at <= 12; ++at) {
    Rig rig(8);
    std::mutex mu;
    std::vector<Event> got;
    std::atomic<bool> done{false};
    std::atomic<RequestId> aid{0};
    Request r = make_request(10, 1000);
    r.on_event = [&](const Event& e) {
      std::lock_guard<std::mutex> l(mu);
      got.push_back(e);
      if (static_cast<int>(got.size()) == at) {
        while (aid.load() == 0) std::this_thread::yield();
        rig.engine->cancel(aid.load());
      }
      if (e.terminal()) done = true;
    };
    auto h = rig.engine->submit(r);
    CHECK_OK(h.status());
    aid = h->id;
    Timer t;
    while (!done && t.elapsed_ms() < 5000) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    std::lock_guard<std::mutex> l(mu);
    REQUIRE(!got.empty());
    CHECK(got.back().finish_reason == FinishReason::kCancelled);
    CHECK_EQ(static_cast<int>(got.size()), at + 1);  // no token after the one that cancelled
    CHECK_EQ(got.back().usage.completion_tokens, at);
  }
}

TEST(spec_prefix_cache_after_speculative_request) {
  auto turn2 = [](int spec_tokens, bool cache) {
    sched::SchedulerOptions o;
    o.prefix_cache = cache;
    o.prefix_cache_min_tokens = 8;
    Rig rig(spec_tokens, 4, FakeConfig(), o);
    Request a = make_request(40, 13);
    a.max_context = 4096;
    a.tenant = "t1";
    const Outcome ta = run(rig, a);
    Request b;
    b.prompt = a.prompt;
    b.prompt.insert(b.prompt.end(), ta.tokens.begin(), ta.tokens.end());
    for (int i = 0; i < 9; ++i) b.prompt.push_back(500 + i);
    b.sampling.temperature = 0.0f;
    b.sampling.max_tokens = 11;
    b.tenant = "t1";
    auto hb = rig.engine->submit(b);
    auto eb = drain(*hb->events);
    CHECK_EQ(rig.log->errors, 0);
    return std::make_pair(tokens_of(eb), eb.back().usage.cached_prompt_tokens);
  };
  const auto cold = turn2(0, false), warm = turn2(4, true);
  CHECK(cold.first == warm.first);
  CHECK_EQ(warm.second, 40 + 12);
  // a stop id mid-round ends the round on the device, so the cached history is the delivered tokens and the
  // next turn (prompt + delivered + the stop id + a new message) continues it with the same tokens
  sched::SchedulerOptions o;
  o.prefix_cache_min_tokens = 8;
  Rig rig(8, 4, FakeConfig(), o);
  Rig plain(0);
  const Outcome ref = run(plain, make_request(40, 30));
  Request a = make_request(40, 30);
  a.tenant = "t1";
  a.sampling.stop_ids = {ref.tokens[5]};
  const Outcome sa = run(rig, a);
  CHECK_EQ(sa.tokens.size(), 5u);
  Request b;
  b.prompt = a.prompt;
  b.prompt.insert(b.prompt.end(), sa.tokens.begin(), sa.tokens.end());
  b.prompt.push_back(ref.tokens[5]);
  for (int i = 0; i < 9; ++i) b.prompt.push_back(600 + i);
  b.sampling.temperature = 0.0f;
  b.sampling.max_tokens = 7;
  b.tenant = "t1";
  auto hb = rig.engine->submit(b);
  auto eb = drain(*hb->events);
  CHECK(tokens_of(eb) == run(plain, b).tokens);
  CHECK_EQ(eb.back().usage.cached_prompt_tokens, 45);
  CHECK_EQ(rig.log->errors, 0);
}

TEST(spec_auto_explores_longer_drafts_after_request_reset) {
  // Warm latencies survive a request boundary, but the new request has no acceptance samples.
  const double latency[] = {8.3, 16.9, 21.7, 23.1};
  for (bool predictable : {false, true}) {
    sched::AdaptSpec controller;
    controller.init(3);
    controller.on_request(1);
    for (int k = 0; k <= 3; ++k)
      for (int i = 0; i < 2; ++i) controller.observe_latency(k, latency[k]);
    for (int i = 0; i < sched::AdaptSpec::kExploreEvery; ++i) controller.choose_k(3);
    controller.observe_spec(1, 1, latency[1]);
    CHECK(controller.next_probe_step > sched::AdaptSpec::kExploreEvery);
    CHECK_EQ(controller.q_obs[0], 1);
    controller.on_request(2);
    CHECK_EQ(controller.next_probe_step, sched::AdaptSpec::kExploreEvery);
    CHECK_EQ(controller.req_steps, 0);
    CHECK_EQ(controller.q_obs[0], 0);
    int tokens = 0, probes = 0;
    double elapsed = 0;
    while (tokens < 256) {
      const int k = controller.choose_k(255 - tokens);
      elapsed += latency[k];
      if (k == 0) {
        controller.observe_latency(0, latency[0]);
        ++tokens;
      } else {
        ++probes;
        const int committed = predictable && probes % 10 != 0 ? k + 1 : 1;
        controller.observe_spec(k, committed, latency[k]);
        tokens += committed;
      }
    }
    if (predictable) {
      CHECK(elapsed < 256 * latency[0]);
    } else {
      CHECK_EQ(controller.lat_obs[2] + controller.lat_obs[3], 4);
      CHECK_EQ(probes, 4);
    }
  }
}

TEST(spec_auto_third_probe_respects_cap) {
  sched::AdaptSpec c;
  c.init(3);
  c.on_request(1);
  const double cold[] = {11.0, 14.1, 18.2, 26.0};
  for (int k = 0; k <= 3; ++k)
    for (int i = 0; i < 2; ++i) c.observe_latency(k, cold[k]);
  // Freeze acceptance at its priors, with evidence for the second position only.
  c.q_obs[0] = c.q_obs[1] = 2;
  CHECK_EQ(c.best_k(3), 1);
  for (int i = 1; i < 2 * c.kExploreEvery; ++i)
    CHECK_EQ(c.choose_k(3), i == c.kExploreEvery ? 2 : 1);
  auto capped = c;
  CHECK_EQ(capped.choose_k(2), 2);
  auto seen = c;
  seen.q_obs[2] = 1;
  CHECK_EQ(seen.choose_k(3), 2);
  CHECK_EQ(c.choose_k(3), 3);
}

TEST(spec_auto_reprices_cold_third_draft) {
  // Preserve latency estimates across requests. K=1 wins at the initial
  // acceptance priors, but K=3 is cheaper once its graphs are warm.
  for (int second : {0, 55}) {
    sched::AdaptSpec c;
    c.init(3);
    const double cold[] = {11.0, 14.1, 18.2, 26.0};
    const double warm[] = {11.0, 14.1, 18.2, 15.4};
    for (int k = 0; k <= 3; ++k)
      for (int i = 0; i < 2; ++i) c.observe_latency(k, cold[k]);
    const int accept_pct[] = {65, second, 90};
    uint32_t state = 1;
    int counts[4] = {};
    for (int request = 1; request <= 10; ++request) {
      c.on_request(request);
      int tokens = 0;
      while (tokens < 256) {
        const int k = c.choose_k(255 - tokens);
        REQUIRE(k >= 0 && k <= 3 && k < 256 - tokens);
        ++counts[k];
        int accepted = 0;
        // Draw the same conditional acceptance trace regardless of chosen depth.
        for (int j = 0; j < 3; ++j) {
          state = state * 1664525u + 1013904223u;
          if (accepted == j && j < k && static_cast<int>((state >> 16) % 100) < accept_pct[j]) ++accepted;
        }
        if (k)
          c.observe_spec(k, accepted + 1, warm[k]);
        else
          c.observe_latency(0, warm[0]);
        tokens += accepted + 1;
      }
    }
    CHECK(counts[2] > 0);
    if (second == 0)
      CHECK_EQ(counts[3], 0);
    else
      CHECK(c.lat_ms[3] < warm[2]);
  }
}

TEST(spec_auto_recovers_from_capture_and_slow_first_draft) {
  // K=3 wins at full acceptance, even when K=1 alone loses to plain decode.
  for (double first_ms : {14.0, 22.0}) {
    for (bool accept : {false, true}) {
      sched::AdaptSpec controller;
      controller.init(3);
      controller.on_request(1);
      int counts[4] = {};
      const double latency[] = {10.0, first_ms, 24.0, 26.0};
      for (int step = 0; step < 400; ++step) {
        const int k = controller.choose_k(3);
        const bool capture = k >= 2 && counts[k] == 0;
        ++counts[k];
        if (k == 0)
          controller.observe_latency(0, latency[0]);
        else
          controller.observe_spec(k, accept ? k + 1 : 1, capture ? 80.0 : latency[k]);
      }
      if (accept) {
        CHECK(counts[3] > 300);
      } else {
        CHECK(counts[0] > 380);
        CHECK_EQ(counts[2] + counts[3], 0);
      }
    }
  }
}
