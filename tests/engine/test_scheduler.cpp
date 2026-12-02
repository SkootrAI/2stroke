// sched::Scheduler on the fake runner: the engine.h streaming contract, admission and KV accounting,
// stop rules, context caps, cancellation, prefill/decode interleaving, the prefix cache, seeds,
// logprobs and shutdown.
#include <atomic>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "core/test.h"
#include "core/timer.h"
#include "engine/fake_runner.h"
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
  explicit Rig(FakeConfig c = FakeConfig(), sched::SchedulerOptions o = sched::SchedulerOptions()) {
    o.info.id = "fake";
    o.info.vocab_size = 200058;
    o.info.end_of_turn = kEot;
    if (o.info.max_context == 0) o.info.max_context = c.max_context;
    engine = std::make_unique<sched::Scheduler>(std::make_unique<FakeRunner>(c, log), o);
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

// Checks the contract shape: tokens, then exactly one terminal event, all for the same request.
void check_shape(const std::vector<Event>& ev, RequestId id) {
  CHECK(!ev.empty());
  for (size_t i = 0; i + 1 < ev.size(); ++i) {
    CHECK(ev[i].type == Event::Type::kToken);
    CHECK_EQ(ev[i].request, id);
  }
  CHECK(ev.back().terminal());
  CHECK_EQ(ev.back().request, id);
}

}  // namespace

TEST(sched_max_tokens_and_usage) {
  Rig rig;
  auto h = rig.engine->submit(make_request(20, 9));
  CHECK_OK(h.status());
  auto ev = drain(*h->events);
  check_shape(ev, h->id);
  CHECK_EQ(tokens_of(ev).size(), 9u);
  const Event& f = ev.back();
  CHECK(f.type == Event::Type::kFinished);
  CHECK(f.finish_reason == FinishReason::kLength);
  CHECK_EQ(f.usage.prompt_tokens, 20);
  CHECK_EQ(f.usage.completion_tokens, 9);
  CHECK_GE(f.usage.total_ms, f.usage.time_to_first_token_ms);
  CHECK(h->events->drained());
  CHECK_EQ(rig.log->errors, 0);
}

TEST(sched_stop_ids_and_eot) {
  Rig rig;
  auto h0 = rig.engine->submit(make_request(12, 10));
  auto ref = tokens_of(drain(*h0->events));
  CHECK_EQ(ref.size(), 10u);
  // stop id = the 4th token: 3 tokens delivered, the stop id itself is not
  Request r = make_request(12, 10);
  r.sampling.stop_ids = {ref[3]};
  auto h1 = rig.engine->submit(r);
  auto ev = drain(*h1->events);
  CHECK_EQ(tokens_of(ev).size(), 3u);
  CHECK(ev.back().finish_reason == FinishReason::kStop);
  CHECK_EQ(ev.back().stop_token, ref[3]);
  // end of turn: a prompt ending in the trigger id samples eot first
  Request e = make_request(5, 10);
  e.prompt.push_back(7);
  auto h2 = rig.engine->submit(e);
  auto ev2 = drain(*h2->events);
  CHECK_EQ(ev2.size(), 1u);
  CHECK(ev2.back().finish_reason == FinishReason::kStop);
  CHECK_EQ(ev2.back().stop_token, kEot);
  // ignore_eos: eot is delivered as a token
  e.sampling.ignore_eos = true;
  e.sampling.max_tokens = 3;
  auto h3 = rig.engine->submit(e);
  auto t3 = tokens_of(drain(*h3->events));
  CHECK_EQ(t3.size(), 3u);
  CHECK_EQ(t3[0], kEot);
}

TEST(sched_context_cap) {
  Rig rig;
  Request r = make_request(10, 100);
  r.max_context = 25;
  auto h = rig.engine->submit(r);
  CHECK_OK(h.status());
  auto ev = drain(*h->events);
  CHECK_EQ(tokens_of(ev).size(), 15u);  // prompt + generated = 25
  CHECK(ev.back().finish_reason == FinishReason::kContextLimit);
  // reservation: the smaller of the cap and prompt + max_tokens
  CHECK_EQ(sched::Scheduler::reserved_context(10, 100, 25), 25);
  CHECK_EQ(sched::Scheduler::reserved_context(10, 5, 25), 15);
  CHECK_EQ(sched::Scheduler::reserved_context(10, 1 << 30, 32768), 32768);
  auto log = rig.log->snapshot();
  CHECK_EQ(log.front(), std::string("add 0 25"));
  CHECK_EQ(rig.log->errors, 0);
}

TEST(sched_submit_rejects) {
  Rig rig;
  CHECK(rig.engine->submit(Request{}).status().code() == StatusCode::kInvalidArgument);
  Request big = make_request(30, 10);
  big.max_context = 30;  // prompt == cap: no room for one token
  CHECK(rig.engine->submit(big).status().code() == StatusCode::kInvalidArgument);
  Request bias = make_request(5, 5);
  bias.sampling.logit_bias = {{3, 1.0f}};
  CHECK(rig.engine->submit(bias).status().code() == StatusCode::kInvalidArgument);
  Request img = make_request(5, 5);
  img.images.resize(1);
  CHECK(rig.engine->submit(img).status().code() == StatusCode::kInvalidArgument);
  Request id = make_request(5, 5);
  id.prompt[2] = 200058;
  CHECK(rig.engine->submit(id).status().code() == StatusCode::kInvalidArgument);
  Request temp = make_request(5, 5);
  temp.sampling.temperature = -1.0f;
  CHECK(rig.engine->submit(temp).status().code() == StatusCode::kInvalidArgument);
  // a reservation larger than the whole pool can never run
  FakeConfig small;
  small.blocks = ts::test_engine::fake_blocks_for_cap(1000);
  Rig rig2(small);
  CHECK(rig2.engine->submit(make_request(10, 2000)).status().code() == StatusCode::kInvalidArgument);
  {
    auto fits = rig2.engine->submit(make_request(10, 900));
    CHECK_OK(fits.status());
  }
}

TEST(sched_on_event_callback_and_cancel_from_callback) {
  Rig rig;
  std::mutex mu;
  std::vector<Event> got;
  std::atomic<bool> done{false};
  Request r = make_request(10, 1000);
  RequestId id = 0;
  std::atomic<RequestId> aid{0};
  r.on_event = [&](const Event& e) {
    std::lock_guard<std::mutex> l(mu);
    got.push_back(e);
    if (got.size() == 5) {
      // The first events can come before submit() has returned the id.
      Timer w;
      while (aid == 0 && w.elapsed_ms() < 5000) std::this_thread::yield();
      rig.engine->cancel(aid.load());
    }
    if (e.terminal()) done = true;
  };
  auto h = rig.engine->submit(r);
  CHECK_OK(h.status());
  CHECK(h->events == nullptr);
  id = h->id;
  aid = id;
  Timer t;
  while (!done && t.elapsed_ms() < 5000) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  std::lock_guard<std::mutex> l(mu);
  check_shape(got, id);
  CHECK(got.back().finish_reason == FinishReason::kCancelled);
  CHECK_LE(got.size(), 8u);  // cancelled within a step or two
}

TEST(sched_cancel_frees_slot_and_blocks) {
  FakeConfig c;
  c.decode_ms = 2.0;
  c.blocks = ts::test_engine::fake_blocks_for_cap(2000);  // room for one request of this size
  sched::SchedulerOptions o;
  o.prefix_cache = false;
  Rig rig(c, o);
  auto a = rig.engine->submit(make_request(100, 1800, 1));
  auto b = rig.engine->submit(make_request(100, 1800, 2));
  CHECK_OK(a.status());
  CHECK_OK(b.status());
  // a runs; b waits for blocks
  Event e;
  CHECK(a->events->pop(&e, 2000));
  CHECK(e.type == Event::Type::kToken);
  CHECK_EQ(b->events->size(), 0u);
  CHECK_EQ(rig.engine->stats().queued_requests, 1);
  rig.engine->cancel(*a);
  auto ea = drain(*a->events);
  CHECK(ea.back().finish_reason == FinishReason::kCancelled);
  // b starts promptly once a's blocks are back
  CHECK(b->events->pop(&e, 2000));
  CHECK(e.type == Event::Type::kToken);
  rig.engine->cancel(*b);
  drain(*b->events);
  // cancelling unknown or finished ids is a no-op
  rig.engine->cancel(*a);
  rig.engine->cancel(RequestId{987654});
  CHECK_EQ(rig.log->errors, 0);
  CHECK_LE(rig.log->max_blocks_used, c.blocks);
}

TEST(sched_cancel_queued) {
  FakeConfig c;
  c.decode_ms = 1.0;
  sched::SchedulerOptions o;
  o.max_seqs = 1;
  Rig rig(c, o);
  auto a = rig.engine->submit(make_request(10, 200));
  auto b = rig.engine->submit(make_request(10, 200));
  rig.engine->cancel(*b);
  auto eb = drain(*b->events);
  CHECK_EQ(eb.size(), 1u);
  CHECK(eb.back().finish_reason == FinishReason::kCancelled);
  CHECK_EQ(eb.back().usage.completion_tokens, 0);
  auto ea = drain(*a->events);
  CHECK(ea.back().finish_reason == FinishReason::kLength);
}

TEST(sched_admission_never_exceeds_kv) {
  FakeConfig c;
  c.decode_ms = 0.2;
  c.blocks = 3 * ts::test_engine::fake_blocks_for_cap(600);
  sched::SchedulerOptions o;
  o.prefix_cache = false;
  Rig rig(c, o);
  std::vector<RequestHandle> hs;
  for (int i = 0; i < 24; ++i) {
    auto h = rig.engine->submit(make_request(50 + i * 10, 300 + i * 5, i));
    CHECK_OK(h.status());
    hs.push_back(*h);
  }
  for (int i = 0; i < 24; ++i) {
    auto ev = drain(*hs[i].events, 20000);
    check_shape(ev, hs[i].id);
    CHECK(ev.back().finish_reason == FinishReason::kLength);
    CHECK_EQ(static_cast<int>(tokens_of(ev).size()), 300 + i * 5);
  }
  CHECK_EQ(rig.log->errors, 0);
  CHECK_LE(rig.log->max_blocks_used, c.blocks);
  // The worker publishes its numbers after it has delivered the last event.
  EngineStats s = rig.engine->stats();
  for (Timer w; (s.active_requests != 0 || s.kv_blocks_used != 0) && w.elapsed_ms() < 5000; s = rig.engine->stats())
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  CHECK_EQ(s.total_requests, 24u);
  CHECK_EQ(s.active_requests, 0);
  CHECK_EQ(s.kv_blocks_used, 0);
}

TEST(sched_chunked_prefill_interleaves_with_decode) {
  FakeConfig c;
  c.decode_ms = 0.5;
  c.chunk = 256;
  sched::SchedulerOptions o;
  o.prefill_budget = 128;
  Rig rig(c, o);
  auto a = rig.engine->submit(make_request(20, 400, 1));
  Event e;
  CHECK(a->events->pop(&e, 2000));  // a is decoding
  auto b = rig.engine->submit(make_request(3000, 5, 2));
  auto eb = drain(*b->events);
  CHECK(eb.back().finish_reason == FinishReason::kLength);
  auto ea = drain(*a->events);
  CHECK(ea.back().finish_reason == FinishReason::kLength);
  // b's prompt went in slices of the budget, with a decode step after every slice
  auto log = rig.log->snapshot();
  int slices = 0, max_gap = 0, gap = 0;
  bool seen = false;
  for (const std::string& op : log) {
    if (op.rfind("pf 1 ", 0) == 0) {
      ++slices;
      ++gap;
      seen = true;
      CHECK_LE(std::stoi(op.substr(5)), 128);
    } else if (op.rfind("dec", 0) == 0 && seen) {
      max_gap = std::max(max_gap, gap);
      gap = 0;
    }
  }
  CHECK_GE(slices, 3000 / 128);
  CHECK_LE(max_gap, 1);
  CHECK_EQ(rig.log->errors, 0);
}

TEST(sched_full_chunks_without_decoders) {
  FakeConfig c;
  c.chunk = 256;
  sched::SchedulerOptions o;
  o.prefill_budget = 64;
  Rig rig(c, o);
  auto h = rig.engine->submit(make_request(1000, 2));
  drain(*h->events);
  auto log = rig.log->snapshot();
  CHECK_EQ(log[1], std::string("pf 0 256 0"));
}

TEST(sched_repetition_penalty_prefills_in_one_call) {
  FakeConfig c;
  c.chunk = 256;
  Rig rig(c);
  Request r = make_request(1000, 2);
  r.sampling.repetition_penalty = 1.1f;
  auto h = rig.engine->submit(r);
  drain(*h->events);
  auto log = rig.log->snapshot();
  CHECK_EQ(log[1], std::string("pf 0 1000 1"));
}

TEST(sched_prefix_cache_continues_idle_sequence) {
  auto run = [](bool cache) {
    sched::SchedulerOptions o;
    o.prefix_cache = cache;
    o.prefix_cache_min_tokens = 8;
    Rig rig(FakeConfig(), o);
    Request a = make_request(40, 12);
    a.max_context = 4096;
    a.tenant = "t1";
    auto ha = rig.engine->submit(a);
    auto ta = tokens_of(drain(*ha->events));
    // turn 2: the whole history (prompt + every token but the last) plus a new user message
    Request b;
    b.prompt = a.prompt;
    b.prompt.insert(b.prompt.end(), ta.begin(), ta.end());
    for (int i = 0; i < 9; ++i) b.prompt.push_back(500 + i);
    b.sampling.temperature = 0.0f;
    b.sampling.max_tokens = 6;
    b.tenant = "t1";
    auto hb = rig.engine->submit(b);
    auto eb = drain(*hb->events);
    return std::make_pair(tokens_of(eb), eb.back().usage);
  };
  auto cold = run(false);
  auto warm = run(true);
  CHECK(cold.first == warm.first);
  CHECK_EQ(cold.second.cached_prompt_tokens, 0);
  // history = 40 prompt + 11 fed generated tokens; the 12th sampled token was never fed, so the
  // continuation starts with it
  CHECK_EQ(warm.second.cached_prompt_tokens, 51);
  CHECK_EQ(warm.second.prompt_tokens, 40 + 12 + 9);
}

TEST(sched_prefix_cache_skips_seeded_and_mismatch) {
  sched::SchedulerOptions o;
  o.prefix_cache_min_tokens = 8;
  Rig rig(FakeConfig(), o);
  Request a = make_request(40, 4);
  a.tenant = "t1";
  auto ta = tokens_of(drain(*rig.engine->submit(a)->events));
  Request b;
  b.tenant = "t1";
  b.prompt = a.prompt;
  b.prompt.insert(b.prompt.end(), ta.begin(), ta.end());
  b.prompt.push_back(900);
  b.sampling.max_tokens = 3;
  b.sampling.temperature = 0.7f;
  b.sampling.has_seed = true;
  b.sampling.seed = 5;
  auto eb = drain(*rig.engine->submit(b)->events);
  CHECK_EQ(eb.back().usage.cached_prompt_tokens, 0);
  // a different prefix
  Request c = make_request(60, 3, 9);
  c.tenant = "t1";
  auto ec = drain(*rig.engine->submit(c)->events);
  CHECK_EQ(ec.back().usage.cached_prompt_tokens, 0);
  CHECK_EQ(rig.log->errors, 0);
}

TEST(sched_prefix_cache_evicted_for_room) {
  FakeConfig c;
  c.blocks = ts::test_engine::fake_blocks_for_cap(3000);
  sched::SchedulerOptions o;
  o.prefix_cache_min_tokens = 8;
  Rig rig(c, o);
  Request a = make_request(100, 2000);
  a.tenant = "t1";
  drain(*rig.engine->submit(a)->events);  // leaves an idle sequence
  // (stats are published after the iteration that delivered the terminal event)
  Timer wait;
  while (rig.engine->stats().prefix_cache_sequences != 1 && wait.elapsed_ms() < 2000) std::this_thread::yield();
  CHECK_EQ(rig.engine->stats().prefix_cache_sequences, 1);
  Request b = make_request(100, 2500, 3);
  b.tenant = "t1";
  auto ev = drain(*rig.engine->submit(b)->events);
  CHECK(ev.back().finish_reason == FinishReason::kLength);
  while (rig.engine->stats().prefix_cache_evictions != 1u && wait.elapsed_ms() < 4000) std::this_thread::yield();
  CHECK_EQ(rig.engine->stats().prefix_cache_evictions, 1u);
  CHECK_EQ(rig.log->errors, 0);
}

TEST(sched_seeded_sampling_reproducible) {
  Rig rig;
  auto run = [&](uint64_t seed) {
    Request r = make_request(30, 20);
    r.sampling.temperature = 0.8f;
    r.sampling.has_seed = true;
    r.sampling.seed = seed;
    return tokens_of(drain(*rig.engine->submit(r)->events));
  };
  auto a = run(11), b = run(11), c = run(12);
  CHECK(a == b);
  CHECK(a != c);
}

TEST(sched_logprobs) {
  Rig rig;
  Request r = make_request(10, 4);
  r.sampling.logprobs = true;
  r.sampling.top_logprobs = 3;
  auto ev = drain(*rig.engine->submit(r)->events);
  CHECK_EQ(tokens_of(ev).size(), 4u);
  for (size_t i = 0; i + 1 < ev.size(); ++i) {
    CHECK_NEAR(ev[i].logprob, -0.25f, 1e-6);
    CHECK_EQ(ev[i].top_logprobs.size(), 3u);
    CHECK_EQ(ev[i].top_logprobs[0].id, ev[i].token);
  }
}

TEST(sched_batches_capped_and_rotated) {
  FakeConfig c;
  c.max_seqs = 12;
  c.max_batch = 4;
  sched::SchedulerOptions o;
  o.max_seqs = 12;
  Rig rig(c, o);
  std::vector<RequestHandle> hs;
  for (int i = 0; i < 12; ++i) hs.push_back(*rig.engine->submit(make_request(10, 50, i)));
  for (auto& h : hs) CHECK_EQ(tokens_of(drain(*h.events)).size(), 50u);
  CHECK_EQ(rig.log->max_rows, 4);
  CHECK_EQ(rig.log->errors, 0);
}

TEST(sched_concurrent_submitters) {
  FakeConfig c;
  c.decode_ms = 0.1;
  sched::SchedulerOptions o;
  o.max_seqs = 8;
  Rig rig(c, o);
  std::atomic<int> ok{0};
  std::vector<std::thread> th;
  for (int t = 0; t < 8; ++t)
    th.emplace_back([&, t] {
      for (int i = 0; i < 6; ++i) {
        auto h = rig.engine->submit(make_request(20 + t, 15 + i, t * 10 + i));
        if (!h.is_ok()) continue;
        if (i == 3) rig.engine->cancel(*h);
        auto ev = drain(*h->events);
        if (!ev.empty() && ev.back().terminal()) ok++;
      }
    });
  for (auto& x : th) x.join();
  CHECK_EQ(ok.load(), 48);
  CHECK_EQ(rig.log->errors, 0);
}

TEST(sched_shutdown_ends_everything) {
  FakeConfig c;
  c.decode_ms = 2.0;
  sched::SchedulerOptions o;
  o.max_seqs = 2;
  Rig rig(c, o);
  std::vector<RequestHandle> hs;
  for (int i = 0; i < 5; ++i) hs.push_back(*rig.engine->submit(make_request(10, 10000, i)));
  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  rig.engine->shutdown();
  rig.engine->shutdown();
  for (auto& h : hs) {
    auto ev = drain(*h.events, 2000);
    check_shape(ev, h.id);
    CHECK(ev.back().finish_reason == FinishReason::kCancelled);
  }
  CHECK(rig.engine->submit(make_request(5, 5)).status().code() == StatusCode::kUnavailable);
}

// ---- constrained decoding and images (the scheduler side of the hooks) ------------------------------

namespace {

constexpr int kFakeMaskWords = 6252;

// Allows exactly one id per step from a script; `reject_at` >= 0 makes advance() fail at that step.
class ScriptConstraint final : public sched::TokenConstraint {
 public:
  ScriptConstraint(std::vector<TokenId> script, int reject_at) : script_(std::move(script)), reject_at_(reject_at) {}
  Status fill_mask(uint32_t* mask, size_t words) override {
    std::fill(mask, mask + words, 0u);
    if (step_ >= script_.size()) return internal_error("script exhausted");
    const TokenId id = script_[step_];
    mask[static_cast<size_t>(id) >> 5] |= 1u << (id & 31);
    return Status::ok();
  }
  Status advance(TokenId id) override {
    if (static_cast<int>(step_) == reject_at_ || step_ >= script_.size() || id != script_[step_])
      return invalid_argument("id %d is not allowed", id);
    ++step_;
    return Status::ok();
  }

 private:
  std::vector<TokenId> script_;
  int reject_at_;
  size_t step_ = 0;
};

sched::SchedulerOptions constrained_options(std::atomic<int>* built) {
  sched::SchedulerOptions o;
  o.make_constraint = [built](const ConstraintSpec& spec) -> Result<std::unique_ptr<sched::TokenConstraint>> {
    if (spec.json_schema == "bad") return invalid_argument("constrain: unsupported keyword 'not'");
    built->fetch_add(1);
    const int reject = spec.schema_name == "reject2" ? 2 : -1;
    return std::unique_ptr<sched::TokenConstraint>(new ScriptConstraint({500, 501, 502, kEot}, reject));
  };
  return o;
}

}  // namespace

TEST(sched_constraint_masks_every_sample) {
  FakeConfig c;
  c.mask_words = kFakeMaskWords;
  std::atomic<int> built{0};
  Rig rig(c, constrained_options(&built));
  // The unconstrained stream alone, then next to a constrained one: same tokens.
  auto solo = tokens_of(drain(*rig.engine->submit(make_request(20, 12, 3))->events));
  Request cr = make_request(15, 50, 4);
  cr.constraint.kind = ConstraintSpec::Kind::kJsonObject;
  auto hc = rig.engine->submit(cr);
  CHECK_OK(hc.status());
  auto hu = rig.engine->submit(make_request(20, 12, 3));
  auto evc = drain(*hc->events);
  auto evu = drain(*hu->events);
  check_shape(evc, hc->id);
  // The first id comes from the prefill's sample, so it is masked too; the script ends with eot.
  CHECK(tokens_of(evc) == std::vector<TokenId>({500, 501, 502}));
  CHECK(evc.back().finish_reason == FinishReason::kStop);
  CHECK_EQ(evc.back().stop_token, kEot);
  CHECK(tokens_of(evu) == solo);
  CHECK_EQ(built.load(), 1);
  int mask_ops = 0;
  for (const auto& op : rig.log->snapshot()) mask_ops += op.compare(0, 5, "mask ") == 0;
  CHECK_EQ(mask_ops, 4);  // one per constrained sample (prefill + 3 decode steps)
  CHECK_EQ(rig.log->errors, 0);
}

TEST(sched_constraint_rejections) {
  FakeConfig c;
  c.mask_words = kFakeMaskWords;
  std::atomic<int> built{0};
  Rig rig(c, constrained_options(&built));
  // A schema the factory cannot compile fails at submit with its message.
  Request bad = make_request(10, 10);
  bad.constraint.kind = ConstraintSpec::Kind::kJsonSchema;
  bad.constraint.json_schema = "bad";
  auto hb = rig.engine->submit(bad);
  CHECK(hb.status().code() == StatusCode::kInvalidArgument);
  CHECK(hb.status().message().find("'not'") != std::string::npos);
  // advance() rejecting a sampled id ends the request with kError after the tokens before it.
  Request r = make_request(10, 10);
  r.constraint.kind = ConstraintSpec::Kind::kJsonSchema;
  r.constraint.schema_name = "reject2";
  auto h = rig.engine->submit(r);
  CHECK_OK(h.status());
  auto ev = drain(*h->events);
  check_shape(ev, h->id);
  CHECK(tokens_of(ev) == std::vector<TokenId>({500, 501}));
  CHECK(ev.back().type == Event::Type::kError);
  CHECK(ev.back().error.code() == StatusCode::kInternal);
  // The slot was freed: the next request runs.
  CHECK_EQ(tokens_of(drain(*rig.engine->submit(make_request(10, 5))->events)).size(), 5u);
  // An engine without a factory, or whose runner has no masks, rejects constrained requests.
  Rig plain;
  Request j = make_request(10, 10);
  j.constraint.kind = ConstraintSpec::Kind::kJsonObject;
  CHECK(plain.engine->submit(j).status().code() == StatusCode::kInvalidArgument);
  Rig nomask(FakeConfig(), constrained_options(&built));
  CHECK(nomask.engine->submit(j).status().code() == StatusCode::kInvalidArgument);
}

TEST(sched_images_reach_the_runner) {
  FakeConfig c;
  c.images = true;
  sched::SchedulerOptions o;
  o.info.supports_images = true;
  std::atomic<int> checked{0};
  o.check_request = [&checked](const Request& r) -> Status {
    checked++;
    if (r.images.size() > 1) return invalid_argument("one image at most");
    return Status::ok();
  };
  Rig rig(c, o);
  Request r = make_request(300, 4);
  vision::Image img;
  img.width = 2;
  img.height = 2;
  img.rgb.assign(12, 0);
  r.images.push_back(img);
  auto h = rig.engine->submit(r);
  CHECK_OK(h.status());
  CHECK_EQ(tokens_of(drain(*h->events)).size(), 4u);
  r.images.push_back(img);
  CHECK(rig.engine->submit(r).status().code() == StatusCode::kInvalidArgument);
  CHECK_EQ(checked.load(), 2);
  auto log = rig.log->snapshot();
  // admission, then the images, then the prefill
  CHECK(log.size() >= 3);
  CHECK_EQ(log[0].substr(0, 4), std::string("add "));
  CHECK_EQ(log[1], std::string("img 0 1 300"));
  CHECK_EQ(log[2].substr(0, 3), std::string("pf "));
  // A request without a tenant leaves no cached prefix: the finished sequence was removed.
  bool removed = false;
  for (const auto& op : log) removed = removed || op == "rm 0";
  CHECK(removed);
  CHECK_EQ(rig.log->errors, 0);
}
