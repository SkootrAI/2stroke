// lm::create_lm_engine and the constraint factory: the scheduler on the core, end to end on the host.
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "constrain/test_util.h"
#include "core/env.h"
#include "core/log.h"
#include "core/timer.h"
#include "lm/lm_engine.h"
#include "lm/lm_runner.h"
#include "lm/rig.h"
#include "server/json.h"

using namespace ts;
using namespace ts::test_lm;
using engine::Event;
using engine::Request;

namespace {

struct EngineRig {
  std::unique_ptr<backend::host::HostDevice> dev = backend::host::create_host_device(host_options());
  std::shared_ptr<FakeProbe> probe = std::make_shared<FakeProbe>();
  FakeModelConfig cfg;
  std::unique_ptr<engine::Engine> e;

  explicit EngineRig(FakeModelConfig c = FakeModelConfig(), lm::LmEngineOptions o = lm::LmEngineOptions()) : cfg(resolved(std::move(c))) {
    if (o.core.stream_recycle < 0) o.core.stream_recycle = 5;
    if (o.scheduler.info.end_of_turn < 0) o.scheduler.info.end_of_turn = cfg.eot;
    o.scheduler.prefix_cache_min_tokens = 8;
    auto r = lm::create_lm_engine(*dev, fake_model(cfg, probe), o);
    REQUIRE_OK(r.status());
    e = std::move(r).value();
  }
  bool idle() {
    Timer t;
    while (t.elapsed_ms() < 20000) {
      const engine::EngineStats s = e->stats();
      if (s.kv_blocks_total > 0 && s.kv_blocks_used == 0 && s.active_requests == 0 && s.queued_requests == 0) return true;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return false;
  }
  bool clean() const { return probe->violations == 0 && dev->violations() == 0; }
};

Request request(const Hist& p, int max_tokens, const std::string& tenant = "") {
  Request r;
  r.prompt = p;
  r.sampling.temperature = 0.0f;
  r.sampling.max_tokens = max_tokens;
  r.tenant = tenant;
  return r;
}

struct Out {
  Hist tokens;
  Event last;
};
Out collect(engine::EventQueue& q) {
  Out o;
  Timer t;
  Event ev;
  while (t.elapsed_ms() < 60000) {
    if (!q.pop(&ev, 50)) continue;
    if (ev.type == Event::Type::kToken) o.tokens.push_back(ev.token);
    if (!ev.terminal()) continue;
    o.last = ev;
    return o;
  }
  o.last.type = Event::Type::kError;
  o.last.error = internal_error("timeout");
  return o;
}
Out run(engine::Engine& e, const Request& r) {
  auto h = e.submit(r);
  REQUIRE_OK(h.status());
  return collect(*h->events);
}
// The greedy continuation of a prompt.
Hist expected(Hist h, int n, const FakeModelConfig& c) {
  Hist out;
  for (int i = 0; i < n; ++i) {
    const int32_t t = fake_token(h, c);
    if (t == c.eot) break;
    out.push_back(t);
    h.push_back(t);
  }
  return out;
}

struct Quiet {
  Quiet() { set_log_sink([](LogLevel, const std::string&) {}); }
  ~Quiet() { set_log_sink(nullptr); }
};

}  // namespace

TEST(lm_engine_facts) {
  lm::LmEngineOptions o;
  o.warm_graphs_up_to = 100;
  EngineRig r(FakeModelConfig(), o);
  const engine::ModelInfo& i = r.e->model_info();
  CHECK_EQ(i.id, std::string("fake-lm"));
  CHECK_EQ(i.vocab_size, 1000);  // the ids that can be sampled
  CHECK_EQ(i.max_context, 1024);
  CHECK(!i.supports_images);
  Request bad = request(ids(10), 5);
  bad.prompt[3] = 1000;
  CHECK(!r.e->submit(bad).is_ok());
  const Out out = run(*r.e, request(ids(100), 50));
  CHECK(out.tokens == expected(ids(100), 50, r.cfg));
}

TEST(lm_engine_context_cap_option) {
  lm::LmEngineOptions o;
  o.core.max_context = 128;
  EngineRig r(FakeModelConfig(), o);
  CHECK_EQ(r.e->model_info().max_context, 128);
  CHECK(!r.e->submit(request(ids(128), 5)).is_ok());
  const Out out = run(*r.e, request(ids(100), 1000));
  CHECK_EQ(out.tokens.size(), 28u);
  CHECK(out.last.finish_reason == engine::FinishReason::kContextLimit);
}

// The scheduler's kv_format, part of the prefix key, is the layout's name.
TEST(lm_engine_kv_format_in_the_cache_key) {
  for (bool second : {false, true}) {
    FakeModelConfig c;
    if (second) c.kv = test_layout8(2, 2, 4);
    Rig r(c);
    lm::LmEngineOptions o;
    o.scheduler.spec_tokens = 4;
    auto so = lm::lm_scheduler_options(*r.core, o);
    REQUIRE_OK(so.status());
    CHECK_EQ(so->kv_format, std::string(second ? "test8" : "fp16"));
    CHECK_EQ(so->spec_tokens, 0);
  }
}

TEST(lm_engine_prefix_reuse_gives_the_cold_tokens) {
  FakeModelConfig c;
  c.fixed_bytes = 16;  // an idle sequence keeps its recurrent state too
  EngineRig r(c);
  Request q = request(ids(100), 20, "t1");
  const Out one = run(*r.e, q);
  Request next = q;
  next.prompt.insert(next.prompt.end(), one.tokens.begin(), one.tokens.end());
  for (int id : ids(30, 5)) next.prompt.push_back(id);
  const Out two = run(*r.e, next);
  CHECK_EQ(two.last.usage.cached_prompt_tokens, 119);
  CHECK(two.tokens == expected(next.prompt, 20, r.cfg));
  next.tenant = "t2";
  const Out three = run(*r.e, next);
  CHECK_EQ(three.last.usage.cached_prompt_tokens, 0);
  CHECK(three.tokens == two.tokens);
  CHECK(r.clean());
}

// A hit, a truncated hit and a cold run give the same tokens, on the fake blocks that read the history from the KV.
TEST(lm_engine_truncated_hit_gives_the_cold_tokens) {
  for (bool fixed : {false, true}) {
    FakeModelConfig c;
    c.fixed_bytes = fixed ? 16 : 0;
    EngineRig r(c);
    Request q = request(ids(100), 20, "t1");
    q.stable_prefix = 90;
    const Out one = run(*r.e, q);
    Request next = request(Hist(q.prompt.begin(), q.prompt.begin() + 95), 20, "t1");  // leaves the history inside the old prompt
    for (int id : ids(40, 5)) next.prompt.push_back(id);
    next.stable_prefix = 120;
    const Out two = run(*r.e, next);
    CHECK_EQ(two.last.usage.cached_prompt_tokens, fixed ? 0 : 95);
    CHECK(two.tokens == expected(next.prompt, 20, r.cfg));
    Request third = next;  // a plain extension of the cut sequence
    third.prompt.insert(third.prompt.end(), two.tokens.begin(), two.tokens.end());
    for (int id : ids(10, 6)) third.prompt.push_back(id);
    const Out three = run(*r.e, third);
    CHECK_EQ(three.last.usage.cached_prompt_tokens, 135 + 19);
    CHECK(three.tokens == expected(third.prompt, 20, r.cfg));
    CHECK(r.clean());
  }
}

TEST(lm_engine_32_requests_on_16_slots) {
  EngineRig r;
  std::vector<engine::RequestHandle> hs;
  for (int i = 0; i < 32; ++i) hs.push_back(*r.e->submit(request(ids(20 + i * 11, i), 30 + i)));
  for (int i = 0; i < 32; ++i) {
    const Out o = collect(*hs[static_cast<size_t>(i)].events);
    CHECK(o.tokens == expected(ids(20 + i * 11, i), 30 + i, r.cfg));
  }
  CHECK(r.idle());
  CHECK(r.clean());
}

// The scheduler's sched_admission_never_exceeds_kv, but it waits for the stats, which the scheduler publishes after the
// last event (the original reads them at once and fails now and then; the scenario run leaves it out).
TEST(lm_engine_admission_never_exceeds_kv) {
  lm::LmEngineOptions o;
  o.scheduler.prefix_cache = false;
  o.core.kv_gb = (2 * 3 * 38 + 0.5) * 512 / 1e9;  // two sequences of 608 positions
  EngineRig r(FakeModelConfig(), o);
  std::vector<engine::RequestHandle> hs;
  for (int i = 0; i < 24; ++i) hs.push_back(*r.e->submit(request(ids(50 + i * 10, i), 200 + i * 5)));
  for (int i = 0; i < 24; ++i) {
    const Out out = collect(*hs[static_cast<size_t>(i)].events);
    CHECK(out.tokens == expected(ids(50 + i * 10, i), 200 + i * 5, r.cfg));
  }
  CHECK(r.idle());
  const engine::EngineStats s = r.e->stats();
  CHECK_EQ(s.kv_blocks_total, 2 * 3 * 38);
  CHECK_EQ(s.total_requests, 24u);
  CHECK(r.clean());
}

// ---- constraints ------------------------------------------------------------------------------------

namespace {
FakeModelConfig vocab_config(const constrain::testutil::SynthVocab& v) {
  FakeModelConfig c;
  c.embed_rows = c.sample_rows = static_cast<int>(v.vocab->size()) + 40;
  c.token_base = 0;
  c.token_mod = static_cast<int>(v.vocab->size());
  c.eot = v.ids.end_sampling;
  c.eot_trigger = -1;
  c.ban_ids = {v.ids.content_thinking};
  return c;
}
engine::ReplyFormat reply_of(const constrain::testutil::SynthVocab& v) {
  engine::ReplyFormat f;
  f.end_of_turn = {v.ids.end_sampling};
  f.think_open = v.ids.content_thinking;
  f.think_close = v.ids.end_message;
  f.message_model = v.ids.message_model;
  f.content_text = v.ids.content_text;
  f.invoke_tool_json = v.ids.invoke_tool_json;
  return f;
}
Request json_request(const std::string& schema, int n) {
  Request r = request(ids(20, n), 400);
  for (int32_t& id : r.prompt) id = 30 + id % 90;
  r.constraint.kind = engine::ConstraintSpec::Kind::kJsonSchema;
  r.constraint.json_schema = schema;
  return r;
}
}  // namespace

TEST(lm_engine_constrained_raw_framing) {
  const auto& v = constrain::testutil::synth();
  lm::LmEngineOptions o;
  constrain::Options raw = constrain::testutil::raw_options(v);
  raw.max_whitespace = 0;
  o.scheduler.make_constraint = lm::make_constraint_factory(v.vocab, raw);
  EngineRig r(vocab_config(v), o);
  const std::string schema =
      R"({"type":"object","properties":{"a":{"type":"boolean"},"b":{"enum":["x","yy","zzz"]}},"required":["a","b"],"additionalProperties":false})";
  std::vector<engine::RequestHandle> hs;
  for (int i = 0; i < 8; ++i) hs.push_back(*r.e->submit(i % 2 ? request(Hist(10 + static_cast<size_t>(i), 40), 25) : json_request(schema, i)));
  for (int i = 0; i < 8; ++i) {
    const Out out = collect(*hs[static_cast<size_t>(i)].events);
    REQUIRE(out.last.type == Event::Type::kFinished);
    if (i % 2) {  // a free row next to masked ones
      CHECK(out.tokens == expected(Hist(10 + static_cast<size_t>(i), 40), 25, r.cfg));
      continue;
    }
    CHECK(out.last.finish_reason == engine::FinishReason::kStop);
    CHECK_EQ(out.last.stop_token, v.ids.end_sampling);
    std::string text;
    for (int32_t id : out.tokens) text += v.bytes[static_cast<size_t>(id)];
    CHECK_EQ(constrain::testutil::validate_text(text, schema), std::string());
  }
  CHECK(r.idle());
  CHECK(r.clean());
}

// The framing's control ids are values: a chat framing with other ids than Inkling's.
TEST(lm_engine_constrained_chat_framing_ids_are_values) {
  const auto& v = constrain::testutil::synth();
  lm::LmEngineOptions o;
  o.vocab = v.vocab;
  o.constraint.max_whitespace = 0;
  o.scheduler.info.reply = reply_of(v);
  CHECK_NE(v.ids.content_text, constrain::ControlIds().content_text);
  EngineRig r(vocab_config(v), o);
  Request q = json_request(R"({"enum":["k"]})", 1);
  q.constraint.allow_thinking = false;
  const Out out = run(*r.e, q);
  REQUIRE(out.last.type == Event::Type::kFinished);
  REQUIRE(out.tokens.size() >= 4u);
  CHECK_EQ(out.tokens[0], v.ids.message_model);
  CHECK_EQ(out.tokens[1], v.ids.content_text);
  CHECK_EQ(out.tokens.back(), v.ids.end_message);
}

// The framing is the model's reply format; another model's is refused at start.
TEST(lm_engine_framing_comes_from_the_reply_format) {
  const auto& v = constrain::testutil::synth();
  auto dev = backend::host::create_host_device();
  lm::LmEngineOptions o;
  o.vocab = v.vocab;  // info.reply: the default, Inkling's
  const Status s = lm::create_lm_engine(*dev, fake_model(vocab_config(v), std::make_shared<FakeProbe>()), o).status();
  CHECK(s.message().find("reply format names id") != std::string::npos);
  o.scheduler.info.reply = reply_of(v);
  o.scheduler.info.reply.kind = engine::ReplyFormat::Kind::kInlineThink;
  o.scheduler.info.reply.tool_open = v.ids.invoke_tool_json;
  o.scheduler.info.reply.tool_close = v.ids.content_text;
  EngineRig r(vocab_config(v), o);
  // Inline framing: the answer is the JSON value itself, without another model's message ids.
  Request inl = json_request(R"({"enum":["k"]})", 1);
  inl.constraint.allow_thinking = false;
  const Out out = run(*r.e, inl);
  REQUIRE(out.last.type == Event::Type::kFinished);
  CHECK(out.last.finish_reason == engine::FinishReason::kStop);
  std::string text;
  for (int32_t id : out.tokens) {
    CHECK_NE(id, v.ids.message_model);
    text += v.bytes[static_cast<size_t>(id)];
  }
  CHECK_EQ(constrain::testutil::validate_text(text, R"({"enum":["k"]})"), std::string());
  // Without the ids of the thinking and tool marks it is refused at submit.
  lm::LmEngineOptions no_ids = o;
  no_ids.scheduler.info.reply.think_open = no_ids.scheduler.info.reply.think_close = -1;
  EngineRig r2(vocab_config(v), no_ids);
  CHECK(!r2.e->submit(json_request(R"({"enum":["k"]})", 1)).is_ok());
  Request plain = json_request("", 2);
  plain.constraint = engine::ConstraintSpec();
  plain.sampling.max_tokens = 5;
  CHECK(run(*r.e, plain).last.type == Event::Type::kFinished);
  Rig bare(vocab_config(v));
  o.scheduler.info.end_of_turn = -1;
  CHECK_EQ(lm::lm_scheduler_options(*bare.core, o)->info.end_of_turn, v.ids.end_sampling);
}

TEST(lm_constraint_factory) {
  const auto& v = constrain::testutil::synth();
  constrain::Options f = constrain::testutil::raw_options(v);
  auto none = lm::make_constraint_factory(nullptr, f);
  engine::ConstraintSpec s;
  s.kind = engine::ConstraintSpec::Kind::kJsonObject;
  CHECK(!none(s).is_ok());
  auto make = lm::make_constraint_factory(v.vocab, f);
  s.kind = engine::ConstraintSpec::Kind::kNone;
  CHECK(make(s).status().code() == StatusCode::kInvalidArgument);
  s.kind = engine::ConstraintSpec::Kind::kJsonSchema;
  s.json_schema = R"({"type":"object","patternProperties":{"a":{}}})";
  CHECK(make(s).status().code() == StatusCode::kInvalidArgument);  // refused at submit, with the keyword
  // concurrent, more shapes than the cache keeps; each constraint is its own
  std::vector<std::thread> ts;
  std::atomic<int> ok{0};
  for (int t = 0; t < 4; ++t)
    ts.emplace_back([&, t] {
      for (int i = 0; i < 100; ++i) {
        engine::ConstraintSpec q;
        q.kind = engine::ConstraintSpec::Kind::kJsonSchema;
        q.json_schema = "{\"const\":" + std::to_string((t * 100 + i) % 300) + "}";
        auto c = make(q);
        std::vector<uint32_t> m(v.vocab->mask_words());
        if (c.is_ok() && c.value()->fill_mask(m.data(), m.size()).is_ok()) ok += 1;
      }
    });
  for (auto& t : ts) t.join();
  CHECK_EQ(ok.load(), 400);
}

TEST(lm_engine_refuses_a_vocabulary_larger_than_the_model) {
  const auto& v = constrain::testutil::synth();
  FakeModelConfig c = vocab_config(v);
  c.sample_rows = static_cast<int>(v.vocab->size()) - 40;
  c.token_mod = c.sample_rows;
  auto dev = backend::host::create_host_device();
  lm::LmEngineOptions o;
  o.vocab = v.vocab;
  CHECK(lm::create_lm_engine(*dev, fake_model(c, std::make_shared<FakeProbe>()), o).status().code() == StatusCode::kInvalidArgument);
  CHECK_EQ(dev->live_buffers(), 0u);
}

// ---- failures through the scheduler -------------------------------------------------------------------

// A failed step ends its requests with an error; their sequences are gone and never cached; the next request works.
TEST(lm_engine_failed_step_ends_its_requests) {
  Quiet q;
  for (Op op : {Op::kGraphLaunch, Op::kCopyToHostAsync, Op::kCopyToDeviceAsync}) {
    EngineRig r;
    std::vector<engine::RequestHandle> hs;
    Request a = request(ids(40), 600, "t1");
    hs.push_back(*r.e->submit(a));
    Event first;
    REQUIRE(hs[0].events->pop(&first, 20000));
    r.dev->fail(op, op == Op::kCopyToDeviceAsync ? 1 : 10);  // the upload of the next request's prompt, or a decode step
    hs.push_back(*r.e->submit(request(ids(41, 1), 600, "t1")));
    hs.push_back(*r.e->submit(request(ids(42, 2), 600, "t1")));
    int failed = 0;
    for (auto& h : hs) {
      const Out o = collect(*h.events);
      if (o.last.type == Event::Type::kError) {
        failed += 1;
        CHECK(o.last.error.code() == StatusCode::kDeviceError);
      }
    }
    CHECK_GE(failed, 1);
    const Out o = run(*r.e, request(ids(43, 3), 20));
    CHECK(o.tokens == expected(ids(43, 3), 20, r.cfg));
    // what did not fail finished; a failed one is not in the cache
    CHECK_EQ(r.e->stats().prefix_cache_sequences, 3 - failed);
    CHECK(r.clean());
  }
}

// A lost device: every request ends with an error at once. Nothing waits for room that never comes.
TEST(lm_engine_lost_device_fails_fast) {
  Quiet q;
  EngineRig r;
  std::vector<engine::RequestHandle> hs;
  for (int i = 0; i < 20; ++i) hs.push_back(*r.e->submit(request(ids(40, i), 600)));
  Event first;
  REQUIRE(hs[0].events->pop(&first, 20000));
  r.dev->fail(Op::kExec, 5);
  for (auto& h : hs) CHECK(collect(*h.events).last.type == Event::Type::kError);
  for (int i = 0; i < 3; ++i) {
    const Out o = run(*r.e, request(ids(10), 5));
    CHECK(o.last.type == Event::Type::kError);
    CHECK(o.last.error.code() == StatusCode::kDeviceError);
  }
  CHECK(r.idle());
}

// Clients that cancel, idle conversations that are evicted, device errors in some requests: every request gets its own
// tokens, nothing leaks. TWOSTROKE_SOAK_S runs it for longer.
TEST(lm_engine_soak) {
  Quiet quiet;
  const double seconds = env_double("TWOSTROKE_SOAK_S", 1.0);
  FakeModelConfig c;
  c.fixed_bytes = 0;  // so that sequences can be cut
  c.device_error = [](const Hist& h) { return h[0] == 999 && h.size() > 60 ? uint32_t{model::kErrNonFinite} : 0u; };
  lm::LmEngineOptions o;
  o.core.max_seqs = 12;
  o.core.max_batch = 6;
  o.core.kv_gb = 1500 * 512 / 1e9;  // about 8 full sequences
  o.core.stream_recycle = 50;
  o.scheduler.prefix_cache_headroom = 32;
  o.scheduler.max_queued = 100;
  EngineRig r(c, o);
  std::atomic<int> wrong{0}, done{0}, cancelled{0}, errors{0}, cached{0};
  std::vector<std::thread> clients;
  for (int t = 0; t < 6; ++t)
    clients.emplace_back([&, t] {
      uint64_t x = 88172645463325252ull + static_cast<uint64_t>(t) * 977;
      auto rnd = [&](int n) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        return static_cast<int>(x % static_cast<uint64_t>(n));
      };
      Hist talk;
      Timer clock;
      while (clock.elapsed_s() < seconds) {
        if (talk.size() > 600 || rnd(4) == 0) talk.clear();
        for (int id : ids(1 + rnd(150), rnd(1000))) talk.push_back(id);
        const bool bad = rnd(10) == 0;
        Hist prompt = talk;
        if (bad) prompt[0] = 999;
        const int n = 1 + rnd(60);
        Request req = request(prompt, n, "tenant" + std::to_string(t));
        req.stable_prefix = rnd(2) ? 1 + rnd(static_cast<int>(prompt.size())) : 0;
        auto h = r.e->submit(std::move(req));
        if (!h.is_ok()) {
          wrong += 1;
          continue;
        }
        const bool stop = rnd(5) == 0;
        Out got;
        Event ev;
        int seen = 0;
        const int stop_at = rnd(10);
        while (h->events->pop(&ev, 60000)) {
          if (ev.type == Event::Type::kToken) got.tokens.push_back(ev.token);
          if (ev.terminal()) break;
          if (stop && seen++ == stop_at) r.e->cancel(*h);
        }
        got.last = ev;
        const Hist want = expected(prompt, n, r.cfg);
        const size_t k = got.tokens.size();
        if (k > want.size() || !std::equal(got.tokens.begin(), got.tokens.end(), want.begin())) wrong += 1;
        if (!ev.terminal()) wrong += 1;
        if (ev.type == Event::Type::kError) {
          errors += 1;
          if (!bad) wrong += 1;
          talk.clear();
          continue;
        }
        if (ev.finish_reason == engine::FinishReason::kCancelled) {
          cancelled += 1;
          talk.clear();
          continue;
        }
        if (k != want.size()) wrong += 1;
        cached += ev.usage.cached_prompt_tokens > 0;
        done += 1;
        if (bad)
          talk.clear();
        else
          talk.insert(talk.end(), got.tokens.begin(), got.tokens.begin() + (rnd(2) ? static_cast<long>(got.tokens.size()) : rnd(static_cast<int>(got.tokens.size()) + 1)));
      }
    });
  for (auto& t : clients) t.join();
  CHECK_EQ(wrong.load(), 0);
  CHECK_GT(done.load(), 0);
  CHECK_GT(r.e->stats().prefix_cache_truncations, 0u);
  r.e->shutdown();
  CHECK(r.clean());
  if (seconds > 5)
    std::printf("    soak: %d done, %d cancelled, %d device errors, %d cached, %llu recycles, %llu evictions\n", done.load(),
                cancelled.load(), errors.load(), cached.load(), static_cast<unsigned long long>(r.dev->count(Op::kRecycle)),
                static_cast<unsigned long long>(r.e->stats().prefix_cache_evictions));
}
