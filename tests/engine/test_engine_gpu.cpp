// The real engine (sched::Scheduler over model::Inkling2MiniModel) on the real model file. SKIP without the file or a
// device. The model is loaded once (TWOSTROKE_2SW, default the Q8G file) on device 0 of the visible
// devices (the ctest entry selects the iGPU); every test builds its own engine over it.
//  - interleave: a greedy stream gives the same tokens alone and while a long prompt prefills and joins.
//  - prefix_cache: a continued idle sequence gives the cold run's tokens for the new turn.
//  - seed: a seeded temperature-1 request reproduces itself; another seed differs; in a 2-row batch
//    (printed only, see batch_numerics).
//  - cancel: cancelling mid-prefill and mid-decode returns every KV block.
//  - logprobs: the greedy token is the top-1 alternative, log-probabilities are sorted and <= 0.
//  - stream_rate: one greedy stream's decode rate through the engine (printed).
//  - batch_numerics: one greedy request alone and next to another stream, logprobs compared (printed).
//  - reasoning_off*: hard off: no <|content_thinking|> and a real body, greedy and at 0.7, with a
//    declared tool, next to a thinking row of the same batch, and no ban left on the sequence slot afterwards.
//  - reasoning_budget: budgets 4, 8, 32 and 256: reasoning_tokens <= B and a body after; a forced close where the
//    free run thinks longer than B, and at least one over all cases.
//  - device_error: a request with an id past the vocabulary (let through submit on purpose) fails with the device error
//    word's bit next to a running stream, which keeps its tokens; its sequence is not cached and its slot is clean.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "common.h"
#include "core/test.h"
#include "core/timer.h"
#include "family/inkling2.h"
#include "engine/reasoning_tracker.h"

using namespace ts;
using namespace ts::engine;

namespace {

constexpr TokenId kEos = 200006;

struct Fixture {
  run::Loaded loaded;
  std::string skip;
};

Fixture& fx() {
  static Fixture f;
  static bool done = false;
  if (done) return f;
  done = true;
  const char* env = std::getenv("TWOSTROKE_2SW");
  const std::string path = env && *env ? env : "/srv/models/2stroke/inkling2-mini.2sw";
  if (FILE* fp = std::fopen(path.c_str(), "rb")) {
    std::fclose(fp);
  } else {
    f.skip = "no model file " + path;
    return f;
  }
  model::Inkling2MiniOptions o;
  o.max_seqs = 8;
  o.max_batch = 8;
  o.max_context = 4096;
  o.prefill_chunk = 512;
  o.kv_gb = 2.0;
  Status s = run::load_model(path, 0, o, &f.loaded);
  if (!s.is_ok()) f.skip = s.to_string();
  return f;
}

model::Inkling2MiniModel& the_model() {
  Fixture& f = fx();
  if (!f.skip.empty()) SKIP(f.skip.c_str());
  return *f.loaded.model;
}

std::unique_ptr<Engine> make_engine(bool prefix_cache = true, int prefill_budget = 128) {
  Inkling2MiniEngineOptions eo;
  eo.scheduler.info.id = "test";
  eo.scheduler.info.end_of_turn = kEos;
  // Reply framing ids: hard reasoning off and reasoning budgets need them.
  eo.scheduler.info.message_model = reply_ids::kMessageModel;
  eo.scheduler.info.content_text = reply_ids::kContentText;
  eo.scheduler.info.content_thinking = reply_ids::kContentThinking;
  eo.scheduler.info.end_message = reply_ids::kEndMessage;
  eo.scheduler.max_seqs = 8;
  eo.scheduler.prefill_budget = prefill_budget;
  eo.scheduler.prefix_cache = prefix_cache;
  auto e = create_inkling2_mini_engine(the_model(), eo);
  REQUIRE_OK(e.status());
  return std::move(e).value();
}

// Deterministic "text-like" ids (ordinary BPE range).
std::vector<TokenId> prompt_ids(int n, int salt) {
  std::vector<TokenId> p;
  uint32_t x = 2463534242u + salt * 977u;
  for (int i = 0; i < n; ++i) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    p.push_back(static_cast<TokenId>(300 + x % 30000));
  }
  return p;
}

Request greedy(std::vector<TokenId> prompt, int max_tokens) {
  Request r;
  r.prompt = std::move(prompt);
  r.sampling.temperature = 0.0f;
  r.sampling.max_tokens = max_tokens;
  r.sampling.ignore_eos = true;
  return r;
}

struct Run {
  std::vector<TokenId> tokens;
  std::vector<Event> events;
  Event last;
};

Run drain(const RequestHandle& h, int timeout_ms = 120000) {
  Run r;
  Timer t;
  Event e;
  while (t.elapsed_ms() < timeout_ms) {
    if (!h.events->pop(&e, 100)) continue;
    r.events.push_back(e);
    if (e.type == Event::Type::kToken) r.tokens.push_back(e.token);
    if (e.terminal()) {
      r.last = e;
      break;
    }
  }
  return r;
}

Run run_one(Engine& e, Request r) {
  auto h = e.submit(std::move(r));
  REQUIRE_OK(h.status());
  return drain(*h);
}

int same_prefix(const std::vector<TokenId>& a, const std::vector<TokenId>& b) {
  size_t i = 0;
  while (i < a.size() && i < b.size() && a[i] == b[i]) ++i;
  return static_cast<int>(i);
}

}  // namespace

TEST(engine_gpu_interleave) {
  auto e = make_engine(false, 128);
  const auto pa = prompt_ids(40, 1);
  Run alone = run_one(*e, greedy(pa, 64));
  REQUIRE(alone.last.type == Event::Type::kFinished);
  CHECK_EQ(static_cast<int>(alone.tokens.size()), 64);

  auto ha = e->submit(greedy(pa, 64));
  REQUIRE_OK(ha.status());
  Event first;
  REQUIRE(ha->events->pop(&first, 60000));  // a is decoding
  auto hb = e->submit(greedy(prompt_ids(1500, 2), 16));
  REQUIRE_OK(hb.status());
  Run a = drain(*ha);
  a.tokens.insert(a.tokens.begin(), first.token);
  Run b = drain(*hb);
  CHECK(b.last.type == Event::Type::kFinished);
  CHECK_EQ(static_cast<int>(b.tokens.size()), 16);
  const int same = same_prefix(alone.tokens, a.tokens);
  std::printf("  interleave: %d of %zu tokens equal to the solo run\n", same, alone.tokens.size());
  // Batch composition changes the row bucket (1 -> 2 rows): the model's batch16_vs_batch1 test says the
  // rows are bit-identical, so the streams must agree.
  CHECK_EQ(same, 64);
  CHECK_EQ(e->stats().kv_blocks_used, 0);
}

// Diagnostic for engine_gpu_interleave (prints, no bar): the same run with logprobs. Where the streams first part,
// it prints the solo run's margin between its two best tokens and both runs' two best logprobs; before that, the
// largest logprob difference of the chosen token.
TEST(engine_gpu_interleave_numerics) {
  auto e = make_engine(false, 128);
  const auto pa = prompt_ids(40, 1);
  auto lp = [](std::vector<TokenId> p) {
    Request r = greedy(std::move(p), 64);
    r.sampling.logprobs = true;
    r.sampling.top_logprobs = 2;
    return r;
  };
  Run alone = run_one(*e, lp(pa));
  REQUIRE(alone.last.type == Event::Type::kFinished);
  auto ha = e->submit(lp(pa));
  REQUIRE_OK(ha.status());
  Event first;
  REQUIRE(ha->events->pop(&first, 60000));
  auto hb = e->submit(greedy(prompt_ids(1500, 2), 16));
  REQUIRE_OK(hb.status());
  Run a = drain(*ha);
  a.events.insert(a.events.begin(), first);
  drain(*hb);
  std::vector<const Event*> x, y;
  for (const Event& ev : alone.events) if (ev.type == Event::Type::kToken) x.push_back(&ev);
  for (const Event& ev : a.events) if (ev.type == Event::Type::kToken) y.push_back(&ev);
  double maxd = 0;
  int first_diff = -1, n = 0;
  size_t i = 0;
  for (; i < x.size() && i < y.size(); ++i) {
    const double d = std::fabs(x[i]->logprob - y[i]->logprob);
    if (std::getenv("TS_VERBOSE")) std::printf("    token %zu: %d %.6f vs %d %.6f\n", i, x[i]->token, x[i]->logprob, y[i]->token, y[i]->logprob);
    if (x[i]->token != y[i]->token) break;
    maxd = std::max(maxd, d);
    if (d > 0 && first_diff < 0) first_diff = static_cast<int>(i);
    ++n;
  }
  std::printf("  interleave numerics: %d of %zu tokens equal; first logprob difference at token %d; max |logprob "
              "difference| before the split %.3g\n", n, x.size(), first_diff, maxd);
  if (i < x.size() && i < y.size() && x[i]->top_logprobs.size() >= 2 && y[i]->top_logprobs.size() >= 2) {
    const auto& s = x[i]->top_logprobs;
    const auto& t = y[i]->top_logprobs;
    std::printf("  at the split: solo %d %.5f, %d %.5f (margin %.5f); interleaved %d %.5f, %d %.5f (margin %.5f)\n",
                s[0].id, s[0].logprob, s[1].id, s[1].logprob, s[0].logprob - s[1].logprob, t[0].id, t[0].logprob,
                t[1].id, t[1].logprob, t[0].logprob - t[1].logprob);
  }
}

TEST(engine_gpu_prefix_cache) {
  const auto p1 = prompt_ids(200, 3);
  std::vector<TokenId> turn2;
  Run hot2;
  int cached = 0;
  {
    auto e = make_engine(true);
    Request t1 = greedy(p1, 24);
    t1.tenant = "t1";  // only requests with a tenant are cached across requests
    Run r1 = run_one(*e, t1);
    REQUIRE((static_cast<int>(r1.tokens.size())) == 24);
    // The idle history is the prompt plus every generated token but the last (it was never fed).
    turn2 = p1;
    turn2.insert(turn2.end(), r1.tokens.begin(), r1.tokens.end());
    const auto extra = prompt_ids(30, 4);
    turn2.insert(turn2.end(), extra.begin(), extra.end());
    Request t2 = greedy(turn2, 24);
    t2.tenant = "t1";
    hot2 = run_one(*e, t2);
    cached = hot2.last.usage.cached_prompt_tokens;
  }
  auto cold_e = make_engine(false);
  Run cold2 = run_one(*cold_e, greedy(turn2, 24));
  std::printf("  prefix cache: %d of %zu prompt tokens cached; %d of 24 tokens equal to the cold run\n", cached,
              turn2.size(), same_prefix(hot2.tokens, cold2.tokens));
  CHECK_EQ(cached, 200 + 23);
  CHECK_EQ(cold2.last.usage.cached_prompt_tokens, 0);
  // Different chunking (GEMM vs GEMV paths) can flip a near tie; demand a long common prefix.
  CHECK_GE(same_prefix(hot2.tokens, cold2.tokens), 8);
}

TEST(engine_gpu_seed) {
  auto e = make_engine(false);
  auto seeded = [&](uint64_t seed) {
    Request r = greedy(prompt_ids(50, 5), 32);
    r.sampling.temperature = 1.0f;
    r.sampling.has_seed = true;
    r.sampling.seed = seed;
    return run_one(*e, r).tokens;
  };
  const auto a = seeded(1234), b = seeded(1234), c = seeded(99);
  CHECK(a == b);
  CHECK(a != c);
  // the same seed while another stream shares the batch
  auto hx = e->submit(greedy(prompt_ids(60, 6), 64));
  REQUIRE_OK(hx.status());
  const auto d = seeded(1234);
  drain(*hx);
  std::printf("  seed: rerun equal %d, other seed differs %d, in a 2-row batch %d of 32 equal\n", a == b, a != c,
              same_prefix(a, d));
  // Not checked: a decode row's logits depend slightly on the batch (engine_gpu_batch_numerics), so a
  // seeded stream is reproducible for the same batch composition only.
  (void)d;
}

TEST(engine_gpu_cancel) {
  auto e = make_engine(false, 64);
  // mid-prefill: a 3,000-token prompt prefills 64 tokens per iteration while another stream decodes
  auto hd = e->submit(greedy(prompt_ids(30, 7), 2000));
  REQUIRE_OK(hd.status());
  Event ev;
  REQUIRE(hd->events->pop(&ev, 60000));
  auto hp = e->submit(greedy(prompt_ids(3000, 8), 10));
  REQUIRE_OK(hp.status());
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  CHECK_GT(e->stats().kv_blocks_used, 0);
  e->cancel(*hp);
  Run rp = drain(*hp);
  CHECK(rp.last.type == Event::Type::kFinished);
  CHECK(rp.last.finish_reason == FinishReason::kCancelled);
  CHECK_EQ(static_cast<int>(rp.tokens.size()), 0);
  // mid-decode
  e->cancel(*hd);
  Timer t;
  Run rd = drain(*hd);
  CHECK(rd.last.finish_reason == FinishReason::kCancelled);
  CHECK_LT(rd.tokens.size(), 1999u);
  std::printf("  cancel: decode stream ended %.1f ms after cancel()\n", t.elapsed_ms());
  for (int i = 0; i < 50 && e->stats().kv_blocks_used != 0; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
  CHECK_EQ(e->stats().kv_blocks_used, 0);
  CHECK_EQ(static_cast<int>(the_model().kv_blocks_free()), static_cast<int>(the_model().kv_blocks()));
}

TEST(engine_gpu_logprobs) {
  auto e = make_engine(false);
  Request r = greedy(prompt_ids(40, 9), 8);
  r.sampling.logprobs = true;
  r.sampling.top_logprobs = 5;
  Run run = run_one(*e, r);
  REQUIRE((static_cast<int>(run.tokens.size())) == 8);
  for (const Event& ev : run.events) {
    if (ev.type != Event::Type::kToken) continue;
    REQUIRE((static_cast<int>(ev.top_logprobs.size())) == 5);
    CHECK_EQ(ev.top_logprobs[0].id, ev.token);
    CHECK_NEAR(ev.top_logprobs[0].logprob, ev.logprob, 1e-5);
    CHECK_LE(ev.logprob, 0.0f);
    for (int i = 1; i < 5; ++i) CHECK_LE(ev.top_logprobs[i].logprob, ev.top_logprobs[i - 1].logprob);
  }
}

TEST(engine_gpu_stream_rate) {
  auto e = make_engine(false);
  Run r = run_one(*e, greedy(prompt_ids(47, 10), 128));
  REQUIRE((static_cast<int>(r.tokens.size())) == 128);
  std::printf("  one stream: TTFT %.1f ms, decode %.1f tok/s (47-token prompt, 128 tokens)\n",
              r.last.usage.time_to_first_token_ms, r.last.usage.decode_tokens_per_s);
  CHECK_GT(r.last.usage.decode_tokens_per_s, 1.0);
}

// Diagnostic: the same greedy request alone and in a 2-row batch, compared by its logprobs (printed).
TEST(engine_gpu_batch_numerics) {
  auto e = make_engine(false);
  auto lp_run = [&](bool with_other) {
    Request r = greedy(prompt_ids(50, 5), 24);
    r.sampling.logprobs = true;
    r.sampling.top_logprobs = 2;
    std::unique_ptr<RequestHandle> hx;
    if (with_other) {
      auto h = e->submit(greedy(prompt_ids(60, 6), 64));
      REQUIRE_OK(h.status());
      hx.reset(new RequestHandle(*h));
      Event ev;
      REQUIRE(hx->events->pop(&ev, 60000));
    }
    Run run = run_one(*e, r);
    if (hx) drain(*hx);
    return run;
  };
  Run a = lp_run(false), b = lp_run(true);
  double maxd = 0;
  int n = 0;
  for (size_t i = 0, j = 0; i < a.events.size() && j < b.events.size(); ++i, ++j) {
    if (a.events[i].type != Event::Type::kToken || b.events[j].type != Event::Type::kToken) break;
    if (a.events[i].token != b.events[j].token) break;
    const double d = std::fabs(a.events[i].logprob - b.events[j].logprob);
    if (std::getenv("TS_VERBOSE")) std::printf("    token %d: logprob %.5f vs %.5f\n", n, a.events[i].logprob, b.events[j].logprob);
    maxd = std::max(maxd, d);
    ++n;
  }
  std::printf("  batch numerics: %d equal greedy tokens, max |logprob difference| %.3g\n", n, maxd);
}

// ---- reasoning controls --------------------------------------------------------------------

namespace {

// Real chat prompts as ids, from the chat examples of the tokenizer vector file. An effort-0
// prompt ends its effort line in "0" instead of "0.9": the same ids without ".9" (13, 24). Digits and '.' are pieces
// of their own.
const std::vector<TokenId> kGetWeather = {832, 62, 30847};  // the name "get_weather" (example 3)
// Example 1: "Hello, how are you?"
std::vector<TokenId> hello_prompt(bool effort0) {
  std::vector<TokenId> p = {
    200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15};
  if (!effort0) p.insert(p.end(), {13, 24});  // ".9"
  p.insert(p.end(), {
    200010, 200000, 200004, 32269, 11, 150202, 149914, 149941, 30, 200010});
  return p;
}
// Example 3 up to the first user turn: get_weather declared, "What's the weather in Paris?"
std::vector<TokenId> paris_prompt(bool effort0) {
  std::vector<TokenId> p = {
    200002, 2251, 62, 76529, 200024, 58, 90, 1, 70469, 1, 25, 1, 2131, 150517, 154046, 1, 11, 1, 930, 1, 25, 1,
    832, 62, 30847, 1, 11, 1, 71968, 1, 25, 90, 1, 71961, 1, 25, 90, 1, 2958, 1, 25, 90, 1, 1008, 1, 25, 1,
    1485, 1, 92, 92, 11, 1, 69812, 1, 25, 58, 1, 2958, 1, 60, 11, 1, 1008, 1, 25, 1, 3156, 1, 92, 11, 1, 1008,
    1, 25, 1, 36404, 1, 92, 60, 200010, 200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15};
  if (!effort0) p.insert(p.end(), {13, 24});  // ".9"
  p.insert(p.end(), {
    200010, 200000, 200004, 1775, 6, 82, 149876, 154046, 149881, 152717, 30, 200010});
  return p;
}

Request chat(std::vector<TokenId> prompt, int max_tokens, float temperature = 0.0f, uint64_t seed = 0) {
  Request r;
  r.prompt = std::move(prompt);
  r.sampling.temperature = temperature;
  r.sampling.max_tokens = max_tokens;
  r.sampling.has_seed = temperature > 0.0f;
  r.sampling.seed = seed;
  r.reasoning.chat = true;
  return r;
}
Request hard_off(Request r, bool tools = false) {
  r.reasoning.mode = ReasoningSpec::Mode::kHardOff;
  if (tools) r.reasoning.tool_names = {kGetWeather};
  return r;
}
Request budget(Request r, int b, bool tools = false) {
  r.reasoning.budget_tokens = b;
  if (tools) r.reasoning.tool_names = {kGetWeather};
  return r;
}

// The golden chat prompt ("Write a haiku about a lighthouse.", effort 0.9: the reference's reply starts with
// 200001, 200008), or empty when the golden data is not there.
std::vector<TokenId> haiku_prompt() {
  const char* g = std::getenv("TWOSTROKE_GOLDEN");
  auto ids = run::read_ids(std::string(g && *g ? g : "") + "/chat.ids.npy");
  if (!ids.is_ok()) return {};
  return std::vector<TokenId>(ids->begin(), ids->end());
}

int count_id(const std::vector<TokenId>& v, TokenId id) { return static_cast<int>(std::count(v.begin(), v.end(), id)); }

// The first text or tool body at or after `from` has at least one ordinary id.
bool real_body(const std::vector<TokenId>& v, size_t from = 0) {
  for (size_t i = from; i + 1 < v.size(); ++i)
    if (v[i] == reply_ids::kContentText || v[i] == reply_ids::kInvokeToolJson)
      return !ReasoningTracker::is_control(v[i + 1]);
  return false;
}

// A hard-off reply: the request did not fail, no <|content_thinking|>, the guarded first header is
// <|message_model|> [a declared name] and a content type, and its body is not empty.
void check_hard_off(const std::vector<TokenId>& t, const Event& last, const char* what) {
  if (last.type != Event::Type::kFinished) std::printf("  %s: %s\n", what, last.error.to_string().c_str());
  REQUIRE(last.type == Event::Type::kFinished);
  CHECK_EQ(count_id(t, reply_ids::kContentThinking), 0);
  CHECK_EQ(last.usage.reasoning_tokens, 0);
  CHECK(!last.usage.reasoning_budget_hit);
  REQUIRE(t.size() >= 3u);
  CHECK_EQ(t[0], reply_ids::kMessageModel);
  size_t i = 1;
  while (i < t.size() && !ReasoningTracker::is_control(t[i])) ++i;  // header name ids
  REQUIRE(i < t.size());
  const std::vector<TokenId> name(t.begin() + 1, t.begin() + static_cast<long>(i));
  if (t[i] == reply_ids::kInvokeToolJson) {
    CHECK(name == kGetWeather);
  } else {
    CHECK_EQ(t[i], reply_ids::kContentText);
    CHECK(name.size() <= kGetWeather.size() && std::equal(name.begin(), name.end(), kGetWeather.begin()));
  }
  CHECK(real_body(t, i));
}

// A budgeted reply: at most B thinking-body tokens, and a body after them. When the budget closed the thinking, the
// framing is the forced one and no second thinking segment opens.
void check_budget(const std::vector<TokenId>& t, const Event& last, int budget, const char* what) {
  if (last.type != Event::Type::kFinished) std::printf("  %s: %s\n", what, last.error.to_string().c_str());
  REQUIRE(last.type == Event::Type::kFinished);
  CHECK_LE(last.usage.reasoning_tokens, budget);
  // The ids tell the same count as the usage, and where the last thinking-body token is.
  ReasoningTracker seen;
  size_t end = 0;
  for (size_t i = 0; i < t.size(); ++i) {
    seen.advance(t[i]);
    if (seen.last_was_body()) end = i + 1;
  }
  CHECK_EQ(seen.body_tokens(), last.usage.reasoning_tokens);
  CHECK(real_body(t, end));
  if (last.usage.reasoning_budget_hit) {
    CHECK_EQ(last.usage.reasoning_tokens, budget);
    REQUIRE(end + 2 < t.size());
    CHECK_EQ(t[end], reply_ids::kEndMessage);
    CHECK_EQ(t[end + 1], reply_ids::kMessageModel);
    CHECK_NE(t[end + 2], reply_ids::kContentThinking);
    for (size_t i = end; i < t.size(); ++i) CHECK_NE(t[i], reply_ids::kContentThinking);
  }
}

}  // namespace

TEST(engine_gpu_reasoning_off) {
  auto e = make_engine(false);
  struct Case {
    const char* name;
    std::vector<TokenId> prompt;
  };
  // Effort 0 is what the server renders; the effort 0.9 prompts ask for thinking, so the controls have work to do.
  std::vector<Case> cases = {{"hello, effort 0", hello_prompt(true)}, {"hello, effort 0.9", hello_prompt(false)}};
  const auto haiku = haiku_prompt();
  if (!haiku.empty()) cases.push_back({"haiku, effort 0.9", haiku});
  for (const Case& c : cases) {
    const Run on = run_one(*e, chat(c.prompt, 200));
    REQUIRE(on.last.type == Event::Type::kFinished);
    const Run off = run_one(*e, hard_off(chat(c.prompt, 200)));
    std::printf("  %s: on %d thinking segments, %d reasoning tokens; off %zu tokens (%s)\n", c.name,
                count_id(on.tokens, reply_ids::kContentThinking), on.last.usage.reasoning_tokens, off.tokens.size(),
                finish_reason_name(off.last.finish_reason));
    check_hard_off(off.tokens, off.last, c.name);
    // Without tools the guarded header is exactly these two ids.
    CHECK_EQ(off.tokens[1], reply_ids::kContentText);
    for (uint64_t seed : {1u, 2u, 3u}) {
      const Run hot = run_one(*e, hard_off(chat(c.prompt, 200, 0.7f, seed)));
      check_hard_off(hot.tokens, hot.last, c.name);
      CHECK_EQ(hot.tokens[1], reply_ids::kContentText);
    }
    // The ban and the mask do not stay on the sequence slot: the thinking request again gives the same tokens.
    const Run again = run_one(*e, chat(c.prompt, 200));
    CHECK(again.tokens == on.tokens);
  }
  // the terminal event comes before the scheduler publishes its block count
  for (int i = 0; i < 50 && e->stats().kv_blocks_used != 0; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
  CHECK_EQ(e->stats().kv_blocks_used, 0);
}

TEST(engine_gpu_reasoning_off_tools) {
  auto e = make_engine(false);
  for (bool effort0 : {true, false}) {
    for (uint64_t seed : {0u, 1u, 2u}) {  // seed 0: greedy
      const Run r = run_one(*e, hard_off(chat(paris_prompt(effort0), 300, seed ? 0.7f : 0.0f, seed), true));
      check_hard_off(r.tokens, r.last, "tools");
      std::printf("  tools, effort %s, %s: %zu tokens, %d tool calls\n", effort0 ? "0" : "0.9", seed ? "T 0.7" : "greedy",
                  r.tokens.size(), count_id(r.tokens, reply_ids::kInvokeToolJson));
    }
  }
}

TEST(engine_gpu_reasoning_off_beside_on) {
  auto e = make_engine(false);
  const auto p = haiku_prompt();
  if (p.empty()) SKIP("no golden chat.ids.npy");
  const Run solo = run_one(*e, chat(p, 48));
  REQUIRE(solo.tokens.size() >= 2u);
  REQUIRE(solo.tokens[1] == reply_ids::kContentThinking);  // as the reference
  auto h_on = e->submit(chat(p, 200));
  auto h_off = e->submit(hard_off(chat(p, 200)));
  auto h_on2 = e->submit(chat(p, 200, 0.7f, 5));
  REQUIRE_OK(h_on.status());
  REQUIRE_OK(h_off.status());
  REQUIRE_OK(h_on2.status());
  const Run on = drain(*h_on), off = drain(*h_off), on2 = drain(*h_on2);
  check_hard_off(off.tokens, off.last, "beside a thinking row");
  CHECK(on.last.type == Event::Type::kFinished);
  CHECK(on2.last.type == Event::Type::kFinished);
  CHECK_GE(count_id(on.tokens, reply_ids::kContentThinking), 1);  // the neighbours are not banned
  CHECK_GT(on.last.usage.reasoning_tokens, 0);
  std::printf("  batch of three: on %d, off %d, on (T 0.7) %d reasoning tokens\n", on.last.usage.reasoning_tokens,
              off.last.usage.reasoning_tokens, on2.last.usage.reasoning_tokens);
}

TEST(engine_gpu_reasoning_budget) {
  auto e = make_engine(false);
  struct Case {
    const char* name;
    std::vector<TokenId> prompt;
    bool tools;
  };
  std::vector<Case> cases = {{"hello", hello_prompt(false), false}, {"paris (tool)", paris_prompt(false), true}};
  const auto haiku = haiku_prompt();
  if (!haiku.empty()) cases.push_back({"haiku", haiku, false});
  int hits = 0, haiku_hits = 0;
  for (const Case& c : cases) {
    const Run on = run_one(*e, chat(c.prompt, 300));
    REQUIRE(on.last.type == Event::Type::kFinished);
    for (int b : {4, 8, 32, 256}) {
      const Run r = run_one(*e, budget(chat(c.prompt, b + 300), b, c.tools));
      check_budget(r.tokens, r.last, b, c.name);
      std::printf("  %s, budget %d: free run %d reasoning tokens in %zu; budgeted %d%s\n", c.name, b,
                  on.last.usage.reasoning_tokens, on.tokens.size(), r.last.usage.reasoning_tokens,
                  r.last.usage.reasoning_budget_hit ? " (forced close)" : "");
      hits += r.last.usage.reasoning_budget_hit;
      if (std::string(c.name) == "haiku") haiku_hits += r.last.usage.reasoning_budget_hit;
      // Nothing steers the row before the B-th token, so a free run that thinks that long forces the close.
      if (on.last.usage.reasoning_tokens >= b) {
        CHECK(r.last.usage.reasoning_budget_hit);
        CHECK_GE(same_prefix(on.tokens, r.tokens), b);
      }
      const Run hot = run_one(*e, budget(chat(c.prompt, b + 300, 0.7f, 11), b, c.tools));
      check_budget(hot.tokens, hot.last, b, c.name);
    }
  }
  // Without a forced close this test shows nothing.
  std::printf("  greedy forced closes: %d, %d of them on the haiku\n", hits, haiku_hits);
  CHECK_GT(hits, 0);
  if (!haiku.empty()) CHECK_GT(haiku_hits, 0);
}

TEST(engine_gpu_device_error) {
  // create_inkling2_mini_engine fixes vocab_size, so build the scheduler directly: its submit() lets kVocab through (embed
  // refuses it on the device: zeros and kErrBadToken, no access).
  sched::SchedulerOptions so;
  so.info.id = "test";
  so.info.end_of_turn = kEos;
  so.info.vocab_size = model::kVocab + 1;
  so.info.max_context = 4096;
  so.max_seqs = 8;
  so.prefill_budget = 64;
  so.single_tenant = true;
  model::Inkling2MiniModel& m = the_model();
  sched::Scheduler e(std::make_unique<Inkling2MiniRunner>(m), so);
  const auto pa = prompt_ids(40, 71);
  Request ra = greedy(pa, 64);
  ra.tenant = "a";
  // Seeded (greedy, so the tokens do not change): never continues an idle sequence, so both runs are cold.
  ra.sampling.has_seed = true;
  const Run alone = run_one(e, ra);
  REQUIRE(alone.last.type == Event::Type::kFinished);
  auto ha = e.submit(ra);
  REQUIRE_OK(ha.status());
  Event first;
  REQUIRE(ha->events->pop(&first, 60000));  // a is decoding
  auto pb = prompt_ids(300, 72);
  pb[5] = model::kVocab;  // in the first of several slices
  Request rb = greedy(pb, 16);
  rb.tenant = "b";
  const Run b = run_one(e, rb);
  REQUIRE(b.last.type == Event::Type::kError);
  std::printf("  %s\n", b.last.error.to_string().c_str());
  CHECK(b.last.error.code() == StatusCode::kInternal);
  CHECK(b.last.error.message().find("token id outside the vocabulary") != std::string::npos);
  CHECK_EQ(b.tokens.size(), 0u);
  Run a = drain(*ha);
  a.tokens.insert(a.tokens.begin(), first.token);
  CHECK(a.last.type == Event::Type::kFinished);
  CHECK_EQ(same_prefix(alone.tokens, a.tokens), 64);
  // b's prompt again, continued: nothing of it was cached, and it fails again; a clean request then finishes.
  auto pc = pb;
  pc.push_back(301);
  Request rc = greedy(pc, 4);
  rc.tenant = "b";
  const Run c = run_one(e, rc);
  CHECK(c.last.type == Event::Type::kError);
  for (int i = 0; i < 8; ++i) {
    Request rd = greedy(prompt_ids(100, 80 + i), 4);
    rd.tenant = "d";
    const Run d = run_one(e, rd);
    CHECK(d.last.type == Event::Type::kFinished);
    CHECK_EQ(d.tokens.size(), 4u);
  }
  e.shutdown();
  CHECK_EQ(m.kv_blocks_free(), m.kv_blocks());
}
