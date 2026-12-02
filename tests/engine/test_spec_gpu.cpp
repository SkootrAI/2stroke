// Speculative decoding through the real engine (sched::Scheduler over model::Inkling2MiniModel with the DSpark drafter).
// SKIP without the model file (TWOSTROKE_2SW), the drafter file (TWOSTROKE_DRAFTER) or a device. The ctest
// entry runs it on the iGPU.
//  - greedy: a speculative greedy request gives the plain request's tokens up to a numeric near-tie: at the first
//    difference the plain run's top-2 gap is small and a chunked prefill of the common prefix (the verify step's
//    kernel path) picks the speculative token; with accepted drafts.
//  - mixed: with spec_max_batch 1, a second request makes both decode plainly while they overlap; the first one
//    speculates before and after (plain steps, then rounds on the same sequence) and still matches plain.
//  - limits: max_tokens 1..12 exact, a stop id mid-stream, cancel from the callback, every KV block back.
//  - seeded: a seeded sampled request, speculative against plain (printed: equal up to numerics).
//  - reasoning_off: hard off with speculation on and off: no <|content_thinking|> in either, and
//    the speculative arm does take rounds. The streams are not compared. Where the model did want to
//    think is printed; the ban itself is shown by the next two.
//  - reasoning_ban_decode, reasoning_ban_verify: the runner's ban reaches the prefill sample, the decode step and the
//    verify step: a position whose greedy choice is <|content_thinking|> gives another id with the flag, and a verify
//    round that accepts a drafted <|content_thinking|> without the flag rejects it with it.
//  - reasoning_budget: budgets derived from a free run's thinking, with speculation off and on: forced closes, rounds,
//    rounds declined near B, and reasoning_tokens never crosses B.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "common.h"
#include "core/test.h"
#include "core/timer.h"
#include "family/inkling2.h"
#include "engine/reasoning_tracker.h"
#include "spec_decode/drafter.h"

using namespace ts;
using namespace ts::engine;

namespace {

constexpr TokenId kEos = 200006;

struct Fixture {
  run::Loaded loaded;
  weights::WeightFile dfile;
  std::unique_ptr<spec::Drafter> drafter;
  std::vector<TokenId> code, story, chat;  // chat: "Write a haiku about a lighthouse.", effort 0.9
  std::string skip;
};

bool exists(const std::string& p) {
  FILE* f = std::fopen(p.c_str(), "rb");
  if (f) std::fclose(f);
  return f != nullptr;
}

std::string env_or(const char* name, const char* dflt) {
  const char* v = std::getenv(name);
  return v && *v ? v : dflt;
}

Fixture& fx() {
  static Fixture f;
  static bool done = false;
  if (done) return f;
  done = true;
  const std::string path = env_or("TWOSTROKE_2SW", "/srv/models/2stroke/inkling2-mini.2sw");
  const std::string dpath = env_or("TWOSTROKE_DRAFTER", "");
  const std::string golden = env_or("TWOSTROKE_GOLDEN", "");
  if (!exists(path) || !exists(dpath)) {
    f.skip = "no model file " + path + " or drafter " + dpath;
    return f;
  }
  for (auto* p : {&f.code, &f.story}) {
    auto ids = run::read_ids(golden + (p == &f.code ? "/code.ids.npy" : "/story.ids.npy"));
    if (!ids.is_ok()) {
      f.skip = "golden prompts: " + ids.status().to_string();
      return f;
    }
    p->assign(ids->begin(), ids->end());
  }
  auto chat_ids = run::read_ids(golden + "/chat.ids.npy");  // optional: empty, the tests that need it skip
  if (chat_ids.is_ok()) f.chat.assign(chat_ids->begin(), chat_ids->end());
  model::Inkling2MiniOptions o;
  o.max_seqs = 8;
  o.max_batch = 8;
  o.max_context = 2048;
  o.prefill_chunk = 512;
  o.kv_gb = 2.0;
  Status s = run::load_model(path, 0, o, &f.loaded);
  if (s.is_ok()) s = f.dfile.open(dpath);
  if (s.is_ok()) {
    auto d = create_drafter(*f.loaded.model, f.dfile);
    if (d.is_ok()) f.drafter = std::move(d).value();
    else s = d.status();
  }
  if (!s.is_ok()) f.skip = s.to_string();
  return f;
}

std::unique_ptr<Engine> make_engine(int k, int max_batch) {
  Fixture& f = fx();
  if (!f.skip.empty()) SKIP(f.skip.c_str());
  Inkling2MiniEngineOptions eo;
  eo.scheduler.info.id = "test";
  eo.scheduler.info.end_of_turn = kEos;
  // Reply framing ids: hard reasoning off and reasoning budgets need them.
  eo.scheduler.info.message_model = reply_ids::kMessageModel;
  eo.scheduler.info.content_text = reply_ids::kContentText;
  eo.scheduler.info.content_thinking = reply_ids::kContentThinking;
  eo.scheduler.info.end_message = reply_ids::kEndMessage;
  eo.scheduler.max_seqs = 8;
  eo.scheduler.prefix_cache = false;
  eo.scheduler.spec_tokens = k;
  eo.scheduler.spec_max_batch = max_batch;
  eo.scheduler.spec_default = false;
  eo.scheduler.spec_truncated = true;  // spec_gpu_seeded_sampling speculates at top-k 50
  eo.drafter = f.drafter.get();
  auto e = create_inkling2_mini_engine(*f.loaded.model, eo);
  REQUIRE_OK(e.status());
  return std::move(e).value();
}

struct Gen {
  std::vector<TokenId> tokens;
  std::vector<std::vector<TokenLogprob>> top;
  Event last;
};

Gen collect(EventQueue& q) {
  Gen g;
  Event e;
  while (q.pop(&e, 120000)) {
    if (e.type == Event::Type::kToken) {
      g.tokens.push_back(e.token);
      g.top.push_back(e.top_logprobs);
      continue;
    }
    g.last = e;
    break;
  }
  return g;
}

Request greedy(const std::vector<TokenId>& prompt, int n, int spec, bool logprobs = false) {
  Request r;
  r.prompt = prompt;
  r.sampling.temperature = 0.0f;
  r.sampling.max_tokens = n;
  r.sampling.speculative = spec;
  r.sampling.logprobs = logprobs;
  r.sampling.top_logprobs = logprobs ? 2 : 0;
  return r;
}

// Equal to the plain run (which carries top-2 logprobs) up to a numeric near-tie: at the first difference the
// plain (decode-step) run's top-2 gap is small, and a plain request that prefills the common prefix as one chunk
// (the verify step's kernels) picks the speculative token. Returns the equal prefix.
size_t check_agrees(Engine& e, const std::vector<TokenId>& prompt, const Gen& plain, const Gen& spec, const char* what) {
  size_t eq = 0;
  const size_t n = std::min(plain.tokens.size(), spec.tokens.size());
  while (eq < n && plain.tokens[eq] == spec.tokens[eq]) ++eq;
  if (eq == n && plain.tokens.size() == spec.tokens.size()) {
    std::printf("  %s: all %zu tokens equal\n", what, n);
    return eq;
  }
  REQUIRE(eq < plain.top.size() && plain.top[eq].size() >= 2 && eq < spec.tokens.size());
  const double gap = plain.top[eq][0].logprob - plain.top[eq][1].logprob;
  std::vector<TokenId> prefix = prompt;
  prefix.insert(prefix.end(), plain.tokens.begin(), plain.tokens.begin() + static_cast<long>(eq));
  const Gen chunk = collect(*e.submit(greedy(prefix, 1, 0, true))->events);
  REQUIRE(chunk.tokens.size() == 1u && chunk.top[0].size() >= 2);
  const double cgap = chunk.top[0][0].logprob - chunk.top[0][1].logprob;
  std::printf("  %s: first %zu of %zu equal; top-2 gap there %.4f nats (decode step), chunk path takes %s (gap %.4f)\n",
              what, eq, plain.tokens.size(), gap, chunk.tokens[0] == spec.tokens[eq] ? "the speculative token" : "another token",
              cgap);
  CHECK_LT(gap, 0.5);
  CHECK_EQ(chunk.tokens[0], spec.tokens[eq]);
  return eq;
}

}  // namespace

TEST(spec_gpu_greedy_matches_plain) {
  auto e = make_engine(4, 1);
  Fixture& f = fx();
  for (const auto* p : {&f.code, &f.story}) {
    auto hp = e->submit(greedy(*p, 64, 0, true));
    REQUIRE_OK(hp.status());
    const Gen plain = collect(*hp->events);
    auto hs = e->submit(greedy(*p, 64, 1));
    REQUIRE_OK(hs.status());
    const Gen spec = collect(*hs->events);
    CHECK(spec.last.type == Event::Type::kFinished);
    CHECK_GT(spec.last.usage.spec_rounds, 0);
    CHECK_EQ(plain.last.usage.spec_rounds, 0);
    std::printf("  %s prompt: %d rounds, %d accepted\n", p == &f.code ? "code" : "story", spec.last.usage.spec_rounds,
                spec.last.usage.spec_accepted);
    check_agrees(*e, *p, plain, spec, p == &f.code ? "code" : "story");
  }
  // the code text is predictable: more than one accepted draft per round on average
  auto h = e->submit(greedy(f.code, 64, 1));
  const Gen g = collect(*h->events);
  CHECK_GT(g.last.usage.spec_accepted, g.last.usage.spec_rounds);
}

TEST(spec_gpu_mixed_plain_and_rounds) {
  auto e = make_engine(4, 1);
  Fixture& f = fx();
  const Gen plain_a = collect(*e->submit(greedy(f.code, 96, 0, true))->events);
  const Gen plain_b = collect(*e->submit(greedy(f.story, 24, 0, true))->events);
  std::mutex mu;
  std::vector<TokenId> a_tokens;
  std::atomic<bool> a_done{false};
  std::atomic<int> a_count{0};
  Event a_last;
  Request ra = greedy(f.code, 96, 1);
  ra.on_event = [&](const Event& ev) {
    std::lock_guard<std::mutex> l(mu);
    if (ev.type == Event::Type::kToken) {
      a_tokens.push_back(ev.token);
      a_count = static_cast<int>(a_tokens.size());
    } else {
      a_last = ev;
      a_done = true;
    }
  };
  REQUIRE_OK(e->submit(ra).status());
  Timer t;
  while (a_count.load() < 12 && !a_done && t.elapsed_ms() < 60000) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  auto hb = e->submit(greedy(f.story, 24, 1));  // both decode plainly while this one runs
  REQUIRE_OK(hb.status());
  const Gen b = collect(*hb->events);
  while (!a_done && t.elapsed_ms() < 120000) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  std::lock_guard<std::mutex> l(mu);
  REQUIRE(a_done.load());
  Gen a;
  a.tokens = a_tokens;
  a.last = a_last;
  CHECK_EQ(a.tokens.size(), 96u);
  CHECK_GT(a.last.usage.spec_rounds, 0);
  std::printf("  first request: %d rounds; second: %d rounds\n", a.last.usage.spec_rounds, b.last.usage.spec_rounds);
  check_agrees(*e, f.code, plain_a, a, "first (rounds, plain steps, rounds)");
  check_agrees(*e, f.story, plain_b, b, "second (joined mid-stream)");
}

TEST(spec_gpu_limits_stop_cancel) {
  auto e = make_engine(6, 4);
  Fixture& f = fx();
  for (int n = 1; n <= 12; ++n) {
    const Gen g = collect(*e->submit(greedy(f.code, n, 1))->events);
    CHECK_EQ(static_cast<int>(g.tokens.size()), n);
    CHECK(g.last.finish_reason == FinishReason::kLength);
    CHECK_EQ(g.last.usage.completion_tokens, n);
  }
  const Gen ref = collect(*e->submit(greedy(f.code, 40, 1))->events);
  REQUIRE(ref.tokens.size() == 40u);
  for (int at : {3, 9, 17}) {
    Request r = greedy(f.code, 40, 1);
    r.sampling.stop_ids = {ref.tokens[static_cast<size_t>(at)]};
    const Gen g = collect(*e->submit(r)->events);
    // the stop id may also occur earlier in the text: the first occurrence stops it
    size_t first = 0;
    while (ref.tokens[first] != ref.tokens[static_cast<size_t>(at)]) ++first;
    CHECK_EQ(g.tokens.size(), first);
    CHECK(g.last.finish_reason == FinishReason::kStop);
    CHECK_EQ(g.last.stop_token, ref.tokens[static_cast<size_t>(at)]);
  }
  for (int at : {1, 2, 5, 11}) {
    std::mutex mu;
    std::vector<Event> got;
    std::atomic<bool> done{false};
    std::atomic<RequestId> id{0};
    Request r = greedy(f.code, 200, 1);
    r.on_event = [&](const Event& ev) {
      std::lock_guard<std::mutex> l(mu);
      got.push_back(ev);
      if (static_cast<int>(got.size()) == at) {
        while (id.load() == 0) std::this_thread::yield();
        e->cancel(id.load());
      }
      if (ev.terminal()) done = true;
    };
    auto h = e->submit(r);
    REQUIRE_OK(h.status());
    id = h->id;
    Timer t;
    while (!done && t.elapsed_ms() < 60000) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    std::lock_guard<std::mutex> l(mu);
    REQUIRE(done.load());
    CHECK_EQ(static_cast<int>(got.size()), at + 1);
    CHECK(got.back().finish_reason == FinishReason::kCancelled);
  }
  Timer t;
  while (e->stats().kv_blocks_used != 0 && t.elapsed_ms() < 2000) std::this_thread::sleep_for(std::chrono::milliseconds(5));
  CHECK_EQ(e->stats().kv_blocks_used, 0);
  const EngineStats st = e->stats();
  std::printf("  engine: %llu rounds, %llu drafted, %llu accepted\n", static_cast<unsigned long long>(st.spec_rounds),
              static_cast<unsigned long long>(st.spec_drafted), static_cast<unsigned long long>(st.spec_accepted));
  CHECK_GT(st.spec_rounds, 0u);
}

TEST(spec_gpu_seeded_sampling) {
  auto e = make_engine(4, 1);
  Fixture& f = fx();
  for (uint64_t seed : {7u, 8u, 9u}) {
    Request r = greedy(f.code, 64, 0);
    r.sampling.temperature = 1.0f;
    r.sampling.top_k = 50;
    r.sampling.has_seed = true;
    r.sampling.seed = seed;
    const Gen plain = collect(*e->submit(r)->events);
    r.sampling.speculative = 1;
    const Gen spec = collect(*e->submit(r)->events);
    CHECK_EQ(spec.tokens.size(), 64u);
    CHECK_GT(spec.last.usage.spec_rounds, 0);
    size_t eq = 0;
    while (eq < 64 && eq < plain.tokens.size() && plain.tokens[eq] == spec.tokens[eq]) ++eq;
    std::printf("  seed %llu: first %zu of 64 sampled tokens equal plain (%d rounds, %d accepted)\n",
                static_cast<unsigned long long>(seed), eq, spec.last.usage.spec_rounds, spec.last.usage.spec_accepted);
  }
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
// Example 3: get_weather declared, the question, the call and its result. The answer comes next.
std::vector<TokenId> tool_result_prompt(bool effort0) {
  std::vector<TokenId> p = {
    200002, 2251, 62, 76529, 200024, 58, 90, 1, 70469, 1, 25, 1, 2131, 150517, 154046, 1, 11, 1, 930, 1, 25, 1,
    832, 62, 30847, 1, 11, 1, 71968, 1, 25, 90, 1, 71961, 1, 25, 90, 1, 2958, 1, 25, 90, 1, 1008, 1, 25, 1,
    1485, 1, 92, 92, 11, 1, 69812, 1, 25, 58, 1, 2958, 1, 60, 11, 1, 1008, 1, 25, 1, 3156, 1, 92, 11, 1, 1008,
    1, 25, 1, 36404, 1, 92, 60, 200010, 200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15};
  if (!effort0) p.insert(p.end(), {13, 24});  // ".9"
  p.insert(p.end(), {
    200010, 200000, 200004, 1775, 6, 82, 149876, 154046, 149881, 152717, 30, 200010, 200001, 200008, 40, 150201,
    151272, 149876, 154046, 151955, 13, 200010, 200001, 832, 62, 30847, 200049, 90, 1, 930, 1, 25, 1, 832, 62,
    30847, 1, 11, 1, 70747, 1, 25, 90, 1, 2958, 1, 25, 1, 3967, 1, 92, 92, 200010, 200006, 200003, 832, 62,
    30847, 200004, 90, 1, 3286, 62, 66, 1, 25, 220, 68073, 11, 196980, 4662, 1, 25, 196980, 365, 275, 1971, 1,
    92, 200010});
  return p;
}

Request chat(const std::vector<TokenId>& prompt, int n, int spec, float temperature = 0.0f, uint64_t seed = 0) {
  Request r = greedy(prompt, n, spec);
  r.sampling.temperature = temperature;
  r.sampling.has_seed = temperature > 0.0f;
  r.sampling.seed = seed;
  r.reasoning.chat = true;
  r.reasoning.tool_names = {kGetWeather};
  return r;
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

TEST(spec_gpu_reasoning_off) {
  auto e = make_engine(4, 1);
  int rounds = 0, accepted = 0;
  // The effort 0.9 prompts draw the drafter and the target to thinking.
  for (const auto& p : {hello_prompt(true), hello_prompt(false), tool_result_prompt(true), tool_result_prompt(false)}) {
    for (uint64_t seed : {0u, 1u, 2u}) {  // seed 0: greedy
      Gen arm[2];
      for (int spec : {0, 1}) {
        Request r = chat(p, 160, spec, seed ? 0.7f : 0.0f, seed);
        r.reasoning.mode = ReasoningSpec::Mode::kHardOff;
        auto h = e->submit(r);
        REQUIRE_OK(h.status());
        arm[spec] = collect(*h->events);
        check_hard_off(arm[spec].tokens, arm[spec].last, spec ? "speculative" : "plain");
      }
      CHECK_EQ(arm[0].last.usage.spec_rounds, 0);
      rounds += arm[1].last.usage.spec_rounds;
      accepted += arm[1].last.usage.spec_accepted;
      std::printf("  %zu-token prompt, %s: plain %zu tokens, speculative %zu (%d rounds, %d accepted)\n", p.size(),
                  seed ? "T 0.7" : "greedy", arm[0].tokens.size(), arm[1].tokens.size(), arm[1].last.usage.spec_rounds,
                  arm[1].last.usage.spec_accepted);
    }
  }
  // Without the sampler's ban flag a hard-off row would be masked and never speculate.
  CHECK_GT(rounds, 0);
  CHECK_GT(accepted, 0);
  // Past the end of turn (ignore_eos) the model may start new turns, and think in them.
  Request free_run = chat(hello_prompt(false), 400, 0);
  free_run.sampling.ignore_eos = true;
  const Gen on = collect(*e->submit(free_run)->events);
  REQUIRE(on.last.type == Event::Type::kFinished);
  long long past_rounds = 0;
  for (int spec : {0, 1}) {
    Request r = chat(hello_prompt(false), 400, spec);
    r.sampling.logprobs = spec == 0;  // raw (logprobs do not see the ban)
    r.sampling.top_logprobs = spec == 0 ? 1 : 0;
    r.reasoning.mode = ReasoningSpec::Mode::kHardOff;
    r.sampling.ignore_eos = true;
    const Gen g = collect(*e->submit(r)->events);
    REQUIRE(g.last.type == Event::Type::kFinished);
    CHECK_EQ(g.tokens.size(), 400u);
    CHECK_EQ(count_id(g.tokens, reply_ids::kContentThinking), 0);
    past_rounds += g.last.usage.spec_rounds;
    if (spec) continue;
    // Positions after the guarded header where the model's raw choice is <|content_thinking|>.
    size_t from = 0;
    while (from < g.tokens.size() && !ReasoningTracker::is_content_type(g.tokens[from])) ++from;
    int wanted = 0;
    for (size_t i = from + 1; i < g.top.size(); ++i)
      wanted += !g.top[i].empty() && g.top[i][0].id == reply_ids::kContentThinking;
    std::printf("  past the end of turn: the free run opens %d thinking segments; under the ban <|content_thinking|> is the raw "
                "top id at %d positions after the first header%s\n",
                count_id(on.tokens, reply_ids::kContentThinking), wanted,
                wanted ? "" : " (NO PRESSURE: this run does not exercise the ban)");
  }
  CHECK_GT(past_rounds, 0);
}

// The next two drive the runner without a scheduler, so no guard masks the first header: the ban alone must hold.
// The reference's reply to the chat prompt starts with 200001, 200008, at temperature 0.
namespace {

// Removes the sequence also after a failed REQUIRE.
struct SeqGuard {
  Inkling2MiniRunner& r;
  int seq;
  ~SeqGuard() { (void)r.remove_sequence(seq); }
};

}  // namespace

TEST(spec_gpu_reasoning_ban_decode) {
  Fixture& f = fx();
  if (!f.skip.empty()) SKIP(f.skip.c_str());
  if (f.chat.empty()) SKIP("no golden chat.ids.npy");
  Inkling2MiniRunner runner(*f.loaded.model);
  runner.enable_thinking_ban(true);
  SamplingParams sp;
  sp.temperature = 0.0f;
  const int n = static_cast<int>(f.chat.size());
  std::vector<TokenId> header = f.chat;
  header.push_back(reply_ids::kMessageModel);
  for (bool ban : {false, true}) {
    {
      // prefill sample, at the header choice
      auto s = runner.add_sequence(n + 32);
      REQUIRE_OK(s.status());
      SeqGuard g{runner, *s};
      REQUIRE_OK(runner.set_sampling(*s, sp, 0));
      REQUIRE_OK(runner.set_thinking_ban(*s, ban));
      sched::SampledToken t;
      REQUIRE_OK(runner.prefill(*s, header.data(), n + 1, true, -1, &t));
      std::printf("  prefill sample %s the ban: %d\n", ban ? "with" : "without", t.id);
      if (ban) CHECK_NE(t.id, reply_ids::kContentThinking);
      else REQUIRE(t.id == reply_ids::kContentThinking);
    }
    {
      // decode step: the prefill samples <|message_model|> without the ban, the step is the header choice
      auto s = runner.add_sequence(n + 32);
      REQUIRE_OK(s.status());
      SeqGuard g{runner, *s};
      REQUIRE_OK(runner.set_sampling(*s, sp, 0));
      sched::SampledToken t;
      REQUIRE_OK(runner.prefill(*s, f.chat.data(), n, true, -1, &t));
      if (t.id != reply_ids::kMessageModel) std::printf("  the prefill sampled %d, not <|message_model|>\n", t.id);
      REQUIRE(t.id == reply_ids::kMessageModel);
      REQUIRE_OK(runner.set_thinking_ban(*s, ban));
      std::vector<sched::SampledToken> out;
      REQUIRE_OK(runner.decode({*s}, {-1}, &out));
      REQUIRE(out.size() == 1u);
      std::printf("  decode step %s the ban: %d\n", ban ? "with" : "without", out[0].id);
      if (ban) CHECK_NE(out[0].id, reply_ids::kContentThinking);
      else REQUIRE(out[0].id == reply_ids::kContentThinking);
    }
  }
}

TEST(spec_gpu_reasoning_ban_verify) {
  Fixture& f = fx();
  if (!f.skip.empty()) SKIP(f.skip.c_str());
  if (f.chat.empty()) SKIP("no golden chat.ids.npy");
  model::Inkling2MiniModel& m = *f.loaded.model;
  REQUIRE_OK(m.set_capture(nullptr));  // an earlier test's engine left the drafter's capture on; every engine sets its own
  Inkling2MiniRunner runner(m);
  runner.enable_thinking_ban(true);
  SamplingParams sp;
  sp.temperature = 0.0f;
  const int n = static_cast<int>(f.chat.size());
  auto db = m.device().alloc(256);
  REQUIRE_OK(db.status());
  backend::Buffer dbuf = std::move(db).value();
  const int32_t draft[2] = {reply_ids::kContentThinking, 13};
  for (bool ban : {false, true}) {
    auto s = runner.add_sequence(n + 32);
    REQUIRE_OK(s.status());
    SeqGuard g{runner, *s};
    REQUIRE_OK(runner.set_sampling(*s, sp, 0));
    sched::SampledToken t;
    REQUIRE_OK(runner.prefill(*s, f.chat.data(), n, true, -1, &t));
    if (t.id != reply_ids::kMessageModel) std::printf("  the prefill sampled %d, not <|message_model|>\n", t.id);
    REQUIRE(t.id == reply_ids::kMessageModel);  // the round's anchor; d_1 is the header choice
    REQUIRE_OK(runner.set_thinking_ban(*s, ban));
    REQUIRE_OK(m.stream().synchronize());
    REQUIRE_OK(m.device().copy_to_device(dbuf, 0, draft, sizeof draft));
    model::VerifyOptions vo;
    vo.seqs = {*s};
    vo.k = 2;
    vo.drafts = dbuf.as<int32_t>();
    vo.drafts_ld = 2;
    model::VerifyResult vr;
    REQUIRE_OK(m.verify(vo, &vr));
    REQUIRE(vr.accepted.size() == 1u && vr.tokens.size() == 1u && !vr.tokens[0].empty());
    std::printf("  drafted <|content_thinking|> %s the ban: %d accepted, first committed id %d\n", ban ? "with" : "without",
                vr.accepted[0], vr.tokens[0][0]);
    if (ban) {
      CHECK_EQ(vr.accepted[0], 0);
      CHECK_EQ(count_id(std::vector<TokenId>(vr.tokens[0].begin(), vr.tokens[0].end()), reply_ids::kContentThinking), 0);
    } else {
      REQUIRE(vr.accepted[0] >= 1);
      CHECK_EQ(vr.tokens[0][0], reply_ids::kContentThinking);
    }
  }
}

TEST(spec_gpu_reasoning_budget) {
  auto e = make_engine(4, 1);
  Fixture& f = fx();
  struct Case {
    const char* name;
    std::vector<TokenId> prompt;
    bool tools;
  };
  // The prompt that thinks longest without a budget.
  Case best{"", {}, false};
  int free_tokens = -1;
  for (const Case& c : {Case{"haiku", f.chat, false}, Case{"hello", hello_prompt(false), false},
                        Case{"tool result", tool_result_prompt(false), true}}) {
    if (c.prompt.empty()) continue;  // no golden chat.ids.npy
    Request r = chat(c.prompt, 600, 0);
    if (!c.tools) r.reasoning.tool_names.clear();
    const Gen g = collect(*e->submit(r)->events);
    REQUIRE(g.last.type == Event::Type::kFinished);
    std::printf("  %s, no budget: %d reasoning tokens in %zu\n", c.name, g.last.usage.reasoning_tokens, g.tokens.size());
    if (g.last.usage.reasoning_tokens > free_tokens) {
      free_tokens = g.last.usage.reasoning_tokens;
      best = c;
    }
  }
  if (free_tokens < 16) SKIP("no prompt thinks for 16 tokens: no budget above spec_tokens + 1 to run into");
  std::vector<int> budgets = {8, 16, free_tokens / 2, 32, 256};
  std::sort(budgets.begin(), budgets.end());
  budgets.erase(std::unique(budgets.begin(), budgets.end()), budgets.end());
  int hits[2] = {0, 0};
  long long rounds = 0, plain_rounds = 0;
  const uint64_t skipped0 = e->stats().spec_rounds_skipped_reasoning;
  for (int b : budgets) {  // all above spec_tokens + 1 = 5
    for (int spec : {0, 1}) {
      Request r = chat(best.prompt, b + 300, spec);
      if (!best.tools) r.reasoning.tool_names.clear();
      r.reasoning.budget_tokens = b;
      auto h = e->submit(r);
      REQUIRE_OK(h.status());
      const Gen g = collect(*h->events);
      std::printf("  %s, budget %d, %s: %d reasoning tokens%s, %zu in all, %d rounds\n", best.name, b,
                  spec ? "speculative" : "plain", g.last.usage.reasoning_tokens,
                  g.last.usage.reasoning_budget_hit ? " (forced close)" : "", g.tokens.size(), g.last.usage.spec_rounds);
      check_budget(g.tokens, g.last, b, spec ? "speculative" : "plain");
      if (free_tokens >= 2 * b) CHECK(g.last.usage.reasoning_budget_hit);
      hits[spec] += g.last.usage.reasoning_budget_hit;
      (spec ? rounds : plain_rounds) += g.last.usage.spec_rounds;
    }
  }
  const uint64_t skipped = e->stats().spec_rounds_skipped_reasoning - skipped0;
  std::printf("  forced closes: plain %d, speculative %d; %lld rounds, %llu declined\n", hits[0], hits[1], rounds,
              static_cast<unsigned long long>(skipped));
  CHECK_GT(hits[0], 0);
  CHECK_GT(hits[1], 0);
  CHECK_GT(rounds, 0);
  CHECK_EQ(plain_rounds, 0);  // the plain arm
  CHECK_GT(skipped, 0u);       // declined near B
}
