// The tenant-scoped prefix cache on the real engine and model file, with the vision
// encoder. SKIP without the model file or a device (and the image test without the golden image).
//  - prefix_gpu_tenants: tenant A's next turn reuses A's idle sequence; tenant B sending exactly that
//    prompt, and a request without a tenant, get cached_tokens 0 and the uncached TTFT (compared with an
//    engine without the cache); the greedy tokens of all of them agree.
//  - prefix_gpu_image_turn: an image conversation continued with a second image: the hit encodes only
//    the new image and gives the cold run's tokens (closer than a cold run with the wrong second image);
//    the same token ids with other pixels are not reused.
//  - prefix_gpu_eviction: a full KV pool (two idle sequences and a running one): a request that needs one
//    idle sequence's blocks evicts only the least recently used one; the refreshed tenant still hits, the
//    running stream is not disturbed, and every block comes back.
//  - prefix_gpu_reasoning_off: hard off, turn after turn: the second off turn reuses the first one's
//    sequence and is banned again; a thinking request that reuses an off sequence is not banned.
//  - prefix_gpu_reasoning_budget: the turn after a budgeted one that was closed by force reuses its sequence, forced ids
//    included (SKIP when the model does not think long enough for a forced close).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "backend/backend.h"
#include "core/env.h"
#include "core/test.h"
#include "core/timer.h"
#include "family/inkling2.h"
#include "engine/reasoning_tracker.h"
#include "ref/io.h"
#include "vision/encoder.h"
#include "vision/image.h"
#include "weights/file.h"

using namespace ts;
using namespace ts::engine;

namespace {

constexpr TokenId kEos = 200006;

bool exists(const std::string& p) {
  std::ifstream f(p);
  return f.good();
}

struct Fixture {
  std::unique_ptr<backend::Backend> be;
  std::unique_ptr<backend::Device> dev;
  weights::WeightFile file;
  std::unique_ptr<vision::Encoder> enc;
  std::unique_ptr<model::Inkling2MiniModel> model;
  std::string skip;
};

Fixture& fx() {
  static Fixture f;
  static bool done = false;
  if (done) return f;
  done = true;
  const std::string path = env_string("TWOSTROKE_2SW", "/srv/models/2stroke/inkling2-mini.2sw");
  if (!exists(path)) return f.skip = "no model file " + path, f;
  auto be = backend::create_default_backend();
  if (!be.is_ok() || be.value()->device_count() < 1) return f.skip = "no device", f;
  f.be = std::move(be).value();
  auto dv = f.be->open_device(0);
  if (!dv.is_ok()) return f.skip = dv.status().to_string(), f;
  f.dev = std::move(dv).value();
  Status s = f.file.open(path);
  if (!s.is_ok()) return f.skip = s.to_string(), f;
  vision::EncoderOptions eo;
  eo.max_image_tokens = 1024;
  auto enc = vision::Encoder::create(*f.dev, f.file, eo);
  if (!enc.is_ok()) return f.skip = enc.status().to_string(), f;
  f.enc = std::move(enc).value();
  model::Inkling2MiniOptions mo;
  mo.max_seqs = 4;
  mo.max_batch = 4;
  mo.max_context = 8192;
  mo.prefill_chunk = 512;
  mo.kv_gb = 1.31;  // ~20,000 blocks of 64 KB: three 8,000-token sequences fit, four do not
  auto m = model::Inkling2MiniModel::create(*f.dev, f.file, mo);
  if (!m.is_ok()) return f.skip = m.status().to_string(), f;
  f.model = std::move(m).value();
  return f;
}

Fixture& need() {
  Fixture& f = fx();
  if (!f.skip.empty()) SKIP(f.skip.c_str());
  return f;
}

std::unique_ptr<Engine> make_engine(Fixture& f, bool prefix_cache, int headroom = 2048) {
  Inkling2MiniEngineOptions eo;
  eo.scheduler.info.id = "test";
  eo.scheduler.info.end_of_turn = kEos;
  // Reply framing ids: hard reasoning off and reasoning budgets need them.
  eo.scheduler.info.message_model = reply_ids::kMessageModel;
  eo.scheduler.info.content_text = reply_ids::kContentText;
  eo.scheduler.info.content_thinking = reply_ids::kContentThinking;
  eo.scheduler.info.end_message = reply_ids::kEndMessage;
  eo.scheduler.max_seqs = 4;
  eo.scheduler.prefill_budget = 512;
  eo.scheduler.prefix_cache = prefix_cache;
  eo.scheduler.prefix_cache_headroom = headroom;
  eo.encoder = f.enc.get();
  auto e = create_inkling2_mini_engine(*f.model, eo);
  REQUIRE_OK(e.status());
  return std::move(e).value();
}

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

Request greedy(std::vector<TokenId> prompt, int max_tokens, const std::string& tenant) {
  Request r;
  r.prompt = std::move(prompt);
  r.sampling.temperature = 0.0f;
  r.sampling.max_tokens = max_tokens;
  r.sampling.ignore_eos = true;
  r.tenant = tenant;
  return r;
}

struct Out {
  std::vector<TokenId> ids;
  std::vector<TokenLogprob> first_top;  // the first token's alternatives (when logprobs were asked)
  Event last;
};

Out run_one(Engine& e, const Request& r) {
  auto h = e.submit(r);
  REQUIRE_OK(h.status());
  Out o;
  Event ev;
  while (h->events->pop(&ev, 120000)) {
    if (ev.type == Event::Type::kToken) {
      if (o.ids.empty()) o.first_top = ev.top_logprobs;
      o.ids.push_back(ev.token);
    }
    if (ev.terminal()) {
      o.last = ev;
      break;
    }
  }
  REQUIRE(o.last.type == Event::Type::kFinished);
  return o;
}

// How far x's first-token distribution is from ref's: the largest log-probability difference over ref's
// 5 best ids (an id missing from x's list counts at x's worst listed value). On a peaked distribution this
// measures the tail (ids near -25): a hit is ~0.04 from cold on text, ~0.2-0.9 on image prompts (numeric
// noise of the other slicing), a wrong second image 2.6-3.8.
double first_token_distance(const Out& x, const Out& ref) {
  double d = 0;
  for (size_t i = 0; i < ref.first_top.size() && i < 5; ++i) {
    double lx = x.first_top.empty() ? -100.0 : x.first_top.back().logprob;
    for (const auto& t : x.first_top)
      if (t.id == ref.first_top[i].id) lx = t.logprob;
    d = std::max(d, std::abs(lx - static_cast<double>(ref.first_top[i].logprob)));
  }
  return d;
}

int same_prefix(const std::vector<TokenId>& a, const std::vector<TokenId>& b) {
  size_t i = 0;
  while (i < a.size() && i < b.size() && a[i] == b[i]) ++i;
  return static_cast<int>(i);
}

std::vector<TokenId> next_turn(const std::vector<TokenId>& prompt, const Out& out, const std::vector<TokenId>& extra) {
  std::vector<TokenId> p = prompt;
  p.insert(p.end(), out.ids.begin(), out.ids.end());
  p.insert(p.end(), extra.begin(), extra.end());
  return p;
}

}  // namespace

TEST(prefix_gpu_tenants) {
  Fixture& f = need();
  const auto p1 = prompt_ids(1500, 21);
  const auto extra = prompt_ids(40, 22);
  auto e = make_engine(f, true);
  run_one(*e, greedy(prompt_ids(600, 23), 4, "h:warmup"));  // one-time costs out of the way
  const Out a1 = run_one(*e, greedy(p1, 16, "h:team-a"));
  const auto turn2 = next_turn(p1, a1, extra);
  auto with_lp = [](Request r) {
    r.sampling.logprobs = true;
    r.sampling.top_logprobs = 20;
    return r;
  };
  const Out bx = run_one(*e, with_lp(greedy(turn2, 16, "h:team-b")));   // another tenant, identical prompt
  const Out nt = run_one(*e, with_lp(greedy(turn2, 16, "")));           // no tenant
  const Out a2 = run_one(*e, with_lp(greedy(turn2, 16, "h:team-a")));   // the owner's next turn
  e.reset();
  auto cold_e = make_engine(f, false);
  run_one(*cold_e, greedy(prompt_ids(600, 23), 4, ""));
  const Out cold = run_one(*cold_e, with_lp(greedy(turn2, 16, "h:team-a")));
  const double t_cold = cold.last.usage.time_to_first_token_ms, t_b = bx.last.usage.time_to_first_token_ms,
               t_n = nt.last.usage.time_to_first_token_ms, t_a = a2.last.usage.time_to_first_token_ms;
  std::printf("  %zu-token turn: cached_tokens A %d, B %d, none %d, cold %d; TTFT ms cold %.1f, B %.1f, none %.1f, "
              "A (hit) %.1f; tokens equal to cold: B %d, none %d, A %d of 16\n",
              turn2.size(), a2.last.usage.cached_prompt_tokens, bx.last.usage.cached_prompt_tokens,
              nt.last.usage.cached_prompt_tokens, cold.last.usage.cached_prompt_tokens, t_cold, t_b, t_n, t_a,
              same_prefix(bx.ids, cold.ids), same_prefix(nt.ids, cold.ids), same_prefix(a2.ids, cold.ids));
  std::printf("  first-token logprob distance to cold: B %.4f, none %.4f, A (hit) %.4f\n", first_token_distance(bx, cold),
              first_token_distance(nt, cold), first_token_distance(a2, cold));
  CHECK_EQ(a2.last.usage.cached_prompt_tokens, 1500 + 15);
  CHECK_EQ(bx.last.usage.cached_prompt_tokens, 0);
  CHECK_EQ(nt.last.usage.cached_prompt_tokens, 0);
  CHECK_EQ(cold.last.usage.cached_prompt_tokens, 0);
  // Uncached prefill path for B and the tenant-less request: the same tokens as the cold engine.
  CHECK(bx.ids == cold.ids);
  CHECK(nt.ids == cold.ids);
  // The hit prefills 41 tokens instead of 1,556 (different slicing can flip a near tie: a long prefix).
  CHECK_GE(same_prefix(a2.ids, cold.ids), 8);
  // Timing: cross-tenant and tenant-less TTFT are the uncached TTFT; the hit is far faster.
  CHECK_GE(t_b, 0.75 * t_cold);
  CHECK_GE(t_n, 0.75 * t_cold);
  CHECK_LT(t_a, 0.5 * t_b);
}

TEST(prefix_gpu_image_turn) {
  Fixture& f = need();
  const std::string g = env_string("TWOSTROKE_GOLDEN_DIR", "");
  for (const char* p : {"/image.png", "/image.ids.npy"})
    if (!exists(g + p)) SKIP(std::string("golden file missing: ") + p);
  std::ifstream pf(g + "/image.png", std::ios::binary);
  std::vector<uint8_t> png((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());
  auto img = vision::decode(Span<const uint8_t>(png.data(), png.size()));
  REQUIRE_OK(img.status());
  auto ids_a = ref::npy_load(g + "/image.ids.npy");
  REQUIRE_OK(ids_a.status());
  std::vector<TokenId> p1;
  for (int64_t v : ids_a.value().i) p1.push_back(static_cast<TokenId>(v));
  // A second image of the same size (so the same placeholder ids) with very different pixels: the golden
  // picture turned upside down with its colours inverted.
  vision::Image img2 = vision::apply_orientation(img.value(), 3);
  for (uint8_t& v : img2.rgb) v = static_cast<uint8_t>(255 - v);

  auto e = make_engine(f, true);
  Request r1 = greedy(p1, 16, "u:alice");
  r1.images = {img.value()};
  const Out o1 = run_one(*e, r1);
  // Turn 2: the history, then the image prompt again with the second image.
  Request r2 = greedy(next_turn(p1, o1, p1), 16, "u:alice");
  r2.images = {img.value(), img2};
  r2.sampling.logprobs = true;  // sampling without per-sequence history: still a cache hit
  r2.sampling.top_logprobs = 20;
  // The same ids with other pixels in the first image: not this conversation.
  Request rx = r2;
  rx.images = {img2, img2};
  const Out ox = run_one(*e, rx);
  const Out o2 = run_one(*e, r2);
  e.reset();
  auto cold_e = make_engine(f, false);
  const Out c2 = run_one(*cold_e, r2);
  const Out cx = run_one(*cold_e, rx);
  // Control: the right first image with the wrong second one. The hit must follow the second image.
  Request rw = r2;
  rw.images = {img.value(), img.value()};
  const Out cw = run_one(*cold_e, rw);
  std::printf("  image turn 2 (%zu tokens, 2 images): cached_tokens hit %d, other pixels %d; TTFT ms hit %.1f, cold %.1f; "
              "tokens equal to cold: hit %d, other pixels %d of 16; control (second image wrong) %d; first-token "
              "logprob distance to cold: hit %.3f, control %.3f\n",
              r2.prompt.size(), o2.last.usage.cached_prompt_tokens, ox.last.usage.cached_prompt_tokens,
              o2.last.usage.time_to_first_token_ms, c2.last.usage.time_to_first_token_ms, same_prefix(o2.ids, c2.ids),
              same_prefix(ox.ids, cx.ids), same_prefix(cw.ids, c2.ids), first_token_distance(o2, c2),
              first_token_distance(cw, c2));
  CHECK_EQ(o2.last.usage.cached_prompt_tokens, static_cast<int>(p1.size()) + 15);
  CHECK_EQ(ox.last.usage.cached_prompt_tokens, 0);
  CHECK(ox.ids == cx.ids);
  // The hit follows the second image: its first-token distribution is closer to the cold run than the
  // wrong-image control's is, and its greedy tokens agree with the cold run at least as long as with the
  // control. (The token streams themselves can part at a near tie: the hit fed its history in another
  // slicing, part of it through decode steps.)
  REQUIRE(!c2.first_top.empty() && !o2.first_top.empty() && !cw.first_top.empty());
  CHECK_LT(first_token_distance(o2, c2), first_token_distance(cw, c2));
  CHECK_GE(same_prefix(o2.ids, c2.ids), same_prefix(o2.ids, cw.ids));
}

namespace {

// Streams r until `n` tokens arrived, then cancels it; returns the tokens (all of them, to the end).
Out run_cancel_after(Engine& e, const Request& r, int n) {
  auto h = e.submit(r);
  REQUIRE_OK(h.status());
  Out o;
  Event ev;
  while (h->events->pop(&ev, 120000)) {
    if (ev.type == Event::Type::kToken) {
      o.ids.push_back(ev.token);
      if (static_cast<int>(o.ids.size()) == n) e.cancel(*h);
    }
    if (ev.terminal()) {
      o.last = ev;
      break;
    }
  }
  REQUIRE(o.last.type == Event::Type::kFinished);
  return o;
}

}  // namespace

TEST(prefix_gpu_eviction) {
  Fixture& f = need();
  const int cap = 8000, per = Inkling2MiniRunner::kv_blocks_for_cap(cap);
  auto e = make_engine(f, true, /*headroom=*/0);
  const int total = static_cast<int>(f.model->kv_blocks());
  if (!(3 * per <= total && 4 * per > total)) SKIP("KV pool does not fit the three-of-four layout");
  // Idle sequences of tenants A and B (cap 8,000 each: big reservations, cancelled after a few tokens).
  const auto pa = prompt_ids(100, 31), pb = prompt_ids(100, 32);
  const Out a1 = run_cancel_after(*e, greedy(pa, cap - 100, "h:a"), 3);
  const Out b1 = run_cancel_after(*e, greedy(pb, cap - 100, "h:b"), 3);
  // A's next turn refreshes A's sequence (B's is now the least recently used).
  const auto pa2 = next_turn(pa, a1, prompt_ids(10, 33));
  const Out a2 = run_one(*e, greedy(pa2, 4, "h:a"));
  CHECK_EQ(a2.last.usage.cached_prompt_tokens, static_cast<int>(pa.size() + a1.ids.size()) - 1);
  // A request without a tenant runs (cap 8,000) ...
  Request rr = greedy(prompt_ids(100, 34), cap - 100, "");
  auto hr = e->submit(rr);
  REQUIRE_OK(hr.status());
  Event ev;
  REQUIRE(hr->events->pop(&ev, 120000) && ev.type == Event::Type::kToken);
  int r_tokens = 1;
  // ... and tenant N needs the blocks of one idle sequence.
  const Out n1 = run_cancel_after(*e, greedy(prompt_ids(100, 35), cap - 100, "h:n"), 3);
  e->cancel(*hr);
  bool r_error = false;
  while (hr->events->pop(&ev, 120000)) {
    if (ev.type == Event::Type::kToken) r_tokens += 1;
    if (ev.terminal()) {
      r_error = ev.type == Event::Type::kError;
      break;
    }
  }
  // A still hits; B does not.
  const auto pa3 = next_turn(pa2, a2, prompt_ids(5, 36));
  const Out a3 = run_one(*e, greedy(pa3, 4, "h:a"));
  const auto pb2 = next_turn(pb, b1, prompt_ids(10, 37));
  const Out b2 = run_one(*e, greedy(pb2, 4, "h:b"));
  Timer wait;
  while (e->stats().prefix_cache_evictions < 1 && wait.elapsed_ms() < 5000) std::this_thread::yield();
  const auto st = e->stats();
  std::printf("  pool %d blocks, %d per 8,000-token sequence: evictions %llu, A turn 3 cached %d, B turn 2 cached %d, "
              "running stream %d tokens (%s), N cached %d\n",
              total, per, static_cast<unsigned long long>(st.prefix_cache_evictions), a3.last.usage.cached_prompt_tokens,
              b2.last.usage.cached_prompt_tokens, r_tokens, r_error ? "error" : "ok", n1.last.usage.cached_prompt_tokens);
  CHECK_EQ(a3.last.usage.cached_prompt_tokens, static_cast<int>(pa2.size() + a2.ids.size()) - 1);
  CHECK_EQ(b2.last.usage.cached_prompt_tokens, 0);
  CHECK_EQ(st.prefix_cache_evictions, 1u);
  CHECK(!r_error);
  CHECK(ev.type == Event::Type::kFinished && ev.finish_reason == FinishReason::kCancelled);
  CHECK_GE(r_tokens, 3);
  e.reset();
  CHECK_EQ(static_cast<int>(f.model->kv_blocks_free()), static_cast<int>(f.model->kv_blocks()));
}



// ---- reasoning controls --------------------------------------------------------------------

namespace {

// Real chat prompts as ids, from the chat examples of the tokenizer vector file. An effort-0
// prompt ends its effort line in "0" instead of "0.9": the same ids without ".9" (13, 24). Digits and '.' are pieces
// of their own.
const std::vector<TokenId> kGetWeather = {832, 62, 30847};  // the name "get_weather" (example 3)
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
// Example 1, effort 0.9: "Hello, how are you?"
std::vector<TokenId> hello_prompt() {
  return {200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 13, 24, 200010, 200000, 200004, 32269, 11, 150202, 149914,
          149941, 30, 200010};
}
// The golden chat prompt ("Write a haiku about a lighthouse.", effort 0.9), or empty without golden data.
std::vector<TokenId> haiku_prompt() {
  auto ids = ref::npy_load(env_string("TWOSTROKE_GOLDEN_DIR", "") + "/chat.ids.npy");
  if (!ids.is_ok()) return {};
  return std::vector<TokenId>(ids->i.begin(), ids->i.end());
}
// Prompts at effort 0.9, those that think longest first.
struct ChatCase {
  const char* name;
  std::vector<TokenId> prompt;
  bool tools;
};
std::vector<ChatCase> thinking_cases() {
  std::vector<ChatCase> c;
  if (auto h = haiku_prompt(); !h.empty()) c.push_back({"haiku", h, false});
  c.push_back({"hello", hello_prompt(), false});
  c.push_back({"tool result", tool_result_prompt(false), true});
  return c;
}
// The next user turn: example 2's "And 12345 times 2?" segment, after the reply's <|content_model_end_sampling|>.
const std::vector<TokenId> kNextTurn = {
    200000, 200004, 1790, 220, 70904, 68358, 150879, 220, 17, 30, 200010};

Request chat(std::vector<TokenId> prompt, int max_tokens, const std::string& tenant) {
  Request r = greedy(std::move(prompt), max_tokens, tenant);
  r.sampling.ignore_eos = false;
  r.reasoning.chat = true;
  r.reasoning.tool_names = {kGetWeather};
  return r;
}
Request hard_off(Request r) {
  r.reasoning.mode = ReasoningSpec::Mode::kHardOff;
  return r;
}

// The conversation continued: the delivered reply ids, the end-of-turn id and the next user turn.
std::vector<TokenId> next_chat_turn(const std::vector<TokenId>& prompt, const Out& out) {
  std::vector<TokenId> eot = {kEos};
  eot.insert(eot.end(), kNextTurn.begin(), kNextTurn.end());
  return next_turn(prompt, out, eot);
}

// The cached ids of the turn after `out`: the prompt and the reply (the stop id was sampled, never fed).
int kept(const std::vector<TokenId>& prompt, const Out& out) {
  return static_cast<int>(prompt.size() + out.ids.size());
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

TEST(prefix_gpu_reasoning_off) {
  Fixture& f = need();
  auto e = make_engine(f, true);
  const auto p1 = tool_result_prompt(true);
  const Out o1 = run_one(*e, hard_off(chat(p1, 512, "h:off")));
  check_hard_off(o1.ids, o1.last, "off turn 1");
  REQUIRE(o1.last.finish_reason == FinishReason::kStop);
  REQUIRE(o1.last.stop_token == kEos);
  CHECK_EQ(o1.last.usage.cached_prompt_tokens, 0);
  // Off to off: the same conversation goes on.
  const auto p2 = next_chat_turn(p1, o1);
  const Out o2 = run_one(*e, hard_off(chat(p2, 512, "h:off")));
  check_hard_off(o2.ids, o2.last, "off turn 2");
  REQUIRE(o2.last.finish_reason == FinishReason::kStop);
  REQUIRE(o2.last.stop_token == kEos);
  CHECK_EQ(o2.last.usage.cached_prompt_tokens, kept(p1, o1));
  // A third off turn at temperature 0.7 (no seed: a seeded request starts on a fresh sequence).
  const auto p3 = next_chat_turn(p2, o2);
  Request r3 = hard_off(chat(p3, 512, "h:off"));
  r3.sampling.temperature = 0.7f;
  const Out o3 = run_one(*e, r3);
  check_hard_off(o3.ids, o3.last, "off turn 3 (T 0.7)");
  CHECK_EQ(o3.last.usage.cached_prompt_tokens, kept(p2, o2));
  // Another tenant with the same ids does not reuse it and is banned as well.
  const Out ox = run_one(*e, hard_off(chat(p2, 512, "h:other")));
  check_hard_off(ox.ids, ox.last, "another tenant");
  CHECK_EQ(ox.last.usage.cached_prompt_tokens, 0);
  std::printf("  off turns: cached %d of %zu, then %d of %zu; replies %zu / %zu / %zu tokens\n",
              o2.last.usage.cached_prompt_tokens, p2.size(), o3.last.usage.cached_prompt_tokens, p3.size(), o1.ids.size(),
              o2.ids.size(), o3.ids.size());
}

TEST(prefix_gpu_reasoning_off_then_on) {
  // The ban of an off turn does not stay on the reused sequence. The on turn's prompt ends in the reply's
  // <|message_model|>, so its first sample is the header choice. It shows something only where the cold engine's choice
  // is <|content_thinking|> by a margin: the prompts are tried until one gives that.
  Fixture& f = need();
  int bites = 0;
  for (const ChatCase& c : thinking_cases()) {
    auto make = [&](std::vector<TokenId> p, int n) {
      Request r = chat(std::move(p), n, "h:mix");
      if (!c.tools) r.reasoning.tool_names.clear();
      return r;
    };
    auto e = make_engine(f, true);
    const Out o1 = run_one(*e, hard_off(make(c.prompt, 512)));
    check_hard_off(o1.ids, o1.last, "off turn 1");
    if (o1.last.finish_reason != FinishReason::kStop || o1.last.stop_token != kEos) {
      std::printf("  %s: the off turn did not end in 512 tokens, next prompt\n", c.name);
      continue;
    }
    auto p2 = next_chat_turn(c.prompt, o1);
    p2.push_back(reply_ids::kMessageModel);
    Request r2 = make(p2, 16);
    r2.sampling.logprobs = true;
    r2.sampling.top_logprobs = 2;
    const Out on = run_one(*e, r2);
    CHECK_EQ(on.last.usage.cached_prompt_tokens, kept(c.prompt, o1));
    e.reset();
    auto cold_e = make_engine(f, false);
    const Out cold = run_one(*cold_e, r2);
    REQUIRE(!on.ids.empty() && !cold.ids.empty() && cold.first_top.size() == 2u);
    const double gap = cold.first_top[0].logprob - cold.first_top[1].logprob;
    const bool bite = cold.ids[0] == reply_ids::kContentThinking && gap > 0.5;
    std::printf("  %s, on after off: cached %d; header choice hit %d, cold %d (top-2 gap %.3f nats)%s\n", c.name,
                on.last.usage.cached_prompt_tokens, on.ids[0], cold.ids[0], gap,
                bite ? "" : ": a stale ban would not show here");
    if (gap > 0.5) CHECK_EQ(on.ids[0], cold.ids[0]);
    if (bite) {
      CHECK_EQ(on.ids[0], reply_ids::kContentThinking);
      ++bites;
      break;
    }
  }
  if (bites == 0) {
    std::printf("  NOT EXERCISED: no prompt where the model clearly thinks after an off turn\n");
    if (ts::test::current_failures() == 0) SKIP("no prompt where the model clearly thinks after an off turn");
  }
}

TEST(prefix_gpu_reasoning_budget) {
  Fixture& f = need();
  // How long each prompt thinks without a budget; the longest is used.
  ChatCase best{"", {}, false};
  int free_tokens = -1;
  {
    auto e = make_engine(f, false);
    for (const ChatCase& c : thinking_cases()) {
      Request r = chat(c.prompt, 400, "h:free");
      if (!c.tools) r.reasoning.tool_names.clear();
      const Out o = run_one(*e, r);
      std::printf("  %s, no budget: %d reasoning tokens\n", c.name, o.last.usage.reasoning_tokens);
      if (o.last.usage.reasoning_tokens > free_tokens) {
        free_tokens = o.last.usage.reasoning_tokens;
        best = c;
      }
    }
  }
  if (free_tokens < 4) SKIP("no prompt thinks for 4 tokens: no forced close to test");
  auto e = make_engine(f, true);
  for (int b : {4, 32}) {
    if (free_tokens < b) {
      std::printf("  budget %d: not exercised (the free run has %d reasoning tokens)\n", b, free_tokens);
      continue;
    }
    const std::string tenant = "h:b" + std::to_string(b);
    auto budgeted = [&](const std::vector<TokenId>& p) {
      Request r = chat(p, 512, tenant);
      if (!best.tools) r.reasoning.tool_names.clear();
      r.reasoning.budget_tokens = b;
      return r;
    };
    const Out o1 = run_one(*e, budgeted(best.prompt));
    check_budget(o1.ids, o1.last, b, "budget turn 1");
    std::printf("  %s, budget %d: turn 1 %d reasoning tokens%s\n", best.name, b, o1.last.usage.reasoning_tokens,
                o1.last.usage.reasoning_budget_hit ? " (forced close)" : "");
    REQUIRE(o1.last.usage.reasoning_budget_hit);  // the forced ids are in the history that turn 2 reuses
    REQUIRE(o1.last.finish_reason == FinishReason::kStop);
    REQUIRE(o1.last.stop_token == kEos);
    const auto p2 = next_chat_turn(best.prompt, o1);
    const Out o2 = run_one(*e, budgeted(p2));
    check_budget(o2.ids, o2.last, b, "budget turn 2");
    const int hist = kept(best.prompt, o1);
    // Histories under prefix_cache_min_tokens are not kept.
    CHECK_EQ(o2.last.usage.cached_prompt_tokens, hist >= sched::SchedulerOptions().prefix_cache_min_tokens ? hist : 0);
    std::printf("  budget %d: turn 2 cached %d of %zu, %d reasoning tokens%s\n", b, o2.last.usage.cached_prompt_tokens, p2.size(),
                o2.last.usage.reasoning_tokens, o2.last.usage.reasoning_budget_hit ? " (forced close)" : "");
  }
}
