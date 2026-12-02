// The tenant-scoped prefix cache on the fake runner: same-tenant reuse, no reuse (and
// cached_prompt_tokens 0, uncached prefill work and timing) across tenants or without a tenant,
// --single-tenant, images in the key, the key compare (model id, KV format), and LRU eviction of idle
// sequences under KV pressure that never touches a running request.
#include <chrono>
#include <cstdio>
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

struct Rig {
  std::shared_ptr<FakeLog> log = std::make_shared<FakeLog>();
  std::unique_ptr<sched::Scheduler> engine;
  explicit Rig(FakeConfig c = FakeConfig(), sched::SchedulerOptions o = sched::SchedulerOptions()) {
    o.info.id = "fake";
    o.info.vocab_size = 200058;
    o.info.end_of_turn = 200006;
    if (o.info.max_context == 0) o.info.max_context = c.max_context;
    if (o.prefix_cache_min_tokens == 64) o.prefix_cache_min_tokens = 8;
    engine = std::make_unique<sched::Scheduler>(std::make_unique<FakeRunner>(c, log), o);
  }
};

Request make_request(int prompt_len, int max_tokens, int salt, const std::string& tenant) {
  Request r;
  for (int i = 0; i < prompt_len; ++i) r.prompt.push_back(100 + (i * 7 + salt * 13) % 800);
  r.sampling.temperature = 0.0f;
  r.sampling.max_tokens = max_tokens;
  r.tenant = tenant;
  return r;
}

struct Done {
  std::vector<TokenId> tokens;
  Usage usage;
  FinishReason reason = FinishReason::kStop;
  bool ok = false;
};

Done run(sched::Scheduler& e, const Request& r) {
  Done d;
  auto h = e.submit(r);
  if (!h.is_ok()) return d;
  Timer t;
  Event ev;
  while (t.elapsed_ms() < 20000) {
    if (!h->events->pop(&ev, 50)) continue;
    if (ev.type == Event::Type::kToken) d.tokens.push_back(ev.token);
    if (!ev.terminal()) continue;
    d.ok = ev.type == Event::Type::kFinished;
    d.usage = ev.usage;
    d.reason = ev.finish_reason;
    break;
  }
  return d;
}

// The next turn of `r` after it produced `out`: its prompt, every generated token and `extra` new ids.
Request next_turn(const Request& r, const Done& out, int extra, int max_tokens) {
  Request n = r;
  n.prompt.insert(n.prompt.end(), out.tokens.begin(), out.tokens.end());
  for (int i = 0; i < extra; ++i) n.prompt.push_back(600 + i);
  n.sampling.max_tokens = max_tokens;
  return n;
}

// Prompt tokens the runner prefilled for each request, in order ("pf <seq> <n> <last>" summed until a
// last slice).
std::vector<int> prefill_totals(FakeLog& log) {
  std::vector<int> out;
  int sum = 0;
  for (const std::string& op : log.snapshot()) {
    if (op.compare(0, 3, "pf ") != 0) continue;
    int seq = 0, n = 0, last = 0;
    std::sscanf(op.c_str(), "pf %d %d %d", &seq, &n, &last);
    sum += n;
    if (last) {
      out.push_back(sum);
      sum = 0;
    }
  }
  return out;
}

int count_ops(FakeLog& log, const std::string& prefix) {
  int n = 0;
  for (const std::string& op : log.snapshot()) n += op.compare(0, prefix.size(), prefix) == 0;
  return n;
}

int index_of(const std::vector<std::string>& ops, const std::string& op) {
  for (size_t i = 0; i < ops.size(); ++i)
    if (ops[i] == op) return static_cast<int>(i);
  return -1;
}

vision::Image image(uint32_t w, uint32_t h, uint8_t fill) {
  vision::Image img;
  img.width = w;
  img.height = h;
  img.rgb.assign(static_cast<size_t>(w) * h * 3, fill);
  return img;
}

}  // namespace

TEST(prefix_same_tenant_reuses) {
  Rig rig;
  const Request a = make_request(200, 8, 1, "u:alice");
  const Done da = run(*rig.engine, a);
  REQUIRE(da.ok);
  CHECK_EQ(da.usage.cached_prompt_tokens, 0);
  const Request b = next_turn(a, da, 10, 6);
  const Done db = run(*rig.engine, b);
  REQUIRE(db.ok);
  CHECK_EQ(db.usage.cached_prompt_tokens, 200 + 7);
  const auto pf = prefill_totals(*rig.log);
  REQUIRE(pf.size() == 2u);
  CHECK_EQ(pf[1], static_cast<int>(b.prompt.size()) - (200 + 7));
  CHECK_EQ(rig.log->errors, 0);
}

TEST(prefix_other_tenant_identical_prompt_not_reused) {
  FakeConfig c;
  c.prefill_us_per_token = 300;  // a 1,200-token prompt prefills in ~360 ms
  // Cold reference: the same prompts on an engine without the cache.
  sched::SchedulerOptions off;
  off.prefix_cache = false;
  Rig cold(c, off);
  const Request a = make_request(1200, 8, 2, "h:team-a");
  const Done ca = run(*cold.engine, a);
  const Request b = next_turn(a, ca, 12, 6);
  const Done cb = run(*cold.engine, b);
  REQUIRE(ca.ok && cb.ok);

  Rig rig(c);
  const Done da = run(*rig.engine, a);
  REQUIRE(da.ok);
  CHECK(da.tokens == ca.tokens);
  // Another tenant sends exactly the prompt tenant A's next turn would send.
  Request x = b;
  x.tenant = "h:team-b";
  const Done dx = run(*rig.engine, x);
  REQUIRE(dx.ok);
  CHECK_EQ(dx.usage.cached_prompt_tokens, 0);
  CHECK(dx.tokens == cb.tokens);
  // The owner's own next turn still hits (the other tenant did not consume or evict it).
  const Done db = run(*rig.engine, b);
  REQUIRE(db.ok);
  CHECK_EQ(db.usage.cached_prompt_tokens, 1200 + 7);
  CHECK(db.tokens == cb.tokens);
  // Work: the cross-tenant request prefilled its whole prompt; the owner's turn only the suffix.
  const auto pf = prefill_totals(*rig.log);
  REQUIRE(pf.size() == 3u);
  CHECK_EQ(pf[1], static_cast<int>(x.prompt.size()));
  CHECK_EQ(pf[2], static_cast<int>(b.prompt.size()) - (1200 + 7));
  // The work behind the first token, call by call: the cross-tenant request's prefill is the one of an engine without a cache.
  auto prefills = [](FakeLog& log) {
    std::vector<std::string> out;
    for (const std::string& op : log.snapshot()) {
      int seq = 0, n = 0, last = 0;
      if (std::sscanf(op.c_str(), "pf %d %d %d", &seq, &n, &last) == 3) out.push_back(std::to_string(n) + (last ? " last" : ""));
    }
    return out;
  };
  const std::vector<std::string> uncached = prefills(*cold.log), seen = prefills(*rig.log);
  REQUIRE(uncached.size() % 2 == 0 && seen.size() == uncached.size() + 1);  // a and b; then a, x and the hit's one call
  for (size_t i = 0; i < uncached.size(); ++i) CHECK_EQ(seen[i], uncached[i]);
  // Its time, too, is all of that work. Only lower bounds of a time are checked: a sleep cannot end early, but a paused process makes any
  // request slower than another.
  CHECK_GE(dx.usage.time_to_first_token_ms, c.prefill_us_per_token * static_cast<double>(x.prompt.size()) / 1000);
  std::printf("  TTFT ms: cold %.1f, cross-tenant %.1f, same-tenant hit %.1f\n", cb.usage.time_to_first_token_ms,
              dx.usage.time_to_first_token_ms, db.usage.time_to_first_token_ms);
  CHECK_EQ(rig.log->errors, 0);
}

TEST(prefix_no_tenant_no_reuse) {
  Rig rig;
  const Request a = make_request(200, 8, 3, "");
  const Done da = run(*rig.engine, a);
  REQUIRE(da.ok);
  const Done db = run(*rig.engine, next_turn(a, da, 10, 6));
  REQUIRE(db.ok);
  CHECK_EQ(db.usage.cached_prompt_tokens, 0);
  // Neither sequence was kept idle: both were removed, and no headroom was reserved (cap = prompt + max_tokens).
  CHECK_EQ(count_ops(*rig.log, "rm "), 2);
  const auto ops = rig.log->snapshot();
  CHECK_EQ(ops[0], std::string("add 0 208"));
  CHECK_EQ(rig.log->errors, 0);
}

TEST(prefix_single_tenant_mode) {
  sched::SchedulerOptions o;
  o.single_tenant = true;
  Rig rig(FakeConfig(), o);
  const Request a = make_request(200, 8, 4, "");
  const Done da = run(*rig.engine, a);
  const Request b = next_turn(a, da, 10, 6);
  // A request that does carry a tenant id stays in its own scope.
  Request t = b;
  t.tenant = "u:mallory";
  const Done dt = run(*rig.engine, t);
  CHECK_EQ(dt.usage.cached_prompt_tokens, 0);
  const Done db = run(*rig.engine, b);
  CHECK_EQ(db.usage.cached_prompt_tokens, 207);
  CHECK_EQ(rig.log->errors, 0);
}

TEST(prefix_cache_off_ignores_tenant) {
  sched::SchedulerOptions o;
  o.prefix_cache = false;
  Rig rig(FakeConfig(), o);
  const Request a = make_request(200, 8, 5, "u:alice");
  const Done da = run(*rig.engine, a);
  const Done db = run(*rig.engine, next_turn(a, da, 10, 6));
  CHECK_EQ(db.usage.cached_prompt_tokens, 0);
  CHECK_EQ(count_ops(*rig.log, "rm "), 2);
}

TEST(prefix_images_in_the_key) {
  FakeConfig c;
  c.images = true;
  sched::SchedulerOptions o;
  o.info.supports_images = true;
  Rig rig(c, o);
  Request a = make_request(300, 6, 6, "u:alice");
  a.images.push_back(image(64, 48, 10));
  const Done da = run(*rig.engine, a);
  REQUIRE(da.ok);
  const Request b = next_turn(a, da, 10, 4);  // same image, same token ids

  // Same token ids and dimensions, different pixels: not reused (the placeholder ids are identical).
  Request other = b;
  other.images[0].rgb[100] ^= 1;
  const Done d_other = run(*rig.engine, other);
  CHECK_EQ(d_other.usage.cached_prompt_tokens, 0);
  // No images at all: not a continuation of an image sequence either.
  Request none = b;
  none.images.clear();
  const Done d_none = run(*rig.engine, none);
  CHECK_EQ(d_none.usage.cached_prompt_tokens, 0);
  // The same pixels, plus a second image in the new turn: reused, and only the new image is encoded.
  Request same = b;
  same.images.push_back(image(32, 32, 99));
  for (int i = 0; i < 4; ++i) same.prompt.push_back(700 + i);
  const Done d_same = run(*rig.engine, same);
  REQUIRE(d_same.ok);
  CHECK_EQ(d_same.usage.cached_prompt_tokens, 300 + 5);
  const auto ops = rig.log->snapshot();
  // a's image, `other`'s image, then the hit's one new image (`none` has no images)
  std::vector<std::string> img_ops;
  for (const auto& op : ops)
    if (op.compare(0, 4, "img ") == 0) img_ops.push_back(op);
  REQUIRE(img_ops.size() == 3u);
  CHECK_EQ(img_ops[0], "img 0 1 " + std::to_string(a.prompt.size()));
  CHECK_EQ(img_ops[2], "img 0 1 " + std::to_string(same.prompt.size() - 305));  // seq 0 continued: the suffix, one image
  CHECK_EQ(rig.log->errors, 0);
}

TEST(prefix_text_turn_then_image_turn) {
  FakeConfig c;
  c.images = true;
  sched::SchedulerOptions o;
  o.info.supports_images = true;
  Rig rig(c, o);
  const Request a = make_request(200, 6, 14, "u:alice");  // text only
  const Done da = run(*rig.engine, a);
  REQUIRE(da.ok);
  Request b = next_turn(a, da, 10, 4);
  b.images.push_back(image(40, 40, 3));  // the first image arrives in turn 2
  const Done db = run(*rig.engine, b);
  REQUIRE(db.ok);
  CHECK_EQ(db.usage.cached_prompt_tokens, 205);
  // set_images got only the new suffix (the fake logs the prompt length it was given)
  bool seen = false;
  for (const auto& op : rig.log->snapshot()) seen = seen || op == "img 0 1 " + std::to_string(b.prompt.size() - 205);
  CHECK(seen);
  CHECK_EQ(rig.log->errors, 0);
}

TEST(prefix_key_compare) {
  sched::PrefixKey k;
  k.tenant = "u:a";
  k.model = "m";
  k.kv_format = "fp16";
  k.images = {"i1"};
  sched::PrefixKey r = k;
  CHECK(sched::prefix_key_matches(k, r));
  r.images.push_back("i2");
  CHECK(sched::prefix_key_matches(k, r));   // more images in the new turn
  CHECK(!sched::prefix_key_matches(r, k));  // fewer
  r = k;
  r.tenant = "u:b";
  CHECK(!sched::prefix_key_matches(k, r));
  r = k;
  r.model = "m2";
  CHECK(!sched::prefix_key_matches(k, r));
  r = k;
  r.kv_format = "fp8e4m3";
  CHECK(!sched::prefix_key_matches(k, r));
  r = k;
  r.images = {"i3"};
  CHECK(!sched::prefix_key_matches(k, r));
  // image keys: pixels and dimensions both count
  const auto a = sched::image_key(image(4, 6, 1));
  CHECK_EQ(a.size(), 32u);
  CHECK_EQ(a, sched::image_key(image(4, 6, 1)));
  CHECK(a != sched::image_key(image(6, 4, 1)));
  CHECK(a != sched::image_key(image(4, 6, 2)));
}

TEST(prefix_eviction_lru_under_pressure) {
  using ts::test_engine::fake_blocks_for_cap;
  FakeConfig c;
  c.max_seqs = 4;
  c.decode_ms = 2.0;
  sched::SchedulerOptions o;
  o.prefix_cache_headroom = 64;
  // Idle sequences of cap 168 (100 + 4, + 64 headroom), a running one of cap 300 + 64, 300 blocks spare.
  const int idle_blocks = fake_blocks_for_cap(168), run_blocks = fake_blocks_for_cap(364);
  c.blocks = 2 * idle_blocks + run_blocks + 300;
  Rig rig(c, o);
  const Request a1 = make_request(100, 4, 7, "u:a");
  const Done d_a1 = run(*rig.engine, a1);  // idle seq 0
  const Done d_b1 = run(*rig.engine, make_request(100, 4, 8, "u:b"));  // idle seq 1
  REQUIRE(d_a1.ok && d_b1.ok);
  const Request a2 = next_turn(a1, d_a1, 5, 3);
  const Done d_a2 = run(*rig.engine, a2);  // continues seq 0: now the most recently used
  CHECK_EQ(d_a2.usage.cached_prompt_tokens, 103);

  // A long request runs (seq 2) ...
  Request r = make_request(100, 200, 9, "u:c");
  auto hr = rig.engine->submit(r);
  REQUIRE_OK(hr.status());
  Event ev;
  REQUIRE(hr->events->pop(&ev, 5000) && ev.type == Event::Type::kToken);
  // ... and a request that needs one idle sequence's blocks arrives: only the LRU one (b's) goes.
  const Done dn = run(*rig.engine, make_request(150, 50, 10, "u:d"));
  REQUIRE(dn.ok);
  int delivered = 1;
  while (hr->events->pop(&ev, 5000)) {
    if (ev.terminal()) break;
    delivered += 1;
  }
  CHECK(ev.type == Event::Type::kFinished && ev.finish_reason == FinishReason::kLength);
  CHECK_EQ(delivered, 200);  // the running request was not disturbed
  const auto ops = rig.log->snapshot();
  const int rm_b = index_of(ops, "rm 1");
  CHECK_GE(rm_b, 0);
  CHECK_EQ(index_of(ops, "rm 0"), -1);  // a's sequence survived
  CHECK_EQ(index_of(ops, "rm 2"), -1);  // the running request's sequence was never removed
  CHECK_LT(rm_b, index_of(ops, "add 1 264"));  // n: cap 200, + 64 headroom once b's blocks are back
  // a's next turn still hits.
  const Done d_a3 = run(*rig.engine, next_turn(a2, d_a2, 3, 4));
  CHECK_EQ(d_a3.usage.cached_prompt_tokens, static_cast<int>(a2.prompt.size()) + 2);
  CHECK_EQ(rig.log->errors, 0);
}

TEST(prefix_eviction_only_when_it_helps) {
  using ts::test_engine::fake_blocks_for_cap;
  FakeConfig c;
  c.max_seqs = 4;
  c.decode_ms = 2.0;
  sched::SchedulerOptions o;
  o.prefix_cache_headroom = 0;
  // One idle sequence (cap 104) and a running one (cap 300); the next request needs more than the free
  // blocks plus the idle sequence's, so it waits for the running one instead of evicting for nothing.
  c.blocks = fake_blocks_for_cap(104) + fake_blocks_for_cap(300) + 100;
  Rig rig(c, o);
  const Done d_a = run(*rig.engine, make_request(100, 4, 11, "u:a"));  // idle seq 0
  REQUIRE(d_a.ok);
  auto hr = rig.engine->submit(make_request(100, 200, 12, ""));  // seq 1, removed when it ends
  REQUIRE_OK(hr.status());
  Event ev;
  REQUIRE(hr->events->pop(&ev, 5000) && ev.type == Event::Type::kToken);
  const Done dn = run(*rig.engine, make_request(250, 50, 13, "u:b"));  // cap 300
  REQUIRE(dn.ok);
  while (hr->events->pop(&ev, 5000) && !ev.terminal()) {
  }
  const auto ops = rig.log->snapshot();
  const int rm_run = index_of(ops, "rm 1"), rm_idle = index_of(ops, "rm 0");
  CHECK_GE(rm_run, 0);
  // the idle sequence went only after the running request ended (when evicting it did help)
  CHECK(rm_idle < 0 || rm_idle > rm_run);
  CHECK_EQ(rig.log->errors, 0);
}

TEST(prefix_cache_ttl_drops_idle_sequences) {
  sched::SchedulerOptions o;
  CHECK_NEAR(o.prefix_cache_ttl_s, 1800.0, 1e-9);
  o.prefix_cache_ttl_s = 0.3;
  Rig rig(FakeConfig(), o);
  const Request a = make_request(100, 4, 21, "u:a");
  const Done d = run(*rig.engine, a);
  REQUIRE(d.ok);
  // Inside the limit: the next turn is a hit, and it starts the clock again.
  const Request b = next_turn(a, d, 4, 4);
  const Done db = run(*rig.engine, b);
  REQUIRE(db.ok);
  CHECK_GT(db.usage.cached_prompt_tokens, 0);
  // Past the limit, with no traffic at all: the sequence is removed, and its turn is not a hit.
  const size_t before = rig.log->snapshot().size();
  Timer t;
  while (t.elapsed_ms() < 5000 && index_of(rig.log->snapshot(), "rm 0") < 0) std::this_thread::sleep_for(std::chrono::milliseconds(20));
  CHECK_GE(index_of(rig.log->snapshot(), "rm 0"), 0);
  CHECK_GT(rig.log->snapshot().size(), before);
  const Done dc = run(*rig.engine, next_turn(b, db, 4, 4));
  REQUIRE(dc.ok);
  CHECK_EQ(dc.usage.cached_prompt_tokens, 0);
  CHECK_EQ(rig.log->errors, 0);
}

TEST(prefix_cache_ttl_zero_keeps_idle_sequences) {
  sched::SchedulerOptions o;
  o.prefix_cache_ttl_s = 0;
  Rig rig(FakeConfig(), o);
  const Request a = make_request(100, 4, 22, "u:a");
  const Done d = run(*rig.engine, a);
  REQUIRE(d.ok);
  std::this_thread::sleep_for(std::chrono::milliseconds(400));
  const Done db = run(*rig.engine, next_turn(a, d, 4, 4));
  REQUIRE(db.ok);
  CHECK_GT(db.usage.cached_prompt_tokens, 0);
}
