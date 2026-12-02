// Prefix truncation in sched::Scheduler: with a runner that can truncate, a prompt that
// leaves an idle history after its stable part cuts and continues it; the tokens are those of a cold run. With a runner
// that cannot, nothing changes. Compiled over the plain fake and over the real core (tests/lm/scenarios).
#include <string>
#include <thread>
#include <vector>

#include "core/log.h"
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

using Ids = std::vector<TokenId>;

struct Rig {
  std::shared_ptr<FakeLog> log = std::make_shared<FakeLog>();
  FakeConfig cfg;
  std::unique_ptr<sched::Scheduler> engine;
  explicit Rig(FakeConfig c = FakeConfig(), bool truncate = true) {
    c.truncate = truncate;
    c.max_context = 2048;
    cfg = c;
    sched::SchedulerOptions o;
    o.info.id = "fake";
    o.info.vocab_size = 200058;
    o.info.end_of_turn = 200006;
    o.info.max_context = c.max_context;
    o.prefix_cache_min_tokens = 16;
    o.prefix_cache_headroom = 500;
    engine = std::make_unique<sched::Scheduler>(std::make_unique<FakeRunner>(c, log), o);
  }
  int ops(const std::string& prefix) {
    int n = 0;
    for (const auto& op : log->snapshot()) n += op.compare(0, prefix.size(), prefix) == 0;
    return n;
  }
};

Ids ids(int n, int salt = 0) {
  Ids v;
  for (int i = 0; i < n; ++i) v.push_back(100 + (i * 7 + salt * 13) % 800);
  return v;
}
Ids cat(Ids a, const Ids& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}
Request request(Ids prompt, int stable, int max_tokens = 10, const std::string& tenant = "t") {
  Request r;
  r.prompt = std::move(prompt);
  r.stable_prefix = stable;
  r.sampling.temperature = 0.0f;
  r.sampling.max_tokens = max_tokens;
  r.tenant = tenant;
  return r;
}

struct Done {
  Ids tokens;
  int cached = -1;
};
Done run(Rig& rig, const Request& r) {
  Done d;
  auto h = rig.engine->submit(r);
  REQUIRE_OK(h.status());
  Timer t;
  Event ev;
  while (t.elapsed_ms() < 20000) {
    if (!h->events->pop(&ev, 50)) continue;
    if (ev.type == Event::Type::kToken) d.tokens.push_back(ev.token);
    if (!ev.terminal()) continue;
    if (ev.type == Event::Type::kFinished) d.cached = ev.usage.cached_prompt_tokens;
    break;
  }
  return d;
}
// Greedy, from the ids alone.
Ids cold(Ids h, int n, const FakeConfig& c) {
  Ids out;
  for (int i = 0; i < n; ++i) {
    out.push_back(test_engine::fake_next(h, 0.0f, 0, 0, c));
    h.push_back(out.back());
  }
  return out;
}
void check(Rig& rig, const Request& r, int cached) {
  const Done d = run(rig, r);
  CHECK_EQ(d.cached, cached);
  CHECK(d.tokens == cold(r.prompt, r.sampling.max_tokens, rig.cfg));
}

}  // namespace

TEST(truncate_hit_at_the_longest_common_prefix) {
  Rig rig;
  const Ids p = ids(100);
  check(rig, request(p, 90), 0);
  // the next prompt: the stable part, three more ids of the old prompt, then something else
  const Ids second = cat(Ids(p.begin(), p.begin() + 93), ids(30, 3));
  check(rig, request(second, 115), 93);
  CHECK_EQ(rig.ops("cut 0 93"), 1);
  CHECK_EQ(rig.ops("add"), 1);
  // now a plain extension
  const Ids third = cat(cat(second, cold(second, 10, rig.cfg)), ids(5, 4));
  check(rig, request(third, 130), 123 + 9);
  CHECK_EQ(rig.ops("cut"), 1);
  // the replies' end only: the new prompt keeps part of the reply
  const Ids reply = cold(third, 10, rig.cfg);
  check(rig, request(cat(cat(third, Ids(reply.begin(), reply.begin() + 4)), ids(20, 9)), 140), static_cast<int>(third.size()) + 4);
  Timer t;
  while (rig.engine->stats().prefix_cache_truncations != 2 && t.elapsed_ms() < 5000) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  CHECK_EQ(rig.engine->stats().prefix_cache_truncations, 2u);
  CHECK_EQ(rig.log->errors, 0);
}

TEST(truncate_not_below_the_stable_part) {
  Rig rig;
  const Ids p = ids(100);
  check(rig, request(p, 90), 0);
  // another conversation with the same first 89 ids: not a hit, and the idle sequence stays whole
  check(rig, request(cat(Ids(p.begin(), p.begin() + 89), ids(30, 3)), 100), 0);
  CHECK_EQ(rig.ops("cut"), 0);
  check(rig, request(cat(cat(p, cold(p, 10, rig.cfg)), ids(5, 4)), 0), 109);
  CHECK_EQ(rig.log->errors, 0);
}

TEST(truncate_without_a_stable_part_keeps_the_whole_prompt) {
  Rig rig;
  const Ids p = ids(100);
  check(rig, request(p, 0), 0);
  check(rig, request(cat(Ids(p.begin(), p.begin() + 99), ids(30, 3)), 0), 0);   // inside the old prompt
  check(rig, request(cat(p, ids(30, 5)), 0), 100);                             // after it: the reply is cut
  CHECK_EQ(rig.ops("cut"), 1);
}

TEST(truncate_same_prompt_again_and_shorter) {
  Rig rig;
  const Ids p = ids(100);
  check(rig, request(p, 80), 0);
  check(rig, request(p, 80), 99);  // one id is left to sample after
  check(rig, request(Ids(p.begin(), p.begin() + 85), 80), 84);
  check(rig, request(Ids(p.begin(), p.begin() + 50), 40), 0);
  CHECK_EQ(rig.log->errors, 0);
}

TEST(truncate_minimum_length_and_scope) {
  Rig rig;
  const Ids p = ids(40);
  check(rig, request(p, 5), 0);
  check(rig, request(cat(Ids(p.begin(), p.begin() + 15), ids(30, 3)), 5), 0);             // under prefix_cache_min_tokens
  check(rig, request(cat(Ids(p.begin(), p.begin() + 20), ids(30, 3)), 5, 10, "other"), 0);  // another tenant
  check(rig, request(cat(Ids(p.begin(), p.begin() + 20), ids(30, 3)), 5, 10, ""), 0);       // no tenant
  Request seeded = request(cat(Ids(p.begin(), p.begin() + 20), ids(30, 3)), 5);
  seeded.sampling.has_seed = true;
  check(rig, seeded, 0);
  CHECK_EQ(rig.ops("cut"), 0);
}

// The longest match wins, cut or not; a cap that does not fit is no hit.
TEST(truncate_chooses_the_longest_and_checks_the_cap) {
  Rig rig;
  const Ids p = ids(60), q = cat(Ids(p.begin(), p.begin() + 50), ids(60, 5));
  check(rig, request(p, 30), 0);
  check(rig, request(q, 110), 50);       // cuts the first
  check(rig, request(p, 55, 10, "u"), 0);
  check(rig, request(cat(Ids(q.begin(), q.begin() + 110), ids(9, 8)), 0), 110);
  check(rig, request(cat(p, ids(1900, 9)), 0, 10, "u"), 0);  // needs more than the idle sequence reserved
  CHECK_EQ(rig.log->errors, 0);
}

TEST(truncate_needs_a_runner_that_can) {
  Rig rig(FakeConfig(), false);
  const Ids p = ids(100);
  check(rig, request(p, 50), 0);
  check(rig, request(cat(Ids(p.begin(), p.begin() + 93), ids(30, 3)), 50), 0);
  check(rig, request(p, 50), 0);
  CHECK_EQ(rig.ops("cut"), 0);
  CHECK_EQ(rig.engine->stats().prefix_cache_truncations, 0u);
}

// A truncation that fails: the idle sequence is dropped, the request runs cold.
TEST(truncate_failure_runs_cold) {
  FakeConfig c;
  c.truncate_fails = true;
  set_log_sink([](LogLevel, const std::string&) {});
  Rig rig(c);
  const Ids p = ids(100);
  check(rig, request(p, 50), 0);
  check(rig, request(cat(Ids(p.begin(), p.begin() + 93), ids(30, 3)), 50), 0);
  set_log_sink(nullptr);
  CHECK_EQ(rig.ops("cut"), 1);
  CHECK_EQ(rig.ops("rm 0"), 1);
}

// Images keep the old rule: only a whole history is continued.
TEST(truncate_not_with_images) {
  FakeConfig c;
  c.images = true;
  c.truncate = true;
  auto log = std::make_shared<FakeLog>();
  sched::SchedulerOptions o;
  o.info.id = "fake";
  o.info.vocab_size = 200058;
  o.info.end_of_turn = 200006;
  o.info.max_context = 2048;
  o.info.supports_images = true;
  o.prefix_cache_min_tokens = 16;
  c.max_context = 2048;
  sched::Scheduler e(std::make_unique<FakeRunner>(c, log), o);
  Request r = request(ids(100), 50);
  vision::Image img;
  img.width = img.height = 2;
  img.rgb.assign(12, 1);
  r.images.push_back(img);
  for (int i = 0; i < 2; ++i) {
    if (i == 1) r.prompt = cat(Ids(r.prompt.begin(), r.prompt.begin() + 93), ids(30, 3));
    auto h = e.submit(r);
    REQUIRE_OK(h.status());
    Event ev;
    while (h->events->pop(&ev, 20000) && !ev.terminal()) {
    }
    CHECK_EQ(ev.usage.cached_prompt_tokens, 0);
  }
}

// Next to running requests, again and again.
TEST(truncate_under_load) {
  Rig rig;
  std::vector<RequestHandle> busy;
  for (int i = 0; i < 4; ++i) busy.push_back(*rig.engine->submit(request(ids(50, 20 + i), 0, 300, "b" + std::to_string(i))));
  Ids p = ids(120);
  for (int i = 0; i < 15; ++i) {
    check(rig, request(p, static_cast<int>(p.size()) - 10), i == 0 ? 0 : static_cast<int>(p.size()) - 8 - 5);
    p = cat(Ids(p.begin(), p.end() - 5), ids(13, 30 + i));
  }
  for (size_t i = 0; i < busy.size(); ++i) {
    Event ev;
    Ids got;
    while (busy[i].events->pop(&ev, 20000) && !ev.terminal()) got.push_back(ev.token);
    CHECK(got == cold(ids(50, 20 + static_cast<int>(i)), 300, rig.cfg));
  }
  CHECK_EQ(rig.log->errors, 0);
}
