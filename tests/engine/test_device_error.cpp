// The device error word in sched::Scheduler on the fake runner: a token that carries an error fails
// only its own request (prefill, an earlier prefill slice, a decode row, a speculative round), before any stop rule;
// its sequence is removed and never reaches the prefix cache; the other rows are unaffected; the slot is clean when
// it is used again; one ERROR line without request data.
#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "core/log.h"
#include "core/test.h"
#include "core/timer.h"
#include "engine/fake_runner.h"
#include "core/device_error.h"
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
  explicit Rig(FakeConfig c = FakeConfig(), int spec_tokens = 0) {
    sched::SchedulerOptions o;
    if (spec_tokens > 0) c.max_draft = 8;
    o.info.id = "fake";
    o.info.vocab_size = 200058;
    o.info.end_of_turn = kEot;
    o.info.max_context = c.max_context;
    o.prefix_cache_min_tokens = 8;
    o.spec_tokens = spec_tokens;
    o.spec_max_batch = 4;
    engine = std::make_unique<sched::Scheduler>(std::make_unique<FakeRunner>(c, log), o);
  }
  int ops(const std::string& prefix) {
    int n = 0;
    for (const auto& op : log->snapshot()) n += op.compare(0, prefix.size(), prefix) == 0;
    return n;
  }
  // The scheduler publishes its stats at the end of an iteration.
  bool all_free() {
    Timer t;
    while (t.elapsed_ms() < 10000) {
      const EngineStats s = engine->stats();
      if (s.kv_blocks_total > 0 && s.kv_blocks_used == 0 && s.prefix_cache_sequences == 0 && s.active_requests == 0) return true;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return false;
  }
};

struct ErrorLines {
  std::mutex mu;
  std::vector<std::string> lines;
  ErrorLines() {
    set_log_sink([this](LogLevel l, const std::string& line) {
      std::lock_guard<std::mutex> g(mu);
      if (l == LogLevel::kError) lines.push_back(line);
    });
  }
  ~ErrorLines() { set_log_sink(nullptr); }
  std::vector<std::string> get() {
    std::lock_guard<std::mutex> g(mu);
    return lines;
  }
};

// The first id is 100 + salt: the error hooks know their request by it.
Request make_request(int prompt_len, int max_tokens, int salt, const std::string& tenant = "") {
  Request r;
  r.prompt.push_back(100 + salt);
  for (int i = 1; i < prompt_len; ++i) r.prompt.push_back(200 + (i * 7 + salt * 13) % 800);
  r.sampling.temperature = 0.0f;
  r.sampling.max_tokens = max_tokens;
  r.tenant = tenant;
  return r;
}

struct Out {
  std::vector<TokenId> tokens;
  Event last;
};

Out collect(EventQueue& q) {
  Out o;
  Timer t;
  Event e;
  while (t.elapsed_ms() < 20000) {
    if (!q.pop(&e, 50)) continue;
    if (e.type == Event::Type::kToken) o.tokens.push_back(e.token);
    if (!e.terminal()) continue;
    o.last = e;
    break;
  }
  return o;
}

Out run(Rig& rig, const Request& r) {
  auto h = rig.engine->submit(r);
  REQUIRE_OK(h.status());
  return collect(*h->events);
}

bool has(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

void check_failed(const Out& o, const char* phase, const char* bits) {
  REQUIRE(o.last.type == Event::Type::kError);
  CHECK(o.last.error.code() == StatusCode::kInternal);
  CHECK(has(o.last.error.message(), phase));
  CHECK(has(o.last.error.message(), "device error word"));
  CHECK(has(o.last.error.message(), bits));
}

// Raises `bits` when request `salt` reaches exactly `len` fed ids.
std::function<uint32_t(const std::vector<int32_t>&)> raise_at(int salt, size_t len, uint32_t bits) {
  return [=](const std::vector<int32_t>& h) { return h[0] == 100 + salt && h.size() == len ? bits : 0u; };
}

bool is_prefix(const std::vector<TokenId>& a, const std::vector<TokenId>& b) {
  return a.size() <= b.size() && std::equal(a.begin(), a.end(), b.begin());
}

Request next_turn(const Request& r, const std::vector<TokenId>& out, int max_tokens) {
  Request n = r;
  n.prompt.insert(n.prompt.end(), out.begin(), out.end());
  for (int i = 0; i < 5; ++i) n.prompt.push_back(600 + i);
  n.sampling.max_tokens = max_tokens;
  return n;
}

}  // namespace

TEST(device_error_names) {
  CHECK_EQ(model::device_error_names(0), std::string());
  CHECK_EQ(model::device_error_names(model::kErrNonFinite), std::string("non-finite value"));
  CHECK_EQ(model::device_error_names(model::kErrKvBlockMissing | model::kErrBadToken),
           std::string("KV block missing, token id outside the vocabulary"));
  CHECK_EQ(model::device_error_names(model::kErrPastCap | model::kErrBadSeq | 1u << 31),
           std::string("position past the context cap, bad sequence slot, unknown bit 31"));
}

TEST(device_error_in_prefill) {
  ErrorLines err;
  FakeConfig c;
  c.device_error = raise_at(1, 20, model::kErrNonFinite);
  Rig rig(c);
  Request r = make_request(20, 10, 1, "tenant-name");
  r.tag = "tag-name";
  const Out o = run(rig, r);
  check_failed(o, "prefill", "non-finite value");
  CHECK_EQ(o.tokens.size(), 0u);
  CHECK(rig.all_free());
  CHECK_EQ(rig.ops("rm 0"), 1);
  CHECK_EQ(rig.ops("dec "), 0);
  // One line, with the bits and without anything of the request.
  const auto lines = err.get();
  REQUIRE(lines.size() == 1u);
  CHECK(has(lines[0], "0x4") && has(lines[0], "non-finite value") && has(lines[0], "prefill"));
  CHECK(!has(lines[0], "tenant-name") && !has(lines[0], "tag-name"));
  // The slot is used again and is clean.
  const Out next = run(rig, make_request(20, 10, 2));
  CHECK(next.last.type == Event::Type::kFinished);
  CHECK_EQ(next.tokens.size(), 10u);
  CHECK_EQ(rig.ops("add 0 "), 2);
  CHECK_EQ(err.get().size(), 1u);
  CHECK_EQ(rig.log->errors, 0);
}

// The word is sticky: a bit of an earlier slice fails the request at the slice that samples.
TEST(device_error_in_an_earlier_prefill_slice) {
  ErrorLines err;
  FakeConfig c;
  c.chunk = 256;
  bool raised = false;  // scheduler thread only
  c.device_error = [&raised](const std::vector<int32_t>& h) -> uint32_t {
    if (raised || h[0] != 101) return 0;
    raised = true;
    return model::kErrKvBlockMissing;
  };
  Rig rig(c);
  const Out o = run(rig, make_request(1500, 10, 1));
  check_failed(o, "prefill", "KV block missing");
  CHECK_EQ(o.tokens.size(), 0u);
  CHECK_GE(rig.ops("pf "), 2);
  CHECK(rig.all_free());
  CHECK_EQ(err.get().size(), 1u);
  CHECK_EQ(rig.log->errors, 0);
}

TEST(device_error_in_a_decode_batch) {
  ErrorLines err;
  std::vector<std::vector<TokenId>> solo;
  for (int s = 0; s < 3; ++s) {
    Rig ref;
    solo.push_back(run(ref, make_request(20, 40, s)).tokens);
    CHECK_EQ(solo.back().size(), 40u);
  }
  std::atomic<bool> go{false};
  FakeConfig c;
  auto fail1 = raise_at(1, 20 + 12, model::kErrPastCap);
  c.device_error = [&go, fail1](const std::vector<int32_t>& h) {
    while (!go) std::this_thread::yield();  // the first prefill waits: the others join the same batch
    return fail1(h);
  };
  Rig rig(c);
  std::vector<RequestHandle> h;
  for (int s = 0; s < 3; ++s) {
    auto hs = rig.engine->submit(make_request(20, 40, s));
    REQUIRE_OK(hs.status());
    h.push_back(*hs);
  }
  go = true;
  for (int s = 0; s < 3; ++s) {
    const Out o = collect(*h[s].events);
    if (s == 1) {
      check_failed(o, "decode", "position past the context cap");
      CHECK_EQ(o.tokens.size(), 12u);  // the step that raised the bit delivers nothing
      CHECK(is_prefix(o.tokens, solo[1]));
    } else {
      CHECK(o.last.type == Event::Type::kFinished);
      CHECK(o.tokens == solo[s]);
    }
  }
  CHECK_EQ(rig.log->max_rows, 3);
  CHECK(rig.all_free());
  CHECK_EQ(err.get().size(), 1u);
  CHECK_EQ(rig.log->errors, 0);
}

// The step that ends the request (last token, stop id, end of turn) raises the bit: it fails instead of finishing, and
// its sequence is not kept.
TEST(device_error_never_cached) {
  for (int mode = 0; mode < 4; ++mode) {  // 0: control without an error, 1: last token, 2: stop id, 3: end of turn
    ErrorLines err;
    Rig ref;
    Request r = make_request(50, 8, 1, "u:alice");
    if (mode == 3) r.prompt.push_back(7);  // samples end of turn right after the prompt
    const int plen = static_cast<int>(r.prompt.size());
    const Out want = run(ref, r);
    FakeConfig c;
    size_t at = static_cast<size_t>(plen) + 7;
    if (mode == 2) {
      r.sampling.stop_ids = {want.tokens[4]};
      at = static_cast<size_t>(plen) + 4;
    }
    if (mode == 3) at = static_cast<size_t>(plen);
    if (mode > 0) c.device_error = raise_at(1, at, model::kErrNonFinite);
    Rig rig(c);
    const Out o = run(rig, r);
    if (mode == 0) {
      CHECK(o.last.type == Event::Type::kFinished);
      const Out n = run(rig, next_turn(r, o.tokens, 4));
      CHECK_EQ(n.last.usage.cached_prompt_tokens, plen + 7);
      continue;
    }
    check_failed(o, mode == 3 ? "prefill" : "decode", "non-finite value");
    CHECK_EQ(o.tokens.size(), mode == 1 ? 7u : mode == 2 ? 4u : 0u);
    CHECK(rig.all_free());
    CHECK_EQ(rig.ops("rm 0"), 1);
    const Out n = run(rig, next_turn(r, o.tokens, 4));
    CHECK(n.last.type == Event::Type::kFinished);
    CHECK_EQ(n.last.usage.cached_prompt_tokens, 0);
    CHECK_GE(err.get().size(), 1u);
    CHECK_EQ(rig.log->errors, 0);
  }
}

// A request that continues an idle sequence and fails takes that sequence with it.
TEST(device_error_in_a_continued_sequence) {
  FakeConfig c;
  std::atomic<size_t> at{0};
  c.device_error = [&at](const std::vector<int32_t>& h) -> uint32_t { return at && h.size() == at ? model::kErrNonFinite : 0u; };
  ErrorLines err;
  Rig rig(c);
  const Request a = make_request(50, 8, 1, "u:alice");
  const Out oa = run(rig, a);
  REQUIRE(oa.last.type == Event::Type::kFinished);
  const Request b = next_turn(a, oa.tokens, 6);
  at = b.prompt.size();
  check_failed(run(rig, b), "prefill", "non-finite value");
  CHECK(rig.all_free());
  CHECK_EQ(rig.ops("add "), 1);  // b did continue a's sequence
  CHECK_EQ(rig.ops("rm "), 1);
  at = 0;
  const Out n = run(rig, b);
  CHECK(n.last.type == Event::Type::kFinished);
  CHECK_EQ(n.last.usage.cached_prompt_tokens, 0);
  CHECK_EQ(err.get().size(), 1u);
  CHECK_EQ(rig.log->errors, 0);
}

TEST(device_error_in_a_speculative_round) {
  ErrorLines err;
  std::vector<std::vector<TokenId>> solo;
  for (int s = 0; s < 2; ++s) {
    Rig ref;
    solo.push_back(run(ref, make_request(20, 40, s)).tokens);
  }
  for (size_t extra = 10; extra < 16; ++extra) {  // the bit at different positions of a round
    std::atomic<bool> go{false};
    FakeConfig c;
    auto fail1 = raise_at(1, 20 + extra, model::kErrBadToken);
    c.device_error = [&go, fail1](const std::vector<int32_t>& h) {
      while (!go) std::this_thread::yield();
      return fail1(h);
    };
    Rig rig(c, 4);
    auto h0 = rig.engine->submit(make_request(20, 40, 0, "u:alice"));
    auto h1 = rig.engine->submit(make_request(20, 40, 1, "u:alice"));
    REQUIRE_OK(h0.status());
    REQUIRE_OK(h1.status());
    go = true;
    const Out o1 = collect(*h1->events);
    const Out o0 = collect(*h0->events);
    check_failed(o1, "speculative round", "token id outside the vocabulary");
    CHECK_LE(o1.tokens.size(), extra);  // nothing of the round that raised the bit
    CHECK(is_prefix(o1.tokens, solo[1]));
    CHECK(o0.last.type == Event::Type::kFinished);
    CHECK(o0.tokens == solo[0]);
    CHECK_GT(o0.last.usage.spec_rounds, 0);
    CHECK_GE(rig.ops("spec 2 "), 1);
    CHECK_EQ(rig.ops("dec 2"), 0);  // the failing row only took rounds
    const Out n = run(rig, next_turn(make_request(20, 40, 1, "u:alice"), o1.tokens, 4));
    CHECK(n.last.type == Event::Type::kFinished);
    CHECK_EQ(n.last.usage.cached_prompt_tokens, 0);
    CHECK_EQ(rig.log->errors, 0);
  }
}

// The last round of a request (it commits the last tokens) raises the bit: failed, not finished and cached.
TEST(device_error_in_the_last_round) {
  ErrorLines err;
  FakeConfig c;
  c.draft_miss = 0;  // every draft is right: rounds of 5 tokens after the prefill's first
  c.device_error = raise_at(1, 20 + 8, model::kErrNonFinite);
  Rig rig(c, 4);
  const Out o = run(rig, make_request(20, 11, 1, "u:alice"));
  check_failed(o, "speculative round", "non-finite value");
  CHECK_EQ(o.tokens.size(), 6u);
  CHECK(rig.all_free());
  CHECK_EQ(err.get().size(), 1u);
  CHECK_EQ(rig.log->errors, 0);
}
