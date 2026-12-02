// lm::BlockSampler and lm::BlockOps under the core, on the host backend: what they pass to the launchers, the history
// per slot, log-probabilities without a blocking copy, refusals, and that a step stays capturable.
#include <algorithm>
#include <cmath>
#include <cstring>

#include "lm/block_ops.h"
#include "lm/block_sampler.h"
#include "lm/host_blocks.h"
#include "lm/lm_runner.h"
#include "lm/rig.h"

using namespace ts;
using namespace ts::test_lm;
using ts::lm::BlockSampler;
using ts::sched::SampledToken;
namespace bs = ts::blocks::sampler;

namespace {

lm::LmModel block_model(const FakeModelConfig& cfg, std::shared_ptr<FakeProbe> probe, const std::vector<int32_t>& bans = {60}) {
  lm::LmModel m = fake_model(cfg, std::move(probe));
  m.sampler = std::move(BlockSampler::create(cfg.sample_rows, bans)).value();
  m.ops = std::make_unique<lm::BlockOps>();
  return m;
}

struct AdapterRig {
  std::unique_ptr<backend::host::HostDevice> dev = backend::host::create_host_device(host_options());
  std::shared_ptr<FakeProbe> probe = std::make_shared<FakeProbe>();
  FakeModelConfig cfg;
  std::unique_ptr<lm::LmRunner> run;
  explicit AdapterRig(FakeModelConfig c = FakeModelConfig(), lm::CoreOptions o = lm::CoreOptions()) : cfg(resolved(std::move(c))) {
    auto core = lm::StepCore::create(*dev, block_model(cfg, probe), o);
    REQUIRE_OK(core.status());
    run = std::make_unique<lm::LmRunner>(std::move(core).value());
    host_blocks_log() = HostBlocksLog();
  }
  bool clean() const {
    if (dev->violations()) std::fprintf(stderr, "    host backend: %s\n", dev->last_violation().c_str());
    return probe->violations == 0 && dev->violations() == 0;
  }
  int start(const Hist& p, engine::SamplingParams sp, SampledToken* t, int top = -1) {
    const int s = *run->add_sequence(400);
    CHECK_OK(run->set_sampling(s, sp, 1));
    CHECK_OK(run->prefill(s, p.data(), static_cast<int>(p.size()), true, top, t));
    return s;
  }
  // The device's history of a slot; the stream is synchronized after every step.
  std::vector<uint32_t> seen(int seq) const {
    const size_t w = static_cast<size_t>(bs::mask_words(cfg.sample_rows));
    const uint32_t* p = host_blocks_log().last.seen + static_cast<size_t>(seq) * w;
    return std::vector<uint32_t>(p, p + w);
  }
};

engine::SamplingParams params(float rep = 1.0f) {
  engine::SamplingParams p;
  p.temperature = 0.0f;
  p.repetition_penalty = rep;
  return p;
}
bool has(const std::vector<uint32_t>& bits, int id) { return (bits[static_cast<size_t>(id >> 5)] >> (id & 31)) & 1u; }

}  // namespace

TEST(adapter_tokens_match_the_oracle) {
  for (bool graphs : {true, false}) {
    lm::CoreOptions o;
    o.graphs = graphs;
    AdapterRig r(FakeModelConfig(), o);
    std::vector<Hist> h;
    std::vector<int> seqs;
    std::vector<SampledToken> t(3);
    for (int i = 0; i < 3; ++i) {
      h.push_back(ids(20 + 70 * i, i));  // one, two and three chunks
      seqs.push_back(r.start(h[static_cast<size_t>(i)], params(), &t[static_cast<size_t>(i)]));
    }
    for (int step = 0; step < 24; ++step) {
      for (size_t i = 0; i < 3; ++i) {
        CHECK_OK(t[i].error);
        CHECK_EQ(t[i].id, fake_token(h[i], r.cfg));
        h[i].push_back(t[i].id);
      }
      CHECK_OK(r.run->decode(seqs, {-1, -1, -1}, &t));  // three rows in a bucket of four: one inactive row
    }
    CHECK(r.clean());
    CHECK_OK(r.run->remove_sequence(seqs[1]));
  }
}

// A decode graph records the two core kernels and the sampler once; replays call no launcher.
TEST(adapter_step_is_captured) {
  AdapterRig r;
  SampledToken t;
  const int s = r.start(ids(10), params(), &t);
  std::vector<SampledToken> out;
  CHECK_OK(r.run->decode({s}, {-1}, &out));
  const int samples = host_blocks_log().samples;
  const uint64_t allocs = r.dev->count(Op::kAlloc);
  for (int i = 0; i < 20; ++i) CHECK_OK(r.run->decode({s}, {-1}, &out));
  CHECK_EQ(host_blocks_log().samples, samples);
  CHECK_EQ(r.dev->count(Op::kAlloc), allocs);
  CHECK(r.clean());
}

TEST(adapter_encode) {
  auto sp = std::move(BlockSampler::create(1000, {7, 8})).value();
  CHECK_EQ(sp->params_bytes(), sizeof(bs::SampleParams));
  CHECK_EQ(sp->mask_words(), 32);
  CHECK(sp->can_ban());
  CHECK(!std::move(BlockSampler::create(1000, {})).value()->can_ban());
  lm::SampleParams p;
  p.temperature = 0.6f;
  p.top_p = 0.95f;
  p.min_p = 0.01f;
  p.presence_penalty = 0.5f;
  p.frequency_penalty = 0.25f;
  p.repetition_penalty = 1.1f;
  p.top_k = 20;
  p.seed = 0x123456789abcull;
  bs::SampleParams d;
  sp->encode(p, &d);
  CHECK_EQ(d.temperature, 0.6f);
  CHECK_EQ(d.top_p, 0.95f);
  CHECK_EQ(d.min_p, 0.01f);
  CHECK_EQ(d.presence_penalty, 0.5f);
  CHECK_EQ(d.frequency_penalty, 0.25f);
  CHECK_EQ(d.repetition_penalty, 1.1f);
  CHECK_EQ(d.top_k, 20);
  CHECK_EQ(d.n_bias, 0);
  CHECK_EQ(d.seed, 0x123456789abcull);
  CHECK_EQ(d.flags, 0u);
  p.use_mask = p.ban = true;
  p.logprobs = 0;
  sp->encode(p, &d);
  CHECK_EQ(d.flags, uint32_t{bs::kSampleUseMask | bs::kSampleBan | bs::kSampleLogprobs});
  CHECK_EQ(d.top_logprobs, 0);
  p.logprobs = 20;
  sp->encode(p, &d);
  CHECK_EQ(d.top_logprobs, 20);
}

// Slices of a prompt add up; a new sequence in the slot starts empty; the ids outside the vocabulary are ignored.
TEST(adapter_prompt_history_in_slices) {
  lm::CoreOptions o;
  o.max_seqs = 2;
  AdapterRig r(FakeModelConfig(), o);
  SampledToken t;
  const int s = *r.run->add_sequence(400);
  CHECK_OK(r.run->set_sampling(s, params(1.3f), 1));
  Hist a = ids(150), b = ids(30, 5);  // a: three chunks of at most 64
  a[3] = 1100;                        // an embedding row that cannot be sampled
  CHECK_OK(r.run->prefill(s, a.data(), 150, false, -1, nullptr));
  CHECK_OK(r.run->prefill(s, b.data(), 30, true, -1, &t));
  CHECK_EQ(host_blocks_log().marks, 4);
  auto seen = r.seen(s);
  size_t bits = 0;
  for (uint32_t w : seen) bits += static_cast<size_t>(__builtin_popcount(w));
  std::vector<char> want(1000, 0);
  for (const Hist* h : {&a, &b})
    for (int32_t id : *h)
      if (id < 1000) want[static_cast<size_t>(id)] = 1;
  want[static_cast<size_t>(t.id)] = 1;
  size_t n = 0;
  for (int i = 0; i < 1000; ++i) {
    n += static_cast<size_t>(want[static_cast<size_t>(i)]);
    CHECK_EQ(has(seen, i), want[static_cast<size_t>(i)] != 0);
  }
  CHECK_EQ(bits, n);
  const uint16_t* counts = host_blocks_log().last.counts + static_cast<size_t>(s) * bs::counts_ld(1000);
  for (int i = 0; i < 1000; ++i) CHECK_EQ(counts[i], i == t.id ? 1 : 0);
  // Another slot is untouched by it, and the slot itself starts empty for its next user.
  CHECK_OK(r.run->remove_sequence(s));
  const int s2 = *r.run->add_sequence(400);
  CHECK_EQ(s2, s);
  CHECK_OK(r.run->set_sampling(s2, params(), 1));  // no repetition penalty: the prompt is not marked
  CHECK_OK(r.run->prefill(s2, b.data(), 30, true, -1, &t));
  seen = r.seen(s2);
  for (int i = 0; i < 1000; ++i) CHECK_EQ(has(seen, i), i == t.id);
  CHECK(r.clean());
}

TEST(adapter_logprobs_without_a_blocking_copy) {
  AdapterRig r;
  const double want = 20.0 - std::log(std::exp(20.0) + 999.0);  // the fake's logits: 20 at the sampled id, 0 at the others
  SampledToken t;
  Hist h = ids(12);
  const int a = r.start(h, params(), &t, 3);
  CHECK_NEAR(t.logprob, want, 1e-5);
  REQUIRE(t.top.size() == 3u);
  CHECK_EQ(t.top[0].id, t.id);
  CHECK_EQ(t.top[1].id, 0);  // ties: the lower id
  CHECK_EQ(t.top[2].id, 1);
  const int b = r.start(ids(40, 2), params(), &t);
  CHECK_EQ(t.logprob, 0.0f);
  std::vector<SampledToken> out;
  CHECK_OK(r.run->decode({a, b}, {3, -1}, &out));  // the batch is set here
  uint64_t blocking = r.dev->count(Op::kCopyToHost);
  for (int i = 0; i < 5; ++i) {
    const uint64_t async = r.dev->count(Op::kCopyToHostAsync), to_dev = r.dev->count(Op::kCopyToDeviceAsync);
    CHECK_OK(r.run->decode({a, b}, {3, -1}, &out));
    CHECK_NEAR(out[0].logprob, want, 1e-5);
    CHECK_EQ(out[0].top.size(), 3u);
    CHECK_EQ(out[0].top[0].id, out[0].id);
    CHECK_EQ(out[1].logprob, 0.0f);
    CHECK(out[1].top.empty());
    CHECK_EQ(r.dev->count(Op::kCopyToHostAsync) - async, 2u);  // ids with errors, log-probabilities
    CHECK_EQ(r.dev->count(Op::kCopyToDeviceAsync), to_dev);    // the same request: nothing is sent again
  }
  CHECK_EQ(r.dev->count(Op::kCopyToHost), blocking);
  // Off again: one copy a step.
  CHECK_OK(r.run->decode({a, b}, {-1, -1}, &out));
  uint64_t async = r.dev->count(Op::kCopyToHostAsync);
  CHECK_OK(r.run->decode({a, b}, {-1, -1}, &out));
  CHECK_EQ(r.dev->count(Op::kCopyToHostAsync) - async, 1u);
  // The sampled id only; then more than the device gives: from the logits row, as without device log-probabilities.
  CHECK_OK(r.run->decode({a, b}, {-1, 0}, &out));
  CHECK_NEAR(out[1].logprob, want, 1e-5);
  CHECK(out[1].top.empty());
  CHECK_EQ(r.dev->count(Op::kCopyToHost), blocking);
  CHECK_OK(r.run->decode({a, b}, {-1, 25}, &out));
  CHECK_EQ(out[1].top.size(), 25u);
  CHECK_NEAR(out[1].logprob, want, 1e-5);
  CHECK_EQ(r.dev->count(Op::kCopyToHost), blocking + 1);
  // set_sampling forgets what an earlier request asked.
  CHECK_OK(r.run->decode({a, b}, {5, -1}, &out));
  CHECK_OK(r.run->set_sampling(a, params(), 9));
  CHECK_OK(r.run->decode({a, b}, {-1, -1}, &out));
  CHECK_EQ(out[0].logprob, 0.0f);
  CHECK(r.clean());
}

TEST(adapter_masks_and_bans) {
  FakeModelConfig c;
  c.script = [](const Hist&) { return std::vector<int32_t>{60, 61}; };
  AdapterRig r(c);
  SampledToken t;
  const int s = r.start(ids(10), params(), &t);
  CHECK_EQ(t.id, 60);
  std::vector<SampledToken> out;
  CHECK(r.run->can_ban_thinking());
  CHECK_OK(r.run->set_thinking_ban(s, true));
  CHECK_OK(r.run->decode({s}, {2}, &out));
  CHECK_EQ(out[0].id, 61);
  CHECK_EQ(out[0].top[0].id, 60);  // log-probabilities are the model's own distribution
  CHECK_EQ(host_blocks_log().last.ban_ids[0], 60);
  CHECK_EQ(host_blocks_log().last.ban_ids[1], -1);
  std::vector<uint32_t> mask(32, 0);
  mask[200 >> 5] |= 1u << (200 & 31);
  CHECK_OK(r.run->set_masks({s}, {mask.data()}));
  CHECK_OK(r.run->decode({s}, {-1}, &out));
  CHECK_EQ(out[0].id, 200);
  CHECK_OK(r.run->set_masks({s}, {nullptr}));
  CHECK_OK(r.run->set_thinking_ban(s, false));
  CHECK_OK(r.run->decode({s}, {-1}, &out));
  CHECK_EQ(out[0].id, 60);
  // A mask that allows nothing: the error bit fails the request.
  std::vector<uint32_t> none(32, 0);
  CHECK_OK(r.run->set_masks({s}, {none.data()}));
  CHECK_OK(r.run->decode({s}, {-1}, &out));
  CHECK(out[0].error.code() == StatusCode::kInternal);
  CHECK(r.clean());
}

TEST(adapter_refusals) {
  CHECK(!BlockSampler::create(0, {}).is_ok());
  CHECK(!BlockSampler::create(bs::kMaxVocab + 1, {}).is_ok());
  CHECK(!BlockSampler::create(1000, {1000}).is_ok());
  CHECK(!BlockSampler::create(1000, {-1}).is_ok());
  CHECK(!BlockSampler::create(1000, std::vector<int32_t>(9, 1)).is_ok());
  // Another shape than the model's.
  auto dev = backend::host::create_host_device(host_options());
  {
    lm::LmModel m = fake_model(FakeModelConfig(), std::make_shared<FakeProbe>());
    m.sampler = std::move(BlockSampler::create(999, {})).value();
    CHECK(!lm::StepCore::create(*dev, std::move(m), lm::CoreOptions()).is_ok());
  }
  auto stream = std::move(dev->create_stream()).value();
  auto sp = std::move(BlockSampler::create(1000, {})).value();
  CHECK(!sp->reset(*stream, 0).is_ok());  // not allocated
  lm::Limits l;
  l.max_seqs = 4;
  l.max_rows = 2;
  l.max_tokens = 64;
  CHECK_OK(sp->allocate(*dev, *stream, l, lm::ModelShape{1200, 1000, 1024}));
  CHECK(sp->build_name() != nullptr);
  CHECK(!sp->reset(*stream, 4).is_ok());
  CHECK(!sp->reset(*stream, -1).is_ok());
  CHECK(!sp->add_prompt(*stream, 4, nullptr, 0).is_ok());
  CHECK(!sp->add_prompt(*stream, 0, nullptr, 3).is_ok());
  CHECK_OK(sp->add_prompt(*stream, 0, nullptr, 0));
  lm::SampleArgs a;
  a.step.rows = 3;
  CHECK(!sp->sample(*stream, a).is_ok());
  a.step.rows = 2;
  a.seqs.max_seqs = 4;
  CHECK(!sp->sample(*stream, a).is_ok());  // no arrays
  a.seqs.max_seqs = 5;
  CHECK(!sp->sample(*stream, a).is_ok());
  CHECK_OK(stream->synchronize());
  // The core: log-probabilities only where the sampler has them, and not more than its width.
  AdapterRig r;
  Rig plain;  // the fake sampler: none
  const int s = *plain.core->add_sequence(50);
  lm::SampleParams p;
  p.logprobs = 0;
  CHECK(!plain.core->device_logprobs());
  CHECK(!plain.core->set_params(s, p).is_ok());
  auto core = lm::StepCore::create(*dev, block_model(r.cfg, r.probe), lm::CoreOptions());
  REQUIRE_OK(core.status());
  const int q = *(*core)->add_sequence(50);
  CHECK_OK((*core)->set_params(q, p));
  p.logprobs = lm::kMaxTopLogprobs + 1;
  CHECK(!(*core)->set_params(q, p).is_ok());
  // The step kernels' argument rules through the adapter.
  lm::BlockOps ops;
  int32_t* d = reinterpret_cast<int32_t*>(static_cast<uintptr_t>(64));  // never read: refused before anything is queued
  CHECK(!ops.gather_inputs(*stream, 0, d, d, d).is_ok());
  CHECK(!ops.step_end(*stream, 1, d, d, d, d, nullptr, nullptr).is_ok());
  CHECK(!ops.step_end(*stream, 1, d, d, d, nullptr, nullptr, d).is_ok());
}

// A launcher that fails inside a step fails the step, and the core stays consistent.
TEST(adapter_launch_failure) {
  AdapterRig r;
  SampledToken t;
  const int s = r.start(ids(10), params(), &t);
  std::vector<SampledToken> out;
  r.dev->fail(Op::kKernel, 4);  // forward: two kernels, then the sampler, then step_end
  CHECK(!r.run->decode({s}, {-1}, &out).is_ok());
  CHECK(!r.run->decode({s}, {-1}, &out).is_ok());  // the sequence is unusable
  CHECK_OK(r.run->remove_sequence(s));
  const int s2 = r.start(ids(10), params(), &t);
  CHECK_OK(r.run->decode({s2}, {-1}, &out));
  CHECK(r.clean());
}

// ---- the prefix cache must not show in the output --------------------------------------------------------

namespace {

// Ranked choices that a repetition penalty reorders: ids the sequence has (early and late ones) first, fresh ids last.
std::vector<int32_t> reordering_script(const Hist& h) {
  const int n = static_cast<int>(h.size());
  return {h[static_cast<size_t>(n * 5 % 11)], h[static_cast<size_t>(n / 2)], h[static_cast<size_t>(n - 1)], 900 + n % 60, 901 + n % 60};
}

}  // namespace

// The scheduler does not continue a sequence for a request with a seed or a penalty (history_free in scheduler.cpp); the
// runner must be right without that guard, so this test drives the runner.
TEST(adapter_continued_request_equals_cold_run) {
  struct Kind {
    const char* name;
    float rep, presence, frequency, temperature;
  };
  const Kind kinds[] = {{"repetition", 1.4f, 0, 0, 0},          {"presence and frequency", 1.0f, 2.0f, 2.0f, 0},
                        {"seeded", 1.0f, 0, 0, 3.0f},           {"seeded, repetition", 1.3f, 0, 0, 2.0f},
                        {"all", 1.2f, 1.5f, 0.5f, 2.0f},        {"none", 1.0f, 0, 0, 0}};
  const auto sampling = [](const Kind& k) {
    engine::SamplingParams p;
    p.temperature = k.temperature;
    p.repetition_penalty = k.rep;
    p.presence_penalty = k.presence;
    p.frequency_penalty = k.frequency;
    return p;
  };
  for (bool block_sampler : {true, false}) {
    size_t differ_from_plain = 0;
    std::vector<int32_t> plain;
    for (int k = 5; k >= 0; --k)  // "none" first
      for (int first : {5, 4, 0}) {  // turn 1's own sampling: a source of stale history
        FakeModelConfig cfg;
        cfg.eot_trigger = -1;
        if (block_sampler) cfg.script = reordering_script;
        cfg = resolved(cfg);
        Hist whole;
        std::vector<int32_t> got[2];
        for (int pass = 0; pass < 2; ++pass) {  // continued, then cold
          auto dev = backend::host::create_host_device(host_options());
          auto probe = std::make_shared<FakeProbe>();
          auto core = lm::StepCore::create(*dev, block_sampler ? block_model(cfg, probe) : fake_model(cfg, probe), lm::CoreOptions());
          REQUIRE_OK(core.status());
          lm::LmRunner run(std::move(core).value());
          const int s = *run.add_sequence(600);
          SampledToken t;
          std::vector<SampledToken> out;
          size_t held = 0;
          if (pass == 0) {
            whole = ids(150);  // three chunks
            CHECK_OK(run.set_sampling(s, sampling(kinds[first]), 5));
            CHECK_OK(run.prefill(s, whole.data(), 150, true, -1, &t));
            whole.push_back(t.id);
            for (int i = 0; i < 12; ++i) {
              CHECK_OK(run.decode({s}, {-1}, &out));
              whole.push_back(out[0].id);
            }
            held = whole.size() - 1;  // the last id is sampled and not fed
            for (int i = 0; i < 90; ++i) whole.push_back(120 + i * 3);
          }
          CHECK_OK(run.set_sampling(s, sampling(kinds[k]), 7));
          const int n = static_cast<int>(whole.size() - held), part = n / 3;  // in two calls
          CHECK_OK(run.prefill(s, whole.data() + held, part, false, -1, nullptr));
          CHECK_OK(run.prefill(s, whole.data() + held + part, n - part, true, -1, &t));
          got[pass].push_back(t.id);
          for (int i = 0; i < 20; ++i) {
            CHECK_OK(run.decode({s}, {-1}, &out));
            got[pass].push_back(out[0].id);
          }
          CHECK_EQ(probe->violations.load(), 0);
          CHECK_EQ(dev->violations(), 0u);
        }
        if (got[0] != got[1])
          std::fprintf(stderr, "    %s after %s, %s sampler: continuing changed the output\n", kinds[k].name, kinds[first].name,
                       block_sampler ? "block" : "fake");
        CHECK(got[0] == got[1]);
        if (k == 5 && first == 5) plain = got[1];
        if (first == 5) differ_from_plain += got[1] != plain;
      }
    if (block_sampler) CHECK_EQ(differ_from_plain, 5u);  // the parameters do something here
  }
}

// A continued request without a repetition penalty pays no uploads; with one, the ids it holds are marked in chunks.
TEST(adapter_continued_request_marks) {
  AdapterRig r;
  SampledToken t;
  const Hist p = ids(150);
  const int s = r.start(p, params(), &t);
  std::vector<SampledToken> out;
  Hist held = p;
  for (int i = 0; i < 20; ++i) {
    held.push_back(i ? out[0].id : t.id);
    CHECK_OK(r.run->decode({s}, {-1}, &out));
  }
  const int32_t last = out[0].id;  // sampled, not fed: not part of what the sequence holds
  auto& log = host_blocks_log();
  log.marks = log.resets = 0;
  CHECK_OK(r.run->set_sampling(s, params(), 3));
  CHECK_EQ(log.marks, 0);
  CHECK_EQ(log.resets, 1);
  CHECK_OK(r.run->set_sampling(s, params(1.2f), 3));
  CHECK_EQ(log.marks, 3);  // 170 ids, chunks of 64
  CHECK_OK(r.run->prefill(s, held.data(), 1, true, -1, &t));
  const auto seen = r.seen(s);
  std::vector<char> want(1000, 0);
  for (int32_t id : held) want[static_cast<size_t>(id)] = 1;
  want[static_cast<size_t>(t.id)] = 1;
  for (int i = 0; i < 1000; ++i) CHECK_EQ(has(seen, i), want[static_cast<size_t>(i)] != 0);
  if (last != t.id && std::find(held.begin(), held.end(), last) == held.end()) CHECK(!has(seen, last));
  CHECK_EQ(log.last.rng_step[s], 1u);
  CHECK(r.clean());
  // A failing launch leaves the sequence unusable, not half marked.
  r.dev->fail(Op::kKernel, 2);
  CHECK(!r.run->set_sampling(s, params(1.2f), 3).is_ok());
  CHECK(!r.run->prefill(s, held.data(), 1, true, -1, &t).is_ok());
  CHECK_OK(r.run->remove_sequence(s));
}
