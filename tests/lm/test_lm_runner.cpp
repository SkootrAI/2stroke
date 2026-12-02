// lm::LmRunner: the ModelRunner contract on the core (what the scheduler scenarios do not look at).
#include <cmath>
#include <limits>

#include "lm/lm_runner.h"
#include "lm/rig.h"

using namespace ts;
using namespace ts::test_lm;
using ts::lm::LmRunner;
using ts::sched::SampledToken;

namespace {
struct RunnerRig {
  std::unique_ptr<backend::host::HostDevice> dev = backend::host::create_host_device(host_options());
  std::shared_ptr<FakeProbe> probe = std::make_shared<FakeProbe>();
  FakeModelConfig cfg;
  std::unique_ptr<LmRunner> run;
  explicit RunnerRig(FakeModelConfig c = FakeModelConfig(), lm::CoreOptions o = lm::CoreOptions()) : cfg(resolved(std::move(c))) {
    run = std::make_unique<LmRunner>(std::move(lm::StepCore::create(*dev, fake_model(cfg, probe), o)).value());
  }
  int start(const Hist& p, engine::SamplingParams sp, uint64_t seed, SampledToken* t, int top = -1) {
    const int s = *run->add_sequence(200);
    CHECK_OK(run->set_sampling(s, sp, seed));
    CHECK_OK(run->prefill(s, p.data(), static_cast<int>(p.size()), true, top, t));
    return s;
  }
};
engine::SamplingParams greedy() {
  engine::SamplingParams p;
  p.temperature = 0.0f;
  return p;
}
}  // namespace

TEST(runner_reports_the_core_limits) {
  FakeModelConfig c;
  c.max_context = 40960;
  lm::CoreOptions o;
  o.max_seqs = 5;
  o.max_batch = 3;
  RunnerRig r(c, o);
  CHECK_EQ(r.run->max_seqs(), 5);
  CHECK_EQ(r.run->max_batch(), 3);
  CHECK_EQ(r.run->max_context(), 40960);  // the model's own maximum
  CHECK_EQ(r.run->prefill_chunk(), 64);
  CHECK_EQ(r.run->mask_words(), 32);
  CHECK(r.run->can_ban_thinking());
  CHECK_EQ(r.run->max_draft(), 0);
  CHECK_EQ(r.run->blocks_for_cap(33), 9);
  CHECK_EQ(r.run->blocks_free(), r.run->blocks_total());
  std::vector<std::vector<SampledToken>> spec;
  CHECK(!r.run->speculate({0}, 1, {}, &spec).is_ok());
  CHECK(!r.run->set_images(0, {}, std::vector<vision::Image>(1)).is_ok());
}

TEST(runner_seeded_sampling) {
  RunnerRig r;
  engine::SamplingParams p;
  p.temperature = 0.8f;
  SampledToken t;
  Hist h = ids(40);
  const int s = r.start(h, p, 77, &t);
  for (uint64_t i = 0; i < 20; ++i) {
    CHECK_EQ(t.id, fake_token(h, r.cfg, 0.8f, 77, i));
    h.push_back(t.id);
    std::vector<SampledToken> out;
    CHECK_OK(r.run->decode({s}, {-1}, &out));
    t = out[0];
  }
}

TEST(runner_device_error_status) {
  FakeModelConfig c;
  c.device_error = [](const Hist& h) { return h.size() == 11 ? uint32_t{model::kErrNonFinite | model::kErrPastCap} : 0u; };
  RunnerRig r(c);
  SampledToken t;
  const int a = r.start(ids(10), greedy(), 0, &t);
  CHECK_OK(t.error);
  const int b = r.start(ids(20, 1), greedy(), 0, &t);
  std::vector<SampledToken> out;
  CHECK_OK(r.run->decode({a, b}, {-1, 2}, &out));
  CHECK(out[0].error.code() == StatusCode::kInternal);
  CHECK_EQ(out[0].error.message(), std::string("device error word 0x6 (position past the context cap, non-finite value)"));
  CHECK_OK(out[1].error);
  CHECK_EQ(out[1].top.size(), 2u);
}

// An id the model cannot have sampled is an error, whatever the device says.
TEST(runner_refuses_an_impossible_id) {
  class BadSampler final : public lm::Sampler {
   public:
    int mask_words() const override { return 0; }
    bool can_ban() const override { return false; }
    size_t params_bytes() const override { return 4; }
    void encode(const lm::SampleParams&, void* out) const override { std::memset(out, 0, 4); }
    Status allocate(backend::Device&, backend::Stream&, const lm::Limits&, const lm::ModelShape&) override { return Status::ok(); }
    Status reset(backend::Stream&, int) override { return Status::ok(); }
    Status add_prompt(backend::Stream&, int, const int32_t*, int) override { return Status::ok(); }
    Status sample(backend::Stream& s, const lm::SampleArgs& a) override {
      return backend::host::enqueue(s, "bad", [a] { a.out_token[0] = 1000; });
    }
  };
  auto dev = backend::host::create_host_device(host_options());
  lm::LmModel m = fake_model(FakeModelConfig(), std::make_shared<FakeProbe>());
  m.sampler = std::make_unique<BadSampler>();
  LmRunner run(std::move(lm::StepCore::create(*dev, std::move(m), lm::CoreOptions())).value());
  const int s = *run.add_sequence(50);
  SampledToken t;
  const Hist h = ids(5);
  CHECK_OK(run.prefill(s, h.data(), 5, true, 3, &t));
  CHECK(t.error.code() == StatusCode::kInternal);
  CHECK(t.top.empty());
  const uint32_t mask[32] = {};
  CHECK(!run.set_masks({s}, {mask}).is_ok());  // no masks here
  CHECK(!run.set_thinking_ban(s, true).is_ok());
  CHECK_OK(run.set_thinking_ban(s, false));
}

TEST(runner_logprobs) {
  RunnerRig r;
  SampledToken t;
  const int s = r.start(ids(10), greedy(), 0, &t, 3);
  // the fake's logits: 20 at the sampled id, 0 at the 999 others
  const double want = 20.0 - std::log(std::exp(20.0) + 999.0);
  CHECK_NEAR(t.logprob, want, 1e-6);
  REQUIRE(t.top.size() == 3u);
  CHECK_EQ(t.top[0].id, t.id);
  CHECK_EQ(t.top[1].id, 0);  // ties: the lower id
  CHECK_EQ(t.top[2].id, 1);
  std::vector<SampledToken> out;
  CHECK_OK(r.run->decode({s}, {0}, &out));
  CHECK_NEAR(out[0].logprob, want, 1e-6);
  CHECK(out[0].top.empty());
  CHECK_OK(r.run->decode({s}, {-1}, &out));
  CHECK_EQ(out[0].logprob, 0.0f);
  SampledToken x;
  const float nan = std::numeric_limits<float>::quiet_NaN();
  lm::host_logprobs({1.0f, nan, 1.0f, INFINITY}, 0, 10, &x);
  CHECK_NEAR(x.logprob, std::log(0.5), 1e-6);
  CHECK_EQ(x.top.size(), 4u);
  CHECK_EQ(x.top[0].id, 0);
  CHECK_EQ(x.top[1].id, 2);
  lm::host_logprobs({1.0f}, 5, 0, &x);
  CHECK(std::isinf(x.logprob));
}

// Masks and bans stay on until they are cleared; set_sampling and a new sequence clear both.
TEST(runner_masks_and_bans_are_sticky_and_cleared) {
  FakeModelConfig c;
  c.script = [](const Hist&) { return std::vector<int32_t>{60}; };  // the banned id is the model's first choice
  RunnerRig r(c);
  SampledToken t;
  const int s = r.start(ids(10), greedy(), 0, &t);
  CHECK_EQ(t.id, 60);
  std::vector<SampledToken> out;
  auto step = [&] {
    CHECK_OK(r.run->decode({s}, {-1}, &out));
    return out[0].id;
  };
  CHECK_OK(r.run->set_thinking_ban(s, true));
  CHECK_NE(step(), 60);
  CHECK_NE(step(), 60);
  CHECK_OK(r.run->set_sampling(s, greedy(), 0));
  CHECK_EQ(step(), 60);
  std::vector<uint32_t> m(32, 0);
  m[2] = 1u << 5;
  CHECK_OK(r.run->set_masks({s}, {m.data()}));
  CHECK_EQ(step(), 69);
  CHECK_EQ(step(), 69);  // still masked
  CHECK_OK(r.run->set_masks({s}, {nullptr}));
  CHECK_EQ(step(), 60);
  CHECK_OK(r.run->set_masks({s}, {m.data()}));
  CHECK_OK(r.run->set_sampling(s, greedy(), 0));
  CHECK_EQ(step(), 60);
  CHECK_OK(r.run->set_masks({s}, {m.data()}));
  CHECK_OK(r.run->set_thinking_ban(s, true));
  CHECK_OK(r.run->remove_sequence(s));
  const int q = r.start(ids(10), greedy(), 0, &t);
  CHECK_EQ(q, s);
  CHECK_EQ(t.id, 60);
  CHECK(!r.run->set_masks({3}, {m.data()}).is_ok());
  CHECK(!r.run->set_sampling(3, greedy(), 0).is_ok());
  CHECK(!r.run->set_thinking_ban(3, true).is_ok());
}

TEST(runner_add_sequence_codes) {
  lm::CoreOptions o;
  o.max_seqs = 1;
  RunnerRig r(FakeModelConfig(), o);
  CHECK(r.run->add_sequence(10).is_ok());
  CHECK(r.run->add_sequence(10).status().code() == StatusCode::kResourceExhausted);
}
