// Takes the place of tests/engine/fake_runner.h (by include path) for the scheduler's own scenario tests, which are
// compiled a second time, unchanged, over the real core: FakeRunner here is an LmRunner on a StepCore on the host
// backend, with blocks that sample the same ids. It only adds the operation log, the sleeps and (through single decode
// steps) the speculative rounds of those tests.
#pragma once

#include <algorithm>
#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "lm/fake_blocks.h"
#include "lm/lm_runner.h"
#include "sched/scheduler.h"

namespace ts {
namespace test_engine {

struct FakeConfig {
  int max_seqs = 16;
  int max_batch = 16;
  int max_context = 8192;
  int chunk = 256;
  int blocks = 1 << 22;
  int eot = 200006;
  int eot_trigger = 7;
  double decode_ms = 0.0;
  double prefill_us_per_token = 0.0;
  int mask_words = 0;
  bool images = false;
  int max_draft = 0;
  int draft_miss = 3;
  std::function<std::vector<int32_t>(const std::vector<int32_t>& hist)> script;
  std::function<uint32_t(const std::vector<int32_t>& hist)> device_error;
  bool truncate = false;
  bool truncate_fails = false;
  bool can_ban = true;
};

struct FakeLog {
  std::mutex mu;
  std::vector<std::string> ops;
  int max_blocks_used = 0;
  int max_rows = 0;
  int spec_rounds = 0;
  int errors = 0;
  void op(const std::string& s) {
    std::lock_guard<std::mutex> l(mu);
    ops.push_back(s);
  }
  std::vector<std::string> snapshot() {
    std::lock_guard<std::mutex> l(mu);
    return ops;
  }
};

constexpr int kFakeLayers = 48;
inline int fake_blocks_for_cap(int cap) { return (cap + 15) / 16 * kFakeLayers; }

inline test_lm::FakeModelConfig fake_model_config(const FakeConfig& c) {
  test_lm::FakeModelConfig m;
  m.embed_rows = m.sample_rows = 200058;
  m.token_base = 1000;
  m.token_mod = 5000;
  m.eot = c.eot;
  m.eot_trigger = c.eot_trigger;
  m.max_context = c.max_context;
  m.prefill_chunk = c.chunk;
  m.kv = lm::kv_layout(lm::KvType::kFp16, kFakeLayers, 1, 4).value();  // 256 bytes a block
  m.can_ban = c.can_ban;
  m.masks = c.mask_words > 0;
  m.ban_ids = {200008};
  m.script = c.script;
  m.device_error = c.device_error;
  return m;
}
inline int32_t fake_next(const std::vector<int32_t>& hist, float temperature, uint64_t seed, uint64_t rng, const FakeConfig& c) {
  return test_lm::fake_token(hist, fake_model_config(c), temperature, seed, rng);
}

struct FakeHolder {  // outlives the runner's core
  std::unique_ptr<backend::host::HostDevice> device = backend::host::create_host_device(test_lm::host_options());
  std::shared_ptr<test_lm::FakeProbe> probe = std::make_shared<test_lm::FakeProbe>();
  std::unique_ptr<lm::StepCore> make(const FakeConfig& c) {
    lm::CoreOptions o;
    o.max_seqs = c.max_seqs;
    o.max_batch = c.max_batch;
    o.max_context = c.max_context;
    o.prefill_chunk = c.chunk;
    o.stream_recycle = 7;
    const int64_t most = static_cast<int64_t>(c.max_seqs) * fake_blocks_for_cap(c.max_context);
    o.kv_gb = (static_cast<double>(std::min<int64_t>(c.blocks, most)) * 256 + 128) / 1e9;
    return std::move(lm::StepCore::create(*device, test_lm::fake_model(fake_model_config(c), probe), o)).value();
  }
};

class FakeRunner final : private FakeHolder, public lm::LmRunner {
 public:
  FakeRunner(FakeConfig c, std::shared_ptr<FakeLog> log) : lm::LmRunner(make(c)), c_(std::move(c)), log_(std::move(log)) {
    hist_.resize(static_cast<size_t>(c_.max_seqs));
    last_.resize(static_cast<size_t>(c_.max_seqs));
  }

  Result<int> add_sequence(int cap) override {
    auto r = lm::LmRunner::add_sequence(cap);
    note(r.is_ok() || r.status().code() == StatusCode::kResourceExhausted);
    if (!r.is_ok()) return r;
    hist_[static_cast<size_t>(*r)].clear();
    {
      std::lock_guard<std::mutex> l(log_->mu);
      log_->max_blocks_used = std::max(log_->max_blocks_used, blocks_total() - blocks_free());
    }
    log_->op("add " + std::to_string(*r) + " " + std::to_string(cap));
    return r;
  }
  Status remove_sequence(int seq) override {
    Status s = lm::LmRunner::remove_sequence(seq);
    note(s.is_ok());
    if (s.is_ok()) log_->op("rm " + std::to_string(seq));
    return s;
  }
  Status set_thinking_ban(int seq, bool ban) override {
    Status s = lm::LmRunner::set_thinking_ban(seq, ban);
    if (s.is_ok()) log_->op("ban " + std::to_string(seq) + " " + (ban ? "1" : "0"));
    return s;
  }
  Status prefill(int seq, const int32_t* ids, int n, bool last, int top, sched::SampledToken* out) override {
    Status s = lm::LmRunner::prefill(seq, ids, n, last, top, out);
    note(s.is_ok());
    if (!s.is_ok()) return s;
    auto& h = hist_[static_cast<size_t>(seq)];
    h.insert(h.end(), ids, ids + n);
    if (last) last_[static_cast<size_t>(seq)] = out->id;
    log_->op("pf " + std::to_string(seq) + " " + std::to_string(n) + " " + (last ? "1" : "0"));
    if (c_.prefill_us_per_token > 0)
      std::this_thread::sleep_for(std::chrono::microseconds(static_cast<int64_t>(c_.prefill_us_per_token * n)));
    if (last && top >= 0) fake_lp(top, out);
    return s;
  }
  Status decode(const std::vector<int>& seqs, const std::vector<int>& top, std::vector<sched::SampledToken>* out) override {
    log_->op("dec " + std::to_string(seqs.size()));
    {
      std::lock_guard<std::mutex> l(log_->mu);
      log_->max_rows = std::max(log_->max_rows, static_cast<int>(seqs.size()));
    }
    if (c_.decode_ms > 0) std::this_thread::sleep_for(std::chrono::microseconds(static_cast<int64_t>(c_.decode_ms * 1000)));
    TS_RETURN_IF_ERROR(step(seqs, top, out));
    for (size_t i = 0; i < seqs.size(); ++i)
      if (top[i] >= 0) fake_lp(top[i], &(*out)[i]);
    return Status::ok();
  }
  bool can_truncate() const override { return c_.truncate && lm::LmRunner::can_truncate(); }
  Status truncate(int seq, int n) override {
    log_->op("cut " + std::to_string(seq) + " " + std::to_string(n));
    if (c_.truncate_fails) return device_error("planned: truncate failed");
    Status s = lm::LmRunner::truncate(seq, n);
    note(s.is_ok());
    if (s.is_ok()) hist_[static_cast<size_t>(seq)].resize(static_cast<size_t>(n));
    return s;
  }
  int max_draft() const override { return c_.max_draft; }
  Status speculate(const std::vector<int>& seqs, int k, const std::vector<int32_t>& stops,
                   std::vector<std::vector<sched::SampledToken>>* out) override {
    if (c_.max_draft <= 0) return sched::ModelRunner::speculate(seqs, k, stops, out);
    log_->op("spec " + std::to_string(seqs.size()) + " " + std::to_string(k));
    {
      std::lock_guard<std::mutex> l(log_->mu);
      log_->max_rows = std::max(log_->max_rows, static_cast<int>(seqs.size()));
      log_->spec_rounds += 1;
    }
    if (c_.decode_ms > 0) std::this_thread::sleep_for(std::chrono::microseconds(static_cast<int64_t>(c_.decode_ms * 1000)));
    out->assign(seqs.size(), {});
    for (size_t r = 0; r < seqs.size(); ++r) {
      const size_t q = static_cast<size_t>(seqs[r]);
      std::vector<int32_t> h = hist_[q], drafts;
      int32_t prev = last_[q];
      for (int j = 0; j < k; ++j) {
        h.push_back(prev);
        int32_t d = top_choice(h);
        if (c_.draft_miss > 0 && h.size() % static_cast<size_t>(c_.draft_miss) == 0) d += 1;
        drafts.push_back(d);
        prev = d;
      }
      Status err;
      for (int i = 0; i <= k; ++i) {
        std::vector<sched::SampledToken> one;
        TS_RETURN_IF_ERROR(step({seqs[r]}, {-1}, &one));
        if (!one[0].error.is_ok()) err = one[0].error;
        one[0].error = Status::ok();
        (*out)[r].push_back(one[0]);
        if (std::find(stops.begin(), stops.end(), one[0].id) != stops.end() || i == k || one[0].id != drafts[static_cast<size_t>(i)]) break;
      }
      (*out)[r][0].error = err;
    }
    return Status::ok();
  }
  Status set_masks(const std::vector<int>& seqs, const std::vector<const uint32_t*>& masks) override {
    Status s = lm::LmRunner::set_masks(seqs, masks);
    if (c_.mask_words <= 0) return s;
    note(s.is_ok());
    std::string op = "mask " + std::to_string(seqs.size());
    for (const uint32_t* m : masks) {
      int n = 0;
      for (int w = 0; m && w < mask_words(); ++w) n += __builtin_popcount(m[w]);
      op += m ? " " + std::to_string(n) : std::string(" -");
    }
    log_->op(op);
    return s;
  }
  Status set_images(int seq, const std::vector<int32_t>& prompt, const std::vector<vision::Image>& images) override {
    if (!c_.images) return sched::ModelRunner::set_images(seq, prompt, images);
    log_->op("img " + std::to_string(seq) + " " + std::to_string(images.size()) + " " + std::to_string(prompt.size()));
    return Status::ok();
  }

 private:
  Status step(const std::vector<int>& seqs, const std::vector<int>& top, std::vector<sched::SampledToken>* out) {
    Status s = lm::LmRunner::decode(seqs, top, out);
    note(s.is_ok());
    if (!s.is_ok()) return s;
    for (size_t i = 0; i < seqs.size(); ++i) {
      const size_t q = static_cast<size_t>(seqs[i]);
      hist_[q].push_back(last_[q]);
      last_[q] = (*out)[i].id;
    }
    return s;
  }
  int32_t top_choice(const std::vector<int32_t>& h) const {
    if (c_.script) {
      const std::vector<int32_t> r = c_.script(h);
      if (!r.empty()) return r[0];
    }
    return fake_next(h, 0.0f, 0, 0, c_);
  }
  // The scenario tests expect the plain fake's made-up values; test_lm_runner checks the real ones.
  static void fake_lp(int top, sched::SampledToken* out) {
    out->logprob = -0.25f;
    out->top.clear();
    for (int i = 0; i < top; ++i) out->top.push_back({out->id + i, -0.25f - i});
  }
  // The scenarios check `errors`: a failed call, a broken contract in a kernel, a misuse of the device.
  void note(bool ok) {
    const bool clean = ok && probe->violations == 0 && device->violations() == 0;
    if (clean) return;
    std::lock_guard<std::mutex> l(log_->mu);
    log_->errors += 1;
  }

  FakeConfig c_;
  std::shared_ptr<FakeLog> log_;
  std::vector<std::vector<int32_t>> hist_;  // for the drafts only
  std::vector<int32_t> last_;
};

}  // namespace test_engine
}  // namespace ts
