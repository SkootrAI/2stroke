// A deterministic sched::ModelRunner without a GPU, for scheduler tests.
//
// Every sequence keeps its fed history. The token sampled after a history is a hash of the whole
// history (and, at temperature > 0, of the seed and the sequence's RNG position, like the device
// sampler), so a continued idle sequence gives the same tokens as a fresh one exactly when the
// scheduler fed it the right ids. A history ending in `eot_trigger` samples the end-of-turn id.
// The runner checks the contracts of model::Inkling2MiniModel it stands in for (caps, KV blocks, batch rows) and
// fails the call like Model would.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "core/device_error.h"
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
  int eot_trigger = 7;          // a history ending in this id samples eot
  double decode_ms = 0.0;       // sleep per decode step
  double prefill_us_per_token = 0.0;
  int mask_words = 0;           // > 0: constrained sampling (a masked sample takes the hash id if allowed,
                                // else the lowest allowed id)
  bool images = false;          // set_images accepted (logged as "img <seq> <count> <prompt ids given>")
  int max_draft = 0;            // > 0: speculate() with drafts up to this length (logged as "spec <rows> <k>")
  int draft_miss = 3;           // the draft after a history whose length is a multiple of this is wrong
  // The model's ranked choices after a history, best first (empty: the hash token). The ban and the mask take
  // the best allowed one; the hash token comes last, then the lowest allowed id.
  std::function<std::vector<int32_t>(const std::vector<int32_t>& hist)> script;
  // Device error bits raised by feeding the last id of `hist` (a prefill call, a decode step, each verify position).
  // Sticky per sequence like the device word, cleared by add_sequence, reported with the next sampled token.
  std::function<uint32_t(const std::vector<int32_t>& hist)> device_error;
  int ban_id = 200008;          // what the thinking ban bans
  bool truncate = false;        // can_truncate (logged as "cut <seq> <n>")
  bool truncate_fails = false;
  bool can_ban = true;          // set_thinking_ban accepted (logged as "ban <seq> <0|1>")
};

// What the runner saw (shared with the test; filled on the scheduler thread).
struct FakeLog {
  std::mutex mu;
  std::vector<std::string> ops;  // "add <seq> <cap>", "rm <seq>", "pf <seq> <n> <last>", "dec <rows>"
  int max_blocks_used = 0;
  int max_rows = 0;
  int spec_rounds = 0;           // speculate() calls
  int errors = 0;                // contract violations seen by the runner
  void op(const std::string& s) {
    std::lock_guard<std::mutex> l(mu);
    ops.push_back(s);
  }
  std::vector<std::string> snapshot() {
    std::lock_guard<std::mutex> l(mu);
    return ops;
  }
};

inline int fake_blocks_for_cap(int cap) {
  const int nb = (cap + 15) / 16;
  return std::min(nb, 64) * 40 + nb * 8;
}

// The token the fake samples after `hist`.
inline int32_t fake_next(const std::vector<int32_t>& hist, float temperature, uint64_t seed, uint64_t rng, const FakeConfig& c) {
  if (!hist.empty() && hist.back() == c.eot_trigger) return c.eot;
  uint64_t h = 1469598103934665603ull;
  for (int32_t id : hist) h = (h ^ static_cast<uint32_t>(id)) * 1099511628211ull;
  if (temperature > 0.0f) h ^= (seed * 0x9e3779b97f4a7c15ull) + rng * 0xbf58476d1ce4e5b9ull;
  h ^= h >> 29;
  return 1000 + static_cast<int32_t>(h % 5000);  // never eot, never the trigger
}

class FakeRunner final : public sched::ModelRunner {
 public:
  explicit FakeRunner(FakeConfig c, std::shared_ptr<FakeLog> log) : c_(c), log_(std::move(log)), seqs_(c.max_seqs), mask_rows_(static_cast<size_t>(c.max_batch)) {
    free_ = c.blocks;
  }

  int max_seqs() const override { return c_.max_seqs; }
  int max_batch() const override { return c_.max_batch; }
  int max_context() const override { return c_.max_context; }
  int prefill_chunk() const override { return c_.chunk; }
  int blocks_total() const override { return c_.blocks; }
  int blocks_free() const override { return free_; }
  int blocks_for_cap(int cap) const override { return fake_blocks_for_cap(cap); }

  Result<int> add_sequence(int cap) override {
    if (cap < 1 || cap > c_.max_context) return bad("add: cap %d", cap);
    const int need = fake_blocks_for_cap(cap);
    if (need > free_) return resource_exhausted("fake: %d blocks needed, %d free", need, free_);
    for (int s = 0; s < c_.max_seqs; ++s)
      if (!seqs_[s].used) {
        seqs_[s] = Seq{};
        seqs_[s].used = true;
        seqs_[s].cap = cap;
        free_ -= need;
        {
          std::lock_guard<std::mutex> l(log_->mu);
          log_->max_blocks_used = std::max(log_->max_blocks_used, c_.blocks - free_);
        }
        log_->op("add " + std::to_string(s) + " " + std::to_string(cap));
        return s;
      }
    return resource_exhausted("fake: no free slot");
  }
  Status remove_sequence(int seq) override {
    if (!valid(seq)) return bad("rm: seq %d", seq);
    free_ += fake_blocks_for_cap(seqs_[seq].cap);
    seqs_[seq] = Seq{};
    log_->op("rm " + std::to_string(seq));
    return Status::ok();
  }
  Status set_sampling(int seq, const engine::SamplingParams& p, uint64_t seed) override {
    if (!valid(seq)) return bad("set_sampling: seq %d", seq);
    seqs_[seq].temperature = p.temperature;
    seqs_[seq].seed = seed;
    seqs_[seq].use_mask = false;  // like Inkling2MiniRunner: a new request's sampling drops the mask and the ban
    seqs_[seq].banned = false;
    return Status::ok();
  }
  bool can_ban_thinking() const override { return c_.can_ban; }
  Status set_thinking_ban(int seq, bool ban) override {
    if (!c_.can_ban) return sched::ModelRunner::set_thinking_ban(seq, ban);
    if (!valid(seq)) return bad("set_thinking_ban: seq %d", seq);
    seqs_[seq].banned = ban;
    log_->op("ban " + std::to_string(seq) + " " + (ban ? "1" : "0"));
    return Status::ok();
  }
  Status prefill(int seq, const int32_t* ids, int n, bool last, int top_lp, sched::SampledToken* out) override {
    if (!valid(seq) || n < 1) return bad("prefill: seq %d n %d", seq, n);
    Seq& s = seqs_[seq];
    if (static_cast<int>(s.hist.size()) + n > s.cap) return bad("prefill past cap: %zu + %d > %d", s.hist.size(), n, s.cap);
    if (s.hist.empty()) s.rng = 0;  // the device sampler resets its RNG position on a fresh sequence
    s.hist.insert(s.hist.end(), ids, ids + n);
    raise(s);
    log_->op("pf " + std::to_string(seq) + " " + std::to_string(n) + " " + (last ? "1" : "0"));
    if (c_.prefill_us_per_token > 0)
      std::this_thread::sleep_for(std::chrono::microseconds(static_cast<int64_t>(c_.prefill_us_per_token * n)));
    if (last) sample(s, 0, top_lp, out);  // the prefill sample reads mask row 0
    return Status::ok();
  }
  Status decode(const std::vector<int>& seqs, const std::vector<int>& top_lp, std::vector<sched::SampledToken>* out) override {
    if (seqs.empty() || static_cast<int>(seqs.size()) > c_.max_batch || top_lp.size() != seqs.size())
      return bad("decode: %zu rows", seqs.size());
    for (size_t i = 0; i < seqs.size(); ++i) {
      if (!valid(seqs[i]) || !seqs_[seqs[i]].sampled) return bad("decode: seq %d not prefilled", seqs[i]);
      for (size_t j = 0; j < i; ++j)
        if (seqs[j] == seqs[i]) return bad("decode: seq %d twice", seqs[i]);
      if (static_cast<int>(seqs_[seqs[i]].hist.size()) + 1 > seqs_[seqs[i]].cap) return bad("decode past cap (seq %d)", seqs[i]);
    }
    {
      std::lock_guard<std::mutex> l(log_->mu);
      log_->max_rows = std::max(log_->max_rows, static_cast<int>(seqs.size()));
    }
    log_->op("dec " + std::to_string(seqs.size()));
    if (c_.decode_ms > 0) std::this_thread::sleep_for(std::chrono::microseconds(static_cast<int64_t>(c_.decode_ms * 1000)));
    out->assign(seqs.size(), sched::SampledToken{});
    for (size_t i = 0; i < seqs.size(); ++i) {
      Seq& s = seqs_[seqs[i]];
      s.hist.push_back(s.last);
      raise(s);
      sample(s, i, top_lp[i], &(*out)[i]);
    }
    return Status::ok();
  }

  // A speculative round like model::Inkling2MiniModel::verify: greedy drafts (the temperature-0 token, wrong after a
  // history length that is a multiple of draft_miss), the target samples every position as decode() would
  // and accepts while the sample equals the draft; a committed stop id ends the row's round.
  int max_draft() const override { return c_.max_draft; }
  Status speculate(const std::vector<int>& seqs, int k, const std::vector<int32_t>& stop_ids,
                   std::vector<std::vector<sched::SampledToken>>* out) override {
    if (c_.max_draft <= 0) return sched::ModelRunner::speculate(seqs, k, stop_ids, out);
    if (seqs.empty() || static_cast<int>(seqs.size()) > c_.max_batch || k < 1 || k > c_.max_draft || stop_ids.size() > 8)
      return bad("spec: %zu rows, k %d, %zu stops", seqs.size(), k, stop_ids.size());
    for (size_t i = 0; i < seqs.size(); ++i) {
      if (!valid(seqs[i]) || !seqs_[seqs[i]].sampled) return bad("spec: seq %d not prefilled", seqs[i]);
      for (size_t j = 0; j < i; ++j)
        if (seqs[j] == seqs[i]) return bad("spec: seq %d twice", seqs[i]);
      if (static_cast<int>(seqs_[seqs[i]].hist.size()) + k + 1 > seqs_[seqs[i]].cap)
        return bad("spec past cap (seq %d: %zu + %d > %d)", seqs[i], seqs_[seqs[i]].hist.size(), k + 1, seqs_[seqs[i]].cap);
      if (seqs_[seqs[i]].use_mask) return bad("spec: seq %d has a mask", seqs[i]);
    }
    {
      std::lock_guard<std::mutex> l(log_->mu);
      log_->max_rows = std::max(log_->max_rows, static_cast<int>(seqs.size()));
      log_->spec_rounds += 1;
    }
    log_->op("spec " + std::to_string(seqs.size()) + " " + std::to_string(k));
    if (c_.decode_ms > 0) std::this_thread::sleep_for(std::chrono::microseconds(static_cast<int64_t>(c_.decode_ms * 1000)));
    out->assign(seqs.size(), {});
    for (size_t r = 0; r < seqs.size(); ++r) {
      Seq& s = seqs_[seqs[r]];
      std::vector<int32_t> h = s.hist, drafts;
      int32_t prev = s.last;
      for (int j = 0; j < k; ++j) {
        h.push_back(prev);
        int32_t d = top_choice(h);  // the drafter knows no ban
        if (c_.draft_miss > 0 && h.size() % static_cast<size_t>(c_.draft_miss) == 0) d += 1;
        drafts.push_back(d);
        prev = d;
      }
      for (int i = 0; i <= k; ++i) {
        s.hist.push_back(s.last);
        raise(s);
        sched::SampledToken t;
        sample(s, r, -1, &t);
        t.error = Status::ok();
        (*out)[r].push_back(t);
        bool stop = false;
        for (int32_t id : stop_ids) stop = stop || t.id == id;
        if (stop || i == k || t.id != drafts[static_cast<size_t>(i)]) break;
      }
      (*out)[r][0].error = word_status(s);  // the word is read once, after the round
    }
    return Status::ok();
  }

  bool can_truncate() const override { return c_.truncate; }
  Status truncate(int seq, int n) override {
    if (!c_.truncate) return sched::ModelRunner::truncate(seq, n);
    if (!valid(seq) || n < 1 || n > static_cast<int>(seqs_[seq].hist.size())) return bad("truncate: seq %d to %d", seq, n);
    log_->op("cut " + std::to_string(seq) + " " + std::to_string(n));
    if (c_.truncate_fails) return device_error("fake: truncate failed");
    seqs_[seq].hist.resize(static_cast<size_t>(n));
    seqs_[seq].sampled = false;
    return Status::ok();
  }
  int mask_words() const override { return c_.mask_words; }
  Status set_masks(const std::vector<int>& seqs, const std::vector<const uint32_t*>& masks) override {
    if (c_.mask_words <= 0) return sched::ModelRunner::set_masks(seqs, masks);
    if (seqs.size() != masks.size()) return bad("set_masks: %zu masks for %zu seqs", masks.size(), seqs.size());
    if (masks.size() > mask_rows_.size()) return bad("set_masks: %zu rows", masks.size());
    for (size_t i = 0; i < seqs.size(); ++i) {
      if (!valid(seqs[i])) return bad("set_masks: seq %d", seqs[i]);
      // Like model::Inkling2MiniModel: the flag is per sequence and sticky, the mask itself is per batch row.
      seqs_[seqs[i]].use_mask = masks[i] != nullptr;
      if (masks[i]) mask_rows_[i].assign(masks[i], masks[i] + c_.mask_words);
    }
    // "mask <rows> <allowed ids, or - for no mask>...". Masks stay on until set_masks / set_sampling clear them.
    std::string op = "mask " + std::to_string(seqs.size());
    for (const uint32_t* m : masks) {
      int n = 0;
      for (int w = 0; m && w < c_.mask_words; ++w) n += __builtin_popcount(m[w]);
      op += m ? " " + std::to_string(n) : std::string(" -");
    }
    log_->op(op);
    return Status::ok();
  }
  Status set_images(int seq, const std::vector<int32_t>& prompt, const std::vector<vision::Image>& images) override {
    if (!c_.images) return sched::ModelRunner::set_images(seq, prompt, images);
    // A continued (prefix-cached) sequence gets only the images of its new suffix.
    if (!valid(seq) || images.empty() || prompt.empty()) return bad("set_images: seq %d", seq);
    log_->op("img " + std::to_string(seq) + " " + std::to_string(images.size()) + " " + std::to_string(prompt.size()));
    return Status::ok();
  }

  // Test access (only while the scheduler is idle or stopped).
  const std::vector<int32_t>& history(int seq) const { return seqs_[seq].hist; }

 private:
  struct Seq {
    bool used = false;
    int cap = 0;
    std::vector<int32_t> hist;
    int32_t last = -1;
    bool sampled = false;
    float temperature = 0.0f;
    uint64_t seed = 0;
    uint64_t rng = 0;
    bool use_mask = false;       // kSampleUseMask: sticky
    bool banned = false;         // kSampleBanThinking
    uint32_t error = 0;          // the device error word
  };
  bool valid(int seq) const { return seq >= 0 && seq < c_.max_seqs && seqs_[seq].used; }
  void raise(Seq& s) {
    if (c_.device_error) s.error |= c_.device_error(s.hist);
  }
  static Status word_status(const Seq& s) {
    if (s.error == 0) return Status::ok();
    return internal_error("device error word 0x%x (%s)", s.error, model::device_error_names(s.error).c_str());
  }
  int32_t top_choice(const std::vector<int32_t>& hist) const {
    if (c_.script) {
      const std::vector<int32_t> r = c_.script(hist);
      if (!r.empty()) return r[0];
    }
    return fake_next(hist, 0.0f, 0, 0, c_);
  }
  void sample(Seq& s, size_t row, int top_lp, sched::SampledToken* out) {
    auto ok = [&](int32_t id) {
      if (s.banned && id == c_.ban_id) return false;
      if (!s.use_mask) return true;
      const std::vector<uint32_t>& m = mask_rows_[row];
      const size_t w = static_cast<size_t>(id) >> 5;
      return id >= 0 && w < m.size() && ((m[w] >> (id & 31)) & 1u);
    };
    std::vector<int32_t> ranked;
    if (c_.script) ranked = c_.script(s.hist);
    ranked.push_back(fake_next(s.hist, s.temperature, s.seed, s.rng, c_));
    out->id = -1;
    for (int32_t id : ranked)
      if (out->id < 0 && ok(id)) out->id = id;
    for (int32_t id = 0; id < c_.mask_words * 32 && out->id < 0; ++id)
      if (ok(id)) out->id = id;
    if (out->id < 0) out->id = 0;  // an empty mask: like the device sampler
    s.rng += 1;
    s.last = out->id;
    s.sampled = true;
    out->error = word_status(s);
    out->top.clear();
    if (top_lp >= 0) {
      out->logprob = -0.25f;
      for (int i = 0; i < top_lp; ++i) out->top.push_back({out->id + i, -0.25f - i});
    }
  }
  template <typename... A>
  Status bad(const char* fmt, A... a) {
    {
      std::lock_guard<std::mutex> l(log_->mu);
      log_->errors += 1;
    }
    return invalid_argument(fmt, a...);
  }

  FakeConfig c_;
  std::shared_ptr<FakeLog> log_;
  std::vector<Seq> seqs_;
  std::vector<std::vector<uint32_t>> mask_rows_;  // by batch row position
  int free_ = 0;
};

}  // namespace test_engine
}  // namespace ts
