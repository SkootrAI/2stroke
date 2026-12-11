// The serving scheduler (sched/scheduler.h).
#include "sched/scheduler.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#include "core/env.h"
#include "core/log.h"
#include "core/sha256.h"
#include "engine/reasoning_tracker.h"

namespace ts {
namespace sched {

using engine::Event;
using engine::EventQueue;
using engine::FinishReason;
using engine::RequestHandle;
using engine::RequestId;

namespace {

using Clock = std::chrono::steady_clock;

double ms_between(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

// Sampling that does not read per-sequence history (rng position, counts, seen bits) can continue an
// idle sequence: the result is the same as on a fresh one.
bool history_free(const engine::SamplingParams& p) {
  return !p.has_seed && p.presence_penalty == 0.0f && p.frequency_penalty == 0.0f && p.repetition_penalty == 1.0f;
}

// Rolling token rate over the last few seconds.
class RateWindow {
 public:
  void add(Clock::time_point t, int tokens) {
    events_.emplace_back(t, tokens);
    prune(t);
  }
  double rate(Clock::time_point now) {
    prune(now);
    if (events_.empty()) return 0.0;
    const double span = std::max(1.0, ms_between(events_.front().first, now)) / 1e3;
    long sum = 0;
    for (const auto& e : events_) sum += e.second;
    return sum / std::max(span, 0.25);
  }

 private:
  void prune(Clock::time_point now) {
    while (!events_.empty() && ms_between(events_.front().first, now) > 5000.0) events_.pop_front();
  }
  std::deque<std::pair<Clock::time_point, int>> events_;
};

}  // namespace

Status ModelRunner::set_images(int, const std::vector<TokenId>&, const std::vector<vision::Image>& images) {
  if (images.empty()) return Status::ok();
  return unimplemented("this engine does not accept images");
}

Status ModelRunner::set_masks(const std::vector<int>&, const std::vector<const uint32_t*>& masks) {
  for (const uint32_t* m : masks)
    if (m) return unimplemented("this engine has no constrained sampling");
  return Status::ok();
}

Status ModelRunner::truncate(int, int) { return unimplemented("this runner cannot truncate"); }
Status ModelRunner::set_thinking_ban(int, bool ban) {
  return ban ? unimplemented("this engine has no thinking ban") : Status::ok();
}

Status ModelRunner::speculate(const std::vector<int>&, int, const std::vector<TokenId>&,
                              std::vector<std::vector<SampledToken>>*) {
  return unimplemented("this engine has no speculative decoding");
}

namespace {
// Truncated sampling (top-k below the vocabulary, top-p < 1 or min-p > 0) at a temperature above 0. Greedy
// skips truncation, so a greedy request is never truncated. An unknown vocabulary size
// (0) counts every top_k > 0 as a cut.
bool truncated_sampling(const engine::SamplingParams& p, int vocab_size) {
  if (p.temperature == 0.0f) return false;
  const bool cut_k = p.top_k > 0 && (vocab_size <= 0 || p.top_k < vocab_size);
  return cut_k || p.top_p < 1.0f || p.min_p > 0.0f;
}

// Requests v1 speculates for: the switch on, and nothing the
// verify step does not reproduce exactly or the server needs per token (logprobs). Image requests too: image
// positions in the drafter's context are untested in v1. Truncated sampling only with spec_truncated (the
// default): the verify chunk's logits differ slightly from a decode step's, and a cut turns that into a
// measurable shift of the sampled distribution.
bool spec_eligible(const engine::Request& r, const SchedulerOptions& o) {
  const engine::SamplingParams& p = r.sampling;
  const bool want = p.speculative < 0 ? o.spec_default : p.speculative == 1;
  return o.spec_tokens > 0 && want && p.presence_penalty == 0.0f && p.frequency_penalty == 0.0f &&
         p.repetition_penalty == 1.0f && p.logit_bias.empty() && !p.logprobs &&
         r.constraint.kind == engine::ConstraintSpec::Kind::kNone && r.images.empty() &&
         (o.spec_truncated || !truncated_sampling(p, o.info.vocab_size));
}
}  // namespace

bool prefix_key_matches(const PrefixKey& cached, const PrefixKey& request) {
  if (cached.tenant != request.tenant || cached.model != request.model || cached.kv_format != request.kv_format) return false;
  if (cached.images.size() > request.images.size()) return false;
  return std::equal(cached.images.begin(), cached.images.end(), request.images.begin());
}

std::string image_key(const vision::Image& image) {
  Sha256 h;
  uint8_t dims[8];
  for (int i = 0; i < 4; ++i) {
    dims[i] = static_cast<uint8_t>(image.width >> (8 * i));
    dims[4 + i] = static_cast<uint8_t>(image.height >> (8 * i));
  }
  h.update(dims, sizeof(dims));
  h.update(image.rgb.data(), image.rgb.size());
  const Sha256::Digest d = h.finish();
  return std::string(reinterpret_cast<const char*>(d.data()), d.size());
}

int Scheduler::reserved_context(int prompt_len, int max_tokens, int cap) {
  const int64_t want = static_cast<int64_t>(prompt_len) + std::max(0, max_tokens);
  return static_cast<int>(std::min<int64_t>(cap, want));
}

struct Scheduler::Impl {
  struct Req {
    RequestId id = 0;
    engine::Request r;
    std::shared_ptr<EventQueue> queue;
    int cap = 0;          // reserved context (prompt + generated never exceeds it)
    int ctx_cap = 0;      // the request's context cap (engine default or Request::max_context)
    int seq = -1;
    int seq_cap = 0;      // the sequence's own reservation (>= cap when it came from the prefix cache)
    int fed = 0;          // prompt tokens in the sequence
    int cached = 0;       // of which came from the prefix cache
    bool decoding = false;
    bool done = false;
    uint64_t seed = 0;
    int top_lp = -1;      // -1: no logprobs
    bool spec = false;    // may take speculative rounds (spec_eligible)
    int spec_rounds = 0;
    int spec_accepted = 0;
    static constexpr int kAdaptMaxK = 6;
    int adapt_k_counts[kAdaptMaxK + 1] = {};  // K=0..6 counts when spec_auto is active
    int adapt_lookup_bursts = 0;           // rounds where prompt-lookup committed > k+1 tokens
    bool cacheable = false;  // may leave / reuse an idle sequence (prefix cache on, and a tenant or single-tenant)
    PrefixKey key;           // its cache scope (filled when cacheable)
    int cached_images = 0;   // images already in the reused sequence
    std::vector<TokenId> generated;  // every sampled id, the stop id included
    std::unique_ptr<TokenConstraint> constraint;  // constrained decoding, or null
    std::vector<uint32_t> mask;      // the mask row for the next sample (constraint AND reasoning step)
    bool use_mask = false;           // `mask` applies to the next sample (prepare_sample)
    bool masked_last = false;        // the runner still masks the sequence (its last sample was masked)
    std::unique_ptr<engine::ReasoningTracker> rt;  // chat, hard-off and budget requests, else null
    bool banned = false;             // set_thinking_ban(seq, true) is on
    bool ban_by_mask = false;        // the runner cannot ban: think_open is masked out instead
    int delivered = 0;
    Clock::time_point t_submit, t_sched, t_first;
    bool scheduled = false, got_first = false;
  };
  struct Idle {
    int seq = -1;
    size_t stable = 0;  // a cut never goes below this: the stable part of the prompt that made it
    int cap = 0;
    std::vector<TokenId> history;  // the ids in the sequence's KV / state
    PrefixKey key;                 // the scope it may be reused in
    uint64_t stamp = 0;            // last use (LRU)
    Clock::time_point since;       // when it became idle (prefix_cache_ttl_s)
  };

  std::unique_ptr<ModelRunner> runner;
  SchedulerOptions opt;

  mutable std::mutex mu;
  std::condition_variable cv;
  std::deque<std::shared_ptr<Req>> queue;  // accepted, not yet admitted (guarded by mu)
  std::unordered_set<RequestId> live;      // accepted and not terminated (guarded by mu)
  std::vector<RequestId> cancels;          // guarded by mu
  bool stopping = false;
  bool faulted = false;
  std::string fault_message;
  RequestId next_id = 1;
  std::atomic<uint64_t> seed_counter{0};

  struct AdaptSpec {
    static constexpr int kMaxK = Req::kAdaptMaxK;
    static constexpr int kExploreEvery = 20;
    static constexpr double kAlphaP = 0.15;
    static constexpr double kAlphaL = 0.20;
    static constexpr double kPlainFallbackP1 = 0.25;
    static constexpr double kInitQ[kMaxK] = {0.70, 0.55, 0.45, 0.40, 0.35, 0.30};

    RequestId last_req = 0;
    int max_k = 0;
    int req_steps = 0;
    int explore_cursor = 0;
    int probe_interval = kExploreEvery;
    int next_probe_step = kExploreEvery;
    // Conditional acceptance probabilities q[j] = P(pos j accepted | pos 0..j-1 accepted).
    double q[kMaxK] = {0.70, 0.55, 0.45, 0.40, 0.35, 0.30};
    int q_obs[kMaxK] = {};
    // Wall-clock round latency EMA L[k] in ms for k in {0..kMaxK}.
    double lat_ms[kMaxK + 1] = {};
    int lat_obs[kMaxK + 1] = {};

    void init(int runner_max_draft) { max_k = std::min(kMaxK, std::max(0, runner_max_draft)); }

    void on_request(RequestId id) {
      if (id == last_req) return;
      last_req = id;
      req_steps = 0;
      probe_interval = kExploreEvery;
      next_probe_step = kExploreEvery;
      for (int j = 0; j < kMaxK; ++j) {
        q[j] = kInitQ[j];
        q_obs[j] = 0;
      }
    }

    double expected_tokens(int k) const {
      double e = 1.0;
      double prod = 1.0;
      for (int j = 0; j < k && j < kMaxK; ++j) {
        prod *= q[j];
        e += prod;
      }
      return e;
    }

    double est_latency(int k) const {
      if (lat_obs[k] > 0) return lat_ms[k];
      if (k == 0 && lat_obs[1] > 0) return lat_ms[1] * 0.78;
      if (k > 1 && lat_obs[1] > 0) return lat_ms[1] * (1.0 + 0.25 * (k - 1));
      return 10.0 + 3.0 * k;
    }

    int best_k(int hi) const {
      const double l0 = est_latency(0);
      const double k0_rate = l0 > 0.0 ? expected_tokens(0) / l0 : 0.0;
      int best = 0;
      double best_rate = k0_rate;
      for (int k = 1; k <= hi; ++k) {
        const double l = est_latency(k);
        const double rate = l > 0.0 ? expected_tokens(k) / l : 0.0;
        if (rate > k0_rate * 1.02 && rate > best_rate) {
          best_rate = rate;
          best = k;
        }
      }
      return best;
    }

    int choose_k(int k_cap) {
      const int hi = std::min(max_k, k_cap);
      if (hi < 1) return 0;
      ++req_steps;
      // Warmup: gather 2 samples for K=0 (plain decode) and K=1 first.
      if (lat_obs[0] < 2) return 0;
      if (lat_obs[1] < 2) return 1;
      // Warmup K=2..hi with 1 sample each, unless K=1 is already clearly losing to K=0.
      const double l0 = est_latency(0);
      const double l1 = est_latency(1);
      const bool k1_losing = l0 > 0.0 && l1 > 0.0 && (expected_tokens(1) / l1) < (1.0 / l0) * 0.92;
      if (!k1_losing) {
        for (int k = 2; k <= hi; ++k) {
          if (lat_obs[k] < 1) return k;
        }
      }
      // Periodic exploration with exponential backoff when K=0 wins.
      if (req_steps >= next_probe_step) {
        const int best = best_k(hi);
        if (best == 0 || (q_obs[0] >= 6 && q[0] < kPlainFallbackP1)) {
          next_probe_step = req_steps + probe_interval;
          probe_interval = std::min(probe_interval * 2, 160);
          return 1;
        }
        probe_interval = kExploreEvery;
        next_probe_step = req_steps + kExploreEvery;
        if (hi == 1) return 1;
        if (best == 1) return 2;
        if (best == hi) return hi - 1;
        return (explore_cursor++ & 1) ? (best + 1) : (best - 1);
      }
      // Collapse guard: if p_1 drops below 0.25, fall back to plain decode (K=0).
      if (q_obs[0] >= 6 && q[0] < kPlainFallbackP1) return 0;
      return best_k(hi);
    }

    void observe_latency(int k, double dt_ms) {
      if (k < 0 || k > kMaxK || dt_ms <= 0.0) return;
      if (lat_obs[k] == 0) {
        lat_ms[k] = dt_ms;
      } else if (lat_obs[k] == 1) {
        // First call often includes graph capture / pipeline warmup; replace with the 2nd measurement.
        lat_ms[k] = dt_ms;
      } else {
        // Clamp one-time graph-capture / jitter spikes while still tracking context-length growth.
        const double clamped = std::min(dt_ms, lat_ms[k] * 1.5);
        lat_ms[k] = (1.0 - kAlphaL) * lat_ms[k] + kAlphaL * clamped;
      }
      ++lat_obs[k];
      // Latency is monotonically non-decreasing in K; clamp any stale higher lower-K EMA.
      for (int j = k - 1; j >= 0; --j) {
        if (lat_obs[j] > 0 && lat_ms[j] > lat_ms[k]) lat_ms[j] = lat_ms[k];
      }
    }

    void observe_spec(int k, int committed, double dt_ms) {
      if (committed > k + 1) return;  // prompt-lookup expanded round: do not pollute MTP stats
      observe_latency(k, dt_ms);
      const int accepted = std::max(0, committed - 1);
      const int lim = std::min(k, kMaxK);
      for (int j = 0; j < lim; ++j) {
        const double alpha = std::max(kAlphaP, 1.0 / static_cast<double>(q_obs[j] + 2));
        if (j < accepted) {
          q[j] = (1.0 - alpha) * q[j] + alpha * 1.0;
          ++q_obs[j];
        } else {
          q[j] = (1.0 - alpha) * q[j] + alpha * 0.0;
          ++q_obs[j];
          break;
        }
      }
    }
  };

  // scheduler thread state
  std::vector<std::shared_ptr<Req>> running;  // admission order
  std::vector<Idle> idle;
  uint64_t idle_clock = 0;
  size_t rotate = 0;
  AdaptSpec adapt;
  bool prompt_lookup_active = false;

  // stats (guarded by stats_mu)
  mutable std::mutex stats_mu;
  engine::EngineStats st;
  RateWindow decode_rate, prefill_rate;
  double ttft_sum = 0;
  uint64_t ttft_n = 0;
  uint64_t evictions = 0;
  uint64_t truncations = 0;

  std::mutex join_mu;
  std::thread thread;
  bool joined = false;

  Impl(std::unique_ptr<ModelRunner> r, SchedulerOptions o) : runner(std::move(r)), opt(std::move(o)) {
    opt.max_seqs = std::max(1, std::min(opt.max_seqs, runner->max_seqs()));
    if (opt.info.max_context <= 0 || opt.info.max_context > runner->max_context()) opt.info.max_context = runner->max_context();
    opt.prefill_budget = std::max(1, opt.prefill_budget);
    opt.spec_tokens = std::max(0, std::min(opt.spec_tokens, runner->max_draft()));
    opt.spec_batch_tokens =
        opt.spec_batch_tokens >= 0 ? std::min(opt.spec_batch_tokens, runner->max_draft()) : opt.spec_tokens;
    opt.spec_max_batch = std::max(1, opt.spec_max_batch);
    adapt.init(std::min(runner->max_draft(), opt.spec_auto_max_k));
    prompt_lookup_active = opt.spec_prompt_lookup;
    if (const int pl_env = static_cast<int>(env_int("TS_PROMPT_LOOKUP", -1)); pl_env >= 0) {
      prompt_lookup_active = (pl_env != 0);
    }
    seed_counter = static_cast<uint64_t>(Clock::now().time_since_epoch().count());
    thread = std::thread([this] { loop(); });
  }

  ~Impl() { shutdown(); }

  // ---- API threads ------------------------------------------------------------------------------

  Result<RequestHandle> submit(engine::Request r) {
    TS_RETURN_IF_ERROR(engine::validate_sampling(r.sampling));
    if (r.prompt.empty()) return invalid_argument("empty prompt");
    if (!r.images.empty() && !opt.info.supports_images) return invalid_argument("this model does not accept images");
    if (!r.sampling.logit_bias.empty()) return invalid_argument("logit_bias is not supported by this engine");
    for (TokenId id : r.prompt)
      if (id < 0 || id >= opt.info.vocab_size) return invalid_argument("prompt token id %d is outside the vocabulary", id);
    int cap = opt.info.max_context;
    if (r.max_context > 0) cap = std::min(cap, r.max_context);
    const int plen = static_cast<int>(r.prompt.size());
    if (plen >= cap)
      return invalid_argument("prompt of %d tokens does not fit the context cap of %d tokens", plen, cap);
    const int reserve = reserved_context(plen, r.sampling.max_tokens, cap);
    if (runner->blocks_for_cap(reserve) > runner->blocks_total())
      return invalid_argument("a context of %d tokens needs %d KV blocks; the pool has %d", reserve,
                              runner->blocks_for_cap(reserve), runner->blocks_total());
    if (opt.check_request) TS_RETURN_IF_ERROR(opt.check_request(r));
    if (r.reasoning.budget_tokens < 0) return invalid_argument("negative reasoning budget");
    const bool hard_off = r.reasoning.mode == engine::ReasoningSpec::Mode::kHardOff;
    const bool controls = hard_off || r.reasoning.budget_tokens > 0;
    if (controls) {
      // The guard and the forced close are masks; they need the reply's framing ids.
      if (!engine::framing_matches(opt.info))
        return invalid_argument("reasoning off and reasoning budgets are not supported by this engine (no matching reply framing ids)");
      if (runner->mask_words() <= 0)
        return invalid_argument("reasoning off and reasoning budgets are not supported by this engine (no allow masks)");
      if (hard_off) r.constraint.allow_thinking = false;
    }
    r.constraint.start = r.reasoning.start;
    std::unique_ptr<TokenConstraint> constraint;
    if (r.constraint.kind != engine::ConstraintSpec::Kind::kNone) {
      if (!opt.make_constraint || runner->mask_words() <= 0)
        return invalid_argument("constrained decoding (response_format, forced tool_choice) is not supported by this engine");
      TS_ASSIGN_OR_RETURN(constraint, opt.make_constraint(r.constraint));
      if (!constraint) return internal_error("constraint factory returned no constraint");
    }
    auto req = std::make_shared<Req>();
    req->r = std::move(r);
    req->constraint = std::move(constraint);
    if (req->constraint || controls) req->mask.assign(static_cast<size_t>(runner->mask_words()), 0u);
    if (req->r.reasoning.chat || controls)
      req->rt.reset(new engine::ReasoningTracker(engine::ReasoningTracker::for_spec(req->r.reasoning, opt.info.reply)));
    req->ban_by_mask = controls && !runner->can_ban_thinking();
    // The response parser ends a chat reply at <|endoftext|> too, so generation stops there.
    // The first end of turn is info.end_of_turn, which is not a stop id.
    const engine::ReplyFormat& reply = opt.info.reply;
    if ((req->r.reasoning.chat || reply.stop_on_all_ends) && !req->r.sampling.ignore_eos) {
      std::vector<TokenId>& stops = req->r.sampling.stop_ids;
      for (size_t i = 1; i < reply.end_of_turn.size(); ++i)
        if (std::find(stops.begin(), stops.end(), reply.end_of_turn[i]) == stops.end())
          stops.push_back(reply.end_of_turn[i]);
    }
    req->cap = reserve;
    req->ctx_cap = cap;
    req->t_submit = Clock::now();
    req->top_lp = req->r.sampling.logprobs ? req->r.sampling.top_logprobs : -1;
    req->seed = req->r.sampling.has_seed ? req->r.sampling.seed : splitmix64(seed_counter.fetch_add(1));
    // A hard-off row whose ban is a mask is masked for its whole life, and verify takes no masks.
    req->spec = spec_eligible(req->r, opt) && !(hard_off && req->ban_by_mask);
    // The cache key, on the caller's thread (hashing the pixels of a large image takes a while).
    req->cacheable = opt.prefix_cache && (!req->r.tenant.empty() || opt.single_tenant);
    if (req->cacheable) {
      req->key.tenant = req->r.tenant;
      req->key.model = opt.info.id;
      req->key.kv_format = opt.kv_format;
      for (const vision::Image& img : req->r.images) req->key.images.push_back(image_key(img));
    }
    if (!req->r.on_event) req->queue = std::make_shared<EventQueue>();
    RequestHandle h;
    {
      std::lock_guard<std::mutex> lock(mu);
      if (stopping) return unavailable("engine is shutting down");
      if (faulted) return internal_error("scheduler faulted: %s", fault_message.c_str());
      if (static_cast<int>(queue.size()) >= opt.max_queued)
        return resource_exhausted("request queue is full (%d waiting)", opt.max_queued);
      req->id = next_id++;
      h.id = req->id;
      h.events = req->queue;
      live.insert(req->id);
      queue.push_back(req);
    }
    {
      std::lock_guard<std::mutex> lock(stats_mu);
      st.total_requests += 1;
    }
    cv.notify_all();
    return h;
  }

  void cancel(RequestId id) {
    {
      std::lock_guard<std::mutex> lock(mu);
      if (!live.count(id)) return;
      cancels.push_back(id);
    }
    cv.notify_all();
  }

  void shutdown() {
    std::lock_guard<std::mutex> jl(join_mu);
    if (joined) return;
    {
      std::lock_guard<std::mutex> lock(mu);
      stopping = true;
    }
    cv.notify_all();
    if (thread.joinable()) thread.join();
    joined = true;
  }

  engine::EngineStats stats() const {
    engine::EngineStats s;
    {
      std::lock_guard<std::mutex> lock(stats_mu);
      s = st;
      auto* self = const_cast<Impl*>(this);
      const auto now = Clock::now();
      s.decode_tokens_per_s = self->decode_rate.rate(now);
      s.prefill_tokens_per_s = self->prefill_rate.rate(now);
      s.mean_time_to_first_token_ms = ttft_n ? ttft_sum / ttft_n : 0.0;
    }
    std::lock_guard<std::mutex> lock(mu);
    s.queued_requests = static_cast<int>(queue.size());
    return s;
  }

  // ---- scheduler thread ---------------------------------------------------------------------------

  void deliver(Req& q, Event e) {
    e.request = q.id;
    const bool terminal = e.terminal();
    if (terminal) {
      std::lock_guard<std::mutex> lock(mu);
      live.erase(q.id);
    }
    if (q.r.on_event) {
      q.r.on_event(e);
    } else {
      q.queue->push(std::move(e));
    }
  }

  engine::Usage usage_of(const Req& q, Clock::time_point now) const {
    engine::Usage u;
    u.prompt_tokens = static_cast<int>(q.r.prompt.size());
    u.cached_prompt_tokens = q.cached;
    u.completion_tokens = q.delivered;
    u.queue_ms = q.scheduled ? ms_between(q.t_submit, q.t_sched) : ms_between(q.t_submit, now);
    u.time_to_first_token_ms = q.got_first ? ms_between(q.t_submit, q.t_first) : 0.0;
    u.total_ms = ms_between(q.t_submit, now);
    if (q.got_first && q.delivered > 1) {
      const double dt = ms_between(q.t_first, now) / 1e3;
      if (dt > 0) u.decode_tokens_per_s = (q.delivered - 1) / dt;
    }
    u.spec_rounds = q.spec_rounds;
    u.spec_accepted = q.spec_accepted;
    if (q.rt) {
      u.reasoning_tokens = q.rt->body_tokens();
      u.reasoning_budget_hit = q.rt->budget_hit();
    }
    return u;
  }

  void release_sequence(Req& q, bool keep) {
    if (q.seq < 0) return;
    const int plen = static_cast<int>(q.r.prompt.size());
    const size_t hist = q.decoding ? plen + (q.generated.empty() ? 0 : q.generated.size() - 1) : 0;
    if (keep && q.cacheable && q.decoding && static_cast<int>(hist) >= opt.prefix_cache_min_tokens) {
      Idle e;
      e.seq = q.seq;
      e.cap = q.seq_cap;
      e.key = std::move(q.key);
      e.history.reserve(hist);
      e.history.assign(q.r.prompt.begin(), q.r.prompt.end());
      e.history.insert(e.history.end(), q.generated.begin(), q.generated.begin() + (hist - plen));
      e.stable = q.r.stable_prefix > 0 ? std::min(static_cast<size_t>(q.r.stable_prefix), q.r.prompt.size()) : q.r.prompt.size();
      e.stamp = ++idle_clock;
      e.since = Clock::now();
      idle.push_back(std::move(e));
    } else {
      Status s = runner->remove_sequence(q.seq);
      if (!s.is_ok()) TS_LOG_WARN("scheduler: remove_sequence(%d): %s", q.seq, s.to_string().c_str());
    }
    q.seq = -1;
  }

  void finish(Req& q, FinishReason reason, TokenId stop_token) {
    if (q.done) return;
    q.done = true;
    release_sequence(q, true);
    const auto now = Clock::now();
    Event e;
    e.type = Event::Type::kFinished;
    e.finish_reason = reason;
    e.stop_token = stop_token;
    e.usage = usage_of(q, now);
    TS_LOG_REQUEST("scheduler: request %llu (%s) %s: prompt %d (cached %d), %d tokens, ttft %.1f ms, %.1f tok/s, "
                 "%d speculative rounds, %d accepted",
                 static_cast<unsigned long long>(q.id), q.r.tag.c_str(), engine::finish_reason_name(reason),
                 e.usage.prompt_tokens, e.usage.cached_prompt_tokens, e.usage.completion_tokens,
                 e.usage.time_to_first_token_ms, e.usage.decode_tokens_per_s, q.spec_rounds, q.spec_accepted);
    int adapt_sum = 0;
    for (int k = 0; k <= Req::kAdaptMaxK; ++k) adapt_sum += q.adapt_k_counts[k];
    if (opt.spec_auto && adapt_sum > 0) {
      TS_LOG_REQUEST("scheduler: request %llu spec_auto: K0=%d K1=%d K2=%d K3=%d K4=%d K5=%d K6=%d lookup_bursts=%d "
                     "q=[%.2f,%.2f,%.2f,%.2f,%.2f,%.2f] L_ms=[%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f]",
                     static_cast<unsigned long long>(q.id), q.adapt_k_counts[0], q.adapt_k_counts[1],
                     q.adapt_k_counts[2], q.adapt_k_counts[3], q.adapt_k_counts[4], q.adapt_k_counts[5],
                     q.adapt_k_counts[6], q.adapt_lookup_bursts, adapt.q[0], adapt.q[1], adapt.q[2], adapt.q[3],
                     adapt.q[4], adapt.q[5], adapt.est_latency(0), adapt.est_latency(1), adapt.est_latency(2),
                     adapt.est_latency(3), adapt.est_latency(4), adapt.est_latency(5), adapt.est_latency(6));
    }
    {
      std::lock_guard<std::mutex> lock(stats_mu);
      st.total_prompt_tokens += q.r.prompt.size();
      st.total_cached_prompt_tokens += q.cached;
      st.total_generated_tokens += q.delivered;
      st.reasoning_tokens += static_cast<uint64_t>(e.usage.reasoning_tokens);
      st.reasoning_forced_closes += e.usage.reasoning_budget_hit ? 1 : 0;
      if (q.got_first) {
        ttft_sum += e.usage.time_to_first_token_ms;
        ttft_n += 1;
      }
    }
    deliver(q, std::move(e));
  }

  void fail(Req& q, const Status& status) {
    if (q.done) return;
    q.done = true;
    release_sequence(q, false);
    Event e;
    e.type = Event::Type::kError;
    e.error = status;
    deliver(q, std::move(e));
  }

  // Fails q when the device reported an error on its sequence (SampledToken::error). Checked before the token is
  // used: a stop or length end in the same step would keep the sequence for the prefix cache.
  bool device_failed(Req& q, const SampledToken& tok, const char* phase) {
    if (tok.error.is_ok()) return false;
    if (q.done) return true;
    // No request id, tag or token here: only what an operator needs to see that the device is at fault.
    TS_LOG_ERROR("scheduler: a request failed in %s: %s (sequence slot %d)", phase, tok.error.message().c_str(), q.seq);
    fail(q, tok.error.with_context(phase));
    return true;
  }

  // A token sampled for q (prefill's last call or a decode step).
  void on_sampled(Req& q, SampledToken& tok, const char* phase) {
    if (device_failed(q, tok, phase)) return;
    q.generated.push_back(tok.id);
    emit(q, tok);
  }

  // The stop / length rules and the kToken event of a token already in q.generated.
  void emit(Req& q, SampledToken& tok) {
    if (q.constraint) {
      Status cs = q.constraint->advance(tok.id);
      if (!cs.is_ok()) return fail(q, internal_error("constrained sampling: %s", cs.to_string().c_str()));
    }
    // The FSM is fed in generation order, before the stop checks (the stop id ends its state too).
    if (q.rt && !q.rt->advance(tok.id))
      return fail(q, internal_error("reasoning control: token %d is not allowed here", tok.id));
    const engine::SamplingParams& p = q.r.sampling;
    bool stop = !p.ignore_eos && tok.id == opt.info.end_of_turn;
    for (TokenId s : p.stop_ids) stop = stop || tok.id == s;
    if (stop) return finish(q, FinishReason::kStop, tok.id);
    Event e;
    e.type = Event::Type::kToken;
    e.token = tok.id;
    if (p.logprobs) {
      e.logprob = tok.logprob;
      e.top_logprobs = std::move(tok.top);
    }
    if (!q.got_first) {
      q.got_first = true;
      q.t_first = Clock::now();
    }
    q.delivered += 1;
    deliver(q, std::move(e));
    if (q.delivered >= p.max_tokens) return finish(q, FinishReason::kLength, -1);
    if (static_cast<int>(q.r.prompt.size()) + q.delivered >= q.cap) return finish(q, FinishReason::kContextLimit, -1);
  }

  bool take_cancelled(const std::unordered_set<RequestId>& ids) {
    bool any = false;
    for (auto& q : running)
      if (!q->done && ids.count(q->id)) {
        finish(*q, FinishReason::kCancelled, -1);
        any = true;
      }
    std::vector<std::shared_ptr<Req>> gone;
    {
      std::lock_guard<std::mutex> lock(mu);
      for (auto it = queue.begin(); it != queue.end();) {
        if (ids.count((*it)->id)) {
          gone.push_back(*it);
          it = queue.erase(it);
        } else {
          ++it;
        }
      }
    }
    for (auto& q : gone) finish(*q, FinishReason::kCancelled, -1);
    return any || !gone.empty();
  }

  // Removes the least recently used idle sequence (idle ones only: running requests are never evicted).
  void evict_lru() {
    evict(std::min_element(idle.begin(), idle.end(), [](const Idle& a, const Idle& b) { return a.stamp < b.stamp; }));
  }

  Clock::time_point expiry(const Idle& e) const {
    return e.since + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(opt.prefix_cache_ttl_s));
  }
  // Drops the idle sequences that are past their time limit. The idle list is in release order, so the first is the
  // oldest (a continued sequence leaves the list and comes back at the end).
  void expire_idle() {
    if (opt.prefix_cache_ttl_s <= 0) return;
    const auto now = Clock::now();
    while (!idle.empty() && expiry(idle.front()) <= now) evict(idle.begin());
  }

  void evict(std::vector<Idle>::iterator it) {
    Status s = runner->remove_sequence(it->seq);
    if (!s.is_ok()) TS_LOG_WARN("scheduler: evicting sequence %d: %s", it->seq, s.to_string().c_str());
    idle.erase(it);
    std::lock_guard<std::mutex> lock(stats_mu);
    evictions += 1;
  }

  // Evicts idle sequences (LRU first) until `need` blocks and a slot are free, but only when evicting
  // every idle sequence would be enough: otherwise the request waits for a running one to finish and
  // the cache stays as it is. Returns whether the room is there.
  bool make_room(int need) {
    auto slots_used = [&] { return static_cast<int>(running.size() + idle.size()); };
    auto fits = [&] { return runner->blocks_free() >= need && slots_used() < runner->max_seqs(); };
    if (fits()) return true;
    int64_t reclaimable = runner->blocks_free();
    for (const Idle& e : idle) reclaimable += runner->blocks_for_cap(e.cap);
    if (reclaimable < need || static_cast<int>(running.size()) >= runner->max_seqs()) return false;
    while (!idle.empty() && !fits()) evict_lru();
    return fits();
  }

  // The idle sequence in q's scope that saves the most prefill, or -1. *keep: the history ids q continues from. They are
  // the whole history, or, when the runner can truncate, less of it (never less than the idle prompt's stable part).
  int match_idle(const Req& q, size_t* keep) const {
    if (!q.cacheable || !history_free(q.r.sampling)) return -1;
    const bool cut = runner->can_truncate() && q.r.images.empty();
    const size_t plen = q.r.prompt.size();
    int best = -1;
    size_t best_len = 0;
    for (size_t i = 0; i < idle.size(); ++i) {
      const Idle& e = idle[i];
      if (q.cap > e.cap || !prefix_key_matches(e.key, q.key)) continue;
      const size_t most = std::min(e.history.size(), plen);
      size_t n = static_cast<size_t>(std::mismatch(e.history.begin(), e.history.begin() + static_cast<long>(most),
                                                   q.r.prompt.begin()).first - e.history.begin());
      if (n < e.history.size() || n >= plen) {
        // Not a plain extension: cut, and keep one prompt id to sample after.
        if (!cut || n < e.stable || static_cast<int>(n) < opt.prefix_cache_min_tokens) continue;
        n = std::min(n, plen - 1);
      }
      if (n == 0 || n <= best_len) continue;
      best = static_cast<int>(i);
      best_len = n;
    }
    *keep = best_len;
    return best;
  }

  // Cuts an idle sequence to its first `keep` ids. False: it could not be, and is gone.
  bool cut_idle(int i, size_t keep) {
    Idle& e = idle[static_cast<size_t>(i)];
    if (keep == e.history.size()) return true;
    Status s = runner->truncate(e.seq, static_cast<int>(keep));
    if (!s.is_ok()) {
      TS_LOG_WARN("scheduler: truncating sequence %d: %s", e.seq, s.to_string().c_str());
      evict(idle.begin() + i);
      return false;
    }
    e.history.resize(keep);
    std::lock_guard<std::mutex> lock(stats_mu);
    truncations += 1;
    return true;
  }

  void admit() {
    for (;;) {
      std::shared_ptr<Req> q;
      {
        std::lock_guard<std::mutex> lock(mu);
        if (queue.empty()) return;
        q = queue.front();
      }
      if (static_cast<int>(running.size()) >= opt.max_seqs) return;
      size_t keep = 0;
      int hit = match_idle(*q, &keep);
      if (hit >= 0 && !cut_idle(hit, keep)) hit = -1;
      if (hit >= 0) {
        Idle e = std::move(idle[hit]);
        idle.erase(idle.begin() + hit);
        q->seq = e.seq;
        q->seq_cap = e.cap;
        q->fed = static_cast<int>(e.history.size());
        q->cached = q->fed;
        q->cached_images = static_cast<int>(e.key.images.size());
      } else {
        if (!make_room(runner->blocks_for_cap(q->cap))) return;  // wait for a finish
        // A cacheable request reserves headroom for a later turn that continues this sequence when the
        // blocks are free anyway (idle sequences are not evicted for headroom).
        int seq_cap = q->cap;
        if (q->cacheable && opt.prefix_cache_headroom > 0) {
          const int roomy = static_cast<int>(std::min<int64_t>(q->ctx_cap, static_cast<int64_t>(q->cap) + opt.prefix_cache_headroom));
          if (runner->blocks_for_cap(roomy) <= runner->blocks_free()) seq_cap = roomy;
        }
        auto seq = runner->add_sequence(seq_cap);
        if (!seq.is_ok()) {
          if (seq.status().code() == StatusCode::kResourceExhausted && !running.empty()) return;
          pop_front(q);
          fail(*q, seq.status());
          continue;
        }
        q->seq = *seq;
        q->seq_cap = seq_cap;
      }
      pop_front(q);
      q->scheduled = true;
      q->t_sched = Clock::now();
      Status s = runner->set_sampling(q->seq, q->r.sampling, q->seed);
      q->banned = q->masked_last = false;  // set_sampling drops what an earlier request left on the sequence
      // Hard off: the ban is on before any sample, on fresh and reused sequences alike.
      if (s.is_ok() && q->rt) s = apply_ban(*q);
      if (s.is_ok() && static_cast<int>(q->r.images.size()) > q->cached_images) {
        // A continued sequence already holds its history (with the rows of its first cached_images
        // images); the other images are in the new suffix of the prompt.
        if (q->fed == 0) {
          s = runner->set_images(q->seq, q->r.prompt, q->r.images);
        } else {
          const std::vector<TokenId> suffix(q->r.prompt.begin() + q->fed, q->r.prompt.end());
          const std::vector<vision::Image> rest(q->r.images.begin() + q->cached_images, q->r.images.end());
          s = runner->set_images(q->seq, suffix, rest);
        }
        s = s.with_context("images");
      }
      if (!s.is_ok()) {
        fail(*q, s);
        continue;
      }
      running.push_back(q);
    }
  }

  void pop_front(const std::shared_ptr<Req>& q) {
    std::lock_guard<std::mutex> lock(mu);
    if (!queue.empty() && queue.front() == q) queue.pop_front();
  }

  // Turns the sequence's thinking ban on when the tracker wants it (once).
  Status apply_ban(Req& q) {
    if (!q.rt || q.banned || q.ban_by_mask || !q.rt->wants_ban()) return Status::ok();
    TS_RETURN_IF_ERROR(runner->set_thinking_ban(q.seq, true).with_context("reasoning ban"));
    q.banned = true;
    return Status::ok();
  }

  // Before every sample of q: the pending ban, and q.mask / q.use_mask = (constraint) AND (reasoning step).
  // An error fails only this request.
  Status prepare_sample(Req& q) {
    q.use_mask = false;
    TS_RETURN_IF_ERROR(apply_ban(q));
    engine::ReasoningStep step;
    if (q.rt) step = q.rt->next_step();
    const bool ban = q.rt && q.rt->wants_ban();
    const bool steered = step.kind != engine::ReasoningStep::Kind::kFree || (ban && q.ban_by_mask);
    if (!q.constraint && !steered) return Status::ok();
    if (q.constraint) {
      TS_RETURN_IF_ERROR(q.constraint->fill_mask(q.mask.data(), q.mask.size()).with_context("constrained sampling"));
    } else {
      std::fill(q.mask.begin(), q.mask.end(), ~0u);
    }
    if (steered) {
      engine::ReasoningTracker::and_mask(step, q.mask.data(), q.mask.size(), opt.info.vocab_size);
      if (ban) {
        const TokenId t = opt.info.reply.think_open;
        q.mask[static_cast<size_t>(t) >> 5] &= ~(1u << (t & 31));
      }
      bool any = false;
      for (uint32_t w : q.mask) any = any || w != 0;
      if (!any) return internal_error("reasoning control: the constraint allows none of the required tokens");
    }
    q.use_mask = true;
    return Status::ok();
  }

  void prefill_step(bool any_decoding) {
    int budget = any_decoding ? opt.prefill_budget : std::max(opt.prefill_budget, runner->prefill_chunk());
    for (auto& qp : running) {
      Req& q = *qp;
      if (q.done || q.decoding) continue;
      if (budget <= 0) break;
      const int plen = static_cast<int>(q.r.prompt.size());
      int n = std::min(plen - q.fed, budget);
      // The repetition penalty's prompt history is seeded from the first prefill call only, so such
      // requests prefill their whole prompt in one call.
      if (q.r.sampling.repetition_penalty != 1.0f && q.fed == 0) n = plen;
      const bool last = q.fed + n == plen;
      SampledToken tok;
      Status s;
      if (last) {
        s = prepare_sample(q);
        if (s.is_ok() && (q.use_mask || q.masked_last)) {
          s = runner->set_masks({q.seq}, {q.use_mask ? q.mask.data() : nullptr}).with_context("sampling mask");
          q.masked_last = q.use_mask;
        }
        if (!s.is_ok()) {
          fail(q, s);
          continue;
        }
      }
      s = runner->prefill(q.seq, q.r.prompt.data() + q.fed, n, last, q.top_lp, &tok);
      if (!s.is_ok()) {
        fail(q, s.with_context("prefill"));
        continue;
      }
      {
        std::lock_guard<std::mutex> lock(stats_mu);
        prefill_rate.add(Clock::now(), n);
      }
      q.fed += n;
      budget -= n;
      if (last) {
        q.decoding = true;
        on_sampled(q, tok, "prefill");
      }
    }
  }

  // True when cancel(q.id) came in after this iteration took the cancels (a round stops delivering).
  bool cancel_pending(RequestId id) {
    std::lock_guard<std::mutex> lock(mu);
    return std::find(cancels.begin(), cancels.end(), id) != cancels.end();
  }

  // The tokens q may still emit: max_tokens and the reserved context.
  int tokens_left(const Req& q) const {
    const int plen = static_cast<int>(q.r.prompt.size());
    return std::min(q.r.sampling.max_tokens - q.delivered, q.cap - plen - q.delivered);
  }

  // A speculative round could break q's reasoning control: the runner still masks the row (verify takes no
  // masks), a forced or guarded sample comes next, or a round could reach the budget. In a text or tool body
  // near the budget the round only gets shorter (max_safe_draft, applied by spec_step), so a reply that ended
  // its thinking near B still speculates.
  bool reasoning_blocks_spec(const Req& q, int k_req, bool allow_lookup) const {
    if (q.masked_last) return true;
    if (!q.rt) return false;
    if (q.rt->needs_guard()) return true;
    const bool answer = q.rt->state() == engine::ReasoningTracker::State::kOtherBody;
    return q.rt->max_safe_draft() < ((answer && !allow_lookup) ? 1 : k_req);
  }

  // One speculative round for `rows` when the rule allows it (see the header); false: decode plainly.
  bool spec_step(const std::vector<Req*>& rows) {
    if (opt.spec_tokens <= 0 || rows.empty() || static_cast<int>(rows.size()) > opt.spec_max_batch ||
        static_cast<int>(rows.size()) > runner->max_batch())
      return false;
    const bool single_adapt = opt.spec_auto && rows.size() == 1;
    const bool allow_lookup = prompt_lookup_active && rows.size() == 1;
    const int base_k = rows.size() > 1
                           ? (opt.spec_batch_tokens >= 0 ? opt.spec_batch_tokens : opt.spec_tokens)
                           : (single_adapt ? std::min(adapt.max_k, runner->max_draft()) : opt.spec_tokens);
    if (base_k <= 0) return false;
    int k = base_k;
    std::vector<TokenId> stops;
    auto add_stop = [&](TokenId id) {
      if (std::find(stops.begin(), stops.end(), id) == stops.end()) stops.push_back(id);
    };
    for (Req* q : rows) {
      if (!q->spec) return false;
      k = std::min(k, tokens_left(*q) - 1);
      if (!q->r.sampling.ignore_eos && opt.info.end_of_turn >= 0) add_stop(opt.info.end_of_turn);
      for (TokenId id : q->r.sampling.stop_ids) add_stop(id);
    }
    if (k < 1 || static_cast<int>(stops.size()) > runner->max_round_stop_ids()) return false;
    const int k_guard = allow_lookup ? runner->max_draft() : base_k;
    for (Req* q : rows)
      if (reasoning_blocks_spec(*q, k_guard, allow_lookup)) {
        std::lock_guard<std::mutex> lock(stats_mu);
        st.spec_rounds_skipped_reasoning += 1;
        return false;
      }
    for (Req* q : rows)
      if (q->rt) k = std::min(k, q->rt->max_safe_draft());
    if (k < 1) return false;
    if (single_adapt) {
      adapt.on_request(rows[0]->id);
      k = adapt.choose_k(k);
      if (k <= 0) {
        rows[0]->adapt_k_counts[0] += 1;
        return false;  // plain decode fallback
      }
    }
    std::vector<int> seqs;
    for (Req* q : rows) seqs.push_back(q->seq);
    std::vector<std::vector<SampledToken>> out;
    const auto t0 = single_adapt ? Clock::now() : Clock::time_point{};
    Status s = runner->speculate(seqs, k, stops, &out);
    const double dt_ms = single_adapt ? ms_between(t0, Clock::now()) : 0.0;
    if (s.is_ok() && out.size() != rows.size())
      s = internal_error("runner returned %zu rows for %zu", out.size(), rows.size());
    const int max_commit = allow_lookup ? (runner->max_draft() + 1) : (k + 1);
    for (size_t i = 0; s.is_ok() && i < out.size(); ++i)
      if (out[i].empty() || static_cast<int>(out[i].size()) > max_commit)
        s = internal_error("runner committed %zu tokens in a round of k = %d", out[i].size(), k);
    if (!s.is_ok()) {
      for (Req* q : rows) fail(*q, s.with_context("speculative round"));
      return true;
    }
    int committed = 0, accepted = 0;
    for (const auto& o : out) {
      committed += static_cast<int>(o.size());
      accepted += static_cast<int>(o.size()) - 1;
    }
    if (single_adapt) {
      const int idx = std::max(0, std::min(k, AdaptSpec::kMaxK));
      rows[0]->adapt_k_counts[idx] += 1;
      if (committed > k + 1) rows[0]->adapt_lookup_bursts += 1;
      if (out[0][0].error.is_ok()) adapt.observe_spec(k, committed, dt_ms);
    }
    {
      std::lock_guard<std::mutex> lock(stats_mu);
      decode_rate.add(Clock::now(), committed);
      st.spec_rounds += rows.size();
      const int drafted_per = (rows.size() == 1 && committed > k + 1) ? (committed - 1) : k;
      st.spec_drafted += static_cast<uint64_t>(drafted_per) * rows.size();
      st.spec_accepted += static_cast<uint64_t>(accepted);
    }
    for (size_t i = 0; i < rows.size(); ++i) {
      Req& q = *rows[i];
      if (device_failed(q, out[i][0], "speculative round")) continue;
      q.spec_rounds += 1;
      q.spec_accepted += static_cast<int>(out[i].size()) - 1;
      // Every committed token is in the sequence (all but the last fed), so all of them belong to the
      // history the prefix cache keeps, delivered or not.
      for (const SampledToken& t : out[i]) q.generated.push_back(t.id);
      for (size_t j = 0; j < out[i].size() && !q.done; ++j) {
        if (j > 0 && cancel_pending(q.id)) break;  // the next iteration ends it with kCancelled
        emit(q, out[i][j]);
      }
    }
    return true;
  }

  void decode_step() {
    std::vector<RequestId> pending;  // cancelled since this iteration began: no further token for them
    {
      std::lock_guard<std::mutex> lock(mu);
      pending = cancels;
    }
    std::vector<Req*> rows;
    for (auto& q : running)
      if (!q->done && q->decoding && std::find(pending.begin(), pending.end(), q->id) == pending.end())
        rows.push_back(q.get());
    if (rows.empty()) return;
    if (spec_step(rows)) return;
    const size_t B = static_cast<size_t>(std::max(1, runner->max_batch()));
    if (rows.size() > B) {
      const size_t off = rotate % rows.size();
      std::rotate(rows.begin(), rows.begin() + off, rows.end());
      rows.resize(B);
      rotate += B;
    }
    // The rows' masks and bans for this step (a failing row ends only its own request). set_masks runs when
    // any row is masked now or was masked on its last sample (then it clears the sticky mask).
    bool set = false;
    for (size_t i = 0; i < rows.size();) {
      Req* q = rows[i];
      Status ms = prepare_sample(*q);
      if (!ms.is_ok()) {
        fail(*q, ms);
        rows.erase(rows.begin() + static_cast<long>(i));
        continue;
      }
      set = set || q->use_mask || q->masked_last;
      ++i;
    }
    if (rows.empty()) return;
    std::vector<int> seqs, tlp;
    std::vector<const uint32_t*> masks;
    for (Req* q : rows) {
      seqs.push_back(q->seq);
      tlp.push_back(q->top_lp);
      masks.push_back(q->use_mask ? q->mask.data() : nullptr);
      q->masked_last = q->use_mask;
    }
    std::vector<SampledToken> out;
    const bool time_plain = opt.spec_auto && rows.size() == 1;
    const auto t0 = time_plain ? Clock::now() : Clock::time_point{};
    Status s = set ? runner->set_masks(seqs, masks) : Status::ok();
    if (s.is_ok()) s = runner->decode(seqs, tlp, &out);
    if (s.is_ok() && time_plain) adapt.observe_latency(0, ms_between(t0, Clock::now()));
    if (!s.is_ok() || out.size() != rows.size()) {
      if (s.is_ok()) s = internal_error("runner returned %zu tokens for %zu rows", out.size(), rows.size());
      for (Req* q : rows) fail(*q, s.with_context("decode"));
      return;
    }
    {
      std::lock_guard<std::mutex> lock(stats_mu);
      decode_rate.add(Clock::now(), static_cast<int>(rows.size()));
    }
    for (size_t i = 0; i < rows.size(); ++i) on_sampled(*rows[i], out[i], "decode");
  }

  void publish_stats() {
    int active = 0;
    for (auto& q : running) active += !q->done;
    std::lock_guard<std::mutex> lock(stats_mu);
    st.active_requests = active;
    st.kv_blocks_total = runner->blocks_total();
    st.kv_blocks_used = runner->blocks_total() - runner->blocks_free();
    st.prefix_cache_sequences = static_cast<int>(idle.size());
    st.prefix_cache_evictions = evictions;
    st.prefix_cache_truncations = truncations;
  }

  void fail_safely(Req& q, const Status& status) {
    try {
      fail(q, status);
    } catch (const std::exception& e) {
      TS_LOG_ERROR("scheduler: exception while failing request %llu: %s",
                   static_cast<unsigned long long>(q.id), e.what());
    } catch (...) {
      TS_LOG_ERROR("scheduler: unknown exception while failing request %llu",
                   static_cast<unsigned long long>(q.id));
    }
  }

  void loop() {
    auto handle_fatal = [&](const char* msg) {
      TS_LOG_ERROR("scheduler: fatal uncaught exception in loop thread: %s", msg);
      std::deque<std::shared_ptr<Req>> left;
      {
        std::lock_guard<std::mutex> lock(mu);
        faulted = true;
        try {
          fault_message = msg;
        } catch (...) {
        }
        left.swap(queue);
      }
      const Status err = internal_error("scheduler fatal exception: %s", msg);
      for (auto& q : running) {
        if (!q->done) fail_safely(*q, err);
      }
      running.clear();
      for (auto& q : left) {
        if (!q->done) fail_safely(*q, err);
      }
      try {
        while (!idle.empty()) evict_lru();
        publish_stats();
      } catch (...) {
      }
    };

    try {
      for (;;) {
        std::unordered_set<RequestId> cancelled;
        bool stop = false;
        {
          std::unique_lock<std::mutex> lock(mu);
          auto work = [&] { return stopping || !cancels.empty() || !queue.empty() || !running.empty(); };
          if (opt.prefix_cache_ttl_s > 0 && !idle.empty()) {
            cv.wait_until(lock, expiry(idle.front()), work);
          } else {
            cv.wait(lock, work);
          }
          stop = stopping;
          cancelled.insert(cancels.begin(), cancels.end());
          cancels.clear();
        }
        if (stop) break;
        try {
          if (!cancelled.empty()) take_cancelled(cancelled);
          reap();
          expire_idle();
          admit();
          bool any_decoding = false;
          for (auto& q : running) any_decoding = any_decoding || (!q->done && q->decoding);
          prefill_step(any_decoding);
          reap();
          decode_step();
          reap();
          publish_stats();
        } catch (const std::exception& e) {
          TS_LOG_ERROR("scheduler: uncaught exception in loop: %s", e.what());
          const Status err = internal_error("scheduler exception: %s", e.what());
          for (auto& q : running) {
            if (!q->done) fail_safely(*q, err);
          }
          reap();
        } catch (...) {
          TS_LOG_ERROR("scheduler: unknown uncaught exception in loop");
          const Status err = internal_error("scheduler unknown exception");
          for (auto& q : running) {
            if (!q->done) fail_safely(*q, err);
          }
          reap();
        }
      }
      // Shutdown: every request still alive ends with kCancelled.
      for (auto& q : running) finish(*q, FinishReason::kCancelled, -1);
      running.clear();
      std::deque<std::shared_ptr<Req>> left;
      {
        std::lock_guard<std::mutex> lock(mu);
        left.swap(queue);
      }
      for (auto& q : left) finish(*q, FinishReason::kCancelled, -1);
      while (!idle.empty()) evict_lru();
      publish_stats();
    } catch (const std::exception& e) {
      handle_fatal(e.what());
    } catch (...) {
      handle_fatal("unknown exception");
    }
  }

  void reap() {
    running.erase(std::remove_if(running.begin(), running.end(), [](const std::shared_ptr<Req>& q) { return q->done; }),
                  running.end());
  }
};

Scheduler::Scheduler(std::unique_ptr<ModelRunner> runner, SchedulerOptions options)
    : impl_(new Impl(std::move(runner), std::move(options))) {}
Scheduler::~Scheduler() { impl_->shutdown(); }
const engine::ModelInfo& Scheduler::model_info() const { return impl_->opt.info; }
Result<engine::RequestHandle> Scheduler::submit(engine::Request request) { return impl_->submit(std::move(request)); }
void Scheduler::cancel(engine::RequestId id) { impl_->cancel(id); }
engine::EngineStats Scheduler::stats() const { return impl_->stats(); }
void Scheduler::shutdown() { impl_->shutdown(); }

}  // namespace sched
}  // namespace ts
