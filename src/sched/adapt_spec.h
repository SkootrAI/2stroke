// Internal single-stream speculative decode controller.
#pragma once

#include <algorithm>

#include "engine/engine.h"

namespace ts::sched {

struct AdaptSpec {
  static constexpr int kMaxK = 6;
  static constexpr int kExploreEvery = 20;
  static constexpr double kAlphaP = 0.08;
  static constexpr double kAlphaL = 0.20;
  static constexpr double kPlainFallbackP1 = 0.25;
  static constexpr double kInitQ[kMaxK] = {0.70, 0.55, 0.45, 0.40, 0.35, 0.30};

  engine::RequestId last_req = 0;
  int max_k = 0;
  int req_steps = 0;
  int explore_cursor = 0;
  int probe_interval = kExploreEvery;
  int next_probe_step = kExploreEvery;
  int q_acc0 = 0;
  bool last_was_k0_probe = false;
  // Conditional acceptance probabilities q[j] = P(pos j accepted | pos 0..j-1 accepted).
  double q[kMaxK] = {0.70, 0.55, 0.45, 0.40, 0.35, 0.30};
  int q_obs[kMaxK] = {};
  // Wall-clock round latency EMA L[k] in ms for k in {0..kMaxK}.
  double lat_ms[kMaxK + 1] = {};
  int lat_obs[kMaxK + 1] = {};

  void init(int runner_max_draft) { max_k = std::min(kMaxK, std::max(0, runner_max_draft)); }

  void on_request(engine::RequestId id) {
    if (id == last_req) return;
    last_req = id;
    req_steps = 0;
    probe_interval = kExploreEvery;
    next_probe_step = kExploreEvery;
    q_acc0 = 0;
    last_was_k0_probe = false;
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

  double collapse_p1() const {
    if (lat_obs[0] > 0 && lat_obs[1] > 0 && lat_ms[0] > 0.0) {
      return std::min(kPlainFallbackP1, std::max(0.15, (lat_ms[1] / lat_ms[0] - 1.0) * 0.8));
    }
    return kPlainFallbackP1;
  }

  int choose_k(int k_cap) {
    last_was_k0_probe = false;
    const int hi = std::min(max_k, k_cap);
    if (hi < 1) return 0;
    ++req_steps;
    // Warmup: gather 2 samples for K=0 (plain decode) and K=1 first.
    if (lat_obs[0] < 2) return 0;
    if (lat_obs[1] < 2) return 1;
    // With strong acceptance, a longer draft can amortize even a losing K=1.
    // Always take 2 warmup samples for K=2..hi so first-call graph capture
    // cannot permanently poison lat_ms[k] (observe_latency replaces sample 1).
    const bool strong = q_obs[0] >= 2 && q[0] >= 0.80;
    const double l0 = est_latency(0);
    const double l1 = est_latency(1);
    const bool k1_losing = (q_obs[0] >= 2 && (q[0] < kPlainFallbackP1 || q_acc0 == 0)) ||
                           (l0 > 0.0 && l1 > 0.0 && (expected_tokens(1) / l1) < (1.0 / l0) * 0.85);
    if (!k1_losing || strong) {
      for (int k = 2; k <= hi; ++k) {
        if (lat_obs[k] < 2) return k;
      }
    }
    const double p1_floor = collapse_p1();
    // Periodic exploration with exponential backoff when K=0 wins.
    if (req_steps >= next_probe_step) {
      const int best = best_k(hi);
      if (best == 0 || (q_obs[0] >= 6 && q[0] < p1_floor)) {
        last_was_k0_probe = true;
        next_probe_step = req_steps + probe_interval;
        probe_interval = std::min(probe_interval * 2, 160);
        // K=1 probes cannot update later positions after a request reset. Use an existing
        // probe to test a longer draft only if accepting its unseen suffix could beat plain.
        if (best == 0 && hi > 1 && q_acc0 > 0 && q[0] >= kPlainFallbackP1) {
          AdaptSpec optimistic = *this;
          for (int j = 1; j < hi; ++j)
            if (!q_obs[j]) optimistic.q[j] = 1.0;
          return std::max(1, optimistic.best_k(hi));
        }
        return 1;
      }
      probe_interval = kExploreEvery;
      next_probe_step = req_steps + kExploreEvery;
      if (hi == 1) return 1;
      if (best == 1) {
        // K=1 can otherwise probe only K=2 forever after a cold K=3 sample.
        // Keep alternate probes at K=2. Reprice an unobserved third position
        // only if K=2 acceptance holds up and K=3 could win at K=2 latency.
        if (hi >= 3 && (req_steps / kExploreEvery) % 2 == 0 && q_obs[1] && !q_obs[2] &&
            q[1] >= 0.5 && est_latency(3) <= 1.5 * est_latency(2) &&
            expected_tokens(3) * l1 > expected_tokens(1) * est_latency(2))
          return 3;
        return 2;
      }
      if (best == hi) return hi - 1;
      return (explore_cursor++ & 1) ? (best + 1) : (best - 1);
    }
    // Collapse guard: if p_1 drops below the latency-aware floor, fall back to plain decode (K=0).
    if (q_obs[0] >= 6 && q[0] < p1_floor) return 0;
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

  void observe_spec(int k, int committed, double dt_ms, bool skip_latency = false) {
    const bool k0_recovery = last_was_k0_probe && committed > 1;
    last_was_k0_probe = false;
    if (committed > k + 1) return;  // prompt-lookup expanded round: do not pollute MTP stats
    if (!skip_latency) observe_latency(k, dt_ms);
    if (k0_recovery) {
      probe_interval = kExploreEvery;
      next_probe_step = req_steps + kExploreEvery;
    }
    const int accepted = std::max(0, committed - 1);
    if (accepted > 0) ++q_acc0;
    const int lim = std::min(k, kMaxK);
    for (int j = 0; j < lim; ++j) {
      if (j < accepted) {
        const double alpha =
            std::max(k0_recovery ? 0.30 : kAlphaP, 1.0 / static_cast<double>(q_obs[j] + 2));
        q[j] = (1.0 - alpha) * q[j] + alpha * 1.0;
        ++q_obs[j];
      } else {
        const double alpha = std::max(kAlphaP, 1.0 / static_cast<double>(q_obs[j] + 4));
        q[j] = (1.0 - alpha) * q[j] + alpha * 0.0;
        ++q_obs[j];
        break;
      }
    }
  }
};

}  // namespace ts::sched
