#include "sampling_ref.h"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "kernels/sampling/philox.h"

namespace ts {
namespace sampling_ref {

using kernels::sampling::kMaxLogitBias;
using kernels::sampling::kMaxTopLogprobs;
using kernels::sampling::kSampleBanThinking;
using kernels::sampling::kSampleLogprobs;
using kernels::sampling::kSampleUseMask;
using model::kVocab;

float gumbel(uint64_t seed, uint64_t step, int id) {
  const float u = kernels::sampling::noise_uniform(kernels::sampling::noise_bits(seed, step, static_cast<uint32_t>(id)));
  return -std::log(-std::log(u));
}

RowResult sample_row(const RowInput& in) {
  const auto& P = in.P;
  RowResult r;
  std::vector<float> raw(kVocab), v(kVocab);
  for (int i = 0; i < kVocab; ++i) {
    float x = in.logits[i];
    if (!std::isfinite(x)) {
      r.nonfinite = true;
      x = -INFINITY;
    }
    raw[i] = x;
    float y = x;
    if (P.repetition_penalty != 1.0f && ((in.seen[i >> 5] >> (i & 31)) & 1u))
      y = y > 0.0f ? y / P.repetition_penalty : y * P.repetition_penalty;
    if (P.presence_penalty != 0.0f || P.frequency_penalty != 0.0f) {
      const float c = static_cast<float>(in.counts[i]);
      y = y - P.frequency_penalty * c;
      if (c > 0.0f) y = y - P.presence_penalty;
    }
    v[i] = y;
  }
  for (int e = 0; e < std::min(P.n_bias, kMaxLogitBias); ++e) {
    const int id = in.bias_ids[e];
    if (id >= 0 && id < kVocab) v[id] = v[id] + in.bias_values[e];
  }
  if ((P.flags & kSampleUseMask) && in.allow_mask)
    for (int i = 0; i < kVocab; ++i)
      if (!((in.allow_mask[i >> 5] >> (i & 31)) & 1u)) v[i] = -INFINITY;
  if (P.flags & kSampleBanThinking) v[model::kThinkingTokenId] = -INFINITY;  // ban flag

  const bool greedy = !(P.temperature > 0.0f);
  r.l.resize(kVocab);
  for (int i = 0; i < kVocab; ++i) {
    float t = greedy ? v[i] : v[i] / P.temperature;
    if (std::isnan(t)) t = -INFINITY;
    r.l[i] = t;
  }
  r.kept.assign(kVocab, 0);
  for (int i = 0; i < kVocab; ++i) r.kept[i] = r.l[i] > -INFINITY;

  if (!greedy) {
    std::vector<int> order;
    for (int i = 0; i < kVocab; ++i)
      if (r.kept[i]) order.push_back(i);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return r.l[a] > r.l[b] || (r.l[a] == r.l[b] && a < b); });
    if (!order.empty()) {
      const float M = r.l[order[0]];
      float tau = -INFINITY;
      size_t nk = order.size();
      if (P.top_k > 0 && P.top_k < kVocab && static_cast<size_t>(P.top_k) < order.size()) {
        const float tk = r.l[order[P.top_k - 1]];
        tau = std::max(tau, tk);
        nk = 0;
        while (nk < order.size() && r.l[order[nk]] >= tk) ++nk;
      }
      if (P.top_p < 1.0f) {
        double z = 0.0;
        for (size_t j = 0; j < nk; ++j) z += std::exp(static_cast<double>(r.l[order[j]]) - M);
        double cum = 0.0;
        for (size_t j = 0; j < nk; ++j) {
          cum += std::exp(static_cast<double>(r.l[order[j]]) - M);
          if (cum >= static_cast<double>(P.top_p) * z) {
            tau = std::max(tau, r.l[order[j]]);
            break;
          }
        }
      }
      if (P.min_p > 0.0f) tau = std::max(tau, M + std::log(P.min_p));
      for (int i = 0; i < kVocab; ++i) r.kept[i] = r.kept[i] && r.l[i] >= tau;
    }
  }
  r.n_kept = 0;
  for (int i = 0; i < kVocab; ++i) r.n_kept += r.kept[i] ? 1 : 0;

  // Draw (greedy: argmax v).
  float best = -INFINITY, second = -INFINITY;
  int tok = -1;
  for (int i = 0; i < kVocab; ++i) {
    if (!r.kept[i]) continue;
    const float s = greedy ? r.l[i] : r.l[i] + gumbel(P.seed, in.rng_step, i);
    if (s > best) {
      second = best;
      best = s;
      tok = i;
    } else if (s > second) {
      second = s;
    }
  }
  if (tok < 0) {
    r.nonfinite = true;
    tok = 0;
  }
  r.token = tok;
  r.best_score = best;
  r.second_score = second;

  // Model logprobs.
  double mx = -INFINITY;
  for (int i = 0; i < kVocab; ++i) mx = std::max(mx, static_cast<double>(raw[i]));
  double z = 0.0;
  for (int i = 0; i < kVocab; ++i)
    if (raw[i] > -INFINITY) z += std::exp(raw[i] - mx);
  const double logz = mx + std::log(z);
  r.logprob = static_cast<float>(raw[tok] - logz);
  if ((P.flags & kSampleLogprobs) && P.top_logprobs > 0) {
    std::vector<int> ids(kVocab);
    std::iota(ids.begin(), ids.end(), 0);
    const int n = std::min(P.top_logprobs, kMaxTopLogprobs);
    std::partial_sort(ids.begin(), ids.begin() + n, ids.end(),
                      [&](int a, int b) { return raw[a] > raw[b] || (raw[a] == raw[b] && a < b); });
    for (int j = 0; j < n; ++j) {
      r.top_ids.push_back(ids[j]);
      r.top_logprobs.push_back(static_cast<float>(raw[ids[j]] - logz));
    }
  }
  return r;
}

}  // namespace sampling_ref
}  // namespace ts
