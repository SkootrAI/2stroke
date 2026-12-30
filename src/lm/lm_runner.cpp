#include "lm/lm_runner.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <thread>

#include "core/device_error.h"

namespace ts {
namespace lm {

void host_logprobs(const std::vector<float>& x, engine::TokenId id, int top, sched::SampledToken* out) {
  const int n = static_cast<int>(x.size());
  auto at = [&](int i) { return std::isfinite(x[static_cast<size_t>(i)]) ? x[static_cast<size_t>(i)] : -INFINITY; };
  float mx = -INFINITY;
  for (int i = 0; i < n; ++i) mx = std::max(mx, at(i));
  double sum = 0.0;
  for (int i = 0; i < n; ++i)
    if (std::isfinite(x[static_cast<size_t>(i)])) sum += std::exp(static_cast<double>(x[static_cast<size_t>(i)]) - mx);
  const double lse = mx + std::log(sum);
  auto lp = [&](int i) { return std::isfinite(at(i)) ? static_cast<float>(at(i) - lse) : -INFINITY; };
  out->logprob = id >= 0 && id < n ? lp(id) : -INFINITY;
  out->top.clear();
  top = std::min(top, n);
  if (top <= 0) return;
  std::vector<int> idx(static_cast<size_t>(n));
  std::iota(idx.begin(), idx.end(), 0);
  std::partial_sort(idx.begin(), idx.begin() + top, idx.end(),
                    [&](int a, int b) { return at(a) > at(b) || (at(a) == at(b) && a < b); });
  for (int i = 0; i < top; ++i) out->top.push_back({idx[static_cast<size_t>(i)], lp(idx[static_cast<size_t>(i)])});
}

LmRunner::LmRunner(std::unique_ptr<StepCore> core) : core_(std::move(core)) {
  params_.resize(static_cast<size_t>(core_->options().max_seqs));
}

Status LmRunner::check(int seq) const {
  if (!core_->in_use(seq)) return invalid_argument("sequence %d is not in use", seq);
  return Status::ok();
}

Result<int> LmRunner::add_sequence(int cap) {
  TS_ASSIGN_OR_RETURN(int seq, core_->add_sequence(cap));
  params_[static_cast<size_t>(seq)] = SampleParams{};
  return seq;
}

Status LmRunner::remove_sequence(int seq) { return core_->remove_sequence(seq); }

Status LmRunner::set_sampling(int seq, const engine::SamplingParams& p, uint64_t seed) {
  TS_RETURN_IF_ERROR(check(seq));
  SampleParams s;  // no mask, no ban: set_masks and set_thinking_ban turn them on for this request
  s.temperature = p.temperature;
  s.top_p = p.top_p;
  s.min_p = p.min_p;
  s.presence_penalty = p.presence_penalty;
  s.frequency_penalty = p.frequency_penalty;
  s.repetition_penalty = p.repetition_penalty;
  s.top_k = p.top_k;
  s.seed = seed;
  params_[static_cast<size_t>(seq)] = s;
  return core_->start_request(seq, s);
}

Status LmRunner::set_masks(const std::vector<int>& seqs, const std::vector<const uint32_t*>& masks) {
  if (mask_words() <= 0) return sched::ModelRunner::set_masks(seqs, masks);
  if (seqs.size() != masks.size()) return internal_error("%zu mask rows for %zu sequences", masks.size(), seqs.size());
  for (size_t i = 0; i < seqs.size(); ++i) {
    TS_RETURN_IF_ERROR(check(seqs[i]));
    SampleParams& p = params_[static_cast<size_t>(seqs[i])];
    const bool want = masks[i] != nullptr;
    if (p.use_mask == want) continue;
    p.use_mask = want;
    TS_RETURN_IF_ERROR(core_->set_params(seqs[i], p));
  }
  return core_->set_masks(masks);
}

Status LmRunner::set_thinking_ban(int seq, bool ban) {
  if (!can_ban_thinking()) return ban ? sched::ModelRunner::set_thinking_ban(seq, ban) : Status::ok();
  TS_RETURN_IF_ERROR(check(seq));
  SampleParams& p = params_[static_cast<size_t>(seq)];
  if (p.ban == ban) return Status::ok();
  p.ban = ban;
  return core_->set_params(seq, p);
}

void LmRunner::token(const StepTokens& t, size_t row, int top, sched::SampledToken* out) const {
  *out = sched::SampledToken{};
  out->id = t.ids[row];
  const uint32_t word = t.errors[row];
  if (word != 0) {
    out->error = internal_error("device error word 0x%x (%s)", word, model::device_error_names(word).c_str());
  } else if (out->id < 0 || out->id >= core_->shape().sample_rows) {
    out->error = internal_error("the device sampled id %d, outside [0, %d)", out->id, core_->shape().sample_rows);
  } else if (top >= 0 && row < t.logprobs.size() && t.logprobs[row].set) {
    out->logprob = t.logprobs[row].logprob;
    for (const auto& e : t.logprobs[row].top) out->top.push_back({e.first, e.second});
  } else if (top >= 0 && row < t.logits.size() && !t.logits[row].empty()) {
    host_logprobs(t.logits[row], out->id, top, out);
  }
}

// Asks the device for a row's log-probabilities (once; the parameters keep it). *host: they come from the logits instead.
Status LmRunner::want_logprobs(int seq, int top, bool* host) {
  *host = top >= 0 && (!core_->device_logprobs() || top > kMaxTopLogprobs);
  if (!core_->device_logprobs()) return Status::ok();
  TS_RETURN_IF_ERROR(check(seq));
  SampleParams& p = params_[static_cast<size_t>(seq)];
  const int want = top < 0 || *host ? -1 : top;
  if (p.logprobs == want) return Status::ok();
  p.logprobs = want;
  return core_->set_params(seq, p);
}

Status LmRunner::prefill(int seq, const engine::TokenId* ids, int n, bool last, int top, sched::SampledToken* out) {
  StepTokens t;
  bool host = false;
  if (last) TS_RETURN_IF_ERROR(want_logprobs(seq, top, &host));
  TS_RETURN_IF_ERROR(core_->prefill(seq, ids, n, host, last ? &t : nullptr));
  // The word is sticky, so it also covers the earlier slices of this prompt.
  if (last) token(t, 0, top, out);
  return Status::ok();
}

Status LmRunner::score_prompt_logprobs(int seq, const engine::TokenId* ids, int n, int top_logprobs,
                                       std::vector<engine::PromptTokenLogprob>* out) {
  out->clear();
  if (n <= 1) return Status::ok();
  std::vector<int> positions(static_cast<size_t>(n - 1));
  std::iota(positions.begin(), positions.end(), 0);
  out->resize(static_cast<size_t>(n - 1));
  const int vocab = core_->shape().sample_rows;
  const int top = std::min(std::max(top_logprobs, 0), vocab);
  std::vector<float> batch_buf;
  auto fn = [&](backend::Stream& stream, const float* /*logits*/, int ld, const std::vector<int>& group) -> Status {
    const int B = static_cast<int>(group.size());
    batch_buf.resize(static_cast<size_t>(B) * static_cast<size_t>(vocab));
    const size_t row_bytes = static_cast<size_t>(vocab) * sizeof(float);
    for (int b = 0; b < B; ++b) {
      TS_RETURN_IF_ERROR(core_->device().copy_to_host_async(
          batch_buf.data() + static_cast<size_t>(b) * static_cast<size_t>(vocab),
          core_->logits(), static_cast<size_t>(b) * static_cast<size_t>(ld) * sizeof(float), row_bytes, stream));
    }
    TS_RETURN_IF_ERROR(stream.synchronize());
    auto process_row = [&](int b) {
      const float* x = batch_buf.data() + static_cast<size_t>(b) * static_cast<size_t>(vocab);
      const int pos = group[static_cast<size_t>(b)];
      const engine::TokenId target = ids[pos + 1];
      float mx = -INFINITY;
      // Single pass for max + top-K (avoids 248K index allocation & partial_sort)
      std::pair<float, int> topk[24];
      int filled = 0;
      for (int i = 0; i < vocab; ++i) {
        const float v = std::isfinite(x[i]) ? x[i] : -INFINITY;
        if (v > mx) mx = v;
        if (top > 0) {
          if (filled < top) {
            int j = filled++;
            while (j > 0 && (v > topk[j - 1].first || (v == topk[j - 1].first && i < topk[j - 1].second))) {
              topk[j] = topk[j - 1];
              --j;
            }
            topk[j] = {v, i};
          } else if (v > topk[top - 1].first) {
            int j = top - 1;
            while (j > 0 && (v > topk[j - 1].first || (v == topk[j - 1].first && i < topk[j - 1].second))) {
              topk[j] = topk[j - 1];
              --j;
            }
            topk[j] = {v, i};
          }
        }
      }
      double sum = 0.0;
      for (int i = 0; i < vocab; ++i)
        if (std::isfinite(x[i])) sum += std::exp(static_cast<double>(x[i]) - mx);
      const double lse = mx + std::log(sum);
      engine::PromptTokenLogprob& dst = (*out)[static_cast<size_t>(pos)];
      const float tv = (target >= 0 && target < vocab && std::isfinite(x[target])) ? x[target] : -INFINITY;
      dst.logprob = std::isfinite(tv) ? static_cast<float>(tv - lse) : -INFINITY;
      dst.top_logprobs.resize(static_cast<size_t>(filled));
      for (int k = 0; k < filled; ++k) {
        const float v = topk[k].first;
        dst.top_logprobs[static_cast<size_t>(k)] = {topk[k].second, std::isfinite(v) ? static_cast<float>(v - lse) : -INFINITY};
      }
    };
    const int nthreads = std::min(B, std::max(1, static_cast<int>(std::thread::hardware_concurrency())));
    if (nthreads <= 1) {
      for (int b = 0; b < B; ++b) process_row(b);
    } else {
      std::vector<std::thread> workers;
      workers.reserve(static_cast<size_t>(nthreads));
      for (int t = 0; t < nthreads; ++t) {
        workers.emplace_back([&, t]() {
          for (int b = t; b < B; b += nthreads) process_row(b);
        });
      }
      for (auto& w : workers) w.join();
    }
    return Status::ok();
  };
  return core_->score_prompt(seq, ids, n, positions, fn);
}

Status LmRunner::decode(const std::vector<int>& seqs, const std::vector<int>& top, std::vector<sched::SampledToken>* out) {
  if (top.size() != seqs.size()) return internal_error("%zu logprob counts for %zu rows", top.size(), seqs.size());
  std::vector<bool> want;
  for (size_t i = 0; i < seqs.size(); ++i) {
    bool host = false;
    TS_RETURN_IF_ERROR(want_logprobs(seqs[i], top[i], &host));
    want.push_back(host);
  }
  StepTokens t;
  TS_RETURN_IF_ERROR(core_->decode(seqs, want, &t));
  out->assign(seqs.size(), sched::SampledToken{});
  for (size_t i = 0; i < seqs.size(); ++i) token(t, i, top[i], &(*out)[i]);
  return Status::ok();
}

Status LmRunner::speculate(const std::vector<int>& seqs, int k, const std::vector<engine::TokenId>& stop_ids,
                           std::vector<std::vector<sched::SampledToken>>* out) {
  std::vector<std::vector<int32_t>> ids;
  std::vector<uint32_t> errs;
  TS_RETURN_IF_ERROR(core_->speculate_batch(seqs, k, stop_ids, &ids, &errs));
  out->assign(seqs.size(), {});
  for (size_t b = 0; b < seqs.size(); ++b) {
    for (size_t i = 0; i < ids[b].size(); ++i) {
      sched::SampledToken tok;
      tok.id = ids[b][i];
      if (i == 0 && errs[b] != 0)
        tok.error = internal_error("device error word 0x%x (%s)", errs[b], model::device_error_names(errs[b]).c_str());
      (*out)[b].push_back(std::move(tok));
    }
  }
  return Status::ok();
}

Status LmRunner::set_images(int seq, const std::vector<engine::TokenId>& prompt, const std::vector<vision::Image>& images) {
  return core_->set_images(seq, prompt, images);
}

}  // namespace lm
}  // namespace ts
