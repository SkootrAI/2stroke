#include "blocks/score.h"

#include <cmath>

#include "backend/device_compat.h"

namespace ts {
namespace blocks {
namespace {

constexpr int kThreads = 256;

TS_DEVICE bool finite32(float x) { return fabsf(x) <= 3.402823466e38f; }

// One block a row. Every thread takes the values thread, thread + 256, ...; thread 0 adds what they found, in order.
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) score_kernel(ScoreArgs a) {
  TS_SHARED double part[kThreads];
  TS_SHARED float best[kThreads];
  TS_SHARED int best_id[kThreads];
  TS_SHARED double lse[2];
  TS_SHARED float top_value[2];  // the last top value and id found, for the next pass
  TS_SHARED int top_id[2];
  const int b = static_cast<int>(ts_block_x()), me = static_cast<int>(ts_thread_x());
  const float* x = a.logits + static_cast<size_t>(b) * a.ld;
  const float* r = a.ref + static_cast<size_t>(b) * a.ref_ld;
  ScoreRow* out = a.out + b;

  // Counts and the largest difference.
  int bad = 0, ref_bad = 0;
  float diff = 0.0f;
  for (int i = me; i < a.vocab; i += kThreads) {
    const bool fx = finite32(x[i]), fr = finite32(r[i]);
    bad += !fx;
    ref_bad += !fr;
    if (fx && fr) diff = fmaxf(diff, fabsf(x[i] - r[i]));
  }
  best[me] = diff;
  best_id[me] = bad;
  part[me] = ref_bad;
  ts_barrier();
  if (me == 0) {
    float d = 0.0f;
    int nb = 0, nr = 0;
    for (int t = 0; t < kThreads; ++t) {
      d = fmaxf(d, best[t]);
      nb += best_id[t];
      nr += static_cast<int>(part[t]);
    }
    out->max_abs = d;
    out->bad = nb;
    out->ref_bad = nr;
  }
  ts_barrier();

  // log sum exp of both rows.
  for (int which = 0; which < 2; ++which) {
    const float* v = which ? r : x;
    float m = -INFINITY;
    for (int i = me; i < a.vocab; i += kThreads)
      if (finite32(v[i])) m = fmaxf(m, v[i]);
    best[me] = m;
    ts_barrier();
    if (me == 0) {
      float top = -INFINITY;
      for (int t = 0; t < kThreads; ++t) top = fmaxf(top, best[t]);
      top_value[0] = top;
    }
    ts_barrier();
    const double peak = top_value[0];
    double sum = 0.0;
    for (int i = me; i < a.vocab; i += kThreads)
      if (finite32(v[i])) sum += exp(static_cast<double>(v[i]) - peak);
    part[me] = sum;
    ts_barrier();
    if (me == 0) {
      double all = 0.0;
      for (int t = 0; t < kThreads; ++t) all += part[t];
      lse[which] = peak + log(all);
    }
    ts_barrier();
  }

  // KL. Where the reference has mass and the row has none, it is infinite.
  double kl = 0.0;
  for (int i = me; i < a.vocab; i += kThreads) {
    if (!finite32(r[i])) continue;
    const double lr = static_cast<double>(r[i]) - lse[1];
    const double p = exp(lr);
    if (p == 0.0) continue;
    kl += finite32(x[i]) ? p * (lr - (static_cast<double>(x[i]) - lse[0])) : static_cast<double>(INFINITY);
  }
  part[me] = kl;
  ts_barrier();
  if (me == 0) {
    double all = 0.0;
    for (int t = 0; t < kThreads; ++t) all += part[t];
    out->kl = all;
  }
  ts_barrier();

  // The best ids, one pass each: the largest (value, then lower id) after the last one found.
  for (int which = 0; which < 2; ++which) {
    const float* v = which ? r : x;
    int32_t* ids = which ? out->ref_top : out->top;
    if (me == 0) {
      top_value[which] = INFINITY;
      top_id[which] = -1;
    }
    float first = 0.0f;
    ts_barrier();
    for (int k = 0; k < kScoreTop; ++k) {
      const float pv = top_value[which];
      const int pid = top_id[which];
      float bv = -INFINITY;
      int bid = 2147483647;
      for (int i = me; i < a.vocab; i += kThreads) {
        const float q = finite32(v[i]) ? v[i] : -INFINITY;
        if (!(q < pv || (q == pv && i > pid))) continue;
        if (q > bv || (q == bv && i < bid)) {
          bv = q;
          bid = i;
        }
      }
      best[me] = bv;
      best_id[me] = bid;
      ts_barrier();
      if (me == 0) {
        float tv = -INFINITY;
        int tid = 2147483647;
        for (int t = 0; t < kThreads; ++t)
          if (best[t] > tv || (best[t] == tv && best_id[t] < tid)) {
            tv = best[t];
            tid = best_id[t];
          }
        ids[k] = tid;
        if (which == 1 && k == 0) first = tv;
        if (which == 1 && k == 1) out->margin = first - tv;
        top_value[which] = tv;
        top_id[which] = tid;
      }
      ts_barrier();
    }
  }
}

// The sums one thread holds, in DiffRow's order: n d dd r rr dr pd pdd, then n d dd of each band.
constexpr int kDiffSums = 8 + 3 * kDiffBands;

TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) diff_kernel(ScoreArgs a, DiffRow* rows) {
  TS_SHARED double part[kThreads];
  TS_SHARED float best[kThreads];
  TS_SHARED int best_id[kThreads];
  TS_SHARED double common[2];  // the log sum exp of the reference, the mean of d
  const int b = static_cast<int>(ts_block_x()), me = static_cast<int>(ts_thread_x());
  const float* x = a.logits + static_cast<size_t>(b) * a.ld;
  const float* r = a.ref + static_cast<size_t>(b) * a.ref_ld;
  DiffRow* out = rows + b;

  float m = -INFINITY;
  for (int i = me; i < a.vocab; i += kThreads)
    if (finite32(x[i]) && finite32(r[i])) m = fmaxf(m, r[i]);
  best[me] = m;
  ts_barrier();
  for (int t = 0; t < kThreads; ++t) m = fmaxf(m, best[t]);
  ts_barrier();
  const double peak = m;
  double sum = 0.0;
  for (int i = me; i < a.vocab; i += kThreads)
    if (finite32(x[i]) && finite32(r[i])) sum += exp(static_cast<double>(r[i]) - peak);
  part[me] = sum;
  ts_barrier();
  if (me == 0) {
    double all = 0.0;
    for (int t = 0; t < kThreads; ++t) all += part[t];
    common[0] = peak + log(all);
  }
  ts_barrier();

  double acc[kDiffSums];
  float top[kDiffBands];
  for (int q = 0; q < kDiffSums; ++q) acc[q] = 0.0;
  for (int k = 0; k < kDiffBands; ++k) top[k] = 0.0f;
  float worst = -1.0f;
  int worst_id = 2147483647;
  for (int i = me; i < a.vocab; i += kThreads) {
    if (!finite32(x[i]) || !finite32(r[i])) continue;
    const double v = static_cast<double>(r[i]), d = static_cast<double>(x[i]) - v, lp = v - common[0], p = exp(lp);
    const float ad = static_cast<float>(fabs(d));
    const int band = p > 1e-3 ? 0 : p > 1e-6 ? 1 : p > 1e-9 ? 2 : 3;
    acc[0] += 1.0;
    acc[1] += d;
    acc[2] += d * d;
    acc[3] += v;
    acc[4] += v * v;
    acc[5] += d * v;
    acc[6] += p * d;
    acc[7] += p * (d * d);
    acc[8 + 3 * band] += 1.0;
    acc[9 + 3 * band] += d;
    acc[10 + 3 * band] += d * d;
    top[band] = fmaxf(top[band], ad);
    if (ad > worst) {
      worst = ad;
      worst_id = i;
    }
  }
  double* to = &out->n;
  for (int q = 0; q < kDiffSums; ++q) {
    part[me] = acc[q];
    ts_barrier();
    if (me == 0) {
      double all = 0.0;
      for (int t = 0; t < kThreads; ++t) all += part[t];
      to[q] = all;
      if (q == 0) common[1] = all;
      if (q == 1) common[1] = common[1] > 0.0 ? all / common[1] : 0.0;
    }
    ts_barrier();
  }
  for (int k = 0; k < kDiffBands; ++k) {
    best[me] = top[k];
    ts_barrier();
    if (me == 0) {
      float all = 0.0f;
      for (int t = 0; t < kThreads; ++t) all = fmaxf(all, best[t]);
      out->max_abs[k] = all;
    }
    ts_barrier();
  }
  best[me] = worst;
  best_id[me] = worst_id;
  ts_barrier();
  if (me == 0) {
    float all = -1.0f;
    int id = 2147483647;
    for (int t = 0; t < kThreads; ++t)
      if (best[t] > all || (best[t] == all && best_id[t] < id)) {
        all = best[t];
        id = best_id[t];
      }
    const bool any = all >= 0.0f;
    out->worst_id = any ? id : -1;
    out->worst_logit = any ? x[id] : 0.0f;
    out->worst_ref = any ? r[id] : 0.0f;
    out->worst_logp = any ? static_cast<double>(r[id]) - common[0] : 0.0;
  }
  ts_barrier();
  float dev = 0.0f;
  for (int i = me; i < a.vocab; i += kThreads)
    if (finite32(x[i]) && finite32(r[i]))
      dev = fmaxf(dev, static_cast<float>(fabs(static_cast<double>(x[i]) - static_cast<double>(r[i]) - common[1])));
  best[me] = dev;
  ts_barrier();
  if (me == 0) {
    float all = 0.0f;
    for (int t = 0; t < kThreads; ++t) all = fmaxf(all, best[t]);
    out->max_dev = all;
  }
}

}  // namespace

Status score_diff(backend::Stream& s, const ScoreArgs& a, DiffRow* out) {
  ScoreArgs checked = a;
  checked.out = reinterpret_cast<ScoreRow*>(out);  // the same checks; not written
  TS_RETURN_IF_ERROR(score_check(checked));
  return TS_LAUNCH(diff_kernel, dim3(static_cast<unsigned>(a.rows)), dim3(kThreads), 0, s, a, out);
}

Status score(backend::Stream& s, const ScoreArgs& a) {
  TS_RETURN_IF_ERROR(score_check(a));
  return TS_LAUNCH(score_kernel, dim3(static_cast<unsigned>(a.rows)), dim3(kThreads), 0, s, a);
}

}  // namespace blocks
}  // namespace ts
