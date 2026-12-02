#include "ref/compare.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace ts {
namespace ref {

namespace {

// log-softmax normalizer of a row, in double.
double log_sum_exp(const float* x, int64_t n, double& mx_out) {
  double mx = -INFINITY;
  for (int64_t i = 0; i < n; ++i) mx = std::max(mx, static_cast<double>(x[i]));
  double s = 0.0;
  for (int64_t i = 0; i < n; ++i) s += std::exp(static_cast<double>(x[i]) - mx);
  mx_out = mx;
  return mx + std::log(s);
}

int64_t argmax(const float* x, int64_t n) {
  int64_t b = 0;
  for (int64_t i = 1; i < n; ++i)
    if (x[i] > x[b]) b = i;
  return b;
}

}  // namespace

LogitStats compare_logits(const float* ref, const float* ours, int64_t rows, int64_t vocab) {
  LogitStats s;
  s.rows = rows;
  for (int64_t r = 0; r < rows; ++r) {
    const float* a = ref + r * vocab;
    const float* b = ours + r * vocab;
    double ma, mb;
    const double la = log_sum_exp(a, vocab, ma), lb = log_sum_exp(b, vocab, mb);
    double kl = 0.0, mx = 0.0;
    for (int64_t i = 0; i < vocab; ++i) {
      const double lpa = a[i] - la, lpb = b[i] - lb;
      kl += std::exp(lpa) * (lpa - lpb);
      mx = std::max(mx, std::fabs(static_cast<double>(a[i]) - b[i]));
    }
    kl = std::max(kl, 0.0);
    const int64_t ia = argmax(a, vocab), ib = argmax(b, vocab);
    s.kl.push_back(kl);
    s.maxabs.push_back(mx);
    s.argmax_ref.push_back(ia);
    s.argmax_ours.push_back(ib);
    if (ia == ib) ++s.top1_agree;
    s.max_kl = std::max(s.max_kl, kl);
    s.mean_kl += kl;
    s.max_abs = std::max(s.max_abs, mx);
  }
  if (rows) {
    s.mean_kl /= rows;
    std::vector<double> k = s.kl;
    std::sort(k.begin(), k.end());
    s.median_kl = rows % 2 ? k[rows / 2] : 0.5 * (k[rows / 2 - 1] + k[rows / 2]);
  }
  return s;
}

TensorStats compare_tensor(const float* ref, const float* ours, int64_t n) {
  TensorStats s;
  s.n = n;
  double num = 0, den = 0;
  for (int64_t i = 0; i < n; ++i) {
    const double a = ref[i], b = ours[i];
    if (a == b) ++s.exact;
    const double d = std::fabs(a - b);
    num += d * d;
    den += a * a;
    if (d > s.max_abs) {
      s.max_abs = d;
      s.worst_index = i;
    }
    if (d > 0) {
      // In bf16 ulps of the larger magnitude (2^(e - 8) for a value in [2^(e-1), 2^e)).
      int e = 0;
      std::frexp(std::max(std::fabs(a), std::fabs(b)), &e);
      s.max_ulps = std::max(s.max_ulps, d / std::ldexp(1.0, e - 8));
    }
  }
  s.rel_rms = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
  return s;
}

std::string format_logit_stats(const std::string& name, const LogitStats& s) {
  char buf[512];
  std::snprintf(buf, sizeof(buf),
                "%-28s rows %4lld  top1 %5.1f%% (%lld/%lld)  KL median %.3e mean %.3e max %.3e  max|dlogit| %.4f",
                name.c_str(), (long long)s.rows, 100.0 * s.top1_rate(), (long long)s.top1_agree, (long long)s.rows,
                s.median_kl, s.mean_kl, s.max_kl, s.max_abs);
  return buf;
}

std::string format_tensor_stats(const TensorStats& s) {
  char buf[256];
  std::snprintf(buf, sizeof(buf), "exact %6.2f%%  max|d| %.4g  max ulps %.1f  rel_rms %.3e",
                s.n ? 100.0 * s.exact / s.n : 0.0, s.max_abs, s.max_ulps, s.rel_rms);
  return buf;
}

}  // namespace ref
}  // namespace ts
