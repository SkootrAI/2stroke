// The error bound of a prefill score (blocks/attn_prefill.h), for any order of the additions inside a matrix step.
// u = 2^-24, n = d / 16 steps, g(k) = k u / (1 - k u). Every bound below is for the pair (hi, lo) before scaling.
//
//   A: the 16 products of a step are integers times gq gk, their absolute sum at most 2^24 gq gk, so every partial sum, in any
//      order, is an FP32 number: no error. The two-sum over n steps is exact but for lo, a sum of n errors, each at most u
//      times a partial sum: error g(n) n u M, with M = sum |q.hi k.hi|. (Second order.)
//   B: a step adds 32 products, at most 32 additions in any order (with the zero it starts from), then n steps: every term
//      passes at most 32 + n roundings: error g(32 + n) S 2^-10, S = sum (|q.hi k.lo| + |q.lo k|).
//   the pair: adding B 2^-10 by two-sum loses only in lo: u |lo|; scaling the pair loses u |lo| three times and the fused residue
//      once: 4 u (|lo| + u |hi|), and the scale pair is off by u^2.
// The softmax then uses x = (s - m), one rounding: u |x|. With w = exp(-|x|), u |x| w <= u / e.
#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

namespace ts {
namespace attn_rig {

// |score pair - exact score| for one (q, k): sums over the channels, in FP64.
inline double prefill_score_bound(const std::vector<float>& qh, const std::vector<float>& ql, const float* k,
                                  const std::vector<float>& kh, const std::vector<float>& kl, int d, double scale) {
  const double u = std::ldexp(1.0, -24);
  const int n = d / 16;
  double M = 0, S = 0;
  for (size_t i = 0; i < static_cast<size_t>(d); ++i) {
    M += std::fabs(static_cast<double>(qh[i]) * kh[i]);
    S += std::fabs(static_cast<double>(qh[i]) * kl[i]) + std::fabs(static_cast<double>(ql[i]) * k[i]);
  }
  auto g = [&](double m) { return m * u / (1 - m * u); };
  const double a = g(n) * n * u * M, b = g(32 + n) * S / 1024;
  const double lo = n * u * M + S / 1024;                  // at most what lo holds
  return scale * (a + b + 5 * u * lo + 6 * u * u * (M + S / 1024));
}

// The FP16 matrix step of gfx11, as the recorded results of gfx1151 show it (test_wmma_probe.cpp holds a device to it). The 16 inner
// values are taken as 8 neighbours in pairs, in order, and each pair is one operation acc + p0 + p1:
//   - the products are aligned to the larger one, 2^E by the operands' exponents (FP16 subnormals count as 2^-14), and what lies
//     below 2^(E - 23) is lost; two negative products (a zero with a minus sign is one) cost one more unit of 2^(E - 23);
//   - the sum with the accumulator is an FP32 number, not rounded to nearest.
// So one step is off by at most the sum over its pairs of 2 2^(E - 23) + ulp(acc), in no order but its own: nothing is exact.
// One pair, with the sum it ends at.
inline double gfx11_pair_bound(const float* a, const float* b, double partial) {
  const auto exponent = [](float x) { return std::max(std::ilogb(std::fabs(x)), -14); };
  int e = -200;
  for (int i = 0; i < 2; ++i)
    if (a[i] != 0.0f && b[i] != 0.0f) e = std::max(e, exponent(a[i]) + exponent(b[i]));
  double v = e > -200 ? 2 * std::ldexp(1.0, e - 23) : 0;
  if (partial != 0) v += std::ldexp(1.0, std::ilogb(std::fabs(partial)) - 23);
  return v;
}
// A step of 16 that starts at an absolute value of at most `at`, which moves on; every partial sum is at most `at`.
inline double gfx11_step_bound(const float* a, const float* b, double& at) {
  double v = 0;
  for (int j = 0; j < 16; j += 2) {
    at += std::fabs(static_cast<double>(a[j]) * b[j]) + std::fabs(static_cast<double>(a[j + 1]) * b[j + 1]);
    v += gfx11_pair_bound(a + j, b + j, at);
  }
  return v;
}

// |score pair - exact score| for one (q, k) there, split by split_grid8(): the rounded steps of A are exact (blocks/attn_prefill.h has why;
// test_attn_prefill.cpp and the probe hold it), the steps of B err by the rule, and B counts 2^-8.
inline double prefill_score_bound_gfx11(const std::vector<float>& qh, const std::vector<float>& ql, const float* k,
                                        const std::vector<float>& kh, const std::vector<float>& kl, int d, double scale) {
  const double u = std::ldexp(1.0, -24);
  double b = 0, M = 0, S = 0;
  const double n = d / 16;
  for (int c = 0; c < d; c += 16) {
    for (int i = c; i < c + 16; ++i) M += std::fabs(static_cast<double>(qh[static_cast<size_t>(i)]) * kh[static_cast<size_t>(i)]);
    double at = 0;
    b += gfx11_step_bound(&qh[static_cast<size_t>(c)], &kl[static_cast<size_t>(c)], at);
    b += gfx11_step_bound(&ql[static_cast<size_t>(c)], k + c, at);
    S += at;
  }
  const double rest = (n + 1) * n * u * u * M + (n + 1) * u * S / 256 + 5 * u * (n * u * M + S / 256) + 6 * u * u * (M + S / 256);
  return scale * (b / 256 + rest);
}

}  // namespace attn_rig
}  // namespace ts
