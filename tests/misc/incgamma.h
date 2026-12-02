// Regularized incomplete gamma functions P(a, x) and Q(a, x) = 1 - P(a, x), for chi-square p-values
// (p = Q(dof / 2, chi2 / 2)). Host only, header only. Written from NIST DLMF chapter 8:
//   lower branch (x < a + 1): DLMF 8.7.1 / 8.11.4,
//     P(a, x) = x^a e^-x / Gamma(a + 1) * sum_{k>=0} x^k / ((a + 1)(a + 2)...(a + k));
//   upper branch (x >= a + 1): the continued fraction DLMF 8.9.2,
//     Gamma(a, x) = x^a e^-x / (x + (1 - a)/(1 + 1/(x + (2 - a)/(1 + 2/(x + ...))))),
//     evaluated bottom-up at a fixed depth that is doubled until two depths agree.
#pragma once

#include <cmath>
#include <limits>

namespace ts {
namespace incgamma {

// P(a, x) by the power series DLMF 8.11.4; converges for every x >= 0, fast for x < a + 1. Requires a > 0, x > 0.
inline double lower_series(double a, double x) {
  // Term ratio t_k / t_{k-1} = x / (a + k); the sum of the t_k starts at t_0 = 1.
  double term = 1.0, total = 1.0;
  for (int k = 1; k < 100000; ++k) {
    term *= x / (a + k);
    total += term;
    if (term <= total * 1e-17) break;
  }
  const double scale = std::exp(a * std::log(x) - x - std::lgamma(a + 1.0));  // x^a e^-x / Gamma(a + 1)
  return scale * total;
}

// Q(a, x) by the continued fraction DLMF 8.9.2 truncated after `depth` levels and evaluated from the bottom up.
// Level k contributes (k - a) / (1 + k / (x + next)); the truncated tail is 0. For k < a the partial numerator
// k - a is negative but its magnitude stays below a - k, so for x > a - 1 every denominator stays positive.
inline double upper_fraction_at_depth(double a, double x, int depth) {
  double tail = 0.0;
  for (int k = depth; k >= 1; --k) {
    const double inner = k / (x + tail);
    tail = (k - a) / (1.0 + inner);
  }
  return std::exp(a * std::log(x) - x - std::lgamma(a)) / (x + tail);  // x^a e^-x / Gamma(a) / fraction
}

// Q(a, x) by DLMF 8.9.2, depth doubled from 16 until the relative change is below a few ulp. Requires a > 0,
// x > a - 1 (x >= a + 1 in normal use).
inline double upper_fraction(double a, double x) {
  int depth = 16;
  double prev = upper_fraction_at_depth(a, x, depth);
  while (depth < (1 << 22)) {
    depth *= 2;
    const double next = upper_fraction_at_depth(a, x, depth);
    if (std::fabs(next - prev) <= 4e-16 * std::fabs(next)) return next;
    prev = next;
  }
  return prev;
}

// Q(a, x), the regularized upper incomplete gamma function, in [0, 1].
// Policy: NaN in -> NaN out; x <= 0 -> 1; x = +inf -> 0; a = +inf (finite x) -> 1; a <= 0 uses the a -> 0+
// limit (1 for x <= 0, otherwise 0), so a chi-square with 0 degrees of freedom gives p = 1 at statistic 0.
inline double q(double a, double x) {
  if (std::isnan(a) || std::isnan(x)) return std::numeric_limits<double>::quiet_NaN();
  if (x <= 0.0) return 1.0;
  if (a <= 0.0) return 0.0;
  if (std::isinf(x)) return 0.0;
  if (std::isinf(a)) return 1.0;
  double v = x < a + 1.0 ? 1.0 - lower_series(a, x) : upper_fraction(a, x);
  if (v < 0.0) v = 0.0;
  if (v > 1.0) v = 1.0;
  return v;
}

// P(a, x) = 1 - Q(a, x), with the same input policy.
inline double p(double a, double x) {
  if (std::isnan(a) || std::isnan(x)) return std::numeric_limits<double>::quiet_NaN();
  if (x <= 0.0) return 0.0;
  if (a <= 0.0) return 1.0;
  if (std::isinf(x)) return 1.0;
  if (std::isinf(a)) return 0.0;
  double v = x < a + 1.0 ? lower_series(a, x) : 1.0 - upper_fraction(a, x);
  if (v < 0.0) v = 0.0;
  if (v > 1.0) v = 1.0;
  return v;
}

}  // namespace incgamma
}  // namespace ts
