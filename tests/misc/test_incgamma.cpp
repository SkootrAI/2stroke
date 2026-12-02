// Host tests of the regularized incomplete gamma functions (incgamma.h) against closed forms. The references
// are built independently in long double by iterated products, not through exp(... - lgamma).
#include <cmath>
#include <cstdio>
#include <vector>

#include "core/test.h"
#include "incgamma.h"

namespace {

std::vector<double> x_grid() {
  // 1e-3 .. 500, log-spaced, plus the integers and the branch points near small a + 1.
  std::vector<double> xs;
  for (int i = 0; i <= 240; ++i) xs.push_back(1e-3 * std::pow(5e5, i / 240.0));
  for (int i = 1; i <= 80; ++i) {
    xs.push_back(i);
    xs.push_back(i + 0.5);
  }
  return xs;
}

struct ErrMax {
  double rel = 0, abs = 0;
  int n = 0;
  void add(double got, long double want) {
    ++n;
    if (want > 1e-300L) {
      const double r = static_cast<double>(std::fabs((got - want) / want));
      if (r > rel) rel = r;
    } else {
      const double d = static_cast<double>(std::fabs(got - want));
      if (d > abs) abs = d;
    }
  }
};

}  // namespace

TEST(incgamma_integer_a_matches_poisson_sum) {
  // Q(n, x) = e^-x sum_{k<n} x^k / k!.
  ErrMax e;
  for (int n = 1; n <= 60; ++n) {
    for (double x : x_grid()) {
      const long double lx = x;
      long double t = std::exp(-lx), s = t;
      for (int k = 1; k < n; ++k) {
        t *= lx / k;
        s += t;
      }
      e.add(ts::incgamma::q(n, x), s);
    }
  }
  std::printf("  integer a (n = 1..60, %d points): max rel %.3g, max abs (Q <= 1e-300) %.3g\n", e.n, e.rel, e.abs);
  CHECK_LE(e.rel, 1e-12);
  CHECK_LE(e.abs, 1e-15);
}

TEST(incgamma_half_integer_a_matches_erfc_recurrence) {
  // Q(1/2, x) = erfc(sqrt x); Q(a + 1, x) = Q(a, x) + x^a e^-x / Gamma(a + 1), with the added term
  // x^(1/2) e^-x / Gamma(3/2) = 2 sqrt(x / pi) e^-x at a = 1/2, then times x / (a + 1) per step.
  ErrMax e;
  const long double pi = 3.141592653589793238462643383279502884L;
  for (double x : x_grid()) {
    const long double lx = x;
    long double qv = std::erfc(std::sqrt(lx));
    long double term = 2.0L * std::sqrt(lx / pi) * std::exp(-lx);
    double a = 0.5;
    for (int n = 0; n <= 60; ++n) {
      e.add(ts::incgamma::q(a, x), qv);
      qv += term;
      term *= lx / (a + 1.0L);
      a += 1.0;
    }
  }
  std::printf("  half-integer a (0.5..60.5, %d points): max rel %.3g, max abs (Q <= 1e-300) %.3g\n", e.n, e.rel,
              e.abs);
  CHECK_LE(e.rel, 1e-12);
  CHECK_LE(e.abs, 1e-15);
}

TEST(incgamma_branches_agree_near_the_switch) {
  // Around x = a + 1 both evaluations are valid: series P plus fraction Q must give 1. Both scale by
  // exp(a ln x - x - lgamma(.)), whose argument carries an absolute rounding error of order a * ulp, so the
  // bound grows with a: 1e-14 * max(1, a).
  const double as[] = {0.5, 1, 2.5, 7, 30, 104.5, 1000, 5000};
  for (double a : as) {
    double worst = 0;
    for (double dx = -0.5; dx <= 0.5; dx += 0.125) {
      const double x = a + 1 + dx;
      const double s = ts::incgamma::lower_series(a, x) + ts::incgamma::upper_fraction(a, x);
      worst = std::fmax(worst, std::fabs(s - 1));
    }
    std::printf("  |P + Q - 1| near x = a + 1, a = %g: max %.3g\n", a, worst);
    CHECK_LE(worst, 1e-14 * std::fmax(1.0, a));
  }
}

TEST(incgamma_chi_square_sanity) {
  // dof 210, statistic 263: p about 7.6e-3.
  const double pv = ts::incgamma::q(210 / 2.0, 263 / 2.0);
  std::printf("  chi2 263 at dof 210: p = %.6g\n", pv);
  CHECK_GT(pv, 1e-3);
  CHECK_LT(pv, 2e-2);
  // Large dof: p falls monotonically in the statistic, stays in [0, 1], and is near 1/2 at the mean.
  const double dof = 1e4;
  double prev = 1.0;
  for (double stat = 8000; stat <= 12000; stat += 10) {
    const double v = ts::incgamma::q(dof / 2, stat / 2);
    CHECK_GE(v, 0.0);
    CHECK_LE(v, prev);
    prev = v;
  }
  const double mid = ts::incgamma::q(dof / 2, dof / 2);
  CHECK_GT(mid, 0.49);
  CHECK_LT(mid, 0.51);
  CHECK_LT(ts::incgamma::q(dof / 2, 6000), 1e-20);
  CHECK_LT(ts::incgamma::p(dof / 2, 4000), 1e-20);
}

TEST(incgamma_edge_inputs) {
  CHECK(std::isnan(ts::incgamma::q(NAN, 1.0)));
  CHECK(std::isnan(ts::incgamma::q(1.0, NAN)));
  CHECK_EQ(ts::incgamma::q(3.0, 0.0), 1.0);
  CHECK_EQ(ts::incgamma::q(3.0, -2.0), 1.0);
  CHECK_EQ(ts::incgamma::q(3.0, INFINITY), 0.0);
  CHECK_EQ(ts::incgamma::q(INFINITY, 5.0), 1.0);
  CHECK_EQ(ts::incgamma::q(0.0, 0.0), 1.0);  // chi-square with 0 dof at statistic 0
  CHECK_EQ(ts::incgamma::q(0.0, 2.0), 0.0);
  CHECK_EQ(ts::incgamma::q(-1.0, 2.0), 0.0);
  CHECK_EQ(ts::incgamma::p(3.0, 0.0), 0.0);
  CHECK_EQ(ts::incgamma::q(1.0, 1e-300), 1.0);
  CHECK_EQ(ts::incgamma::q(2.0, 1e6), 0.0);  // underflows cleanly, no NaN
  for (double a : {1e-3, 0.5, 3.0, 1e3}) {
    for (double x : {1e-8, 0.5, 2.0, 1e2, 1e4}) {
      const double v = ts::incgamma::q(a, x);
      CHECK_GE(v, 0.0);
      CHECK_LE(v, 1.0);
      CHECK_NEAR(v + ts::incgamma::p(a, x), 1.0, 1e-14);
    }
  }
}
