#include "test_attn_ref.h"

#include <algorithm>
#include <cmath>

#include "blocks/attn_decode_math.h"

namespace ts {
namespace attn_ref {

double Spec::score_scale() const { return scale > 0 ? scale : 1.0 / std::sqrt(static_cast<double>(d)); }

double bf16_value(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return static_cast<double>(f);
}

double f16_value(uint16_t h) {
  const int e = (h >> 10) & 31, m = h & 1023;
  double v;
  if (e == 31) v = m ? std::nan("") : INFINITY;
  else if (e == 0) v = std::ldexp(m, -24);
  else v = std::ldexp(1024 + m, e - 25);
  return (h & 0x8000) ? -v : v;
}

namespace {
// Rounds |x| to a format with `mant` stored mantissa bits and the exponent range [emin, emax] (of the leading bit).
double round_to(double x, int mant, int emin, int emax) {
  if (!(std::fabs(x) > 0) || !std::isfinite(x)) return x;
  int e = std::ilogb(x);
  if (e < emin) e = emin;
  const double step = std::ldexp(1.0, e - mant);
  const double r = std::nearbyint(x / step) * step;
  return std::fabs(r) >= std::ldexp(1.0, emax + 1) ? std::copysign(INFINITY, x) : r;
}
}  // namespace

uint16_t to_f16(double x) {
  const uint16_t sign = std::signbit(x) ? 0x8000 : 0;
  if (std::isnan(x)) return 0x7e00;
  const double r = std::fabs(round_to(x, 10, -14, 15));
  if (std::isinf(r)) return sign | 0x7c00;
  if (r == 0) return sign;
  if (r < std::ldexp(1.0, -14)) return static_cast<uint16_t>(sign | static_cast<int>(std::ldexp(r, 24)));
  const int e = std::ilogb(r);
  return static_cast<uint16_t>(sign | ((e + 15) << 10) | (static_cast<int>(std::ldexp(r, 10 - e)) - 1024));
}

uint16_t to_bf16(double x) {
  const float f = static_cast<float>(round_to(x, 7, -126, 127));
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return static_cast<uint16_t>(u >> 16);
}

double bf16_ulp(double x) {
  if (!(std::fabs(x) > 1e-36)) return 0;
  return std::ldexp(1.0, std::ilogb(x) - 7);
}

Token new_token(const Spec& s, const std::vector<double>& q, const std::vector<double>& k, const std::vector<double>& v,
                int64_t pos) {
  Token t;
  t.q = q;
  t.k = k;
  t.v = v;
  const std::vector<uint64_t> turns = blocks::rope_turns(s.base, s.d);
  auto recipe = [&](const std::vector<double>& x, const uint16_t* gain, std::vector<float>& out) {
    const std::vector<float> in(x.begin(), x.end());
    out.resize(in.size());
    for (size_t h = 0; h < in.size(); h += static_cast<size_t>(s.d))
      blocks::attn_norm_rotate(&in[h], gain, s.d, static_cast<float>(s.eps), turns.data(), static_cast<int32_t>(pos), &out[h]);
  };
  if (s.d % 32 == 0) {
    recipe(q, s.q_gain, t.fq);
    recipe(k, s.k_gain, t.fk);
  }
  auto one = [&](double* x, const uint16_t* gain) {
    if (gain) {
      double ss = 0;
      for (int j = 0; j < s.d; ++j) ss += x[j] * x[j];
      const double r = std::sqrt(ss / s.d + s.eps);
      for (int j = 0; j < s.d; ++j) x[j] = bf16_value(gain[j]) * x[j] / r;
    }
    const int half = s.d / 2;
    for (int i = 0; i < half; ++i) {
      const double a = static_cast<double>(pos) * std::pow(s.base, -2.0 * i / s.d);
      const double lo = x[i], hi = x[i + half];
      x[i] = lo * std::cos(a) - hi * std::sin(a);
      x[i + half] = lo * std::sin(a) + hi * std::cos(a);
    }
  };
  for (int c = 0; c < s.heads; ++c) one(&t.q[static_cast<size_t>(c * s.d)], s.q_gain);
  for (int g = 0; g < s.kv_heads; ++g) one(&t.k[static_cast<size_t>(g * s.d)], s.k_gain);
  return t;
}

double recipe_bound(int d) {
  const double u = std::ldexp(1.0, -24);
  return ((7.0 + d / 32.0) / 2 + 4 + 2) * u + std::sqrt(2.0) * 1e-7;
}

bool codes_agree(uint16_t got, double x, double pair, int d) {
  const double b = recipe_bound(d) * pair, g = f16_value(got);
  return g >= f16_value(to_f16(x - b)) && g <= f16_value(to_f16(x + b));  // rounding keeps the order
}

double noise(uint64_t seed, uint64_t a, uint64_t b) {
  auto mix = [](uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  };
  const uint64_t h = mix(mix(seed * 0x9e3779b97f4a7c15ull + a + 1) + b * 0x632be59bd9b4e019ull);
  double s = 0;  // four uniforms: close enough to a normal
  for (int i = 0; i < 4; ++i) s += static_cast<double>((h >> (16 * i)) & 0xffff) / 65536.0 - 0.5;
  return s * 1.7320508;
}

}  // namespace attn_ref
}  // namespace ts
