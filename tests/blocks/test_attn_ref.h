// CPU reference of the decode attention, FP64, one value at a time. It reads the
// KV as the blocks store it, and it can also keep everything exact.
#pragma once

#include <cstdint>
#include <cstring>
#include <vector>

namespace ts {
namespace attn_ref {

struct Spec {
  int heads = 0, kv_heads = 0, d = 0;
  const uint16_t* q_gain = nullptr;  // BF16 [d], null: no norm
  const uint16_t* k_gain = nullptr;
  double eps = 1e-6, base = 1e6;
  double scale = 0;  // 0: 1 / sqrt(d)
  int group() const { return heads / kv_heads; }
  double score_scale() const;
};

double bf16_value(uint16_t b);
double f16_value(uint16_t h);
uint16_t to_f16(double x);   // round to nearest even, overflow to infinity
uint16_t to_bf16(double x);  // likewise
// The BF16 step at |x|.
double bf16_ulp(double x);

// One token's q [Hq d], k [Hkv d], v [Hkv d] from its projections, normalized and rotated (v: as it is).
struct Token {
  std::vector<double> q, k, v;  // exact (FP64)
  std::vector<float> fq, fk;    // the kernel's FP32 recipe
};
Token new_token(const Spec& s, const std::vector<double>& q, const std::vector<double>& k, const std::vector<double>& v,
                int64_t pos);

// Head c's output over n positions. key(p, j), value(p, j): position p, channel j of KV head floor(c / group).
// q: d values. acc/sum/max of the softmax may be read by the caller.
template <class Key, class Value>
void attend(const Spec& s, const double* q, int64_t n, Key key, Value value, double* out) {
  std::vector<double> score(static_cast<size_t>(n));
  double mx = -1e300;
  for (int64_t p = 0; p < n; ++p) {
    double a = 0;
    for (int j = 0; j < s.d; ++j) a += q[j] * key(p, j);
    a *= s.score_scale();
    score[static_cast<size_t>(p)] = a;
    if (a > mx) mx = a;
  }
  double sum = 0;
  for (int j = 0; j < s.d; ++j) out[j] = 0;
  for (int64_t p = 0; p < n; ++p) {
    const double w = __builtin_exp(score[static_cast<size_t>(p)] - mx);
    sum += w;
    for (int j = 0; j < s.d; ++j) out[j] += w * value(p, j);
  }
  for (int j = 0; j < s.d; ++j) out[j] /= sum;
}

// The largest |FP32 recipe - exact| of a normalized, rotated value, relative to the length of its rotated pair, first
// order (blocks/attn_decode_math.h; u = 2^-24): the sum of squares has 1 + 5 + d / 32 roundings, plus eps: half of them
// after the root, then root, reciprocal and two products: A = (7 + d / 32) / 2 + 4. The rotation adds a product, a fused
// sum (2 u) and the (cos, sin) error (1e-7 = 1.7 u, test_attn_host) times at most sqrt(2).
double recipe_bound(int d);
// Some value within the bound of the exact x rounds to the FP16 code `got`.
bool codes_agree(uint16_t got, double x, double pair, int d);

// Test data: a repeatable value for (seed, a, b), about normal with the given deviation.
double noise(uint64_t seed, uint64_t a, uint64_t b);

}  // namespace attn_ref
}  // namespace ts
