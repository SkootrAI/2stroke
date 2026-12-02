// The decode kernel's arithmetic on the host, FP32 operation by operation: units of keys, online softmax a wave, merge of
// the waves, splits and their combine. It stands in for the device in the host checks of the test harness (records made
// without a device) and shows what FP32 alone costs. Not a reference: the tests compare it with the FP64 one.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "blocks/attn_decode.h"
#include "blocks/attn_decode_math.h"
#include "test_attn_ref.h"

namespace ts {
namespace attn_emu {

struct Soft {
  float m = -INFINITY, l = 0;
  std::vector<float> o;
};

// a += b (the merge of two waves).
inline void merge(Soft& a, const Soft& b) {
  const float mn = std::max(a.m, b.m);
  const float f1 = a.m == -INFINITY ? 0.0f : std::exp(a.m - mn), f2 = b.m == -INFINITY ? 0.0f : std::exp(b.m - mn);
  a.m = mn;
  a.l = a.l * f1 + b.l * f2;
  for (size_t j = 0; j < a.o.size(); ++j) a.o[j] = a.o[j] * f1 + b.o[j] * f2;
}

// Which dot product the emulation uses.
inline bool& compensate() {
  static bool c = true;
  return c;
}

inline void two_sum(float& hi, float& lo, float b) {
  const float t = hi + b;
  const float z = t - hi;
  lo += (hi - (t - z)) + (b - z);
  hi = t;
}

inline float score_compensated(const float* q, const float* k, int d, float scale) {
  float y[4], yl[4];
  const int segs = d / 64;
  for (int s = 0; s < segs; ++s) {
    float x[2] = {0, 0}, xl[2] = {0, 0};
    for (int i = 0; i < 64; i += 2) {
      const int e = (i / 2) & 1;
      two_sum(x[e], xl[e], q[s * 64 + i] * k[s * 64 + i]);
      two_sum(x[e], xl[e], q[s * 64 + i + 1] * k[s * 64 + i + 1]);
    }
    y[s] = x[0];
    yl[s] = xl[0] + xl[1];
    two_sum(y[s], yl[s], x[1]);
  }
  for (int n = segs; n > 1; n /= 2)
    for (int i = 0; i < n / 2; ++i) {
      float a = y[2 * i], al = yl[2 * i] + yl[2 * i + 1];
      two_sum(a, al, y[2 * i + 1]);
      y[i] = a;
      yl[i] = al;
    }
  return (y[0] + yl[0]) * scale;
}

// FP32 score of FP16 vectors: per 64 channels a chain of two-product sums, then the 64s by halves.
inline float score(const float* q, const float* k, int d, float scale) {
  if (compensate()) return score_compensated(q, k, d, scale);
  float seg[4] = {0, 0, 0, 0};
  const int segs = d / 64;
  for (int s = 0; s < segs; ++s)
    {
      float c[4] = {0, 0, 0, 0};
      for (int i = 0; i < 64; i += 2) {
        const float p = q[s * 64 + i] * k[s * 64 + i] + q[s * 64 + i + 1] * k[s * 64 + i + 1];
        c[(i / 2) & 3] = c[(i / 2) & 3] + p;
      }
      seg[s] = (c[0] + c[1]) + (c[2] + c[3]);
    }
  const float t = segs == 2 ? seg[0] + seg[1] : (seg[0] + seg[1]) + (seg[2] + seg[3]);
  return t * scale;
}

// One split [kb, ke) of one head. key(p), value(p): pointers to d FP32 values (FP16 numbers), null = block missing.
template <class Key, class Value>
Soft split(const float* q, int d, float scale, int R, int kb, int ke, Key key, Value value) {
  const int N = 2048 / d, units = (ke - kb + N - 1) / N;
  std::vector<Soft> wave(16);
  for (int w = 0; w < 16; ++w) {
    Soft& a = wave[static_cast<size_t>(w)];
    a.o.assign(static_cast<size_t>(d), 0.0f);
    const int parts = 256 / d;  // d = 128: the two half waves sum even and odd keys apart
    std::vector<std::vector<float>> o(static_cast<size_t>(parts), std::vector<float>(static_cast<size_t>(d), 0.0f));
    for (int u = w; u < units; u += 16) {
      float x[16], bm = -INFINITY;
      for (int i = 0; i < N; ++i) {
        const int p = kb + u * N + i;
        const float* k = p < ke ? key(p) : nullptr;
        x[i] = k ? score(q, k, d, scale) : -INFINITY;
        bm = std::fmax(bm, x[i]);
      }
      const float mn = std::fmax(a.m, bm);
      const float alpha = a.m == -INFINITY ? 0.0f : std::exp(a.m - mn);
      a.m = mn;
      for (auto& v : o)
        for (float& y : v) y *= alpha;
      a.l *= alpha;
      for (int i = 0; i < N; ++i) {
        const float pw = x[i] == -INFINITY ? 0.0f : std::exp(x[i] - mn);
        a.l += pw;
        const int p = kb + u * N + i;
        if (p >= ke) continue;
        const float* v = value(p);
        if (!v) continue;
        std::vector<float>& dst = o[static_cast<size_t>(i % parts)];
        for (int j = 0; j < d; ++j) dst[static_cast<size_t>(j)] = std::fma(pw, v[j], dst[static_cast<size_t>(j)]);
      }
    }
    for (const auto& v : o)
      for (int j = 0; j < d; ++j) a.o[static_cast<size_t>(j)] += v[static_cast<size_t>(j)];
  }
  const bool pairs = 16 * R * d > 8 * 6 * 256;
  if (pairs)
    for (size_t i = 0; i < 8; ++i) {
      merge(wave[2 * i], wave[2 * i + 1]);
      std::swap(wave[i], wave[2 * i]);
    }
  const size_t n = static_cast<size_t>(std::min(units, pairs ? 8 : 16));
  Soft r;
  r.o.assign(static_cast<size_t>(d), 0.0f);
  for (size_t i = 0; i < n; ++i) r.m = std::fmax(r.m, wave[i].m);
  for (size_t i = 0; i < n; ++i) {
    const float f = wave[i].m == -INFINITY ? 0.0f : std::exp(wave[i].m - r.m);
    for (int j = 0; j < d; ++j) r.o[static_cast<size_t>(j)] += wave[i].o[static_cast<size_t>(j)] * f;
    r.l += wave[i].l * f;
  }
  return r;
}

inline Soft combine(const std::vector<Soft>& parts, int d) {
  Soft r;
  r.o.assign(static_cast<size_t>(d), 0.0f);
  for (const Soft& p : parts) r.m = std::fmax(r.m, p.m);
  for (const Soft& p : parts) {
    const float f = p.m == -INFINITY ? 0.0f : std::exp(p.m - r.m);
    r.l += p.l * f;
    for (int j = 0; j < d; ++j) r.o[static_cast<size_t>(j)] += p.o[static_cast<size_t>(j)] * f;
  }
  return r;
}

}  // namespace attn_emu
}  // namespace ts
