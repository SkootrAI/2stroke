#include "misc_ref.h"

#include <cmath>
#include <cstring>

namespace ts {
namespace misc_ref {

float bf16_to_float(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

uint16_t float_to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x40u);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

float rms_scale(const float* x, int n) {
  double s = 0.0;
  for (int i = 0; i < n; ++i) s += static_cast<double>(x[i]) * x[i];
  const float ms = static_cast<float>(s / n);
  return 1.0f / std::sqrt(ms + 1e-6f);
}

void weighted_norm(const float* x, const float* w, float* out) {
  const float r = rms_scale(x);
  for (int c = 0; c < kD; ++c) out[c] = w[c] * (x[c] * r);
}

void depth_read(const float* q, int nq, const std::vector<const float*>& src, float* out) {
  const int ns = static_cast<int>(src.size());
  std::vector<float> nrm(static_cast<size_t>(ns) * kD);
  for (int j = 0; j < ns; ++j) {
    const float r = rms_scale(src[j]);
    for (int c = 0; c < kD; ++c) nrm[j * kD + c] = src[j][c] * r;
  }
  const float scale = static_cast<float>(1.0 / 48.0);
  for (int r = 0; r < nq; ++r) {
    std::vector<float> e(ns);
    float mx = -INFINITY;
    for (int j = 0; j < ns; ++j) {
      double d = 0.0;
      for (int c = 0; c < kD; ++c) d += static_cast<double>(q[r * kD + c]) * nrm[j * kD + c];
      e[j] = static_cast<float>(d) * scale;
      mx = std::fmax(mx, e[j]);
    }
    float sum = 0.0f;
    for (int j = 0; j < ns; ++j) {
      e[j] = std::exp(e[j] - mx);
      sum += e[j];
    }
    float* o = out + r * kD;
    for (int c = 0; c < kD; ++c) o[c] = 0.0f;
    for (int j = 0; j < ns; ++j) {
      const float a = e[j] / sum;
      for (int c = 0; c < kD; ++c) o[c] += a * nrm[j * kD + c];
    }
  }
}

void gate(const float* h, const float* m, const uint16_t* down, const uint16_t* fg, float* out) {
  std::vector<float> u(2 * kD);
  const float rh = rms_scale(h), rm = rms_scale(m);
  for (int c = 0; c < kD; ++c) {
    u[c] = bf(h[c] * rh);
    u[kD + c] = bf(m[c] * rm);
  }
  float z[64];
  for (int k = 0; k < 64; ++k) {
    double acc = 0.0;
    for (int c = 0; c < 2 * kD; ++c) acc += static_cast<double>(bf16_to_float(down[k * 2 * kD + c])) * u[c];
    z[k] = bf(static_cast<float>(acc));
  }
  for (int c = 0; c < kD; ++c) {
    double fz = 0.0, gz = 0.0;
    for (int k = 0; k < 64; ++k) {
      fz += static_cast<double>(bf16_to_float(fg[c * 128 + k])) * z[k];
      gz += static_cast<double>(bf16_to_float(fg[c * 128 + 64 + k])) * z[k];
    }
    const float f = std::tanh(static_cast<float>(fz));
    const float g = std::tanh(static_cast<float>(gz));
    out[c] = (1.0f - f) * h[c] + g * m[c];
  }
}

float sconv(const float* taps, float z0, float z1, float z2, float z3) {
  float y = taps[3] * z3;
  y += taps[2] * z2;
  y += taps[1] * z1;
  y += taps[0] * z0;
  return bf((y + z0) / static_cast<float>(2.2360679774997896));
}

float head_softcap(float acc_bf16) { return 30.0f * std::tanh(acc_bf16 / 30.0f); }

}  // namespace misc_ref
}  // namespace ts
