// CPU references for the misc kernels, written from the math and model/layout.h (layouts).
// Plain fp32 with the model's rounding points; sums of squares accumulate in double (like src/ref), so
// GPU results differ by fp32 summation order only.
#pragma once

#include <cstdint>
#include <vector>

namespace ts {
namespace misc_ref {

constexpr int kD = 2304;

float bf16_to_float(uint16_t b);
uint16_t float_to_bf16(float f);
inline float bf(float f) { return bf16_to_float(float_to_bf16(f)); }

// 1 / sqrt(mean(x^2) + 1e-6).
float rms_scale(const float* x, int n = kD);
// out = w * (x * rms_scale(x)) (fp32, not rounded).
void weighted_norm(const float* x, const float* w, float* out);
// DepthRead: nq query rows [nq][kD] over the sources (raw values) -> out [nq][kD].
void depth_read(const float* q, int nq, const std::vector<const float*>& src, float* out);
// Gate(h, m) with down bf16 [64][4608] and fg bf16 [2304][128] (forget 0..63, gain 64..127).
void gate(const float* h, const float* m, const uint16_t* down, const uint16_t* fg, float* out);
// Static branch conv of one channel: taps in lag order, z0 = current, z1..z3 older; bf16-rounded.
float sconv(const float* taps, float z0, float z1, float z2, float z3);
// LM head row value after the softcap: 30 tanh(bf16(acc) / 30).
float head_softcap(float acc_bf16);

}  // namespace misc_ref
}  // namespace ts
