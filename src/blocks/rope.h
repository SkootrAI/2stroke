// Rotary positions: the angle of pair i at position p is p * theta_i, theta_i = base^(-2 i / rot_dim).
//
// Angles are fixed point: theta_i / (2 pi) is kept as a 64-bit fraction of a turn, so p times it wraps
// by whole turns exactly and the position adds no error of its own (at most 2^-46 turns at p = 2^18). The fraction is
// then reduced to an eighth of a turn and (cos, sin) come from FP32 polynomials, about one ulp. No table of positions:
// 8 bytes a pair, any position up to 2^31. Host and device run the same operations and get the same bits.
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

#if defined(__HIP__) || defined(__HIPCC__) || defined(__CUDACC__)
#define TS_BLK_HD __host__ __device__ inline
#else
#define TS_BLK_HD inline
#endif

namespace ts {
namespace blocks {

// Which two channels of a head's first rot_dim channels are a pair.
enum class RopePairs {
  kHalf = 0,      // (i, i + rot_dim / 2)
  kAdjacent = 1,  // (2 i, 2 i + 1): declared; no model on the list uses it, so the attention blocks refuse it
};

struct RopeCs {
  float c, s;
};

// (cos, sin) of a fraction of a turn. The reduction is in integers; |x| <= pi / 4.
TS_BLK_HD RopeCs rope_cs_turns(uint64_t turns) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const uint64_t t = turns + (uint64_t{1} << 61);
  const uint32_t quadrant = static_cast<uint32_t>(t >> 62);
  const int32_t r = static_cast<int32_t>(static_cast<int64_t>((t & ((uint64_t{1} << 62) - 1)) - (uint64_t{1} << 61)) >> 30);
  const float x = static_cast<float>(r) * 3.657295198e-10f;  // pi / 2 * 2^-32
  const float z = x * x;
  float sp = fmaf(z, 2.7557319e-6f, -1.9841270e-4f);  // Taylor terms up to x^9 and x^10: below 2e-9 on the interval
  sp = fmaf(z, sp, 8.3333333e-3f);
  sp = fmaf(z, sp, -1.6666667e-1f);
  sp = fmaf(x * z, sp, x);
  float cp = fmaf(z, -2.7557319e-7f, 2.4801587e-5f);
  cp = fmaf(z, cp, -1.3888889e-3f);
  cp = fmaf(z, cp, 4.1666667e-2f);
  cp = fmaf(z, cp, -0.5f);
  cp = fmaf(z, cp, 1.0f);
  const bool swap = (quadrant & 1u) != 0;
  const float c = swap ? sp : cp, s = swap ? cp : sp;
  RopeCs out;
  out.c = (quadrant == 1u || quadrant == 2u) ? -c : c;
  out.s = quadrant >= 2u ? -s : s;
  return out;
}

TS_BLK_HD RopeCs rope_cs(uint64_t turns_per_position, int32_t pos) {
  return rope_cs_turns(turns_per_position * static_cast<uint64_t>(static_cast<int64_t>(pos)));
}

// The channel of a pair's other half, and the rotated value of channel ci given its own and its partner's value.
TS_BLK_HD int rope_partner(int ci, int half) { return ci < half ? ci + half : ci - half; }
TS_BLK_HD float rope_rotate(RopeCs a, bool upper, float own, float partner) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  // (u, w) -> (u c - w s, u s + w c); u is the lower channel.
  return upper ? fmaf(partner, a.s, own * a.c) : fmaf(own, a.c, -(partner * a.s));
}

// theta_i / (2 pi) as 64-bit fractions of a turn, [rot_dim / 2]. Computed once on the host in FP64.
inline std::vector<uint64_t> rope_turns(double base, int rot_dim) {
  std::vector<uint64_t> out(static_cast<size_t>(rot_dim / 2));
  const double two_pi = 6.283185307179586476925286766559;
  for (size_t i = 0; i < out.size(); ++i) {
    const double theta = std::pow(base, -2.0 * static_cast<double>(i) / static_cast<double>(rot_dim));
    out[i] = static_cast<uint64_t>(std::llround(std::ldexp(theta / two_pi, 63))) << 1;
  }
  return out;
}

}  // namespace blocks
}  // namespace ts
