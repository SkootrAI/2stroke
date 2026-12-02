// The sampler's counter-based RNG: a Philox-style 4 x 32-bit bijection (10 rounds of two 32 x 32 ->
// 64-bit multiplies, Weyl-sequence round keys), written for 2stroke from the published construction.
// Integer only, so host and device produce identical bits; it compiles as plain C++ and as HIP.
//
// Noise for vocabulary id i of the token sampled at RNG step s of a request with seed S:
//   bits = philox(counter = (i, 0, lo32(s), hi32(s)), key = (lo32(S), hi32(S)))[0]
//   u    = ((bits >> 9) + 0.5) * 2^-23            in (0, 1), exact in fp32
//   g    = -log(-log(u))                          standard Gumbel
// The sampler draws argmax_i (l_i + g_i) over the kept candidates (the Gumbel-max form of sampling
// from softmax(l)), so the draw needs no prefix sum and no sort.
#pragma once

#include <cstdint>

#if defined(__HIP__) || defined(__CUDACC__)
#define TS_PHILOX_FN __host__ __device__ inline
#else
#define TS_PHILOX_FN inline
#endif

namespace ts {
namespace kernels {
namespace sampling {

struct Philox4 {
  uint32_t v[4];
};

TS_PHILOX_FN Philox4 philox4x32(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint32_t k0, uint32_t k1) {
  constexpr uint32_t kM0 = 0xD2511F53u, kM1 = 0xCD9E8D57u;  // round multipliers
  constexpr uint32_t kW0 = 0x9E3779B9u, kW1 = 0xBB67AE85u;  // key increments (golden ratio, sqrt(3) - 1)
  for (int r = 0; r < 10; ++r) {
    const uint64_t p0 = static_cast<uint64_t>(kM0) * c0;
    const uint64_t p1 = static_cast<uint64_t>(kM1) * c2;
    const uint32_t n0 = static_cast<uint32_t>(p1 >> 32) ^ c1 ^ k0;
    const uint32_t n1 = static_cast<uint32_t>(p1);
    const uint32_t n2 = static_cast<uint32_t>(p0 >> 32) ^ c3 ^ k1;
    const uint32_t n3 = static_cast<uint32_t>(p0);
    c0 = n0;
    c1 = n1;
    c2 = n2;
    c3 = n3;
    k0 += kW0;
    k1 += kW1;
  }
  return Philox4{{c0, c1, c2, c3}};
}

TS_PHILOX_FN uint32_t noise_bits(uint64_t seed, uint64_t step, uint32_t id) {
  return philox4x32(id, 0u, static_cast<uint32_t>(step), static_cast<uint32_t>(step >> 32), static_cast<uint32_t>(seed),
                    static_cast<uint32_t>(seed >> 32))
      .v[0];
}

// u in (0, 1): (bits >> 9) + 0.5 has at most 24 significant bits, so it is exact in fp32.
TS_PHILOX_FN float noise_uniform(uint32_t bits) {
  return (static_cast<float>(bits >> 9) + 0.5f) * (1.0f / 8388608.0f);
}

}  // namespace sampling
}  // namespace kernels
}  // namespace ts
