// What the prefill scores assume of one FP16 WMMA step (16 products a result, FP32 sums), asked of a device.
// A case is a 16 x 16 pair of operands in one of 16 orders of the inner values: a sum that is exact for every order has the
// same bits for all of them, whatever order the hardware takes.
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

#include "backend/backend.h"
#include "blocks/attn_prefill.h"
#include "test_attn_ref.h"
#include "test_wmma_probe_args.h"

namespace ts {
namespace wmma_probe {

using namespace blocks;

// kHiHi: q.hi k.hi: must be exact.  kHiLo, kLoK: the two parts of the small sum: rounded, within a bound.
// kOne: one product a result, the rest zero: exact (22 bits).  kAccum: kHiHi with an accumulator of the same grid: exact.
// kPlain: the numbers unsplit; the accuracy is reported, nothing more.
// kEight: the hi parts of the split of gfx11: exact on gfx12, and on gfx11 after the rounding to an integer.
enum Product { kHiHi, kHiLo, kLoK, kOne, kAccum, kPlain, kEight, kProducts };
inline const char* product_name(int p) {
  const char* n[] = {"hi x hi", "hi x lo", "lo x k", "one product", "hi x hi + accumulator", "unsplit", "hi x hi, 8 bits"};
  return n[p];
}
// The data: the size of the numbers (subnormal: FP16 subnormals only, zero or not).
enum Range { kUnit, kOutliers, kSmall, kSubnormalQ, kSubnormalK, kSubnormalBoth, kLarge, kMixed, kRanges };
inline const char* range_name(int r) {
  const char* n[] = {"unit", "outliers x64", "2^-12", "q subnormal", "k subnormal", "both subnormal", "near 65504", "every exponent"};
  return n[r];
}
constexpr int kOrders = 16, kTiles = 8;
constexpr int kCases = kProducts * kRanges * kTiles * kOrders;

inline uint16_t f16_code(float x) { return attn_ref::to_f16(static_cast<double>(x)); }
inline float f16_val(uint16_t h) { return static_cast<float>(attn_ref::f16_value(h)); }

struct Case {
  // [16][16]: a[row][inner], b[column][inner], as the FP16 codes the device multiplies; c[row][column]: the accumulator
  uint16_t a[256], b[256];
  float c[256];
};
static_assert(sizeof(Case) == kCaseBytes, "the kernel reads it");

inline float number(int range, bool is_q, uint64_t seed, int i) {
  const double n = attn_ref::noise(seed, is_q ? 1 : 2, static_cast<uint64_t>(i));
  const bool sub = range == kSubnormalBoth || (range == kSubnormalQ && is_q) || (range == kSubnormalK && !is_q);
  if (sub) return f16_val(static_cast<uint16_t>(static_cast<unsigned>(std::fabs(n) * 400.0) % 1024u | (n < 0 ? 0x8000u : 0u)));
  double x = n;
  if (range == kOutliers && i % 5 == 0) x *= 64.0;
  if (range == kSmall) x *= std::ldexp(1.0, -12);
  if (range == kLarge) x = n < 0 ? -65504.0 + 2000.0 * n * n / 16.0 : 65504.0 - 2000.0 * n * n / 16.0;
  if (range == kMixed) x = std::ldexp(n, (i * 7 + static_cast<int>(seed % 13)) % 30 - 18);
  return f16_val(f16_code(static_cast<float>(x)));
}

inline Case make_case(int index) {
  const int order = index % kOrders, tile = index / kOrders % kTiles, range = index / (kOrders * kTiles) % kRanges;
  const int product = index / (kOrders * kTiles * kRanges);
  const uint64_t seed = 1000u + static_cast<uint64_t>(tile) + 16u * static_cast<uint64_t>(range);
  Case out{};
  float q[16][16], k[16][16], qg[16], kg[16];
  for (int r = 0; r < 16; ++r) {
    float mq = 0, mk = 0;
    for (int i = 0; i < 16; ++i) {
      q[r][i] = number(range, true, seed, r * 16 + i);
      k[r][i] = number(range, false, seed, r * 16 + i);
      mq = std::fmax(mq, std::fabs(q[r][i]));
      mk = std::fmax(mk, std::fabs(k[r][i]));
    }
    const SplitGrid sq = product == kEight ? split_grid8(mq) : split_grid(mq), sk = product == kEight ? split_grid8(mk) : split_grid(mk);
    qg[r] = sq.g;
    kg[r] = sk.g;
    for (int i = 0; i < 16; ++i) {
      const SplitElem eq = product == kEight ? split_q8(q[r][i], sq) : split_elem(q[r][i], sq);
      const SplitElem ek = product == kEight ? split_k8(k[r][i], sk) : split_elem(k[r][i], sk);
      float x = eq.hi, y = ek.hi;
      if (product == kHiLo) y = ek.lo;
      if (product == kLoK) x = eq.lo, y = k[r][i];
      if (product == kPlain || product == kOne) x = q[r][i], y = k[r][i];
      if (product == kOne && i != r) x = 0.0f;
      // order 0: as it is; 1: backward; then rotations and strides
      const int at = order == 0 ? i : order == 1 ? 15 - i : order < 9 ? (i * (2 * order - 1)) & 15 : (i + order * 3) & 15;
      out.a[r * 16 + at] = f16_code(x);
      out.b[r * 16 + at] = f16_code(y);
    }
  }
  if (product == kAccum)  // a multiple of the grid, so small that the sum stays exact
    for (int r = 0; r < 16; ++r)
      for (int c = 0; c < 16; ++c)
        out.c[r * 16 + c] = qg[r] * kg[c] * static_cast<float>(static_cast<int>(attn_ref::noise(seed, 3, static_cast<uint64_t>(r * 16 + c)) * 1000.0));
  return out;
}

}  // namespace wmma_probe
}  // namespace ts
