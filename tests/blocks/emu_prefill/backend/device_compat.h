// What the prefill kernels use beyond tests/blocks/emu_attn: this directory goes before emu_attn and emu in the include path.
#pragma once

#include_next "backend/device_compat.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "gfx11_f16.h"

inline uint32_t ts_block_z() { return ts::emu::g.block.z; }

// FP16 WMMA. The hardware does not say in which order it adds the 16 products of a step, so TWOSTROKE_EMU_ORDER picks one of
// eight (0 in order ... 7 accumulator in the middle): a result that depends on it shows. 8 is the step of gfx11 as it is (gfx11_f16.h),
// for the gfx11 form.
inline int ts_emu_order() {
  static const int o = [] {
    const char* e = std::getenv("TWOSTROKE_EMU_ORDER");
    return e ? std::atoi(e) % 9 : 0;
  }();
  return o;
}
inline float ts_emu_step(float acc, const float* p, int order) {
  float v[16];
  std::memcpy(v, p, sizeof v);
  if (order == 2 || order == 6) {  // tree; tree with the accumulator last
    for (int n = 8; n > 0; n /= 2)
      for (int e = 0; e < n; ++e) v[e] = v[e] + v[e + n];
    return v[0] + acc;
  }
  if (order == 5)
    for (int i = 1; i < 16; ++i)
      for (int j = i; j > 0 && std::fabs(v[j]) > std::fabs(v[j - 1]); --j) {
        const float t = v[j];
        v[j] = v[j - 1];
        v[j - 1] = t;
      }
  float s = order == 7 ? 0.0f : acc;
  for (int e = 0; e < 16; ++e) {
    if (order == 7 && e == 8) s = s + acc;
    s = s + v[order == 1 ? 15 - e : order == 3 ? (e < 8 ? 2 * e + 1 : 2 * e - 16) : order == 4 ? (e * 7 + 3) & 15 : e];
  }
  return s;
}
template <class Op, class F8>
F8 ts_emu_wmma16(Op a, Op b, F8 c) {
  struct Pair {
    Op a, b;
  } mine = {a, b};
  const unsigned lane = ts_lane();
  const Pair* all = static_cast<const Pair*>(ts::emu::exchange(&mine, sizeof mine));
  constexpr int kVals = static_cast<int>(sizeof(Op) / 2);
  const auto at = [&](bool is_a, int idx, int k) {
    const Pair& p = all[kVals == 8 ? idx + 16 * (k / 8) : idx];
    return static_cast<float>((is_a ? p.a : p.b)[kVals == 8 ? k % 8 : k]);
  };
  if (kVals == 16 && lane >= 16) {  // the form's rule: lanes 16..31 hold what lanes 0..15 hold
    for (int k = 0; k < 16; ++k)
      for (bool is_a : {true, false}) {
        const float x = static_cast<float>((is_a ? all[lane].a : all[lane].b)[k]), y = static_cast<float>((is_a ? all[lane - 16].a : all[lane - 16].b)[k]);
        if (!(x == y || (x != x && y != y))) {
          std::fprintf(stderr, "emu: a gfx11 operand differs between a lane and its partner\n");
          std::abort();
        }
      }
  }
  for (int e = 0; e < 8; ++e) {
    const int row = kVals == 8 ? 8 * static_cast<int>(lane >> 4) + e : 2 * e + static_cast<int>(lane >> 4);
    float p[16];
    if (kVals == 16 && ts_emu_order() == 8) {
      float x[16], y[16];
      for (int k = 0; k < 16; ++k) x[k] = at(true, row, k), y[k] = at(false, static_cast<int>(lane & 15), k);
      c[e] = ts::blocks_test::gfx11_f16_step(c[e], x, y);
      continue;
    }
    for (int k = 0; k < 16; ++k) p[k] = at(true, row, k) * at(false, static_cast<int>(lane & 15), k);
    c[e] = ts_emu_step(c[e], p, ts_emu_order());
  }
  return c;
}
#define __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c) ts_emu_wmma16(a, b, c)
#define __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c) ts_emu_wmma16(a, b, c)
