// Host preprocessing and the vision tower's bit-specified tables (preprocess.h). Built with
// -ffp-contract=off: every product and sum below is rounded on its own, as the model definition requires.
#include "vision/preprocess.h"

#include <cmath>
#include <cstring>

#include "vision/bf16.h"

namespace ts {
namespace vision {

Grid image_grid(uint32_t width, uint32_t height) {
  Grid g;
  g.rows = static_cast<int>((static_cast<uint64_t>(height) + kCell - 1) / kCell);
  g.cols = static_cast<int>((static_cast<uint64_t>(width) + kCell - 1) / kCell);
  return g;
}

float normalize_pixel(int v) {
  volatile float a = static_cast<float>(v) - 127.5f;  // exact
  return a / 127.5f;
}

const uint16_t* normalized_bf16_table() {
  static const struct Table {
    uint16_t v[257];
    Table() {
      for (int i = 0; i < 257; ++i) v[i] = f32_to_bf16(normalize_pixel(i - 1));
    }
  } t;
  return t.v;
}

std::vector<float> pixel_values(const Image& im) {
  const Grid g = image_grid(im.width, im.height);
  std::vector<float> out(static_cast<size_t>(g.tokens()) * kCell * kCell * 3);
  const float pad = normalize_pixel(-1);
  float lut[256];
  for (int v = 0; v < 256; ++v) lut[v] = normalize_pixel(v);
  size_t i = 0;
  for (int r = 0; r < g.rows; ++r)
    for (int c = 0; c < g.cols; ++c)
      for (int y = 0; y < kCell; ++y)
        for (int x = 0; x < kCell; ++x) {
          const uint32_t py = static_cast<uint32_t>(r * kCell + y), px = static_cast<uint32_t>(c * kCell + x);
          const bool in = py < im.height && px < im.width;
          const uint8_t* p = in ? &im.rgb[3 * (static_cast<size_t>(py) * im.width + px)] : nullptr;
          for (int ch = 0; ch < 3; ++ch) out[i++] = in ? lut[p[ch]] : pad;
        }
  return out;
}

std::vector<AxisTaps> position_axis(int n) {
  std::vector<AxisTaps> t(static_cast<size_t>(n));
  const float side = static_cast<float>(kPosGrid);
  for (int o = 0; o < n; ++o) {
    volatile float a = static_cast<float>(o) + 0.5f;
    volatile float b = a * side;
    volatile float q = b / static_cast<float>(n);
    const float s = q - 0.5f;
    const float f = std::floor(s);
    const int fi = static_cast<int>(f);
    auto clampi = [](int v) { return v < 0 ? 0 : (v > kPosGrid - 1 ? kPosGrid - 1 : v); };
    t[o].t0 = clampi(fi);
    t[o].t1 = clampi(fi + 1);
    const float d = s - f;  // exact
    const float w0 = 1.0f - std::fabs(d);
    const float w1 = 1.0f - std::fabs(d - 1.0f);
    t[o].w0 = w0 > 0.0f ? w0 : 0.0f;
    t[o].w1 = w1 > 0.0f ? w1 : 0.0f;
  }
  return t;
}

void position_terms(const AxisTaps& ry, const AxisTaps& cx, int rows[4], float weights[4]) {
  rows[0] = ry.t0 * kPosGrid + cx.t0;
  rows[1] = ry.t0 * kPosGrid + cx.t1;
  rows[2] = ry.t1 * kPosGrid + cx.t0;
  rows[3] = ry.t1 * kPosGrid + cx.t1;
  volatile float w;
  w = ry.w0 * cx.w0;
  weights[0] = w;
  w = ry.w0 * cx.w1;
  weights[1] = w;
  w = ry.w1 * cx.w0;
  weights[2] = w;
  w = ry.w1 * cx.w1;
  weights[3] = w;
}

const float kRopeFreq[16] = {1.0f,
                             0.5623413324356079f,
                             0.3162277638912201f,
                             0.17782793939113617f,
                             0.10000000149011612f,
                             0.05623412877321243f,
                             0.03162277862429619f,
                             0.017782794311642647f,
                             0.009999999776482582f,
                             0.005623413249850273f,
                             0.003162277862429619f,
                             0.0017782794311642647f,
                             0.0010000000474974513f,
                             0.000562341301701963f,
                             0.0003162277862429619f,
                             0.00017782794020604342f};

void rope_tables(int max_pos, std::vector<float>* cos_t, std::vector<float>* sin_t) {
  cos_t->assign(static_cast<size_t>(max_pos + 1) * 16, 0.0f);
  sin_t->assign(static_cast<size_t>(max_pos + 1) * 16, 0.0f);
  for (int p = 0; p <= max_pos; ++p)
    for (int k = 0; k < 16; ++k) {
      volatile float a = static_cast<float>(p) * kRopeFreq[k];
      const double ad = static_cast<double>(a);
      (*cos_t)[static_cast<size_t>(p) * 16 + k] = static_cast<float>(std::cos(ad));
      (*sin_t)[static_cast<size_t>(p) * 16 + k] = static_cast<float>(std::sin(ad));
    }
}

float gelu_f32(float x) {
  volatile float u = x * 0.70710678118654752440f;
  const float e = std::erf(static_cast<float>(u));
  volatile float h = 0.5f * x;
  volatile float one_e = 1.0f + e;
  return h * one_e;
}

}  // namespace vision
}  // namespace ts
