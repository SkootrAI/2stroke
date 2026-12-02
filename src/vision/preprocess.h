// Image preprocessing and the bit-specified small tables of the vision tower, on the host. The device kernels take
// these tables as inputs, so the float32 rounding rules of the model definition are applied here once, in plain
// C++ built with -ffp-contract=off (no fused multiply-adds).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "vision/image.h"

namespace ts {
namespace vision {

// Model constants.
constexpr int kPatch = 20;          // native patch side (px)
constexpr int kMerge = 2;           // adapter merge size
constexpr int kCell = 40;           // one LM token = a 40x40 cell
constexpr int kPatchDim = 1200;     // 3 * 20 * 20
constexpr int kVisHidden = 1024;    // D_v
constexpr int kVisLayers = 23;
constexpr int kVisHeads = 16;
constexpr int kVisHeadDim = 64;
constexpr int kVisMlp = 4096;
constexpr int kPosGrid = 32;        // 32 x 32 learned position table
constexpr int kProjIn = 4096;       // 4 * 1024 (merged patches) and the projector inner size
constexpr int kTextHidden = 2304;   // D_t
constexpr float kLnEps = 1e-5f;
constexpr int kImageTokenId = 200054;

// LM-token grid of an image: R = ceil(H / 40) rows, C = ceil(W / 40) columns.
struct Grid {
  int rows = 0;  // R
  int cols = 0;  // C
  int tokens() const { return rows * cols; }              // LM image tokens = R * C
  int patches() const { return 4 * rows * cols; }         // 20-px patches
  int seq() const { return 1 + 4 * rows * cols; }         // vision sequence with the CLS token
  int patch_rows() const { return kMerge * rows; }        // Hp
  int patch_cols() const { return kMerge * cols; }        // Wp
};
Grid image_grid(uint32_t width, uint32_t height);

// The normalized value of a pixel value v in 0..255, or of the pad value v = -1, in float32:
// (v - 127.5f) / 127.5f (one subtraction, one correctly rounded division).
float normalize_pixel(int v);
// bf16 bits of normalize_pixel(v - 1) for v = 0..256 (index 0 = the pad value).
const uint16_t* normalized_bf16_table();

// pixel_values of one image: float32 [R*C][40][40][3], cells in raster order,
// each (y, x, c), padded bottom / right with the pad value. Host reference for the device path.
std::vector<float> pixel_values(const Image& image);

// Sequence position n (0-based after CLS) -> patch-grid coordinate.
inline void patch_coord(int n, int cols, int* py, int* px) {
  const int cell = n / 4, sub = n % 4;
  *py = 2 * (cell / cols) + sub / 2;
  *px = 2 * (cell % cols) + sub % 2;
}

// One axis of the position-embedding resample: taps t0, t1 and weights w0, w1.
struct AxisTaps {
  int32_t t0 = 0, t1 = 0;
  float w0 = 0.0f, w1 = 0.0f;
};
std::vector<AxisTaps> position_axis(int n);

// The four (row, weight) terms of patch (py, px), in the model's fixed order.
void position_terms(const AxisTaps& ry, const AxisTaps& cx, int rows[4], float weights[4]);

// RoPE frequencies f[k], k = 0..15 (exact float32 values).
extern const float kRopeFreq[16];
// cos and sin of float32(p) * f[k] for p = 0..max_pos, k = 0..15: [max_pos + 1][16] each.
// Computed in double from the float32 angle and rounded once to float32.
void rope_tables(int max_pos, std::vector<float>* cos_t, std::vector<float>* sin_t);

// Exact GELU in float32: 0.5 * x * (1 + erf(x / sqrt(2))).
float gelu_f32(float x);

}  // namespace vision
}  // namespace ts
