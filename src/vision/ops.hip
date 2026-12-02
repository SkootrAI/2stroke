// Element-wise and row kernels of the vision encoder (vision_kernels.h). Built with -ffp-contract=off:
// the model's separate float32 roundings (position sum, RoPE, LayerNorm affine) must not become FMAs.
#include "backend/device_compat.h"
#include "vision/bf16.h"
#include "vision/vision_kernels.h"

namespace ts {
namespace vision {
namespace kern {
namespace {

constexpr int kD = 1024;

TS_DEVICE void patch_of(int n, int cols, int* py, int* px) {
  const int cell = n >> 2, sub = n & 3;
  *py = 2 * (cell / cols) + (sub >> 1);
  *px = 2 * (cell % cols) + (sub & 1);
}

// One thread per output element of [P][ldo].
TS_GLOBAL void build_patches_kernel(const uint8_t* rgb, int W, int H, int cols, int P, const uint16_t* table,
                                    uint16_t* out, int ldo) {
  const uint64_t total = static_cast<uint64_t>(P) * ldo;
  for (uint64_t i = ts_global_x(); i < total; i += ts_grid_stride_x()) {
    const int n = static_cast<int>(i / ldo), k = static_cast<int>(i % ldo);
    uint16_t v = 0;
    if (k < 1200) {
      const int yl = k / 60, rem = k % 60, xl = rem / 3, c = rem % 3;
      int py, px;
      patch_of(n, cols, &py, &px);
      const int gy = py * 20 + yl, gx = px * 20 + xl;
      v = (gy < H && gx < W) ? table[1 + rgb[(static_cast<size_t>(gy) * W + gx) * 3 + c]] : table[0];
    }
    out[i] = v;
  }
}

// grid: (P + 1) rows, 256 threads x 4 dims.
TS_GLOBAL void add_position_kernel(uint16_t* x, int cols, const DevTaps* ty, const DevTaps* tx, const uint16_t* table,
                                   const uint16_t* cls) {
  const int row = static_cast<int>(ts_block_x());
  uint16_t* xr = x + static_cast<size_t>(row) * kD;
  if (row == 0) {
    for (int d = static_cast<int>(ts_thread_x()); d < kD; d += static_cast<int>(ts_block_dim_x())) xr[d] = cls[d];
    return;
  }
  int py, px;
  patch_of(row - 1, cols, &py, &px);
  const DevTaps a = ty[py], b = tx[px];
  const int r[4] = {a.t0 * 32 + b.t0, a.t0 * 32 + b.t1, a.t1 * 32 + b.t0, a.t1 * 32 + b.t1};
  const float w[4] = {a.w0 * b.w0, a.w0 * b.w1, a.w1 * b.w0, a.w1 * b.w1};
  for (int d = static_cast<int>(ts_thread_x()); d < kD; d += static_cast<int>(ts_block_dim_x())) {
    float p[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) p[k] = bf16_to_f32(table[static_cast<size_t>(r[k]) * kD + d]) * w[k];
    const float pe = round_bf16(((p[0] + p[1]) + p[2]) + p[3]);
    xr[d] = f32_to_bf16(bf16_to_f32(xr[d]) + pe);
  }
}

// One block of 256 threads per row; each thread holds 4 values.
TS_GLOBAL void __launch_bounds__(256) layer_norm_kernel(const uint16_t* x, const uint16_t* w, const uint16_t* b, uint16_t* y) {
  __shared__ float red[8];
  const int row = static_cast<int>(ts_block_x());
  const int t = static_cast<int>(ts_thread_x());
  const uint16_t* xr = x + static_cast<size_t>(row) * kD;
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = bf16_to_f32(xr[t + 256 * i]);
  auto block_sum = [&](float s) {
    s = ts_warp_sum(s);
    if ((t & 31) == 0) red[t >> 5] = s;
    ts_barrier();
    float r = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) r += red[i];
    ts_barrier();
    return r;
  };
  const float mean = block_sum((v[0] + v[1]) + (v[2] + v[3])) / kD;
  float q = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float d = v[i] - mean;
    q += d * d;
  }
  const float var = block_sum(q) / kD;
  const float rstd = 1.0f / sqrtf(var + 1e-5f);
  uint16_t* yr = y + static_cast<size_t>(row) * kD;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int d = t + 256 * i;
    const float n = (v[i] - mean) * rstd;
    const float s = n * bf16_to_f32(w[d]);
    yr[d] = f32_to_bf16(s + bf16_to_f32(b[d]));
  }
}

// One thread per (token, rotated pair): 2 (Q, K) x 16 heads x 32 pairs per token.
TS_GLOBAL void rope_kernel(uint16_t* qkv, int L, int cols, const float* cs, const float* sn) {
  const uint64_t total = static_cast<uint64_t>(L) * 1024;
  for (uint64_t i = ts_global_x(); i < total; i += ts_grid_stride_x()) {
    const int s = static_cast<int>(i >> 10), r = static_cast<int>(i & 1023);
    const int which = r >> 9, head = (r >> 5) & 15, m = r & 31;
    int ph = 0, pw = 0;
    if (s > 0) {
      int py, px;
      patch_of(s - 1, cols, &py, &px);
      ph = py + 1;
      pw = px + 1;
    }
    const int pos = m < 16 ? pw : ph;
    const float c = cs[pos * 16 + (m & 15)], si = sn[pos * 16 + (m & 15)];
    uint16_t* q = qkv + static_cast<size_t>(s) * 3072 + which * 1024 + head * 64 + 2 * m;
    const float x1 = bf16_to_f32(q[0]), x2 = bf16_to_f32(q[1]);
    const float a = x1 * c, bb = -x2 * si, a2 = x2 * c, b2 = x1 * si;
    q[0] = f32_to_bf16(a + bb);
    q[1] = f32_to_bf16(a2 + b2);
  }
}

int blocks_for(uint64_t n, int threads) {
  const uint64_t b = (n + threads - 1) / threads;
  return static_cast<int>(b < 65535 * 4 ? b : 65535 * 4);
}

}  // namespace

Status build_patches(backend::Stream& stream, const uint8_t* rgb, int width, int height, int rows, int cols,
                     const uint16_t* norm_table, uint16_t* out, int ldo) {
  if (!rgb || !norm_table || !out || ldo < 1200 || rows <= 0 || cols <= 0) return invalid_argument("build_patches: bad arguments");
  const int P = 4 * rows * cols;
  return TS_LAUNCH(build_patches_kernel, dim3(blocks_for(static_cast<uint64_t>(P) * ldo, 256)), dim3(256), 0, stream, rgb,
                   width, height, cols, P, norm_table, out, ldo);
}

Status add_position(backend::Stream& stream, uint16_t* x, int rows, int cols, const DevTaps* taps_y,
                    const DevTaps* taps_x, const uint16_t* table, const uint16_t* cls_row) {
  if (!x || !taps_y || !taps_x || !table || !cls_row) return invalid_argument("add_position: bad arguments");
  return TS_LAUNCH(add_position_kernel, dim3(1 + 4 * rows * cols), dim3(256), 0, stream, x, cols, taps_y, taps_x, table,
                   cls_row);
}

Status layer_norm(backend::Stream& stream, const uint16_t* x, int seq, const uint16_t* w, const uint16_t* b,
                  uint16_t* y) {
  if (!x || !w || !b || !y || seq <= 0) return invalid_argument("layer_norm: bad arguments");
  return TS_LAUNCH(layer_norm_kernel, dim3(seq), dim3(256), 0, stream, x, w, b, y);
}

Status rope(backend::Stream& stream, uint16_t* qkv, int seq, int cols, const float* cos_t, const float* sin_t) {
  if (!qkv || !cos_t || !sin_t || seq <= 0) return invalid_argument("rope: bad arguments");
  return TS_LAUNCH(rope_kernel, dim3(blocks_for(static_cast<uint64_t>(seq) * 1024, 256)), dim3(256), 0, stream, qkv, seq,
                   cols, cos_t, sin_t);
}

}  // namespace kern
}  // namespace vision
}  // namespace ts
