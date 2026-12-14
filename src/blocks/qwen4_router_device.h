// BF16 stacked router and shared expert gate. Each group of 128 threads computes one row.
#pragma once

#include "blocks/block_device.h"

namespace ts::blocks::qwen4_detail {

template <int B, int Groups>
TS_DEVICE void router_sgate_rows(const uint16_t* w, const uint16_t* x, int ldx, uint16_t* y, int ldy,
                                 int tokens, int n, int k, int first_row) {
  const int thread = static_cast<int>(ts_thread_x());
  const int group = Groups == 1 ? 0 : thread / 128;
  const int row = first_row + group;
  if constexpr (Groups == 1) {
    if (row >= n) return;
  }
  const int tid = Groups == 1 ? thread : thread % 128;
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;

  // For an odd row count the final group reads a valid row, joins the barrier and skips the store.
  const uint16_t* wrow = w + static_cast<size_t>(Groups == 1 || row < n ? row : n - 1) * k;
  const int k8 = k >> 3;
  float acc[B];
#pragma unroll
  for (int b = 0; b < B; ++b) acc[b] = 0.0f;

  for (int i = tid; i < k8; i += 128) {
#if defined(TS_DEVICE_CUDA)
    const uint4 w0 = __ldcs(reinterpret_cast<const uint4*>(wrow) + i);
    const dev::u32x4 wv{w0.x, w0.y, w0.z, w0.w};
#else
    const dev::u32x4 wv = ts_nt_load(reinterpret_cast<const dev::u32x4*>(wrow) + i);
#endif
    const float f0 = __uint_as_float(wv[0] << 16);
    const float f1 = __uint_as_float(wv[0] & 0xffff0000u);
    const float f2 = __uint_as_float(wv[1] << 16);
    const float f3 = __uint_as_float(wv[1] & 0xffff0000u);
    const float f4 = __uint_as_float(wv[2] << 16);
    const float f5 = __uint_as_float(wv[2] & 0xffff0000u);
    const float f6 = __uint_as_float(wv[3] << 16);
    const float f7 = __uint_as_float(wv[3] & 0xffff0000u);
#pragma unroll
    for (int b = 0; b < B; ++b) {
      if (b < tokens) {
        const dev::u32x4 xv = reinterpret_cast<const dev::u32x4*>(x + static_cast<size_t>(b) * ldx)[i];
        float a = acc[b];
        a = fmaf(f0, __uint_as_float(xv[0] << 16), a);
        a = fmaf(f1, __uint_as_float(xv[0] & 0xffff0000u), a);
        a = fmaf(f2, __uint_as_float(xv[1] << 16), a);
        a = fmaf(f3, __uint_as_float(xv[1] & 0xffff0000u), a);
        a = fmaf(f4, __uint_as_float(xv[2] << 16), a);
        a = fmaf(f5, __uint_as_float(xv[2] & 0xffff0000u), a);
        a = fmaf(f6, __uint_as_float(xv[3] << 16), a);
        a = fmaf(f7, __uint_as_float(xv[3] & 0xffff0000u), a);
        acc[b] = a;
      }
    }
  }

  TS_SHARED float red[Groups][128 / TS_WARP_SIZE][B];
#pragma unroll
  for (int b = 0; b < B; ++b) {
    const float ws = ts_warp_sum(acc[b]);
    if (lane == 0) red[group][warp][b] = ws;
  }
  ts_barrier();
  if ((Groups == 1 || row < n) && tid < tokens) {
    float tot = 0.0f;
#pragma unroll
    for (int w_i = 0; w_i < 128 / TS_WARP_SIZE; ++w_i) tot += red[group][w_i][tid];
    y[static_cast<size_t>(tid) * ldy + row] = static_cast<uint16_t>(dev::to_bf16(tot));
  }
}

}  // namespace ts::blocks::qwen4_detail
