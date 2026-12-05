// Small device helpers of the forward pass (model/proj.h, namespace kern).
#include "backend/device_compat.h"
#include "blocks/inkling2/proj.h"

namespace ts {
namespace model {
namespace kern {
namespace {

TS_GLOBAL void TS_LAUNCH_BOUNDS(256)
    bf16_to_f16_kernel(const uint16_t* TS_RESTRICT src, int ld_src, uint16_t* TS_RESTRICT dst, int ld_dst, int rows,
                       int cols8) {
  const size_t total = static_cast<size_t>(rows) * cols8;
  for (size_t i = ts_global_x(); i < total; i += ts_grid_stride_x()) {
    const size_t r = i / cols8, c = (i % cols8) * 8;
    const uint4 v = *reinterpret_cast<const uint4*>(src + r * ld_src + c);
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    uint32_t o[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float lo = __uint_as_float(w[j] << 16);
      const float hi = __uint_as_float(w[j] & 0xffff0000u);
      const uint32_t hl = __half_as_ushort(__float2half(lo));
      const uint32_t hh = __half_as_ushort(__float2half(hi));
      o[j] = hl | (hh << 16);
    }
    *reinterpret_cast<uint4*>(dst + r * ld_dst + c) = make_uint4(o[0], o[1], o[2], o[3]);
  }
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(64)
    step_end_kernel(int rows, const int32_t* row_seq, int32_t* row_npast, int32_t* tok_pos, const int32_t* out_token,
                    int32_t* last_tok, int32_t* tok_log, int32_t* tok_count, int log_cap, int advance) {
  const int b = static_cast<int>(threadIdx.x);
  if (b >= rows) return;
  const int s = row_seq[b];
  if (s < 0) return;
  const int t = out_token[b];
  last_tok[s] = t;
  const int c = tok_count[s];
  if (c < log_cap) tok_log[static_cast<size_t>(s) * log_cap + c] = t;
  tok_count[s] = c + 1;
  if (advance) {
    const int n = row_npast[b] + 1;
    row_npast[b] = n;
    tok_pos[b] = n;
  }
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(64)
    gather_inputs_kernel(int rows, const int32_t* row_seq, const int32_t* last_tok, int32_t* input_ids) {
  const int b = static_cast<int>(threadIdx.x);
  if (b >= rows) return;
  const int s = row_seq[b];
  input_ids[b] = s >= 0 ? last_tok[s] : 0;
}

TS_GLOBAL void empty_kernel() {}

TS_GLOBAL void stamp_kernel(uint64_t* dst) {
  if (threadIdx.x == 0) *dst = ts_wall_clock64();
}

}  // namespace

Status bf16_to_f16(backend::Stream& s, const uint16_t* src, int ld_src, uint16_t* dst, int ld_dst, int rows, int cols) {
  if (!src || !dst || rows <= 0 || cols <= 0 || cols % 8 != 0 || ld_src % 8 != 0 || ld_dst % 8 != 0 ||
      (reinterpret_cast<uintptr_t>(src) % 16) != 0 || (reinterpret_cast<uintptr_t>(dst) % 16) != 0)
    return invalid_argument("kern::bf16_to_f16: bad arguments");
  const size_t total = static_cast<size_t>(rows) * (cols / 8);
  size_t blocks = backend::div_up(total, static_cast<size_t>(256));
  if (blocks > 4096) blocks = 4096;
  return TS_LAUNCH(bf16_to_f16_kernel, dim3(static_cast<unsigned>(blocks)), dim3(256), 0, s, src, ld_src, dst, ld_dst,
                   rows, cols / 8);
}

Status step_end(backend::Stream& s, int rows, const int32_t* row_seq, int32_t* row_npast, int32_t* tok_pos,
                const int32_t* out_token, int32_t* last_tok, int32_t* tok_log, int32_t* tok_count, int log_cap,
                bool advance) {
  if (rows <= 0 || rows > 64 || !row_seq || !out_token || !last_tok || !tok_log || !tok_count ||
      (advance && (!row_npast || !tok_pos)))
    return invalid_argument("kern::step_end: bad arguments");
  return TS_LAUNCH(step_end_kernel, dim3(1), dim3(64), 0, s, rows, row_seq, row_npast, tok_pos, out_token, last_tok,
                   tok_log, tok_count, log_cap, advance ? 1 : 0);
}

Status gather_inputs(backend::Stream& s, int rows, const int32_t* row_seq, const int32_t* last_tok, int32_t* input_ids) {
  if (rows <= 0 || rows > 64 || !row_seq || !last_tok || !input_ids) return invalid_argument("kern::gather_inputs: bad arguments");
  return TS_LAUNCH(gather_inputs_kernel, dim3(1), dim3(64), 0, s, rows, row_seq, last_tok, input_ids);
}

Status empty(backend::Stream& s) { return TS_LAUNCH(empty_kernel, dim3(1), dim3(32), 0, s); }

Status stamp(backend::Stream& s, uint64_t* dst) {
  if (!dst) return invalid_argument("kern::stamp: null destination");
  return TS_LAUNCH(stamp_kernel, dim3(1), dim3(32), 0, s, dst);
}

double wall_clock_hz() {
#if defined(TS_DEVICE_CUDA)
  return 1e9;  // %globaltimer is 1 GHz (nanoseconds)
#else
  int dev = 0, khz = 0;
  if (hipGetDevice(&dev) != hipSuccess) return 1e8;
  if (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev) != hipSuccess || khz <= 0) return 1e8;
  return static_cast<double>(khz) * 1e3;
#endif
}

}  // namespace kern
}  // namespace model
}  // namespace ts
