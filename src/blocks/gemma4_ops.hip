#include "blocks/gemma4_ops.h"

#include <cmath>

#include "backend/device_compat.h"
#include "blocks/block_device.h"

namespace ts {
namespace blocks {
namespace {

TS_DEVICE float blk_bf16(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  __builtin_memcpy(&f, &u, sizeof(f));
  return f;
}

TS_DEVICE uint16_t blk_to_bf16(float f) {
  uint32_t u;
  __builtin_memcpy(&u, &f, sizeof(u));
  if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

TS_DEVICE float gelu_pytorch_tanh(float x) {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  const float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
  return 0.5f * x * (1.0f + tanhf(inner));
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256)
geglu_mul_kernel(const uint16_t* TS_RESTRICT gate, const uint16_t* TS_RESTRICT up, uint16_t* TS_RESTRICT y,
                 int tokens, int width, int ld_in, int ld_out) {
  const int t = static_cast<int>(ts_block_y());
  const int i = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  if (t >= tokens || i >= width) return;
  const size_t in_idx = static_cast<size_t>(t) * ld_in + i;
  const size_t out_idx = static_cast<size_t>(t) * ld_out + i;
  const float g = blk_bf16(gate[in_idx]);
  const float u = blk_bf16(up[in_idx]);
  y[out_idx] = blk_to_bf16(gelu_pytorch_tanh(g) * u);
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256)
bf16_scale_text_rows_kernel(uint16_t* TS_RESTRICT x, const int32_t* TS_RESTRICT embed_row,
                            int tokens, int width, int ld, float scale) {
  const int t = static_cast<int>(ts_block_y());
  const int i = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  if (t >= tokens || i >= width) return;
  if (embed_row && embed_row[t] >= 0) return;
  const size_t idx = static_cast<size_t>(t) * ld + i;
  x[idx] = blk_to_bf16(blk_bf16(x[idx]) * scale);
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256)
bf16_add_scale_kernel(uint16_t* TS_RESTRICT x, const uint16_t* TS_RESTRICT delta, const uint16_t* TS_RESTRICT d_scalar,
                      int tokens, int width, int ld) {
  const int t = static_cast<int>(ts_block_y());
  const int i = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  if (t >= tokens || i >= width) return;
  const float s = d_scalar ? blk_bf16(*d_scalar) : 1.0f;
  const size_t idx = static_cast<size_t>(t) * ld + i;
  x[idx] = blk_to_bf16((blk_bf16(x[idx]) + blk_bf16(delta[idx])) * s);
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256)
logit_softcap_kernel(float* TS_RESTRICT logits, int rows, int vocab, int ld, float cap, float inv_cap) {
  const int r = static_cast<int>(ts_block_y());
  const int i = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  if (r >= rows || i >= vocab) return;
  const size_t idx = static_cast<size_t>(r) * ld + i;
  logits[idx] = cap * tanhf(logits[idx] * inv_cap);
}

}  // namespace

Status geglu_mul(backend::Stream& stream, const uint16_t* gate, const uint16_t* up, uint16_t* y,
                 int tokens, int width, int ld_in, int ld_out) {
  if (tokens <= 0 || width <= 0) return Status::ok();
  const dim3 grid(static_cast<unsigned>((width + 255) / 256), static_cast<unsigned>(tokens));
  return TS_LAUNCH(geglu_mul_kernel, grid, dim3(256), 0, stream, gate, up, y, tokens, width, ld_in, ld_out);
}

Status bf16_scale_text_rows(backend::Stream& stream, uint16_t* x, const int32_t* embed_row,
                            int tokens, int width, int ld, float scale) {
  if (tokens <= 0 || width <= 0) return Status::ok();
  const dim3 grid(static_cast<unsigned>((width + 255) / 256), static_cast<unsigned>(tokens));
  return TS_LAUNCH(bf16_scale_text_rows_kernel, grid, dim3(256), 0, stream, x, embed_row, tokens, width, ld, scale);
}

Status bf16_add_scale(backend::Stream& stream, uint16_t* x, const uint16_t* delta, const uint16_t* d_scalar,
                      int tokens, int width, int ld) {
  if (tokens <= 0 || width <= 0) return Status::ok();
  const dim3 grid(static_cast<unsigned>((width + 255) / 256), static_cast<unsigned>(tokens));
  return TS_LAUNCH(bf16_add_scale_kernel, grid, dim3(256), 0, stream, x, delta, d_scalar, tokens, width, ld);
}

Status logit_softcap(backend::Stream& stream, float* logits, int rows, int vocab, int ld, float cap) {
  if (rows <= 0 || vocab <= 0 || !(cap > 0.0f)) return Status::ok();
  const dim3 grid(static_cast<unsigned>((vocab + 255) / 256), static_cast<unsigned>(rows));
  return TS_LAUNCH(logit_softcap_kernel, grid, dim3(256), 0, stream, logits, rows, vocab, ld, cap, 1.0f / cap);
}

}  // namespace blocks
}  // namespace ts
