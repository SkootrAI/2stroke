// Device kernels of the vision encoder (host launchers; plain C++ callers). All tensors are bf16 bits
// (uint16_t) in device memory unless noted. Launchers only queue work on the stream.
//
//  gemm_bf16     Y = epilogue(X W^T): BF16 x BF16 WMMA (16x16x16, FP32 accumulation), gfx11 and gfx12.
//  attention     non-causal softmax(Q K^T / 8) V over one image, 16 heads of 64, flash style (FP32 online
//                softmax; Q K^T in BF16 WMMA, P V in FP16 WMMA).
//  build_patches the 20x20x3 patch vectors (y, x, c) of every sub-patch in sequence order, from 8-bit RGB.
//  add_position  CLS row and the learned position embedding resample.
//  layer_norm    LayerNorm over 1024, FP32 statistics, BF16 output (in place allowed).
//  rope          the 2-D axial RoPE on the Q and K columns of the packed QKV buffer.
#pragma once

#include <cstdint>

#include "backend/backend.h"
#include "core/status.h"

namespace ts {
namespace vision {
namespace kern {

enum class Epi : int {
  kNone = 0,           // y = bf16(acc)
  kBias = 1,           // y = bf16(acc + b)
  kGelu = 2,           // y = bf16(gelu(bf16(acc)))
  kBiasGelu = 3,       // y = bf16(gelu(bf16(acc + b)))
  kBiasScaleResidual = 4,  // y = bf16(y + bf16(gamma * bf16(acc + b)))   (y is read and written)
};

struct GemmArgs {
  const uint16_t* x = nullptr;  // [m][ldx], rows 16-byte aligned (ldx % 8 == 0)
  int ldx = 0;
  int m = 0;
  const uint16_t* w = nullptr;  // [n][k], row stride k
  int n = 0;                    // multiple of 128
  int k = 0;                    // multiple of 32
  const uint16_t* bias = nullptr;   // [n]
  const uint16_t* gamma = nullptr;  // [n] (kBiasScaleResidual)
  uint16_t* y = nullptr;        // [m][ldy]
  int ldy = 0;
  Epi epi = Epi::kNone;
};
Status gemm_bf16(backend::Stream& stream, const GemmArgs& args);

// qkv: [L][3072] (Q | K | V, head h at columns h*64 of each third). out: [L][1024].
Status attention(backend::Stream& stream, const uint16_t* qkv, int seq, uint16_t* out);

// One axis of the position resample (preprocess.h AxisTaps), as stored on the device.
struct DevTaps {
  int32_t t0, t1;
  float w0, w1;
};

// rgb: device 8-bit RGB [height][width][3]; norm_table: 257 bf16 (index v + 1, index 0 = pad);
// out: [4 R C][ldo] bf16 (ldo >= 1200, columns 1200..ldo-1 are written as zero).
Status build_patches(backend::Stream& stream, const uint8_t* rgb, int width, int height, int rows, int cols,
                     const uint16_t* norm_table, uint16_t* out, int ldo);

// x: [1 + 4RC][1024]; rows 1.. hold the patch embeddings and get + bf16(pe) (bf16 add); row 0 = cls_row.
// taps_y: [2R], taps_x: [2C]; table: [1024][1024] bf16.
Status add_position(backend::Stream& stream, uint16_t* x, int rows, int cols, const DevTaps* taps_y,
                    const DevTaps* taps_x, const uint16_t* table, const uint16_t* cls_row);

Status layer_norm(backend::Stream& stream, const uint16_t* x, int seq, const uint16_t* w, const uint16_t* b,
                  uint16_t* y);

// cos_t / sin_t: FP32 [max_pos + 1][16] (preprocess.h rope_tables), max_pos >= 2 * max(rows, cols).
Status rope(backend::Stream& stream, uint16_t* qkv, int seq, int cols, const float* cos_t, const float* sin_t);

}  // namespace kern
}  // namespace vision
}  // namespace ts
