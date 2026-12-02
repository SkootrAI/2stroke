// NVFP4 matrices on the host: the number formats, the checks of a source matrix, and the
// T16 layout of the kernels (blocks/matrix.h), which is a permutation of the stored bytes. No device code.
//
// Source, as stored: codes U8 [n][k/2], byte j holds element 2j in bits 0..3 and 2j+1 in bits 4..7; scales E4M3 [n][k/16];
// S one FP32. The value is W[o][i] = (E2M1(code) * E4M3(scale[o][i / 16])) * S. The first product is exact in FP32 and in
// BF16 (at most six significant bits); S multiplies and rounds once.
#pragma once

#include <cstddef>
#include <cstdint>

#include "core/status.h"

namespace ts {
namespace blocks {
namespace nvfp4 {

// E2M1: sign, two exponent bits (bias 1), one mantissa bit: 0 0.5 1 1.5 2 3 4 6 and their negatives (code 8: -0).
float e2m1(uint32_t code);
// E4M3 (bias 7, no infinity): NaN for 0x7F and 0xFF.
float e4m3(uint32_t byte);
// (e * s) * S for element i of a row of codes and scales.
inline uint32_t code_at(const uint8_t* codes, size_t i) { return (codes[i / 2] >> (4 * (i & 1))) & 15u; }

constexpr size_t code_bytes(int n, int k) { return static_cast<size_t>(n) * static_cast<size_t>(k) / 2; }
constexpr size_t scale_bytes(int n, int k) { return static_cast<size_t>(n) * static_cast<size_t>(k) / 16; }

// The shape the kernels need: n a multiple of 16, k a multiple of 64.
Status check_shape(int n, int k, const char* what);
// S finite and > 0.
Status check_s(float s, const char* what);
// No NaN code and no negative scale; zero and subnormal scales are legal. The message names the first one.
Status check_scales(const uint8_t* scales, size_t count, const char* what);

// Row-major source to T16: codes[n/16][k/32][16][16], scales[n/16][k/64][16][4]. Rows [row0, row0 + rows) (multiples of
// 16), so a producer can work in pieces: dst points at the whole T16 plane, src at the first row of the piece.
void pack_codes(const uint8_t* src, int k, int row0, int rows, uint8_t* dst);
void pack_scales(const uint8_t* src, int k, int row0, int rows, uint8_t* dst);
// The inverse.
void unpack_codes(const uint8_t* t16, int k, int row0, int rows, uint8_t* dst);
void unpack_scales(const uint8_t* t16, int k, int row0, int rows, uint8_t* dst);

// The reference decode of one row-major row: out[i] = (e * s) * S, every step in FP32.
void decode_row(const uint8_t* codes, const uint8_t* scales, int k, float s, float* out);

}  // namespace nvfp4
}  // namespace blocks
}  // namespace ts
