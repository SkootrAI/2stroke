// The per-matrix number format contract of the shared blocks. The format
// belongs to the matrix: a block takes a MatrixDesc and runs what the format needs.
//
// A matrix always means y[i] = sum_j W[i][j] x[j]: rows are outputs. Data and scales are device memory, 256-byte
// aligned, in exactly the values of the source file (packing is a permutation; padding is never added).
//
//   kBF16   data [n][k] uint16, row-major, no gaps (ld == k). No scales, no segments.
//   kNVFP4  data: T16 codes [n/16][k/32][16 rows][16 bytes]; scales: [n/16][k/64][16 rows][4 bytes] (one E4M3 byte per
//           row per 16 inputs); every row belongs to exactly one segment, whose FP32 scale multiplies its sums. n is a
//           multiple of 16 and k of 64 (nvfp4.h; host side: nvfp4_format.h).
//   kFP8    E4M3 bytes; the scale scheme is not known yet. Declared only.
//
// Segments: a matrix made of several source matrices has one scale per source matrix. Stacked sources are
// row ranges [row_begin, row_end) with step 1. Interleaved sources (gate on even rows, up on odd rows) are one segment
// each with row_step 2, starting at row 0 and at row 1.
#pragma once

#include <cstddef>
#include <cstdint>

#include "core/status.h"

namespace ts {
namespace blocks {

enum class MatrixFormat : int {
  kBF16 = 0,
  kNVFP4 = 1,
  kFP8 = 2,
  kOctane = 3,
  kQ8_0 = 4,
};

const char* matrix_format_name(MatrixFormat f);

// The rows row_begin, row_begin + row_step, ... below row_end, and their scale.
struct ScaleSegment {
  int row_begin = 0;
  int row_end = 0;
  int row_step = 1;  // 1 (stacked) or 2 (interleaved pair)
  float scale = 1.0f;
};

constexpr int kMaxScaleSegments = 4;

struct MatrixDesc {
  int n = 0;  // output rows
  int k = 0;  // inputs
  MatrixFormat format = MatrixFormat::kBF16;
  const void* data = nullptr;
  const void* scales = nullptr;
  ScaleSegment segments[kMaxScaleSegments];
  int num_segments = 0;
  int ld = 0;  // elements from one row to the next; BF16: must be k (0 means k)

  // Bytes a pass over the matrix reads (codes and scales).
  size_t bytes() const;
};

// Checks the shape, the pointers and the segments of any format. `what` names the matrix in the message.
Status check_matrix_shape(const MatrixDesc& m, const char* what);

// check_matrix_shape, and that a kernel exists: kFP8 and interleaved kNVFP4 pairs are refused today.
Status check_matrix(const MatrixDesc& m, const char* what);

}  // namespace blocks
}  // namespace ts
