// fp32 matrix products for the CPU reference: C[M, N] = A[M, K] · W[N, K]^T with fp32 accumulation.
// W is supplied a block of rows at a time by a RowSource, so bf16 weights and on-the-fly dequantized
// experts share one kernel. The summation order of a dot product is fixed (16 interleaved partial
// sums, then a fixed tree), so results do not depend on the thread count or the tiling.
#pragma once

#include <cstdint>

#include "ref/parallel.h"

namespace ts {
namespace ref {

class RowSource {
 public:
  virtual ~RowSource() = default;
  virtual int64_t rows() const = 0;  // N
  virtual int64_t cols() const = 0;  // K
  // Writes rows [n0, n0 + count) as fp32, row-major with stride cols(), into dst.
  virtual void fill(int64_t n0, int64_t count, float* dst) const = 0;
};

// A dense bf16 matrix [rows, cols] in memory (e.g. an mmapped checkpoint tensor).
class Bf16Rows : public RowSource {
 public:
  Bf16Rows() = default;
  Bf16Rows(const uint16_t* p, int64_t rows, int64_t cols) : p_(p), rows_(rows), cols_(cols) {}
  int64_t rows() const override { return rows_; }
  int64_t cols() const override { return cols_; }
  void fill(int64_t n0, int64_t count, float* dst) const override;
  const uint16_t* data() const { return p_; }

 private:
  const uint16_t* p_ = nullptr;
  int64_t rows_ = 0, cols_ = 0;
};

// A dense fp32 matrix [rows, cols].
class F32Rows : public RowSource {
 public:
  F32Rows(const float* p, int64_t rows, int64_t cols) : p_(p), rows_(rows), cols_(cols) {}
  int64_t rows() const override { return rows_; }
  int64_t cols() const override { return cols_; }
  void fill(int64_t n0, int64_t count, float* dst) const override;

 private:
  const float* p_;
  int64_t rows_, cols_;
};

// C[M, N] = A[M, K] · W^T. A has row stride K, C has row stride N. K must be a multiple of 16.
void matmul(const float* A, int64_t M, const RowSource& W, float* C, Pool& pool);

// Same, single-threaded (for use inside an outer parallel loop).
void matmul_serial(const float* A, int64_t M, const RowSource& W, float* C);

// fp32 dot product of length n (n % 16 == 0) in the same fixed order as matmul.
float dot16(const float* a, const float* b, int64_t n);

}  // namespace ref
}  // namespace ts
