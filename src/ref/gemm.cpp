#include "ref/gemm.h"

#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <vector>

#include "ref/numeric.h"

namespace ts {
namespace ref {

void Bf16Rows::fill(int64_t n0, int64_t count, float* dst) const {
  const uint16_t* s = p_ + n0 * cols_;
  const int64_t n = count * cols_;
  for (int64_t i = 0; i < n; ++i) dst[i] = bf16_to_float(s[i]);
}

void F32Rows::fill(int64_t n0, int64_t count, float* dst) const {
  const float* s = p_ + n0 * cols_;
  std::copy(s, s + count * cols_, dst);
}

namespace {

constexpr int kLanes = 16;
constexpr int64_t kNB = 64;   // weight rows per block
constexpr int64_t kMB = 512;  // activation rows per task

inline float reduce16(const float* v) {
  float s8[8], s4[4];
  for (int i = 0; i < 8; ++i) s8[i] = v[i] + v[i + 8];
  for (int i = 0; i < 4; ++i) s4[i] = s8[i] + s8[i + 4];
  return (s4[0] + s4[2]) + (s4[1] + s4[3]);
}

template <int MR, int NR>
inline void micro(const float* A, int64_t lda, const float* W, int64_t ldw, int64_t K, float* C, int64_t ldc) {
  float acc[MR][NR][kLanes];
  for (int i = 0; i < MR; ++i)
    for (int j = 0; j < NR; ++j)
      for (int l = 0; l < kLanes; ++l) acc[i][j][l] = 0.0f;
  for (int64_t k = 0; k < K; k += kLanes) {
    for (int i = 0; i < MR; ++i) {
      const float* a = A + i * lda + k;
      for (int j = 0; j < NR; ++j) {
        const float* w = W + j * ldw + k;
        for (int l = 0; l < kLanes; ++l) acc[i][j][l] += a[l] * w[l];
      }
    }
  }
  for (int i = 0; i < MR; ++i)
    for (int j = 0; j < NR; ++j) C[i * ldc + j] = reduce16(acc[i][j]);
}

template <int MR>
inline void micro_n(int nr, const float* A, int64_t lda, const float* W, int64_t ldw, int64_t K, float* C,
                    int64_t ldc) {
  switch (nr) {
    case 4: micro<MR, 4>(A, lda, W, ldw, K, C, ldc); break;
    case 3: micro<MR, 3>(A, lda, W, ldw, K, C, ldc); break;
    case 2: micro<MR, 2>(A, lda, W, ldw, K, C, ldc); break;
    default: micro<MR, 1>(A, lda, W, ldw, K, C, ldc); break;
  }
}

// C rows [m0, m1), columns [n0, n0 + nb): Wb holds the nb weight rows.
void block(const float* A, int64_t K, int64_t m0, int64_t m1, const float* Wb, int64_t n0, int64_t nb, float* C,
           int64_t N) {
  for (int64_t m = m0; m < m1; m += 4) {
    const int mr = static_cast<int>(std::min<int64_t>(4, m1 - m));
    for (int64_t j = 0; j < nb; j += 4) {
      const int nr = static_cast<int>(std::min<int64_t>(4, nb - j));
      const float* a = A + m * K;
      const float* w = Wb + j * K;
      float* c = C + m * N + n0 + j;
      switch (mr) {
        case 4: micro_n<4>(nr, a, K, w, K, K, c, N); break;
        case 3: micro_n<3>(nr, a, K, w, K, K, c, N); break;
        case 2: micro_n<2>(nr, a, K, w, K, K, c, N); break;
        default: micro_n<1>(nr, a, K, w, K, K, c, N); break;
      }
    }
  }
}

std::vector<float>& scratch() {
  thread_local std::vector<float> buf;
  return buf;
}

}  // namespace

float dot16(const float* a, const float* b, int64_t n) {
  float acc[kLanes] = {};
  for (int64_t k = 0; k < n; k += kLanes)
    for (int l = 0; l < kLanes; ++l) acc[l] += a[k + l] * b[k + l];
  return reduce16(acc);
}

void matmul(const float* A, int64_t M, const RowSource& W, float* C, Pool& pool) {
  const int64_t N = W.rows(), K = W.cols();
  if (K % kLanes != 0) std::abort();
  if (M <= 0 || N <= 0) return;
  const int64_t nblocks = (N + kNB - 1) / kNB;
  const int64_t mblocks = (M + kMB - 1) / kMB;
  pool.parallel_for(nblocks * mblocks, [&](int64_t t) {
    const int64_t nbk = t % nblocks, mbk = t / nblocks;
    const int64_t n0 = nbk * kNB, nb = std::min(kNB, N - n0);
    const int64_t m0 = mbk * kMB, m1 = std::min(M, m0 + kMB);
    std::vector<float>& buf = scratch();
    if (buf.size() < static_cast<size_t>(nb * K)) buf.resize(static_cast<size_t>(nb * K));
    W.fill(n0, nb, buf.data());
    block(A, K, m0, m1, buf.data(), n0, nb, C, N);
  });
}

void matmul_serial(const float* A, int64_t M, const RowSource& W, float* C) {
  const int64_t N = W.rows(), K = W.cols();
  if (K % kLanes != 0) std::abort();
  std::vector<float>& buf = scratch();
  for (int64_t n0 = 0; n0 < N; n0 += kNB) {
    const int64_t nb = std::min(kNB, N - n0);
    if (buf.size() < static_cast<size_t>(nb * K)) buf.resize(static_cast<size_t>(nb * K));
    W.fill(n0, nb, buf.data());
    block(A, K, 0, M, buf.data(), n0, nb, C, N);
  }
}

}  // namespace ref
}  // namespace ts
