// Dense matrix kernels: decode GEMV / skinny GEMM (batch 1..16) over Q8G, BF16 or FP32 weights,
// and the FP16 WMMA prefill GEMM over Q8G weights. Host launchers, callable from plain C++.
//
// Launchers only queue work on the stream: they never synchronize, allocate or copy, so calls
// can be captured into a graph (all arguments are baked in at capture time; keep the pointers
// stable between replays). Shapes and formats: see dense_format.h.
#pragma once

#include <cstddef>
#include <cstdint>

#include "backend/backend.h"
#include "kernels/dense/dense_format.h"

namespace ts {
namespace kernels {
namespace dense {

// A dense weight in device memory.
struct DenseWeights {
  WeightType type = WeightType::kQ8;
  int n = 0;                      // output rows
  int k = 0;                      // input elements
  int group = kDefaultGroup;      // kQ8: group size (0 = per row); kQ6: 128; ignored otherwise
  const void* data = nullptr;            // [n][k] elements of `type` (or Q6/NVFP4 packed bytes), 16-byte aligned
  const float* scales = nullptr;         // kQ8 / kQ6: [n][groups_per_row(k, group)]
  const uint8_t* nvfp4_scales = nullptr; // kNvfp4: T16 E4M3 block scales [n][k/16]
  float nvfp4_gscale = 1.0f;             // kNvfp4: global FP32 scale (when nvfp4_num_segments == 0)
  int nvfp4_num_segments = 0;            // kNvfp4: optional stacked row segments (e.g. packed QKV)
  int nvfp4_seg_end[3] = {0, 0, 0};
  float nvfp4_seg_scale[3] = {1.0f, 1.0f, 1.0f};

  // Bytes the kernels read per pass over this weight (data + scales).
  size_t bytes() const {
    const size_t elems = static_cast<size_t>(n) * static_cast<size_t>(k);
    switch (type) {
      case WeightType::kQ8: return elems + static_cast<size_t>(n) * groups_per_row(k, group) * sizeof(float);
      case WeightType::kBF16: return elems * 2;
      case WeightType::kF32: return elems * 4;
      case WeightType::kNvfp4: return elems / 2 + elems / 16;
      case WeightType::kQ6: return (elems * 3) / 4 + static_cast<size_t>(n) * groups_per_row(k, group) * sizeof(float);
    }
    return 0;
  }
};

// y[b][:] = epilogue(W x[b][:]) for b < batch. With ep.glu != kNone, W is the gate projection,
// w_up the up projection (same type, shape and group) and y = glu(W x, W_up x).
struct GemvArgs {
  DenseWeights w;
  DenseWeights w_up;          // GLU only
  const void* x = nullptr;    // [batch][ldx] of x_type; base and rows aligned to 4 elements
  DType x_type = DType::kF32;
  int ldx = 0;                // >= k, a multiple of 4
  int batch = 1;              // >= 1; above 16 the launcher splits into calls of <= 16 columns
  void* y = nullptr;          // [batch][ldy] of y_type
  DType y_type = DType::kF32;
  int ldy = 0;                // >= n
  Epilogue ep;
  // Row segments: output rows >= seg_row[i] read x_seg[i] instead of x (same dtype, ldx and batch), so
  // stacked matrices with different inputs per row range run as one launch (decode q/k/v). seg_row[0] <
  // seg_row[1], multiples of 32; an entry with x_seg[i] == nullptr is unused (later entries must be too).
  const void* x_seg[2] = {nullptr, nullptr};
  int seg_row[2] = {0, 0};
};

// Tuning overrides (0 = automatic). Used by tools/bench_dense to sweep configurations.
enum class GemvPath : int {
  kAuto = 0,    // WMMA for Q8 weights with FP16/BF16 x when batch >= kGemvWmmaMinBatch, else FP32
  kScalar = 1,  // FP32 FMA path (all weight and activation types)
  kWmma = 2,    // WMMA path; needs Q8 weights, FP16/BF16 x, K % 64 == 0, group 0 or >= 64,
                // 16-byte aligned x rows (ldx % 8 == 0)
};

// From this batch size on, the automatic choice is the WMMA path (measured with bench_dense).
constexpr int kGemvWmmaMinBatch = 2;

struct GemvConfig {
  GemvPath path = GemvPath::kAuto;
  int lanes_per_row = 0;  // scalar path: 4..32, power of two; lanes that share one row's K range
  int ksplit = 0;         // 1, 2, 4 or 8 warps of a block that split K
  int wmma_tiles = 0;     // WMMA path: 16-row tiles per warp, 1 or 2 (GLU: 2, the default then)
  int wmma_kblock = 0;    // WMMA path: K elements per step, 64 or 128
};

Status gemv(backend::Stream& stream, const GemvArgs& args, const GemvConfig& config = {});

// Prefill: Y[m][n] = epilogue(X[m][k] W^T) with FP16 X and Q8G W (N x K): the int8 values go into
// FP16 WMMA exactly and the group scales multiply the FP32 partial sums, so the math matches the
// GEMV over w = q * scale. Built for gfx11 (gfx1151) and gfx12 (gfx1201). K must be a multiple of
// 64 and the group 0 or >= 64; any M and N. GLU epilogues are not supported here (run gate and up
// as two GEMMs, or one GEMM over the stacked weight).
struct GemmArgs {
  DenseWeights w;            // kQ8 or kQ6
  const void* x = nullptr;   // [m][ldx] FP16 or BF16, 16-byte aligned rows (ldx a multiple of 8)
  DType x_type = DType::kF16;
  int ldx = 0;
  int m = 0;
  void* y = nullptr;         // [m][ldy] of y_type
  DType y_type = DType::kF16;
  int ldy = 0;
  Epilogue ep;               // alpha, softcap, act, mul, residual (ld_aux)
};

Status gemm_prefill(backend::Stream& stream, const GemmArgs& args);

// Dequantizes a Q8G or Q6 weight on the device into an FP16 [n][k] matrix, w = fp16(float(q * scale))
// (the product is rounded to float, then to half), e.g. for a vendor FP16 GEMM on a dequantized
// copy. dst must hold n * k halves.
Status dequantize_to_f16(backend::Stream& stream, const DenseWeights& w, void* dst);

// ---- device-side data for tests and benchmarks (no host traffic) -----------------------------------
// Pseudo-random bytes (a hash of seed and index).
Status fill_random_bytes(backend::Stream& stream, void* dst, size_t bytes, uint64_t seed);
// Pseudo-random values uniform in [lo, hi), stored as dtype t.
Status fill_random(backend::Stream& stream, void* dst, DType t, size_t count, uint64_t seed, float lo, float hi);
// Q8G-valid random weights: q uniform in [-127, 127], scales uniform in [scale_lo, scale_hi).
Status fill_random_q8(backend::Stream& stream, const DenseWeights& w, uint64_t seed, float scale_lo,
                      float scale_hi);

}  // namespace dense
}  // namespace kernels
}  // namespace ts
