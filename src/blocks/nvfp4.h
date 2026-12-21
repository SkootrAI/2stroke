// Products with NVFP4 matrices (T16, blocks/matrix.h): the decode kernel for up to kNvfp4GemvMax token rows, and the
// WMMA GEMM for more. One launch each. Weights only: activations are BF16, sums are FP32, S multiplies the finished sum,
// one rounding to the output type. linear() and swiglu() call these.
//
// The GEMM feeds the WMMA with BF16(e * s), which is exact, so there is no range limit on x and no shift.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "backend/backend.h"
#include "blocks/matrix.h"
#include "blocks/norm.h"
#include "core/status.h"
#include "kernels/dense/dense.h"

namespace ts {
namespace blocks {

constexpr int kNvfp4GemvMax = 8;

// Automatic decode-vs-GEMM cutoff for NVFP4: gfx1201 (RDNA 4) and NVIDIA Blackwell (sm_120/sm_121)
// win with native Tensor Core / WMMA GEMM from 3+ tokens, while gfx1151 (Strix Halo) wins with
// turned/split GEMV up to 4 tokens. Override with TS_NVFP4_GEMV_MAX (0..kNvfp4GemvMax).
inline int nvfp4_auto_gemv_max(const char* arch) {
  static const int env_override = []() {
    if (const char* v = std::getenv("TS_NVFP4_GEMV_MAX"); v && *v) {
      char* end = nullptr;
      const long n = std::strtol(v, &end, 10);
      if (end != v && *end == '\0' && n >= 0 && n <= kNvfp4GemvMax) return static_cast<int>(n);
    }
    return -1;
  }();
  if (env_override >= 0) return env_override;
  if (!arch) return kNvfp4GemvMax;
  if (!std::strcmp(arch, "gfx1201")) return 2;
  if (!std::strcmp(arch, "gfx1151")) return 4;
  if (std::strncmp(arch, "sm_12", 5) == 0) return 2;
  return kNvfp4GemvMax;
}

struct Nvfp4Args {
  MatrixDesc w;                 // kNVFP4, stacked segments
  MatrixDesc w_up;              // SwiGLU with glu: w is the gate; same shape
  bool glu = false;
  const uint16_t* x = nullptr;  // [tokens][ldx] BF16, 16-byte aligned rows
  int ldx = 0;                  // >= k, a multiple of 8
  int tokens = 0;
  void* y = nullptr;            // [tokens][ldy] of y_type
  kernels::dense::DType y_type = kernels::dense::DType::kBF16;  // kBF16 or kF32
  int ldy = 0;
  const void* residual = nullptr;  // [tokens][ld_residual] of y_type (not with glu); may be y
  int ld_residual = 0;
  // Optional row segments for fused QKV decode (output rows >= seg_row[i] read x_seg[i] instead of x; multiples of 16).
  const uint16_t* x_seg[2] = {nullptr, nullptr};
  int seg_row[2] = {0, 0};
  // Optional hint: immediately-following NVFP4 linear consuming this SwiGLU output (skips BF16 y write + overlaps detile).
  const MatrixDesc* next_w = nullptr;
  // Optional fused clamped squared-ReLU epilogue: v = max(0, c * tanh(x / c)); y = v * v (0 disables; not with glu/residual).
  float sq_relu_clamp = 0.0f;
  // Optional device workspace for pre-unpacked BF16 weights during grouped prefill (disjoint from all operands).
  void* prefill_scratch = nullptr;
  std::size_t prefill_scratch_bytes = 0;
};

// The K split (its log2) a device uses for a matrix of k inputs, or -1: the planner splits only to have enough waves. A
// function of the width alone; nvfp4_turned() in nvfp4_device.h says why.
inline int nvfp4_split(const char* arch, int k) { return !std::strcmp(arch, "gfx1151") && k >= 1024 ? 2 : -1; }
// The decode kernel compiled for exactly this call (nvfp4_gemv_copies.hip). nvfp4_gemv() takes it on the devices of nvfp4_split().
bool has_nvfp4_gemv_copy(const Nvfp4Args& args);
Status nvfp4_gemv_copy(backend::Stream& stream, const Nvfp4Args& args);
// tokens <= kNvfp4GemvMax.
Status nvfp4_gemv(backend::Stream& stream, const Nvfp4Args& args);
Status nvfp4_gemm(backend::Stream& stream, const Nvfp4Args& args);
void nvfp4_warm_cublaslt();
void nvfp4_prefetch_detile(backend::Stream& s, const MatrixDesc& w, int tokens);
// Fused RMSNorm + NVFP4 activation pre-quantization for small-batch decode (returns true if handled).
bool nvfp4_rmsnorm_quant(backend::Stream& s, const NormArgs& args, Status* out_status);
struct Nvfp4QuantSlot {
  uint32_t* x_fp4 = nullptr;
  uint32_t* x_sc = nullptr;
  int m_pad = 0;
};
bool nvfp4_quant_cache_slot(backend::Stream& s, const void* x_ptr, int m, int k, int ldx,
                            Nvfp4QuantSlot* out, int slot_idx = 0);
// Fused NVFP4 + BF16 paired GEMV sharing one BF16 input vector (returns launched=true when handled).
Status try_nvfp4_bf16_paired_gemv(backend::Stream& s, const Nvfp4Args& a, const MatrixDesc& bf16, uint16_t* y_bf16,
                                  int ld_bf16, bool& launched);
#if defined(TS_DEVICE_CUDA) && defined(TS_HAVE_CUBLASLT)
bool nvfp4_cublaslt_bf16_gemm(backend::Stream& s, int m, int n, int k, const void* w, const void* x, int ldx,
                              const void* res, int ld_res, void* y, int ldy);
#endif

}  // namespace blocks
}  // namespace ts
