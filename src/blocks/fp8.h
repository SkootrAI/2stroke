// Products with static-scale FP8 (E4M3FN) matrices: row-major [n][k] uint8_t codes with per-segment FP32 scale.
// Decode GEMV for up to kFp8GemvMax rows, WMMA GEMM (via gemm_bf16_device.h) for larger batches.
#pragma once

#include <cstdint>

#include "backend/backend.h"
#include "blocks/matrix.h"
#include "core/status.h"
#include "kernels/dense/dense.h"

namespace ts {
namespace blocks {

constexpr int kFp8GemvMax = 8;

#if defined(TWOSTROKE_HAVE_HIP)
constexpr int kOutputPrefetchRows = 256;  // 1 MiB of the 2048 x 4096 FP8 output projection.
// Disjoint BF16 buffers x[4096][8192], y[4096][256] and four injection logits per row at stride ld.
// Both outputs are untouched when the fused projection is unavailable.
Status try_fp8_hc_down_inject_4096(backend::Stream& s, const MatrixDesc& down, const MatrixDesc& inject,
                                    const uint16_t* x, uint16_t* y, uint16_t* logits, int ld, bool& launched);
// BF16 x[4096][256] and norm[4096][8192] produce 2048 features per row.
Status fp8_hc_up_mix_4096(backend::Stream& s, const MatrixDesc& up, const uint16_t* x,
                     const uint16_t* norm, uint16_t* out, int ld_out);
Status fp8_head7(backend::Stream& s, const uint16_t* x, void* planes, const void* tiles, const void* packets,
                 const uint16_t* overflow, const float* scales, float* y, bool striped = false);
#endif

#if defined(TWOSTROKE_HAVE_HIP)
// Immutable model-owned data. A complete block of eight rows is either
// compressed with four inline corrections per row, or stored in the raw suffix.
struct Gdn7View {
  const void *tiles, *packets, *flags, *raw;
  const unsigned* rows;
  unsigned prefix;
};
#endif

struct Fp8Args {
  MatrixDesc w;                 // kFP8, row-major [n][k] uint8_t E4M3FN
  MatrixDesc w_up;              // SwiGLU with glu: w is gate, w_up is up; same shape
  bool glu = false;
  const uint16_t* x = nullptr;  // [tokens][ldx] BF16, 16-byte aligned rows
  int ldx = 0;                  // >= k, a multiple of 8
  int tokens = 0;
  void* y = nullptr;            // [tokens][ldy] of y_type
  kernels::dense::DType y_type = kernels::dense::DType::kBF16;
  int ldy = 0;
  const void* residual = nullptr;  // [tokens][ld_residual] of y_type (not with glu)
  int ld_residual = 0;
  float sq_relu_clamp = 0.0f;      // >0: fuse clamped squared-ReLU (max(0, c*tanh(v/c))^2) into epilogue
#if defined(TWOSTROKE_HAVE_HIP)
  bool output_prefetched = false;  // Use cacheable loads for the prefetched prefix of the paired T1 projection.
  // Optional device workspace, disjoint from all operands and exclusively available on the launch stream.
  backend::Buffer* fp8_prefill_scratch = nullptr;
  const Gdn7View* gdn7 = nullptr;
#endif
};

Status fp8_gemv(backend::Stream& stream, const Fp8Args& args);
#if defined(TWOSTROKE_HAVE_HIP)
bool fp8_router_down_tokens(int tokens, const char* arch = nullptr);
#else
constexpr bool fp8_router_down_tokens(int tokens, const char* = nullptr) {
#if defined(TWOSTROKE_HAVE_CUDA)
  return tokens == 1 || tokens == 3;
#else
  return tokens == 1;
#endif
}
#endif
#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA) || defined(TWOSTROKE_HAVE_METAL)
// FP8 SwiGLU [512,2048] and stacked BF16 router [257,2048] share a.x.
// gfx1151 T1, sm_120 T1/T3, or Metal T3 with per-row FP32 scales.
Status fp8_shared_gate_router(backend::Stream& s, const Fp8Args& a, const uint16_t* router, uint16_t* logits,
                              int ld_logits);
// Pre-allocate scratch for fp8_colmajor_sparse_gemv outside graph capture.
Status fp8_colmajor_sparse_prealloc(backend::Stream& s, int max_tokens, int n);
// Lossless ReLU^2 activation-sparse GEMV over column-major FP8 [K, N] + per-row FP32 scales[N] (B = 1..4).
// On success with launched == false, run row-major fp8_gemv instead.
Status try_fp8_colmajor_sparse_gemv(backend::Stream& s, const uint16_t* x, int ldx, const uint8_t* w_col,
                                    const float* row_scales, uint16_t* y, int ldy, int tokens, int n, int k,
                                    bool& launched);
// Generic dual-format paired GEMV: FP8 linear `a` + BF16 linear `bf16` sharing input `a.x` (B = 1..8).
// On success with launched == false, run both projections separately.
Status try_fp8_bf16_paired_gemv(backend::Stream& s, const Fp8Args& a, const MatrixDesc& bf16, uint16_t* y_bf16,
                                int ld_bf16, bool& launched);
#endif
#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA)
// Per token: 256 BF16 router logits, eight IDs and weights, 2048 x 512 shared down projection.
// CUDA T3 may also clear a separate 16-byte aligned [3,2048] FP32 accumulator.
Status fp8_router_down(backend::Stream& s, const Fp8Args& a, const uint16_t* logits, int ld_logits,
                       int32_t* ids, float* weights, bool norm, float* clear_accum = nullptr);
// Qwen4 stacked QKVZ and AB (HIP T1, CUDA T1/T3). On success with launched == false, run both projections separately.
Status try_fp8_gdn_proj(backend::Stream& s, const Fp8Args& a, const MatrixDesc& ab, uint16_t* y_ab,
                        int ld_ab, bool& launched);
#if defined(TWOSTROKE_HAVE_HIP)
// gfx1151 T3/T4, disjoint BF16 x, y and logits. With stacked T3 weights the
// four logits occupy y[:,256:260]. No writes on an unsupported layout.
Status try_fp8_verify_hc_join(backend::Stream& s, const Fp8Args& down, const MatrixDesc& inject,
                               uint16_t* logits, int ld, bool& launched);
constexpr int kHcPrefetchRows = 8;  // One 8192-byte FP8 down row per additional inject workgroup.
#endif
// SM120 T1/T3 or gfx1151 T1. Each down.y row holds 256 scratch words then four BF16 injection logits.
// T3 requires contiguous 8192-word input rows and a scratch stride divisible by eight.
// If not launched, both buffers are untouched. The caller supplies separate scratch and output.
Status try_fp8_hc_packed_mix(backend::Stream& s, const Fp8Args& down, const MatrixDesc& up, uint16_t* out,
                             int ld_out, bool& launched, const void* prefetched = nullptr);
#endif
Status fp8_gemm(backend::Stream& stream, const Fp8Args& args);
void fp8_warm_cublaslt();

}  // namespace blocks
}  // namespace ts
