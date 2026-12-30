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
// gfx12 fused silu(x * 0.25) + FP8 or split kQ8_0 up[8192,256] + hc_mix_streams -> out[tokens][ld_out]
// (eliminates hc_up_ HBM roundtrip).
// For FP8: when optional pre-quantized x_fp8[tokens, 256] and x_sc[tokens] are both non-null, skips the internal quant kernel.
// When optional h_norm_fp8[tokens, 8192] and h_norm_sc[tokens] are both non-null, reads FP8 h_norm instead of BF16 norm
// (norm may be nullptr in that case), halving h_norm HBM read bandwidth.
Status fp8_hc_up_mix_gfx12(backend::Stream& s, const MatrixDesc& up, const uint16_t* hc_down, int ld_down,
                           const uint16_t* norm, uint16_t* out, int ld_out, int tokens,
                           const uint8_t* x_fp8 = nullptr, const float* x_sc = nullptr,
                           const uint8_t* h_norm_fp8 = nullptr, const float* h_norm_sc = nullptr);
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
  MatrixDesc w;                 // kFP8 (E4M3FN) or split kQ8_0 (int8 + FP16 scales) on supported fused paths
  MatrixDesc w_up;              // SwiGLU with glu: w is gate, w_up is up; same shape and format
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
  // Optional pre-quantized row-major E4M3FN activation x_fp8[tokens, k] + per-row scales x_sc[tokens] (gfx12 WMMA).
  // When both are non-null, try_launch_fp8_wmma_gfx12 skips fp8_quant_x_row_gfx12_kernel.
  const uint8_t* x_fp8 = nullptr;
  const float* x_sc = nullptr;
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
// FP8 (or split kQ8_0 on HIP) SwiGLU [512,2048] and stacked BF16 router [257,2048] share a.x.
// gfx1151 T1, gfx1201 T1/T3/T4, sm_120 T1/T3, or Metal T3 with per-row FP32 scales.
Status fp8_shared_gate_router(backend::Stream& s, const Fp8Args& a, const uint16_t* router, uint16_t* logits,
                              int ld_logits);
// Pre-allocate scratch for fp8_colmajor_sparse_gemv outside graph capture.
Status fp8_colmajor_sparse_prealloc(backend::Stream& s, int max_tokens, int n);
// Lossless ReLU^2 activation-sparse GEMV over column-major FP8 [K, N] + per-row FP32 scales[N] (B = 1..4).
// On success with launched == false, run row-major fp8_gemv instead.
Status try_fp8_colmajor_sparse_gemv(backend::Stream& s, const uint16_t* x, int ldx, const uint8_t* w_col,
                                    const float* row_scales, uint16_t* y, int ldy, int tokens, int n, int k,
                                    bool& launched);
// Generic dual-format paired GEMV: FP8 (or split kQ8_0 on HIP) linear `a` + BF16 linear `bf16` sharing `a.x` (B = 1..8).
// On success with launched == false, run both projections separately.
Status try_fp8_bf16_paired_gemv(backend::Stream& s, const Fp8Args& a, const MatrixDesc& bf16, uint16_t* y_bf16,
                                int ld_bf16, bool& launched);
#endif
#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA)
// Per token: 256 BF16 router logits, eight IDs and weights, 2048 x 512 shared down projection (FP8 or split kQ8_0 on HIP).
// CUDA T3 may also clear a separate 16-byte aligned [3,2048] FP32 accumulator.
Status fp8_router_down(backend::Stream& s, const Fp8Args& a, const uint16_t* logits, int ld_logits,
                       int32_t* ids, float* weights, bool norm, float* clear_accum = nullptr);
// Qwen4 stacked QKVZ (FP8 or split kQ8_0 on HIP) and AB (HIP T1, CUDA T1/T3).
// On success with launched == false, run both projections separately.
Status try_fp8_gdn_proj(backend::Stream& s, const Fp8Args& a, const MatrixDesc& ab, uint16_t* y_ab,
                        int ld_ab, bool& launched);
#if defined(TWOSTROKE_HAVE_HIP)
// gfx1151 T3/T4, disjoint BF16 x, y and logits. With stacked T3 weights the
// four logits occupy y[:,256:260]. No writes on an unsupported layout.
Status try_fp8_verify_hc_join(backend::Stream& s, const Fp8Args& down, const MatrixDesc& inject,
                               uint16_t* logits, int ld, bool& launched);
constexpr int kHcPrefetchRows = 8;  // One 8192-byte FP8 down row per additional inject workgroup.
#endif
// SM120 T1/T3, gfx1151 T1, or gfx1201 T1 (FP8 or split kQ8_0). Each down.y row holds 256 scratch words then four BF16
// injection logits. T3 requires contiguous 8192-word input rows and a scratch stride divisible by eight.
// If not launched, both buffers are untouched. The caller supplies separate scratch and output.
Status try_fp8_hc_packed_mix(backend::Stream& s, const Fp8Args& down, const MatrixDesc& up, uint16_t* out,
                             int ld_out, bool& launched, const void* prefetched = nullptr);
// Wave 39/43 gfx1201 super-fusions (FP8 and split kQ8_0; fallback to launched=false on non-HIP/unsupported shapes):
// 1) Fused shared SwiGLU [512,2048] + router [257,2048] -> grid barrier -> top8 ranking + shared down [2048,512] (B=1).
Status fp8_shared_gate_router_down(backend::Stream& stream, const Fp8Args& glu,
                                   const uint16_t* router_sgate, uint16_t* router_logits, int ld_router,
                                   const Fp8Args& down, int32_t* topk_ids, float* topk_weights,
                                   bool norm_topk_prob, bool& launched);
// 2) Fused FP8/split-kQ8_0 output projection [2048,4096] -> grid barrier -> 4-stream HC inject + RMSNorm (B=1).
Status fp8_gemv_hc_inject_rmsnorm(backend::Stream& stream, const Fp8Args& out,
                                  uint16_t* hyper, const uint16_t* inject_logits,
                                  const uint16_t* next_gain, uint16_t* hc_norm_out,
                                  float eps, float gain_bias, bool& launched, int ld_inj = 4);
// 3) B=1 4-phase megakernel (FP8/split-kQ8_0): out_proj [2048,4096] -> 4-stream HC inject + RMSNorm ->
//    MLP hc_down [260,8192] -> hc_mix [8192,256].
Status fp8_gemv_hc_inject_mix(backend::Stream& stream, const Fp8Args& out,
                              uint16_t* hyper, const uint16_t* inject_logits,
                              const uint16_t* next_gain, uint16_t* hc_norm_out,
                              float eps, float gain_bias,
                              const Fp8Args& mlp_down, const MatrixDesc& mlp_up,
                              uint16_t* mixed_out, int ld_mixed, bool& launched);
#else
inline Status fp8_shared_gate_router_down(backend::Stream&, const Fp8Args&, const uint16_t*, uint16_t*, int,
                                          const Fp8Args&, int32_t*, float*, bool, bool& launched) {
  launched = false;
  return Status::ok();
}
inline Status fp8_gemv_hc_inject_rmsnorm(backend::Stream&, const Fp8Args&, uint16_t*, const uint16_t*,
                                         const uint16_t*, uint16_t*, float, float, bool& launched, int = 4) {
  launched = false;
  return Status::ok();
}
inline Status fp8_gemv_hc_inject_mix(backend::Stream&, const Fp8Args&, uint16_t*, const uint16_t*,
                                     const uint16_t*, uint16_t*, float, float,
                                     const Fp8Args&, const MatrixDesc&, uint16_t*, int, bool& launched) {
  launched = false;
  return Status::ok();
}
#endif
Status fp8_gemm(backend::Stream& stream, const Fp8Args& args);
void fp8_warm_cublaslt();

}  // namespace blocks
}  // namespace ts
