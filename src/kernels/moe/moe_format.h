// Routed-expert weights in the T16 layout (model/layout.h): host-side
// packing from the checkpoint's row-major tensors, element decoders, and CPU references for the
// MoE kernels (router, experts, combine). Host-only code (no device headers).
//
// Two expert references:
//  - kExact: the reference dequantization: w = bf16((E2M1 * f32(E4M3 blk)) * gs) for
//    NVFP4 and w = E4M3 * 2^(s - 127) for MXFP8, x as bf16. This is what the reference model computes.
//  - kKernel: the math the GPU kernels do, in double: w = E2M1 * blk * gs exactly (no bf16 rounding
//    of the weight; the block and global scales are applied to the block sums), the input x rounded
//    to fp16 and the W2 input act as fp16(act * 2^8) / 2^8 (the decode kernels feed v_dot2_f32_f16). Kernel and kKernel differ only by FP32
//    rounding in the summation order and by the device tanh / exp.
// Both keep the reference's rounding points of the outputs: gate and up to bf16, act to bf16, o to bf16,
// and the weighted sum in f32 in ascending expert order.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/status.h"
#include "blocks/inkling2/layout.h"

namespace ts {
namespace kernels {
namespace moe {

using model::ExpertFormat;

// ---- element formats ---------------------------------------------------------------------------------
float e2m1_to_float(uint8_t nibble);   // 4-bit code, bit 3 = sign; code 8 = -0 (returned as -0.0f)
float e4m3_to_float(uint8_t byte);     // e4m3fn; 0x7f / 0xff are NaN
float ue8m0_to_float(uint8_t byte);    // 2^(s - 127); 0xff is NaN
// gs[e] = f32(bf16(amax[e])) / f32(bf16(denom)) (the bf16-first rule).
float nvfp4_global_scale(float amax, float denom);

// ---- T16 packing ---------------------------------------------------------------------------------------
// One expert matrix [rows][cols] in the checkpoint's row-major form: codes [rows][row_code_bytes] (NVFP4:
// 2 codes per byte, low nibble = even column; MXFP8: one E4M3 per byte) and scales [rows][row_scale_bytes]
// (NVFP4: E4M3 per 16 columns; MXFP8: UE8M0 per 32 columns). rows must be a multiple of 16.
struct RowMajorExpert {
  const uint8_t* codes = nullptr;
  const uint8_t* scales = nullptr;
};
// Writes one expert's T16 code plane (rows * row_code_bytes) and scale plane (rows * row_scale_bytes).
Status pack_t16(ExpertFormat f, int rows, int cols, const RowMajorExpert& src, uint8_t* codes_t16, uint8_t* scales_t16);
// The inverse (for tests).
Status unpack_t16(ExpertFormat f, int rows, int cols, const uint8_t* codes_t16, const uint8_t* scales_t16,
                  uint8_t* codes, uint8_t* scales);

// One expert matrix in T16 form in host memory (a view).
struct HostExpertMatrix {
  ExpertFormat format = ExpertFormat::kNvfp4;
  int rows = 0;
  int cols = 0;
  const uint8_t* codes = nullptr;   // this expert's code plane
  const uint8_t* scales = nullptr;  // this expert's scale plane
  float gs = 1.0f;                  // NVFP4 global scale (ignored for MXFP8)
};

enum class RefMode : int { kExact = 0, kKernel = 1 };

// Weight (row n, column k) as the given mode sees it: kExact = the bf16 weight of the reference, kKernel = the
// exact real value E2M1 * blk * gs (returned as double).
double ref_weight(const HostExpertMatrix& m, int n, int k, RefMode mode);
// Row n dequantized (cols values).
void ref_weight_row(const HostExpertMatrix& m, int n, RefMode mode, double* out);

// ---- expert reference ------------------------------------------------------------------------------------
// One token through one expert. x: H = 2304 floats (bf16-valued). Outputs (all bf16-valued floats):
//   gate_up[2304]  bf16(W13 x) in STORED row order (row 2i = gate i, 2i+1 = up i)   (may be null)
//   act[1152]      bf16(softcapped SwiGLU)                                          (may be null)
//   o[2304]        bf16(W2 act)                                                     (may be null)
// abs_gu / abs_o (may be null) receive sum |w x| per output, for tolerances.
// act_in: if not null, W2 uses these act values instead of the ones computed here (to test the W2
// kernel on the GPU's own act).
void ref_expert(const HostExpertMatrix& w13, const HostExpertMatrix& w2, const float* x, RefMode mode, float* gate_up,
                float* act, float* o, double* abs_gu = nullptr, double* abs_o = nullptr, const float* act_in = nullptr);

// The softcapped SwiGLU on bf16 gate / up values (f32 math), rounded to bf16.
float ref_swiglu(float gate, float up);

// ---- router reference --------------------------------------------------------------------------------------
struct RouteResult {
  int expert[model::kTopK];   // ascending
  float weight[model::kTopK]; // 8 * s / (sum s + 1e-20), in the order of expert[]
  double gap;                 // (8th largest key) - (9th largest key): selection margin
};
// x: 2304 bf16-valued floats; router: bf16 bits [128][2304]; bias [128]. Logits in double.
RouteResult ref_route(const float* x, const uint16_t* router, const float* bias);

// ---- dispatch reference ------------------------------------------------------------------------------------
// The MoeDispatch contents (model/layout.h) for the given selections: topk [T][8] ascending expert ids per
// token (-1 = token not routed), tiles of at most tile_tokens pairs per expert, experts ascending.
struct HostDispatch {
  std::vector<int32_t> topk_expert;   // [T * 8]
  std::vector<float> topk_weight;     // [T * 8]
  std::vector<int32_t> expert_count;  // [128]
  std::vector<int32_t> expert_offset; // [129]
  std::vector<int32_t> sorted_pair;   // [T * 8] (entries past expert_offset[128] are -1)
  std::vector<int32_t> tile_expert, tile_begin, tile_len;  // [num_tiles]
  int num_tiles = 0;
};
HostDispatch ref_dispatch(const int32_t* topk, const float* weights, int tokens, int tile_tokens);

// ---- combine reference -------------------------------------------------------------------------------------
// y[n] = bf16(sum_{j ascending expert} g_j * o_j[n]) in f32 left to right (o_j bf16-valued).
void ref_weighted_sum(const float* const* o, const float* g, int k, int n, float* y);
// mlp_sconv for one token with history z[t-1], z[t-2], z[t-3] (bf16-valued; 0 before the sequence start),
// taps in lag order (lag 0 = current), then x_out = bf16(h + f32(d)).
float ref_conv_residual(float y, const float hist[3], const float taps[4], float h, float* d_out = nullptr);

// ---- small helpers ------------------------------------------------------------------------------------------
float bf16_round(float f);
float f16_round(float f);
double bf16_ulp(double v);  // spacing of bf16 values at |v| (2^-133 floor)

}  // namespace moe
}  // namespace kernels
}  // namespace ts
