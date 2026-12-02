// Reusable 2-stream Manifold-Constrained Hyper-Connection (mHC) routing and merge kernels.
#pragma once

#include <cstdint>

#include "backend/backend.h"
#include "core/status.h"

namespace ts {
namespace blocks {

// Expand single-stream x[T][ld] -> 2-stream res[T][2][ld] (both streams initialized to x).
Status mhc_enter(backend::Stream& stream, const uint16_t* x, uint16_t* res, int tokens, int width, int ld);

// Reduce 2-stream res[T][2][ld] -> single-stream x[T][ld] via mean: 0.5 * (res[0] + res[1]).
Status mhc_leave(backend::Stream& stream, const uint16_t* res, uint16_t* x, int tokens, int width, int ld);

// Route 2-stream res[T][2][ld] using FP32 router weights W[8][2*width] and bias[8]:
//   - scaleless RMSNorm(flat(res), eps=1e-6) -> linear(W, bias) -> logits[8]
//   - pre[0..1] = sigmoid(logits[0..1])
//   - post[0..1] = 2 * sigmoid(logits[2..3])
//   - mix[2x2] = sinkhorn(logits[4..7], iterations)
//   - branch[t][d] = pre_scale * (pre[0] * res[t][0][d] + pre[1] * res[t][1][d])
//   - state[t][0..5] = {post[0], post[1], mix[0,0], mix[0,1], mix[1,0], mix[1,1]}
Status mhc_route(backend::Stream& stream, const uint16_t* res, const float* weight, const float* bias,
                 uint16_t* branch, float* state, int tokens, int width, int ld, int iterations, float pre_scale);

// Fused (optional) mhc_merge + mhc_route + RMSNorm:
//   - If prev_branch_out != nullptr: merges prev_branch_out into res[T][2][ld] in place using state[T][6] first.
//   - Runs mHC routing on res, writes new state[T][6], computes branch = pre_scale * (pre[0]*r0 + pre[1]*r1),
//     and applies RMSNorm(branch, eps, gain + gain_bias) -> h[T][ld] directly without writing branch to global memory.
Status mhc_route_norm(backend::Stream& stream, uint16_t* res, const uint16_t* prev_branch_out, const float* weight,
                      const float* bias, float* state, const uint16_t* norm_gain, uint16_t* h_out, int tokens,
                      int width, int ld, int iterations, float pre_scale, float norm_eps, float norm_gain_bias);

// Merge branch_out[T][ld] back into 2-stream res[T][2][ld] in place using state[T][6]:
//   res_new[s][d] = mix[s,0]*res[0][d] + mix[s,1]*res[1][d] + post[s]*branch_out[d]
Status mhc_merge(backend::Stream& stream, uint16_t* res, const uint16_t* branch_out, const float* state,
                 int tokens, int width, int ld);

}  // namespace blocks
}  // namespace ts
