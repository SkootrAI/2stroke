// The router's top-8 selection, shared by moe::route (route.hip) and the fused decode router in
// experts_decode.hip. Include from .hip files in this directory only, after backend/device_compat.h.
#pragma once

#include <cstdint>

#include "blocks/inkling2/layout.h"

namespace ts {
namespace kernels {
namespace moe {
namespace dev {

// One wave: top-8 of s + bias over the 128 logits of token t (lower index wins exact ties), weights
// 8 s / (sum s + 1e-20) with the sum in ascending expert order; writes the token's dispatch row.
// Selection by rank: expert e is selected iff fewer than 8 experts beat it, where j beats e if
// key_j > key_e, or key_j == key_e and j < e. kbuf / sbuf: this wave's LDS scratch (128 + 8 floats).
TS_DEVICE void select_top8(const float* bias, int32_t* topk_expert, float* topk_weight, const float* lg, int t, bool live,
                            float* kbuf, float* sbuf) {
  const int lane = static_cast<int>(ts_lane());
  if (!live) {
    if (lane < model::kTopK) {
      topk_expert[t * model::kTopK + lane] = -1;
      topk_weight[t * model::kTopK + lane] = 0.0f;
    }
    return;
  }
  float s[4], key[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int e = lane + 32 * i;
    s[i] = 1.0f / (1.0f + expf(-lg[e]));
    key[i] = s[i] + bias[e];
    if (!(key[i] == key[i])) key[i] = -INFINITY;  // NaN never wins (and keeps the ranks a strict order)
    kbuf[e] = key[i];
  }
  __builtin_amdgcn_wave_barrier();
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
  int rank[4] = {0, 0, 0, 0};
#pragma unroll 2
  for (int j4 = 0; j4 < model::kExperts; j4 += 4) {
    const float4 kj = *reinterpret_cast<const float4*>(kbuf + j4);
    const float kv[4] = {kj.x, kj.y, kj.z, kj.w};
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int j = j4 + u;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int e = lane + 32 * i;
        rank[i] += (kv[u] > key[i] || (kv[u] == key[i] && j < e)) ? 1 : 0;
      }
    }
  }
  // Ascending position of each selected expert = selected experts with a lower index.
  uint32_t m[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) m[i] = static_cast<uint32_t>(__ballot(rank[i] < model::kTopK));
  const uint32_t below = (1u << lane) - 1u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if (rank[i] >= model::kTopK) continue;
    int pos = __popc(m[i] & below);
    for (int ii = 0; ii < i; ++ii) pos += __popc(m[ii]);
    sbuf[pos] = s[i];
    topk_expert[t * model::kTopK + pos] = lane + 32 * i;
  }
  __builtin_amdgcn_wave_barrier();
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
  float sum = 0.0f;
#pragma unroll
  for (int j = 0; j < model::kTopK; ++j) sum += sbuf[j];
  if (lane < model::kTopK) topk_weight[t * model::kTopK + lane] = model::kRouteScale * (sbuf[lane] / (sum + model::kRouteNormEps));
  __builtin_amdgcn_wave_barrier();  // kbuf / sbuf may be reused by the wave's next token
}

}  // namespace dev
}  // namespace moe
}  // namespace kernels
}  // namespace ts
