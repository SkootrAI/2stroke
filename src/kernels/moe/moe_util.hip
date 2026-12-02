// Device-side random expert data for tests and benchmarks (moe.h fill_random_experts).
#include "backend/device_compat.h"
#include "kernels/moe/moe.h"

namespace ts {
namespace kernels {
namespace moe {
namespace {

constexpr int kBlock = 256;

TS_DEVICE uint64_t hash_index(uint64_t seed, uint64_t i) {
  uint64_t z = seed + 0x9e3779b97f4a7c15ull * (i + 1);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

// kind 0: NVFP4 codes (any byte), 1: MXFP8 codes (no NaN), 2: E4M3 block scales (exponent 4..10,
// positive), 3: UE8M0 scales (119..125).
TS_GLOBAL void TS_LAUNCH_BOUNDS(kBlock) fill_kernel(uint8_t* dst, uint64_t bytes, uint64_t seed, int kind) {
  for (uint64_t i = ts_global_x(); i < bytes; i += ts_grid_stride_x()) {
    const uint32_t v = static_cast<uint32_t>(hash_index(seed, i) >> 24);
    uint8_t b = static_cast<uint8_t>(v);
    if (kind == 1 && (b & 0x7f) == 0x7f) b = static_cast<uint8_t>(b - 1);
    if (kind == 2) b = static_cast<uint8_t>(((4 + (v % 7u)) << 3) | ((v >> 8) & 7u));
    if (kind == 3) b = static_cast<uint8_t>(119 + (v % 7u));
    dst[i] = b;
  }
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(kBlock) fill_gs_kernel(float* dst, int n, uint64_t seed) {
  const int i = static_cast<int>(ts_global_x());
  if (i < n) dst[i] = (0.5f + 0.5f * static_cast<float>(hash_index(seed, i) >> 40) * (1.0f / 16777216.0f)) * (1.0f / 1024.0f);
}

int grid_for(uint64_t n) {
  const uint64_t b = (n + kBlock - 1) / kBlock;
  return static_cast<int>(b < 4096 ? (b > 0 ? b : 1) : 4096);
}

}  // namespace

Status fill_random_experts(backend::Stream& stream, const model::ExpertMatrix& m, int experts, uint64_t seed) {
  if (!m.codes || !m.scales || experts <= 0) return invalid_argument("fill_random_experts: bad matrix");
  const bool nv = m.format == model::ExpertFormat::kNvfp4;
  if (nv && !m.gscale) return invalid_argument("fill_random_experts: NVFP4 needs gscale");
  const uint64_t cb = static_cast<uint64_t>(m.code_plane()) * experts;
  const uint64_t sb = static_cast<uint64_t>(m.scale_plane()) * experts;
  Status st = TS_LAUNCH(fill_kernel, dim3(grid_for(cb)), dim3(kBlock), 0, stream, const_cast<uint8_t*>(m.codes), cb, seed,
                        nv ? 0 : 1);
  if (!st.is_ok()) return st;
  st = TS_LAUNCH(fill_kernel, dim3(grid_for(sb)), dim3(kBlock), 0, stream, const_cast<uint8_t*>(m.scales), sb, seed ^ 0x5555u,
                 nv ? 2 : 3);
  if (!st.is_ok() || !nv) return st;
  return TS_LAUNCH(fill_gs_kernel, dim3(grid_for(experts)), dim3(kBlock), 0, stream, const_cast<float*>(m.gscale), experts,
                   seed ^ 0xaaaau);
}

}  // namespace moe
}  // namespace kernels
}  // namespace ts
