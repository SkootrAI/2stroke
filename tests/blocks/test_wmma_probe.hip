// The probe's kernel: one wave, one WMMA step a case (test_wmma_probe.h).
#include "backend/device_compat.h"
#include "blocks/wmma_f16.h"
#include "test_wmma_probe_args.h"

namespace ts {
namespace wmma_probe {
namespace {

TS_GLOBAL void TS_LAUNCH_BOUNDS(32) probe_kernel(const uint16_t* cases, float* out) {
  using namespace blocks::wmma16;
  const int lane = static_cast<int>(ts_lane()), idx = lane & 15;
  const uint8_t* at = reinterpret_cast<const uint8_t*>(cases) + static_cast<size_t>(ts_block_x()) * kCaseBytes;
  const _Float16 *a = reinterpret_cast<const _Float16*>(at), *b = a + 256;
  const float* c = reinterpret_cast<const float*>(at + 1024);
  float8 acc;
#pragma unroll
  for (int e = 0; e < 8; ++e) acc[e] = c[result_row(lane, e) * 16 + idx];
  acc = mul_add(load(a + idx * 16, lane), load(b + idx * 16, lane), acc);
#pragma unroll
  for (int e = 0; e < 8; ++e) out[static_cast<size_t>(ts_block_x()) * 256 + result_row(lane, e) * 16 + idx] = acc[e];
}

}  // namespace

Status run_codes(backend::Stream& stream, const uint16_t* cases, float* out, int n) {
  return TS_LAUNCH(probe_kernel, dim3(static_cast<unsigned>(n)), dim3(32), 0, stream, cases, out);
}

}  // namespace wmma_probe
}  // namespace ts
