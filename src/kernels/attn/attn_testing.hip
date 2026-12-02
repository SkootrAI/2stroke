// Device-side test data for the attention tests and benchmarks (attn.h).
#include "backend/device_compat.h"
#include "kernels/attn/attn.h"
#include "kernels/attn/attn_common.h"

namespace ts {
namespace kernels {
namespace attn {
namespace {

using namespace ::ts::model;

TS_GLOBAL void TS_LAUNCH_BOUNDS(256)
    fill_proj_kernel(const int32_t* tok_row, const int32_t* tok_pos, const int32_t* row_seq, int rows, uint16_t* proj,
                     uint64_t seed) {
  const int t = static_cast<int>(blockIdx.x);
  const int b = tok_row[t];
  if (b < 0 || b >= rows) return;
  const int seq = row_seq[b];
  if (seq < 0) return;
  const int pos = tok_pos[t];
  uint16_t* row = proj + static_cast<size_t>(t) * kProjLd;
  for (int c = static_cast<int>(threadIdx.x); c < kProjLd; c += 256)
    row[c] = c < kProjVw + kDynTaps ? proj_test_value(seed + static_cast<uint64_t>(seq), pos, static_cast<uint32_t>(c))
                                    : static_cast<uint16_t>(0);
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) fill_kv_kernel(uint8_t* pool, int fp8, uint64_t elems, uint64_t seed) {
  for (uint64_t i = ts_global_x(); i < elems; i += ts_grid_stride_x()) {
    const uint64_t h = mix64(seed * 0x9e3779b97f4a7c15ull + i + 1);
    const float v = static_cast<float>(static_cast<int>(h % 2049u) - 1024) * (1.0f / 1024.0f);
    if (fp8) pool[i] = f32_to_e4m3(v);
    else reinterpret_cast<uint16_t*>(pool)[i] = f32_to_f16_bits(v);
  }
}

}  // namespace

Status fill_proj_test(backend::Stream& stream, const StepBatch& batch, uint16_t* proj, uint64_t seed) {
  if (!proj || !batch.tok_row || !batch.tok_pos || !batch.row_seq || batch.tokens <= 0)
    return invalid_argument("fill_proj_test: bad arguments");
  return TS_LAUNCH(fill_proj_kernel, dim3(static_cast<unsigned>(batch.tokens)), dim3(256), 0, stream, batch.tok_row,
                   batch.tok_pos, batch.row_seq, batch.rows, proj, seed);
}

Status fill_kv_random(backend::Stream& stream, void* pool, KvDType dtype, size_t blocks, uint64_t seed) {
  if (!pool || blocks == 0) return invalid_argument("fill_kv_random: bad arguments");
  const uint64_t elems = static_cast<uint64_t>(blocks) * kv_block_bytes(dtype) / kv_elem_bytes(dtype);
  const uint64_t grid64 = (elems + 255) / 256;
  const unsigned grid = static_cast<unsigned>(grid64 > 65535 ? 65535 : grid64);
  return TS_LAUNCH(fill_kv_kernel, dim3(grid), dim3(256), 0, stream, static_cast<uint8_t*>(pool),
                   dtype == KvDType::kFp8E4M3 ? 1 : 0, elems, seed);
}

}  // namespace attn
}  // namespace kernels
}  // namespace ts
