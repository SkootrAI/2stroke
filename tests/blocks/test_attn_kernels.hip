#include "backend/device_compat.h"
#include "test_attn_kernels.h"

namespace ts {
namespace attn_rig {
namespace {

TS_GLOBAL void fill_kernel(uint16_t* pool, size_t n, const uint16_t* lut) {
  const size_t b = blockIdx.x;
  for (size_t i = threadIdx.x; i < n; i += blockDim.x) pool[b * n + i] = lut[pool_lut_index(b, i, n)];
}

TS_GLOBAL void clear_kernel(uint32_t* mask, int n) {
  const uint64_t i = ts_global_x();
  if (i < static_cast<uint64_t>(n)) mask[i] = 0;
}

TS_GLOBAL void diff_kernel(const uint16_t* pool, const uint16_t* shadow, size_t n, uint32_t* mask) {
  const size_t b = blockIdx.x;
  bool d = false;
  for (size_t i = threadIdx.x; i < n; i += blockDim.x) d |= pool[b * n + i] != shadow[b * n + i];
  if (d) atomicOr(&mask[b], 1u);
}

TS_GLOBAL void table_kernel(const int32_t* a, const int32_t* c, int n, uint32_t* mask) {
  const uint64_t i = ts_global_x();
  if (i < static_cast<uint64_t>(n) && a[i] != c[i]) atomicOr(&mask[0], 0x80000000u);
}

unsigned groups(size_t n) { return static_cast<unsigned>((n + 255) / 256); }

}  // namespace

Status pool_fill(backend::Stream& stream, uint16_t* pool, size_t block_elems, int num_blocks, const uint16_t* lut) {
  return TS_LAUNCH(fill_kernel, dim3(static_cast<unsigned>(num_blocks)), dim3(256), 0, stream, pool, block_elems, lut);
}

Status pool_diff(backend::Stream& stream, const uint16_t* pool, const uint16_t* shadow, size_t block_elems, int num_blocks,
                 const int32_t* table, const int32_t* table2, int table_len, uint32_t* mask) {
  TS_RETURN_IF_ERROR(TS_LAUNCH(clear_kernel, dim3(groups(static_cast<size_t>(num_blocks))), dim3(256), 0, stream, mask, num_blocks));
  TS_RETURN_IF_ERROR(TS_LAUNCH(diff_kernel, dim3(static_cast<unsigned>(num_blocks)), dim3(256), 0, stream, pool, shadow, block_elems, mask));
  return TS_LAUNCH(table_kernel, dim3(groups(static_cast<size_t>(table_len))), dim3(256), 0, stream, table, table2, table_len, mask);
}

}  // namespace attn_rig
}  // namespace ts
