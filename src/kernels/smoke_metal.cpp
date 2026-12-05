// Metal implementations of the smoke test kernels (src/kernels/smoke.h).
#include "kernels/smoke.h"

#include "backend/metal/metal_backend.h"

namespace ts {
namespace kernels {
namespace {

namespace mtl = backend::metal;

constexpr const char* kSmokeMsl = R"msl(
#include <metal_stdlib>
using namespace metal;

kernel void vector_add_k(device const float* a [[buffer(0)]],
                         device const float* b [[buffer(1)]],
                         device float* c [[buffer(2)]],
                         constant uint64_t& n [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
  if (uint64_t(i) < n) c[i] = a[i] + b[i];
}

struct RampArgs {
  uint64_t n;
  float value;
  float step;
};

kernel void fill_ramp_k(device float* dst [[buffer(0)]],
                        constant RampArgs& p [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
  if (uint64_t(i) < p.n) dst[i] = p.value + float(i) * p.step;
}

struct ReadSumArgs {
  uint64_t n4;
  uint32_t blocks;
};

kernel void read_sum_k(device const float4* src [[buffer(0)]],
                       device float* partials [[buffer(1)]],
                       constant ReadSumArgs& p [[buffer(2)]],
                       uint tid [[thread_position_in_threadgroup]],
                       uint bid [[threadgroup_position_in_grid]],
                       uint tg_size [[threads_per_threadgroup]]) {
  float acc = 0.0f;
  const uint64_t stride = uint64_t(p.blocks) * tg_size;
  for (uint64_t idx = uint64_t(bid) * tg_size + tid; idx < p.n4; idx += stride) {
    float4 v = src[idx];
    acc += v.x + v.y + v.z + v.w;
  }
  acc = simd_sum(acc);
  threadgroup float smem[32];
  const uint warp = tid >> 5;
  const uint lane = tid & 31;
  if (lane == 0) smem[warp] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (warp == 0) {
    const uint nwarps = tg_size >> 5;
    float s = lane < nwarps ? smem[lane] : 0.0f;
    s = simd_sum(s);
    if (lane == 0) partials[bid] = s;
  }
}

kernel void empty_k(uint i [[thread_position_in_grid]]) {
  (void)i;
}

struct ScaleBiasArgs {
  uint64_t n;
  float scale;
  float bias;
};

kernel void scale_bias_k(device float* x [[buffer(0)]],
                         constant ScaleBiasArgs& p [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
  if (uint64_t(i) < p.n) x[i] = fma(x[i], p.scale, p.bias);
}

inline uint16_t f32_to_bf16_rn(float f) {
  uint32_t u = as_type<uint32_t>(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x0040u);
  uint32_t r = 0x7fffu + ((u >> 16) & 1u);
  return uint16_t((u + r) >> 16);
}

inline float bf16_to_f32(uint16_t b) {
  return as_type<float>(uint32_t(b) << 16);
}

kernel void half_bf16_roundtrip_k(device const float* in [[buffer(0)]],
                                  device float* out_half [[buffer(1)]],
                                  device float* out_bf16 [[buffer(2)]],
                                  constant uint64_t& n [[buffer(3)]],
                                  uint i [[thread_position_in_grid]]) {
  if (uint64_t(i) < n) {
    float v = in[i];
    out_half[i] = float(half(v));
    out_bf16[i] = bf16_to_f32(f32_to_bf16_rn(v));
  }
}
)msl";

constexpr const char* kLib = "smoke_msl";

}  // namespace

Status vector_add(backend::Stream& stream, const float* a, const float* b, float* c, size_t n) {
  if (n == 0) return Status::ok();
  uint64_t n64 = n;
  mtl::BufferArg bufs[3] = {{0, a}, {1, b}, {2, c}};
  mtl::BytesArg bytes[1] = {{3, &n64, sizeof(n64)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kSmokeMsl;
  d.kernel_name = "vector_add_k";
  d.grid[0] = static_cast<uint32_t>(backend::div_up<size_t>(n, 256));
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 3;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(stream, d);
}

Status fill_ramp(backend::Stream& stream, float* dst, size_t n, float value, float step) {
  if (n == 0) return Status::ok();
  struct { uint64_t n; float value; float step; } args{n, value, step};
  mtl::BufferArg bufs[1] = {{0, dst}};
  mtl::BytesArg bytes[1] = {{1, &args, sizeof(args)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kSmokeMsl;
  d.kernel_name = "fill_ramp_k";
  d.grid[0] = static_cast<uint32_t>(backend::div_up<size_t>(n, 256));
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 1;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(stream, d);
}

uint32_t read_bandwidth_blocks(const backend::DeviceInfo& info) {
  return static_cast<uint32_t>(info.compute_units > 0 ? info.compute_units * 8 : 256);
}

Status read_sum(backend::Stream& stream, const float* src, size_t n, float* partials, uint32_t blocks) {
  if (n % 4 != 0 || blocks == 0) return invalid_argument("read_sum: bad n=%zu or blocks=%u", n, blocks);
  struct { uint64_t n4; uint32_t blocks; } args{n / 4, blocks};
  mtl::BufferArg bufs[2] = {{0, src}, {1, partials}};
  mtl::BytesArg bytes[1] = {{2, &args, sizeof(args)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kSmokeMsl;
  d.kernel_name = "read_sum_k";
  d.grid[0] = blocks;
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 2;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(stream, d);
}

Status empty_kernel(backend::Stream& stream) {
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kSmokeMsl;
  d.kernel_name = "empty_k";
  d.grid[0] = 1;
  d.tg[0] = 32;
  return mtl::dispatch(stream, d);
}

Status scale_bias(backend::Stream& stream, float* x, size_t n, float scale, float bias) {
  if (n == 0) return Status::ok();
  struct { uint64_t n; float scale; float bias; } args{n, scale, bias};
  mtl::BufferArg bufs[1] = {{0, x}};
  mtl::BytesArg bytes[1] = {{1, &args, sizeof(args)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kSmokeMsl;
  d.kernel_name = "scale_bias_k";
  d.grid[0] = static_cast<uint32_t>(backend::div_up<size_t>(n, 256));
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 1;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(stream, d);
}

Status half_bf16_roundtrip(backend::Stream& stream, const float* in, float* out_half, float* out_bf16, size_t n) {
  if (n == 0) return Status::ok();
  uint64_t n64 = n;
  mtl::BufferArg bufs[3] = {{0, in}, {1, out_half}, {2, out_bf16}};
  mtl::BytesArg bytes[1] = {{3, &n64, sizeof(n64)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kSmokeMsl;
  d.kernel_name = "half_bf16_roundtrip_k";
  d.grid[0] = static_cast<uint32_t>(backend::div_up<size_t>(n, 256));
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 3;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(stream, d);
}

}  // namespace kernels
}  // namespace ts
