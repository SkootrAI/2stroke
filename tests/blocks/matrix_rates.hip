#include "matrix_rates.h"

#include <cstring>

#include "blocks/block_device.h"
#include "blocks/wmma_f16.h"
#include "blocks/wmma_tile.h"

namespace ts {
namespace blocks_test {
namespace {

namespace tile = blocks::tile;
namespace wmma16 = blocks::wmma16;

typedef float float8 __attribute__((ext_vector_type(8)));
typedef int int8v __attribute__((ext_vector_type(8)));
typedef int int2v __attribute__((ext_vector_type(2)));
typedef int int4v __attribute__((ext_vector_type(4)));

template <class V>
TS_DEVICE void keep(V& v) {
#if defined(__HIP_DEVICE_COMPILE__)
  __asm__ volatile("" : "+v"(v));
#else
  (void)v;
#endif
}

#if defined(TS_TILE_GFX12)
using Byte16 = int2v;  // a lane's bytes of an operand
TS_DEVICE float8 fp8(Byte16 a, Byte16 b, float8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c); }
TS_DEVICE int8v int8s(Byte16 a, Byte16 b, int8v c) { return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false); }
#elif defined(TS_TILE_GFX11)
using Byte16 = int4v;
TS_DEVICE float8 fp8(Byte16, Byte16, float8 c) { return c; }
TS_DEVICE int8v int8s(Byte16 a, Byte16 b, int8v c) { return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false); }
#else
using Byte16 = int2v;
TS_DEVICE float8 fp8(Byte16, Byte16, float8 c) { return c; }
TS_DEVICE int8v int8s(Byte16, Byte16, int8v c) { return c; }
#endif

constexpr int kAcc = 4, kRound = 4;  // four sums in turn, so a step does not wait for the one before; 16 tiles a turn of the loop

template <int R>
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) rate_kernel(int iters, uint32_t* sink) {
  const int lane = static_cast<int>(ts_lane());
  const uint32_t seed = static_cast<uint32_t>(lane * 0x01010101u);
  tile::Operand wa, wb;
  wmma16::Operand ha, hb;
  Byte16 ba, bb, bc;
  for (size_t i = 0; i < sizeof(wa) / 2; ++i) wa[i] = static_cast<short>(0x3c00 + (seed & 0x3ff)), wb[i] = static_cast<short>(0x3c00 + ((seed >> 8) & 0x3ff));
  for (size_t i = 0; i < sizeof(ha) / 2; ++i) ha[i] = static_cast<_Float16>(lane), hb[i] = static_cast<_Float16>(1);
  for (size_t i = 0; i < sizeof(ba) / 4; ++i) ba[i] = static_cast<int>(seed & 0x33333333u), bb[i] = 0x30303030, bc[i] = 0x10101010;
  keep(wa), keep(wb), keep(ha), keep(hb), keep(ba), keep(bb), keep(bc);
  float8 acc[kAcc];
  int8v iacc[kAcc];
  float8 scale = {1, 1, 1, 1, 1, 1, 1, 1};
  const float8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
  const int8v izero = {0, 0, 0, 0, 0, 0, 0, 0};
  keep(scale);
#pragma unroll
  for (int i = 0; i < kAcc; ++i) acc[i] = zero, iacc[i] = izero;
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int j = 0; j < kAcc * kRound; ++j) {
      const int k = j % kAcc;
      keep(ba), keep(bc);  // no step is the one before
      if (R == kBf16) acc[k] = tile::mul_add(wa, wb, acc[k]);
      if (R == kFp16) acc[k] = wmma16::mul_add(ha, hb, acc[k]);
      if (R == kFp8) acc[k] = fp8(ba, bb, acc[k]);
      if (R == kInt8) iacc[k] = int8s(ba, bb, iacc[k]);
      if (R == kFp8Scale || R == kFp8TwoScale) {
        float8 d = fp8(ba, bb, zero);
        if (R == kFp8TwoScale) d = fp8(bc, bb, d);
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[k][e] = fmaf(d[e], scale[e], acc[k][e]);
      }
      if (R == kInt8Scale || R == kInt8TwoScale) {
        int8v d = int8s(ba, bb, izero);
        if (R == kInt8TwoScale) {
#pragma unroll
          for (int e = 0; e < 8; ++e) d[e] = d[e] << 4;
          d = int8s(bc, bb, d);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[k][e] = fmaf(static_cast<float>(d[e]), scale[e], acc[k][e]);
      }
      keep(R == kInt8 ? reinterpret_cast<float8&>(iacc[k]) : acc[k]);
    }
  }
  uint32_t out = 0;
#pragma unroll
  for (int i = 0; i < kAcc; ++i)
#pragma unroll
    for (int e = 0; e < 8; ++e) out ^= __float_as_uint(acc[i][e]) ^ static_cast<uint32_t>(iacc[i][e]);
  if (out == 0x12345678u) sink[lane] = out;  // keeps the work
}

template <int R>
Status run(backend::Stream& s, int rate, int blocks, int iters, uint32_t* sink) {
  if (R == rate) return TS_LAUNCH((rate_kernel<R>), dim3(static_cast<unsigned>(blocks)), dim3(256), 0, s, iters, sink);
  if constexpr (R + 1 < kRates) return run<R + 1>(s, rate, blocks, iters, sink);
  return invalid_argument("matrix_rate: no kind %d", rate);
}

}  // namespace

bool rate_exists(const char* arch, int r) { return !std::strncmp(arch, "gfx12", 5) || (r != kFp8 && r != kFp8Scale && r != kFp8TwoScale); }

Status matrix_rate(backend::Stream& s, int rate, int blocks, int iters, uint32_t* sink) { return run<0>(s, rate, blocks, iters, sink); }

}  // namespace blocks_test
}  // namespace ts
