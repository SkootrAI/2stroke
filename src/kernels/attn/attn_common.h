// Pieces of the attention kernels that host and device code share: number-format conversions with
// one bit procedure on both sides, the decode split policy, and the deterministic test-data
// generator (so tests and benchmarks can make the same projection rows on the device and on the host
// without moving them over the link). Plain C++17; compiles as host C++ and as HIP.
#pragma once

#include <cstdint>
#include <cstring>

#if defined(__HIP__) || defined(__HIPCC__) || defined(__CUDACC__)
#define TS_ATTN_HD __host__ __device__ inline
#else
#define TS_ATTN_HD inline
#endif

namespace ts {
namespace kernels {
namespace attn {

TS_ATTN_HD uint32_t f32_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}
TS_ATTN_HD float bits_f32(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

// bf16 <-> float, round to nearest even (NaN stays NaN).
TS_ATTN_HD float bf16_bits_to_f32(uint16_t b) { return bits_f32(static_cast<uint32_t>(b) << 16); }
TS_ATTN_HD uint16_t f32_to_bf16_bits(float f) {
  uint32_t u = f32_bits(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x40u);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
TS_ATTN_HD float round_bf16(float f) { return bf16_bits_to_f32(f32_to_bf16_bits(f)); }

// FP8 E4M3 (e4m3fn: bias 7, no infinities, 0x7f / 0xff NaN, max 448). Encoding saturates to +-448
// and rounds to nearest even; NaN is not expected (keys and values are bounded) and maps to 448.
TS_ATTN_HD uint8_t f32_to_e4m3(float f) {
  const uint32_t u = f32_bits(f);
  const uint8_t sign = static_cast<uint8_t>((u >> 24) & 0x80u);
  const uint32_t a = u & 0x7fffffffu;
  uint32_t code;
  if (a >= 0x43e00000u) {  // >= 448 (and inf / NaN): saturate
    code = 0x7e;
  } else if (a < 0x3c800000u) {  // < 2^-6: subnormal range, step 2^-9
    // a * 512 is exact; round to nearest even with the 1.5 * 2^23 trick (exact for |x| < 2^22).
    const float x = bits_f32(a) * 512.0f;
    const float r = (x + 12582912.0f) - 12582912.0f;
    code = static_cast<uint32_t>(r);  // 0..8 (8 = smallest normal, which is code 0x08)
  } else {
    // Normal: keep 3 mantissa bits with round to nearest even, then rebias 127 -> 7.
    const uint32_t r = a + 0x7ffffu + ((a >> 20) & 1u);
    code = (r >> 20) - ((127u - 7u) << 3);
    if (code > 0x7eu) code = 0x7e;
  }
  return static_cast<uint8_t>(sign | code);
}
TS_ATTN_HD float e4m3_to_f32(uint8_t v) {
  const uint32_t e = (v >> 3) & 0xfu, m = v & 7u;
  float r;
  if (e == 0) {
    r = static_cast<float>(m) * (1.0f / 512.0f);
  } else {
    r = bits_f32(((e + 120u) << 23) | (m << 20));
  }
  return (v & 0x80u) ? -r : r;
}

// FP16 (IEEE binary16) from float, round to nearest even, for host references. Device code uses the
// hardware conversion, which rounds the same way.
TS_ATTN_HD uint16_t f32_to_f16_bits(float f) {
  const uint32_t u = f32_bits(f);
  const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
  const uint32_t a = u & 0x7fffffffu;
  if (a > 0x7f800000u) return static_cast<uint16_t>(sign | 0x7e00u);
  if (a >= 0x477ff000u) return static_cast<uint16_t>(sign | 0x7c00u);  // rounds to >= 65520: inf
  if (a < 0x38800000u) {  // below 2^-14: subnormal, step 2^-24
    const float x = bits_f32(a) * 16777216.0f;  // exact
    const float r = (x + 12582912.0f) - 12582912.0f;
    return static_cast<uint16_t>(sign | static_cast<uint16_t>(r));
  }
  const uint32_t r = a + 0xfffu + ((a >> 13) & 1u);
  return static_cast<uint16_t>(sign | ((r >> 13) - ((127u - 15u) << 10)));
}
TS_ATTN_HD float f16_bits_to_f32(uint16_t h) {
  const uint32_t e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
  float r;
  if (e == 0) {
    r = static_cast<float>(m) * (1.0f / 16777216.0f);
  } else if (e == 31) {
    r = bits_f32(m ? 0x7fc00000u : 0x7f800000u);
  } else {
    r = bits_f32(((e + 112u) << 23) | (m << 13));
  }
  return (h & 0x8000u) ? -r : r;
}

// ---- decode split-K policy -------------------------------------------------------------------------
// A decode workgroup handles one (batch row, kv head) and one split of at most kDecodeMaxChunk keys.
// Keys of a row are cut into splits of `chunk` keys starting at the row's first visible key; with more
// than one split the partial results go to the workspace and a combine kernel merges them in split
// order (deterministic).
constexpr int kDecodeMaxChunk = 1024;
constexpr int kDecodeMinChunk = 64;
constexpr int kPartFloats = 132;  // per (row, kv head, split, head): max, sum, 2 pad, o[128]

struct DecodeSplit {
  int chunk = kDecodeMaxChunk;
  int nsplit = 1;
};

// The policy, from host values only (batch rows and the bucket's largest visible key count), so a
// captured graph and its workspace stay valid for the bucket: splits of kDecodeMaxChunk keys. Measured
// on the R9700 (bench_attn chunks): smaller splits for small batches do not pay for the combine
// launch they need (about 4 us), so rows of up to 1024 keys (every local visit) are never split.
// chunk_override (multiple of 16, kDecodeMinChunk..kDecodeMaxChunk) is for benchmarks and tests.
TS_ATTN_HD DecodeSplit decode_split(int rows, int max_keys, int chunk_override = 0) {
  (void)rows;
  DecodeSplit s;
  if (max_keys < 1) max_keys = 1;
  s.chunk = chunk_override > 0 ? chunk_override : kDecodeMaxChunk;
  s.nsplit = (max_keys + s.chunk - 1) / s.chunk;
  return s;
}

// ---- deterministic test data ------------------------------------------------------------------------
// Value of element (seed, row, col): an integer in [-m, m] times 2^-e, rounded to bf16. Exact float
// arithmetic, so host and device agree bit for bit.
TS_ATTN_HD uint64_t mix64(uint64_t z) {
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}
TS_ATTN_HD uint16_t test_value_bf16(uint64_t seed, uint64_t row, uint32_t col, uint32_t m, int e) {
  const uint64_t h = mix64(seed * 0x9e3779b97f4a7c15ull + row * 0x632be59bd9b4e019ull + col + 1);
  const int k = static_cast<int>(h % (2ull * m + 1ull)) - static_cast<int>(m);
  const float scale = bits_f32(static_cast<uint32_t>(127 - e) << 23);  // 2^-e, 0 <= e < 127
  return f32_to_bf16_bits(static_cast<float>(k) * scale);
}

// Column ranges of a projection row (layout.h 3.1) and the test distribution used in each. The
// amplitude depends on the head so that every L2 clip is active on some heads and not on others:
//   q: heads h % 4 = 0, 1 have norms of about 17 and 20 (unclipped), h % 4 = 2, 3 about 24 and 27 (clipped
//      at 22.63);
//   k: odd kv heads get 5x the amplitude (local key norms about 45, global about 30: clipped); even kv
//      heads about 9 / 6 (unclipped);
//   relative states: norms of about 7.4 +- 1.2 against the clip at 8.0.
struct TestRange {
  uint32_t m;
  int e;
};
TS_ATTN_HD TestRange proj_test_range(uint32_t col) {
  if (col < 3072) return {640u + 160u * ((col / 128) % 4), 8};  // q_raw: [-2.5, 2.5] .. [-4.4, 4.4]
  if (col < 6144) return {1024, 8};   // gate pre-activation: [-4, 4]
  if (col < 6528) return {800, 8};    // relative states: [-3.1, 3.1]
  if (col < 6560) return {768, 8};    // sink logits: [-3, 3]
  if (col < 7584) return {((col - 6560) / 128) % 2 ? 2560u : 512u, 8};  // k_lin: [-2, 2] or [-10, 10]
  if (col < 7616) return {256, 9};    // dynamic k taps: [-0.5, 0.5]
  if (col < 8640) return {512, 8};    // v_lin
  return {256, 9};                    // dynamic v taps
}
// Projection element (sequence seed, absolute position, column).
TS_ATTN_HD uint16_t proj_test_value(uint64_t seed, int64_t pos, uint32_t col) {
  const TestRange r = proj_test_range(col);
  return test_value_bf16(seed, static_cast<uint64_t>(pos), col, r.m, r.e);
}

}  // namespace attn
}  // namespace kernels
}  // namespace ts
