#include "weights/format.h"

#include <cstring>

namespace ts {
namespace weights {

size_t dtype_size(DType t) {
  switch (t) {
    case DType::kU8:
    case DType::kI8: return 1;
    case DType::kBF16:
    case DType::kF16: return 2;
    case DType::kF32: return 4;
  }
  return 0;
}

const char* dtype_name(DType t) {
  switch (t) {
    case DType::kU8: return "u8";
    case DType::kI8: return "i8";
    case DType::kBF16: return "bf16";
    case DType::kF16: return "f16";
    case DType::kF32: return "f32";
  }
  return "?";
}

const char* layout_name(Layout l) {
  switch (l) {
    case Layout::kPlain: return "plain";
    case Layout::kQ8Values: return "q8-values";
    case Layout::kQ8Scales: return "q8-scales";
    case Layout::kT16Nvfp4Codes: return "t16-nvfp4-codes";
    case Layout::kT16Nvfp4Scales: return "t16-nvfp4-scales";
    case Layout::kT16Mxfp8Codes: return "t16-mxfp8-codes";
    case Layout::kT16Mxfp8Scales: return "t16-mxfp8-scales";
  }
  return "?";
}

const char* dense_mode_name(DenseMode m) {
  switch (m) {
    case DenseMode::kQ8: return "q8";
    case DenseMode::kBF16: return "bf16";
    case DenseMode::kF16: return "f16";
    case DenseMode::kNvfp4: return "nvfp4";
  }
  return "?";
}

// ---- hash64 ------------------------------------------------------------------------------------
namespace {

constexpr uint64_t kM1 = 0x9e3779b97f4a7c15ull;  // odd multipliers (golden ratio and two primes)
constexpr uint64_t kM2 = 0xd6e8feb86659fd93ull;
constexpr uint64_t kM3 = 0xa0761d6478bd642full;

inline uint64_t load64(const uint8_t* p) {
  uint64_t v;
  std::memcpy(&v, p, 8);
  return v;  // little-endian hosts only (x86-64, the build host)
}

// A bijective 64-bit mixer (multiply, then fold the high half down).
inline uint64_t mix(uint64_t x) {
  x *= kM2;
  x ^= x >> 31;
  x *= kM3;
  x ^= x >> 29;
  return x;
}

}  // namespace

Hasher::Hasher(uint64_t seed) {
  for (int i = 0; i < 4; ++i) lane_[i] = seed ^ (kM1 * static_cast<uint64_t>(2 * i + 1));
}

void Hasher::stripe(const uint8_t* p) {
  for (int i = 0; i < 4; ++i) {
    uint64_t v = lane_[i] + load64(p + 8 * i);
    v *= kM1;
    v ^= v >> 32;
    lane_[i] = v;
  }
}

void Hasher::update(const void* data, size_t n) {
  const uint8_t* p = static_cast<const uint8_t*>(data);
  total_ += n;
  if (tail_n_ > 0) {
    const size_t take = n < 32 - tail_n_ ? n : 32 - tail_n_;
    std::memcpy(tail_ + tail_n_, p, take);
    tail_n_ += take;
    p += take;
    n -= take;
    if (tail_n_ < 32) return;
    stripe(tail_);
    tail_n_ = 0;
  }
  while (n >= 32) {
    stripe(p);
    p += 32;
    n -= 32;
  }
  if (n > 0) {
    std::memcpy(tail_, p, n);
    tail_n_ = n;
  }
}

uint64_t Hasher::finish() const {
  uint64_t h = mix(total_ ^ kM3);
  for (int i = 0; i < 4; ++i) h = (h ^ mix(lane_[i])) * kM1;
  uint8_t last[32] = {};
  std::memcpy(last, tail_, tail_n_);
  for (size_t i = 0; i < tail_n_; i += 8) h = (h ^ mix(load64(last + i) + i)) * kM1;
  return mix(h);
}

uint64_t hash64(const void* data, size_t n, uint64_t seed) {
  Hasher h(seed);
  h.update(data, n);
  return h.finish();
}

}  // namespace weights
}  // namespace ts
