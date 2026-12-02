// SHA-256 (FIPS 180-4), written from the standard. Used for cache keys (e.g. the decoded pixels of an
// image in the prefix-cache key), not for anything that needs a secret.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace ts {

class Sha256 {
 public:
  using Digest = std::array<uint8_t, 32>;

  // kAuto: the CPU's SHA-256 instructions where it has them, else plain code. The digest is the same.
  enum class Impl { kAuto, kPlain, kCpu };
  explicit Sha256(Impl impl = Impl::kAuto);
  // Whether this CPU has the instructions and they gave the plain code's result when they were first asked for. kCpu
  // is plain code otherwise.
  static bool has_cpu_support();
  void update(const void* data, size_t n);
  // Pads and returns the digest; the object must not be updated afterwards.
  Digest finish();

  static Digest of(const void* data, size_t n);
  static std::string hex(const Digest& d);

 private:
  void (*blocks_)(uint32_t* state, const uint8_t* p, size_t n);  // n blocks of 64 bytes
  uint32_t h_[8];
  uint8_t buf_[64];
  size_t used_ = 0;
  uint64_t bytes_ = 0;
};

}  // namespace ts
