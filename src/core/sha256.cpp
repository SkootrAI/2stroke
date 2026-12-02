// SHA-256 (core/sha256.h), FIPS 180-4 sections 4.1.2, 4.2.2, 5.1.1, 5.3.3 and 6.2.
#include "core/sha256.h"

#include <algorithm>
#include <cstring>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define TS_SHA_X86 1
#include <cpuid.h>
#include <immintrin.h>
#elif defined(__aarch64__) && defined(__linux__)
#define TS_SHA_ARM 1
#include <arm_neon.h>
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

namespace ts {

namespace {

// FIPS 180-4 4.2.2: the first 32 bits of the fractional parts of the cube roots of the first 64 primes.
const uint32_t kK[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

inline uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

// The plain form (6.2.2).
void blocks_plain(uint32_t* st, const uint8_t* p, size_t n) {
  for (; n > 0; --n, p += 64) {
    uint32_t w[64];
    for (int t = 0; t < 16; ++t)
      w[t] = (uint32_t(p[4 * t]) << 24) | (uint32_t(p[4 * t + 1]) << 16) | (uint32_t(p[4 * t + 2]) << 8) | uint32_t(p[4 * t + 3]);
    for (int t = 16; t < 64; ++t) {
      const uint32_t s0 = rotr(w[t - 15], 7) ^ rotr(w[t - 15], 18) ^ (w[t - 15] >> 3);
      const uint32_t s1 = rotr(w[t - 2], 17) ^ rotr(w[t - 2], 19) ^ (w[t - 2] >> 10);
      w[t] = w[t - 16] + s0 + w[t - 7] + s1;
    }
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3], e = st[4], f = st[5], g = st[6], h = st[7];
    for (int t = 0; t < 64; ++t) {
      const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const uint32_t ch = (e & f) ^ (~e & g);
      const uint32_t t1 = h + S1 + ch + kK[t] + w[t];
      const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t t2 = S0 + maj;
      h = g;
      g = f;
      f = e;
      e = d + t1;
      d = c;
      c = b;
      b = a;
      a = t1 + t2;
    }
    st[0] += a;
    st[1] += b;
    st[2] += c;
    st[3] += d;
    st[4] += e;
    st[5] += f;
    st[6] += g;
    st[7] += h;
  }
}

#if TS_SHA_X86
// AMD64 Architecture Programmer's Manual volume 4, SHA256RNDS2, SHA256MSG1 and SHA256MSG2. A register holds A, B, E, F or
// C, D, G, H, the first letter in the high lane.
__attribute__((target("sha,sse4.1,ssse3"))) void blocks_cpu(uint32_t* st, const uint8_t* p, size_t n) {
  const __m128i swap = _mm_set_epi8(12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3);
  __m128i abef = _mm_set_epi32(static_cast<int>(st[0]), static_cast<int>(st[1]), static_cast<int>(st[4]), static_cast<int>(st[5]));
  __m128i cdgh = _mm_set_epi32(static_cast<int>(st[2]), static_cast<int>(st[3]), static_cast<int>(st[6]), static_cast<int>(st[7]));
  for (; n > 0; --n, p += 64) {
    const __m128i abef0 = abef, cdgh0 = cdgh;
    __m128i w[4];
    for (int i = 0; i < 4; ++i) w[i] = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16 * i)), swap);
    for (int i = 0; i < 16; ++i) {
      if (i >= 4) {
        // w[i % 4] holds the four words of 16 rounds ago; the others follow in order.
        const __m128i w9 = _mm_alignr_epi8(w[(i + 3) & 3], w[(i + 2) & 3], 4);  // words t-7 .. t-4
        w[i & 3] = _mm_sha256msg2_epu32(_mm_add_epi32(_mm_sha256msg1_epu32(w[i & 3], w[(i + 1) & 3]), w9), w[(i + 3) & 3]);
      }
      const __m128i wk = _mm_add_epi32(w[i & 3], _mm_loadu_si128(reinterpret_cast<const __m128i*>(kK + 4 * i)));
      cdgh = _mm_sha256rnds2_epu32(cdgh, abef, wk);
      abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32(wk, 0x0E));
    }
    abef = _mm_add_epi32(abef, abef0);
    cdgh = _mm_add_epi32(cdgh, cdgh0);
  }
  st[0] = static_cast<uint32_t>(_mm_extract_epi32(abef, 3));
  st[1] = static_cast<uint32_t>(_mm_extract_epi32(abef, 2));
  st[4] = static_cast<uint32_t>(_mm_extract_epi32(abef, 1));
  st[5] = static_cast<uint32_t>(_mm_extract_epi32(abef, 0));
  st[2] = static_cast<uint32_t>(_mm_extract_epi32(cdgh, 3));
  st[3] = static_cast<uint32_t>(_mm_extract_epi32(cdgh, 2));
  st[6] = static_cast<uint32_t>(_mm_extract_epi32(cdgh, 1));
  st[7] = static_cast<uint32_t>(_mm_extract_epi32(cdgh, 0));
}
bool cpu_has() {
  unsigned a = 0, b = 0, c = 0, d = 0;
  if (!__get_cpuid(1, &a, &b, &c, &d) || !(c & (1u << 9)) || !(c & (1u << 19))) return false;  // SSSE3, SSE4.1
  return __get_cpuid_count(7, 0, &a, &b, &c, &d) && (b & (1u << 29));                          // SHA
}
#elif TS_SHA_ARM
// Arm C Language Extensions, the SHA-256 intrinsics.
__attribute__((target("+sha2"))) void blocks_cpu(uint32_t* st, const uint8_t* p, size_t n) {
  uint32x4_t abcd = vld1q_u32(st), efgh = vld1q_u32(st + 4);
  for (; n > 0; --n, p += 64) {
    const uint32x4_t abcd0 = abcd, efgh0 = efgh;
    uint32x4_t w[4];
    for (int i = 0; i < 4; ++i) w[i] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p + 16 * i)));
    for (int i = 0; i < 16; ++i) {
      if (i >= 4) w[i & 3] = vsha256su1q_u32(vsha256su0q_u32(w[i & 3], w[(i + 1) & 3]), w[(i + 2) & 3], w[(i + 3) & 3]);
      const uint32x4_t wk = vaddq_u32(w[i & 3], vld1q_u32(kK + 4 * i));
      const uint32x4_t before = abcd;
      abcd = vsha256hq_u32(abcd, efgh, wk);
      efgh = vsha256h2q_u32(efgh, before, wk);
    }
    abcd = vaddq_u32(abcd, abcd0);
    efgh = vaddq_u32(efgh, efgh0);
  }
  vst1q_u32(st, abcd);
  vst1q_u32(st + 4, efgh);
}
bool cpu_has() { return (::getauxval(AT_HWCAP) & HWCAP_SHA2) != 0; }
#else
void blocks_cpu(uint32_t* st, const uint8_t* p, size_t n) { blocks_plain(st, p, n); }
bool cpu_has() { return false; }
#endif

// FIPS 180-4 5.3.3: the first 32 bits of the fractional parts of the square roots of the first 8 primes.
const uint32_t kH0[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};

// The instructions must give what the plain code gives, on this CPU, before they are used.
bool cpu_works() {
  if (!cpu_has()) return false;
  uint8_t data[256];
  for (int i = 0; i < 256; ++i) data[i] = static_cast<uint8_t>(i * 167 + 13);
  uint32_t a[8], b[8];
  std::memcpy(a, kH0, sizeof a);
  std::memcpy(b, kH0, sizeof b);
  blocks_plain(a, data, 4);
  blocks_cpu(b, data, 4);
  return std::memcmp(a, b, sizeof a) == 0;
}

}  // namespace

bool Sha256::has_cpu_support() {
  static const bool works = cpu_works();
  return works;
}

Sha256::Sha256(Impl impl) : blocks_(impl != Impl::kPlain && has_cpu_support() ? blocks_cpu : blocks_plain) {
  std::memcpy(h_, kH0, sizeof(h_));
}

void Sha256::update(const void* data, size_t n) {
  const uint8_t* p = static_cast<const uint8_t*>(data);
  bytes_ += n;
  if (used_ > 0) {
    const size_t take = std::min(n, sizeof(buf_) - used_);
    std::memcpy(buf_ + used_, p, take);
    used_ += take;
    p += take;
    n -= take;
    if (used_ < sizeof(buf_)) return;
    blocks_(h_, buf_, 1);
    used_ = 0;
  }
  if (const size_t whole = n / 64) {
    blocks_(h_, p, whole);
    p += whole * 64;
    n -= whole * 64;
  }
  if (n > 0) {
    std::memcpy(buf_, p, n);
    used_ = n;
  }
}

Sha256::Digest Sha256::finish() {
  // FIPS 180-4 5.1.1: a 1 bit, zeros to 448 mod 512 bits, then the message length in bits (big-endian).
  const uint64_t bits = bytes_ * 8;
  const uint8_t one = 0x80;
  update(&one, 1);
  const uint8_t zero[64] = {};
  update(zero, (used_ <= 56 ? 56 - used_ : 120 - used_));
  uint8_t len[8];
  for (int i = 0; i < 8; ++i) len[i] = static_cast<uint8_t>(bits >> (56 - 8 * i));
  update(len, 8);
  Digest d;
  for (int i = 0; i < 8; ++i)
    for (int j = 0; j < 4; ++j) d[4 * i + j] = static_cast<uint8_t>(h_[i] >> (24 - 8 * j));
  return d;
}

Sha256::Digest Sha256::of(const void* data, size_t n) {
  Sha256 s;
  s.update(data, n);
  return s.finish();
}

std::string Sha256::hex(const Digest& d) {
  static const char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(64);
  for (uint8_t b : d) {
    out += kHex[b >> 4];
    out += kHex[b & 15];
  }
  return out;
}

}  // namespace ts
