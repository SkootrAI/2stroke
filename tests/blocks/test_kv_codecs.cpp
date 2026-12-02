// The compressed KV formats (blocks/kv_codecs.h) against an independent reference written from the definitions (FP64 and
// search over all codes, no bit tricks), and their properties: ranges, exact products, append without rewriting,
// refusals, bytes per token.
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <vector>

#include "blocks/kv_codecs.h"
#include "core/test.h"

using namespace ts;
using namespace ts::blocks;

namespace {

// ---- the reference -----------------------------------------------------------------------------------------------

// An unsigned 8-bit float with 3 mantissa bits, by its definition.
double m3(int code, int bias) {
  const int field = code / 8, m = code % 8;
  return field == 0 ? std::ldexp(m / 8.0, 1 - bias) : std::ldexp(1.0 + m / 8.0, field - bias);
}
double e2m1(int c) {
  static const double v[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
  return c & 8 ? -v[c & 7] : v[c & 7];
}
// The nearest of value(0..n-1) (increasing), ties to the even code.
int nearest(double x, int n, const std::function<double(int)>& value) {
  int best = 0;
  for (int c = 1; c < n; ++c) {
    const double a = std::fabs(value(c) - x), b = std::fabs(value(best) - x);
    if (a < b || (a == b && c % 2 == 0)) best = c;
  }
  return best;
}
// Nearest integer, ties to even, in FP64.
double round_even(double x) { return std::nearbyint(x); }

struct Ref {
  std::vector<float> out;
  std::vector<int> codes, bytes;
  float s = 0;
};
float max_of(const float* x, int n) {
  float m = 0;
  for (int i = 0; i < n; ++i) m = std::max(m, std::fabs(x[i]));
  return m;
}
Ref ref_int8(const std::vector<float>& x) {
  Ref r;
  r.s = max_of(x.data(), static_cast<int>(x.size())) / 127.0f;
  if (r.s < FLT_MIN) r.s = 0;
  for (float v : x) {
    const float ratio = r.s == 0 ? 0.0f : v / r.s;  // the definition divides in FP32
    const int q = static_cast<int>(std::max(-127.0, std::min(127.0, round_even(ratio))));
    r.codes.push_back(q);
    r.out.push_back(r.s * static_cast<float>(q));
  }
  return r;
}
Ref ref_int4(const std::vector<float>& x) {
  Ref r;
  for (size_t at = 0; at < x.size(); at += 32) {
    const float want = max_of(&x[at], 32) / 7.0f;
    const int b = nearest(want, 256, [](int c) { return m3(c, 19); });
    const float scale = static_cast<float>(m3(b, 19));
    r.bytes.push_back(b);
    for (size_t i = at; i < at + 32; ++i) {
      const float ratio = scale == 0 ? 0.0f : x[i] / scale;
      const int q = static_cast<int>(std::max(-7.0, std::min(7.0, round_even(ratio))));
      r.codes.push_back(q);
      r.out.push_back(static_cast<float>(q * static_cast<double>(scale)));
    }
  }
  return r;
}
Ref ref_nvfp4(const std::vector<float>& x) {
  Ref r;
  r.s = max_of(x.data(), static_cast<int>(x.size())) * (1.0f / 2688.0f);
  if (r.s < FLT_MIN) r.s = 0;
  for (size_t at = 0; at < x.size(); at += 16) {
    const float want = r.s == 0 ? 0.0f : max_of(&x[at], 16) / (6.0f * r.s);
    const int b = nearest(want, 127, [](int c) { return m3(c, 7); });
    const float scale = static_cast<float>(m3(b, 7)) * r.s;
    r.bytes.push_back(b);
    for (size_t i = at; i < at + 16; ++i) {
      const float ratio = scale == 0 ? 0.0f : std::fabs(x[i]) / scale;
      const int c = nearest(ratio, 8, e2m1) | (std::signbit(x[i]) ? 8 : 0);
      r.codes.push_back(c);
      r.out.push_back(static_cast<float>(e2m1(c) * m3(b, 7)) * r.s);
    }
  }
  return r;
}

// ---- inputs --------------------------------------------------------------------------------------------------------

std::vector<std::vector<float>> inputs(int d) {
  std::mt19937 rng(11);
  std::normal_distribution<float> normal;
  std::vector<std::vector<float>> all;
  auto add = [&](const std::function<float(int)>& f) {
    std::vector<float> v;
    for (int i = 0; i < d; ++i) v.push_back(f(i));
    all.push_back(v);
  };
  add([](int) { return 0.0f; });
  add([](int i) { return i % 2 ? -0.0f : 0.0f; });
  for (float scale : {1e-30f, 1e-6f, 1e-3f, 0.1f, 1.0f, 30.0f, 900.0f, 5000.0f})
    for (int k = 0; k < 40; ++k) add([&](int) { return normal(rng) * scale * 0.2f; });
  // Outliers, as keys have.
  for (int k = 0; k < 60; ++k) {
    const int at = static_cast<int>(rng() % static_cast<unsigned>(d));
    add([&](int i) { return normal(rng) * (i == at ? 40.0f : 1.0f); });
  }
  add([&](int i) { return i == 5 ? 53760.0f : 1.0f; });
  add([&](int i) { return i == d - 1 ? -65504.0f / 2 : 1e-8f; });
  add([&](int i) { return i == 0 ? 1.0f : 1e-20f; });
  add([](int i) { return static_cast<float>(i - 64) * 0.5f; });  // exact ties
  add([](int i) { return (i % 2 ? -1.0f : 1.0f) * FLT_MIN * 100; });
  add([](int i) { return i == 3 ? FLT_MIN / 4 : 0.0f; });
  return all;
}

bool same_bits(float a, float b) { return std::memcmp(&a, &b, 4) == 0; }

template <class Codec>
std::vector<uint8_t> block_of(int G, int d) {
  return std::vector<uint8_t>(Codec::block_bytes(G, d), 0xa5);
}

template <class Codec>
int code_at(const std::vector<uint8_t>& b, int G, int d, bool is_v, int g, int slot, int i) {
  const uint8_t* p = b.data() + Codec::group_offset(G, d, is_v, g, slot);
  if (Codec::kCodec == kKvInt8) return static_cast<int8_t>(p[i]);
  const int c = (p[i / 2] >> (4 * (i % 2))) & 15;
  return Codec::kCodec == kKvInt4 ? (c >= 8 ? c - 16 : c) : c;
}

template <class Codec>
void against_reference(const std::function<Ref(const std::vector<float>&)>& reference) {
  for (int d : {32, 64, 128, 256})
    for (const std::vector<float>& x : inputs(d)) {
      const int G = 3;
      std::vector<uint8_t> block = block_of<Codec>(G, d);
      REQUIRE(Codec::encode_group(x.data(), block.data(), G, d, true, 2, 9) == kKvEncodeOk);
      const Ref r = reference(x);
      std::vector<float> out(static_cast<size_t>(d));
      Codec::decode_group(block.data(), G, d, true, 2, 9, out.data());
      for (int i = 0; i < d; ++i) {
        const int c = code_at<Codec>(block, G, d, true, 2, 9, i);
        if (c != r.codes[static_cast<size_t>(i)])
          return test::report_failure(__FILE__, __LINE__, "code " + std::to_string(c) + " vs " + std::to_string(r.codes[static_cast<size_t>(i)]));
        // -0 and 0 are the same stored value times the scale; compare as numbers.
        if (!(out[static_cast<size_t>(i)] == r.out[static_cast<size_t>(i)]))
          return test::report_failure(__FILE__, __LINE__, "value " + std::to_string(out[static_cast<size_t>(i)]));
      }
      if (Codec::kGroupScales) CHECK(same_bits(Codec::group_scale(block.data(), G, d, true, 2, 9), r.s));
    }
}

}  // namespace

// ---- the small numbers ---------------------------------------------------------------------------------------------

TEST(kv_codec_scale_bytes) {
  for (int b = 0; b < 256; ++b) {
    CHECK_EQ(static_cast<double>(kv_e5m3_decode(static_cast<uint32_t>(b))), m3(b, 19));
    CHECK_EQ(kv_e5m3_encode(kv_e5m3_decode(static_cast<uint32_t>(b))), static_cast<uint32_t>(b));
  }
  for (int b = 0; b < 127; ++b) {
    CHECK_EQ(static_cast<double>(kv_e4m3_decode(static_cast<uint32_t>(b))), m3(b, 7));
    CHECK_EQ(kv_e4m3_encode(kv_e4m3_decode(static_cast<uint32_t>(b))), static_cast<uint32_t>(b));
  }
  CHECK_EQ(kv_e5m3_decode(255), 7680.0f);
  CHECK_EQ(kv_e5m3_decode(1), std::ldexp(1.0f, -21));
  CHECK_EQ(kv_e4m3_decode(0x7e), 448.0f);
  CHECK_EQ(kv_e4m3_decode(1), std::ldexp(1.0f, -9));
  CHECK_EQ(kv_e4m3_encode(1e9f), 0x7eu);  // saturates
  // Midpoints, their neighbours and random values: the nearest, ties to even.
  std::mt19937 rng(5);
  auto check = [&](float v) {
    if (v <= 7680.0f) CHECK_EQ(kv_e5m3_encode(v), static_cast<uint32_t>(nearest(v, 256, [](int c) { return m3(c, 19); })));
    CHECK_EQ(kv_e4m3_encode(v), static_cast<uint32_t>(nearest(v, 127, [](int c) { return m3(c, 7); })));
  };
  for (int b = 0; b + 1 < 256; ++b)
    for (int bias : {19, 7}) {
      if (bias == 7 && b + 1 >= 127) continue;
      const float mid = static_cast<float>((m3(b, bias) + m3(b + 1, bias)) / 2);
      for (float v : {mid, std::nextafter(mid, 0.0f), std::nextafter(mid, 1e9f)}) check(v);
    }
  for (int k = 0; k < 20000; ++k) check(std::ldexp(1.0f + static_cast<float>(rng() % 8388608) / 8388608.0f, static_cast<int>(rng() % 40) - 28));
  for (float v : {0.0f, FLT_MIN, FLT_TRUE_MIN, 1e-12f}) check(v);
}

TEST(kv_codec_e2m1) {
  for (uint32_t c = 0; c < 16; ++c) CHECK_EQ(static_cast<double>(kv_e2m1_decode(c)), e2m1(static_cast<int>(c)));
  for (int k = 0; k <= 8000; ++k) {
    const float a = static_cast<float>(k) / 1000.0f;
    CHECK_EQ(kv_e2m1_encode(a), static_cast<uint32_t>(nearest(a, 8, e2m1)));
  }
  for (float tie : {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f})
    for (float a : {tie, std::nextafter(tie, 0.0f), std::nextafter(tie, 9.0f)})
      CHECK_EQ(kv_e2m1_encode(a), static_cast<uint32_t>(nearest(a, 8, e2m1)));
  CHECK_EQ(kv_e2m1_encode(1e30f), 7u);
}

// The product of a code and its scale byte is exact in FP16, which the kernel interface of kv.h wants.
TEST(kv_codec_products_are_exact_in_fp16) {
  auto fp16 = [](double v) {
    if (v == 0) return true;
    v = std::fabs(v);
    if (v > 65504.0) return false;
    int e = 0;
    (void)std::frexp(v, &e);
    const double step = std::ldexp(1.0, std::max(e - 11, -24));
    return v / step == std::floor(v / step);
  };
  for (int b = 0; b < 256; ++b)
    for (uint32_t c = 0; c < 16; ++c) {
      if (c == 8) continue;  // never written
      const double v = static_cast<double>(KvInt4::value(c)) * m3(b, 19);
      CHECK(fp16(v));
      CHECK_EQ(static_cast<double>(KvInt4::value(c) * kv_e5m3_decode(static_cast<uint32_t>(b))), v);
    }
  for (int b = 0; b < 127; ++b)
    for (uint32_t c = 0; c < 16; ++c) CHECK(fp16(e2m1(static_cast<int>(c)) * m3(b, 7)));
  for (int q = -127; q <= 127; ++q) CHECK(fp16(q));
}

// ---- against the reference -------------------------------------------------------------------------------------------

TEST(kv_codec_int8_reference) { against_reference<KvInt8>(ref_int8); }
TEST(kv_codec_int4_reference) { against_reference<KvInt4>(ref_int4); }
TEST(kv_codec_nvfp4_reference) { against_reference<KvNvfp4>(ref_nvfp4); }

// How far a stored value can be from the input.
TEST(kv_codec_error_bounds) {
  for (const std::vector<float>& x : inputs(128)) {
    const float max = max_of(x.data(), 128);
    if (max < 1e-25f) continue;
    std::vector<float> out(128);
    std::vector<uint8_t> b = block_of<KvInt8>(1, 128);
    REQUIRE(KvInt8::encode_group(x.data(), b.data(), 1, 128, false, 0, 0) == kKvEncodeOk);
    KvInt8::decode_group(b.data(), 1, 128, false, 0, 0, out.data());
    for (int i = 0; i < 128; ++i) CHECK_LE(std::fabs(double(out[i]) - x[i]), max / 254.0 * (1 + 1e-4));
    b = block_of<KvInt4>(1, 128);
    if (KvInt4::encode_group(x.data(), b.data(), 1, 128, false, 0, 0) == kKvEncodeOk) {
      KvInt4::decode_group(b.data(), 1, 128, false, 0, 0, out.data());
      for (int r = 0; r < 4; ++r) {
        const double s = max_of(&x[r * 32], 32) / 7.0;
        // The byte is off by up to 1/16 (normal) or half a smallest step, which 7 codes multiply.
        const double off = std::max(s / 16, std::ldexp(1.0, -22));
        for (int i = r * 32; i < (r + 1) * 32; ++i) CHECK_LE(std::fabs(double(out[i]) - x[i]), std::max((s + off) / 2, 7 * off) * (1 + 1e-4));
      }
    }
    b = block_of<KvNvfp4>(1, 128);
    REQUIRE(KvNvfp4::encode_group(x.data(), b.data(), 1, 128, false, 0, 0) == kKvEncodeOk);
    KvNvfp4::decode_group(b.data(), 1, 128, false, 0, 0, out.data());
    for (int r = 0; r < 8; ++r) {
      const double m = max_of(&x[r * 16], 16), floor = max / 2688.0;  // S
      for (int i = r * 16; i < (r + 1) * 16; ++i) CHECK_LE(std::fabs(double(out[i]) - x[i]), (m / 6 * 1.07 + floor) * (1 + 1e-4));
    }
  }
}

// ---- the block ---------------------------------------------------------------------------------------------------------

template <class Codec>
void check_block(int G, int d) {
  const size_t n = Codec::block_bytes(G, d);
  // Every byte belongs to exactly one group.
  std::vector<int> owner(n, -1);
  std::mt19937 rng(3);
  std::normal_distribution<float> normal;
  auto group = [&] {
    std::vector<float> v;
    for (int i = 0; i < d; ++i) v.push_back(normal(rng));
    return v;
  };
  struct Item {
    bool is_v;
    int g, slot;
    std::vector<float> x;
  };
  std::vector<Item> items;
  for (int slot = 0; slot < kKvBlockTokens; ++slot)
    for (bool is_v : {false, true})
      for (int g = 0; g < G; ++g) items.push_back({is_v, g, slot, group()});
  int id = 0;
  for (const Item& it : items) {
    auto take = [&](size_t at, size_t bytes) {
      REQUIRE(at + bytes <= n);
      for (size_t i = at; i < at + bytes; ++i) {
        CHECK_EQ(owner[i], -1);
        owner[i] = id;
      }
    };
    CHECK_EQ(Codec::group_offset(G, d, it.is_v, it.g, it.slot) % 16, 0u);
    take(Codec::group_offset(G, d, it.is_v, it.g, it.slot), Codec::code_bytes(d));
    if constexpr (Codec::kCodec != kKvInt8) take(Codec::scale_offset(G, d, it.is_v, it.g, it.slot), Codec::scale_bytes(d));
    if constexpr (Codec::kGroupScales == 1) {
      CHECK_EQ(Codec::f32_offset(G, d, it.is_v, it.g, it.slot) % 4, 0u);
      take(Codec::f32_offset(G, d, it.is_v, it.g, it.slot), 4);
    }
    ++id;
  }
  CHECK(std::count(owner.begin(), owner.end(), -1) == 0);

  // Appending a position changes its own bytes and no other.
  std::vector<uint8_t> block(n, 0x5a);
  id = 0;
  for (const Item& it : items) {
    const std::vector<uint8_t> before = block;
    REQUIRE(Codec::encode_group(it.x.data(), block.data(), G, d, it.is_v, it.g, it.slot) == kKvEncodeOk);
    for (size_t i = 0; i < n; ++i)
      if (owner[i] != id && block[i] != before[i]) return test::report_failure(__FILE__, __LINE__, "another group's byte changed");
    ++id;
  }
  // Nothing depends on the order of writing, or on what was there before.
  std::vector<uint8_t> other(n, 0xff);
  std::vector<Item> shuffled = items;
  std::shuffle(shuffled.begin(), shuffled.end(), rng);
  for (const Item& it : shuffled) REQUIRE(Codec::encode_group(it.x.data(), other.data(), G, d, it.is_v, it.g, it.slot) == kKvEncodeOk);
  CHECK(block == other);
  // Writing the same again (a rollback and the same token) gives the same bytes.
  for (const Item& it : items) REQUIRE(Codec::encode_group(it.x.data(), block.data(), G, d, it.is_v, it.g, it.slot) == kKvEncodeOk);
  CHECK(block == other);
  // A refused group leaves the block as it is.
  for (float bad : {std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()})
    for (int at : {0, d / 2 + 1, d - 1}) {
      std::vector<float> x = items[0].x;
      x[static_cast<size_t>(at)] = bad;
      CHECK(Codec::encode_group(x.data(), block.data(), G, d, false, 0, 0) == kKvNonFinite);
      CHECK(block == other);
    }
}

TEST(kv_codec_blocks) {
  for (auto shape : {std::pair<int, int>{8, 128}, {4, 256}, {1, 32}, {3, 64}}) {
    check_block<KvInt8>(shape.first, shape.second);
    check_block<KvInt4>(shape.first, shape.second);
    check_block<KvNvfp4>(shape.first, shape.second);
  }
  CHECK(!KvInt4::supports(16) && !KvInt4::supports(48) && !KvNvfp4::supports(16) && !KvInt8::supports(0) && KvInt4::supports(128));
}

TEST(kv_codec_overflow) {
  std::vector<float> x(128, 1.0f);
  std::vector<uint8_t> b = block_of<KvInt4>(1, 128);
  const std::vector<uint8_t> before = b;
  x[100] = 53760.0f;
  CHECK(KvInt4::encode_group(x.data(), b.data(), 1, 128, false, 0, 0) == kKvEncodeOk);
  b = before;
  for (float v : {std::nextafter(53760.0f, 1e9f), 65504.0f, 1e30f, -FLT_MAX}) {
    x[100] = v;
    const bool fits = std::fabs(v) / 7.0f <= 7680.0f;  // FP32
    const KvEncodeResult r = KvInt4::encode_group(x.data(), b.data(), 1, 128, false, 0, 0);
    CHECK(r == (fits ? kKvEncodeOk : kKvOverflow));
    if (!fits) CHECK(b == before);
    b = before;
  }
  // The others take all of FP32, up to where the largest stored value would not be finite.
  for (float v : {1e30f, FLT_MAX / 2, FLT_MAX}) {
    x[100] = v;
    std::vector<float> out(128);
    std::vector<uint8_t> c = block_of<KvInt8>(1, 128), n = block_of<KvNvfp4>(1, 128);
    const KvEncodeResult i8 = KvInt8::encode_group(x.data(), c.data(), 1, 128, false, 0, 0);
    if (v < FLT_MAX) CHECK(i8 == kKvEncodeOk);
    if (i8 == kKvEncodeOk) {
      KvInt8::decode_group(c.data(), 1, 128, false, 0, 0, out.data());
      for (float o : out) CHECK(std::isfinite(o));
    }
    const KvEncodeResult nv = KvNvfp4::encode_group(x.data(), n.data(), 1, 128, false, 0, 0);
    if (v < FLT_MAX) CHECK(nv == kKvEncodeOk);
    if (nv == kKvEncodeOk) {
      KvNvfp4::decode_group(n.data(), 1, 128, false, 0, 0, out.data());
      for (float o : out) CHECK(std::isfinite(o));
    }
  }
}

// Qwen3-8B (36 layers, 8 heads of 128), and the same for the other shapes on the list.
TEST(kv_codec_bytes_per_token) {
  auto per_token = [](size_t block, int layers) { return block * static_cast<size_t>(layers) / kKvBlockTokens; };
  CHECK_EQ(per_token(KvInt8::block_bytes(8, 128), 36), 73728u + 2304u);
  CHECK_EQ(per_token(KvInt4::block_bytes(8, 128), 36), 39168u);  // "about 39,200"
  CHECK_EQ(per_token(KvNvfp4::block_bytes(8, 128), 36), 41472u + 2304u);  // "about 41,500" + 2,304
  for (auto shape : {std::pair<int, int>{8, 128}, {4, 256}}) {
    CHECK_EQ(KvInt8::block_bytes(shape.first, shape.second) % 256, 0u);  // no padding of a block
    CHECK_EQ(KvInt4::block_bytes(shape.first, shape.second) % 256, 0u);
    CHECK_EQ(KvNvfp4::block_bytes(shape.first, shape.second) % 256, 0u);
  }
  CHECK_EQ(static_cast<int>(KvInt8::kCodec), static_cast<int>(kKvInt8));
}
