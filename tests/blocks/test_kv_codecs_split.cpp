// The split KV formats (blocks/kv_codecs_split.h): FP16 and the int8 form with a byte per 16 against references written by
// the definitions, the other parts against kv_codecs.h (which has its own reference), and the block's properties.
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "blocks/kv_codecs_split.h"
#include "core/test.h"

using namespace ts;
using namespace ts::blocks;

namespace {

double f16_value(int bits) {
  const int field = (bits >> 10) & 31, m = bits & 1023;
  const double v = field == 0 ? std::ldexp(m, -24) : std::ldexp(1024 + m, field - 25);
  return bits & 0x8000 ? -v : v;
}
double e5m3_23(int c) {
  const int field = c / 8, m = c % 8;
  return field == 0 ? std::ldexp(m / 8.0, -22) : std::ldexp(1.0 + m / 8.0, field - 23);
}

std::vector<float> group(std::mt19937& rng, int d, float scale, bool outlier) {
  std::normal_distribution<float> n;
  std::vector<float> x;
  const int at = static_cast<int>(rng() % static_cast<unsigned>(d));
  for (int i = 0; i < d; ++i) x.push_back(n(rng) * scale * (outlier && i == at ? 60.0f : 1.0f));
  return x;
}

}  // namespace

TEST(kv_split_fp16) {
  for (int b = 0; b < 65536; ++b) {
    if (((b >> 10) & 31) == 31) continue;
    CHECK_EQ(static_cast<double>(kv_f16_value(static_cast<uint16_t>(b))), f16_value(b));
    CHECK_EQ(kv_f16_bits(kv_f16_value(static_cast<uint16_t>(b))), b);
    // The middle to the next value goes to the even code, its neighbours to their own side.
    if (b >= 0x7bff) continue;
    const float mid = static_cast<float>((f16_value(b) + f16_value(b + 1)) / 2);
    CHECK_EQ(kv_f16_bits(mid), b + (b & 1));
    CHECK_EQ(kv_f16_bits(std::nextafter(mid, 0.0f)), b);
    CHECK_EQ(kv_f16_bits(std::nextafter(mid, 1e9f)), b + 1);
    CHECK_EQ(kv_f16_bits(-mid), 0x8000 | (b + (b & 1)));
  }
  CHECK_EQ(kv_f16_bits(std::nextafter(65520.0f, 0.0f)), 0x7bff);
  CHECK_EQ(kv_f16_bits(65520.0f), 0x7c00);
  CHECK_EQ(kv_f16_bits(FLT_TRUE_MIN), 0);
}

TEST(kv_split_int8_per_16) {
  // Every scale is used as it is, and its products are exact in FP16.
  for (int c = 16; c < 256; ++c) {
    CHECK_EQ(static_cast<double>(KvPartInt8g16::scale(static_cast<uint32_t>(c))), e5m3_23(c));
    for (int q = -127; q <= 127; ++q) {
      const double v = e5m3_23(c) * q;
      const float f = KvPartInt8g16::scale(static_cast<uint32_t>(c)) * static_cast<float>(q);
      CHECK_EQ(static_cast<double>(f), v);
      CHECK_EQ(static_cast<double>(kv_f16_value(kv_f16_bits(f))), v);
    }
  }
  CHECK_EQ(KvPartInt8g16::scale(255), 480.0f);
  CHECK_EQ(KvPartInt8g16::scale(16), std::ldexp(1.0f, -21));
  std::mt19937 rng(9);
  auto check_code = [&](float max) {
    const float want = max / 127.0f;
    int c = 16;
    while (c < 256 && e5m3_23(c) < want) ++c;
    CHECK_EQ(KvPartInt8g16::code_of(max), static_cast<uint32_t>(c));
  };
  for (int k = 0; k < 20000; ++k) check_code(std::ldexp(1.0f + static_cast<float>(rng() % 8388608) / 8388608.0f, static_cast<int>(rng() % 48) - 30));
  for (int c = 16; c < 256; ++c)
    for (float m : {127.0f * KvPartInt8g16::scale(static_cast<uint32_t>(c)), std::nextafter(127.0f * KvPartInt8g16::scale(static_cast<uint32_t>(c)), 1e9f),
                    std::nextafter(127.0f * KvPartInt8g16::scale(static_cast<uint32_t>(c)), 0.0f)})
      check_code(m);
  for (float m : {0.0f, FLT_TRUE_MIN, 1e-12f, 60960.0f, std::nextafter(60960.0f, 1e9f), 1e30f}) check_code(m);
  // Codes are the nearest, nothing is clamped, and the error is at most half a scale.
  for (int k = 0; k < 3000; ++k) {
    const std::vector<float> x = group(rng, 128, std::ldexp(1.0f, static_cast<int>(rng() % 24) - 14), k % 2 == 0);
    uint8_t codes[128], bytes[8];
    if (KvPartInt8g16::check(x.data(), 128) != kKvEncodeOk) continue;
    KvPartInt8g16::encode(x.data(), 128, codes, bytes, nullptr);
    float out[128];
    KvPartInt8g16::decode(codes, bytes, nullptr, 128, out);
    for (int i = 0; i < 128; ++i) {
      const double s = e5m3_23(bytes[i / 16]);
      const int q = static_cast<int>(std::nearbyint(x[static_cast<size_t>(i)] / static_cast<float>(s)));
      CHECK(q >= -127 && q <= 127);
      CHECK_EQ(static_cast<int>(static_cast<int8_t>(codes[i])), q);
      CHECK_EQ(static_cast<double>(out[i]), q * s);
      CHECK_LE(std::fabs(double(out[i]) - x[static_cast<size_t>(i)]), s / 2 * (1 + 1e-5));
    }
  }
}

// A part gives the bytes and values of the whole-format struct it comes from.
template <class Part, class Whole>
void same_as_whole() {
  std::mt19937 rng(4);
  for (int k = 0; k < 400; ++k) {
    const int d = 128;
    const std::vector<float> x = group(rng, d, std::ldexp(1.0f, static_cast<int>(rng() % 20) - 10), k % 3 == 0);
    std::vector<uint8_t> block(Whole::block_bytes(1, d), 0);
    REQUIRE(Whole::encode_group(x.data(), block.data(), 1, d, true, 0, 5) == kKvEncodeOk);
    REQUIRE(Part::check(x.data(), d) == kKvEncodeOk);
    std::vector<uint8_t> codes(Part::code_bytes(d)), bytes(Part::scale_bytes(d) + 1), f32(4);
    Part::encode(x.data(), d, codes.data(), bytes.data(), f32.data());
    CHECK(std::memcmp(codes.data(), block.data() + Whole::group_offset(1, d, true, 0, 5), codes.size()) == 0);
    std::vector<float> a(static_cast<size_t>(d)), b(static_cast<size_t>(d));
    Whole::decode_group(block.data(), 1, d, true, 0, 5, a.data());
    Part::decode(codes.data(), bytes.data(), f32.data(), d, b.data());
    CHECK(std::memcmp(a.data(), b.data(), static_cast<size_t>(d) * 4) == 0);
  }
}
TEST(kv_split_parts_are_the_whole_formats) {
  same_as_whole<KvPartInt8, KvInt8>();
  same_as_whole<KvPartInt4, KvInt4>();
  same_as_whole<KvPartNvfp4, KvNvfp4>();
}

template <class F>
void check_block(int G, int d) {
  const size_t n = F::block_bytes(G, d);
  std::mt19937 rng(8);
  struct Item {
    bool is_v;
    int g, slot;
    std::vector<float> x;
  };
  std::vector<Item> items;
  for (int slot = 0; slot < kKvBlockTokens; ++slot)
    for (bool is_v : {false, true})
      for (int g = 0; g < G; ++g) items.push_back({is_v, g, slot, group(rng, d, 1.0f, slot % 2 == 0)});
  // Which bytes a group writes, found by writing it over two different fills.
  std::vector<int> owner(n, -1);
  for (size_t k = 0; k < items.size(); ++k) {
    std::vector<uint8_t> a(n, 0x00), b(n, 0xff);
    const Item& it = items[k];
    REQUIRE(F::encode_group(it.x.data(), a.data(), G, d, it.is_v, it.g, it.slot) == kKvEncodeOk);
    REQUIRE(F::encode_group(it.x.data(), b.data(), G, d, it.is_v, it.g, it.slot) == kKvEncodeOk);
    for (size_t i = 0; i < n; ++i) {
      if (a[i] != b[i]) continue;  // not written
      if (owner[i] != -1) return test::report_failure(__FILE__, __LINE__, "a byte of two groups");
      owner[i] = static_cast<int>(k);
    }
    CHECK_EQ(F::place(G, d, it.is_v, it.g, it.slot).codes % 16, 0u);
  }
  CHECK(std::count(owner.begin(), owner.end(), -1) == 0);
  // Any order of writing gives the same block, and it reads back as each group alone does.
  std::vector<uint8_t> a(n, 0x11), b(n, 0xee);
  for (const Item& it : items) REQUIRE(F::encode_group(it.x.data(), a.data(), G, d, it.is_v, it.g, it.slot) == kKvEncodeOk);
  std::shuffle(items.begin(), items.end(), rng);
  for (const Item& it : items) REQUIRE(F::encode_group(it.x.data(), b.data(), G, d, it.is_v, it.g, it.slot) == kKvEncodeOk);
  CHECK(a == b);
  for (const Item& it : items) {
    std::vector<uint8_t> alone(n, 0);
    REQUIRE(F::encode_group(it.x.data(), alone.data(), G, d, it.is_v, it.g, it.slot) == kKvEncodeOk);
    std::vector<float> u(static_cast<size_t>(d)), w(static_cast<size_t>(d));
    F::decode_group(alone.data(), G, d, it.is_v, it.g, it.slot, u.data());
    F::decode_group(a.data(), G, d, it.is_v, it.g, it.slot, w.data());
    CHECK(std::memcmp(u.data(), w.data(), u.size() * 4) == 0);
  }
  for (bool is_v : {false, true})
    for (float bad : {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
      std::vector<float> x = items[0].x;
      x[static_cast<size_t>(d) - 1] = bad;
      CHECK(F::encode_group(x.data(), a.data(), G, d, is_v, 0, 0) == kKvNonFinite);
      CHECK(a == b);
    }
}

TEST(kv_split_blocks) {
  for (auto shape : {std::pair<int, int>{8, 128}, {4, 256}, {1, 32}}) {
    check_block<KvFp16Int8>(shape.first, shape.second);
    check_block<KvInt8g16>(shape.first, shape.second);
    check_block<KvFp16Int4>(shape.first, shape.second);
    check_block<KvFp16Nvfp4>(shape.first, shape.second);
    check_block<KvFp16Int4s>(shape.first, shape.second);
    check_block<KvFp16Nvfp4s>(shape.first, shape.second);
    check_block<KvInt8Pair>(shape.first, shape.second);
  }
}

// The chosen byte has the smallest error of all it may choose from, counted in FP64, and is never worse than the plain rule.
TEST(kv_split_least_squares) {
  std::mt19937 rng(21);
  size_t better4 = 0, better_nv = 0, runs = 0;
  for (int k = 0; k < 600; ++k) {
    const std::vector<float> x = group(rng, 128, std::ldexp(1.0f, static_cast<int>(rng() % 16) - 8), k % 2 == 0);
    bool finite = true;
    const float s = KvNvfp4::scale_of(kv_max_abs(x.data(), 128, &finite));
    for (int r = 0; r < 8; ++r, ++runs) {
      const float* v = &x[static_cast<size_t>(r) * 16];
      auto error4 = [&](uint32_t b) {
        double e = 0;
        for (int i = 0; i < 16; ++i) {
          const float sc = kv_e5m3_decode(b);
          const double p = static_cast<double>(KvInt4::value(KvInt4::encode(v[i], sc))) * sc;
          e += (v[i] - p) * (v[i] - p);
        }
        return e;
      };
      auto error_nv = [&](uint32_t b) {
        double e = 0;
        const float bs = kv_e4m3_decode(b), sc = bs * s;
        for (int i = 0; i < 16; ++i) {
          const float p = (kv_e2m1_decode(KvNvfp4::encode(v[i], sc)) * bs) * s;
          e += (static_cast<double>(v[i]) - p) * (static_cast<double>(v[i]) - p);
        }
        return e;
      };
      const uint32_t b4 = KvInt4::scale_of(kv_max_abs(v, 16, &finite)), c4 = KvPartInt4s::code_of(v);
      const uint32_t bn = KvNvfp4::block_scale_of(kv_max_abs(v, 16, &finite), s), cn = KvPartNvfp4s::code_of(v, s);
      CHECK(c4 <= b4 + 1 && c4 + 8 >= b4);
      CHECK(cn <= bn + 1 && cn + 8 >= bn);
      for (int j = -8; j <= 1; ++j) {
        if (static_cast<int>(b4) + j >= 0 && static_cast<int>(b4) + j <= 255)
          CHECK_LE(error4(c4), error4(static_cast<uint32_t>(static_cast<int>(b4) + j)) * (1 + 1e-5));
        if (static_cast<int>(bn) + j >= 0 && static_cast<int>(bn) + j <= 0x7e)
          CHECK_LE(error_nv(cn), error_nv(static_cast<uint32_t>(static_cast<int>(bn) + j)) * (1 + 1e-5));
      }
      better4 += error4(c4) < error4(b4) * 0.999;
      better_nv += error_nv(cn) < error_nv(bn) * 0.999;
    }
  }
  CHECK_GT(better4, runs / 10);  // it does choose
  CHECK_GT(better_nv, runs / 10);
  // The sum is by neighbours.
  float e[16];
  for (int i = 0; i < 16; ++i) e[i] = std::ldexp(1.0f, i % 2 ? 30 : -30);
  float want[16];
  std::copy(e, e + 16, want);
  for (int n = 8; n; n /= 2)
    for (int i = 0; i < n; ++i) want[i] = want[2 * i] + want[2 * i + 1];
  CHECK_EQ(kv_tree_sum16(e), want[0]);
  // Zeros and one value.
  std::vector<float> z(16, 0.0f);
  CHECK_EQ(KvInt4::value(KvInt4::encode(0.0f, kv_e5m3_decode(KvPartInt4s::code_of(z.data())))), 0.0f);
  CHECK_EQ(KvPartNvfp4s::code_of(z.data(), 0.0f), 0u);
}

TEST(kv_split_pair_scales) {
  const float gains[8] = {3, 1, 0, -2, 4, 1, 0, 2};
  float c[8];
  kv_pair_scales(gains, 8, c);
  CHECK_EQ(c[0], std::sqrt(12.5f));
  CHECK_EQ(c[4], c[0]);
  CHECK_EQ(c[1], 1.0f);
  CHECK_EQ(c[2], 1.0f);  // no gain
  CHECK_EQ(c[3], 2.0f);
  CHECK_EQ(c[7], 2.0f);
}

TEST(kv_split_overflow) {
  std::vector<float> x(128, 1.0f);
  std::vector<uint8_t> b(KvInt8g16::block_bytes(1, 128), 7);
  const std::vector<uint8_t> before = b;
  x[3] = std::nextafter(60960.0f, 1e9f);
  CHECK(KvPartInt8g16::check(x.data(), 128) == (x[3] / 127.0f > 480.0f ? kKvOverflow : kKvEncodeOk));
  x[3] = 61500.0f;
  CHECK(KvInt8g16::encode_group(x.data(), b.data(), 1, 128, false, 0, 0) == kKvOverflow);
  CHECK(b == before);
  CHECK(KvInt8g16::encode_group(x.data(), b.data(), 1, 128, true, 0, 0) == kKvEncodeOk);  // V has an FP32 scale
  x[3] = 65520.0f;
  std::vector<uint8_t> c(KvFp16Int4::block_bytes(1, 128), 7);
  CHECK(KvFp16Int4::encode_group(x.data(), c.data(), 1, 128, false, 0, 0) == kKvOverflow);
  CHECK(KvFp16Int4::encode_group(x.data(), c.data(), 1, 128, true, 0, 0) == kKvOverflow);
  x[3] = 65519.0f;
  CHECK(KvFp16Int4::encode_group(x.data(), c.data(), 1, 128, false, 0, 0) == kKvEncodeOk);
}

// Qwen3-8B: 36 layers, 8 heads of 128; FP16 is 147,456.
TEST(kv_split_bytes_per_token) {
  auto per_token = [](size_t block) { return block * 36 / kKvBlockTokens; };
  CHECK_EQ(per_token(KvFp16Int8::block_bytes(8, 128)), 111744u);
  CHECK_EQ(per_token(KvInt8g16::block_bytes(8, 128)), 77184u);
  CHECK_EQ(per_token(KvFp16Int4::block_bytes(8, 128)), 93312u);
  CHECK_EQ(per_token(KvFp16Nvfp4::block_bytes(8, 128)), 95616u);
  CHECK_EQ(per_token(KvFp16Int4s::block_bytes(8, 128)), 94464u);
  CHECK_EQ(per_token(KvFp16Nvfp4s::block_bytes(8, 128)), 95616u);
  CHECK_EQ(per_token(KvInt8Pair::block_bytes(8, 128)), 73728u + 2304u);
}
