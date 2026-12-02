// The NVFP4 host side (blocks/nvfp4_format.h): formats, checks and layout. No golden rows of another
// program are read.
#include <cmath>
#include <cstring>
#include <vector>

#include "blocks/nvfp4.h"
#include "blocks/nvfp4_format.h"
#include "blocks/nvfp4_table.h"
#include "core/test.h"
#include "gfx11_bf16.h"

using namespace ts;
using namespace ts::blocks;

namespace {

uint32_t bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}
bool says(const Status& s, const char* word) { return !s.is_ok() && s.to_string().find(word) != std::string::npos; }

std::vector<uint8_t> bytes(size_t n, uint32_t seed) {
  std::vector<uint8_t> v(n);
  for (size_t i = 0; i < n; ++i) {
    seed = seed * 1664525u + 1013904223u;
    v[i] = static_cast<uint8_t>(seed >> 24);
  }
  return v;
}

}  // namespace

// gfx11_bf16.h, on values of the records of gfx1151.
// Which expansion of the weights the prefill tile uses: the table on gfx1201 for every shape, on gfx1151 for those with a copy.
TEST(nvfp4_table_rule) {
  CHECK(blocks::nvfp4_table("gfx1201", true));
  CHECK(blocks::nvfp4_table("gfx1201", false));
  CHECK(blocks::nvfp4_table("gfx1151", true));
  CHECK(!blocks::nvfp4_table("gfx1151", false));
  for (const char* arch : {"gfx1150", "gfx1200", "gfx1100", "host", ""})
    for (bool copy : {false, true}) CHECK(!blocks::nvfp4_table(arch, copy));
}

// The decode kernel's K split by device: a function of the architecture and the width, for nothing else in the rule to see.
TEST(nvfp4_split_rule) {
  for (int k : {1024, 2048, 3072, 4096, 5120, 12288, 17408}) CHECK_EQ(blocks::nvfp4_split("gfx1151", k), 2);
  for (int k : {64, 128, 192, 960}) CHECK_EQ(blocks::nvfp4_split("gfx1151", k), -1);
  for (const char* arch : {"gfx1201", "gfx1150", "", "host"})
    for (int k : {64, 1024, 4096}) CHECK_EQ(blocks::nvfp4_split(arch, k), -1);
}

TEST(nvfp4_gfx11_product_rule) {
  using blocks_test::gfx11_bf16_product;
  CHECK_EQ(bits(gfx11_bf16_product(1.0f, 1.0f, false, true)), bits(0x1.fffffep-1f));
  CHECK_EQ(bits(gfx11_bf16_product(1.0f, 0x1p-9f, false, true)), bits(0x1.fffffep-10f));
  CHECK_EQ(bits(gfx11_bf16_product(1.0f, 1.5f, false, true)), bits(1.5f));
  CHECK_EQ(bits(gfx11_bf16_product(1.0f, -0x1.4p-3f, true, true)), bits(-0x1.400002p-3f));
  CHECK_EQ(bits(gfx11_bf16_product(1.0f, -1.0f, true, true)), bits(-0x1.000002p+0f));
  CHECK_EQ(bits(gfx11_bf16_product(1.0f, -1.0f, true, false)), bits(-1.0f));
  CHECK_EQ(bits(gfx11_bf16_product(1.0f, 3.0f, false, false)), bits(3.0f));
  CHECK_EQ(bits(gfx11_bf16_product(1.0f, 0.0f, false, true)), bits(0.0f));
  CHECK_EQ(bits(gfx11_bf16_product(-1.5f, 1.5f, true, true)), bits(-2.25f));  // past the next power of two the cost is half a step: a tie
  // never more than one FP32 step, never up, and exact without a minus sign
  for (int e = -20; e < 10; ++e)
    for (int m = 0; m < 64; ++m)
      for (int s = 0; s < 4; ++s) {
        const float p = std::ldexp(1.0f + static_cast<float>(m) / 64.0f, e) * (s & 1 ? -1.0f : 1.0f);
        const float q = gfx11_bf16_product(1.0f, p, (s & 1) != 0, (s & 2) != 0);
        CHECK(q <= p && q >= std::nextafter(p, -INFINITY));
        if (s == 0) CHECK_EQ(bits(q), bits(p));
      }
}

// The table of E2M1 codes.
TEST(nvfp4_e2m1_table) {
  const float want[16] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6, -0.0f, -0.5f, -1, -1.5f, -2, -3, -4, -6};
  for (uint32_t c = 0; c < 16; ++c) CHECK_EQ(bits(nvfp4::e2m1(c)), bits(want[c]));
}

TEST(nvfp4_e4m3_table) {
  CHECK_EQ(nvfp4::e4m3(0x00), 0.0f);
  CHECK_EQ(nvfp4::e4m3(0x01), 0.001953125f);  // 2^-9, the smallest subnormal
  CHECK_EQ(nvfp4::e4m3(0x07), 7 * 0.001953125f);
  CHECK_EQ(nvfp4::e4m3(0x08), 0.015625f);     // 2^-6, the smallest normal
  CHECK_EQ(nvfp4::e4m3(0x38), 1.0f);
  CHECK_EQ(nvfp4::e4m3(0x3c), 1.5f);
  CHECK_EQ(nvfp4::e4m3(0x78), 256.0f);        // exponent field 15 is finite
  CHECK_EQ(nvfp4::e4m3(0x7e), 448.0f);        // the largest
  CHECK_EQ(nvfp4::e4m3(0xb8), -1.0f);
  CHECK(std::isnan(nvfp4::e4m3(0x7f)));
  CHECK(std::isnan(nvfp4::e4m3(0xff)));
  for (uint32_t b = 1; b < 0x7f; ++b) CHECK(nvfp4::e4m3(b) > nvfp4::e4m3(b - 1));  // in order, so all are distinct
}

// The kernels rest on it: e * s is exact in FP32 and in BF16, for every code and scale.
TEST(nvfp4_products_are_exact) {
  for (uint32_t c = 0; c < 16; ++c)
    for (uint32_t b = 0; b < 0x7f; ++b) {
      const float p = nvfp4::e2m1(c) * nvfp4::e4m3(b);
      CHECK_EQ(static_cast<double>(p), static_cast<double>(nvfp4::e2m1(c)) * static_cast<double>(nvfp4::e4m3(b)));
      CHECK_EQ(bits(p) & 0xffffu, 0u);
    }
}

TEST(nvfp4_nibbles_and_decode_row) {
  const uint8_t codes[32] = {0x21, 0x43, 0x9f};  // elements 1 2 3 4 15 9
  uint8_t scales[4] = {0x38, 0x40, 0x38, 0x38};   // 1, 2, 1, 1
  CHECK_EQ(nvfp4::code_at(codes, 0), 1u);
  CHECK_EQ(nvfp4::code_at(codes, 1), 2u);
  CHECK_EQ(nvfp4::code_at(codes, 4), 15u);
  CHECK_EQ(nvfp4::code_at(codes, 5), 9u);
  float out[64];
  uint8_t two[32];
  std::memcpy(two, codes, 32);
  two[8] = 0x07;  // element 16: block 1
  nvfp4::decode_row(two, scales, 64, 0.25f, out);
  CHECK_EQ(out[0], 0.125f);
  CHECK_EQ(out[1], 0.25f);
  CHECK_EQ(out[4], -1.5f);
  CHECK_EQ(out[5], -0.125f);
  CHECK_EQ(out[16], 3.0f);
  // S multiplies last: (e * s) * S, not e * (s * S).
  const float s = 1.1f, sc = nvfp4::e4m3(0x3b);
  two[0] = 0x05;
  scales[0] = 0x3b;
  nvfp4::decode_row(two, scales, 64, s, out);
  CHECK_EQ(bits(out[0]), bits((3.0f * sc) * s));
}

TEST(nvfp4_pack_is_a_permutation) {
  for (int k : {64, 128, 4096}) {
    const int n = 48;
    const auto src = bytes(nvfp4::code_bytes(n, k), 7), sc = bytes(nvfp4::scale_bytes(n, k), 8);
    std::vector<uint8_t> t(src.size(), 0xee), ts(sc.size(), 0xee);
    // In two pieces, as a bounded producer does.
    nvfp4::pack_codes(src.data(), k, 0, 16, t.data());
    nvfp4::pack_codes(src.data() + nvfp4::code_bytes(16, k), k, 16, 32, t.data());
    nvfp4::pack_scales(sc.data(), k, 0, 32, ts.data());
    nvfp4::pack_scales(sc.data() + nvfp4::scale_bytes(32, k), k, 32, 16, ts.data());
    // The layout of blocks/matrix.h, by its formula.
    const size_t K = static_cast<size_t>(k);
    for (size_t r = 0; r < 48; ++r) {
      for (size_t c = 0; c < K / 32; ++c)
        CHECK(std::memcmp(&t[(r / 16) * 8 * K + c * 256 + (r % 16) * 16], &src[r * K / 2 + c * 16], 16) == 0);
      for (size_t w = 0; w < K / 64; ++w)
        CHECK(std::memcmp(&ts[(r / 16) * K + w * 64 + (r % 16) * 4], &sc[r * K / 16 + w * 4], 4) == 0);
    }
    std::vector<uint8_t> back(src.size()), sback(sc.size());
    nvfp4::unpack_codes(t.data(), k, 0, n, back.data());
    nvfp4::unpack_scales(ts.data(), k, 0, n, sback.data());
    CHECK(back == src);
    CHECK(sback == sc);
  }
}

TEST(nvfp4_source_checks) {
  CHECK_OK(nvfp4::check_shape(12288, 4096, "a"));
  CHECK(says(nvfp4::check_shape(4096, 4128, "layer.q"), "layer.q"));
  CHECK(!nvfp4::check_shape(4088, 4096, "a").is_ok());
  CHECK(!nvfp4::check_shape(0, 4096, "a").is_ok());
  CHECK_OK(nvfp4::check_s(3.4e-5f, "a"));
  for (float bad : {0.0f, -1.0f, INFINITY, NAN}) CHECK(says(nvfp4::check_s(bad, "a"), "weight_scale_2"));
  std::vector<uint8_t> s = {0x00, 0x01, 0x0e, 0x7e};
  CHECK_OK(nvfp4::check_scales(s.data(), s.size(), "a"));
  s[2] = 0x7f;
  CHECK(says(nvfp4::check_scales(s.data(), s.size(), "a"), "block scale 2 is the NaN code"));
  s[2] = 0xff;
  CHECK(says(nvfp4::check_scales(s.data(), s.size(), "a"), "NaN"));
  s[2] = 0x81;
  CHECK(says(nvfp4::check_scales(s.data(), s.size(), "a"), "negative"));
  CHECK_EQ(nvfp4::code_bytes(12288, 4096), size_t{12288} * 2048);
  CHECK_EQ(nvfp4::scale_bytes(12288, 4096), size_t{12288} * 256);
}
