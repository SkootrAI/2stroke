// Host tests of the MoE format code (kernels/moe/moe_format.h): element decoders, T16 packing, the
// dispatch reference and the two expert references.
#include <cmath>
#include <cstring>
#include <vector>

#include "core/test.h"
#include "kernels/dense/dense_format.h"
#include "kernels/moe/moe.h"
#include "kernels/moe/moe_format.h"

using namespace ts::kernels::moe;
using ts::kernels::dense::Rng;
using ts::model::ExpertFormat;

TEST(moe_e2m1_table) {
  const float want[16] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6, -0.0f, -0.5f, -1, -1.5f, -2, -3, -4, -6};
  for (int c = 0; c < 16; ++c) CHECK_EQ(e2m1_to_float(static_cast<uint8_t>(c)), want[c]);
  CHECK(std::signbit(e2m1_to_float(8)));
}

TEST(moe_e4m3_values) {
  CHECK_EQ(e4m3_to_float(0x00), 0.0f);
  CHECK_EQ(e4m3_to_float(0x01), std::ldexp(1.0f, -9));   // smallest subnormal
  CHECK_EQ(e4m3_to_float(0x07), 7 * std::ldexp(1.0f, -9));
  CHECK_EQ(e4m3_to_float(0x08), std::ldexp(1.0f, -6));   // smallest normal
  CHECK_EQ(e4m3_to_float(0x38), 1.0f);
  CHECK_EQ(e4m3_to_float(0x7e), 448.0f);
  CHECK_EQ(e4m3_to_float(0xfe), -448.0f);
  CHECK(std::isnan(e4m3_to_float(0x7f)));
  CHECK(std::isnan(e4m3_to_float(0xff)));
  CHECK_EQ(ue8m0_to_float(127), 1.0f);
  CHECK_EQ(ue8m0_to_float(120), 1.0f / 128);
  CHECK(std::isnan(ue8m0_to_float(255)));
}

TEST(moe_global_scale_bf16_first) {
  // Example: amax 0.12112041 is rounded to bf16 0.12109375 before the division.
  CHECK_EQ(bf16_round(0.12112041f), 0.12109375f);
  CHECK_EQ(nvfp4_global_scale(0.12112041f, 2688.0f), 0.12109375f / 2688.0f);
}

TEST(moe_pair_order) {
  // Every group is a permutation.
  for (ExpertFormat f : {ExpertFormat::kNvfp4, ExpertFormat::kMxfp8}) {
    std::vector<int> seen(64, 0);
    for (int k = 0; k < 64; ++k) ++seen[pair_order_pos(f, k)];
    for (int k = 0; k < 64; ++k) CHECK_EQ(seen[k], 1);
  }
  CHECK_EQ(pair_order_pos(ExpertFormat::kNvfp4, 1), 2);
  CHECK_EQ(pair_order_pos(ExpertFormat::kNvfp4, 5), 3);
  CHECK_EQ(pair_order_pos(ExpertFormat::kNvfp4, 9), 10);
}

namespace {

struct RandomMatrix {
  std::vector<uint8_t> codes, scales, t16c, t16s;
};

RandomMatrix random_matrix(ExpertFormat f, int rows, int cols, uint64_t seed) {
  RandomMatrix m;
  const int rcb = ts::model::expert_row_code_bytes(f, cols), rsb = ts::model::expert_row_scale_bytes(f, cols);
  m.codes.resize(static_cast<size_t>(rows) * rcb);
  m.scales.resize(static_cast<size_t>(rows) * rsb);
  Rng rng(seed);
  for (auto& b : m.codes) b = static_cast<uint8_t>(rng.next_u64());
  for (auto& b : m.scales) b = static_cast<uint8_t>(f == ExpertFormat::kNvfp4 ? (((4 + rng.next_u64() % 7) << 3) | (rng.next_u64() & 7))
                                                                               : 119 + rng.next_u64() % 7);
  if (f == ExpertFormat::kMxfp8)
    for (auto& b : m.codes)
      if ((b & 0x7f) == 0x7f) b = static_cast<uint8_t>(b - 1);
  m.t16c.resize(m.codes.size());
  m.t16s.resize(m.scales.size());
  REQUIRE_OK(pack_t16(f, rows, cols, RowMajorExpert{m.codes.data(), m.scales.data()}, m.t16c.data(), m.t16s.data()));
  return m;
}

}  // namespace

TEST(moe_t16_roundtrip_and_offsets) {
  for (ExpertFormat f : {ExpertFormat::kNvfp4, ExpertFormat::kMxfp8}) {
    for (int cols : {2304, 1152}) {
      RandomMatrix m = random_matrix(f, 48, cols, 11 + cols);
      std::vector<uint8_t> c2(m.codes.size()), s2(m.scales.size());
      REQUIRE_OK(unpack_t16(f, 48, cols, m.t16c.data(), m.t16s.data(), c2.data(), s2.data()));
      CHECK(c2 == m.codes);
      CHECK(s2 == m.scales);
      // Element (n, k) through the T16 offsets equals the row-major element.
      const int rcb = ts::model::expert_row_code_bytes(f, cols);
      HostExpertMatrix hm{f, 48, cols, m.t16c.data(), m.t16s.data(), 1.0f};
      for (int n : {0, 15, 16, 47})
        for (int k : {0, 1, 31, 32, 63, 64, cols - 1}) {
          const uint8_t b = m.codes[static_cast<size_t>(n) * rcb + (f == ExpertFormat::kNvfp4 ? k / 2 : k)];
          const uint8_t code = f == ExpertFormat::kNvfp4 ? ((k & 1) ? b >> 4 : b & 15) : b;
          const int blk = k / ts::model::expert_block(f);
          const uint8_t s = m.scales[static_cast<size_t>(n) * ts::model::expert_row_scale_bytes(f, cols) + blk];
          const double want = f == ExpertFormat::kNvfp4 ? static_cast<double>(e2m1_to_float(code)) * e4m3_to_float(s)
                                                        : static_cast<double>(e4m3_to_float(code)) * ue8m0_to_float(s);
          CHECK_EQ(ref_weight(hm, n, k, RefMode::kKernel), want);
        }
    }
  }
}

TEST(moe_exact_weight_is_bf16_of_f32_product) {
  RandomMatrix m = random_matrix(ExpertFormat::kNvfp4, 16, 1152, 5);
  HostExpertMatrix hm{ExpertFormat::kNvfp4, 16, 1152, m.t16c.data(), m.t16s.data(), 0.12109375f / 2688.0f};
  int differ = 0;
  for (int n = 0; n < 16; ++n)
    for (int k = 0; k < 1152; ++k) {
      const double e = ref_weight(hm, n, k, RefMode::kExact);
      const double r = ref_weight(hm, n, k, RefMode::kKernel);
      CHECK_EQ(e, static_cast<double>(bf16_round(static_cast<float>(r))));
      differ += e != r;
    }
  CHECK_GT(differ, 0);  // the two modes really differ (bf16 rounding of the weight)
}

TEST(moe_dispatch_reference) {
  // 3 tokens; token 1 not routed.
  const int32_t topk[24] = {0, 1, 2, 3, 4, 5, 6, 7, -1, -1, -1, -1, -1, -1, -1, -1, 1, 3, 5, 7, 9, 11, 13, 127};
  std::vector<float> w(24, 1.0f);
  HostDispatch d = ref_dispatch(topk, w.data(), 3, 1);
  CHECK_EQ(d.expert_offset[128], 16);
  CHECK_EQ(d.expert_count[1], 2);
  CHECK_EQ(d.expert_count[127], 1);
  // Expert 1: pairs (t0, j1) then (t2, j0), ascending t.
  CHECK_EQ(d.sorted_pair[d.expert_offset[1]], 1);
  CHECK_EQ(d.sorted_pair[d.expert_offset[1] + 1], 16);
  CHECK_EQ(d.num_tiles, 16);  // tile 1: every pair its own tile
  HostDispatch d16 = ref_dispatch(topk, w.data(), 3, 16);
  CHECK_EQ(d16.num_tiles, 12);  // 12 distinct experts
  CHECK_LE(d16.num_tiles, ts::model::moe_max_tiles(3, 16));
}

TEST(moe_conv_residual_reference) {
  const float hist[3] = {1.0f, 2.0f, 4.0f};  // z[t-1], z[t-2], z[t-3]
  const float taps[4] = {0.5f, 0.25f, 0.125f, 1.0f};
  float d = 0;
  const float x = ref_conv_residual(2.0f, hist, taps, 10.0f, &d);
  // conv = 1*4 + 0.125*2 + 0.25*1 + 0.5*2 = 5.5; d = (5.5 + 2) / sqrt(5)
  CHECK_EQ(d, bf16_round(7.5f / 2.2360679774997896f));
  CHECK_EQ(x, bf16_round(10.0f + d));
}

TEST(moe_route_reference_basic) {
  // x = e_0, router row e has value (e % 16 - 8) / 8 at column 0: logits ordered by e % 16.
  std::vector<float> x(2304, 0.0f);
  x[0] = 1.0f;
  std::vector<uint16_t> router(128 * 2304, 0);
  for (int e = 0; e < 128; ++e) router[static_cast<size_t>(e) * 2304] = ts::kernels::dense::float_to_bf16_bits((e % 16 - 8) / 8.0f);
  std::vector<float> bias(128, 0.0f);
  bias[3] = 10.0f;  // forces expert 3 in
  RouteResult r = ref_route(x.data(), router.data(), bias.data());
  // Top keys: expert 3 (bias), then the 8 experts with e % 16 == 15 (logit 0.875).
  // 7 of those 8 fit; lower ids win the tie: 15, 31, ..., 111.
  const int want[8] = {3, 15, 31, 47, 63, 79, 95, 111};
  for (int j = 0; j < 8; ++j) CHECK_EQ(r.expert[j], want[j]);
  CHECK_EQ(r.gap, 0.0);
  float sum = 0;
  for (int j = 0; j < 8; ++j) sum += r.weight[j];
  CHECK_NEAR(sum, 8.0, 1e-5);
}
