// Host tests for the Q8G dense weight format: conversions, quantizer, CPU reference.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "core/test.h"
#include "kernels/dense/dense_format.h"

using namespace ts::kernels::dense;

namespace {

std::vector<float> random_matrix(int n, int k, uint64_t seed, bool heavy) {
  Rng rng(seed);
  std::vector<float> w(static_cast<size_t>(n) * k);
  for (auto& v : w) v = static_cast<float>(0.02 * (heavy ? rng.student_t(3) : rng.normal()));
  return w;
}

}  // namespace

TEST(dense_half_conversions) {
  // Every finite half survives half -> float -> half.
  int bad = 0;
  for (uint32_t h = 0; h < 0x10000u; ++h) {
    if ((h & 0x7c00u) == 0x7c00u && (h & 0x3ffu) != 0) continue;  // NaN payloads
    if (float_to_half_bits(half_bits_to_float(static_cast<uint16_t>(h))) != h) ++bad;
  }
  CHECK_EQ(bad, 0);
  CHECK_EQ(half_bits_to_float(0x3c00), 1.0f);
  CHECK_EQ(float_to_half_bits(65504.0f), 0x7bffu);
  CHECK_EQ(float_to_half_bits(65520.0f), 0x7c00u);       // ties to even -> infinity
  CHECK_EQ(float_to_half_bits(1.0f + 1.0f / 2048), 0x3c00u);  // tie, even stays
  CHECK_EQ(float_to_half_bits(1.0f + 3.0f / 2048), 0x3c02u);  // tie, odd rounds up
  CHECK_EQ(float_to_half_bits(5.9604645e-8f), 0x0001u);  // smallest subnormal
  CHECK_EQ(float_to_half_bits(2.9802322e-8f), 0x0000u);  // half of it ties to zero
  CHECK(std::isnan(half_bits_to_float(float_to_half_bits(NAN))));
}

TEST(dense_bf16_conversions) {
  CHECK_EQ(float_to_bf16_bits(1.0f), 0x3f80u);
  CHECK_EQ(bf16_bits_to_float(0x3f80u), 1.0f);
  // 1 + 2^-8 is a tie between 1 and 1 + 2^-7: to even (1).
  CHECK_EQ(float_to_bf16_bits(1.0f + 1.0f / 256), 0x3f80u);
  CHECK_EQ(float_to_bf16_bits(1.0f + 3.0f / 256), 0x3f82u);
  CHECK(std::isnan(bf16_bits_to_float(float_to_bf16_bits(NAN))));
  CHECK_EQ(round_to(DType::kF32, 0.1f), 0.1f);
}

TEST(dense_q8_shape_rules) {
  CHECK_OK(check_q8_shape(8, 64, 128));  // K < group: one short group
  CHECK_OK(check_q8_shape(8, 2304, 0));
  CHECK(!check_q8_shape(8, 2300, 128).is_ok());
  CHECK(!check_q8_shape(8, 64, 48).is_ok());
  CHECK(!check_q8_shape(0, 64, 128).is_ok());
  CHECK_EQ(groups_per_row(2304, 128), 18);
  CHECK_EQ(groups_per_row(2304, 0), 1);
  CHECK_EQ(groups_per_row(64, 128), 1);
  CHECK_EQ(groups_per_row(2304, 256), 9);
}

TEST(dense_quantize_absmax_bounds) {
  const int n = 37, k = 2304;
  const auto w = random_matrix(n, k, 1, false);
  auto q = quantize_q8(w.data(), n, k, 128, QuantMethod::kAbsMax, 2);
  REQUIRE_OK(q);
  CHECK_EQ(q->scales.size(), static_cast<size_t>(n) * 18);
  // Absmax: no clipping, so every element is within half a step of the original, and the
  // largest element of each group maps to +-127.
  int bad = 0;
  for (int r = 0; r < n; ++r)
    for (int c = 0; c < k; ++c) {
      const float s = q->scale(r, c);
      // w / s is rounded to float before rounding to an integer: allow 127 * 2^-23 steps of slack.
      if (std::fabs(w[r * k + c] - q->dequant(r, c)) > 0.5f * s * (1.0f + 1e-4f)) ++bad;
      if (q->q[r * k + c] == -128) ++bad;
    }
  CHECK_EQ(bad, 0);
  for (int r = 0; r < n; ++r)
    for (int g = 0; g < 18; ++g) {
      int qmax = 0;
      for (int c = g * 128; c < (g + 1) * 128; ++c) qmax = std::max(qmax, std::abs(static_cast<int>(q->q[r * k + c])));
      CHECK_EQ(qmax, 127);
    }
}

TEST(dense_quantize_minmse_not_worse) {
  for (bool heavy : {false, true}) {
    const int n = 64, k = 1024;
    const auto w = random_matrix(n, k, heavy ? 3 : 2, heavy);
    for (int group : {0, 256, 128, 32}) {
      auto a = quantize_q8(w.data(), n, k, group, QuantMethod::kAbsMax, 2);
      auto m = quantize_q8(w.data(), n, k, group, QuantMethod::kMinMse, 2);
      REQUIRE_OK(a);
      REQUIRE_OK(m);
      const QuantError ea = quant_error(w.data(), *a);
      const QuantError em = quant_error(w.data(), *m);
      CHECK_LE(em.rel_rms, ea.rel_rms * (1.0 + 1e-9));
      // Gaussian int8 at group 128: ~1% relative RMS; anything near 5% means a bug.
      CHECK_LT(em.rel_rms, 0.05);
      CHECK_GT(em.rel_rms, 0.0);
    }
  }
}

TEST(dense_quantize_group_effect) {
  // Heavy tails: smaller groups isolate outliers, so error must drop from per-row to 128.
  const int n = 32, k = 2304;
  const auto w = random_matrix(n, k, 4, true);
  auto row = quantize_q8(w.data(), n, k, 0, QuantMethod::kMinMse, 2);
  auto g128 = quantize_q8(w.data(), n, k, 128, QuantMethod::kMinMse, 2);
  REQUIRE_OK(row);
  REQUIRE_OK(g128);
  CHECK_LT(quant_error(w.data(), *g128).rel_rms, quant_error(w.data(), *row).rel_rms);
}

TEST(dense_quantize_short_last_group_and_zeros) {
  const int n = 3, k = 96;  // group 64: groups of 64 and 32
  std::vector<float> w(n * k, 0.0f);
  for (int c = 0; c < k; ++c) w[k + c] = (c < 64 ? 1.0f : 0.01f) * static_cast<float>(c % 7 - 3);
  auto q = quantize_q8(w.data(), n, k, 64, QuantMethod::kMinMse, 1);
  REQUIRE_OK(q);
  CHECK_EQ(q->groups(), 2);
  // An all-zero row gets zero scales and dequantizes to zeros.
  CHECK_EQ(q->scales[0], 0.0f);
  CHECK_EQ(q->dequant(0, 5), 0.0f);
  // The short group has its own, much smaller scale.
  CHECK_LT(q->scales[3], q->scales[2] * 0.1f);
  CHECK_NEAR(q->dequant(1, 70), w[k + 70], q->scales[3]);
}

TEST(dense_quantize_rejects_non_finite_and_handles_tiny_groups) {
  // Non-finite weights have no Q8 encoding: the quantizer must fail, not emit q = -127 or an
  // infinite scale.
  std::vector<float> w(4 * 32, 0.5f);
  w[2 * 32 + 5] = NAN;
  CHECK(!quantize_q8(w.data(), 4, 32, 16, QuantMethod::kAbsMax, 1).is_ok());
  w[2 * 32 + 5] = INFINITY;
  CHECK(!quantize_q8(w.data(), 4, 32, 16, QuantMethod::kMinMse, 1).is_ok());
  // A group whose max is so small that the scale is subnormal: zeros must stay zero.
  std::vector<float> tiny(32, 0.0f);
  tiny[3] = 1e-39f;
  auto q = quantize_q8(tiny.data(), 1, 32, 16, QuantMethod::kAbsMax, 1);
  REQUIRE_OK(q);
  for (int i = 0; i < 32; ++i) CHECK_EQ(static_cast<int>(q->q[i]), i == 3 ? 127 : 0);
}

TEST(dense_quantize_bf16_matches_float) {
  const int n = 16, k = 256;
  auto w = random_matrix(n, k, 5, false);
  std::vector<uint16_t> wb(w.size());
  for (size_t i = 0; i < w.size(); ++i) {
    wb[i] = float_to_bf16_bits(w[i]);
    w[i] = bf16_bits_to_float(wb[i]);
  }
  auto a = quantize_q8(w.data(), n, k, 128, QuantMethod::kMinMse, 1);
  auto b = quantize_q8_bf16(wb.data(), n, k, 128, QuantMethod::kMinMse, 1);
  REQUIRE_OK(a);
  REQUIRE_OK(b);
  CHECK(a->q == b->q);
  CHECK(a->scales == b->scales);
}

TEST(dense_reference_epilogue) {
  Epilogue ep;
  CHECK_NEAR(ref_epilogue(ep, 2.0, 0.0, 1.0, 0.0), 2.0, 1e-12);
  ep.alpha = 0.5f;
  ep.softcap = 30.0f;
  CHECK_NEAR(ref_epilogue(ep, 100.0, 0.0, 1.0, 0.0), 30.0 * std::tanh(50.0 / 30.0), 1e-12);
  Epilogue glu;
  glu.glu = GluKind::kSoftcapSwiGlu;
  const double g = 10.0, u = 100.0;
  CHECK_NEAR(ref_epilogue(glu, g, u, 1.0, 0.0), 4.0 * std::tanh(g / 4.0) / (1.0 + std::exp(-g)) * 25.0 * std::tanh(u / 25.0),
             1e-9);
  glu.glu = GluKind::kSilu;
  CHECK_NEAR(ref_epilogue(glu, g, u, 1.0, 0.0), g / (1.0 + std::exp(-g)) * u, 1e-9);
  Epilogue mr;
  const float dummy = 0.0f;
  mr.mul = &dummy;
  mr.residual = &dummy;
  mr.act = Activation::kSigmoid;
  CHECK_NEAR(ref_epilogue(mr, 0.0, 0.0, 3.0, 1.0), 0.5 * 3.0 + 1.0, 1e-12);
}

TEST(dense_reference_gemv) {
  // 2 x 32 weights, batch 2: check against hand sums, and the abs-sum output.
  const int n = 2, k = 32;
  std::vector<float> w(n * k), x(2 * k);
  for (int i = 0; i < n * k; ++i) w[i] = (i % 3) - 1.0f;
  for (int i = 0; i < 2 * k; ++i) x[i] = 0.25f * (i % 5);
  std::vector<float> y(2 * n);
  std::vector<double> asum;
  Epilogue ep;
  ref_dense(w.data(), nullptr, n, k, x.data(), k, 2, ep, DType::kF32, y.data(), n, &asum);
  for (int b = 0; b < 2; ++b)
    for (int r = 0; r < n; ++r) {
      double s = 0.0, a = 0.0;
      for (int i = 0; i < k; ++i) {
        s += w[r * k + i] * x[b * k + i];
        a += std::fabs(w[r * k + i] * x[b * k + i]);
      }
      CHECK_NEAR(y[b * n + r], s, 1e-6);
      CHECK_NEAR(asum[b * n + r], a, 1e-9);
    }
}

TEST(dense_q6_shape_and_enum_contract) {
  CHECK_EQ(static_cast<int>(WeightType::kQ6), 4);
  CHECK_EQ(std::string(weight_type_name(WeightType::kQ6)), "Q6");
  CHECK_OK(check_q6_shape(1, 128, 128));
  CHECK_OK(check_q6_shape(37, 3072, 128));
  CHECK(!check_q6_shape(0, 128, 128).is_ok());
  CHECK(!check_q6_shape(8, 0, 128).is_ok());
  CHECK(!check_q6_shape(8, 64, 128).is_ok());
  CHECK(!check_q6_shape(8, 200, 128).is_ok());
  CHECK(!check_q6_shape(8, 128, 0).is_ok());
  CHECK(!check_q6_shape(8, 128, 64).is_ok());
  CHECK(!check_q6_shape(8, 128, 256).is_ok());
}

TEST(dense_q6_pack_unpack_exact_bit_layout) {
  // Verify every value in [-31, 31] across all 128 positions and check exact byte-level layout.
  for (int shift = 0; shift < 63; ++shift) {
    int8_t q_in[kQ6Group];
    uint8_t u_exp[kQ6Group];
    for (int i = 0; i < kQ6Group; ++i) {
      const int v = ((i + shift) % 63) - 31;  // [-31, 31]
      q_in[i] = static_cast<int8_t>(v);
      u_exp[i] = static_cast<uint8_t>(v + 32);
    }
    uint8_t packed[kQ6BytesPerGroup];
    std::memset(packed, 0xaa, sizeof(packed));
    pack_q6_g128(q_in, packed);

    // Check ql[0..63] and qh[0..31] bit-for-bit against the binary contract.
    for (int j = 0; j < 64; ++j) {
      const uint8_t want_ql = static_cast<uint8_t>((u_exp[2 * j] & 0xFu) | ((u_exp[2 * j + 1] & 0xFu) << 4));
      CHECK_EQ(packed[j], want_ql);
    }
    for (int j = 0; j < 32; ++j) {
      const uint8_t want_qh = static_cast<uint8_t>(
          ((u_exp[4 * j] >> 4) & 3u) | (((u_exp[4 * j + 1] >> 4) & 3u) << 2) |
          (((u_exp[4 * j + 2] >> 4) & 3u) << 4) | (((u_exp[4 * j + 3] >> 4) & 3u) << 6));
      CHECK_EQ(packed[64 + j], want_qh);
    }

    int8_t q_out[kQ6Group];
    unpack_q6_g128(packed, q_out);
    for (int i = 0; i < kQ6Group; ++i) CHECK_EQ(static_cast<int>(q_out[i]), static_cast<int>(q_in[i]));

    const float scale = 0.0125f * static_cast<float>(shift + 1);
    float dq[kQ6Group];
    dequantize_q6_g128(packed, scale, dq);
    for (int i = 0; i < kQ6Group; ++i) {
      CHECK_EQ(dq[i], static_cast<float>(static_cast<int>(u_exp[i]) - 32) * scale);
    }
  }

  // Out-of-range inputs clamp to [-31, 31].
  int8_t q_clamp[kQ6Group];
  for (int i = 0; i < kQ6Group; ++i) q_clamp[i] = (i & 1) ? static_cast<int8_t>(100) : static_cast<int8_t>(-100);
  uint8_t packed[kQ6BytesPerGroup];
  int8_t q_out[kQ6Group];
  pack_q6_g128(q_clamp, packed);
  unpack_q6_g128(packed, q_out);
  for (int i = 0; i < kQ6Group; ++i) CHECK_EQ(static_cast<int>(q_out[i]), (i & 1) ? 31 : -31);
}

TEST(dense_q6_quantize_absmax_minmse_and_edge_cases) {
  const int n = 37, k = 1024;
  for (bool heavy : {false, true}) {
    const auto w = random_matrix(n, k, heavy ? 41 : 40, heavy);
    auto qa = quantize_q6(w.data(), n, k, QuantMethod::kAbsMax, 2);
    auto qm = quantize_q6(w.data(), n, k, QuantMethod::kMinMse, 2);
    REQUIRE_OK(qa);
    REQUIRE_OK(qm);
    CHECK_EQ(qa->data.size(), static_cast<size_t>(n) * (k / 128) * 96);
    CHECK_EQ(qa->scales.size(), static_cast<size_t>(n) * (k / 128));
    const auto dqa = qa->dequantize();
    int bad = 0;
    for (int r = 0; r < n; ++r) {
      for (int c = 0; c < k; ++c) {
        const int qi = qa->q_at(r, c);
        if (qi < -31 || qi > 31) ++bad;
        if (dqa[static_cast<size_t>(r) * k + c] != qa->dequant(r, c)) ++bad;
        const float s = qa->scale(r, c);
        if (std::fabs(w[static_cast<size_t>(r) * k + c] - qa->dequant(r, c)) > 0.5f * s * (1.0f + 1e-4f)) ++bad;
      }
      for (int g = 0; g < qa->groups(); ++g) {
        int qmax = 0;
        for (int c = g * 128; c < (g + 1) * 128; ++c) qmax = std::max(qmax, std::abs(static_cast<int>(qa->q_at(r, c))));
        CHECK_EQ(qmax, 31);
      }
    }
    CHECK_EQ(bad, 0);

    const QuantError ea = quant_error(w.data(), *qa);
    const QuantError em = quant_error(w.data(), *qm);
    CHECK_LE(em.rel_rms, ea.rel_rms * (1.0 + 1e-9));
    CHECK_GT(em.rel_rms, 0.0);
    if (!heavy) CHECK_LT(em.rel_rms, 0.04);
  }

  // Zero rows, tiny subnormal scale, non-finite rejection, and BF16 parity.
  std::vector<float> z(2 * 128, 0.0f);
  z[128 + 17] = 1e-39f;
  auto qz = quantize_q6(z.data(), 2, 128, QuantMethod::kAbsMax, 1);
  REQUIRE_OK(qz);
  CHECK_EQ(qz->scales[0], 0.0f);
  for (int i = 0; i < 128; ++i) {
    CHECK_EQ(qz->dequant(0, i), 0.0f);
    CHECK_EQ(static_cast<int>(qz->q_at(1, i)), i == 17 ? 31 : 0);
  }

  z[5] = NAN;
  CHECK(!quantize_q6(z.data(), 2, 128, QuantMethod::kAbsMax, 1).is_ok());
  z[5] = INFINITY;
  CHECK(!quantize_q6(z.data(), 2, 128, QuantMethod::kMinMse, 1).is_ok());

  auto wb_f = random_matrix(16, 256, 42, false);
  std::vector<uint16_t> wb(wb_f.size());
  for (size_t i = 0; i < wb_f.size(); ++i) {
    wb[i] = float_to_bf16_bits(wb_f[i]);
    wb_f[i] = bf16_bits_to_float(wb[i]);
  }
  auto qf = quantize_q6(wb_f.data(), 16, 256, QuantMethod::kMinMse, 1);
  auto qb = quantize_q6_bf16(wb.data(), 16, 256, QuantMethod::kMinMse, 1);
  REQUIRE_OK(qf);
  REQUIRE_OK(qb);
  CHECK(qf->data == qb->data);
  CHECK(qf->scales == qb->scales);
}
