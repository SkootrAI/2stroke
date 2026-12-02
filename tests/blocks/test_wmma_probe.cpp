// The probe of test_wmma_probe.h: record on a device (TS_ATTN_RECORD=1), check without it (0). Files: prefill_wmma.rec, which
// starts with the generation of the device (11 or 12). What a device must show is its generation's property, no less:
//   gfx12: the step sums of split operands, one product and split sums with an accumulator are exact, whatever the order of the
//          inner values; the others within 17 u of the absolute sum.
//   gfx11: every sum, of any operands, is within the sum over its pairs of 2 2^(E - 23) + ulp(partial) (test_attn_prefill_bound.h).
//          The order matters there, and nothing is claimed exact but the rounded sums
//          of kEight. Every result is the rule of gfx11_f16.h, bit for bit.
#include <array>
#include <cstring>
#include <map>

#include "core/test.h"
#include "gfx11_f16.h"
#include "test_attn_prefill_bound.h"
#include "test_attn_prefill_rig.h"
#include "test_wmma_probe.h"

namespace {

using namespace ts;
using namespace ts::wmma_probe;

// The two neighbours (i, i + 1) of row r as numbers.
[[maybe_unused]] std::array<float, 2> c_val(const uint16_t* m, int r, int i) { return {f16_val(m[r * 16 + i]), f16_val(m[r * 16 + i + 1])}; }

TEST(attn_prefill_wmma) {
  const char* dir = std::getenv("TWOSTROKE_ATTN_REC");
  if (!dir) SKIP("TWOSTROKE_ATTN_REC is not set");
  const std::string path = std::string(dir) + "/prefill_wmma.rec";
#if TS_ATTN_RECORD == 2
  // The record of a device that does as assumed; TWOSTROKE_ATTN_MUTATE=flush: one that takes subnormals for zero.
  FILE* f = std::fopen(path.c_str(), "wb");
  REQUIRE(f != nullptr);
  const int32_t gfx = 12;
  REQUIRE(std::fwrite(&gfx, 4, 1, f) == 1);
  const bool flush = attn_rig::Rig::mutate("flush");
  for (int i = 0; i < kCases; ++i) {
    const Case c = make_case(i);
    float out[256];
    for (int row = 0; row < 16; ++row)
      for (int col = 0; col < 16; ++col) {
        float p[16];
        for (int k = 0; k < 16; ++k) {
          const uint16_t a = c.a[row * 16 + k];
          p[k] = flush && (a & 0x7c00) == 0 ? 0.0f : f16_val(a) * f16_val(c.b[col * 16 + k]);
        }
        out[row * 16 + col] = attn_rig::step_sum(c.c[row * 16 + col], p, attn_rig::Order::kTree);
      }
    REQUIRE(std::fwrite(out, 4, 256, f) == 256);
  }
  std::fclose(f);
#elif TS_ATTN_RECORD == 1
  using attn_rig::Machine;
  FILE* f = std::fopen(path.c_str(), "wb");
  REQUIRE(f != nullptr);
  Machine& m = attn_rig::machine();
  const int32_t gfx = attn_rig::generation();
  REQUIRE(std::fwrite(&gfx, 4, 1, f) == 1);
  backend::Buffer in = attn_rig::rig_value(m.dev->alloc(kCases * kCaseBytes)), out = attn_rig::rig_value(m.dev->alloc(static_cast<size_t>(kCases) * 1024));
  constexpr int kPart = static_cast<int>(Machine::kPinned / kCaseBytes);
  for (int i = 0; i < kCases; i += kPart) {
    const int n = std::min(kPart, kCases - i);
    Case* c = static_cast<Case*>(m.pinned.data());
    for (int j = 0; j < n; ++j) c[j] = make_case(i + j);
    RIG_OK(m.dev->copy_to_device_async(in, static_cast<size_t>(i) * kCaseBytes, m.pinned.data(), static_cast<size_t>(n) * kCaseBytes, *m.st));
    RIG_OK(m.st->synchronize());
  }
  RIG_OK(m.dev->fill_bytes_async(out, 0, 0x5a, out.size(), *m.st));
  RIG_OK(run_codes(*m.st, in.as<uint16_t>(), out.as<float>(), kCases));
  RIG_OK(m.st->synchronize());
  for (int i = 0; i < kCases; i += kPart) {
    const size_t n = static_cast<size_t>(std::min(kPart, kCases - i)) * 1024;
    RIG_OK(m.dev->copy_to_host_async(m.pinned.data(), out, static_cast<size_t>(i) * 1024, n, *m.st));
    RIG_OK(m.st->synchronize());
    REQUIRE(std::fwrite(m.pinned.data(), 1, n, f) == n);
  }
  std::fclose(f);
#else
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) SKIP("no record");
  int32_t gfx = 0;
  REQUIRE(std::fread(&gfx, 4, 1, f) == 1);
  REQUIRE(gfx == 11 || gfx == 12);
  std::vector<float> got(static_cast<size_t>(kCases) * 256);
  REQUIRE(std::fread(got.data(), 4, got.size(), f) == got.size());
  char extra;
  CHECK_EQ(std::fread(&extra, 1, 1, f), 0u);
  std::fclose(f);
  long rule_wrong = 0, rounded_wrong = 0, exact_wrong = 0, bound_wrong = 0, order_wrong = 0, subnormal_results = 0;
  for (int p = 0; p < kProducts; ++p)
    for (int r = 0; r < kRanges; ++r) {
      long not_exact = 0, outside = 0, order_diff = 0, n = 0;
      double worst = 0, of_rule = 0;
      for (int t = 0; t < kTiles; ++t)
        for (int o = 0; o < kOrders; ++o) {
          const int index = ((p * kRanges + r) * kTiles + t) * kOrders + o;
          const Case c = make_case(index);
          const float* g = &got[static_cast<size_t>(index) * 256];
          const float* g0 = &got[static_cast<size_t>(index - o) * 256];
          for (int row = 0; row < 16; ++row)
            for (int col = 0; col < 16; ++col, ++n) {
              // FP64 holds a product of two FP16 numbers and, for these cases, the sum of 17 of one grid; elsewhere its error is 2^-29 of u
              float ra[16], rb[16];
              for (int i = 0; i < 16; ++i) ra[i] = f16_val(c.a[row * 16 + i]), rb[i] = f16_val(c.b[col * 16 + i]);
              rule_wrong += !(blocks_test::gfx11_f16_step(c.c[row * 16 + col], ra, rb) == g[row * 16 + col]);
              double e = c.c[row * 16 + col], mag = std::fabs(e), rule = 0;
              for (int i = 0; i < 16; ++i) {
                const float fa = f16_val(c.a[row * 16 + i]), fb = f16_val(c.b[col * 16 + i]);
                const double x = static_cast<double>(fa) * fb;
                e += x;
                mag += std::fabs(x);
                if (i % 2 == 1) rule += attn_rig::gfx11_pair_bound(c_val(c.a, row, i - 1).data(), c_val(c.b, col, i - 1).data(), e);
              }
              const double err = std::fabs(static_cast<double>(g[row * 16 + col]) - e);
              if (!(err == 0)) ++not_exact;
              if (p == kEight) rounded_wrong += rintf(g[row * 16 + col]) != e;
              if (!(err <= (gfx == 12 ? 17.0 * std::ldexp(1.0, -24) * mag : rule))) ++outside;
              if (rule > 0) of_rule = std::max(of_rule, std::isfinite(err) ? err / rule : 1e9);
              if (mag > 0) worst = std::max(worst, std::isfinite(err) ? err / mag : 1e9);
              if (std::memcmp(&g[row * 16 + col], &g0[row * 16 + col], 4) != 0 && !(g[row * 16 + col] == 0.0f && g0[row * 16 + col] == 0.0f)) ++order_diff;
              if (e != 0 && std::fabs(e) < std::ldexp(1.0, -30)) ++subnormal_results;
            }
        }
      const bool exact = p == kHiHi || p == kOne || p == kAccum || p == kEight;
      std::printf("wmma %-22s %-15s %6ld sums: %6ld not exact, %6ld change with the order, worst error %.2e of the absolute sum, %.2f of the pair rule\n", product_name(p),
                  range_name(r), n, not_exact, order_diff, worst, of_rule);
      if (exact) exact_wrong += not_exact, order_wrong += order_diff;
      bound_wrong += outside;
    }
  std::printf("wmma: the property of gfx%d\n", gfx);
  if (gfx == 12) CHECK_EQ(exact_wrong, 0);
  if (gfx == 12) CHECK_EQ(order_wrong, 0);
  CHECK_EQ(bound_wrong, 0);
  CHECK_EQ(rounded_wrong, 0);
  if (gfx == 11) CHECK_EQ(rule_wrong, 0);
  CHECK(subnormal_results > 1000);  // the data does reach products of subnormal numbers
#endif
}

#if TS_ATTN_RECORD == 0
// The data without a device: FP16 subnormals on both sides, and the split parts are FP16 numbers.
TEST(attn_prefill_wmma_data) {
  long sub_a = 0, sub_b = 0, both = 0;
  for (int i = 0; i < kCases; ++i) {
    const Case c = make_case(i);
    for (int k = 0; k < 256; ++k) {
      const auto sub = [](uint16_t h) { return (h & 0x7c00) == 0 && (h & 0x3ff) != 0; };
      CHECK((c.a[k] & 0x7c00) != 0x7c00 && (c.b[k] & 0x7c00) != 0x7c00);
      sub_a += sub(c.a[k]);
      sub_b += sub(c.b[k]);
      both += sub(c.a[k]) && sub(c.b[k]);
    }
  }
  std::printf("wmma data: %ld subnormal a, %ld subnormal b, %ld products of two\n", sub_a, sub_b, both);
  CHECK(sub_a > 10000 && sub_b > 10000 && both > 1000);
}
#endif

}  // namespace
