// GPU tests of the attention kernels (src/kernels/attn) against the CPU reference
// (kernels/attn/attn_ref.h). Every test runs on each visible device. Run under the GPU flocks.
//
// Tolerances. The reference computes dots in double and the kernels in FP32 (decode: packed f16 dot
// products; prefill: WMMA). A score is rounded to bf16 three times, so a last-bit difference of the
// FP32 dot can move a score by one bf16 ulp (rare: about 1 in 2,000 scores). The kernels also keep the
// softmax weights in FP32 (decode) or f16 (prefill), where the reference rounds them to bf16.
//  - Against the reference with FP32 weights ("engine procedure"): an output element may differ by
//    2 bf16 ulps + 2e-3; at most 0.2 % of the elements may exceed that (score flips on a dominant key),
//    and none by more than 0.1.
//  - Against the reference with bf16 weights (the model description's procedure): RMS difference below 1 % of the RMS
//    output, max below 0.15.
// A wrong mask, position, bias, conv tap or cache slot gives O(1) differences in many elements.
//  - Keys and values in the cache and the conv frames: exact codes, except a key / value element may
//    differ by one code step where the norm (FP32 versus double) lands on a rounding boundary (at most
//    1e-3 of the elements).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "core/test.h"
#include "attn_harness.h"

using namespace ts::backend;
using namespace ts::attn_test;
using ts::kernels::attn::AttnConfig;

namespace {

Backend* backend_or_null() {
  static auto backend = create_default_backend();
  return backend.is_ok() ? backend->get() : nullptr;
}

void for_each_device(const std::function<void(Device&, Stream&)>& fn) {
  Backend* b = backend_or_null();
  if (!b) SKIP("no GPU backend");
  for (int i = 0; i < b->device_count(); ++i) {
    auto dev = b->open_device(i);
    REQUIRE_OK(dev);
    auto stream = (*dev)->create_stream();
    REQUIRE_OK(stream);
    fn(**dev, **stream);
  }
}

float bf16_ulp(float x) {
  const float a = std::fabs(x);
  if (a < 1e-30f) return 1e-30f;
  const int e = std::ilogb(a);
  return std::ldexp(1.0f, e - 7);
}

struct Stats {
  double max_engine = 0, max_spec = 0, se_spec = 0, ss_ref = 0;
  size_t n = 0, bad = 0;
  void add(float gpu, float eng, float spec) {
    const double de = std::fabs(static_cast<double>(gpu) - eng);
    const double ds = std::fabs(static_cast<double>(gpu) - spec);
    max_engine = std::max(max_engine, de);
    max_spec = std::max(max_spec, ds);
    se_spec += ds * ds;
    ss_ref += static_cast<double>(spec) * spec;
    if (de > 2.0 * bf16_ulp(eng) + 2e-3) ++bad;
    ++n;
  }
  void check(const char* what) {
    const double rms_ratio = ss_ref > 0 ? std::sqrt(se_spec / ss_ref) : 0.0;
    std::printf("    %-28s n=%zu  max|d| engine %.4g spec %.4g  rms(d)/rms %.3g  beyond tol %zu\n", what, n, max_engine,
                max_spec, rms_ratio, bad);
    CHECK_GT(n, 0u);
    CHECK_LE(static_cast<double>(bad), 2e-3 * static_cast<double>(n));
    CHECK_LT(max_engine, 0.1);
    CHECK_LT(max_spec, 0.15);
    CHECK_LT(rms_ratio, 1e-2);
  }
};

// Compares the outputs of the given (token row, sequence, position) triples with the reference.
void compare_rows(Harness& hs, const std::vector<std::array<int, 3>>& rows, Stats* st) {
  if (rows.empty()) return;
  REQUIRE_OK(hs.stream().synchronize());
  // group by sequence for the reference
  for (int seq = 0; seq < 16; ++seq) {
    std::vector<int64_t> pos;
    std::vector<int> trow;
    for (const auto& r : rows)
      if (r[1] == seq) {
        pos.push_back(r[2]);
        trow.push_back(r[0]);
      }
    if (pos.empty()) continue;
    auto& ref = hs.ref(seq);
    ref.ensure(*std::max_element(pos.begin(), pos.end()));
    std::vector<float> eng, spec;
    ref.attend_many(pos, false, &eng);
    ref.attend_many(pos, true, &spec);
    for (size_t i = 0; i < pos.size(); ++i) {
      const std::vector<float> g = hs.out_row(trow[i]);
      for (int c = 0; c < ts::model::kQDim; ++c) st->add(g[c], eng[i * ts::model::kQDim + c], spec[i * ts::model::kQDim + c]);
    }
  }
}

// Checks the cache codes of the given positions and the conv frames of the last 3 positions.
void check_state(Harness& hs, int seq, const std::vector<int>& positions) {
  REQUIRE_OK(hs.stream().synchronize());
  auto& ref = hs.ref(seq);
  const int n = hs.npast(seq);
  ref.ensure(n - 1);
  size_t total = 0, off = 0, offbig = 0;
  for (int p : positions) {
    const std::vector<uint32_t> codes = hs.cache_codes(seq, p);
    REQUIRE(!codes.empty());
    for (int c = 0; c < ts::model::kKvDim; ++c) {
      const uint32_t rk = ref.key_code(p, c), rv = ref.value_code(p, c);
      const uint32_t gk = codes[c], gv = codes[ts::model::kKvDim + c];
      total += 2;
      for (int kv = 0; kv < 2; ++kv) {
        const uint32_t a = kv ? gv : gk, b = kv ? rv : rk;
        if (a != b) {
          ++off;
          if ((a > b ? a - b : b - a) > 1) ++offbig;
        }
      }
    }
  }
  std::printf("    cache codes: %zu checked, %zu differ (%zu by more than one step)\n", total, off, offbig);
  // The test data must exercise both sides of every L2 clip (attn_common.h proj_test_range).
  const auto cc = ref.clip_counts();
  std::printf("    clipped heads: q %ld/%ld, k %ld/%ld, rel %ld/%ld\n", cc.q_clipped, cc.q_total, cc.k_clipped,
              cc.k_total, cc.r_clipped, cc.r_total);
  CHECK(cc.q_clipped > 0 && cc.q_clipped < cc.q_total);
  CHECK(cc.k_clipped > 0 && cc.k_clipped < cc.k_total);
  CHECK(cc.r_clipped > 0 && cc.r_clipped < cc.r_total);
  CHECK_EQ(offbig, 0u);
  CHECK_LE(static_cast<double>(off), 1e-3 * static_cast<double>(total) + 1);
  for (int p = std::max(0, n - 3); p < n; ++p) {
    const std::vector<uint16_t> f = hs.conv_frame(seq, p);
    size_t bad = 0;
    for (int c = 0; c < ts::model::kKvDim; ++c) {
      if (f[c] != ts::kernels::attn::proj_test_value(1 + seq, p, ts::model::kProjK + c)) ++bad;
      if (f[ts::model::kKvDim + c] != ts::kernels::attn::proj_test_value(1 + seq, p, ts::model::kProjV + c)) ++bad;
    }
    CHECK_EQ(bad, 0u);
  }
}

void expect_no_errors(Harness& hs) {
  const std::vector<uint32_t> e = hs.errors();
  for (size_t s = 0; s < e.size(); ++s) CHECK_EQ(e[s], 0u);
}

const char* dtype_name(ts::model::KvDType t) { return t == ts::model::KvDType::kF16 ? "f16" : "fp8"; }

// Prefill a chunk, then decode one token at a time across the window edge (positions 1022..1026).
void window_edge_case(Device& d, Stream& s, int visit, ts::model::KvDType dt) {
  HarnessConfig cfg;
  cfg.visit = visit;
  cfg.dtype = dt;
  cfg.max_seqs = 1;
  cfg.max_rows = 1;
  cfg.max_tokens = 1024;
  cfg.max_ctx = 2048;
  Harness hs(d, s, cfg);
  std::printf("  %s visit %d (%s), %s\n", d.info().arch.c_str(), visit, hs.global() ? "global" : "local", dtype_name(dt));
  Stats pre, dec;
  hs.prepare({{0, 1000}}, false);
  REQUIRE_OK(hs.run());
  std::vector<std::array<int, 3>> rows;
  for (int i = 0; i < 1000; i += 37) rows.push_back({i, 0, i});
  for (int i = 995; i < 1000; ++i) rows.push_back({i, 0, i});
  compare_rows(hs, rows, &pre);
  for (int p = 1000; p < 1031; ++p) {
    hs.prepare({{0, 1}}, true);
    REQUIRE_OK(hs.run());
    compare_rows(hs, {{0, 0, p}}, &dec);
  }
  expect_no_errors(hs);
  pre.check("prefill 1000");
  dec.check("decode 1000..1030");
  // After 1031 tokens a local ring holds positions 7..1030.
  check_state(hs, 0, {7, 15, 16, 999, 1000, 1022, 1023, 1024, 1025, 1026, 1030});
}

}  // namespace

TEST(attn_decode_window_edge_local) {
  for_each_device([](Device& d, Stream& s) {
    window_edge_case(d, s, 0, ts::model::KvDType::kF16);
    window_edge_case(d, s, 0, ts::model::KvDType::kFp8E4M3);
  });
}

TEST(attn_decode_window_edge_global) {
  for_each_device([](Device& d, Stream& s) {
    window_edge_case(d, s, 5, ts::model::KvDType::kF16);
    window_edge_case(d, s, 29, ts::model::KvDType::kFp8E4M3);  // layer 17 pass 2: slot 35
  });
}

// Chunked prefill across the window edge, then a decode step; every row checked.
TEST(attn_prefill_chunk_boundaries) {
  for_each_device([](Device& d, Stream& s) {
    for (int visit : {20, 11}) {  // layer 8 pass 2 (local, slot 26); layer 11 pass 1 (global)
      HarnessConfig cfg;
      cfg.visit = visit;
      cfg.max_seqs = 1;
      cfg.max_rows = 1;
      cfg.max_tokens = 1024;
      cfg.max_ctx = 2048;
      Harness hs(d, s, cfg);
      std::printf("  %s visit %d (%s)\n", d.info().arch.c_str(), visit, hs.global() ? "global" : "local");
      Stats st;
      const int chunks[] = {700, 330, 1, 2, 300, 1};
      for (int c : chunks) {
        const int n0 = hs.npast(0);
        hs.prepare({{0, c}}, c == 1 && n0 % 2 == 1);  // some single tokens in prefill mode, some in decode mode
        REQUIRE_OK(hs.run());
        std::vector<std::array<int, 3>> rows;
        for (int i = 0; i < c; i += (n0 == 0 ? 7 : 1)) rows.push_back({i, 0, n0 + i});
        compare_rows(hs, rows, &st);
      }
      expect_no_errors(hs);
      st.check("chunks 700+330+1+2+300+1");
      check_state(hs, 0, {1001, 1029, 1030, 1031, 1032, 1333});
    }
  });
}

// Several sequences of different lengths in one batch, prefill and decode, with inactive bucket rows.
TEST(attn_batch_mixed_lengths) {
  for_each_device([](Device& d, Stream& s) {
    for (int visit : {3, 5}) {
      for (auto dt : {ts::model::KvDType::kF16, ts::model::KvDType::kFp8E4M3}) {
        HarnessConfig cfg;
        cfg.visit = visit;
        cfg.dtype = dt;
        cfg.max_seqs = 4;
        cfg.max_rows = 8;
        cfg.max_tokens = 2048;
        cfg.max_ctx = 4096;
        Harness hs(d, s, cfg);
        std::printf("  %s visit %d (%s), %s\n", d.info().arch.c_str(), visit, hs.global() ? "global" : "local",
                    dtype_name(dt));
        Stats st;
        // step 1: three fresh prompts of different lengths, an inactive row between them
        hs.prepare({{0, 37}, {-1, 0}, {1, 1100}, {2, 5}}, false);
        REQUIRE_OK(hs.run());
        std::vector<std::array<int, 3>> rows;
        for (int i = 0; i < 37; ++i) rows.push_back({hs.token_row(0) + i, 0, i});
        for (int i = 0; i < 1100; i += 13) rows.push_back({hs.token_row(2) + i, 1, i});
        for (int i = 0; i < 5; ++i) rows.push_back({hs.token_row(3) + i, 2, i});
        compare_rows(hs, rows, &st);
        // step 2: mixed prefill step: a long continuation, one token, a new sequence
        hs.prepare({{1, 900}, {0, 1}, {3, 64}, {2, 3}}, false);
        REQUIRE_OK(hs.run());
        rows.clear();
        for (int i = 0; i < 900; i += 11) rows.push_back({hs.token_row(0) + i, 1, 1100 + i});
        rows.push_back({hs.token_row(1), 0, 37});
        for (int i = 0; i < 64; i += 3) rows.push_back({hs.token_row(2) + i, 3, i});
        for (int i = 0; i < 3; ++i) rows.push_back({hs.token_row(3) + i, 2, 5 + i});
        compare_rows(hs, rows, &st);
        // decode steps: 4 live rows + padding rows, different lengths (38.., 2000.., 8.., 64..)
        for (int k = 0; k < 6; ++k) {
          std::vector<RowSpec> spec = {{2, 1}, {-1, 0}, {0, 1}, {1, 1}, {3, 1}, {-1, 0}};
          std::vector<int> np = {hs.npast(2), 0, hs.npast(0), hs.npast(1), hs.npast(3)};
          hs.prepare(spec, true);
          REQUIRE_OK(hs.run());
          compare_rows(hs, {{0, 2, np[0]}, {2, 0, np[2]}, {3, 1, np[3]}, {4, 3, np[4]}}, &st);
        }
        expect_no_errors(hs);
        st.check("batch prefill + decode");
        check_state(hs, 1, {1500, 1999, 2000, 2005});
        check_state(hs, 2, {0, 1, 7, 13});
      }
    }
  });
}

// Global layer, 40K context: chunked prefill of 4096-token chunks (crossing log_scaling_n_floor), rows
// sampled per chunk, then decode steps with split-K at several split sizes.
TEST(attn_long_context_40k) {
  for_each_device([](Device& d, Stream& s) {
    for (auto dt : {ts::model::KvDType::kF16, ts::model::KvDType::kFp8E4M3}) {
      for (int visit : {47, 46}) {  // layer 23 (global) and layer 22 (local)
        HarnessConfig cfg;
        cfg.visit = visit;
        cfg.dtype = dt;
        cfg.max_seqs = 1;
        cfg.max_rows = 1;
        cfg.max_tokens = 4096;
        cfg.max_ctx = 41000;
        Harness hs(d, s, cfg);
        std::printf("  %s visit %d (%s), %s\n", d.info().arch.c_str(), visit, hs.global() ? "global" : "local",
                    dtype_name(dt));
        Stats pre, dec;
        const int total = 40960;
        for (int n0 = 0; n0 < total; n0 += 4096) {
          hs.prepare({{0, 4096}}, false);
          REQUIRE_OK(hs.run());
          std::vector<std::array<int, 3>> rows;
          for (int i : {0, 1, 31, 32, 1023, 1024, 2047, 4094, 4095}) rows.push_back({i, 0, n0 + i});
          compare_rows(hs, rows, &pre);
        }
        int k = 0;
        for (int chunk : {0, 1024, 512, 256, 64}) {
          for (int rep = 0; rep < 2; ++rep, ++k) {
            const int p = hs.npast(0);
            hs.prepare({{0, 1}}, true);
            AttnConfig ac;
            ac.decode_chunk = chunk;
            REQUIRE_OK(hs.run(ac));
            compare_rows(hs, {{0, 0, p}}, &dec);
          }
        }
        expect_no_errors(hs);
        pre.check("prefill 10 x 4096");
        dec.check("decode, splits 1024..64");
        check_state(hs, 0, {40000, 40959, 40960, total + k - 1});
      }
    }
  });
}

// Device error words and host-side argument checks.
TEST(attn_errors) {
  for_each_device([](Device& d, Stream& s) {
    HarnessConfig cfg;
    cfg.visit = 5;
    cfg.max_seqs = 2;
    cfg.max_rows = 2;
    cfg.max_tokens = 64;
    cfg.max_ctx = 256;
    Harness hs(d, s, cfg);
    hs.prepare({{0, 20}, {1, 20}}, false);
    REQUIRE_OK(hs.run());
    expect_no_errors(hs);
    // a missing block: sequence 1 loses block 0, then decodes (the access is skipped and flagged)
    hs.clear_block(1, 0);
    hs.prepare({{0, 1}, {1, 1}}, true);
    REQUIRE_OK(hs.run());
    std::vector<uint32_t> e = hs.errors();
    CHECK_EQ(e[0], 0u);
    CHECK((e[1] & ts::model::kErrKvBlockMissing) != 0);
    hs.clear_errors();
    // past the cap
    hs.set_cap(0, 21);
    hs.prepare({{0, 1}}, true);
    REQUIRE_OK(hs.run());
    e = hs.errors();
    CHECK((e[0] & ts::model::kErrPastCap) != 0);
    // argument checks
    ts::model::VisitCtx c = hs.ctx();
    c.visit = 48;
    CHECK(ts::kernels::attn::attention(s, c).code() == ts::StatusCode::kInvalidArgument);
    c = hs.ctx();
    c.kv.global_table = nullptr;
    CHECK(ts::kernels::attn::attention(s, c).code() == ts::StatusCode::kInvalidArgument);
    c = hs.ctx();
    AttnConfig bad;
    bad.decode_chunk = 100;
    CHECK(ts::kernels::attn::attention_with_config(s, c, bad).code() == ts::StatusCode::kInvalidArgument);
  });
}

// Pure host checks of the shared number formats.
TEST(attn_formats_host) {
  using namespace ts::kernels::attn;
  // e4m3: every code round-trips (except NaN), and encoding rounds to nearest even with saturation.
  for (int c = 0; c < 256; ++c) {
    if ((c & 0x7f) == 0x7f) continue;
    const float v = e4m3_to_f32(static_cast<uint8_t>(c));
    const uint8_t back = f32_to_e4m3(v);
    if (c == 0x80) CHECK_EQ(back, 0x80);
    else CHECK_EQ(static_cast<int>(back), c);
  }
  CHECK_EQ(f32_to_e4m3(1000.0f), 0x7e);
  CHECK_EQ(f32_to_e4m3(-1000.0f), 0xfe);
  CHECK_EQ(f32_to_e4m3(1.0625f), 0x38);   // halfway 1.0 / 1.125 -> even (1.0)
  CHECK_EQ(f32_to_e4m3(1.1875f), 0x3a);   // halfway 1.125 / 1.25 -> even (1.25)
  CHECK_EQ(f32_to_e4m3(0.0009765625f), 0x00);  // 2^-10: halfway 0 / 2^-9 -> 0
  CHECK_EQ(f32_to_e4m3(0.0029296875f), 0x02);  // 1.5 * 2^-9 -> 2^-8
  for (uint32_t h = 0; h < 0x7c00; ++h) {
    const float v = f16_bits_to_f32(static_cast<uint16_t>(h));
    CHECK_EQ(static_cast<uint32_t>(f32_to_f16_bits(v)), h);
  }
  CHECK_EQ(f32_to_f16_bits(1.0f + 1.0f / 2048), 0x3c00);  // halfway -> even
  CHECK_EQ(decode_split(1, 1024).nsplit, 1);
  CHECK_EQ(decode_split(8, 1025).nsplit, 2);
  CHECK_EQ(decode_split(1, 131072).chunk, 1024);
  CHECK_EQ(decode_split(1, 40960, 256).nsplit, 160);
  for (int rows : {1, 3, 16})
    for (int keys = 1; keys < 70000; keys += 997) {
      const DecodeSplit sp = decode_split(rows, keys);
      CHECK(sp.chunk % 16 == 0 && sp.chunk <= kDecodeMaxChunk && sp.chunk * sp.nsplit >= keys);
    }
}

