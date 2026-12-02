// Tests of the linear blocks against the CPU reference (src/ref: matmul, rms_norm) and against each other, in two
// processes (linear_rig.h): twostroke_record_blocks_linear runs the kernels under tools/gpu-guard.sh 0, then
// twostroke_check_blocks_linear checks the records without a device.
//
// Bars: an FP32 result must be within 2e-6 of the reference in relative norm (the
// bar of one branch from equal input), and every element within 2e-6 of the sum of |products| of its row. A BF16 result
// must be the rounding of such a value: half a BF16 step plus that tolerance. Two kernels that see the same values in
// another order (decode and prefill path) are held to the same bar. Everything else is bit for bit.
#include "linear_test_util.h"
#if TS_BLOCKS_RECORD && !TS_BLOCKS_EMU
#include "linear_fixed.h"
#endif

using namespace ts;
using namespace ts::blocks_test;
#if TS_BLOCKS_RECORD
using namespace ts::blocks;
#endif

// ---- embed ------------------------------------------------------------------------------------------------

TEST(embed_widths_and_errors) {
  Rig g("embed");
  for (int H : {1024, 4096, 5120})
    for (DType xt : {DType::kBF16, DType::kF32})
      for (int T : {1, 2, 16, 300}) {
        if (small_run() && (T == 300 || H == 4096)) continue;
        const int V = 777, ldx = H + 64;
        const Weights table{static_cast<uint64_t>(H), V, H, 0.02f};
        std::vector<int32_t> ids(T), tok_row(T), row_seq(T);
        for (int t = 0; t < T; ++t) {
          ids[t] = (t * 131 + 5) % V;
          tok_row[t] = t;
          row_seq[t] = t % kS;
        }
        ids[0] = V - 1;
        // Token row 1: an inactive batch row; 3: an unused token row; 5, 7, 9: bad ids of slots 5, 7 and 1.
        if (T >= 16) {
          row_seq[1] = -1;
          tok_row[3] = -1;
          ids[5] = V;
          ids[7] = -1;
          ids[9] = 1 << 30;
          row_seq[11] = kS;  // not a slot: the row is skipped and nothing is written outside the words
        }
        // The second call also has a table of the host: row 0 takes it, row 5 too (its id is bad and not used), row 6
        // is out of its range.
        std::vector<int32_t> er(T, -1);
        if (T == 16) {
          er[0] = 4;
          er[5] = 0;
          er[6] = 5;
        }
        const int eld = H + 8;
        const auto host_row = [&](size_t i) { return to_float(value_bf16(4, i, 1.0f)); };
        for (int call = 0; call < (T == 16 ? 2 : 1); ++call) {
#if TS_BLOCKS_RECORD
          g.reset();
          Out x(g, xt, T, H, ldx);
          EmbedArgs a;
          a.table = up(g, table);
          a.table_rows = V;
          a.width = H;
          a.step.tokens = T;
          a.step.input_ids = g.up(ids);
          a.x = x.ptr();
          a.x_type = xt;
          a.ldx = ldx;
          std::vector<uint32_t> err(kS + 2, 0);
          err[2] = 0x100u;  // a bit of another kernel stays
          a.step.tok_row = g.up(tok_row);
          a.step.row_seq = g.up(row_seq);
          a.seqs = SeqView{nullptr, g.up(err), kS};
          if (call == 1) {
            a.step.embed_row = g.up(er);
            a.embed_rows = 5;
            a.embed_ld = eld;
            const size_t n = static_cast<size_t>(5) * eld;
            if (xt == DType::kF32)
              a.embed_table = g.up<float>(n, host_row);
            else
              a.embed_table = g.up<uint16_t>(n, [&](size_t i) { return kernels::dense::float_to_bf16_bits(host_row(i)); });
          }
          REQUIRE_OK(embed(g.s(), a));
          x.save(g);
          g.save(a.seqs.error, (kS + 2) * 4);
#else
          const auto live = [&](int t) { return tok_row[t] >= 0 && row_seq[t] >= 0 && row_seq[t] < kS; };
          size_t broken = 0, wrong = 0;
          const auto got = Out(g, xt, T, H, ldx).read(g, &broken, live);
          CHECK_EQ(broken, 0u);
          for (int t = 0; t < T; ++t) {
            if (!live(t)) continue;
            const int e = call ? er[t] : -1;
            const bool ok = e >= 0 ? e < 5 : ids[t] >= 0 && ids[t] < V;
            for (int c = 0; c < H; ++c) {
              const float want = !ok ? 0.0f
                                 : e >= 0 ? host_row(static_cast<size_t>(e) * eld + c)
                                          : to_float(table.at(static_cast<size_t>(ids[t]) * H + c));
              wrong += got[static_cast<size_t>(t) * H + c] != want;
            }
          }
          CHECK_EQ(wrong, 0u);
          const auto e = g.load_as<uint32_t>(kS + 2);
          for (int q = 0; q < kS + 2; ++q) {
            const bool bad = T >= 16 && (q == 7 || q == 1 || (call ? q == 6 : q == 5));
            CHECK_EQ(e[q], (bad ? model::kErrBadToken : 0u) | (q == 2 ? 0x100u : 0u));
          }
#endif
        }
      }
}

// ---- norm -------------------------------------------------------------------------------------------------

namespace {
// Rows of several sizes: eps visible, plain, big, tiny; with a few large channels.
float norm_x(int t, int c, int H, DType xt) {
  const float sc = t % 4 == 0 ? 2e-2f : t % 4 == 1 ? 1.0f : t % 4 == 2 ? 30.0f : 1e-6f;
  float v = value(static_cast<uint64_t>(7 + H), static_cast<size_t>(t) * H + c, sc);
  if (H > 64 && c == 63 && t % 3 == 0) v = 8950.0f;
  return xt == DType::kBF16 ? to_float(kernels::dense::float_to_bf16_bits(v)) : v;
}
}  // namespace

TEST(norm_widths_against_reference) {
  Rig g("norm");
#if !TS_BLOCKS_RECORD
  double worst = 0;
  size_t n_vals = 0, n_off = 0;
#endif
  for (int H : {1, 100, 128, 1000, 1024, 4096, 5120, 8192})
    for (DType xt : {DType::kBF16, DType::kF32})
      for (int T : {1, 2, 16, 130}) {
        if (small_run() && (T == 130 || H == 4096)) continue;
        const int ld = pad64(H) + 64;
        const Weights gain{3, 1, H, 2.0f};
#if TS_BLOCKS_RECORD
        g.reset();
        Out x(g, xt, T, H, ld), h(g, DType::kBF16, T, H, ld);
        x.set(g, [&](int r, int c) { return norm_x(r, c, H, xt); });
        NormArgs a;
        a.x = x.ptr();
        a.x_type = xt;
        a.ldx = ld;
        a.gain = up(g, gain);  // NaN behind it
        a.width = H;
        a.eps = 1e-6f;
        a.step.tokens = T;
        a.h = h.bf16();
        a.ldh = ld;
        REQUIRE_OK(rmsnorm(g.s(), a));
        h.save(g);
#else
        size_t broken = 0;
        const auto got = Out(g, DType::kBF16, T, H, ld).read(g, &broken);
        CHECK_EQ(broken, 0u);
        const auto gv = host(gain);
        std::vector<float> ref(got.size()), mag(got.size()), x(H);
        for (int t = 0; t < T; ++t) {
          for (int c = 0; c < H; ++c) x[c] = norm_x(t, c, H, xt);
          ref::qwen3::rms_norm(x.data(), gv.data(), H, 1e-6, ref::qwen3::EpsPlace::kInside, &ref[static_cast<size_t>(t) * H]);
        }
        for (size_t i = 0; i < ref.size(); ++i) {
          // An element has no cancellation: the bar is relative to the element (four FP32 steps).
          mag[i] = std::fabs(ref[i]) * static_cast<float>(4.8e-7 / kBar);
          n_off += got[i] != round_bf(ref[i]);
        }
        n_vals += ref.size();
        const Diff d = compare(got, ref, mag, DType::kBF16);
        worst = std::max(worst, d.worst);
        expect(d, DType::kBF16, "norm H=" + std::to_string(H) + " T=" + std::to_string(T));
#endif
      }
#if !TS_BLOCKS_RECORD
  std::printf("    %zu values, %zu differ from the rounded reference (ties), worst %.3f of tolerance\n", n_vals, n_off, worst);
  CHECK(n_off * 10000 < n_vals);
#endif
}

TEST(norm_errors_and_rows) {
  Rig g("norm_errors");
  for (DType xt : {DType::kBF16, DType::kF32}) {
    const int H = 1024, T = 16, B = 8, ld = 1088;
    const auto x_at = [&](int t, int c) {
      if ((t == 2 && c == 1000) || (t == 10 && c == 0) || (t == 12 && c == 0)) return std::numeric_limits<float>::quiet_NaN();
      if (t == 4 && c == 3) return std::numeric_limits<float>::infinity();
      if (t == 6 && c == 1023) return -std::numeric_limits<float>::infinity();
      return to_float(value_bf16(5, static_cast<size_t>(t) * H + c, 1.0f));
    };
    std::vector<int32_t> tok_row(T), row_seq(T);
    for (int t = 0; t < T; ++t) {
      tok_row[t] = t;
      row_seq[t] = t % kS;
    }
    row_seq[10] = -1;  // NaN in an inactive row: no error
    tok_row[12] = -1;  // and in an unused token row
    row_seq[13] = kS + 3;
    // The gather form of the head; rows 6 and 7 read NaN rows without a slot.
    const std::vector<int32_t> logit = {7, -1, 2, 0, 15, -1, 10, 12}, seq = {0, 1, 2, 3, -1, -1, -1, kS};
#if TS_BLOCKS_RECORD
    g.reset();
    Out x(g, xt, T, H, ld), h(g, DType::kBF16, T, H, ld), h2(g, DType::kBF16, B, H, ld);
    x.set(g, x_at);
    NormArgs a;
    a.x = x.ptr();
    a.x_type = xt;
    a.ldx = ld;
    a.gain = g.up(std::vector<uint16_t>(H, 0x3f80));
    a.width = H;
    a.eps = 1e-6f;
    a.step.tokens = T;
    a.h = h.bf16();
    a.ldh = ld;
    a.step.tok_row = g.up(tok_row);
    a.step.row_seq = g.up(row_seq);
    a.seqs = SeqView{nullptr, g.zeros<uint32_t>(kS + 8), kS};
    REQUIRE_OK(rmsnorm(g.s(), a));
    h.save(g);
    g.save(a.seqs.error, (kS + 8) * 4);
    a.logit_rows = true;
    a.step.rows = B;
    a.h = h2.bf16();
    a.step.row_logit = g.up(logit);
    a.step.row_seq = g.up(seq);
    a.seqs.error = g.zeros<uint32_t>(kS + 8);
    REQUIRE_OK(rmsnorm(g.s(), a));
    h2.save(g);
    g.save(a.seqs.error, (kS + 8) * 4);
#else
    (void)xt;
    size_t broken = 0;
    Out(g, DType::kBF16, T, H, ld).read(g, &broken, [&](int t) { return t != 10 && t != 12 && t != 13; });
    CHECK_EQ(broken, 0u);
    auto e = g.load_as<uint32_t>(kS + 8);
    for (int q = 0; q < kS + 8; ++q) CHECK_EQ(e[q], q == 2 || q == 4 || q == 6 ? model::kErrNonFinite : 0u);
    const auto got = Out(g, DType::kBF16, B, H, ld).read(g, &broken);
    CHECK_EQ(broken, 0u);
    e = g.load_as<uint32_t>(kS + 8);
    for (int q = 0; q < kS + 8; ++q) CHECK_EQ(e[q], q == 2 ? model::kErrNonFinite : 0u);
    std::vector<float> in(H), ref(H);
    for (int r : {0, 3, 4}) {
      for (int c = 0; c < H; ++c) in[c] = x_at(logit[r], c);
      ref::qwen3::rms_norm(in.data(), nullptr, H, 1e-6, ref::qwen3::EpsPlace::kInside, ref.data());
      size_t off = 0;
      for (int c = 0; c < H; ++c) off += std::fabs(got[static_cast<size_t>(r) * H + c] - ref[c]) > 1.001 * half_ulp(ref[c]);
      CHECK_EQ(off, 0u);
    }
    for (int r : {1, 5})
      for (int c = 0; c < H; ++c) CHECK_EQ(got[static_cast<size_t>(r) * H + c], 0.0f);
#endif
  }
}

// ---- linear -----------------------------------------------------------------------------------------------

namespace {

enum Path { kAutoPath, kGemvPath, kGemmPath };
struct LinCase {
  int m;
  DType yt;
  int residual;  // 0 none, 1 other array, 2 in place
  Path path;
};

float residual_at(int r, int c, int n, DType t) {
  const float v = value(21, static_cast<size_t>(r) * n + c, 5.0f);
  return t == DType::kBF16 ? to_float(kernels::dense::float_to_bf16_bits(v)) : v;
}

#if TS_BLOCKS_RECORD

LinearPath path_of(Path p) { return p == kGemvPath ? LinearPath::kGemv : p == kGemmPath ? LinearPath::kGemm : LinearPath::kAuto; }

// Cases share the uploaded matrix: the arena is not reset here.
void record_linear(Rig& g, const LinCase& c, const Weights& w, const uint16_t* dw, int most) {
  const int ldy = pad64(w.n) + 64;
  const Inputs x{static_cast<uint64_t>(11 + c.m), c.m, w.k, w.k + 64};
  Out y(g, c.yt, c.m, w.n, ldy);
  LinearArgs a;
  a.w = desc(dw, w.n, w.k);
  a.x = up(g, x);
  a.ldx = x.ld;
  a.tokens = c.m;
  a.y = y.ptr();
  a.y_type = c.yt;
  a.ldy = ldy;
  a.path = path_of(c.path);
  if (c.residual) {
    Out other(g, c.yt, c.residual == 1 ? c.m : 1, w.n, ldy);
    const Out& r = c.residual == 1 ? other : y;
    r.set(g, [&](int i, int j) { return residual_at(i, j, w.n, c.yt); });
    a.residual = r.ptr();
    a.ld_residual = ldy;
  }
  ok_or_throw(linear(g.s(), a));
  y.save(g, pick_rows(c.m, most));
}

#else

Diff check_linear(Rig& g, const LinCase& c, const Weights& w, const std::vector<uint16_t>& hw, int most) {
  const auto pick = pick_rows(c.m, most);
  size_t broken = 0;
  const auto got = Out(g, c.yt, c.m, w.n, pad64(w.n) + 64).read(g, pick, &broken);
  CHECK_EQ(broken, 0u);
  Sums ref = ref_sums(hw, w.n, w.k, rows_of(Inputs{static_cast<uint64_t>(11 + c.m), c.m, w.k, 0}, pick));
  for (size_t i = 0; c.residual && i < pick.size(); ++i)
    for (int j = 0; j < w.n; ++j) {
      const float r = residual_at(pick[i], j, w.n, c.yt);
      ref.v[i * w.n + j] += r;
      ref.mag[i * w.n + j] += std::fabs(r);
    }
  const Diff d = compare(got, ref.v, ref.mag, c.yt);
  expect(d, c.yt, "linear " + std::to_string(w.n) + "x" + std::to_string(w.k) + " m=" + std::to_string(c.m) +
                      (c.residual ? " res" : "") + (c.path == kGemmPath ? " gemm" : c.path == kGemvPath ? " gemv" : " auto"));
  return d;
}

#endif

// All cases of one matrix.
void run_linear(Rig& g, const Weights& w, const std::vector<LinCase>& cases, int most, Diff* worst, bool print) {
#if TS_BLOCKS_RECORD
  (void)worst;
  (void)print;
  const uint16_t* dw = nullptr;
  for (size_t i = 0; i < cases.size(); ++i) {
    g.reset();
    // The matrix is the first allocation, so it stays in place over the resets.
    if (i == 0)
      dw = up(g, w);
    else
      g.raw((w.size() + 2048) * 2);
    record_linear(g, cases[i], w, dw, most);
  }
#else
  const auto hw = host(w);
  for (const LinCase& c : cases) {
    const Diff d = check_linear(g, c, w, hw, most);
    if (c.yt == DType::kF32 && d.n >= kNormElements) worst->rel = std::max(worst->rel, d.rel);
    worst->worst = std::max(worst->worst, d.worst);
    if (print && c.yt == DType::kF32 && !c.residual)
      std::printf("    %d x %d, m %d%s: %s\n", w.n, w.k, c.m, c.path == kGemmPath ? " gemm" : c.path == kGemvPath ? " gemv" : "", d.str().c_str());
  }
#endif
}

}  // namespace

TEST(linear_small_shapes) {
  Rig g("linear_small");
  Diff worst;
  for (int k : {64, 128, 1024})
    for (int n : {1, 16, 100, 127, 128, 129, 300}) {
      if (small_run() && (k == 1024 ? n != 129 : n == 300 || n == 1)) continue;
      std::vector<LinCase> cs;
      for (int m : {1, 2, 15, 16, 17, 31, 64, 127, 128, 129, 255, 257})
        for (DType yt : {DType::kBF16, DType::kF32})
          for (int res = 0; res < 3; ++res)
            if (!res || (n != 127 && m != 31)) cs.push_back(LinCase{m, yt, res, kGemmPath});
      run_linear(g, Weights{3, n, k, 0.1f}, cs, 300, &worst, false);
    }
#if !TS_BLOCKS_RECORD
  std::printf("    gemm, small shapes: %s\n", worst.str().c_str());
#endif
}

TEST(linear_decode_widths) {
  Rig g("linear_decode");
  Diff worst;
  for (auto nk : {std::pair<int, int>{1024, 1024}, {4096, 4096}, {1024, 4096}, {4096, 5120}, {1024, 12288}, {1024, 17408}}) {
    if (small_run() && nk.first != 1024) continue;
    std::vector<LinCase> cs;
    for (int b : {1, 2, 4, 5, 16})
      for (DType yt : {DType::kBF16, DType::kF32})
        for (int res : {0, 2})
          for (Path p : {kGemvPath, kGemmPath})
            cs.push_back(LinCase{b, yt, res, p});
    cs.push_back(LinCase{16, DType::kF32, 1, kAutoPath});
    run_linear(g, Weights{5, nk.first, nk.second, 0.1f}, cs, 16, &worst, true);
  }
}

TEST(linear_prefill_widths) {
  Rig g("linear_prefill");
  Diff worst;
  for (auto nk : {std::pair<int, int>{6144, 4096}, {12288, 4096}, {8192, 5120}, {4096, 12288}, {5120, 17408}, {300, 4096}, {300, 17408}}) {
    if (small_run() && nk.first != 300) continue;
    std::vector<LinCase> cs;
    for (int m : {17, 47, 128, 513, 2048})
      if (!small_run() || m <= 128)
      cs.push_back(LinCase{m, m == 513 ? DType::kBF16 : DType::kF32, m == 2048 ? 0 : m == 47 ? 2 : 1, kAutoPath});
    run_linear(g, Weights{6, nk.first, nk.second, 0.1f}, cs, 20, &worst, true);
  }
}

// Every m from 1 to 2,048: rows do not depend on the chunk (bit for bit), and nothing past the live rows is written.
#if TS_BLOCKS_RECORD
TEST(gemm_every_m_and_chunk) {
  Rig g("every_m");
  const int k = 128, M = 2048;
  for (int n : {40, 130}) {
    if (small_run()) break;
    g.reset();
    const int ldy = n + 8;
    const size_t row = static_cast<size_t>(ldy) * 4;
    const Inputs x{9, M, k, 192};
    LinearArgs a;
    a.w = desc(up(g, Weights{8, n, k, 0.1f}), n, k);
    a.x = up(g, x);
    a.ldx = x.ld;
    a.tokens = M;
    a.ldy = ldy;
    a.y_type = DType::kF32;
    a.path = LinearPath::kGemm;
    uint8_t* full = g.filled<uint8_t>((M + 2) * row, kGuard);
    uint8_t* dst = static_cast<uint8_t*>(g.raw((M + 8) * row));
    a.y = full;
    REQUIRE_OK(linear(g.s(), a));
    size_t wrong = 0, guard = 0;
    for (int m = 1; m <= M; m += n == 40 ? 1 : 37) {
      const size_t used = (m + 2) * row;  // the live rows and two more
      g.fill(dst, used, kGuard);
      a.tokens = m;
      a.y = dst;
      REQUIRE_OK(linear(g.s(), a));
      const uint8_t* raw = g.peek(dst, used);
      const uint8_t* want = g.peek(full, m * row, Gpu::kPinned / 2);
      for (int r = 0; r < m + 2; ++r) {
        const size_t live = r < m ? static_cast<size_t>(n) * 4 : 0;
        wrong += live && std::memcmp(raw + r * row, want + r * row, live) != 0;
        for (size_t i = live; i < row; ++i) guard += raw[r * row + i] != kGuard;
      }
    }
    CHECK_EQ(wrong, 0u);
    CHECK_EQ(guard, 0u);
  }
  if (small_run()) SKIP("large");
  // One chunk against 512/512/276 and 47/1,253.
  g.reset();
  const int n = 1024, k2 = 4096, kChunkRows = 1300;
  const Inputs x{13, kChunkRows, k2, k2};
  LinearArgs a;
  a.w = desc(up(g, Weights{12, n, k2, 0.1f}), n, k2);
  const uint16_t* dx = up(g, x);
  a.ldx = k2;
  a.ldy = n;
  const auto run = [&](const std::vector<int>& chunks) {
    uint16_t* y = g.zeros<uint16_t>(static_cast<size_t>(kChunkRows) * n);
    int at = 0;
    for (int c : chunks) {
      a.x = dx + static_cast<size_t>(at) * k2;
      a.y = y + static_cast<size_t>(at) * n;
      a.tokens = c;
      ok_or_throw(linear(g.s(), a));
      at += c;
    }
    return y;
  };
  const uint16_t *one = run({1300}), *two = run({47, 1253}), *three = run({512, 512, 276});
  CHECK(g.equal(one, two, static_cast<size_t>(kChunkRows) * n * 2));
  CHECK(g.equal(one, three, static_cast<size_t>(kChunkRows) * n * 2));
}
#endif

// The decode kernel and the GEMM (both tiles) compute the same sums in another order.
TEST(gemm_equals_gemv) {
  Rig g("gemm_gemv");
  for (auto nk : {std::pair<int, int>{1024, 1024}, {2048, 4096}, {1024, 5120}, {512, 12288}, {512, 17408}}) {
    const int n = nk.first, k = nk.second;
    if (small_run() && (n != 512)) continue;
    const Weights w{15, n, k, 0.1f};
#if !TS_BLOCKS_RECORD
    const auto hw = host(w);
#endif
    for (int m : {1, 2, 7, 16, 160}) {
      const Inputs x{17, m, k, k};
      std::vector<int> all;
      for (int i = 0; i < m; ++i) all.push_back(i);
#if !TS_BLOCKS_RECORD
      const float mag0 = ref_sums(hw, n, k, rows_of(x, {0})).mag[0];
#endif
      for (DType yt : {DType::kF32, DType::kBF16}) {
#if TS_BLOCKS_RECORD
        g.reset();
        LinearArgs a;
        a.w = desc(up(g, w), n, k);
        const uint16_t* dx = up(g, x);
        a.x = dx;
        a.ldx = k;
        a.tokens = m;
        a.y_type = yt;
        a.ldy = n;
        a.path = LinearPath::kGemm;
        Out ya(g, yt, m, n, n), yb(g, yt, m, n, n);
        a.y = ya.ptr();
        REQUIRE_OK(linear(g.s(), a));
        a.path = LinearPath::kGemv;
        for (int t = 0; t < m; t += 16) {
          a.x = dx + static_cast<size_t>(t) * k;
          a.y = static_cast<uint8_t*>(yb.ptr()) + static_cast<size_t>(t) * n * esize(yt);
          a.tokens = std::min(16, m - t);
          REQUIRE_OK(linear(g.s(), a));
        }
        ya.save(g);
        yb.save(g);
#else
        size_t broken = 0;
        const auto ga = Out(g, yt, m, n, n).read(g, &broken), gb = Out(g, yt, m, n, n).read(g, &broken);
        CHECK_EQ(broken, 0u);
        if (yt == DType::kF32) {
          const double rel = rel_between(ga, gb);
          CHECK(rel <= kBar);
          if (m == 160 || rel > kBar) std::printf("    %d x %d, m %d: gemm against gemv rel %.2e\n", n, k, m, rel);
        } else {
          // Equal, or neighbours when the sum is within the bar of a rounding boundary.
          size_t diff = 0, far = 0;
          for (size_t i = 0; i < ga.size(); ++i)
            if (ga[i] != gb[i]) {
              ++diff;
              far += std::fabs(ga[i] - gb[i]) > 2.0 * half_ulp(std::max(std::fabs(ga[i]), std::fabs(gb[i]))) + 4e-6 * mag0;
            }
          CHECK_EQ(far, 0u);
          CHECK(diff * 500 <= ga.size() + 5000);
          if (m == 160) std::printf("    %d x %d, m %d: %zu of %zu bf16 values differ by a rounding\n", n, k, m, diff, ga.size());
        }
#endif
      }
    }
  }
}

// The decode kernel with the inputs cut among eight waves, as some devices run it (decode_split.h), asked for
// by its configuration so that every device and the emulation run it: the bars of every other linear test, the guards, the
// kernel's own cut within the same bar, and rows that do not depend on the others of their step.
TEST(decode_split_sums) {
  Rig g("decode_split");
  namespace kd = kernels::dense;
  for (auto nk : {std::pair<int, int>{1, 4096}, {33, 4096}, {100, 4096}, {64, 12288}, {1, 1024}, {100, 1024}, {100, 2048}, {100, 3072}, {1030, 4096}, {1030, 1024}, {4096, 12288}}) {
    const int n = nk.first, k = nk.second;
    if (small_run() && n > 100) continue;
    for (bool glu : {false, true}) {
      if (glu && k != 4096 && k != 1024) continue;
      const Weights w{41, n, k, 0.1f}, wu{42, n, k, 0.1f};
      const int most = 16;
      const Inputs x{43, most, k, k + 64};
      const int ld = pad64(n) + 64;
#if TS_BLOCKS_RECORD
      g.reset();
      const uint16_t *dw = up(g, w), *du = glu ? up(g, wu) : nullptr, *dx = up(g, x);
      backend::Stream& s = g.s();
#else
      const auto hw = host(w), hu = glu ? host(wu) : std::vector<uint16_t>();
      std::vector<int> all;
      for (int i = 0; i < most; ++i) all.push_back(i);
      const Sums rw = ref_sums(hw, n, k, rows_of(x, all)), ru = glu ? ref_sums(hu, n, k, rows_of(x, all)) : Sums();
#endif
      for (DType yt : {DType::kF32, DType::kBF16}) {
        if (glu && yt == DType::kF32) continue;
#if TS_BLOCKS_RECORD
        kd::GemvArgs v;
        v.w.type = kd::WeightType::kBF16;
        v.w.n = n;
        v.w.k = k;
        v.w.data = dw;
        if (glu) {
          v.w_up = v.w;
          v.w_up.data = du;
          v.ep.glu = kd::GluKind::kSilu;
        }
        v.x_type = DType::kBF16;
        v.ldx = x.ld;
        v.y_type = yt;
        v.ldy = ld;
        kd::GemvConfig cfg = decode_split("gfx1151", v);
        CHECK_EQ(cfg.lanes_per_row, k == 1024 || k == 3072 ? 16 : 32);
        CHECK_EQ(cfg.ksplit, 8);
        const auto run = [&](int b, int first, const Out& y, int row, const kd::GemvConfig& c) {
          v.batch = b;
          v.x = dx + static_cast<size_t>(first) * x.ld;
          v.y = static_cast<uint8_t*>(y.ptr()) + static_cast<size_t>(row) * y.row_bytes();
          REQUIRE_OK(kd::gemv(s, v, c));
        };
        Out one(g, yt, most, n, ld), own(g, yt, most, n, ld);
        for (int i = 0; i < most; ++i) run(1, i, one, i, cfg);
        run(most, 0, own, 0, kd::GemvConfig{});
        for (int b : {2, 3, 4, 5, 16}) {
          Out y(g, yt, most, n, ld);
          for (int i = 0; i < most; i += b) run(std::min(b, most - i), i, y, i, cfg);
          CHECK(g.equal(one.base, y.base, one.bytes()));
        }
#if !TS_BLOCKS_EMU
        // What the engine launches is the cut of this device's architecture.
        Out eng(g, yt, most, n, ld), here(g, yt, most, n, ld);
        for (int i = 0; i < most; i += 4) {
          run(4, i, here, i, decode_split(g.dev().info().arch.c_str(), v));
          v.y = static_cast<uint8_t*>(eng.ptr()) + static_cast<size_t>(i) * eng.row_bytes();
          REQUIRE_OK(decode(s, v));
        }
        CHECK(g.equal(here.base, eng.base, here.bytes()));
#endif
        one.save(g);
        own.save(g);
#else
        size_t broken = 0;
        const auto a = Out(g, yt, most, n, ld).read(g, &broken), o = Out(g, yt, most, n, ld).read(g, &broken);
        CHECK_EQ(broken, 0u);
        std::vector<float> ref(rw.v), mag(rw.mag);
        for (size_t i = 0; glu && i < ref.size(); ++i) {
          const double gd = rw.v[i], ud = ru.v[i], sg = 1.0 / (1.0 + std::exp(-gd));
          ref[i] = static_cast<float>(gd * sg * ud);
          mag[i] = static_cast<float>(1.1 * rw.mag[i] * std::fabs(ud) + std::fabs(gd * sg) * ru.mag[i] + std::fabs(ref[i]));
        }
        const std::string what = std::to_string(n) + "x" + std::to_string(k) + (glu ? " swiglu" : "");
        const Diff d = compare(a, ref, mag, yt), e = compare(o, ref, mag, yt);
        expect(d, yt, "split sums " + what);
        expect(e, yt, "the kernel's own cut " + what);
        if (yt == DType::kF32) {
          if (a.size() >= kNormElements) CHECK(rel_between(a, o) <= kBar);
          std::printf("    %s: 8 waves: %s; own cut: %s\n", what.c_str(), d.str().c_str(), e.str().c_str());
        }
#endif
      }
    }
  }
}

// ---- SwiGLU -----------------------------------------------------------------------------------------------

TEST(swiglu_both_paths) {
  Rig rig("swiglu");
  for (auto nk : {std::pair<int, int>{1, 64}, {64, 64}, {65, 128}, {200, 1024}, {3072, 1024}, {12288, 4096}, {17408, 5120}}) {
    const int n = nk.first, k = nk.second;
    if (small_run() && n > 3072) continue;
    const Weights wg{31, n, k, 0.08f}, wu{32, n, k, 0.08f};
#if TS_BLOCKS_RECORD
    const uint16_t *dg = nullptr, *du = nullptr;
#else
    const auto hg = host(wg), hu = host(wu);
#endif
    for (int m : {1, 2, 16, 17, 129, 600}) {
      const int ldy = pad64(n) + 64;
      const Inputs x{33, m, k, k + 64};
      if (small_run() && n == 3072 && m > 17) continue;
      const auto pick = pick_rows(m, 17);
      for (Path path : {kGemvPath, kGemmPath}) {
        if (path == kGemvPath && m > 16) continue;
#if TS_BLOCKS_RECORD
        rig.reset();
        if (!dg) {
          dg = up(rig, wg);
          du = up(rig, wu);
        } else {
          rig.raw((wg.size() + 2048) * 2);
          rig.raw((wu.size() + 2048) * 2);
        }
        Out y(rig, DType::kBF16, m, n, ldy);
        SwigluArgs a;
        a.gate = desc(dg, n, k);
        a.up = desc(du, n, k);
        a.h = up(rig, x);
        a.ldh = x.ld;
        a.tokens = m;
        a.y = y.bf16();
        a.ldy = ldy;
        a.path = path_of(path);
        REQUIRE_OK(swiglu(rig.s(), a));
        y.save(rig, pick);
#else
        size_t broken = 0;
        const auto got = Out(rig, DType::kBF16, m, n, ldy).read(rig, pick, &broken);
        CHECK_EQ(broken, 0u);
        const auto in = rows_of(x, pick);
        const Sums rg = ref_sums(hg, n, k, in), ru = ref_sums(hu, n, k, in);
        std::vector<float> ref(rg.v.size()), mag(rg.v.size());
        for (size_t i = 0; i < ref.size(); ++i) {
          const double gd = rg.v[i], ud = ru.v[i], sg = 1.0 / (1.0 + std::exp(-gd));
          ref[i] = static_cast<float>(gd * sg * ud);
          mag[i] = static_cast<float>(1.1 * rg.mag[i] * std::fabs(ud) + std::fabs(gd * sg) * ru.mag[i] + std::fabs(ref[i]));  // d(silu) <= 1.1 |dg|
        }
        expect(compare(got, ref, mag, DType::kBF16), DType::kBF16,
               "swiglu " + std::to_string(n) + "x" + std::to_string(k) + " m=" + std::to_string(m));
#endif
      }
    }
  }
}

// ---- head -------------------------------------------------------------------------------------------------

TEST(head_rows_and_logits) {
  Rig g("head");
  for (int H : {1024, 4096, 5120})
    for (DType xt : {DType::kBF16, DType::kF32})
      for (int B : {1, 2, 16}) {
        const int V = 2001, T = 40, ldx = H + 64, ldl = 2048;
        const Weights w{41, V + 7, H, 0.1f}, gain{43, 1, H, 1.0f};  // more rows stored than sampled
        const auto x_at = [&](int t, int c) {
          const float v = value(42, static_cast<size_t>(t) * H + c, 1.5f);
          return xt == DType::kBF16 ? to_float(kernels::dense::float_to_bf16_bits(v)) : v;
        };
        std::vector<int32_t> logit(B), seq(B);
        for (int b = 0; b < B; ++b) {
          logit[b] = b % 5 == 4 ? -1 : (b * 7 + 3) % T;
          seq[b] = logit[b] < 0 ? -1 : b % kS;
        }
#if TS_BLOCKS_RECORD
        g.reset();
        Out x(g, xt, T, H, ldx), scratch(g, DType::kBF16, B, H, ldx), lg(g, DType::kF32, B, V, ldl);
        x.set(g, x_at);
        HeadArgs a;
        a.x = x.ptr();
        a.x_type = xt;
        a.ldx = ldx;
        a.gain = up(g, gain);
        a.eps = 1e-6f;
        a.w = desc(up(g, w), V, H);
        a.step.rows = B;
        a.step.row_logit = g.up(logit);
        a.step.row_seq = g.up(seq);
        a.seqs = SeqView{nullptr, g.zeros<uint32_t>(kS), kS};
        a.scratch = scratch.bf16();
        a.ld_scratch = ldx;
        a.logits = static_cast<float*>(lg.ptr());
        a.ld_logits = ldl;
        REQUIRE_OK(head(g.s(), a));
        scratch.save(g);
        lg.save(g);
        g.save(a.seqs.error, kS * 4);
#else
        size_t broken = 0;
        const auto h = Out(g, DType::kBF16, B, H, ldx).read(g, &broken);
        const auto got = Out(g, DType::kF32, B, V, ldl).read(g, &broken);
        CHECK_EQ(broken, 0u);
        for (uint32_t e : g.load_as<uint32_t>(kS)) CHECK_EQ(e, 0u);
        const auto gv = host(gain);
        size_t off = 0;
        for (int b = 0; b < B; ++b) {
          std::vector<float> in(H), r(H, 0.0f);
          for (int c = 0; logit[b] >= 0 && c < H; ++c) in[c] = x_at(logit[b], c);
          if (logit[b] >= 0) ref::qwen3::rms_norm(in.data(), gv.data(), H, 1e-6, ref::qwen3::EpsPlace::kInside, r.data());
          for (int c = 0; c < H; ++c) off += std::fabs(h[static_cast<size_t>(b) * H + c] - r[c]) > 1.0001 * half_ulp(r[c]);
        }
        CHECK_EQ(off, 0u);
        auto hw = host(w);
        hw.resize(static_cast<size_t>(V) * H);
        const Sums r = ref_sums(hw, V, H, h);
        expect(compare(got, r.v, r.mag, DType::kF32), DType::kF32, "head H=" + std::to_string(H) + " B=" + std::to_string(B));
        size_t nonzero = 0;
        for (int b = 0; b < B; ++b)
          for (int c = 0; logit[b] < 0 && c < V; ++c) nonzero += got[static_cast<size_t>(b) * V + c] != 0.0f;
        CHECK_EQ(nonzero, 0u);
#endif
      }
}

// ---- bit checks that need no reference: the GPU process does them with the pinned buffer only --------------

#if TS_BLOCKS_RECORD

TEST(step_end_and_gather) {
  Rig g("step_end");
  const auto is = [&](const int32_t* p, const std::vector<int32_t>& v) { return std::memcmp(g.peek(p, v.size() * 4), v.data(), v.size() * 4) == 0; };
  for (int B : {1, 2, 16, 64, 65, 200}) {
    g.reset();
    const int S = 300;
    std::vector<int32_t> seq(B + 2, 5), last(S), tok(B + 2), np(B + 2), pos(B + 2), ids(B + 2, -7);
    for (int i = 0; i < S; ++i) last[i] = 1000 + i;
    for (int b = 0; b < B + 2; ++b) {
      if (b < B) seq[b] = b % 3 == 1 ? -1 : S - 1 - b;
      tok[b] = 5000 + b;
      np[b] = 10 * b;
      pos[b] = 20 * b;
    }
    int32_t *dseq = g.up(seq), *dlast = g.up(last), *dtok = g.up(tok), *dnp = g.up(np), *dpos = g.up(pos), *dids = g.up(ids);
    REQUIRE_OK(gather_inputs(g.s(), B, dseq, dlast, dids));
    for (int b = 0; b < B; ++b) ids[b] = seq[b] < 0 ? 0 : last[seq[b]];
    CHECK(is(dids, ids));
    // Prefill form: only last_tok moves.
    REQUIRE_OK(step_end(g.s(), B, dseq, dtok, dlast, nullptr, nullptr, nullptr));
    for (int b = 0; b < B; ++b)
      if (seq[b] >= 0) last[seq[b]] = tok[b];
    CHECK(is(dlast, last));
    CHECK(is(dnp, np));
    CHECK(is(dpos, pos));
    REQUIRE_OK(step_end(g.s(), B, dseq, dtok, dlast, dnp, dpos, dids));
    for (int b = 0; b < B; ++b)
      if (seq[b] >= 0) {
        ++np[b];
        ++pos[b];
        ids[b] = tok[b];
      }
    CHECK(is(dlast, last));
    CHECK(is(dnp, np));
    CHECK(is(dpos, pos));
    CHECK(is(dids, ids));
  }
  int32_t* d = g.zeros<int32_t>(4);
  CHECK(!gather_inputs(g.s(), 0, d, d, d).is_ok());
  CHECK(!step_end(g.s(), 1, d, d, d, d, nullptr, nullptr).is_ok());
  CHECK(!step_end(g.s(), 1, d, d, d, nullptr, nullptr, d).is_ok());
}

// The launches of one layer's linear work, captured: the node counts are a budget, and a replay reads
// ids, rows and states from device memory.
TEST(graph_nodes_and_replay) {
  Rig g("graph");
  const int H = 1024, F = 3072, V = 500, T = 16;
  backend::Stream& s = g.s();
  std::vector<int32_t> ids(T), rows(T), seq(T, 0);
  for (int t = 0; t < T; ++t) rows[t] = t;
  int32_t *dids = g.zeros<int32_t>(T), *dseq = g.zeros<int32_t>(T);
  uint32_t* err = g.zeros<uint32_t>(kS);
  StepView step;
  step.rows = step.tokens = T;
  step.input_ids = dids;
  step.tok_row = step.row_logit = g.up(rows);
  step.row_seq = dseq;
  const SeqView seqs{nullptr, err, kS};
  uint16_t* x = g.zeros<uint16_t>(static_cast<size_t>(T) * H);
  uint16_t* h = g.zeros<uint16_t>(static_cast<size_t>(T) * H);
  uint16_t* q = g.zeros<uint16_t>(static_cast<size_t>(T) * H);
  uint16_t* f = g.zeros<uint16_t>(static_cast<size_t>(T) * F);
  const size_t lbytes = static_cast<size_t>(T) * V * 4;
  float *logits = g.zeros<float>(lbytes / 4), *want = g.zeros<float>(lbytes / 4);
  EmbedArgs e;
  e.table = up(g, Weights{1, V, H, 0.5f});
  e.table_rows = V;
  e.width = H;
  e.step = step;
  e.seqs = seqs;
  e.x = x;
  e.ldx = H;
  NormArgs n;
  n.x = x;
  n.ldx = H;
  n.gain = up(g, Weights{2, 1, H, 1.0f});
  n.width = H;
  n.eps = 1e-6f;
  n.step = step;
  n.seqs = seqs;
  n.h = h;
  n.ldh = H;
  LinearArgs l;
  l.w = desc(up(g, Weights{3, H, H, 0.05f}), H, H);
  l.x = h;
  l.ldx = H;
  l.tokens = T;
  l.y = q;
  l.ldy = H;
  SwigluArgs sg;
  sg.gate = desc(up(g, Weights{4, F, H, 0.05f}), F, H);
  sg.up = desc(up(g, Weights{5, F, H, 0.05f}), F, H);
  sg.h = h;
  sg.ldh = H;
  sg.tokens = T;
  sg.y = f;
  sg.ldy = F;
  LinearArgs dn;
  dn.w = desc(up(g, Weights{6, H, F, 0.05f}), H, F);
  dn.x = f;
  dn.ldx = F;
  dn.tokens = T;
  dn.y = x;
  dn.ldy = H;
  dn.residual = x;
  dn.ld_residual = H;
  HeadArgs hd;
  hd.x = x;
  hd.ldx = H;
  hd.gain = n.gain;
  hd.eps = 1e-6f;
  hd.w = desc(e.table, V, H);  // tied
  hd.step = step;
  hd.seqs = seqs;
  hd.scratch = h;
  hd.ld_scratch = H;
  hd.logits = logits;
  hd.ld_logits = V;
  const auto nodes = [&](const std::function<Status()>& fn) -> size_t {
    g.sync();
    ok_or_throw(s.begin_capture());
    const Status st = fn();
    auto gr = s.end_capture();
    ok_or_throw(st);
    ok_or_throw(gr.status());
    return gr.value()->node_count();
  };
  for (LinearPath path : {LinearPath::kGemv, LinearPath::kGemm, LinearPath::kAuto}) {
    l.path = sg.path = dn.path = path;
    CHECK_EQ(nodes([&] { return embed(s, e); }), 1u);
    CHECK_EQ(nodes([&] { return rmsnorm(s, n); }), 1u);
    CHECK_EQ(nodes([&] { return linear(s, l); }), 1u);
    CHECK_EQ(nodes([&] { return swiglu(s, sg); }), 1u);
    CHECK_EQ(nodes([&] { return linear(s, dn); }), 1u);
    CHECK_EQ(nodes([&] { return head(s, hd); }), 2u);
    CHECK_EQ(nodes([&] { return gather_inputs(s, T, dseq, dids, dids); }), 1u);
    CHECK_EQ(nodes([&] { return step_end(s, T, dseq, dids, dids, dids, dids, dids); }), 1u);
    const auto all = [&]() -> Status {
      TS_RETURN_IF_ERROR(embed(s, e));
      TS_RETURN_IF_ERROR(rmsnorm(s, n));
      TS_RETURN_IF_ERROR(linear(s, l));
      TS_RETURN_IF_ERROR(swiglu(s, sg));
      TS_RETURN_IF_ERROR(linear(s, dn));
      return head(s, hd);
    };
    g.sync();
    REQUIRE_OK(s.begin_capture());
    const Status st = all();
    auto gr = s.end_capture();
    REQUIRE_OK(st);
    REQUIRE_OK(gr);
    // Other ids, other rows, one inactive: the replay must match an eager run from the same state bit for bit.
    for (int round = 0; round < 3; ++round) {
      for (int t = 0; t < T; ++t) {
        ids[t] = (t * 17 + round * 5) % V;
        seq[t] = (t + round) % kS;
      }
      if (round == 2) seq[4] = -1;
      g.put(dids, T, [&](size_t i) { return ids[i]; });
      g.put(dseq, T, [&](size_t i) { return seq[i]; });
      const auto clear = [&] {
        for (uint16_t* a : {x, h}) g.fill(a, static_cast<size_t>(T) * H * 2, 0);
      };
      clear();
      hd.logits = want;
      REQUIRE_OK(all());
      hd.logits = logits;
      clear();
      g.fill(logits, lbytes, kGuard);
      g.sync();
      REQUIRE_OK(gr.value()->launch(s));
      CHECK(g.equal(logits, want, lbytes));
    }
    const uint32_t* er = reinterpret_cast<const uint32_t*>(g.peek(err, kS * 4));
    for (int i = 0; i < kS; ++i) CHECK_EQ(er[i], 0u);
  }
}

TEST(linear_refusals) {
  Rig g("refusals");
  backend::Stream& s = g.s();
  uint16_t* d = g.zeros<uint16_t>(1 << 20);
  uint16_t* y = g.zeros<uint16_t>(1 << 20);
  LinearArgs a;
  a.w = desc(d, 128, 128);
  a.x = d;
  a.ldx = 128;
  a.tokens = 4;
  a.y = y;
  a.ldy = 128;
  REQUIRE_OK(linear(s, a));
  const auto bad = [&](const std::function<void(LinearArgs&)>& f) {
    for (LinearPath path : {LinearPath::kGemv, LinearPath::kGemm}) {
      LinearArgs b = a;
      b.path = path;
      f(b);
      CHECK(!linear(s, b).is_ok());
    }
  };
  bad([](LinearArgs& b) { b.w.k = 112; });
  bad([](LinearArgs& b) { b.w.format = MatrixFormat::kNVFP4; });
  bad([](LinearArgs& b) { b.w.format = MatrixFormat::kFP8; });
  bad([](LinearArgs& b) { b.tokens = 0; });
  bad([](LinearArgs& b) { b.ldx = 120; });
  bad([](LinearArgs& b) { b.ldx = 132; });
  bad([](LinearArgs& b) { b.ldy = 127; });
  bad([](LinearArgs& b) { b.x = b.x + 1; });
  bad([](LinearArgs& b) { b.y_type = DType::kF16; });
  bad([](LinearArgs& b) {
    b.residual = b.y;
    b.ld_residual = 100;
  });
  LinearArgs c = a;
  c.tokens = 17;
  c.path = LinearPath::kGemv;
  CHECK(!linear(s, c).is_ok());
  SwigluArgs w;
  w.gate = desc(d, 128, 128);
  w.up = desc(d, 128, 64);
  w.h = d;
  w.ldh = 128;
  w.tokens = 4;
  w.y = y;
  w.ldy = 128;
  CHECK(!swiglu(s, w).is_ok());
  NormArgs n;
  n.x = d;
  n.ldx = 128;
  n.gain = d;
  n.width = kMaxNormWidth + 1;
  n.step.tokens = 1;
  n.h = y;
  n.ldh = 128;
  CHECK(!rmsnorm(s, n).is_ok());
  n.width = 125;
  n.ldh = 124;
  CHECK(!rmsnorm(s, n).is_ok());
  HeadArgs h;
  h.x = d;
  h.ldx = 128;
  h.gain = d;
  h.w = desc(d, 128, 128);
  h.step.rows = 17;
  h.step.row_logit = h.step.row_seq = reinterpret_cast<const int32_t*>(d);
  h.scratch = y;
  h.ld_scratch = 128;
  h.logits = reinterpret_cast<float*>(y);
  h.ld_logits = 128;
  CHECK(!head(s, h).is_ok());
  EmbedArgs e;
  e.table = d;
  e.table_rows = 4;
  e.width = 100;
  e.step.tokens = 1;
  e.step.input_ids = reinterpret_cast<const int32_t*>(d);
  e.x = y;
  e.ldx = 104;
  CHECK(!embed(s, e).is_ok());
}

// The compiled shapes of the 2 % gate and the tile variants give the bits of the library build. Values made on the
// device; comparisons through the pinned buffer.
#if !TS_BLOCKS_EMU
TEST(fixed_builds_match) {
  Rig g("fixed");
  struct Sh {
    int n, k;
    bool glu, res;
  };
  namespace kd = kernels::dense;
  backend::Stream& s = g.s();
  for (const Sh& sh : {Sh{6144, 4096, false, false}, Sh{4096, 12288, false, true}, Sh{12288, 4096, true, false},
                       Sh{5120, 17408, false, true}, Sh{17408, 5120, true, false}}) {
    g.reset();
    const size_t e = static_cast<size_t>(sh.n) * sh.k;
    const int m = 2048;
    const size_t out = static_cast<size_t>(m) * sh.n, xn = static_cast<size_t>(m) * sh.k;
    const auto rnd = [&](size_t n, uint64_t seed, float lim) {
      uint16_t* p = static_cast<uint16_t*>(g.raw(n * 2));
      ok_or_throw(kd::fill_random(s, p, DType::kBF16, n, seed, -lim, lim));
      return p;
    };
    const uint16_t* w = rnd(e, 1, 0.1f);
    const uint16_t* u = sh.glu ? rnd(e, 2, 0.1f) : nullptr;
    const uint16_t* x = rnd(xn, 3, 1.0f);
    const uint16_t* r = rnd(out, 4, 1.0f);
    uint16_t *y0 = g.zeros<uint16_t>(out), *y1 = g.zeros<uint16_t>(out);
    GemmBf16Args a;
    a.w = w;
    a.w_up = u;
    a.n = sh.n;
    a.k = sh.k;
    a.x = x;
    a.ldx = sh.k;
    a.ldy = sh.n;
    a.residual = sh.res ? r : nullptr;
    a.ld_residual = sh.n;
    for (int mm : {2048, 16}) {
      const size_t bytes = static_cast<size_t>(mm) * sh.n * 2;
      a.m = mm;
      a.y = y0;
      REQUIRE_OK(gemm_bf16(s, a));
      a.y = y1;
      for (int v = -1; v < (mm == 16 ? 5 : 2); ++v)
        for (int mf : {0, 1}) {
          if (v < 0 && mf) continue;
          g.fill(y1, bytes, kGuard);
          REQUIRE_OK(v < 0 ? blocks_fixed::gemm(s, a) : blocks_fixed::gemm_variant(s, a, v, mf));
          CHECK(g.equal(y0, y1, bytes));
        }
    }
    for (int b : {1, 4}) {
      kd::GemvArgs v;
      v.w.type = kd::WeightType::kBF16;
      v.w.n = sh.n;
      v.w.k = sh.k;
      v.w.data = w;
      v.w_up = v.w;
      v.w_up.data = u;
      v.x = x;
      v.x_type = DType::kBF16;
      v.ldx = sh.k;
      v.batch = b;
      v.y = y0;
      v.y_type = DType::kBF16;
      v.ldy = sh.n;
      v.ep.glu = sh.glu ? kd::GluKind::kSilu : kd::GluKind::kNone;
      v.ep.residual = sh.res ? r : nullptr;
      v.ep.ld_aux = sh.n;
      REQUIRE_OK(kd::gemv(s, v, decode_config(s, v)));
      v.y = y1;
      REQUIRE_OK(blocks_fixed::gemv(s, v));
      CHECK(g.equal(y0, y1, static_cast<size_t>(b) * sh.n * 2));
    }
  }
}

// A compiled copy of the decode kernel against the generic build: one shape and one batch a process (run them one by one).
void copy_matches(const char* name, int n, int k, bool residual, int batch) {
  Rig g(name);
  namespace kd = kernels::dense;
  backend::Stream& s = g.s();
  const auto rnd = [&](size_t count, uint64_t seed, float lim) {
    uint16_t* p = static_cast<uint16_t*>(g.raw(count * 2));
    ok_or_throw(kd::fill_random(s, p, DType::kBF16, count, seed, -lim, lim));
    return p;
  };
  const size_t bytes = static_cast<size_t>(batch) * n * 2, row = static_cast<size_t>(n) * 2;
  kd::GemvArgs v;
  v.w.type = kd::WeightType::kBF16;
  v.w.n = n;
  v.w.k = k;
  v.w.data = rnd(static_cast<size_t>(n) * k, 1, 0.1f);
  v.x = rnd(static_cast<size_t>(batch) * k, 3, 1.0f);
  v.x_type = DType::kBF16;
  v.ldx = k;
  v.batch = batch;
  v.y_type = DType::kBF16;
  v.ldy = n;
  const uint16_t* r = rnd(static_cast<size_t>(batch) * n, 4, 1.0f);
  if (residual) v.ep.residual = r;
  v.ep.ld_aux = n;
  uint16_t *y0 = g.filled<uint16_t>(static_cast<size_t>(batch) * n, 0), *y1 = g.filled<uint16_t>(static_cast<size_t>(batch + 1) * n, kGuard);
  std::printf("  generic\n");
  std::fflush(stdout);
  v.y = y0;
  REQUIRE_OK(kd::gemv(s, v, decode_config(s, v)));
  g.sync();
  std::printf("  copy\n");
  std::fflush(stdout);
  v.y = y1;
  CHECK(has_decode_copy(v));
  REQUIRE_OK(decode(s, v));
  g.sync();
  std::printf("  compare\n");
  std::fflush(stdout);
  CHECK(g.equal(y0, y1, bytes));
  const uint8_t* past = g.peek(reinterpret_cast<uint8_t*>(y1) + bytes, row);
  size_t touched = 0;
  for (size_t i = 0; i < row; ++i) touched += past[i] != kGuard;
  CHECK_EQ(touched, 0u);
  kd::GemvArgs o = v;
  o.batch = 5;
  CHECK(!has_decode_copy(o));
  o = v;
  o.ldx += 64;
  CHECK(!has_decode_copy(o));
  o = v;
  o.ep.residual = residual ? nullptr : r;
  CHECK(!has_decode_copy(o));
  o = v;
  o.y_type = DType::kF32;
  CHECK(!has_decode_copy(o));
}
TEST(copy_4096x4096_b1) { copy_matches("copy_4096_1", 4096, 4096, true, 1); }
TEST(copy_4096x4096_b2) { copy_matches("copy_4096_2", 4096, 4096, true, 2); }
TEST(copy_4096x4096_b3) { copy_matches("copy_4096_3", 4096, 4096, true, 3); }
TEST(copy_4096x4096_b4) { copy_matches("copy_4096_4", 4096, 4096, true, 4); }
TEST(copy_6144x4096_b1) { copy_matches("copy_6144_1", 6144, 4096, false, 1); }
TEST(copy_6144x4096_b2) { copy_matches("copy_6144_2", 6144, 4096, false, 2); }
TEST(copy_6144x4096_b3) { copy_matches("copy_6144_3", 6144, 4096, false, 3); }
TEST(copy_6144x4096_b4) { copy_matches("copy_6144_4", 6144, 4096, false, 4); }

// A compiled copy with the cut of decode_split.h against the generic build with the same cut, on any device: one shape a process.
void split_copy_matches(const char* name, int n, int k, bool glu, bool residual, bool f32) {
  Rig g(name);
  namespace kd = kernels::dense;
  backend::Stream& s = g.s();
  const auto rnd = [&](size_t count, uint64_t seed, float lim) {
    uint16_t* p = static_cast<uint16_t*>(g.raw(count * 2));
    ok_or_throw(kd::fill_random(s, p, DType::kBF16, count, seed, -lim, lim));
    return p;
  };
  const size_t el = f32 ? 4 : 2, row = static_cast<size_t>(n) * el;
  kd::GemvArgs v;
  v.w.type = kd::WeightType::kBF16;
  v.w.n = n;
  v.w.k = k;
  v.w.data = rnd(static_cast<size_t>(n) * k, 1, 0.1f);
  if (glu) {
    v.w_up = v.w;
    v.w_up.data = rnd(static_cast<size_t>(n) * k, 2, 0.1f);
    v.ep.glu = kd::GluKind::kSilu;
  }
  v.x = rnd(static_cast<size_t>(5) * k, 3, 1.0f);
  v.x_type = DType::kBF16;
  v.ldx = k;
  v.y_type = f32 ? DType::kF32 : DType::kBF16;
  v.ldy = n;
  const uint16_t* r = rnd(static_cast<size_t>(5) * n, 4, 1.0f);
  if (residual) v.ep.residual = r;
  v.ep.ld_aux = n;
  uint8_t *y0 = g.filled<uint8_t>(5 * row, 0), *y1 = g.filled<uint8_t>(6 * row, kGuard);
  v.batch = 1;
  const kd::GemvConfig cut = decode_split("gfx1151", v);
  for (int b = 1; b <= 4; ++b) {
    v.batch = b;
    v.y = y0;
    REQUIRE_OK(kd::gemv(s, v, cut));
    g.fill(y1, 6 * row, kGuard);
    v.y = y1;
    CHECK(has_split_copy(v, cut));
    REQUIRE_OK(decode_split_copy(s, v, cut));
    g.sync();
    CHECK(g.equal(y0, y1, static_cast<size_t>(b) * row));
    g.fill(y0, row, kGuard);
    g.sync();
    CHECK(g.equal(y0, y1 + static_cast<size_t>(b) * row, row));
  }
  kd::GemvArgs o = v;
  o.batch = 5;
  CHECK(!has_split_copy(o, cut));
  CHECK(!has_split_copy(v, kd::GemvConfig{}));
  o = v;
  o.ldx += 64;
  CHECK(!has_split_copy(o, cut));
  o = v;
  o.ep.residual = residual ? nullptr : r;
  CHECK(!has_split_copy(o, cut));
  o = v;
  o.y_type = f32 ? DType::kBF16 : DType::kF32;
  CHECK(!has_split_copy(o, cut));
}
TEST(split_copy_4096x4096) { split_copy_matches("split_copy_o", 4096, 4096, false, true, false); }
TEST(split_copy_6144x4096) { split_copy_matches("split_copy_qkv", 6144, 4096, false, false, false); }
TEST(split_copy_4096x12288) { split_copy_matches("split_copy_down", 4096, 12288, false, true, false); }
TEST(split_copy_4096x1024) { split_copy_matches("split_copy_qkv06", 4096, 1024, false, false, false); }
TEST(split_copy_1024x2048) { split_copy_matches("split_copy_o06", 1024, 2048, false, true, false); }
TEST(split_copy_3072x1024_swiglu) { split_copy_matches("split_copy_gate06", 3072, 1024, true, false, false); }
TEST(split_copy_1024x3072) { split_copy_matches("split_copy_down06", 1024, 3072, false, true, false); }
TEST(split_copy_151669x1024) { split_copy_matches("split_copy_head06", 151669, 1024, false, false, true); }

#endif  // !TS_BLOCKS_EMU
#endif  // TS_BLOCKS_RECORD
