// Tests of the NVFP4 kernels (blocks/nvfp4.h) in the record / check split of linear_rig.h: twostroke_record_blocks_nvfp4
// runs the kernels, twostroke_check_blocks_nvfp4 checks against the CPU decode (blocks/nvfp4_format.h) and ref::matmul.
//
// Bars: one-hot inputs give (e * s) * S bit for bit, for every code and every legal scale byte. Products: as the BF16
// blocks, 2e-6 in relative norm for FP32 outputs, half a BF16 step more for BF16 outputs.
#include "linear_test_util.h"

#include "blocks/nvfp4_format.h"
#include "gfx11_bf16.h"
#if TS_BLOCKS_RECORD
#include "blocks/nvfp4.h"
#include "blocks/nvfp4_table.h"
#include "linear_fixed.h"
#endif

using namespace ts;
using namespace ts::blocks_test;
#if TS_BLOCKS_RECORD
using namespace ts::blocks;
#endif

namespace {

uint8_t hash_byte(uint64_t seed, size_t i) {
  uint64_t z = (static_cast<uint64_t>(i) + seed * 0x9e3779b97f4a7c15ull + 1) * 0xbf58476d1ce4e5b9ull;
  z ^= z >> 29;
  z *= 0x94d049bb133111ebull;
  z ^= z >> 32;
  return static_cast<uint8_t>(z >> 13);
}

// A matrix by index functions over the stored (row-major) bytes.
struct Nv {
  uint64_t seed;
  int n, k;
  std::vector<std::pair<int, float>> segs;  // end row, S
  bool all_scales = false;                  // every legal scale byte, zero and subnormal too; else 0x28 .. 0x7e

  size_t codes() const { return blocks::nvfp4::code_bytes(n, k); }
  size_t scales() const { return blocks::nvfp4::scale_bytes(n, k); }
  uint8_t code(size_t i) const { return hash_byte(seed, i); }
  uint8_t scale(size_t i) const {
    const int b = hash_byte(seed + 77, i);
    return static_cast<uint8_t>(all_scales ? b % 0x7f : 0x28 + b % 0x57);
  }
  float s(int row) const {
    for (const auto& g : segs)
      if (row < g.first) return g.second;
    return segs.back().second;
  }
};

#if TS_BLOCKS_RECORD

struct DevNv {
  MatrixDesc d;
};
// The T16 planes, written straight from the index functions; bytes behind them are 0xff (NaN scales, -6 codes).
DevNv up_nv(Rig& g, const Nv& m) {
  const size_t K = static_cast<size_t>(m.k);
  uint8_t* c = g.up<uint8_t>(m.codes() + 4096, [&](size_t i) -> uint8_t {
    if (i >= m.codes()) return 0xff;
    const size_t band = i / (8 * K), o = i % (8 * K), chunk = o / 256, r = o % 256 / 16, b = o % 16;
    return m.code((band * 16 + r) * (K / 2) + chunk * 16 + b);
  });
  uint8_t* s = g.up<uint8_t>(m.scales() + 4096, [&](size_t i) -> uint8_t {
    if (i >= m.scales()) return 0xff;
    const size_t band = i / K, o = i % K, word = o / 64, r = o % 64 / 4, b = o % 4;
    return m.scale((band * 16 + r) * (K / 16) + word * 4 + b);
  });
  DevNv v;
  v.d.n = m.n;
  v.d.k = m.k;
  v.d.format = MatrixFormat::kNVFP4;
  v.d.data = c;
  v.d.scales = s;
  v.d.num_segments = static_cast<int>(m.segs.size());
  int at = 0;
  for (size_t i = 0; i < m.segs.size(); ++i) {
    v.d.segments[i] = ScaleSegment{at, m.segs[i].first, 1, m.segs[i].second};
    at = m.segs[i].first;
  }
  return v;
}
// The same allocations without the uploads, after a reset that kept the bytes.
DevNv again(Rig& g, const Nv& m, DevNv v) {
  g.raw(m.codes() + 4096);
  g.raw(m.scales() + 4096);
  return v;
}

#else

std::vector<float> host_f(const Nv& m) {
  std::vector<float> w(static_cast<size_t>(m.n) * m.k);
  ref::Pool::global().parallel_for(m.n, [&](int64_t r) {
    std::vector<uint8_t> c(m.k / 2), s(m.k / 16);
    for (size_t i = 0; i < c.size(); ++i) c[i] = m.code(static_cast<size_t>(r) * c.size() + i);
    for (size_t i = 0; i < s.size(); ++i) s[i] = m.scale(static_cast<size_t>(r) * s.size() + i);
    blocks::nvfp4::decode_row(c.data(), s.data(), m.k, m.s(static_cast<int>(r)), &w[static_cast<size_t>(r) * m.k]);
  });
  return w;
}
Sums sums_f(const std::vector<float>& w, int n, int k, const std::vector<float>& a) {
  const int64_t R = static_cast<int64_t>(a.size() / k);
  Sums s;
  s.v.resize(static_cast<size_t>(R) * n);
  s.mag.resize(s.v.size());
  ref::matmul(a.data(), R, ref::F32Rows(w.data(), n, k), s.v.data(), ref::Pool::global());
  std::vector<float> aa(a), wa(w);
  for (auto& v : aa) v = std::fabs(v);
  for (auto& v : wa) v = std::fabs(v);
  ref::matmul(aa.data(), R, ref::F32Rows(wa.data(), n, k), s.mag.data(), ref::Pool::global());
  return s;
}

#endif

float residual_v(int r, int c, int n, DType t) {
  const float v = value(21, static_cast<size_t>(r) * n + c, 3.0f);
  return t == DType::kBF16 ? to_float(kernels::dense::float_to_bf16_bits(v)) : v;
}

enum Via { kGemv, kGemm, kLinearAuto };

struct Case {
  int m;
  DType yt;
  int residual;  // 0 none, 1 other array, 2 in place
  Via via;
};

#if TS_BLOCKS_RECORD

Status call(Rig& g, Via via, const Nvfp4Args& a) {
  switch (via) {
    case kGemv: return nvfp4_gemv(g.s(), a);
    case kGemm: return nvfp4_gemm(g.s(), a);
    case kLinearAuto: break;
  }
  LinearArgs l;
  l.w = a.w;
  l.x = a.x;
  l.ldx = a.ldx;
  l.tokens = a.tokens;
  l.y = a.y;
  l.y_type = a.y_type;
  l.ldy = a.ldy;
  l.residual = a.residual;
  l.ld_residual = a.ld_residual;
  return linear(g.s(), l);
}

#endif

void run(Rig& g, const Nv& m, const std::vector<Case>& cases, int most, Diff* worst, bool print) {
#if TS_BLOCKS_RECORD
  (void)worst;
  (void)print;
  DevNv dv;
  for (size_t i = 0; i < cases.size(); ++i) {
    const Case& c = cases[i];
    g.reset();
    dv = i == 0 ? up_nv(g, m) : again(g, m, dv);
    const int ldy = pad64(m.n) + 64;
    const Inputs x{static_cast<uint64_t>(11 + c.m), c.m, m.k, m.k + 64};
    Out y(g, c.yt, c.m, m.n, ldy);
    Nvfp4Args a;
    a.w = dv.d;
    a.x = up(g, x);
    a.ldx = x.ld;
    a.tokens = c.m;
    a.y = y.ptr();
    a.y_type = c.yt;
    a.ldy = ldy;
    if (c.residual) {
      Out other(g, c.yt, c.residual == 1 ? c.m : 1, m.n, ldy);
      const Out& r = c.residual == 1 ? other : y;
      r.set(g, [&](int row, int col) { return residual_v(row, col, m.n, c.yt); });
      a.residual = r.ptr();
      a.ld_residual = ldy;
    }
    ok_or_throw(call(g, c.via, a));
    y.save(g, pick_rows(c.m, most));
  }
#else
  const auto w = host_f(m);
  for (const Case& c : cases) {
    const auto pick = pick_rows(c.m, most);
    size_t broken = 0;
    const auto got = Out(g, c.yt, c.m, m.n, pad64(m.n) + 64).read(g, pick, &broken);
    CHECK_EQ(broken, 0u);
    Sums ref = sums_f(w, m.n, m.k, rows_of(Inputs{static_cast<uint64_t>(11 + c.m), c.m, m.k, 0}, pick));
    for (size_t i = 0; c.residual && i < pick.size(); ++i)
      for (int j = 0; j < m.n; ++j) {
        const float r = residual_v(pick[i], j, m.n, c.yt);
        ref.v[i * m.n + j] += r;
        ref.mag[i * m.n + j] += std::fabs(r);
      }
    const Diff d = compare(got, ref.v, ref.mag, c.yt);
    expect(d, c.yt, "nvfp4 " + std::to_string(m.n) + "x" + std::to_string(m.k) + " m=" + std::to_string(c.m) + " via " + std::to_string(c.via));
    if (c.yt == DType::kF32) worst->rel = std::max(worst->rel, d.rel);
    worst->worst = std::max(worst->worst, d.worst);
    if (print && c.yt == DType::kF32 && !c.residual) std::printf("    %d x %d, m %d, via %d: %s\n", m.n, m.k, c.m, c.via, d.str().c_str());
  }
#endif
}

}  // namespace

// Every code under every legal scale byte, through one-hot inputs: the output is the decoded element itself, bit for bit. Only the
// matrix step of gfx11 cannot give that beside a negative weight; there the output is what its rule gives (gfx11_bf16.h), bit for
// bit too. The decode kernel is exact everywhere.
void one_hot(const char* name, uint64_t seed, uint16_t hot) {
  Rig g(name);
  const Nv m{seed, 64, 2048, {{32, 1.0f / 3.0f}, {48, 7.3e-5f}, {64, 1.0f}}, true};
#if TS_BLOCKS_RECORD
  DevNv dv;
  bool first = true;
  g.save_value(g.generation());
#else
  const int32_t gfx = g.load_as<int32_t>(1)[0];
  REQUIRE(gfx == 11 || gfx == 12);
  size_t rule_applies = 0, outputs = 0;
  // the stored element (row, column) without S: exact in FP32
  const auto element = [&](int r, size_t c) {
    const uint8_t b = m.code(static_cast<size_t>(r) * (m.k / 2) + c / 2);
    return blocks::nvfp4::e2m1(c % 2 ? b >> 4 : b & 15) * blocks::nvfp4::e4m3(m.scale(static_cast<size_t>(r) * (m.k / 16) + c / 16));
  };
  const auto w = host_f(m);
  bool code_seen[16] = {}, scale_seen[256] = {};
  for (size_t i = 0; i < m.codes(); ++i) code_seen[m.code(i) & 15] = code_seen[m.code(i) >> 4] = true;
  for (size_t i = 0; i < m.scales(); ++i) scale_seen[m.scale(i)] = true;
  for (bool c : code_seen) CHECK(c);
  for (int b = 0; b < 0x7f; ++b) CHECK(scale_seen[b]);
#endif
  // (tokens, first column, path)
  for (auto c : {std::pair<int, int>{2048, 0}, {16, 0}, {16, 2032}, {1, 5}, {1, 2047}, {2, 63}, {4, 1000}}) {
    if (small_run() && c.first == 2048) c.first = 300;
    for (Via via : {kGemv, kGemm}) {
      if (via == kGemv && c.first > 4) continue;
#if TS_BLOCKS_RECORD
      g.reset();
      dv = first ? up_nv(g, m) : again(g, m, dv);
      first = false;
      Out y(g, DType::kF32, c.first, m.n, m.n);
      Nvfp4Args a;
      a.w = dv.d;
      a.x = g.up<uint16_t>(static_cast<size_t>(c.first) * m.k, [&](size_t i) -> uint16_t {
        return static_cast<int>(i % m.k) == (c.second + static_cast<int>(i / m.k)) % m.k ? hot : 0;
      });
      a.ldx = m.k;
      a.tokens = c.first;
      a.y = y.ptr();
      a.y_type = DType::kF32;
      a.ldy = m.n;
      REQUIRE_OK(call(g, via, a));
      y.save(g);
#else
      size_t broken = 0, wrong = 0;
      const auto got = Out(g, DType::kF32, c.first, m.n, m.n).read(g, &broken);
      CHECK_EQ(broken, 0u);
      for (int t = 0; t < c.first; ++t)
        for (int r = 0; r < m.n; ++r)
        {
          const size_t col = static_cast<size_t>((c.second + t) % m.k);
          const float x = to_float(hot);
          float want = x == 1.0f ? w[static_cast<size_t>(r) * m.k + col] : element(r, col) * x * m.s(r);
          if (gfx == 11 && via == kGemm) {
            const float p = element(r, col), other = element(r, col ^ 1), q = gfx11_bf16_product(x, p, std::signbit(p) != std::signbit(x), std::signbit(other));
            rule_applies += q != p * x;
            ++outputs;
            want = q * m.s(r);
          }
          wrong += got[static_cast<size_t>(t) * m.n + r] != want;
        }
      CHECK_EQ(wrong, 0u);
#endif
    }
  }
#if !TS_BLOCKS_RECORD
  if (gfx == 11) {
    std::printf("    gfx11: the rule of its matrix step applies to %zu of %zu outputs of the GEMM\n", rule_applies, outputs);
    CHECK(rule_applies > 100);
  }
#endif
}

TEST(nvfp4_every_code_and_scale) { one_hot("nvfp4_onehot", 3, 0x3f80); }
// Another matrix and a negative input with a fraction: what the rule of gfx11 was not read from.
TEST(nvfp4_one_hot_other_data) { one_hot("nvfp4_onehot2", 103, 0xbfc0); }

TEST(nvfp4_small_shapes) {
  Rig g("nvfp4_small");
  Diff worst;
  for (int k : {64, 128, 192, 1024})
    for (int n : {16, 112, 128, 144, 304}) {
      if (small_run() && k == 1024 && n > 128) continue;
      std::vector<Case> cs;
      for (int m : {1, 2, 3, 4})
        for (DType yt : {DType::kBF16, DType::kF32})
          for (int res : {0, 1, 2}) cs.push_back(Case{m, yt, res, kGemv});
      for (int m : {1, 4, 5, 16, 17, 127, 128, 129, 257})
        for (DType yt : {DType::kBF16, DType::kF32})
          if (!small_run() || m < 130) cs.push_back(Case{m, yt, m == 5 ? 2 : m == 129 ? 1 : 0, kGemm});
      std::vector<std::pair<int, float>> segs = {{n, 2.1e-4f}};
      if (n >= 112) segs = {{16, 1.0f / 7.0f}, {n - 32, 3.3e-4f}, {n, 2.5f}};
      run(g, Nv{5, n, k, segs}, cs, 300, &worst, false);
    }
#if !TS_BLOCKS_RECORD
  std::printf("    small shapes: %s\n", worst.str().c_str());
#endif
}

TEST(nvfp4_widths) {
  Rig g("nvfp4_widths");
  Diff worst;
  for (auto nk : {std::pair<int, int>{1024, 1024}, {6144, 4096}, {4096, 4096}, {12288, 4096}, {4096, 12288}, {8192, 5120}, {5120, 17408}, {64, 12288}, {64, 17408}}) {
    if (small_run() && nk.first != 64 && nk.first != 1024) continue;
    std::vector<Case> cs;
    for (int m : {1, 2, 4}) cs.push_back(Case{m, DType::kF32, 0, kGemv});
    for (int m : {1, 5, 16, 47, 513, 2048})
      if (!small_run() || m < 48) cs.push_back(Case{m, m == 513 ? DType::kBF16 : DType::kF32, m == 47 ? 2 : 0, m == 5 ? kLinearAuto : kGemm});
    run(g, Nv{6, nk.first, nk.second, {{nk.first, 1.7e-4f}}}, cs, 20, &worst, true);
  }
}

// The decode kernel and the GEMM (both tiles) compute the same sums in another order, and linear() picks them.
TEST(nvfp4_gemm_equals_gemv) {
  Rig g("nvfp4_pair");
  for (auto nk : {std::pair<int, int>{512, 4096}, {128, 12288}}) {
    const Nv m{15, nk.first, nk.second, {{nk.first, 4.2e-4f}}};
    for (int T : {1, 4, 16, 40}) {
#if TS_BLOCKS_RECORD
      g.reset();
      const DevNv dv = up_nv(g, m);
      const Inputs x{17, T, m.k, m.k};
      const uint16_t* dx = up(g, x);
      Out ya(g, DType::kF32, T, m.n, m.n), yb(g, DType::kF32, T, m.n, m.n);
      Nvfp4Args a;
      a.w = dv.d;
      a.x = dx;
      a.ldx = m.k;
      a.tokens = T;
      a.y = ya.ptr();
      a.y_type = DType::kF32;
      a.ldy = m.n;
      REQUIRE_OK(nvfp4_gemm(g.s(), a));
      for (int t = 0; t < T; t += 4) {
        a.x = dx + static_cast<size_t>(t) * m.k;
        a.y = static_cast<float*>(yb.ptr()) + static_cast<size_t>(t) * m.n;
        a.tokens = std::min(4, T - t);
        REQUIRE_OK(nvfp4_gemv(g.s(), a));
      }
      ya.save(g);
      yb.save(g);
#else
      size_t broken = 0;
      const auto ga = Out(g, DType::kF32, T, m.n, m.n).read(g, &broken), gb = Out(g, DType::kF32, T, m.n, m.n).read(g, &broken);
      CHECK_EQ(broken, 0u);
      const double rel = rel_between(ga, gb);
      CHECK(rel <= kBar);
      if (T == 40) std::printf("    %d x %d, T %d: gemm against gemv rel %.2e\n", m.n, m.k, T, rel);
#endif
    }
  }
}

// The decode kernel with every K split, its waves' runs from their start or turned (nvfp4_device.h, nvfp4_turned()): the bars of the
// other tests, one-hot inputs bit for bit, rows that do not depend on the others of their step, and the cut the engine uses gives
// the engine's bits.
TEST(nvfp4_decode_cuts) {
  Rig g("nvfp4_cuts");
  for (auto nk : {std::pair<int, int>{16, 64}, {16, 192}, {144, 128}, {304, 1024}, {304, 4096}, {1024, 12288}}) {
    const int n = nk.first, k = nk.second;
    if (small_run() && n > 304) continue;
    for (bool glu : {false, true}) {
      if (glu && k == 12288) continue;
      const Nv m{71, n, k, {{n, 1.7e-4f}}}, mu{72, n, k, {{n, 2.3e-4f}}};
      const int M = 4, ldy = pad64(n) + 64;
      const Inputs x{73, M, k, k + 64};
      const DType yt = glu ? DType::kBF16 : DType::kF32;
#if TS_BLOCKS_RECORD
      g.reset();
      const DevNv dm = up_nv(g, m), du = up_nv(g, mu);
      Nvfp4Args a;
      a.w = dm.d;
      a.glu = glu;
      if (glu) a.w_up = du.d;
      const uint16_t* dx = up(g, x);
      const uint16_t* hot = g.up<uint16_t>(static_cast<size_t>(M) * k, [&](size_t i) -> uint16_t {
        return static_cast<int>(i % k) == static_cast<int>(i / k) * 37 % k ? 0xbfc0 : 0;
      });
      a.y_type = yt;
      a.ldy = ldy;
      for (int turned = 0; turned < 2; ++turned)
        for (int split = 0; split <= (glu ? 2 : 3); ++split) {
          if ((k / 64) >> split < 1) continue;
          a.x = dx;
          a.ldx = x.ld;
          Out four(g, yt, M, n, ldy), one(g, yt, M, n, ldy), two(g, yt, M, n, ldy);
          a.tokens = M;
          a.y = four.ptr();
          REQUIRE_OK(blocks_fixed::nvfp4_gemv_cut(g.s(), a, turned != 0, split));
          for (int b : {1, 2})
            for (int i = 0; i < M; i += b) {
              const Out& y = b == 1 ? one : two;
              a.tokens = b;
              a.x = dx + static_cast<size_t>(i) * x.ld;
              a.y = static_cast<uint8_t*>(y.ptr()) + static_cast<size_t>(i) * y.row_bytes();
              REQUIRE_OK(blocks_fixed::nvfp4_gemv_cut(g.s(), a, turned != 0, split));
            }
          CHECK(g.equal(four.base, one.base, four.bytes()));
          CHECK(g.equal(four.base, two.base, four.bytes()));
          four.save(g);
          if (!glu) {
            Out h(g, yt, M, n, ldy);
            a.tokens = M;
            a.x = hot;
            a.ldx = k;
            a.y = h.ptr();
            REQUIRE_OK(blocks_fixed::nvfp4_gemv_cut(g.s(), a, turned != 0, split));
            h.save(g);
          }
        }
      a.x = dx;
      a.ldx = x.ld;
      for (int b : {1, 2, 4}) {
        Out e(g, yt, M, n, ldy), c(g, yt, M, n, ldy);
        a.tokens = b;
        a.y = e.ptr();
        REQUIRE_OK(nvfp4_gemv(g.s(), a));
        a.y = c.ptr();
        REQUIRE_OK(blocks_fixed::nvfp4_gemv_cut(g.s(), a, blocks_fixed::nvfp4_engine_turned(g.s()), -1));
        CHECK(g.equal(e.base, c.base, e.bytes()));
      }
#else
      const auto w = host_f(m), wu = glu ? host_f(mu) : std::vector<float>();
      std::vector<int> all;
      for (int i = 0; i < M; ++i) all.push_back(i);
      const Sums rg = sums_f(w, n, k, rows_of(x, all)), ru = glu ? sums_f(wu, n, k, rows_of(x, all)) : Sums();
      std::vector<float> ref(rg.v), mag(rg.mag);
      for (size_t i = 0; glu && i < ref.size(); ++i) {
        const double gd = rg.v[i], ud = ru.v[i], sg = 1.0 / (1.0 + std::exp(-gd));
        ref[i] = static_cast<float>(gd * sg * ud);
        mag[i] = static_cast<float>(1.1 * rg.mag[i] * std::fabs(ud) + std::fabs(gd * sg) * ru.mag[i] + std::fabs(ref[i]));
      }
      for (int turned = 0; turned < 2; ++turned)
        for (int split = 0; split <= (glu ? 2 : 3); ++split) {
          if ((k / 64) >> split < 1) continue;
          const std::string what = "nvfp4 cut " + std::to_string(n) + "x" + std::to_string(k) + (glu ? " swiglu" : "") + (turned ? " turned" : "") + " split " + std::to_string(1 << split);
          size_t broken = 0, wrong = 0;
          const auto got = Out(g, yt, M, n, ldy).read(g, &broken);
          const Diff d = compare(got, ref, mag, yt);
          expect(d, yt, what);
          if (!glu && split == 3) std::printf("    %s: %s\n", what.c_str(), d.str().c_str());
          if (!glu) {
            const auto h = Out(g, yt, M, n, ldy).read(g, &broken);
            for (int t = 0; t < M; ++t)
              for (int r = 0; r < n; ++r) {
                const size_t col = static_cast<size_t>(t * 37 % k);
                const uint8_t byte = m.code(static_cast<size_t>(r) * (k / 2) + col / 2);
                const float e = blocks::nvfp4::e2m1(col % 2 ? byte >> 4 : byte & 15) * blocks::nvfp4::e4m3(m.scale(static_cast<size_t>(r) * (k / 16) + col / 16));
                wrong += h[static_cast<size_t>(t) * n + r] != e * -1.5f * m.s(r);
              }
          }
          CHECK_EQ(broken, 0u);
          CHECK_EQ(wrong, 0u);
        }
#endif
    }
  }
}

TEST(nvfp4_swiglu) {
  Rig g("nvfp4_swiglu");
  for (auto nk : {std::pair<int, int>{16, 64}, {64, 128}, {80, 128}, {208, 1024}, {12288, 4096}, {17408, 5120}}) {
    const int n = nk.first, k = nk.second;
    if (small_run() && n > 208) continue;
    const Nv mg{31, n, k, {{n, 1.9e-4f}}}, mu{32, n, k, {{n, 2.3e-4f}}};
#if TS_BLOCKS_RECORD
    DevNv dg, du;
    bool first = true;
#else
    const auto hg = host_f(mg), hu = host_f(mu);
#endif
    for (int m : {1, 2, 4, 5, 16, 17, 129, 600}) {
      if (small_run() && m > 129) continue;
      const int ldy = pad64(n) + 64;
      const Inputs x{33, m, k, k + 64};
      const auto pick = pick_rows(m, 17);
      for (int path = 0; path < 2; ++path) {
        if (path == 0 && m > 4) continue;
#if TS_BLOCKS_RECORD
        g.reset();
        dg = first ? up_nv(g, mg) : again(g, mg, dg);
        du = first ? up_nv(g, mu) : again(g, mu, du);
        first = false;
        Out y(g, DType::kBF16, m, n, ldy);
        SwigluArgs a;
        a.gate = dg.d;
        a.up = du.d;
        a.h = up(g, x);
        a.ldh = x.ld;
        a.tokens = m;
        a.y = y.bf16();
        a.ldy = ldy;
        a.path = path == 0 ? LinearPath::kGemv : LinearPath::kGemm;
        REQUIRE_OK(swiglu(g.s(), a));
        y.save(g, pick);
#else
        size_t broken = 0;
        const auto got = Out(g, DType::kBF16, m, n, ldy).read(g, pick, &broken);
        CHECK_EQ(broken, 0u);
        const auto in = rows_of(x, pick);
        const Sums rg = sums_f(hg, n, k, in), ru = sums_f(hu, n, k, in);
        std::vector<float> ref(rg.v.size()), mag(rg.v.size());
        for (size_t i = 0; i < ref.size(); ++i) {
          const double gd = rg.v[i], ud = ru.v[i], sg = 1.0 / (1.0 + std::exp(-gd));
          ref[i] = static_cast<float>(gd * sg * ud);
          mag[i] = static_cast<float>(1.1 * rg.mag[i] * std::fabs(ud) + std::fabs(gd * sg) * ru.mag[i] + std::fabs(ref[i]));
        }
        expect(compare(got, ref, mag, DType::kBF16), DType::kBF16, "nvfp4 swiglu " + std::to_string(n) + "x" + std::to_string(k) + " m=" + std::to_string(m));
#endif
      }
    }
  }
}

#if TS_BLOCKS_RECORD

// The expansion by table, run-time build, copies and builds with constants, gives the bits of the other expansion and writes nothing else:
// every code and scale, token rows around the tile, row counts that are not whole tiles, residual (in place too), SwiGLU, FP32 and BF16; and what a copy is chosen for.
TEST(nvfp4_table_expansion) {
  Rig g("nvfp4_table");
  struct Sh {
    int n, k;
    bool glu, res;
  };
  for (const Sh& sh : {Sh{16, 64, false, false}, Sh{144, 192, false, true}, Sh{304, 128, true, false}, Sh{272, 1024, false, true}, Sh{4096, 4096, false, true},
                       Sh{6144, 4096, false, false}, Sh{12288, 4096, true, false}, Sh{4096, 12288, false, true}}) {
    if (small_run() && sh.n > 304) continue;
    g.reset();
    std::vector<std::pair<int, float>> segs = {{sh.n, 2e-4f}};
    if (sh.n > 16) segs.insert(segs.begin(), {16, 1e-4f});
    const Nv m{51, sh.n, sh.k, segs, true}, mu{52, sh.n, sh.k, {{sh.n, 3e-4f}}, true};
    const bool big = sh.n > 304;
    const int M = big ? 513 : 600, ldy = big ? sh.n : pad64(sh.n) + 64;
    Nvfp4Args a;
    a.w = up_nv(g, m).d;
    if (sh.glu) a.w_up = up_nv(g, mu).d;
    a.glu = sh.glu;
    a.x = up(g, Inputs{53, M, sh.k, big ? sh.k : sh.k + 64});
    a.ldx = big ? sh.k : sh.k + 64;
    a.ldy = ldy;
    for (DType yt : {DType::kBF16, DType::kF32}) {
      if (sh.glu && yt == DType::kF32) continue;
      if (big && yt == DType::kF32) continue;
      a.y_type = yt;
      const size_t el = esize(yt), row = static_cast<size_t>(ldy) * el;
      uint8_t* r = nullptr;
      if (sh.res) {
        Out ro(g, yt, M, sh.n, ldy);
        ro.set(g, [&](int i, int c) { return residual_v(i, c, sh.n, yt); });
        r = static_cast<uint8_t*>(ro.ptr());
      }
      uint8_t *y0 = g.filled<uint8_t>((M + 3) * row, kGuard), *y1 = g.filled<uint8_t>((M + 3) * row, kGuard);
      a.tokens = 16;  // the batch tile keeps its expansion
      a.residual = r;
      CHECK(nvfp4_gemm_by_table(g.s(), a) == (sh.k % 128 != 0 && g.dev().info().arch == "gfx1201"));
      for (int T : {17, 128, 129, 255, 256, 257, 384, 512, 513, 600}) {
        if (T > M || (small_run() && (T == 255 || T == 384 || T == 512))) continue;
        a.tokens = T;
        a.residual = r;
        a.ld_residual = sh.res ? ldy : 0;
        g.fill(y0, (M + 3) * row, kGuard);
        a.y = y0;
        REQUIRE_OK(nvfp4_gemm_plain(g.s(), a));
        const auto same = [&](const std::function<Status()>& fn) {
          g.fill(y1, (M + 3) * row, kGuard);
          a.y = y1;
          REQUIRE_OK(fn());
          CHECK(g.equal(y0, y1, (M + 3) * row));
        };
        same([&] { return nvfp4_gemm_table(g.s(), a, false); });
        same([&] { return nvfp4_gemm_table(g.s(), a, true); });
        // What the engine runs: the table on gfx1201, on gfx1151 for the shapes with a copy; elsewhere, and for those without one, what it
        // was, the same bits.
        same([&] { return nvfp4_gemm(g.s(), a); });
        CHECK(has_table_copy(a) == (big && yt == DType::kBF16));
        const std::string arch = g.dev().info().arch;
        CHECK(nvfp4_gemm_by_table(g.s(), a) == (arch == "gfx1201" || (arch == "gfx1151" && has_table_copy(a))));
        if (has_table_copy(a)) same([&] { return blocks_fixed::nvfp4_gemm_table(g.s(), a); });
      }
    }
  }
}

// The builds with constants (the baseline of the speed gate) give the bits of the run-time build.
TEST(nvfp4_fixed_match) {
  Rig g("nvfp4_fixed");
  struct Sh {
    int n, k;
    bool glu, res;
  };
  for (const Sh& sh : {Sh{4096, 4096, false, true}, Sh{6144, 4096, false, false}, Sh{12288, 4096, true, false}, Sh{4096, 12288, false, true}}) {
    if (small_run() && sh.n != 4096) continue;
    if (small_run() && sh.k != 4096) continue;
    g.reset();
    const Nv m{41, sh.n, sh.k, {{sh.n - 1024, 1e-4f}, {sh.n, 2e-4f}}}, mu{42, sh.n, sh.k, {{sh.n, 3e-4f}}};
    const int M = small_run() ? 17 : 513;
    Nvfp4Args a;
    a.w = up_nv(g, m).d;
    if (sh.glu) a.w_up = up_nv(g, mu).d;
    a.glu = sh.glu;
    a.x = up(g, Inputs{43, M, sh.k, sh.k});
    a.ldx = sh.k;
    a.ldy = sh.n;
    const size_t out = static_cast<size_t>(M) * sh.n;
    uint16_t* r = g.up<uint16_t>(out, [](size_t i) { return value_bf16(44, i, 1.0f); });
    uint16_t *y0 = g.zeros<uint16_t>(out), *y1 = g.zeros<uint16_t>(out);
    if (sh.res) a.residual = r;
    a.ld_residual = sh.n;
    CHECK(blocks_fixed::nvfp4_fits(a));
    Nvfp4Args other = a;
    other.y_type = DType::kF32;
    CHECK(!blocks_fixed::nvfp4_fits(other));
    other = a;
    other.ldx += 64;
    CHECK(!blocks_fixed::nvfp4_fits(other));
    for (int T : {1, 2, 3, 4, 5, 16, M}) {
      if (small_run() && T == 2) continue;
      const size_t bytes = static_cast<size_t>(T) * sh.n * 2;
      a.tokens = T;
      for (int path = T <= 4 ? 0 : 1; path < 2; ++path) {
        g.fill(y0, bytes, kGuard);
        g.fill(y1, bytes, 0);
        a.y = y0;
        REQUIRE_OK(path ? nvfp4_gemm(g.s(), a) : nvfp4_gemv(g.s(), a));
        a.y = y1;
        REQUIRE_OK(path ? blocks_fixed::nvfp4_gemm(g.s(), a) : blocks_fixed::nvfp4_gemv(g.s(), a));
        CHECK(g.equal(y0, y1, bytes));
        CHECK(has_nvfp4_gemv_copy(a) == (T >= 2 && T <= 4));
        if (path == 0 && has_nvfp4_gemv_copy(a)) {  // on any device: the cut is the device's
          g.fill(y1, bytes, 0);
          REQUIRE_OK(nvfp4_gemv_copy(g.s(), a));
          CHECK(g.equal(y0, y1, bytes));
        }
        if (path == 0)
          for (int waves : blocks_fixed::kNvfp4Waves) {
            g.fill(y1, bytes, 0);
            REQUIRE_OK(blocks_fixed::nvfp4_gemv_waves(g.s(), a, waves));
            CHECK(g.equal(y0, y1, bytes));
          }
        for (int v = 1; sh.glu && T == 1 && path == 0 && v < blocks_fixed::nvfp4_variants(); ++v) {
          g.fill(y1, bytes, 0);
          REQUIRE_OK(blocks_fixed::nvfp4_gemv(g.s(), a, v));
          CHECK(g.equal(y0, y1, bytes));
        }
      }
    }
  }
}

TEST(nvfp4_nodes_and_refusals) {
  Rig g("nvfp4_refusals");
  const Nv m{51, 128, 128, {{64, 1e-3f}, {128, 2e-3f}}};
  const MatrixDesc d = up_nv(g, m).d;
  uint16_t* x = g.zeros<uint16_t>(64 * 128);
  uint16_t* y = g.zeros<uint16_t>(64 * 128);
  LinearArgs a;
  a.w = d;
  a.x = x;
  a.ldx = 128;
  a.tokens = 1;
  a.y = y;
  a.ldy = 128;
  const auto nodes = [&](const std::function<Status()>& fn) -> size_t {
    g.sync();
    ok_or_throw(g.s().begin_capture());
    const Status st = fn();
    auto gr = g.s().end_capture();
    ok_or_throw(st);
    ok_or_throw(gr.status());
    return gr.value()->node_count();
  };
  SwigluArgs sw;
  sw.gate = sw.up = d;
  sw.h = x;
  sw.ldh = 128;
  sw.y = y;
  sw.ldy = 128;
  for (int T : {1, 4, 5, 16, 17, 64}) {
    a.tokens = sw.tokens = T;
    CHECK_EQ(nodes([&] { return linear(g.s(), a); }), 1u);
    CHECK_EQ(nodes([&] { return swiglu(g.s(), sw); }), 1u);
  }
  const auto bad = [&](const std::function<void(LinearArgs&)>& f) {
    for (LinearPath p : {LinearPath::kGemv, LinearPath::kGemm}) {
      LinearArgs b = a;
      b.tokens = 2;
      b.path = p;
      f(b);
      CHECK(!linear(g.s(), b).is_ok());
    }
  };
  bad([](LinearArgs& b) { b.w.num_segments = 0; });
  bad([](LinearArgs& b) { b.w.segments[1].scale = 0.0f; });
  bad([](LinearArgs& b) { b.w.segments[1].row_begin = 80; });
  bad([](LinearArgs& b) { b.w.scales = nullptr; });
  bad([](LinearArgs& b) { b.w.n = 120; });
  bad([](LinearArgs& b) { b.w.k = 96; });
  bad([](LinearArgs& b) { b.ldx = 124; });
  bad([](LinearArgs& b) { b.ldy = 64; });
  bad([](LinearArgs& b) { b.y_type = DType::kF16; });
  bad([](LinearArgs& b) {  // an interleaved pair: declared, no kernel
    b.w.segments[0] = ScaleSegment{0, 128, 2, 1.0f};
    b.w.segments[1] = ScaleSegment{1, 128, 2, 1.0f};
  });
  a.tokens = 5;
  a.path = LinearPath::kGemv;
  CHECK(!linear(g.s(), a).is_ok());
  sw.up.num_segments = 0;
  CHECK(!swiglu(g.s(), sw).is_ok());
}

#endif
