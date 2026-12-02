// GPU tests of the misc kernels against the CPU references (tests/misc/misc_ref.h) on random data of
// the real shapes. Every test runs on each visible device; run under the GPU locks.
//
// How results are compared. The kernels sum in fp32 in a fixed tree order; the reference sums
// squares and dot products in double. fp32 intermediates (depth reads, messages, gate outputs) must
// agree to a relative 2e-5 of the vector scale; bf16 outputs may differ by one bf16 ulp where the
// fp32 value lies next to a rounding boundary (counted, and required to be rare), never by more. The
// gate chain is checked link by link ("teacher forced"): z against the reference over the GPU's
// gate inputs, y against the reference over the GPU's z, u against the norm of the GPU's y, so a
// one-ulp flip early in the chain cannot hide or excuse a real error later.
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "core/test.h"
#include "gpu_util.h"
#include "kernels/dense/dense.h"
#include "kernels/misc/misc.h"
#include "misc_ref.h"
#include "blocks/inkling2/layout.h"
#include "scene.h"

using namespace ts;
using namespace ts::model;
using namespace ts::misc_test;
using namespace ts::backend;
namespace mr = ts::misc_ref;
namespace km = ts::kernels::misc;

namespace {

constexpr int D = kHidden;
// Absolute slack for unit-RMS outputs (norm outputs): 1e-5 of the vector scale.
constexpr double kSlack = 2e-6;

std::vector<float> plane(Pool& pool, const float* base, int plane_idx, int cap, int T) {
  return pool.down(base + static_cast<size_t>(plane_idx) * cap * D, static_cast<size_t>(T) * D);
}

// Relative max error of a against b, scaled by the RMS of b per row.
double rel_err(const float* a, const float* b, int n = D) {
  double ss = 0.0, mx = 0.0;
  for (int i = 0; i < n; ++i) ss += static_cast<double>(b[i]) * b[i];
  const double rms = std::sqrt(ss / n) + 1e-30;
  for (int i = 0; i < n; ++i) mx = std::fmax(mx, std::fabs(static_cast<double>(a[i]) - b[i]) / rms);
  return mx;
}

void check_attn_input(Device& dev, Stream& st, const std::vector<int>& rows_tok, int visit, uint64_t seed) {
  (void)dev;
  Pool pool(dev);
  Scene sc(pool, rows_tok, seed);
  const VisitInfo vi = visit_info(visit);
  VisitCtx ctx = sc.ctx(visit);
  REQUIRE_OK(km::attn_input(st, ctx));
  REQUIRE_OK(st.synchronize());
  const int nq = vi.global ? 3 : 1;
  const int T = sc.T;
  std::vector<std::vector<float>> u(3), depth(3), msg(4), gated(3);
  for (int r = 0; r < 3; ++r) u[r] = from_bf16(pool.down(sc.buf.u[r], static_cast<size_t>(T) * D));
  if (vi.gated) {
    for (int r = 0; r < 3; ++r) depth[r] = plane(pool, sc.buf.depth, r, sc.cap, T);
    for (int r = 0; r < 4; ++r) msg[r] = plane(pool, sc.buf.msg, r, sc.cap, T);
    for (int r = 0; r < 3; ++r) gated[r] = plane(pool, sc.buf.gated, r, sc.cap, T);
  }
  std::vector<float> z = vi.gated ? pool.down(sc.buf.gate_z, static_cast<size_t>(T) * 4 * kGateRank) : std::vector<float>();
  UlpStats us, zs;
  double max_depth = 0, max_msg = 0, max_y = 0;
  for (int t = 0; t < T; ++t) {
    if (!sc.live(t)) continue;
    std::vector<const float*> src;
    for (int j = 0; j < vi.attn_blocks; ++j) src.push_back(sc.role_row(vi.blocks[j], t));
    src.push_back(sc.role_row(vi.x_in, t));
    std::vector<float> a(3 * D);
    if (vi.attn_blocks < 0)
      std::copy(src.back(), src.back() + D, a.begin());
    else
      mr::depth_read(sc.attn_q_h.data(), nq, src, a.data());
    std::vector<float> y(D), un(D);
    if (!vi.gated) {
      for (int r = 0; r < nq; ++r) {
        mr::weighted_norm(a.data() + r * D, sc.norm_h[r].data(), un.data());
        for (int c = 0; c < D; ++c) us.add(u[r][static_cast<size_t>(t) * D + c], mr::bf(un[c]), kSlack);
      }
      continue;
    }
    for (int q = 0; q < nq; ++q) max_depth = std::fmax(max_depth, rel_err(&depth[q][static_cast<size_t>(t) * D], a.data() + q * D));
    std::vector<float> m(4 * D);
    const float* ms[2] = {sc.role_row(vi.msg_a, t), sc.role_row(vi.msg_c, t)};
    mr::depth_read(sc.msgq_h.data() + static_cast<size_t>(vi.layer - kLoopBegin) * 4 * D, 4, {ms[0], ms[1]}, m.data());
    for (int r = 0; r < 4; ++r) max_msg = std::fmax(max_msg, rel_err(&msg[r][static_cast<size_t>(t) * D], m.data() + r * D));
    for (int r = 0; r < 3; ++r) {
      // Link 1: z over the GPU's own depth / message values.
      const float* hg = &depth[vi.global ? r : 0][static_cast<size_t>(t) * D];
      const float* mg = &msg[r][static_cast<size_t>(t) * D];
      std::vector<float> ucat(2 * D);
      const float rh = mr::rms_scale(hg), rm = mr::rms_scale(mg);
      for (int c = 0; c < D; ++c) {
        ucat[c] = mr::bf(hg[c] * rh);
        ucat[D + c] = mr::bf(mg[c] * rm);
      }
      const uint16_t* dw = sc.down_h.data() + static_cast<size_t>(r) * kGateRank * kGateIn;
      const float* zg = &z[(static_cast<size_t>(t) * 4 + r) * kGateRank];
      for (int k = 0; k < kGateRank; ++k) {
        double acc = 0;
        for (int c = 0; c < 2 * D; ++c) acc += static_cast<double>(mr::bf16_to_float(dw[k * 2 * D + c])) * ucat[c];
        zs.add(zg[k], mr::bf(static_cast<float>(acc)));
      }
      // Link 2: y over the GPU's z.
      const uint16_t* fg = sc.fg_h.data() + static_cast<size_t>(r) * D * 128;
      for (int c = 0; c < D; ++c) {
        double fz = 0, gz = 0;
        for (int k = 0; k < kGateRank; ++k) {
          fz += static_cast<double>(mr::bf16_to_float(fg[c * 128 + k])) * zg[k];
          gz += static_cast<double>(mr::bf16_to_float(fg[c * 128 + 64 + k])) * zg[k];
        }
        y[c] = (1.0f - std::tanh(static_cast<float>(fz))) * hg[c] + std::tanh(static_cast<float>(gz)) * mg[c];
      }
      const float* yg = &gated[r][static_cast<size_t>(t) * D];
      max_y = std::fmax(max_y, rel_err(yg, y.data()));
      // Link 3: u = bf16(norm(GPU y)).
      mr::weighted_norm(yg, sc.norm_h[r].data(), un.data());
      for (int c = 0; c < D; ++c) us.add(u[r][static_cast<size_t>(t) * D + c], mr::bf(un[c]), kSlack);
    }
  }
  std::printf("    visit %d (%s%s, T=%d): u %s", visit, vi.global ? "global" : "local", vi.gated ? " gated" : "", T,
              us.str().c_str());
  if (vi.gated)
    std::printf("; z %s; max rel err depth %.2e msg %.2e y %.2e", zs.str().c_str(), max_depth, max_msg, max_y);
  std::printf("\n");
  CHECK_EQ(us.diff_more, 0u);
  CHECK(us.diff1 * 200 <= us.n);  // <= 0.5 %
  if (vi.gated) {
    CHECK_EQ(zs.diff_more, 0u);
    CHECK(zs.diff1 * 50 <= zs.n + 50);
    CHECK_LE(max_depth, 2e-5);
    CHECK_LE(max_msg, 2e-5);
    CHECK_LE(max_y, 2e-5);
    // The sync words are back to zero.
    auto sync = pool.down(sc.buf.sync, step_sync_words(sc.cap));
    bool zero = true;
    for (uint32_t w : sync) zero = zero && w == 0;
    CHECK(zero);
  }
}

}  // namespace

TEST(misc_attn_input_plain) {
  for_each_device([](Device& d, Stream& s) {
    check_attn_input(d, s, {1, 0, 1, 1}, 0, 100);   // layer 0: a = E
    check_attn_input(d, s, {1, 0, 1, 1}, 1, 101);   // local, 1 block
    check_attn_input(d, s, {1, 1}, 5, 102);         // global, 3 queries
    check_attn_input(d, s, {3, 9}, 14, 103);        // layer 14 pass 1, 3 blocks
    check_attn_input(d, s, {2, 1}, 47, 104);        // layer 23, global, 4 blocks
  });
}

TEST(misc_attn_input_gated) {
  for_each_device([](Device& d, Stream& s) {
    check_attn_input(d, s, {1}, 18, 200);            // layer 6 pass 2 (boundary), decode B = 1
    check_attn_input(d, s, {1, 0, 1, 1, 1}, 23, 201);  // layer 11 pass 2, global, decode B = 4
    check_attn_input(d, s, {5, 21}, 31, 202);        // layer 7 pass 3, two token tiles
    check_attn_input(d, s, {7, 0, 30}, 41, 203);     // layer 17 pass 3, global, 3 tiles
  });
}

namespace {

void check_mlp(Device& dev, Stream& st, const std::vector<int>& rows_tok, int visit, uint64_t seed) {
  Pool pool(dev);
  Scene sc(pool, rows_tok, seed);
  const VisitInfo vi = visit_info(visit);
  VisitCtx ctx = sc.ctx(visit);
  const int T = sc.T;
  // Messages come from the visit's attention side; set the m_mlp plane directly.
  std::vector<float> mm = normal(static_cast<size_t>(sc.cap) * D, seed + 5, 0.8);
  pool.put(sc.buf.msg + 3ull * sc.cap * D, mm);
  if (vi.gated)
    REQUIRE_OK(km::mlp_input(st, ctx));
  else
    REQUIRE_OK(km::mlp_read(st, ctx));
  REQUIRE_OK(st.synchronize());
  auto x = from_bf16(pool.down(sc.buf.moe_x, static_cast<size_t>(T) * D));
  std::vector<float> depth, gated, z;
  if (vi.gated) {
    depth = plane(pool, sc.buf.depth, 0, sc.cap, T);
    gated = plane(pool, sc.buf.gated, 0, sc.cap, T);
    z = pool.down(sc.buf.gate_z, static_cast<size_t>(T) * 4 * kGateRank);
  }
  UlpStats us;
  double max_depth = 0, max_y = 0;
  for (int t = 0; t < T; ++t) {
    if (!sc.live(t)) continue;
    std::vector<const float*> src;
    for (int j = 0; j < vi.mlp_blocks; ++j) src.push_back(sc.role_row(vi.blocks[j], t));
    src.push_back(sc.h_h.data() + static_cast<size_t>(t) * D);
    std::vector<float> r(D), un(D), y(D);
    mr::depth_read(sc.mlp_q_h.data(), 1, src, r.data());
    if (!vi.gated) {
      mr::weighted_norm(r.data(), sc.mlp_norm_h.data(), un.data());
    } else {
      max_depth = std::fmax(max_depth, rel_err(&depth[static_cast<size_t>(t) * D], r.data()));
      // y from the GPU's depth read and z (role 3), then the norm of the GPU's y.
      const float* hg = &depth[static_cast<size_t>(t) * D];
      const float* mg = mm.data() + static_cast<size_t>(t) * D;
      const float* zg = &z[(static_cast<size_t>(t) * 4 + 3) * kGateRank];
      const uint16_t* fg = sc.fg_h.data() + 3ull * D * 128;
      for (int c = 0; c < D; ++c) {
        double fz = 0, gz = 0;
        for (int k = 0; k < kGateRank; ++k) {
          fz += static_cast<double>(mr::bf16_to_float(fg[c * 128 + k])) * zg[k];
          gz += static_cast<double>(mr::bf16_to_float(fg[c * 128 + 64 + k])) * zg[k];
        }
        y[c] = (1.0f - std::tanh(static_cast<float>(fz))) * hg[c] + std::tanh(static_cast<float>(gz)) * mg[c];
      }
      max_y = std::fmax(max_y, rel_err(&gated[static_cast<size_t>(t) * D], y.data()));
      // and the full chain from scratch, loosely: z flips may move y by more than fp32 noise
      std::vector<float> yfull(D);
      mr::gate(r.data(), mg, sc.down_h.data() + 3ull * kGateRank * kGateIn, fg, yfull.data());
      CHECK_LE(rel_err(&gated[static_cast<size_t>(t) * D], yfull.data()), 2e-2);
      mr::weighted_norm(&gated[static_cast<size_t>(t) * D], sc.mlp_norm_h.data(), un.data());
    }
    for (int c = 0; c < D; ++c) us.add(x[static_cast<size_t>(t) * D + c], mr::bf(un[c]), kSlack);
  }
  std::printf("    visit %d MLP side (%s, T=%d): moe_x %s; max rel err depth %.2e y %.2e\n", visit,
              vi.gated ? "gated" : "plain", T, us.str().c_str(), max_depth, max_y);
  CHECK_EQ(us.diff_more, 0u);
  CHECK(us.diff1 * 200 <= us.n);
  CHECK_LE(max_depth, 2e-5);
  CHECK_LE(max_y, 2e-5);
}

}  // namespace

TEST(misc_mlp_side) {
  for_each_device([](Device& d, Stream& s) {
    check_mlp(d, s, {1, 0, 1}, 0, 300);     // layer 0, plain (mlp_read)
    check_mlp(d, s, {4, 1}, 45, 301);       // layer 21, 4 blocks + h
    check_mlp(d, s, {1}, 19, 302);          // gated, decode
    check_mlp(d, s, {17, 0, 2}, 36, 303);   // gated, layer 12 pass 3 (boundary: 3 blocks), 2 tiles
  });
}

TEST(misc_gated_replay_and_capture) {
  // The ticket scheme leaves buf->sync zeroed, so back-to-back launches and graph replays work.
  for_each_device([](Device& d, Stream& s) {
    Pool pool(d);
    Scene sc(pool, {1, 1, 0, 1}, 400);
    VisitCtx ctx = sc.ctx(25);
    REQUIRE_OK(km::attn_input(s, ctx));
    REQUIRE_OK(s.synchronize());
    auto u1 = pool.down(sc.buf.u[1], static_cast<size_t>(sc.T) * D);
    for (int i = 0; i < 5; ++i) REQUIRE_OK(km::attn_input(s, ctx));
    REQUIRE_OK(s.begin_capture());
    REQUIRE_OK(km::attn_input(s, ctx));
    REQUIRE_OK(km::mlp_input(s, ctx));
    auto g = s.end_capture();
    REQUIRE_OK(g);
    for (int i = 0; i < 20; ++i) REQUIRE_OK((*g)->launch(s));
    REQUIRE_OK(s.synchronize());
    auto u2 = pool.down(sc.buf.u[1], static_cast<size_t>(sc.T) * D);
    CHECK(u1 == u2);
    auto sync = pool.down(sc.buf.sync, step_sync_words(sc.cap));
    bool zero = true;
    for (uint32_t w : sync) zero = zero && w == 0;
    CHECK(zero);
  });
}

TEST(misc_gated_stress) {
  // Many launches of the ticket kernels with identical inputs: every output must be bit-identical to
  // the first launch (a stale cross-workgroup read would show up as an intermittent difference).
  for_each_device([](Device& d, Stream& s) {
    for (int B : {1, 16}) {
      Pool pool(d);
      Scene sc(pool, std::vector<int>(B, 1), 700 + B);
      for (int visit : {23, 31}) {
        VisitCtx ctx = sc.ctx(visit);
        auto grab = [&]() {
          std::vector<uint16_t> v;
          for (int r = 0; r < 3; ++r) {
            auto u = pool.down(sc.buf.u[r], static_cast<size_t>(sc.T) * D);
            v.insert(v.end(), u.begin(), u.end());
          }
          auto x = pool.down(sc.buf.moe_x, static_cast<size_t>(sc.T) * D);
          v.insert(v.end(), x.begin(), x.end());
          auto z = pool.down(sc.buf.gate_z, static_cast<size_t>(sc.T) * 4 * kGateRank);
          const uint16_t* zb = reinterpret_cast<const uint16_t*>(z.data());
          v.insert(v.end(), zb, zb + z.size() * 2);
          return v;
        };
        REQUIRE_OK(km::attn_input(s, ctx));
        REQUIRE_OK(km::mlp_input(s, ctx));
        REQUIRE_OK(s.synchronize());
        const auto first = grab();
        const int iters = B == 1 ? 1500 : 300;
        int diffs = 0;
        for (int i = 0; i < iters; ++i) {
          REQUIRE_OK(km::attn_input(s, ctx));
          REQUIRE_OK(km::mlp_input(s, ctx));
          if (i % 3 == 0) {
            REQUIRE_OK(s.synchronize());
            if (grab() != first) ++diffs;
          }
        }
        REQUIRE_OK(s.synchronize());
        if (grab() != first) ++diffs;
        std::printf("    B=%d visit %d: %d launches, %d checks differ\n", B, visit, 2 * (iters + 1), diffs);
        CHECK_EQ(diffs, 0);
      }
    }
  });
}

TEST(misc_embed) {
  for_each_device([](Device& d, Stream& s) {
    Pool pool(d);
    // Full-size table filled on the device (no host traffic); only the used rows are downloaded.
    uint16_t* table = pool.zeros<uint16_t>(static_cast<size_t>(kVocabEmbed) * D);
    REQUIRE_OK(kernels::dense::fill_random(s, table, kernels::dense::DType::kBF16, static_cast<size_t>(kVocabEmbed) * D, 77,
                                           -0.05f, 0.05f));
    std::vector<float> norm_h = bf16_round(normal(D, 5, 0.3, 1.0));
    ModelWeights w;
    w.embed = table;
    w.embed_norm = pool.up(norm_h);
    // rows: 0 (id 3), 1 (image row 1), 2 (id 200057), 3 (bad id 200058), 4 unused, 5 (id -1)
    std::vector<int> ids = {3, 200054, 200057, 200058, 0, -1};
    std::vector<int> tok_row = {0, 0, 1, 1, -1, 2};
    std::vector<int> img = {-1, 1, -1, -1, -1, -1};
    std::vector<int> rseq = {0, 2, 3};
    StepBatch b;
    b.rows = 3;
    b.tokens = 6;
    b.row_seq = pool.up(rseq);
    b.row_npast = pool.up(std::vector<int>{0, 0, 0});
    b.row_ntok = pool.up(std::vector<int>{2, 2, 1});
    b.row_tok0 = pool.up(std::vector<int>{0, 2, 4, 5});
    b.tok_row = pool.up(tok_row);
    b.input_ids = pool.up(ids);
    b.image_row = pool.up(img);
    std::vector<float> feat = bf16_round(normal(2ull * D, 9, 2.0));
    SeqTable seqs;
    seqs.max_seqs = 4;
    seqs.error = pool.zeros<uint32_t>(4);
    uint16_t* out = pool.zeros<uint16_t>(6ull * D);
    pool.put(out, std::vector<uint16_t>(D, 0x1234), 4ull * D);  // the unused row must stay untouched
    kernels::misc::EmbedArgs a;
    a.w = &w;
    a.batch = &b;
    a.image_features = pool.up(to_bf16(feat));
    a.out = out;
    a.seqs = seqs;
    REQUIRE_OK(km::embed(s, a));
    REQUIRE_OK(s.synchronize());
    auto o = pool.down(out, 6ull * D);
    UlpStats us;
    for (int t : {0, 2}) {
      auto row = from_bf16(pool.down(table + static_cast<size_t>(ids[t]) * D, D));
      std::vector<float> n(D);
      mr::weighted_norm(row.data(), norm_h.data(), n.data());
      for (int c = 0; c < D; ++c) us.add(mr::bf16_to_float(o[static_cast<size_t>(t) * D + c]), mr::bf(n[c]));
    }
    std::printf("    embed: %s\n", us.str().c_str());
    CHECK_EQ(us.diff_more, 0u);
    CHECK(us.diff1 * 200 <= us.n);
    bool img_ok = true, bad_zero = true, untouched = true;
    auto featb = to_bf16(feat);
    for (int c = 0; c < D; ++c) {
      img_ok = img_ok && o[1ull * D + c] == featb[1ull * D + c];
      bad_zero = bad_zero && o[3ull * D + c] == 0 && o[5ull * D + c] == 0;
      untouched = untouched && o[4ull * D + c] == 0x1234;
    }
    CHECK(img_ok);
    CHECK(bad_zero);
    CHECK(untouched);
    auto err = pool.down(seqs.error, 4);
    CHECK_EQ(err[0], 0u);
    CHECK_EQ(err[2], static_cast<uint32_t>(kErrBadToken));
    CHECK_EQ(err[3], static_cast<uint32_t>(kErrBadToken));
  });
}

TEST(misc_final_output) {
  for_each_device([](Device& d, Stream& s) {
    Pool pool(d);
    Scene sc(pool, {3, 0, 1, 2}, 500);
    std::vector<float> oq = normal(D, 501, 1.0), fn = bf16_round(normal(D, 502, 0.2, 1.0));
    ModelWeights w;
    w.output_query = pool.up(oq);
    w.final_norm = pool.up(fn);
    uint16_t* out = pool.zeros<uint16_t>(4ull * D);
    kernels::misc::FinalArgs a;
    a.w = &w;
    a.batch = &sc.batch;
    a.buf = &sc.buf;
    a.out = out;
    REQUIRE_OK(km::final_output(s, a));
    REQUIRE_OK(s.synchronize());
    auto o = from_bf16(pool.down(out, 4ull * D));
    UlpStats us;
    for (int b = 0; b < sc.rows; ++b) {
      if (sc.ntok[b] == 0) {
        bool zero = true;
        for (int c = 0; c < D; ++c) zero = zero && o[static_cast<size_t>(b) * D + c] == 0.0f;
        CHECK(zero);
        continue;
      }
      const int t = sc.tok0[b + 1] - 1;
      std::vector<const float*> src;
      for (int j = 0; j < kMaxDepthSources; ++j) src.push_back(sc.role_row(kFinalSources[j], t));
      std::vector<float> y(D), n(D);
      mr::depth_read(oq.data(), 1, src, y.data());
      mr::weighted_norm(y.data(), fn.data(), n.data());
      for (int c = 0; c < D; ++c) us.add(o[static_cast<size_t>(b) * D + c], mr::bf(n[c]), kSlack);
    }
    std::printf("    final_output: %s\n", us.str().c_str());
    CHECK_EQ(us.diff_more, 0u);
    CHECK(us.diff1 * 200 <= us.n);
  });
}

TEST(misc_branch_conv) {
  // A prefill chunk and the same tokens one at a time give the same bits; outputs match the
  // reference conv with the history read from (and written to) the frames.
  for_each_device([](Device& d, Stream& s) {
    const int configs[3][2] = {{0, 12}, {0, 13}, {1, 13}};  // (branch, visit): attn boundary, attn residual, mlp
    for (const auto& cfg : configs) {
      const int branch = cfg[0], visit = cfg[1];
      Pool pool(d);
      Scene a(pool, {9}, 600);  // one row of 9 tokens at positions 5..13
      Scene b(pool, {1}, 600);  // the same weights; one token per launch
      std::vector<float> z = bf16_round(normal(9ull * D, 601, 1.3));
      const uint16_t* zd = pool.up(to_bf16(z));
      const km::ConvBranch br = branch == 0 ? km::ConvBranch::kAttn : km::ConvBranch::kMlp;
      const VisitInfo vi = visit_info(visit);
      const int off = branch == 0 ? kConvOffAttn : kConvOffMlp;
      const std::vector<float>& taps = branch == 0 ? a.attn_taps_h : a.mlp_taps_h;
      std::vector<float> hist = bf16_round(normal(3ull * D, 602, 0.9));  // inputs of positions 2, 3, 4
      for (Scene* sc : {&a, &b})
        for (int q = 0; q < 3; ++q)
          pool.put(sc->conv.data, to_bf16(std::vector<float>(hist.begin() + q * D, hist.begin() + (q + 1) * D)),
                   conv_index(0, vi.slot, (2 + q) & (kConvFrames - 1), off));
      VisitCtx ca = a.ctx(visit);
      REQUIRE_OK(km::branch_conv(s, ca, br, zd));
      std::vector<std::vector<float>> outs;
      uint16_t* bx = b.buf.role[static_cast<int>(vi.x_in)];
      for (int i = 0; i < 9; ++i) {
        pool.put(const_cast<int*>(b.batch.row_npast), std::vector<int>{5 + i});
        pool.put(bx, to_bf16(std::vector<float>(a.role_row(vi.x_in, i), a.role_row(vi.x_in, i) + D)));
        pool.put(b.buf.h, std::vector<float>(a.h_h.begin() + static_cast<size_t>(i) * D, a.h_h.begin() + static_cast<size_t>(i + 1) * D));
        VisitCtx cb = b.ctx(visit);
        REQUIRE_OK(km::branch_conv(s, cb, br, zd + static_cast<size_t>(i) * D));
        REQUIRE_OK(s.synchronize());
        if (branch == 0)
          outs.push_back(pool.down(b.buf.h, D));
        else
          outs.push_back(from_bf16(pool.down(b.buf.role[static_cast<int>(vi.x_out)], D)));
      }
      std::vector<float> chunk_out = branch == 0 ? pool.down(a.buf.h, 9ull * D)
                                                 : from_bf16(pool.down(a.buf.role[static_cast<int>(vi.x_out)], 9ull * D));
      size_t mism = 0, chunk_vs_step = 0;
      for (int c = 0; c < D; ++c) {
        float zz[14] = {};
        for (int q = 0; q < 3; ++q) zz[2 + q] = hist[static_cast<size_t>(q) * D + c];
        for (int i = 0; i < 9; ++i) zz[5 + i] = z[static_cast<size_t>(i) * D + c];
        for (int i = 0; i < 9; ++i) {
          const int p = 5 + i;
          const float y = mr::sconv(taps.data() + static_cast<size_t>(c) * 4, zz[p], zz[p - 1], zz[p - 2], zz[p - 3]);
          float ref;
          if (branch == 0)
            ref = vi.boundary ? y : a.role_row(vi.x_in, i)[c] + y;
          else
            ref = mr::bf(a.h_h[static_cast<size_t>(i) * D + c] + y);
          if (chunk_out[static_cast<size_t>(i) * D + c] != ref) ++mism;
          if (chunk_out[static_cast<size_t>(i) * D + c] != outs[i][c]) ++chunk_vs_step;
        }
      }
      std::printf("    branch_conv %s visit %d: %zu mismatches vs reference, %zu chunk vs step\n",
                  branch == 0 ? "attn" : "mlp", visit, mism, chunk_vs_step);
      CHECK_EQ(mism, 0u);
      CHECK_EQ(chunk_vs_step, 0u);
      // frames of positions 11, 12, 13 hold z of tokens 6, 7, 8 (both runs)
      bool frames = true;
      for (Scene* sc : {&a, &b})
        for (int q = 0; q < 3; ++q) {
          auto fr = pool.down(sc->conv.data + conv_index(0, vi.slot, (11 + q) & (kConvFrames - 1), off), D);
          for (int c = 0; c < D; ++c) frames = frames && fr[c] == mr::float_to_bf16(z[static_cast<size_t>(6 + q) * D + c]);
        }
      CHECK(frames);
    }
  });
}

TEST(misc_reset_sequence) {
  for_each_device([](Device& d, Stream& s) {
    Pool pool(d);
    ConvStateView cv;
    cv.max_seqs = 3;
    const size_t per = static_cast<size_t>(kSlots) * kConvFrames * kConvWidth;
    cv.data = pool.up(std::vector<uint16_t>(3 * per, 0x3f80));
    SeqTable seqs;
    seqs.max_seqs = 3;
    seqs.error = pool.up(std::vector<uint32_t>{5, 6, 7});
    REQUIRE_OK(km::reset_sequence(s, cv, seqs, 1));
    REQUIRE_OK(s.synchronize());
    auto all = pool.down(cv.data, 3 * per);
    size_t bad = 0;
    for (size_t i = 0; i < 3 * per; ++i) bad += all[i] != ((i / per == 1) ? 0 : 0x3f80);
    CHECK_EQ(bad, 0u);
    auto e = pool.down(seqs.error, 3);
    CHECK(e[0] == 5 && e[1] == 0 && e[2] == 7);
  });
}

TEST(misc_lm_head) {
  for_each_device([](Device& d, Stream& s) {
    Pool pool(d);
    using namespace ts::kernels::dense;
    DenseWeights w;
    w.type = WeightType::kQ8;
    w.n = kVocab;
    w.k = D;
    w.group = 128;
    w.data = pool.raw(static_cast<size_t>(kVocab) * D);
    w.scales = pool.zeros<float>(static_cast<size_t>(kVocab) * 18);
    REQUIRE_OK(fill_random_q8(s, w, 31, 1e-3f, 4e-3f));
    ModelWeights mw;
    mw.lm_head = w;
    for (int rows : {1, 3}) {  // 1: the scalar decode GEMV path; 3: the WMMA path
    std::vector<float> y = bf16_round(normal(static_cast<size_t>(rows) * D, 32 + rows, 1.0));
    kernels::misc::HeadArgs a;
    a.w = &mw;
    a.y = pool.up(to_bf16(y));
    a.rows = rows;
    a.raw = pool.zeros<uint16_t>(static_cast<size_t>(rows) * kLogitsLd);
    a.logits = pool.zeros<float>(static_cast<size_t>(rows) * kLogitsLd);
    REQUIRE_OK(km::lm_head(s, a));
    REQUIRE_OK(s.synchronize());
    std::vector<int> check_rows;
    for (int r = 0; r < 512; ++r) check_rows.push_back(r);
    for (int r = kVocab - 512; r < kVocab; ++r) check_rows.push_back(r);
    for (int r = 0; r < 1024; ++r) check_rows.push_back(1000 + r * 193);
    auto raw = pool.down(a.raw, static_cast<size_t>(rows) * kLogitsLd);
    auto lg = pool.down(a.logits, static_cast<size_t>(rows) * kLogitsLd);
    UlpStats us;
    size_t cap_bad = 0;
    double maxabs = 0;
    for (int n : check_rows) {
      auto q = pool.down(static_cast<const int8_t*>(w.data) + static_cast<size_t>(n) * D, D);
      auto sc = pool.down(w.scales + static_cast<size_t>(n) * 18, 18);
      for (int b = 0; b < rows; ++b) {
        double acc = 0;
        for (int k = 0; k < D; ++k) acc += static_cast<double>(q[k] * sc[k / 128]) * y[static_cast<size_t>(b) * D + k];
        const float rb = mr::bf(static_cast<float>(acc));
        const float g = mr::bf16_to_float(raw[static_cast<size_t>(b) * kLogitsLd + n]);
        us.add(g, rb);
        const float l = lg[static_cast<size_t>(b) * kLogitsLd + n];
        maxabs = std::fmax(maxabs, std::fabs(acc));
        if (std::fabs(l - mr::head_softcap(g)) > 2e-6f * 30.0f) ++cap_bad;
      }
    }
    std::printf("    lm_head rows=%d: raw %s (max |logit| %.1f); softcap mismatches %zu\n", rows, us.str().c_str(), maxabs,
                cap_bad);
    CHECK_EQ(us.diff_more, 0u);
    CHECK(us.diff1 * 100 <= us.n);
    CHECK_EQ(cap_bad, 0u);
    }
  });
}
