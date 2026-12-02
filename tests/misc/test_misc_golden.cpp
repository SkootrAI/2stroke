// Golden checks of the misc kernels on the real checkpoint and the research-side dumps of prompt
// `story`. SKIP when TWOSTROKE_MODEL_DIR (default /srv/models/inkling2-mini-hf)
// or TWOSTROKE_GOLDEN_DIR (default ~/runs/2stroke-ref/golden) is absent.
//   - embed (remapped compact table) against visit_in[0] = E;
//   - the message reads of all 24 gated visits against story.messages (this also checks the merged
//     [12][4] query order, through the full gated attn_input with real controllers;
//   - final_output against bf16(story.final_normed) (entry 48 of the hidden tuple);
//   - lm_head with BF16 and with Q8G (production) weights against story.visit_logits.
// Large weights go to each device once per test.
#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#include "core/test.h"
#include "gpu_util.h"
#include "kernels/dense/dense.h"
#include "kernels/misc/misc.h"
#include "misc_ref.h"
#include "blocks/inkling2/layout.h"
#include "ref/io.h"

using namespace ts;
using namespace ts::model;
using namespace ts::misc_test;
using namespace ts::backend;
namespace km = ts::kernels::misc;
namespace mr = ts::misc_ref;

namespace {

constexpr int D = kHidden;

std::string env_or(const char* k, const std::string& def) {
  const char* e = std::getenv(k);
  return e ? e : def;
}
std::string model_dir() { return env_or("TWOSTROKE_MODEL_DIR", "/srv/models/inkling2-mini-hf"); }
std::string golden_dir() {
  const char* h = std::getenv("HOME");
  return env_or("TWOSTROKE_GOLDEN_DIR", std::string(h ? h : "") + "/runs/2stroke-ref/golden");
}
bool exists(const std::string& p) {
  struct stat st;
  return stat(p.c_str(), &st) == 0;
}

struct Golden {
  ref::SafetensorsFile st;
  ref::NpyArray ids, vin, vout, msgs, fblocks, fnormed, logits;
  int n = 0;
};

Golden& golden() {
  static Golden g;
  static bool loaded = false, ok = false;
  if (!loaded) {
    loaded = true;
    const std::string m = model_dir() + "/model-00001-of-00001.safetensors";
    const std::string gd = golden_dir();
    if (exists(m) && exists(gd + "/story.visit_in.npy")) {
      ok = g.st.open(m).is_ok();
      auto ld = [&](const char* name, ref::NpyArray& a) {
        auto r = ref::npy_load(gd + "/" + name);
        if (!r.is_ok()) {
          ok = false;
          return;
        }
        a = std::move(*r);
      };
      ld("story.ids.npy", g.ids);
      ld("story.visit_in.npy", g.vin);
      ld("story.visit_out.npy", g.vout);
      ld("story.messages.npy", g.msgs);
      ld("story.final_blocks.npy", g.fblocks);
      ld("story.final_normed.npy", g.fnormed);
      ld("story.visit_logits.npy", g.logits);
      g.n = static_cast<int>(g.ids.numel());
    }
    if (!ok) g.n = 0;
  }
  if (g.n == 0) SKIP("checkpoint or golden data not available");
  return g;
}

const ref::TensorView& tensor(const std::string& name) {
  const ref::TensorView* t = golden().st.find("model.llm." + name);
  if (!t) throw std::runtime_error("missing tensor " + name);
  return *t;
}
std::vector<float> f32_of(const std::string& name) {
  const auto& t = tensor(name);
  std::vector<float> v(static_cast<size_t>(t.numel()));
  if (t.dtype == "F32") {
    std::memcpy(v.data(), t.data, v.size() * 4);
  } else {
    const uint16_t* p = reinterpret_cast<const uint16_t*>(t.data);
    for (size_t i = 0; i < v.size(); ++i) v[i] = mr::bf16_to_float(p[i]);
  }
  return v;
}
std::vector<uint16_t> bf16_of(const std::string& name) {
  const auto& t = tensor(name);
  if (t.dtype != "BF16") throw std::runtime_error(name + " is not BF16");
  const uint16_t* p = reinterpret_cast<const uint16_t*>(t.data);
  return std::vector<uint16_t>(p, p + t.numel());
}
// rows [n][D] of a [48 or 4][n][D] dump as bf16
std::vector<uint16_t> dump_rows(const ref::NpyArray& a, int index, int n) {
  std::vector<uint16_t> o(static_cast<size_t>(n) * D);
  const float* p = a.f.data() + static_cast<size_t>(index) * n * D;
  for (size_t i = 0; i < o.size(); ++i) o[i] = mr::float_to_bf16(p[i]);
  return o;
}

StepBatch prefill_batch(Pool& pool, int n) {
  std::vector<int> tok_row(n, 0), pos(n), ids(n, 0);
  for (int i = 0; i < n; ++i) pos[i] = i;
  StepBatch b;
  b.rows = 1;
  b.tokens = n;
  b.decode = false;
  b.row_seq = pool.up(std::vector<int>{0});
  b.row_npast = pool.up(std::vector<int>{0});
  b.row_ntok = pool.up(std::vector<int>{n});
  b.row_tok0 = pool.up(std::vector<int>{0, n});
  b.row_logit = pool.up(std::vector<int>{n - 1});
  b.tok_row = pool.up(tok_row);
  b.tok_pos = pool.up(pos);
  b.input_ids = pool.up(ids);
  return b;
}

}  // namespace

TEST(golden_embed) {
  Golden& g = golden();
  for_each_device([&](Device& d, Stream& s) {
    Pool pool(d);
    const int n = g.n;
    // Compact table: the distinct ids of the prompt, remapped.
    std::map<int64_t, int> remap;
    for (int64_t id : g.ids.i) remap.emplace(id, static_cast<int>(remap.size()));
    const auto& et = tensor("embed.weight");
    std::vector<uint16_t> table(remap.size() * D);
    for (auto& kv : remap)
      std::memcpy(&table[static_cast<size_t>(kv.second) * D], et.data + static_cast<size_t>(kv.first) * D * 2, D * 2);
    std::vector<int> ids(n);
    for (int t = 0; t < n; ++t) ids[t] = remap[g.ids.i[t]];
    StepBatch b = prefill_batch(pool, n);
    pool.put(const_cast<int32_t*>(b.input_ids), ids);
    ModelWeights w;
    w.embed = pool.up(table);
    w.embed_norm = pool.up(f32_of("embed_norm.weight"));
    uint16_t* out = pool.zeros<uint16_t>(static_cast<size_t>(n) * D);
    km::EmbedArgs a;
    a.w = &w;
    a.batch = &b;
    a.out = out;
    REQUIRE_OK(km::embed(s, a));
    REQUIRE_OK(s.synchronize());
    auto o = pool.down(out, static_cast<size_t>(n) * D);
    UlpStats us;
    for (size_t i = 0; i < o.size(); ++i) us.add(mr::bf16_to_float(o[i]), g.vin.f[i]);
    std::printf("    embed vs golden E: %s\n", us.str().c_str());
    CHECK_EQ(us.diff_more, 0u);
    CHECK(us.diff1 * 1000 <= us.n);
  });
}

TEST(golden_messages_via_gated_attn_input) {
  Golden& g = golden();
  // Merged message queries [12][4][D].
  const auto qa = f32_of("middle_cycle_cross_pass_queries");
  const auto qkv = f32_of("middle_cycle_cross_pass_kv_queries");
  std::vector<float> mq(12ull * 4 * D);
  for (int j = 0; j < 12; ++j) {
    std::copy_n(&qa[(2ull * j) * D], D, &mq[(j * 4ull + 0) * D]);
    std::copy_n(&qkv[(2ull * j) * D], D, &mq[(j * 4ull + 1) * D]);
    std::copy_n(&qkv[(2ull * j + 1) * D], D, &mq[(j * 4ull + 2) * D]);
    std::copy_n(&qa[(2ull * j + 1) * D], D, &mq[(j * 4ull + 3) * D]);
  }
  for_each_device([&](Device& d, Stream& s) {
    const int n = g.n;
    double worst = 0;
    size_t nonfinite = 0;
    for (int v = 18; v < 42; ++v) {
      Pool pool(d);
      const VisitInfo vi = visit_info(v);
      const int l = vi.layer, p = vi.pass;
      StepBatch b = prefill_batch(pool, n);
      StepBuffers buf;
      buf.capacity_tokens = n;
      buf.capacity_rows = 1;
      // Roles from the dumps (visit_in / visit_out are the bf16 streams.
      auto setrole = [&](Role r, const std::vector<uint16_t>& rows) { buf.role[static_cast<int>(r)] = pool.up(rows); };
      setrole(Role::kE, dump_rows(g.vin, 0, n));
      setrole(Role::kXpre, dump_rows(g.vout, 5, n));
      setrole(Role::kA0, dump_rows(g.vin, p == 2 ? 12 : 36, n));  // A_1 (pass 2 messages) / A_3 (pass 3 block)
      setrole(Role::kC0, dump_rows(g.vout, 17, n));                // C_1
      setrole(Role::kA1, dump_rows(g.vin, 24, n));                 // A_2
      setrole(Role::kC1, dump_rows(g.vout, 29, n));                // C_2
      setrole(Role::kStream, dump_rows(g.vin, v, n));
      // x_in of layers 6 and 12 lives in its role; it equals visit_in[v] by construction of the dump.
      for (int r = 0; r < 3; ++r) buf.u[r] = pool.zeros<uint16_t>(static_cast<size_t>(n) * D);
      buf.depth = pool.zeros<float>(3ull * n * D);
      buf.msg = pool.zeros<float>(4ull * n * D);
      buf.gate_z = pool.zeros<float>(static_cast<size_t>(n) * 256);
      buf.gated = pool.zeros<float>(3ull * n * D);
      buf.sync = pool.zeros<uint32_t>(step_sync_words(n));
      buf.ws.bytes = km::attn_input_workspace_bytes(n);
      buf.ws.ptr = pool.raw(buf.ws.bytes);
      LayerWeights L;
      const std::string pre = "layers." + std::to_string(l) + ".";
      L.attn_query = pool.up(f32_of("attn_res.attn_queries." + std::to_string(l - 1)));
      if (vi.global) {
        L.in_norm[0] = pool.up(f32_of(pre + "q_input_norm.weight"));
        L.in_norm[1] = pool.up(f32_of(pre + "k_input_norm.weight"));
        L.in_norm[2] = pool.up(f32_of(pre + "v_input_norm.weight"));
      } else {
        L.in_norm[0] = L.in_norm[1] = L.in_norm[2] = pool.up(f32_of(pre + "attn_norm.weight"));
      }
      std::vector<uint16_t> down, fg(4ull * D * 128);
      const char* gn[4] = {"attn", "k", "v", "mlp"};
      for (int r = 0; r < 4; ++r) {
        auto dw = bf16_of(pre + "controllers." + gn[r] + ".down_weight");
        down.insert(down.end(), dw.begin(), dw.end());
        auto fw = bf16_of(pre + "controllers." + gn[r] + ".forget_weight");
        auto gw = bf16_of(pre + "controllers." + gn[r] + ".gain_weight");
        for (int c = 0; c < D; ++c)
          for (int k = 0; k < 64; ++k) {
            fg[(static_cast<size_t>(r) * D + c) * 128 + k] = fw[static_cast<size_t>(c) * 64 + k];
            fg[(static_cast<size_t>(r) * D + c) * 128 + 64 + k] = gw[static_cast<size_t>(c) * 64 + k];
          }
      }
      L.gates.down = pool.up(down);
      L.gates.fg = pool.up(fg);
      VisitCtx ctx;
      ctx.visit = v;
      ctx.layer = &L;
      ctx.msg_queries = pool.up(mq);
      ctx.batch = &b;
      ctx.buf = &buf;
      REQUIRE_OK(km::attn_input(s, ctx));
      REQUIRE_OK(s.synchronize());
      auto m = pool.down(buf.msg, 4ull * n * D);
      double vmax = 0;
      for (int r = 0; r < 4; ++r)
        for (int t = 0; t < n; ++t) {
          const float* gp = g.msgs.f.data() + ((static_cast<size_t>(v - 18) * n + t) * 4 + r) * D;
          const float* mp = m.data() + (static_cast<size_t>(r) * n + t) * D;
          double ss = 0, mx = 0;
          for (int c = 0; c < D; ++c) ss += static_cast<double>(gp[c]) * gp[c];
          const double rms = std::sqrt(ss / D);
          for (int c = 0; c < D; ++c) mx = std::fmax(mx, std::fabs(mp[c] - gp[c]));
          vmax = std::fmax(vmax, mx / rms);
        }
      for (int r = 0; r < 3; ++r) {
        auto u = pool.down(buf.u[r], static_cast<size_t>(n) * D);
        for (uint16_t x : u) nonfinite += !std::isfinite(mr::bf16_to_float(x));
      }
      worst = std::fmax(worst, vmax);
    }
    std::printf("    messages, visits 18..41: max |gpu - golden| / rms = %.2e; non-finite u values %zu\n", worst, nonfinite);
    CHECK_LE(worst, 2e-5);
    CHECK_EQ(nonfinite, 0u);
  });
}

TEST(golden_final_output) {
  Golden& g = golden();
  for_each_device([&](Device& d, Stream& s) {
    Pool pool(d);
    const int n = g.n;
    StepBatch b;
    // n batch rows of one token each, so every position's final state is computed.
    std::vector<int> seq(n), npast(n), ntok(n, 1), tok0(n + 1), logit(n), tok_row(n);
    for (int t = 0; t < n; ++t) {
      seq[t] = 0;
      npast[t] = t;
      tok0[t] = t;
      logit[t] = t;
      tok_row[t] = t;
    }
    tok0[n] = n;
    b.rows = n;
    b.tokens = n;
    b.row_seq = pool.up(seq);
    b.row_npast = pool.up(npast);
    b.row_ntok = pool.up(ntok);
    b.row_tok0 = pool.up(tok0);
    b.row_logit = pool.up(logit);
    b.tok_row = pool.up(tok_row);
    b.input_ids = pool.up(std::vector<int>(n, 0));
    StepBuffers buf;
    buf.role[static_cast<int>(Role::kE)] = pool.up(dump_rows(g.fblocks, 0, n));
    buf.role[static_cast<int>(Role::kXpre)] = pool.up(dump_rows(g.fblocks, 1, n));
    buf.role[static_cast<int>(Role::kA0)] = pool.up(dump_rows(g.fblocks, 2, n));
    buf.role[static_cast<int>(Role::kC0)] = pool.up(dump_rows(g.fblocks, 3, n));
    buf.role[static_cast<int>(Role::kStream)] = pool.up(dump_rows(g.vout, 47, n));
    ModelWeights w;
    w.output_query = pool.up(f32_of("attn_res.output_query"));
    w.final_norm = pool.up(f32_of("norm.weight"));
    uint16_t* out = pool.zeros<uint16_t>(static_cast<size_t>(n) * D);
    km::FinalArgs a;
    a.w = &w;
    a.batch = &b;
    a.buf = &buf;
    a.out = out;
    REQUIRE_OK(km::final_output(s, a));
    REQUIRE_OK(s.synchronize());
    auto o = pool.down(out, static_cast<size_t>(n) * D);
    UlpStats us;
    for (size_t i = 0; i < o.size(); ++i) us.add(mr::bf16_to_float(o[i]), mr::bf(g.fnormed.f[i]), 1e-5);
    std::printf("    final_output vs bf16(final_normed): %s\n", us.str().c_str());
    CHECK_EQ(us.diff_more, 0u);
    CHECK(us.diff1 * 200 <= us.n);
  });
}

namespace {

struct HeadStats {
  int argmax_equal = 0;
  double max_abs = 0, median_kl = 0;
};

HeadStats compare_logits(const std::vector<float>& lg, const Golden& g) {
  HeadStats hs;
  std::vector<double> kls;
  for (int t = 0; t < g.n; ++t) {
    const float* a = lg.data() + static_cast<size_t>(t) * kLogitsLd;
    const float* r = g.logits.f.data() + static_cast<size_t>(t) * kVocab;
    int ia = 0, ir = 0;
    double ma = -1e30, mrr = -1e30;
    for (int i = 0; i < kVocab; ++i) {
      if (a[i] > a[ia]) ia = i;
      if (r[i] > r[ir]) ir = i;
      hs.max_abs = std::fmax(hs.max_abs, std::fabs(a[i] - r[i]));
      ma = std::fmax(ma, a[i]);
      mrr = std::fmax(mrr, r[i]);
    }
    hs.argmax_equal += ia == ir;
    double za = 0, zr = 0;
    for (int i = 0; i < kVocab; ++i) {
      za += std::exp(a[i] - ma);
      zr += std::exp(r[i] - mrr);
    }
    double kl = 0;
    for (int i = 0; i < kVocab; ++i) {
      const double pr = std::exp(r[i] - mrr) / zr;
      const double la = a[i] - ma - std::log(za), lr = r[i] - mrr - std::log(zr);
      kl += pr * (lr - la);
    }
    kls.push_back(kl);
  }
  std::sort(kls.begin(), kls.end());
  hs.median_kl = kls[kls.size() / 2];
  return hs;
}

}  // namespace

TEST(golden_lm_head) {
  Golden& g = golden();
  const int n = g.n;
  const auto& ut = tensor("unembed.weight");
  const uint16_t* wbf = reinterpret_cast<const uint16_t*>(ut.data);
  std::printf("    quantizing the head (Q8G, group 128, min-MSE) ...\n");
  auto q8 = kernels::dense::quantize_q8_bf16(wbf, kVocab, D, 128, kernels::dense::QuantMethod::kMinMse);
  REQUIRE_OK(q8);
  std::vector<uint16_t> y(static_cast<size_t>(n) * D);
  for (size_t i = 0; i < y.size(); ++i) y[i] = mr::float_to_bf16(g.fnormed.f[i]);
  for_each_device([&](Device& d, Stream& s) {
    for (int pass = 0; pass < 2; ++pass) {
      Pool pool(d);
      ModelWeights mw;
      mw.lm_head.n = kVocab;
      mw.lm_head.k = D;
      if (pass == 0) {
        mw.lm_head.type = kernels::dense::WeightType::kBF16;
        mw.lm_head.data = pool.up(std::vector<uint16_t>(wbf, wbf + static_cast<size_t>(kVocab) * D));
      } else {
        mw.lm_head.type = kernels::dense::WeightType::kQ8;
        mw.lm_head.group = 128;
        mw.lm_head.data = pool.up(q8->q);
        mw.lm_head.scales = pool.up(q8->scales);
      }
      km::HeadArgs a;
      a.w = &mw;
      a.y = pool.up(y);
      a.rows = n;
      a.raw = pool.zeros<uint16_t>(static_cast<size_t>(n) * kLogitsLd);
      a.logits = pool.zeros<float>(static_cast<size_t>(n) * kLogitsLd);
      REQUIRE_OK(km::lm_head(s, a));
      REQUIRE_OK(s.synchronize());
      auto lg = pool.down(a.logits, static_cast<size_t>(n) * kLogitsLd);
      const HeadStats hs = compare_logits(lg, g);
      std::printf("    lm_head %s vs golden logits: argmax %d/%d, max |diff| %.4f, median KL %.2e\n",
                  pass == 0 ? "BF16" : "Q8G ", hs.argmax_equal, n, hs.max_abs, hs.median_kl);
      if (pass == 0) {
        // BF16 weights: only fp32 summation order and the bf16 rounding of the head output differ.
        CHECK_EQ(hs.argmax_equal, n);
        CHECK_LE(hs.max_abs, 0.26);  // at most ~2 bf16 ulps at |logit| < 30 after the softcap
        CHECK_LE(hs.median_kl, 1e-4);
      } else {
        CHECK_GE(hs.argmax_equal, n - 2);
        CHECK_LE(hs.median_kl, 1e-2);
      }
    }
  });
}
