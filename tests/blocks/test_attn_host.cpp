// Host checks of the decode attention: rotary angles against FP64 (with the other candidates), the
// FP64 reference of the GPU tests against the settled model reference, and what the launcher refuses.
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "blocks/attn_decode.h"
#include "blocks/attn_decode_math.h"
#include "blocks/kv.h"
#include "blocks/rope.h"
#include "core/test.h"
#include "blocks/attn_kv.h"
#include "lm/kv_type.h"
#include "ref/numeric.h"
#include "ref/qwen3.h"
#include "test_attn_ref.h"

namespace {

using namespace ts;
using namespace ts::blocks;

// ---- rotary angles ---------------------------------------------------------------------------------------------------

struct AngleError {
  double cs = 0;     // max |c - cos| or |s - sin|
  double rad = 0;    // max error of the angle itself, atan2 of the result against the exact one
  void add(double c, double s, double exact) {
    const double ec = std::cos(exact), es = std::sin(exact);
    cs = std::max({cs, std::fabs(c - ec), std::fabs(s - es)});
    rad = std::max(rad, std::fabs(std::atan2(s * ec - c * es, c * ec + s * es)));
  }
};

std::vector<int> positions() {
  std::vector<int> p;
  for (int i = 0; i < 4096; ++i) p.push_back(i);
  for (int i = 0; i < 2048; ++i) p.push_back(40960 - 2048 + i);
  for (int i = 0; i < 4096; ++i) p.push_back(262144 - 4096 + i);
  for (int i = 4096; i < 262144; i += 37) p.push_back(i);
  return p;
}

TEST(attn_rope_angles) {
  for (int d : {128, 256}) {
    for (double base : {1e6, 1e7}) {
      const std::vector<uint64_t> turns = rope_turns(base, d);
      AngleError fixed[2], f32[2], table[2], two[2];  // [0]: positions below 40,960; [1]: all
      const float b32 = static_cast<float>(base);
      constexpr int kLow = 512;
      for (int i = 0; i < d / 2; ++i) {
        const double theta = std::pow(base, -2.0 * i / d);
        const float t32 = 1.0f / std::pow(b32, static_cast<float>(2 * i) / static_cast<float>(d));
        std::vector<float> lo(2 * kLow), hi(2 * 512);
        for (int p = 0; p < kLow; ++p) {
          lo[2 * p] = static_cast<float>(std::cos(p * theta));
          lo[2 * p + 1] = static_cast<float>(std::sin(p * theta));
        }
        for (int p = 0; p < 512; ++p) {
          hi[2 * p] = static_cast<float>(std::cos(static_cast<double>(p) * kLow * theta));
          hi[2 * p + 1] = static_cast<float>(std::sin(static_cast<double>(p) * kLow * theta));
        }
        for (int p : positions()) {
          const double exact = p * theta;
          const RopeCs r = rope_cs(turns[static_cast<size_t>(i)], p);
          const float a32 = static_cast<float>(p) * t32;
          const float *l = &lo[2 * (p % kLow)], *h = &hi[2 * (p / kLow)];
          const float tc = std::fma(h[0], l[0], -(h[1] * l[1])), ts_ = std::fma(h[1], l[0], h[0] * l[1]);
          for (int k = p < 40960 ? 0 : 1; k < 2; ++k) {
            fixed[k].add(r.c, r.s, exact);
            f32[k].add(std::cos(a32), std::sin(a32), exact);
            table[k].add(static_cast<float>(std::cos(exact)), static_cast<float>(std::sin(exact)), exact);
            two[k].add(tc, ts_, exact);
          }
        }
      }
      for (int k = 0; k < 2; ++k)
        std::printf("rope d %d base %.0e positions < %d: max |cos,sin error| (angle error, rad)  fixed point %.2e (%.2e)  "
                    "FP64 table stored FP32 %.2e (%.2e)  two-level FP32 %.2e (%.2e)  FP32 angles %.2e (%.2e)\n",
                    d, base, k ? 262144 : 40960, fixed[k].cs, fixed[k].rad, table[k].cs, table[k].rad, two[k].cs, two[k].rad,
                    f32[k].cs, f32[k].rad);
      CHECK(fixed[1].cs < 1.3e-7);
      CHECK(fixed[1].rad < 1.3e-7);
      CHECK(f32[1].rad > 1e-3);  // the reason for all this
    }
  }
}

// How much a score moves when the angles are FP32: the same q and k, scores of unit-variance heads.
TEST(attn_rope_score_error) {
  for (int d : {128, 256}) {
    const double base = 1e6;
    const std::vector<uint64_t> turns = rope_turns(base, d);
    for (int p : {1000, 40959, 262143}) {
      double e_fixed = 0, e_f32 = 0;
      for (int trial = 0; trial < 400; ++trial) {
        const int pk = std::max(0, p - (1 << (trial % 18)));
        double s[3] = {0, 0, 0};
        for (int i = 0; i < d / 2; ++i) {
          const double q0 = attn_ref::noise(1, trial, i), q1 = attn_ref::noise(2, trial, i);
          // a key that agrees with the query, so the score is large
          const double k0 = 0.7 * q0 + 0.7 * attn_ref::noise(3, trial, i), k1 = 0.7 * q1 + 0.7 * attn_ref::noise(4, trial, i);
          const double theta = std::pow(base, -2.0 * i / d);
          const float t32 = 1.0f / std::pow(static_cast<float>(base), static_cast<float>(2 * i) / static_cast<float>(d));
          auto rel = [&](double cq, double sq, double ck, double sk) {
            return (q0 * cq - q1 * sq) * (k0 * ck - k1 * sk) + (q0 * sq + q1 * cq) * (k0 * sk + k1 * ck);
          };
          const RopeCs a = rope_cs(turns[static_cast<size_t>(i)], p), b = rope_cs(turns[static_cast<size_t>(i)], pk);
          s[0] += rel(std::cos(p * theta), std::sin(p * theta), std::cos(pk * theta), std::sin(pk * theta));
          s[1] += rel(a.c, a.s, b.c, b.s);
          const float fa = static_cast<float>(p) * t32, fb = static_cast<float>(pk) * t32;
          s[2] += rel(std::cos(fa), std::sin(fa), std::cos(fb), std::sin(fb));
        }
        const double n = std::sqrt(static_cast<double>(d));
        e_fixed = std::max(e_fixed, std::fabs(s[1] - s[0]) / n);
        e_f32 = std::max(e_f32, std::fabs(s[2] - s[0]) / n);
      }
      std::printf("rope score error d %d position %d: fixed point %.2e, FP32 angles %.2e (largest of 400)\n", d, p, e_fixed,
                  e_f32);
      CHECK(e_fixed < 3e-6);
    }
  }
}

TEST(attn_rope_rotation) {
  // lower: u c - w s; upper: u s + w c
  const RopeCs a{0.8f, 0.6f};
  CHECK_NEAR(rope_rotate(a, false, 2.0f, 3.0f), 2.0 * 0.8 - 3.0 * 0.6, 1e-6);
  CHECK_NEAR(rope_rotate(a, true, 3.0f, 2.0f), 2.0 * 0.6 + 3.0 * 0.8, 1e-6);
  CHECK_EQ(rope_partner(5, 64), 69);
  CHECK_EQ(rope_partner(69, 64), 5);
}

// The FP32 recipe of the kernel against FP64: the codes of q and k agree within the derived bound, and nothing else.
TEST(attn_recipe_codes) {
  for (int d : {128, 256}) {
    int differ = 0, unexplained = 0, n = 0;
    double worst = 0;
    for (double gain : {0.3, 1.2, 4.0})
      for (int t = 0; t < 600; ++t) {
        attn_ref::Spec s;
        s.heads = s.kv_heads = 1;
        s.d = d;
        std::vector<uint16_t> g(static_cast<size_t>(d));
        std::vector<double> x(static_cast<size_t>(d));
        for (int j = 0; j < d; ++j) {
          g[j] = attn_ref::to_bf16(gain * (1 + 0.35 * attn_ref::noise(101, j, 0)));
          x[j] = attn_ref::bf16_value(attn_ref::to_bf16(std::pow(10.0, t % 7 - 3) * attn_ref::noise(7, t, j)));
        }
        s.q_gain = g.data();
        const attn_ref::Token tok = attn_ref::new_token(s, x, x, x, t * 436);
        for (int j = 0; j < d; ++j) {
          const double pair = std::hypot(tok.q[j], tok.q[rope_partner(j, d / 2)]);
          const uint16_t got = attn_ref::to_f16(static_cast<double>(tok.fq[j]));
          worst = std::max(worst, std::fabs(tok.fq[j] - tok.q[j]) / pair);
          ++n;
          differ += got != attn_ref::to_f16(tok.q[j]);
          unexplained += !attn_ref::codes_agree(got, tok.q[j], pair, d);
        }
      }
    std::printf("FP32 recipe d %d: largest error %.2e of the pair (bound %.2e); FP16 codes differ from FP64 %.4f %%, unexplained %d\n",
                d, worst, attn_ref::recipe_bound(d), 100.0 * differ / n, unexplained);
    CHECK(worst < attn_ref::recipe_bound(d));
    CHECK_EQ(unexplained, 0);
  }
  CHECK(!attn_ref::codes_agree(static_cast<uint16_t>(attn_ref::to_f16(1.0) + 1), 1.0, 1.0, 128));  // a wrong code is refused
}

// ---- number formats and the layout -----------------------------------------------------------------------------------

TEST(attn_number_formats) {
  for (uint32_t h = 0; h < 65536; ++h) {
    const uint16_t u = static_cast<uint16_t>(h);
    const double v = attn_ref::f16_value(u);
    if (std::isnan(v)) continue;
    if (attn_ref::to_f16(v) != u) CHECK_EQ(attn_ref::to_f16(v), u);
    const double b = attn_ref::bf16_value(u);
    if (std::isnan(b)) continue;
    if (attn_ref::to_bf16(b) != u) CHECK_EQ(attn_ref::to_bf16(b), u);
  }
  for (int i = 0; i < 20000; ++i) {
    const float f = static_cast<float>(attn_ref::noise(9, i, 0) * std::pow(2.0, i % 60 - 30));
    CHECK(attn_ref::to_bf16(static_cast<double>(f)) == blk_to_bf16(f));
  }
  CHECK_EQ(attn_ref::to_f16(65519.0), 0x7bff);
  CHECK_EQ(attn_ref::to_f16(65520.0), 0x7c00);
}

TEST(attn_kv_layout) {
  // codec numbers and block sizes are lm's
  CHECK_EQ(static_cast<int>(lm::KvType::kFp16), static_cast<int>(kKvFp16));
  CHECK_EQ(static_cast<int>(lm::KvType::kBf16), static_cast<int>(kKvBf16));
  CHECK_EQ(static_cast<int>(lm::KvType::kInt8), static_cast<int>(kKvInt8));
  CHECK_EQ(static_cast<int>(lm::KvType::kInt4), static_cast<int>(kKvInt4));
  CHECK_EQ(static_cast<int>(lm::KvType::kNvfp4), static_cast<int>(kKvNvfp4));
  CHECK_EQ(static_cast<int>(lm::KvType::kTurboQuant), static_cast<int>(kKvTurboQuant));
  CHECK_EQ(static_cast<int>(lm::KvType::kFp16Int8), static_cast<int>(kKvFp16Int8Format));
  CHECK_EQ(static_cast<int>(lm::KvType::kInt8Pair), static_cast<int>(kKvInt8PairFormat));
  CHECK_EQ(static_cast<int>(lm::KvType::kFp16Int4s), static_cast<int>(kKvFp16Int4sFormat));
  CHECK_EQ(static_cast<int>(lm::KvType::kFp16Nvfp4s), static_cast<int>(kKvFp16Nvfp4sFormat));
  for (lm::KvType t : {lm::KvType::kFp16Int8, lm::KvType::kInt8Pair, lm::KvType::kFp16Int4s, lm::KvType::kFp16Nvfp4s})
    CHECK_EQ(std::string(lm::kv_type_name(t)), std::string(attn_kv_name(static_cast<int>(t))));
  for (auto gd : {std::pair<int, int>{8, 128}, {4, 256}}) {
    auto l = lm::kv_layout(lm::KvType::kFp16, 36, gd.first, gd.second);
    REQUIRE(l.is_ok());
    CHECK_EQ(l->block_bytes, 65536u);
    const size_t group = static_cast<size_t>(gd.second) * 2;
    CHECK_EQ(kv_group_offset(group, gd.first, false, 0, 0), 0u);
    CHECK_EQ(kv_group_offset(group, gd.first, false, 1, 2), group * 18);
    CHECK_EQ(kv_group_offset(group, gd.first, true, 0, 0), l->block_bytes / 2);
    CHECK_EQ(kv_group_offset(group, gd.first, true, gd.first - 1, 15) + group, l->block_bytes);
  }
}

// ---- the reference of the GPU tests against src/ref/qwen3 ------------------------------------------------------------

// One layer whose projections are random and whose output matrix is the identity, so attn_branch() is the head outputs.
TEST(attn_ref_equals_settled_reference) {
  ref::qwen3::Config c;
  c.heads = 8;
  c.kv_heads = 2;
  c.head_dim = 16;
  c.hidden = 128;
  c.layers = 1;
  c.ffn = 16;
  c.vocab = 3;
  c.rms_eps = 1e-6;
  c.rope_theta = 1e6;
  std::map<std::string, std::pair<std::vector<int64_t>, std::vector<uint16_t>>> t;
  auto add = [&](const std::string& name, std::vector<int64_t> shape, double scale, double offset, bool identity) {
    auto& e = t[name];
    e.first = shape;
    const int64_t cols = shape.size() > 1 ? shape[1] : 1, n = shape[0] * cols;
    for (int64_t i = 0; i < n; ++i)
      e.second.push_back(attn_ref::to_bf16(identity ? (i / cols == i % cols ? 1.0 : 0.0)
                                                    : offset + scale * attn_ref::noise(t.size(), i, 5)));
  };
  const std::string l = "model.layers.0.";
  add("model.embed_tokens.weight", {3, 128}, 1, 0, false);
  add("model.norm.weight", {128}, 0.2, 1, false);
  add("lm_head.weight", {3, 128}, 1, 0, false);
  add(l + "input_layernorm.weight", {128}, 0, 1, false);
  add(l + "post_attention_layernorm.weight", {128}, 0, 1, false);
  add(l + "self_attn.q_norm.weight", {16}, 0.5, 1.2, false);
  add(l + "self_attn.k_norm.weight", {16}, 0.5, 1.2, false);
  add(l + "self_attn.q_proj.weight", {128, 128}, 0.2, 0, false);
  add(l + "self_attn.k_proj.weight", {32, 128}, 0.2, 0, false);
  add(l + "self_attn.v_proj.weight", {32, 128}, 0.2, 0, false);
  add(l + "self_attn.o_proj.weight", {128, 128}, 0, 0, true);
  add(l + "mlp.gate_proj.weight", {16, 128}, 0.2, 0, false);
  add(l + "mlp.up_proj.weight", {16, 128}, 0.2, 0, false);
  add(l + "mlp.down_proj.weight", {128, 16}, 0.2, 0, false);
  const std::string path = "/tmp/twostroke_attn_ref_" + std::to_string(getpid()) + ".safetensors";
  {
    std::string hdr = "{";
    size_t off = 0;
    for (const auto& e : t) {
      if (off) hdr += ",";
      hdr += "\"" + e.first + "\":{\"dtype\":\"BF16\",\"shape\":[";
      for (size_t i = 0; i < e.second.first.size(); ++i) hdr += (i ? "," : "") + std::to_string(e.second.first[i]);
      hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + e.second.second.size() * 2) + "]}";
      off += e.second.second.size() * 2;
    }
    hdr += "}";
    while (hdr.size() % 8) hdr += ' ';
    std::ofstream f(path, std::ios::binary);
    const uint64_t n = hdr.size();
    f.write(reinterpret_cast<const char*>(&n), 8);
    f << hdr;
    for (const auto& e : t) f.write(reinterpret_cast<const char*>(e.second.second.data()), static_cast<std::streamsize>(e.second.second.size() * 2));
  }
  weights::SafetensorsFile file;
  REQUIRE_OK(file.open(path));
  ref::qwen3::Model model;
  REQUIRE_OK(model.bind(c, {&file}));

  const int T = 37;
  ref::qwen3::Mat x(T, 128);
  for (int p = 0; p < T; ++p)
    for (int i = 0; i < 128; ++i) x.row(p)[i] = static_cast<float>(attn_ref::noise(77, p, i));
  ref::qwen3::LayerCache cache;
  const ref::qwen3::Mat want = model.attn_branch(0, cache, 0, x);

  attn_ref::Spec s;
  s.heads = 8;
  s.kv_heads = 2;
  s.d = 16;
  s.q_gain = t[l + "self_attn.q_norm.weight"].second.data();
  s.k_gain = t[l + "self_attn.k_norm.weight"].second.data();
  std::vector<attn_ref::Token> tok;
  double num = 0, den = 0, kv = 0;
  for (int p = 0; p < T; ++p) {
    std::vector<double> h(128);
    double ss = 0;
    for (int i = 0; i < 128; ++i) ss += static_cast<double>(x.row(p)[i]) * x.row(p)[i];
    for (int i = 0; i < 128; ++i) h[i] = x.row(p)[i] / std::sqrt(ss / 128 + 1e-6);
    auto mv = [&](const char* name, int n) {
      const auto& w = t[l + "self_attn." + name + ".weight"].second;
      std::vector<double> y(static_cast<size_t>(n), 0.0);
      for (int i = 0; i < n; ++i)
        for (int j = 0; j < 128; ++j) y[i] += attn_ref::bf16_value(w[static_cast<size_t>(i * 128 + j)]) * h[j];
      return y;
    };
    tok.push_back(attn_ref::new_token(s, mv("q_proj", 128), mv("k_proj", 32), mv("v_proj", 32), p));
    for (int i = 0; i < 32; ++i) {
      kv = std::max(kv, std::fabs(tok[p].k[i] - cache.k[static_cast<size_t>(p * 32 + i)]));
      kv = std::max(kv, std::fabs(tok[p].v[i] - cache.v[static_cast<size_t>(p * 32 + i)]));
    }
    for (int h8 = 0; h8 < 8; ++h8) {
      std::vector<double> out(16);
      const int g = h8 / 4;
      attn_ref::attend(s, &tok[p].q[static_cast<size_t>(h8 * 16)], p + 1,
                       [&](int64_t q, int j) { return tok[q].k[static_cast<size_t>(g * 16 + j)]; },
                       [&](int64_t q, int j) { return tok[q].v[static_cast<size_t>(g * 16 + j)]; }, out.data());
      for (int j = 0; j < 16; ++j) {
        const double w = want.row(p)[h8 * 16 + j];
        num += (out[j] - w) * (out[j] - w);
        den += w * w;
      }
    }
  }
  std::remove(path.c_str());
  std::printf("FP64 test reference against src/ref/qwen3: relative %.2e, rotated K and V max abs %.2e\n",
              std::sqrt(num / den), kv);
  CHECK(std::sqrt(num / den) < 2e-6);
  CHECK(kv < 1e-5);
}

TEST(attn_row_checks) {
  const int32_t seq[4] = {2, -1, 0, 1};
  auto ok = [&](std::vector<int32_t> s, std::vector<int32_t> t) { return attn_check_rows(4, 4, 3, s.data(), t.data()).is_ok(); };
  const std::vector<int32_t> s(seq, seq + 4);
  CHECK(ok(s, {0, 1, 2, 3}));
  CHECK(ok(s, {0, -99, 2, 3}));  // an inactive row's token row is not read
  CHECK(ok({-7, -1, -1, -1}, {9, 9, 9, 9}));
  CHECK(!ok(s, {0, 1, 2, 4}));
  CHECK(!ok(s, {-1, 1, 2, 3}));
  CHECK(!ok(s, {0, 1, 0, 3}));          // two rows on one token row
  CHECK(!ok({2, -1, 2, 1}, {0, 1, 2, 3}));  // two rows of one sequence
  CHECK(!ok({3, -1, 0, 1}, {0, 1, 2, 3}));  // a slot outside
}

// ---- refusals --------------------------------------------------------------------------------------------------------

TEST(attn_refusals) {
  AttnShape s{32, 8, 128};
  AttnOptions o;
  AttnArgs a;
  int32_t dummy[4] = {};
  uint32_t err[1] = {};
  uint16_t bf[1] = {};
  uint64_t turns[1] = {};
  a.step.rows = a.step.tokens = 1;
  a.step.kv_len = 1024;
  a.step.row_seq = a.step.row_npast = a.step.row_tok0 = a.step.tok_pos = dummy;
  a.seqs = {dummy, err, 1};
  a.kv.pool = err;
  a.kv.table = dummy;
  a.kv.num_blocks = a.kv.max_seqs = a.kv.layers = a.kv.blocks_per_seq = 1;
  a.kv.block_tokens = 16;
  a.kv.block_bytes = 65536;
  a.kv.heads = 8;
  a.kv.head_dim = 128;
  a.qkv = bf;
  a.out = bf;
  a.rope = turns;
  CHECK_OK(attn_check(s, o, a));
  auto bad_shape = [&](AttnShape x) { return !attn_check(x, o, a).is_ok(); };
  CHECK(bad_shape({32, 5, 128}));
  CHECK(bad_shape({32, 0, 128}));
  CHECK(bad_shape({32, 8, 64}));
  CHECK(bad_shape({32, 8, 96}));
  CHECK(!bad_shape({64, 8, 128}));  // 8 queries a KV head
  CHECK(bad_shape({(kMaxQueriesPerGroup + 1) * 8, 8, 128}));
  {
    AttnOptions x;
    x.rope_pairs = RopePairs::kAdjacent;
    CHECK(!attn_check(s, x, a).is_ok());
    x = {};
    x.rot_dim = 32;
    CHECK(attn_check(s, x, a).is_ok());
    x.rot_dim = 31;
    CHECK(!attn_check(s, x, a).is_ok());
    x.rot_dim = 130;
    CHECK(!attn_check(s, x, a).is_ok());
    x.rot_dim = 128;
    CHECK(attn_check(s, x, a).is_ok());
    x = {};
    x.output_gate = true;
    CHECK(!attn_check(s, x, a).is_ok());
    x = {};
    x.chunk = 100;
    CHECK(!attn_check(s, x, a).is_ok());
  }
  auto with = [&](auto f) {
    AttnArgs x = a;
    f(x);
    return attn_check(s, o, x).is_ok();
  };
  CHECK(!with([](AttnArgs& x) { x.kv.codec = kKvInt8; }));
  CHECK(!with([](AttnArgs& x) { x.kv.block_bytes = 32768; }));
  CHECK(!with([](AttnArgs& x) { x.kv.heads = 4; }));
  CHECK(!with([](AttnArgs& x) { x.layer = 1; }));
  CHECK(!with([](AttnArgs& x) { x.step.kv_len = 1025; }));  // no workspace
  CHECK(!with([](AttnArgs& x) { x.step.decode = false; }));
  CHECK(!with([](AttnArgs& x) { x.qkv_ld = 6143; }));
  CHECK(!with([](AttnArgs& x) { x.rope = nullptr; }));
  CHECK_EQ(attn_workspace_bytes(s, o, 16, 1024), 0u);
  CHECK_EQ(attn_workspace_bytes(s, o, 2, 4096), size_t{2} * 32 * 4 * 132 * 4);
  CHECK_EQ(attn_class_name(s), std::string("d128xq4"));
  CHECK_EQ(attn_class_name({16, 8, 128}), std::string("d128xq2"));
  CHECK_EQ(attn_class_name({24, 4, 256}), std::string("runtime"));
  // the exact copies: only when everything that is constant in them is what the step has
  AttnArgs c = a;
  c.q_gain = c.k_gain = bf;
  CHECK_EQ(attn_copy(s, o, c), std::string("32x8x128"));
  CHECK_EQ(attn_copy({16, 8, 128}, o, c), std::string("16x8x128"));
  CHECK_EQ(attn_copy({8, 8, 128}, o, c), std::string(""));
  CHECK_EQ(attn_copy({32, 4, 128}, o, c), std::string(""));
  CHECK_EQ(attn_copy({32, 8, 256}, o, c), std::string(""));
  auto copy_with = [&](auto f) {
    AttnArgs x = c;
    AttnOptions y = o;
    f(x, y);
    return attn_copy(s, y, x);
  };
  CHECK_EQ(copy_with([](AttnArgs& x, AttnOptions&) { x.qkv_ld = 6144; x.out_ld = 4096; x.k_off = 4096; x.v_off = 5120; }), std::string("32x8x128"));
  CHECK_EQ(copy_with([](AttnArgs& x, AttnOptions&) { x.qkv_ld = 6208; }), std::string(""));
  CHECK_EQ(copy_with([](AttnArgs& x, AttnOptions&) { x.out_ld = 4160; }), std::string(""));
  CHECK_EQ(copy_with([](AttnArgs& x, AttnOptions&) { x.q_off = 1024; }), std::string(""));
  CHECK_EQ(copy_with([](AttnArgs& x, AttnOptions&) { x.k_off = 5120; x.v_off = 4096; }), std::string(""));
  CHECK_EQ(copy_with([](AttnArgs& x, AttnOptions&) { x.q_gain = nullptr; }), std::string(""));
  CHECK_EQ(copy_with([](AttnArgs& x, AttnOptions&) { x.k_gain = nullptr; }), std::string(""));
  CHECK_EQ(copy_with([&](AttnArgs& x, AttnOptions&) { x.q_codes = bf; }), std::string(""));
  CHECK_EQ(copy_with([](AttnArgs& x, AttnOptions&) { x.kv.block_bytes = 65536 + 256; }), std::string(""));
  CHECK_EQ(copy_with([](AttnArgs&, AttnOptions& y) { y.norm_eps = 1e-5; }), std::string(""));
  CHECK_EQ(copy_with([](AttnArgs&, AttnOptions& y) { y.score_scale = 0.1f; }), std::string(""));
  CHECK_EQ(copy_with([](AttnArgs&, AttnOptions& y) { y.chunk = 2048; }), std::string(""));
  CHECK_EQ(attn_class_name({8, 8, 128}), std::string("runtime"));
}

}  // namespace
