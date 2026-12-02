// Tests for the Qwen3 CPU reference (src/ref/qwen3.*). The synthetic tests need no data. The golden tests
// SKIP unless these are set:
//   TWOSTROKE_QWEN3_MODEL_DIR      folder with config.json and the safetensors files of Qwen3-0.6B (or, with its
//                                  own golden numbers, another size)
//   TWOSTROKE_QWEN3_GOLDEN_DIR     its golden numbers (MANIFEST.json describes the arrays)
//   TWOSTROKE_QWEN3_8B_GOLDEN_DIR  golden numbers of Qwen3-8B (checks that need no weights)
// Options of the golden tests:
//   TWOSTROKE_QWEN3_STREAM=1       layer streaming (Model::bind_stream): needed for the 8B in little memory
//   TWOSTROKE_QWEN3_SCORE_DIR      a folder; qwen3_golden_scoring_set writes the rows there that the golden logits lack
#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "core/test.h"
#include "ref/compare.h"
#include "ref/io.h"
#include "ref/numeric.h"
#include "ref/qwen3.h"

namespace {

using namespace ts::ref;
using ts::ref::qwen3::Cache;
using ts::ref::qwen3::Config;
using ts::ref::qwen3::Conventions;
using ts::ref::qwen3::EpsPlace;
using ts::ref::qwen3::LayerCache;
using ts::ref::qwen3::LayerOrder;
using ts::ref::qwen3::Model;
using ts::ref::qwen3::Precision;
using ts::ref::qwen3::QkNorm;
using ts::ref::qwen3::RopeLayout;
using ts::ref::qwen3::Run;
using ts::ref::qwen3::ScoreScale;
using StFile = ts::weights::SafetensorsFile;
using QMat = ts::ref::qwen3::Mat;

// ---- synthetic model ------------------------------------------------------------------------------

struct Rng {
  uint32_t s = 12345;
  float next() {  // in [-1, 1)
    s = s * 1664525u + 1013904223u;
    return static_cast<float>(s >> 8) / 8388608.0f - 1.0f;
  }
};

struct Tensor {
  std::vector<int64_t> shape;
  std::vector<uint16_t> v;
  double at(int64_t i) const { return bf16_to_float(v[static_cast<size_t>(i)]); }
  double at(int64_t i, int64_t j) const { return at(i * shape[1] + j); }
};
using Tensors = std::map<std::string, Tensor>;

Tensor random_tensor(Rng& r, std::vector<int64_t> shape, float scale, float offset = 0.0f) {
  Tensor t;
  t.shape = std::move(shape);
  int64_t n = 1;
  for (int64_t x : t.shape) n *= x;
  for (int64_t i = 0; i < n; ++i) t.v.push_back(float_to_bf16(offset + scale * r.next()));
  return t;
}

Tensors make_tensors(const Config& c) {
  Rng r;
  Tensors t;
  const float s = 0.3f;
  t["model.embed_tokens.weight"] = random_tensor(r, {c.vocab, c.hidden}, 0.5f);
  t["model.norm.weight"] = random_tensor(r, {c.hidden}, 0.4f, 1.0f);
  if (!c.tied_head) t["lm_head.weight"] = random_tensor(r, {c.vocab, c.hidden}, 0.5f);
  for (int64_t l = 0; l < c.layers; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    t[p + "input_layernorm.weight"] = random_tensor(r, {c.hidden}, 0.4f, 1.0f);
    t[p + "post_attention_layernorm.weight"] = random_tensor(r, {c.hidden}, 0.4f, 1.0f);
    t[p + "self_attn.q_norm.weight"] = random_tensor(r, {c.head_dim}, 0.6f, 1.2f);
    t[p + "self_attn.k_norm.weight"] = random_tensor(r, {c.head_dim}, 0.6f, 1.2f);
    t[p + "self_attn.q_proj.weight"] = random_tensor(r, {c.q_dim(), c.hidden}, s);
    t[p + "self_attn.k_proj.weight"] = random_tensor(r, {c.kv_dim(), c.hidden}, s);
    t[p + "self_attn.v_proj.weight"] = random_tensor(r, {c.kv_dim(), c.hidden}, s);
    t[p + "self_attn.o_proj.weight"] = random_tensor(r, {c.hidden, c.q_dim()}, s);
    t[p + "mlp.gate_proj.weight"] = random_tensor(r, {c.ffn, c.hidden}, s);
    t[p + "mlp.up_proj.weight"] = random_tensor(r, {c.ffn, c.hidden}, s);
    t[p + "mlp.down_proj.weight"] = random_tensor(r, {c.hidden, c.ffn}, s);
  }
  return t;
}

std::string write_safetensors(const Tensors& t) {
  static int serial = 0;
  const std::string path =
      "/tmp/twostroke_qwen3_test_" + std::to_string(getpid()) + "_" + std::to_string(serial++) + ".safetensors";
  std::string hdr = "{";
  size_t off = 0;
  for (const auto& kv : t) {
    if (off) hdr += ",";
    hdr += "\"" + kv.first + "\":{\"dtype\":\"BF16\",\"shape\":[";
    for (size_t i = 0; i < kv.second.shape.size(); ++i)
      hdr += (i ? "," : "") + std::to_string(kv.second.shape[i]);
    hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + kv.second.v.size() * 2) + "]}";
    off += kv.second.v.size() * 2;
  }
  hdr += "}";
  while (hdr.size() % 8) hdr += ' ';
  std::ofstream f(path, std::ios::binary);
  const uint64_t n = hdr.size();
  f.write(reinterpret_cast<const char*>(&n), 8);
  f << hdr;
  for (const auto& kv : t) f.write(reinterpret_cast<const char*>(kv.second.v.data()), kv.second.v.size() * 2);
  return path;
}

struct Synthetic {
  Config cfg;
  Tensors tensors;
  std::unique_ptr<StFile> file = std::make_unique<StFile>();
  Model model;
  std::string path;
  Synthetic() = default;
  explicit Synthetic(const Config& c) : cfg(c), tensors(make_tensors(c)) {
    path = write_safetensors(tensors);
    REQUIRE_OK(file->open(path));
    REQUIRE_OK(model.bind(cfg, {file.get()}));
  }
  ~Synthetic() { std::remove(path.c_str()); }
};

Config small_config() {  // H * d != D, H / G = 3
  Config c;
  c.hidden = 32;
  c.layers = 2;
  c.heads = 6;
  c.kv_heads = 2;
  c.head_dim = 16;
  c.ffn = 48;
  c.vocab = 41;
  c.rms_eps = 1e-6;
  c.rope_theta = 1000000;
  return c;
}

const std::vector<int64_t> kIds = {3, 17, 40, 0, 3, 29, 8, 8, 11};

// The equations of the model description in FP64, one index at a time, sharing no code with the reference.
std::vector<std::vector<double>> naive_logits(const Config& c, const Tensors& t, const std::vector<int64_t>& ids) {
  const size_t T = ids.size();
  using Vec = std::vector<double>;
  auto rmsnorm = [&](const Vec& x, const Tensor& g) {
    double s = 0;
    for (double a : x) s += a * a;
    const double r = std::sqrt(s / static_cast<double>(x.size()) + c.rms_eps);
    Vec y(x.size());
    for (size_t i = 0; i < x.size(); ++i) y[i] = g.at(static_cast<int64_t>(i)) * x[i] / r;
    return y;
  };
  auto mv = [&](const Tensor& w, const Vec& x) {
    Vec y(static_cast<size_t>(w.shape[0]), 0.0);
    for (int64_t i = 0; i < w.shape[0]; ++i)
      for (int64_t j = 0; j < w.shape[1]; ++j) y[static_cast<size_t>(i)] += w.at(i, j) * x[static_cast<size_t>(j)];
    return y;
  };
  auto rope = [&](Vec x, size_t p) {
    const size_t half = x.size() / 2;
    for (size_t i = 0; i < half; ++i) {
      const double a = static_cast<double>(p) * std::pow(c.rope_theta, -2.0 * static_cast<double>(i) / x.size());
      const double u = x[i], w = x[i + half];
      x[i] = u * std::cos(a) - w * std::sin(a);
      x[i + half] = u * std::sin(a) + w * std::cos(a);
    }
    return x;
  };
  const size_t d = static_cast<size_t>(c.head_dim);
  auto slice = [&](const Vec& x, int64_t h) {
    return Vec(x.begin() + static_cast<long>(h * c.head_dim), x.begin() + static_cast<long>((h + 1) * c.head_dim));
  };
  std::vector<Vec> x(T);
  for (size_t p = 0; p < T; ++p)
    for (int64_t i = 0; i < c.hidden; ++i) x[p].push_back(t.at("model.embed_tokens.weight").at(ids[p], i));
  for (int64_t l = 0; l < c.layers; ++l) {
    const std::string n = "model.layers." + std::to_string(l) + ".";
    std::vector<Vec> q(T), k(T), v(T), a(T);
    for (size_t p = 0; p < T; ++p) {
      const Vec h = rmsnorm(x[p], t.at(n + "input_layernorm.weight"));
      q[p] = mv(t.at(n + "self_attn.q_proj.weight"), h);
      k[p] = mv(t.at(n + "self_attn.k_proj.weight"), h);
      v[p] = mv(t.at(n + "self_attn.v_proj.weight"), h);
    }
    for (size_t p = 0; p < T; ++p) {
      Vec cat;
      for (int64_t c0 = 0; c0 < c.heads; ++c0) {
        const int64_t g = c0 * c.kv_heads / c.heads;
        const Vec qh = rope(rmsnorm(slice(q[p], c0), t.at(n + "self_attn.q_norm.weight")), p);
        Vec e(p + 1);
        double z = 0;
        for (size_t pp = 0; pp <= p; ++pp) {
          const Vec kh = rope(rmsnorm(slice(k[pp], g), t.at(n + "self_attn.k_norm.weight")), pp);
          double s = 0;
          for (size_t j = 0; j < d; ++j) s += qh[j] * kh[j];
          e[pp] = std::exp(s / std::sqrt(static_cast<double>(d)));
          z += e[pp];
        }
        Vec o(d, 0.0);
        for (size_t pp = 0; pp <= p; ++pp) {
          const Vec vh = slice(v[pp], g);
          for (size_t j = 0; j < d; ++j) o[j] += e[pp] / z * vh[j];
        }
        cat.insert(cat.end(), o.begin(), o.end());
      }
      a[p] = mv(t.at(n + "self_attn.o_proj.weight"), cat);
    }
    for (size_t p = 0; p < T; ++p) {
      for (size_t i = 0; i < a[p].size(); ++i) a[p][i] += x[p][i];
      const Vec h = rmsnorm(a[p], t.at(n + "post_attention_layernorm.weight"));
      Vec g = mv(t.at(n + "mlp.gate_proj.weight"), h);
      const Vec u = mv(t.at(n + "mlp.up_proj.weight"), h);
      for (size_t i = 0; i < g.size(); ++i) g[i] = g[i] / (1.0 + std::exp(-g[i])) * u[i];
      const Vec m = mv(t.at(n + "mlp.down_proj.weight"), g);
      for (size_t i = 0; i < m.size(); ++i) x[p][i] = a[p][i] + m[i];
    }
  }
  std::vector<Vec> out(T);
  for (size_t p = 0; p < T; ++p)
    out[p] = mv(t.at(c.tied_head ? "model.embed_tokens.weight" : "lm_head.weight"),
                rmsnorm(x[p], t.at("model.norm.weight")));
  return out;
}

double max_abs_diff(const QMat& a, const QMat& b) {
  double m = 0;
  for (size_t i = 0; i < a.v.size(); ++i) m = std::max(m, std::fabs(static_cast<double>(a.v[i]) - b.v[i]));
  return m;
}

QMat all_logits(const Model& m, const std::vector<int64_t>& ids) {
  Cache cache;
  const QMat z = m.forward(cache, ids);
  return m.head(z, 0, z.rows);
}

const char kGoodConfig[] =
    R"({"model_type":"qwen3","hidden_act":"silu","attention_bias":false,"use_sliding_window":false,)"
    R"("sliding_window":null,"rope_scaling":null,"hidden_size":32,"num_hidden_layers":2,"num_attention_heads":6,)"
    R"("num_key_value_heads":2,"head_dim":16,"intermediate_size":48,"vocab_size":41,"rms_norm_eps":1e-06,)"
    R"("rope_theta":1000000,"tie_word_embeddings":false})";

}  // namespace

TEST(qwen3_config_parse) {
  auto c = qwen3::parse_config(kGoodConfig);
  REQUIRE_OK(c);
  CHECK_EQ(c->hidden, 32);
  CHECK_EQ(c->q_dim(), 96);
  CHECK_EQ(c->kv_dim(), 32);
  CHECK_EQ(c->rope_theta, 1e6);
  CHECK(!c->tied_head);
  const std::pair<const char*, const char*> bad[] = {
      {"\"qwen3\"", "\"other\""},
      {"\"silu\"", "\"gelu\""},
      {"\"attention_bias\":false", "\"attention_bias\":true"},
      {"\"use_sliding_window\":false", "\"use_sliding_window\":true"},
      {"\"sliding_window\":null", "\"sliding_window\":4096"},
      {"\"rope_scaling\":null", "\"rope_scaling\":{\"factor\":4}"},
      {"\"num_key_value_heads\":2", "\"num_key_value_heads\":4"},
      {"\"head_dim\":16", "\"head_dim\":24"},
      {"\"head_dim\":16,", ""},
      {"\"rms_norm_eps\":1e-06", "\"rms_norm_eps\":0"},
  };
  for (const auto& b : bad) {
    std::string s = kGoodConfig;
    s.replace(s.find(b.first), std::strlen(b.first), b.second);
    CHECK(!qwen3::parse_config(s).is_ok());
  }
}

TEST(qwen3_rms_norm_eps_places) {
  const float x[4] = {3e-3f, -1e-3f, 2e-3f, 0.0f};  // mean square 3.5e-6
  const uint16_t g[4] = {float_to_bf16(2.0f), float_to_bf16(1.0f), float_to_bf16(1.0f), float_to_bf16(1.0f)};
  float y[4];
  qwen3::rms_norm(x, g, 4, 1e-6, EpsPlace::kInside, y);
  CHECK_NEAR(y[0], 2 * 3e-3 / std::sqrt(4.5e-6), 1e-5);
  qwen3::rms_norm(x, g, 4, 1e-3, EpsPlace::kOutside, y);
  CHECK_NEAR(y[1], -1e-3 / (std::sqrt(3.5e-6) + 1e-3), 1e-5);
  qwen3::rms_norm(x, nullptr, 4, 1.0, EpsPlace::kMax, y);
  CHECK_NEAR(y[0], 3e-3, 1e-8);
}

TEST(qwen3_matches_naive_double) {
  for (int variant = 0; variant < 3; ++variant) {
    Config c = small_config();
    if (variant == 1) c.tied_head = true;
    if (variant == 2) {  // square q and o, as in the 8B
      c.heads = 2;
      c.kv_heads = 1;
    }
    Synthetic s(c);
    const auto ref = naive_logits(c, s.tensors, kIds);
    const QMat z = all_logits(s.model, kIds);
    double worst = 0;
    for (int64_t p = 0; p < z.rows; ++p)
      for (int64_t i = 0; i < z.cols; ++i)
        worst = std::max(worst, std::fabs(z.row(p)[i] - ref[static_cast<size_t>(p)][static_cast<size_t>(i)]));
    CHECK_LT(worst, 2e-5);
  }
}

TEST(qwen3_steps_and_chunks_equal_one_shot) {
  Synthetic s(small_config());
  const QMat whole = all_logits(s.model, kIds);
  for (size_t chunk : {size_t{1}, size_t{2}, size_t{4}}) {
    Cache cache;
    for (size_t p = 0; p < kIds.size(); p += chunk) {
      const std::vector<int64_t> part(kIds.begin() + static_cast<long>(p),
                                      kIds.begin() + static_cast<long>(std::min(p + chunk, kIds.size())));
      const QMat z = s.model.forward(cache, part);
      const QMat lo = s.model.head(z, 0, z.rows);
      CHECK_EQ(std::memcmp(lo.data(), whole.row(static_cast<int64_t>(p)), lo.v.size() * sizeof(float)), 0);
    }
    CHECK_EQ(cache.n, static_cast<int64_t>(kIds.size()));
  }
}

TEST(qwen3_causal) {
  Synthetic s(small_config());
  const QMat a = all_logits(s.model, kIds);
  std::vector<int64_t> ids = kIds;
  ids.back() = 5;
  const QMat b = all_logits(s.model, ids);
  const size_t before = (kIds.size() - 1) * 41;
  CHECK_EQ(std::memcmp(a.data(), b.data(), before * sizeof(float)), 0);
  CHECK(std::memcmp(a.data() + before, b.data() + before, 41 * sizeof(float)) != 0);
}

TEST(qwen3_taps) {
  Synthetic s(small_config());
  std::map<std::string, QMat> seen;
  Cache cache;
  const QMat z = s.model.forward(cache, kIds, [&](int l, const char* n, const QMat& m) {
    seen[std::to_string(l) + "." + n] = m;
  });
  CHECK_EQ(seen.size(), 2u + 2u * 4u);
  CHECK_EQ(max_abs_diff(seen.at("-1.final_norm"), z), 0.0);
  const QMat& e = seen.at("-1.embed");
  const QMat& a = seen.at("0.attn_out");
  const QMat& y = seen.at("0.after_attn_add");
  for (size_t i = 0; i < y.v.size(); ++i) CHECK_EQ(y.v[i], e.v[i] + a.v[i]);
  LayerCache lc;
  CHECK_EQ(max_abs_diff(s.model.attn_branch(0, lc, 0, e), a), 0.0);
  CHECK_EQ(max_abs_diff(s.model.mlp_branch(0, y), seen.at("0.mlp_out")), 0.0);
}

// Every switch changes the result, except the position start, which by theory cannot.
TEST(qwen3_conventions_take_effect) {
  Synthetic s(small_config());
  const QMat base = all_logits(s.model, kIds);
  const std::pair<const char*, std::function<void(Conventions&)>> sw[] = {
      {"transpose_q", [](Conventions& c) { c.transpose_q = true; }},
      {"transpose_k", [](Conventions& c) { c.transpose_k = true; }},
      {"transpose_v", [](Conventions& c) { c.transpose_v = true; }},
      {"transpose_o", [](Conventions& c) { c.transpose_o = true; }},
      {"transpose_mlp", [](Conventions& c) { c.transpose_mlp = true; }},
      {"position_step", [](Conventions& c) { c.position_step = 2; }},
      {"embed_scale", [](Conventions& c) { c.embed_scale = 2; }},
      {"residual_scale", [](Conventions& c) { c.residual_scale = 0.5f; }},
      {"logit_scale", [](Conventions& c) { c.logit_scale = 0.5f; }},
      {"logit_cap", [](Conventions& c) { c.logit_cap = 1; }},
      {"parallel", [](Conventions& c) { c.order = LayerOrder::kParallel; }},
      {"branch_norm", [](Conventions& c) { c.order = LayerOrder::kBranchNorm; }},
      {"eps", [](Conventions& c) { c.eps = 0.1; }},
      {"eps_outside", [](Conventions& c) { c.eps = 0.1, c.eps_place = EpsPlace::kOutside; }},
      {"eps_max", [](Conventions& c) { c.eps = 1, c.eps_place = EpsPlace::kMax; }},
      {"interleaved_heads", [](Conventions& c) { c.interleaved_heads = true; }},
      {"qk_none", [](Conventions& c) { c.qk_norm = QkNorm::kNone; }},
      {"qk_layer", [](Conventions& c) { c.qk_norm = QkNorm::kLayerNorm; }},
      {"qk_l2", [](Conventions& c) { c.qk_norm = QkNorm::kL2; }},
      {"qk_eps", [](Conventions& c) { c.qk_eps = 0.1; }},
      {"qk_eps_outside", [](Conventions& c) { c.qk_eps = 0.1, c.qk_eps_place = EpsPlace::kOutside; }},
      {"norm_after_rope", [](Conventions& c) { c.norm_after_rope = true; }},
      {"rope_adjacent", [](Conventions& c) { c.rope_layout = RopeLayout::kAdjacent; }},
      {"rope_negative", [](Conventions& c) { c.rope_negative = true; }},
      {"rope_reversed", [](Conventions& c) { c.rope_reversed = true; }},
      {"rope_theta", [](Conventions& c) { c.rope_theta = 10000; }},
      {"group_modulo", [](Conventions& c) { c.group_modulo = true; }},
      {"score_one", [](Conventions& c) { c.score_scale = ScoreScale::kOne; }},
      {"score_inv", [](Conventions& c) { c.score_scale = ScoreScale::kInvHeadDim; }},
      {"score_hidden", [](Conventions& c) { c.score_scale = ScoreScale::kInvSqrtHiddenPerHead; }},
      {"silu_on_up", [](Conventions& c) { c.silu_on_up = true; }},
  };
  for (const auto& w : sw) {
    s.model.conv = Conventions();
    w.second(s.model.conv);
    const double m = max_abs_diff(all_logits(s.model, kIds), base);
    if (!(m > 1e-4)) std::printf("  %s: only %g\n", w.first, m);
    CHECK_GT(m, 1e-4);
  }
  s.model.conv = Conventions();
  s.model.conv.position_start = 1000;
  CHECK_LT(max_abs_diff(all_logits(s.model, kIds), base), 2e-5);
}

namespace {

bool same_bits(const QMat& a, const QMat& b) {
  return a.rows == b.rows && a.cols == b.cols && std::memcmp(a.data(), b.data(), a.v.size() * sizeof(float)) == 0;
}

// Every tap of a run, in order.
struct Seen {
  std::vector<std::string> names;
  std::vector<QMat> states;
  ts::ref::qwen3::Tap tap() {
    return [this](int l, const char* n, const QMat& m) {
      names.push_back(std::to_string(l) + n);
      states.push_back(m);
    };
  }
};

}  // namespace

// Layer streaming gives the bits of the full mode: taps, final states, logits, chunked and one shot, settled and
// other conventions, a stored and a tied head, tensors spread over two files.
TEST(qwen3_stream_equals_full) {
  for (int variant = 0; variant < 3; ++variant) {
    Config c = small_config();
    c.tied_head = variant > 0;
    Tensors t = make_tensors(c);
    if (variant == 2) t["lm_head.weight"] = t["model.embed_tokens.weight"];
    Tensors part[2];
    int k = 0;
    for (const auto& kv : t) part[k++ % 2].insert(kv);
    const std::string paths[2] = {write_safetensors(part[0]), write_safetensors(part[1])};
    auto f0 = std::make_unique<StFile>(), f1 = std::make_unique<StFile>();
    REQUIRE_OK(f0->open(paths[0]));
    REQUIRE_OK(f1->open(paths[1]));
    Model full, stream;
    REQUIRE_OK(full.bind(c, {f0.get(), f1.get()}));
    REQUIRE_OK(stream.bind_stream(c, {f0.get(), f1.get()}));
    CHECK(stream.streaming() && !full.streaming());

    std::vector<Run> runs(4);
    runs[0].ids = kIds;
    runs[1].ids = kIds;
    runs[1].chunks = {4, 1, 1, 3};
    runs[2].ids = {5, 6, 7};
    runs[2].conv.rope_layout = RopeLayout::kAdjacent;
    runs[2].conv.eps = 1e-3;
    runs[2].conv.embed_scale = 2;
    runs[3].ids = {1};
    runs[3].conv.transpose_o = true;
    runs[3].conv.group_modulo = true;
    std::vector<Seen> a(runs.size()), b(runs.size());
    for (size_t i = 0; i < runs.size(); ++i) runs[i].tap = a[i].tap();
    auto zf = full.run_all(runs);
    REQUIRE_OK(zf);
    for (size_t i = 0; i < runs.size(); ++i) runs[i].tap = b[i].tap();
    auto zs = stream.run_all(runs);
    REQUIRE_OK(zs);
    REQUIRE_OK(stream.load_head());
    for (size_t i = 0; i < runs.size(); ++i) {
      // forward() with the same calls
      full.conv = runs[i].conv;
      stream.conv = runs[i].conv;
      Cache cache;
      QMat z(0, c.hidden);
      std::vector<int64_t> chunks = runs[i].chunks;
      if (chunks.empty()) chunks = {static_cast<int64_t>(runs[i].ids.size())};
      auto at = runs[i].ids.begin();
      for (int64_t n : chunks) {
        const QMat y = full.forward(cache, std::vector<int64_t>(at, at + n));
        at += n;
        z.v.insert(z.v.end(), y.v.begin(), y.v.end());
        z.rows += n;
      }
      CHECK(same_bits((*zf)[i], z));
      CHECK(same_bits((*zs)[i], z));
      CHECK(same_bits(full.head(z, 0, z.rows), stream.head((*zs)[i], 0, z.rows)));
      CHECK(a[i].names == b[i].names);
      REQUIRE(a[i].states.size() == b[i].states.size());
      CHECK(!a[i].states.empty());
      for (size_t j = 0; j < a[i].states.size(); ++j) CHECK(same_bits(a[i].states[j], b[i].states[j]));
    }
    // One layer by hand, with the files closed and loaded twice in a row.
    stream.conv = full.conv = Conventions();
    f0.reset();
    f1.reset();
    stream.drop_head();
    REQUIRE_OK(stream.load_layer(1));
    REQUIRE_OK(stream.load_layer(1));
    LayerCache lc;
    const QMat y = stream.run_layer(1, lc, 0, stream.embed(kIds));
    CHECK_EQ(y.rows, static_cast<int64_t>(kIds.size()));
    stream.drop_layer(1);

    Run bad;
    bad.ids = kIds;
    bad.chunks = {4};
    CHECK(!stream.run_all({bad}).is_ok());
    bad.chunks.clear();
    bad.ids = {c.vocab};
    CHECK(!stream.run_all({bad}).is_ok());
    // A file that shrank after it was opened: an error, not a crash.
    REQUIRE(truncate(paths[0].c_str(), 2000) == 0);
    REQUIRE(truncate(paths[1].c_str(), 2000) == 0);
    CHECK(!stream.load_layer(1).is_ok());
    CHECK(!stream.load_head().is_ok());
    std::remove(paths[0].c_str());
    std::remove(paths[1].c_str());
  }
}

TEST(qwen3_bind_refuses) {
  const Config c = small_config();
  auto attempt = [&](const Config& cfg, const Tensors& t) {
    const std::string p = write_safetensors(t);
    StFile f;
    Model m, s;
    REQUIRE_OK(f.open(p));
    const bool ok = m.bind(cfg, {&f}).is_ok();
    CHECK_EQ(s.bind_stream(cfg, {&f}).is_ok(), ok);
    std::remove(p.c_str());
    return ok;
  };
  const Tensors good = make_tensors(c);
  CHECK(attempt(c, good));
  Tensors t = good;
  t.erase("model.layers.1.self_attn.q_norm.weight");
  CHECK(!attempt(c, t));
  t = good;
  t["model.layers.0.self_attn.q_proj.bias"] = t["model.norm.weight"];
  CHECK(!attempt(c, t));
  t = good;
  std::swap(t["model.layers.0.self_attn.o_proj.weight"].shape[0], t["model.layers.0.self_attn.o_proj.weight"].shape[1]);
  CHECK(!attempt(c, t));
  Config tied = c;
  tied.tied_head = true;
  CHECK(!attempt(tied, good));  // a stored head that differs from the embedding
  t = good;
  t["lm_head.weight"] = t["model.embed_tokens.weight"];
  CHECK(attempt(tied, t));
  t.erase("lm_head.weight");
  CHECK(attempt(tied, t));
  CHECK(!attempt(c, t));
}

// ---- golden data ----------------------------------------------------------------------------------

namespace {

std::string env(const char* name) {
  const char* e = std::getenv(name);
  return e ? e : "";
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

NpyArray load(const std::string& path) {
  auto r = npy_load(path);
  REQUIRE_OK(r);
  return std::move(r).value();
}

QMat as_mat(const NpyArray& a) {
  QMat m(a.shape.at(0), a.shape.at(1));
  m.v = a.f;
  return m;
}

QMat load_mat(const std::string& path) { return as_mat(load(path)); }

// Row k of the [layers + 1, positions, D] hidden array.
QMat load_hidden(const std::string& path, int64_t k) {
  auto r = npy_load_rows(path, k, 1);
  REQUIRE_OK(r);
  QMat m(r->shape.at(1), r->shape.at(2));
  m.v = r->f;
  return m;
}

struct Err {
  double abs = 0, rel = 0;  // max |a - b|, ||a - b|| / ||a||
};
Err err(const QMat& ref, const QMat& ours) {
  REQUIRE(ref.v.size() == ours.v.size());
  const TensorStats s = compare_tensor(ref.data(), ours.data(), static_cast<int64_t>(ref.v.size()));
  return {s.max_abs, s.rel_rms};
}
QMat first_row(const QMat& m) {
  QMat r(1, m.cols);
  std::copy(m.row(0), m.row(0) + m.cols, r.data());
  return r;
}

// What a correct FP32 implementation reaches.
struct Tol {
  double probe0 = 2e-6;        // layer 0 attention and MLP outputs, from golden input, rel rms
  double layer = 5e-6;         // every layer (and the last layer's branches), from golden input, rel rms
  double hidden = 5e-6;        // every state of a free run, p7 and p47, rel rms
  double logit_short = 2e-4;   // p7, p47: max |d logit|
  double logit_medium = 5e-4;  // the other prompts below 128 tokens
  double logit_long = 2e-3;    // up to 1,000 tokens; also log-probabilities of the top 20
  double swap = 2e-3;          // two neighbours of the top 20 may swap below this golden gap
  double kl = 1e-8;            // per position
  double margin = 2e-4;        // greedy: |d (top 1 - top 2)|
};
Tol tolerances(const Config& c, Precision angles = Precision::kF64) {
  // Measured at 28 layers; at 36 the layer bound is 5.6e-7. Observed at 28, in order: 6.5e-7, 1.2e-6, 2.1e-6, 4.0e-5, 1.0e-4, 4.1e-4,
  // 7.6e-6, 3.0e-10, 3.8e-5.
  Tol t;
  // At 36 layers and 1,000 tokens the run with exact (64-bit) angles is 3.3e-3 from the golden logits, which come from 32-bit angles. The same
  // run with 32-bit angles is within 1.2e-3, and the per-position KL (5e-11) and the top 1 (every position) are the same as before.
  if (c.layers == 36 && angles == Precision::kF64) t.logit_long = 5e-3;
  return t;
}

struct Golden {
  std::string dir;
  std::vector<std::unique_ptr<StFile>> files;
  Model model;
  Golden() {
    const std::string md = env("TWOSTROKE_QWEN3_MODEL_DIR");
    dir = env("TWOSTROKE_QWEN3_GOLDEN_DIR");
    if (md.empty() || dir.empty()) SKIP("TWOSTROKE_QWEN3_MODEL_DIR / TWOSTROKE_QWEN3_GOLDEN_DIR not set");
    dir += "/";
    std::ifstream f(md + "/config.json");
    std::stringstream ss;
    ss << f.rdbuf();
    auto cfg = qwen3::parse_config(ss.str());
    REQUIRE_OK(cfg);
    std::vector<const StFile*> bound;
    for (const auto& e : std::filesystem::directory_iterator(md)) {
      if (e.path().extension() != ".safetensors") continue;
      files.push_back(std::make_unique<StFile>());
      REQUIRE_OK(files.back()->open(e.path().string()));
      bound.push_back(files.back().get());
    }
    if (env("TWOSTROKE_QWEN3_STREAM") == "1") {
      REQUIRE_OK(model.bind_stream(*cfg, bound));
      files.clear();
    } else {
      REQUIRE_OK(model.bind(*cfg, bound));
    }
  }
  ~Golden() {
    struct rusage u;
    if (getrusage(RUSAGE_SELF, &u) == 0)
      std::printf("  %s mode, %.1f s, peak resident memory so far %.0f MiB\n", model.streaming() ? "streaming" : "full",
                  std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), u.ru_maxrss / 1024.0);
  }
  std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
  std::vector<QMat> run(const std::vector<Run>& runs) {
    auto r = model.run_all(runs);
    REQUIRE_OK(r);
    return std::move(r).value();
  }
  std::vector<int64_t> ids(const std::string& prompt) const { return load(dir + prompt + ".ids.npy").i; }
};

struct Row {
  Err attn0_first, attn0, mlp0, attn27, mlp27;        // layer 0 and the last layer, p47, teacher-forced
  Err hid7, hid47;                                    // free run, worst layer
  Err fin47;
  LogitStats log7, log47;
};

// One row per convention set; the weights are read once.
std::vector<Row> measure(Golden& g, const std::vector<Conventions>& convs) {
  std::vector<Row> rows(convs.size());
  const int last = static_cast<int>(g.model.config().layers) - 1;
  for (int l : {0, last}) {
    char b[64];
    std::snprintf(b, sizeof(b), "probe.p47.layer%02d.", l);
    const std::string p = g.dir + b;
    const QMat in = load_hidden(g.dir + "p47.hidden.npy", l), want = load_mat(p + "attn_out.npy"),
               a = load_mat(p + "after_attn_add.npy"), want_mlp = load_mat(p + "mlp_out.npy");
    REQUIRE_OK(g.model.load_layer(l));
    for (size_t i = 0; i < convs.size(); ++i) {
      g.model.conv = convs[i];
      std::map<std::string, QMat> seen;
      LayerCache lc;
      g.model.run_layer(l, lc, 0, in, [&](int, const char* n, const QMat& m) { seen[n] = m; });
      Row& r = rows[i];
      (l == 0 ? r.attn0 : r.attn27) = err(want, seen.at("attn_out"));
      if (l == 0) r.attn0_first = err(first_row(want), first_row(seen.at("attn_out")));
      const QMat m = convs[i].order == LayerOrder::kSequential ? g.model.mlp_branch(l, a) : seen.at("mlp_out");
      (l == 0 ? r.mlp0 : r.mlp27) = err(want_mlp, m);
    }
    g.model.drop_layer(l);
  }
  struct Want {
    int k = -1;
    QMat m;
  };
  std::map<std::string, Want> hidden;  // the golden state of the layer being run, per prompt
  std::vector<Run> runs;
  const std::string names[2] = {"p7", "p47"};
  for (const Conventions& c : convs)
    for (const std::string& name : names) {
      Row& r = rows[runs.size() / 2];
      Err& worst = name == "p7" ? r.hid7 : r.hid47;
      Run run;
      run.conv = c;
      run.ids = g.ids(name);
      run.tap = [&, name](int l, const char* n, const QMat& m) {
        const std::string nm = n;
        if (nm != "embed" && nm != "after_mlp_add") return;
        Want& w = hidden[name];
        if (w.k != l + 1) w.m = load_hidden(g.dir + name + ".hidden.npy", w.k = l + 1);
        const Err e = err(w.m, m);
        worst.abs = std::max(worst.abs, e.abs);
        worst.rel = std::max(worst.rel, e.rel);
      };
      runs.push_back(std::move(run));
    }
  const std::vector<QMat> z = g.run(runs);
  const QMat fin = load_mat(g.dir + "p47.final_norm.npy");
  REQUIRE_OK(g.model.load_head());
  for (int k = 0; k < 2; ++k) {
    const QMat want = load_mat(g.dir + names[k] + ".logits.npy");
    for (size_t i = 0; i < convs.size(); ++i) {
      const QMat& zi = z[2 * i + static_cast<size_t>(k)];
      g.model.conv = convs[i];
      (k == 0 ? rows[i].log7 : rows[i].log47) =
          compare_logits(want.data(), g.model.head(zi, 0, zi.rows).data(), zi.rows, want.cols);
      if (k == 1) rows[i].fin47 = err(fin, zi);
    }
  }
  g.model.drop_head();
  g.model.conv = Conventions();
  return rows;
}

// kWrong: at least 100 times worse somewhere; kSmall: a small effect, at least 5 times worse; kSame: no effect.
enum class Expect { kWrong, kSmall, kSame };
struct Candidate {
  const char* item;
  const char* name;
  Expect expect;
  std::function<void(Conventions&)> set;
};

std::vector<Candidate> candidates(const Config& cfg) {
  const float sqrt_d = std::sqrt(static_cast<float>(cfg.hidden));
  const float depth = 1.0f / std::sqrt(2.0f * static_cast<float>(cfg.layers));
  const auto wrong = Expect::kWrong;
  using C = Conventions;
  return {
      {"A1", "k_proj (square) transposed", wrong, [](C& c) { c.transpose_k = true; }},
      {"A1", "v_proj (square) transposed", wrong, [](C& c) { c.transpose_v = true; }},
      {"A1/C2", "q_proj data column-major", wrong, [](C& c) { c.transpose_q = true; }},
      {"A1/C2", "o_proj data column-major", wrong, [](C& c) { c.transpose_o = true; }},
      {"C2", "mlp data column-major", wrong, [](C& c) { c.transpose_mlp = true; }},
      {"A2", "positions start at 1", Expect::kSame, [](C& c) { c.position_start = 1; }},
      {"A2", "position step 2", wrong, [](C& c) { c.position_step = 2; }},
      {"A3", "embedding x sqrt(D)", wrong, [=](C& c) { c.embed_scale = sqrt_d; }},
      {"A3", "residual x 1/sqrt(2 N_L)", wrong, [=](C& c) { c.residual_scale = depth; }},
      {"A3", "logits x 1/sqrt(D)", wrong, [=](C& c) { c.logit_scale = 1.0f / sqrt_d; }},
      {"A3", "logits soft cap 30", wrong, [](C& c) { c.logit_cap = 30.0f; }},
      {"A4", "parallel branches", wrong, [](C& c) { c.order = LayerOrder::kParallel; }},
      {"A4", "second norm on attention output", wrong, [](C& c) { c.order = LayerOrder::kBranchNorm; }},
      {"A5", "eps 0", wrong, [](C& c) { c.eps = 0; }},
      {"A5", "eps outside the root", wrong, [](C& c) { c.eps_place = EpsPlace::kOutside; }},
      {"A5", "max(r, eps)", wrong, [](C& c) { c.eps_place = EpsPlace::kMax; }},
      {"A5", "eps 1e-5", wrong, [](C& c) { c.eps = 1e-5; }},
      {"A5", "eps 1e-8", wrong, [](C& c) { c.eps = 1e-8; }},
      {"A6", "interleaved heads", wrong, [](C& c) { c.interleaved_heads = true; }},
      {"A7", "no q/k norm", wrong, [](C& c) { c.qk_norm = QkNorm::kNone; }},
      {"A7", "centered norm", wrong, [](C& c) { c.qk_norm = QkNorm::kLayerNorm; }},
      {"A7", "L2 norm", wrong, [](C& c) { c.qk_norm = QkNorm::kL2; }},
      {"A7", "q/k eps 0", Expect::kSmall, [](C& c) { c.qk_eps = 0; }},
      {"A7", "q/k eps 1e-5", Expect::kSmall, [](C& c) { c.qk_eps = 1e-5; }},
      {"A7", "q/k eps 1e-3", Expect::kSmall, [](C& c) { c.qk_eps = 1e-3; }},
      {"A7", "q/k eps outside the root", Expect::kSmall, [](C& c) { c.qk_eps_place = EpsPlace::kOutside; }},
      {"A8", "norm after rotation", wrong, [](C& c) { c.norm_after_rope = true; }},
      {"A9", "R1 adjacent pairs", wrong, [](C& c) { c.rope_layout = RopeLayout::kAdjacent; }},
      {"A9", "R1, opposite sign", wrong, [](C& c) { c.rope_layout = RopeLayout::kAdjacent, c.rope_negative = true; }},
      {"A9", "R2, opposite sign", wrong, [](C& c) { c.rope_negative = true; }},
      {"A9", "R2, pair order reversed", wrong, [](C& c) { c.rope_reversed = true; }},
      {"A9", "R1, pair order reversed", wrong, [](C& c) { c.rope_layout = RopeLayout::kAdjacent, c.rope_reversed = true; }},
      {"A9", "R2, base 10000", wrong, [](C& c) { c.rope_theta = 10000; }},
      {"A8+A9", "R1 and norm after rotation", wrong, [](C& c) { c.rope_layout = RopeLayout::kAdjacent, c.norm_after_rope = true; }},
      {"A10", "g = c mod G", wrong, [](C& c) { c.group_modulo = true; }},
      {"A11", "no score scale", wrong, [](C& c) { c.score_scale = ScoreScale::kOne; }},
      {"A11", "1/d", wrong, [](C& c) { c.score_scale = ScoreScale::kInvHeadDim; }},
      {"A11", "1/sqrt(D/H)", wrong, [](C& c) { c.score_scale = ScoreScale::kInvSqrtHiddenPerHead; }},
      {"A12", "SiLU on up", wrong, [](C& c) { c.silu_on_up = true; }},
      {"B3", "FP32 frequencies and angles", Expect::kSame, [](C& c) { c.rope_precision = Precision::kF32; }},
  };
}

}  // namespace

// Every open candidate A1 to A12 against the golden numbers.
TEST(qwen3_golden_candidates) {
  Golden g;
  std::printf("  %-6s %-32s | layer 0 forced: attn p=0 abs  attn abs (rel)  mlp abs (rel) | last layer forced: attn abs "
              "(rel)  mlp abs (rel) | free run p7: hidden abs  hidden rel  logit abs  top-1  mean KL | p47: the same, "
              "final norm abs\n",
              "item", "candidate");
  auto show = [](const char* item, const char* name, const Row& r) {
    std::printf("  %-6s %-32s | %.1e  %.1e (%.1e)  %.1e (%.1e) | %.1e (%.1e)  %.1e (%.1e) | %.1e %.1e %.1e %lld/7 %.1e "
                "| %.1e %.1e %.1e %2lld/47 %.1e  %.1e\n",
                item, name, r.attn0_first.abs, r.attn0.abs, r.attn0.rel, r.mlp0.abs, r.mlp0.rel, r.attn27.abs,
                r.attn27.rel, r.mlp27.abs, r.mlp27.rel, r.hid7.abs, r.hid7.rel, r.log7.max_abs,
                (long long)r.log7.top1_agree, r.log7.mean_kl, r.hid47.abs, r.hid47.rel, r.log47.max_abs,
                (long long)r.log47.top1_agree, r.log47.mean_kl, r.fin47.abs);
    std::fflush(stdout);
  };
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<Candidate> cands;
  std::vector<Conventions> convs(1);
  for (const Candidate& c : candidates(g.model.config())) {
    Conventions k;
    c.set(k);
    if (k.score_scale == ScoreScale::kInvSqrtHiddenPerHead && g.model.config().hidden == g.model.config().q_dim())
      continue;  // D / H = d: the same number
    cands.push_back(c);
    convs.push_back(k);
  }
  const std::vector<Row> rows = measure(g, convs);
  const Row& base = rows[0];
  show("-", "SETTLED (defaults)", base);
  const Tol tol = tolerances(g.model.config());
  CHECK_EQ(base.log7.top1_agree, 7);
  CHECK_EQ(base.log47.top1_agree, 47);
  CHECK_LT(std::max(base.attn0.rel, base.mlp0.rel), tol.probe0);
  CHECK_LT(std::max(base.attn27.rel, base.mlp27.rel), tol.layer);
  CHECK_LT(std::max(base.hid7.rel, base.hid47.rel), tol.hidden);
  CHECK_LT(std::max(base.log7.max_abs, base.log47.max_abs), tol.logit_short);
  auto within = [&](const Row& r) {
    return r.attn0.rel < tol.probe0 && r.mlp0.rel < tol.probe0 && r.attn27.rel < tol.layer && r.mlp27.rel < tol.layer &&
           r.hid7.rel < tol.hidden && r.hid47.rel < tol.hidden && r.log7.max_abs < tol.logit_short &&
           r.log47.max_abs < tol.logit_short;
  };
  // The largest factor by which any figure of the row is worse than the base's.
  auto worse = [&](const Row& r) {
    auto f = [](double a, double b) { return a / std::max(b, 1e-12); };
    double m = std::max({f(r.attn0.rel, base.attn0.rel), f(r.mlp0.rel, base.mlp0.rel), f(r.attn27.rel, base.attn27.rel),
                         f(r.mlp27.rel, base.mlp27.rel), f(r.hid47.rel, base.hid47.rel),
                         f(r.log47.max_abs, base.log47.max_abs)});
    return m;
  };
  for (size_t i = 0; i < cands.size(); ++i) {
    const Candidate& c = cands[i];
    const Row& r = rows[i + 1];
    show(c.item, c.name, r);
    const double w = worse(r);
    std::printf("         worse than the settled row by up to %.1fx\n", w);
    if (c.expect == Expect::kWrong) CHECK_GT(w, 100.0);
    if (c.expect == Expect::kSmall) CHECK_GT(w, 5.0);
    if (c.expect == Expect::kSame) CHECK_LT(w, 3.0);
    CHECK_EQ(within(r), c.expect == Expect::kSame);  // the tolerances reject every wrong candidate
  }
  std::printf("  %.1f s\n", seconds_since(t0));
}

// Each layer on its own, from the golden state before it.
TEST(qwen3_golden_layers_forced) {
  Golden g;
  Err worst;
  for (int64_t l = 0; l < g.model.config().layers; ++l) {
    REQUIRE_OK(g.model.load_layer(static_cast<int>(l)));
    for (const char* name : {"p7", "p47"}) {
      LayerCache lc;
      const QMat y = g.model.run_layer(static_cast<int>(l), lc, 0, load_hidden(g.dir + name + ".hidden.npy", l));
      const QMat want = load_hidden(g.dir + name + ".hidden.npy", l + 1);
      const Err e = err(want, y);
      float mx = 0;
      for (float x : want.v) mx = std::max(mx, std::fabs(x));
      std::printf("  %2lld %-3s (max abs, rel rms): %.2e %.2e   largest value %.4g\n", (long long)l, name, e.abs, e.rel, mx);
      worst.abs = std::max(worst.abs, e.abs);
      worst.rel = std::max(worst.rel, e.rel);
    }
    g.model.drop_layer(static_cast<int>(l));
  }
  std::printf("  worst: %.2e %.2e\n", worst.abs, worst.rel);
  CHECK_LT(worst.rel, tolerances(g.model.config()).layer);
  const QMat e0 = g.model.embed(g.ids("p47"));
  CHECK_EQ(max_abs_diff(e0, load_hidden(g.dir + "p47.hidden.npy", 0)), 0.0);
}

// The golden top 20 of a prompt against our logits, row by row.
struct Top20 {
  std::vector<int64_t> ids;
  std::vector<float> lp;
  double lp_max = 0;
  int64_t rows = 0, rank_equal = 0, set_equal = 0, order_equal = 0, top1 = 0, swaps = 0;
  int64_t over_vocab = 0;  // rows whose top 20 hold an id without a token (A13)
  double swap_gap = 0;     // the largest golden log-probability gap across which the order differs
  explicit Top20(const std::string& prefix)
      : ids(load(prefix + ".top20_ids.npy").i), lp(load(prefix + ".top20_logprobs.npy").f) {}
  void add(int64_t pos, const float* x, int64_t V) {
    std::vector<int32_t> idx(static_cast<size_t>(V));
    for (int64_t i = 0; i < V; ++i) idx[static_cast<size_t>(i)] = static_cast<int32_t>(i);
    std::partial_sort(idx.begin(), idx.begin() + 20, idx.end(),
                      [&](int32_t a, int32_t b) { return x[a] > x[b] || (x[a] == x[b] && a < b); });
    double s = 0;
    for (int64_t i = 0; i < V; ++i) s += std::exp(static_cast<double>(x[i]) - x[idx[0]]);
    const double norm = x[idx[0]] + std::log(s);
    int64_t eq = 0;
    std::set<int64_t> want_set, got_set;
    bool over = false;
    for (int64_t k = 0; k < 20; ++k) {
      const int64_t gid = ids[static_cast<size_t>(pos * 20 + k)];
      const double glp = lp[static_cast<size_t>(pos * 20 + k)];
      eq += gid == idx[static_cast<size_t>(k)];
      want_set.insert(gid);
      got_set.insert(idx[static_cast<size_t>(k)]);
      over = over || gid >= 151669;
      lp_max = std::max(lp_max, std::fabs(x[gid] - norm - glp));
      // Our value must not rise along the golden order by more than a tolerance.
      if (k > 0) {
        const int64_t prev = ids[static_cast<size_t>(pos * 20 + k - 1)];
        if (x[gid] > x[prev]) {
          ++swaps;
          swap_gap = std::max(swap_gap, lp[static_cast<size_t>(pos * 20 + k - 1)] - glp);
        }
      }
    }
    ++rows;
    over_vocab += over;
    rank_equal += eq;
    order_equal += eq == 20;
    set_equal += want_set == got_set;
    top1 += ids[static_cast<size_t>(pos * 20)] == idx[0];
  }
  void check(const Tol& tol) const {
    std::printf("      top 20 of %lld positions: top-1 %lld, whole order %lld, set %lld, ranks %lld/%lld, max |d logprob| "
                "%.2e, order swaps %lld (largest golden gap %.1e), rows with an id >= 151669: %lld\n",
                (long long)rows, (long long)top1, (long long)order_equal, (long long)set_equal, (long long)rank_equal,
                (long long)(rows * 20), lp_max, (long long)swaps, swap_gap, (long long)over_vocab);
    std::fflush(stdout);
    CHECK_LT(lp_max, tol.logit_long);
    CHECK_LT(swap_gap, tol.swap);
    CHECK_EQ(top1, rows);
    CHECK_EQ(over_vocab, 0);
  }
};

const char* const kPrompts[] = {"p7", "p47", "p302", "p1000", "code", "multi"};

// All six prompts, one shot: logits where stored, and the top 20 of every position.
TEST(qwen3_golden_prompts) {
  Golden g;
  const int64_t V = g.model.config().vocab;
  std::vector<Run> runs;
  for (Precision prec : {Precision::kF64, Precision::kF32})
    for (const char* name : kPrompts) {
      Run r;
      r.conv.rope_precision = prec;
      r.ids = g.ids(name);
      runs.push_back(std::move(r));
    }
  const std::vector<QMat> states = g.run(runs);
  REQUIRE_OK(g.model.load_head());
  for (size_t q = 0; q < runs.size(); ++q) {
    if (q % 6 == 0) std::printf("  %s\n", q == 0 ? "FP64 angles" : "FP32 angles");
    const char* name = kPrompts[q % 6];
    const std::string p = g.dir + name;
    const QMat& z = states[q];
    const int64_t T = z.rows;
    const bool last64 = access((p + ".logits.npy").c_str(), R_OK) != 0;
    const QMat want = load_mat(p + (last64 ? ".logits_last64.npy" : ".logits.npy"));
    Top20 top(p);
    LogitStats all;
    for (int64_t r0 = 0; r0 < T; r0 += 32) {
      const int64_t n = std::min<int64_t>(32, T - r0);
      const QMat lo = g.model.head(z, r0, n);
      for (int64_t r = 0; r < n; ++r) top.add(r0 + r, lo.row(r), V);
      // Full logits of the stored rows.
      const int64_t first = last64 ? T - want.rows : 0;
      for (int64_t r = 0; r < n; ++r) {
        if (r0 + r < first) continue;
        const LogitStats s = compare_logits(want.row(r0 + r - first), lo.row(r), 1, V);
        ++all.rows;
        all.top1_agree += s.top1_agree;
        all.kl.push_back(s.max_kl);
        all.mean_kl += s.max_kl;
        all.max_kl = std::max(all.max_kl, s.max_kl);
        all.max_abs = std::max(all.max_abs, s.max_abs);
      }
    }
    REQUIRE(all.rows == want.rows);
    std::sort(all.kl.begin(), all.kl.end());
    all.median_kl = all.kl[all.kl.size() / 2];
    all.mean_kl /= static_cast<double>(all.rows);
    std::printf("  %s\n      max |d logit| %.2e\n", format_logit_stats(name, all).c_str(), all.max_abs);
    const Tol tol = tolerances(g.model.config(), q < 6 ? Precision::kF64 : Precision::kF32);
    CHECK_LT(all.max_abs, T < 64 ? tol.logit_short : T < 128 ? tol.logit_medium : tol.logit_long);
    CHECK_LT(all.max_kl, tol.kl);
    CHECK_EQ(all.top1_agree, all.rows);
    top.check(tol);
  }
}

// The golden greedy tokens, 64 for each prompt. Teacher-forced: the sequence prompt + golden tokens runs as cached
// single-token steps and, separately, as one call. When each step's argmax is the next golden token, the steps are
// the greedy decode, by induction. The full mode also decodes for real, and must give the same bits.
TEST(qwen3_golden_greedy) {
  Golden g;
  const Tol tol = tolerances(g.model.config());
  const char* const names[] = {"p7", "p47", "multi"};
  std::vector<Run> runs;
  for (const char* name : names) {
    Run r;
    r.ids = g.ids(name);
    const size_t prompt = r.ids.size();
    const std::vector<int64_t> want = load(g.dir + name + ".greedy_ids.npy").i;
    r.ids.insert(r.ids.end(), want.begin(), want.end() - 1);
    runs.push_back(r);  // one call
    r.chunks.assign(1, static_cast<int64_t>(prompt));
    r.chunks.resize(want.size(), 1);
    runs.push_back(r);  // the prompt, then single steps
  }
  const std::vector<QMat> z = g.run(runs);
  REQUIRE_OK(g.model.load_head());
  for (size_t k = 0; k < 3; ++k) {
    const std::string p = g.dir + names[k];
    const std::vector<int64_t> want = load(p + ".greedy_ids.npy").i;
    const std::vector<float> margin = load(p + ".greedy_margin.npy").f;
    const int64_t n = static_cast<int64_t>(want.size()), first = z[2 * k].rows - n;
    const QMat whole = g.model.head(z[2 * k], first, n), lo = g.model.head(z[2 * k + 1], first, n);
    int64_t equal = 0;
    double worst = 0, smallest = 1e9;
    for (int64_t s = 0; s < n; ++s) {
      const float* x = lo.row(s);
      int64_t b = 0;
      for (int64_t i = 1; i < lo.cols; ++i)
        if (x[i] > x[b]) b = i;
      float second = -INFINITY;
      for (int64_t i = 0; i < lo.cols; ++i)
        if (i != b) second = std::max(second, x[i]);
      equal += b == want[static_cast<size_t>(s)];
      worst = std::max(worst, std::fabs(static_cast<double>(x[b] - second) - margin[static_cast<size_t>(s)]));
      smallest = std::min<double>(smallest, margin[static_cast<size_t>(s)]);
    }
    std::printf("  %-6s greedy %lld/%lld equal, smallest golden margin %.4f, max |d margin| %.2e, step against one shot "
                "%.2e\n",
                names[k], (long long)equal, (long long)n, smallest, worst, max_abs_diff(whole, lo));
    CHECK_EQ(equal, n);
    CHECK_LT(worst, tol.margin);
    CHECK(same_bits(whole, lo));
    if (g.model.streaming()) continue;
    g.model.conv = Conventions();
    Cache cache;
    std::vector<int64_t> next = g.ids(names[k]);
    int64_t same = 0;
    for (int64_t s = 0; s < n; ++s) {
      const QMat y = g.model.forward(cache, next);
      const QMat x = g.model.head(y, y.rows - 1, 1);
      same += std::memcmp(x.data(), lo.row(s), x.v.size() * sizeof(float)) == 0;
      next = {static_cast<int64_t>(std::max_element(x.v.begin(), x.v.end()) - x.v.begin())};
    }
    CHECK_EQ(same, n);
  }
}

// Both modes on the same weights, bit for bit (not for a model larger than memory: it maps all of it).
TEST(qwen3_golden_stream_equals_full) {
  Golden g;
  if (g.model.streaming()) SKIP("needs the full mode beside it");
  std::vector<const StFile*> files;
  for (const auto& f : g.files) files.push_back(f.get());
  Model stream;
  REQUIRE_OK(stream.bind_stream(g.model.config(), files));
  std::vector<Run> runs;
  for (const char* name : kPrompts) {
    Run r;
    r.ids = g.ids(name);
    runs.push_back(r);
  }
  Run other;
  other.ids = g.ids("p47");
  other.chunks = {20, 1, 1, 25};
  runs.push_back(other);
  other.conv.transpose_q = other.conv.group_modulo = true;
  runs.push_back(other);
  std::vector<Seen> a(runs.size()), b(runs.size());
  for (size_t i : {size_t{0}, size_t{1}, size_t{6}}) runs[i].tap = a[i].tap();
  const std::vector<QMat> zf = g.run(runs);
  for (size_t i : {size_t{0}, size_t{1}, size_t{6}}) runs[i].tap = b[i].tap();
  auto zs = stream.run_all(runs);
  REQUIRE_OK(zs);
  REQUIRE_OK(stream.load_head());
  int64_t rows = 0, states = 0;
  for (size_t i = 0; i < runs.size(); ++i) {
    CHECK(same_bits(zf[i], (*zs)[i]));
    CHECK(a[i].names == b[i].names);
    REQUIRE(a[i].states.size() == b[i].states.size());
    for (size_t j = 0; j < a[i].states.size(); ++j, ++states) CHECK(same_bits(a[i].states[j], b[i].states[j]));
    if (runs[i].chunks.empty()) {
      g.model.conv = runs[i].conv;
      Cache cache;
      CHECK(same_bits(g.model.forward(cache, runs[i].ids), zf[i]));
    }
    for (int64_t r0 = 0; r0 < zf[i].rows; r0 += 64) {
      const int64_t n = std::min<int64_t>(64, zf[i].rows - r0);
      CHECK(same_bits(g.model.head(zf[i], r0, n), stream.head((*zs)[i], r0, n)));
      rows += n;
    }
  }
  std::printf("  %lld logit rows and %lld states equal\n", (long long)rows, (long long)states);
}

// Writes the full logits the scoring set still needs: p302 rows
// 0..237 and p1000 rows 47..558, FP32 with FP64 angles. Each row is checked against the golden top 20 first, and the
// rows that do have golden logits are compared as in qwen3_golden_prompts.
TEST(qwen3_golden_scoring_set) {
  const std::string out = env("TWOSTROKE_QWEN3_SCORE_DIR");
  if (out.empty()) SKIP("TWOSTROKE_QWEN3_SCORE_DIR not set");
  Golden g;
  const Tol tol = tolerances(g.model.config());
  const int64_t V = g.model.config().vocab;
  struct Piece {
    const char* prompt;
    int64_t row0, rows;
  };
  // Below row 47 p1000 has the tokens of p47, whose golden logits exist.
  const Piece pieces[] = {{"p302", 0, 238}, {"p1000", 47, 512}};
  std::vector<Run> runs;
  for (const Piece& p : pieces) {
    Run r;
    r.ids = g.ids(p.prompt);
    runs.push_back(r);
  }
  const std::vector<int64_t> p47 = g.ids("p47");
  REQUIRE(std::equal(p47.begin(), p47.end(), runs[1].ids.begin()));
  const std::vector<QMat> z = g.run(runs);
  REQUIRE_OK(g.model.load_head());
  std::string json;
  std::set<std::vector<int64_t>> prefixes;
  int64_t total = 0, prose = 0;
  auto add = [&](const std::string& prompt, int64_t row0, int64_t rows, const std::string& file, const char* source) {
    const std::vector<int64_t> ids = g.ids(prompt);
    for (int64_t r = row0; r < row0 + rows; ++r) prefixes.insert(std::vector<int64_t>(ids.begin(), ids.begin() + r + 1));
    total += rows;
    if (prompt != "code") prose += rows;
    json += (json.empty() ? "  " : ",\n  ") + std::string("{\"prompt\": \"") + prompt + "\", \"first_row\": " +
            std::to_string(row0) + ", \"rows\": " + std::to_string(rows) + ", \"file\": \"" + file + "\", \"source\": \"" +
            source + "\", \"natural_text\": " + (prompt != "code" ? "true" : "false") + "}";
  };
  for (const char* name : kPrompts) {
    const bool last64 = access((g.dir + name + ".logits.npy").c_str(), R_OK) != 0;
    const int64_t n = static_cast<int64_t>(g.ids(name).size());
    add(name, last64 ? n - 64 : 0, last64 ? 64 : n, std::string(name) + (last64 ? ".logits_last64.npy" : ".logits.npy"),
        "golden");
  }
  for (size_t i = 0; i < runs.size(); ++i) {
    const Piece& p = pieces[i];
    REQUIRE(p.row0 + p.rows <= z[i].rows - 64);
    const QMat lo = g.model.head(z[i], p.row0, p.rows);
    Top20 top(g.dir + p.prompt);
    for (int64_t r = 0; r < p.rows; ++r) top.add(p.row0 + r, lo.row(r), V);
    std::printf("  %s rows %lld..%lld\n", p.prompt, (long long)p.row0, (long long)(p.row0 + p.rows - 1));
    top.check(tol);
    const QMat tail = g.model.head(z[i], z[i].rows - 64, 64);
    const QMat want = load_mat(g.dir + p.prompt + ".logits_last64.npy");
    const LogitStats s = compare_logits(want.data(), tail.data(), 64, V);
    std::printf("      last 64 rows against the golden logits: max |d logit| %.2e, max KL %.2e, top-1 %lld of 64\n", s.max_abs,
                s.max_kl, (long long)s.top1_agree);
    CHECK_LT(s.max_abs, tol.logit_long);
    CHECK_EQ(s.top1_agree, 64);
    const std::string file = std::string(p.prompt) + ".rows" + std::to_string(p.row0) + "-" +
                             std::to_string(p.row0 + p.rows - 1) + ".cpuref_logits.npy";
    REQUIRE_OK(npy_save_f32(out + "/" + file, {p.rows, V}, lo.data()));
    add(p.prompt, p.row0, p.rows, file, "cpuref");
  }
  std::printf("  %lld positions, %lld of them natural text, %zu distinct token prefixes\n", (long long)total,
              (long long)prose, prefixes.size());
  CHECK_GE(prose, 500);
  CHECK_GE(prefixes.size(), 500u);
  CHECK_LE(static_cast<size_t>(total) - prefixes.size(), 2u);  // p7, p47 and p302 start with the same token
  std::ofstream f(out + "/MANIFEST.json");
  f << "{\"what\": \"scored positions: one-shot logits, float32, [rows, vocab]; row r follows the first r + 1 ids of the "
       "prompt\",\n \"golden\": \"file in the golden folder of the same model; ids in <prompt>.ids.npy there\",\n \"cpuref\": "
       "\"made by the CPU reference (FP32, BF16 weights upcast exactly, FP64 rotation angles); file in this folder; every row "
       "was checked against the golden top 20\",\n \"positions\": "
    << total << ", \"natural_text_positions\": " << prose << ", \"distinct_prefixes\": " << prefixes.size()
    << ",\n \"pieces\": [\n"
    << json << "\n ]}\n";
  f.close();
  CHECK(f.good());
}

// Qwen3-8B, without its weights: the additions and the final norm, whose gain is solved from the data.
TEST(qwen3_golden_8b_without_weights) {
  std::string d = env("TWOSTROKE_QWEN3_8B_GOLDEN_DIR");
  if (d.empty()) SKIP("TWOSTROKE_QWEN3_8B_GOLDEN_DIR not set");
  d += "/";
  for (int l : {0, 35}) {
    char b[64];
    std::snprintf(b, sizeof(b), "probe.p47.layer%02d.", l);
    const std::string p = d + b;
    QMat x = load_hidden(d + "p47.hidden.npy", l);
    const QMat attn = load_mat(p + "attn_out.npy"), a = load_mat(p + "after_attn_add.npy"),
               m = load_mat(p + "mlp_out.npy"), y = load_mat(p + "after_mlp_add.npy");
    QMat s = x;
    for (size_t i = 0; i < s.v.size(); ++i) s.v[i] += attn.v[i];
    const double e1 = max_abs_diff(s, a);
    for (size_t i = 0; i < s.v.size(); ++i) s.v[i] = a.v[i] + m.v[i];
    const double e2 = max_abs_diff(s, y), e3 = max_abs_diff(y, load_hidden(d + "p47.hidden.npy", l + 1));
    std::printf("  layer %2d: |x + attn - a| %.1e, |a + mlp - y| %.1e, |y - hidden| %.1e\n", l, e1, e2, e3);
    CHECK_EQ(e1, 0.0);
    CHECK_EQ(e2, 0.0);
    CHECK_EQ(e3, 0.0);
  }
  // Embedding rows: exactly BF16-valued, and the same for equal tokens.
  const QMat e = load_hidden(d + "p47.hidden.npy", 0);
  int64_t not_bf16 = 0;
  for (float f : e.v) not_bf16 += bf(f) != f;
  CHECK_EQ(not_bf16, 0);
  // gain_i = out_i * r / x_i must be one BF16 number per channel: take the p with the largest |x_i|, round to
  // BF16, predict every other position.
  const QMat x = load_hidden(d + "p47.hidden.npy", 36), z = load_mat(d + "p47.final_norm.npy");
  for (int centered = 0; centered < 2; ++centered) {
    QMat pred(x.rows, x.cols);
    QMat u = x;
    std::vector<double> r(static_cast<size_t>(x.rows));
    for (int64_t p = 0; p < x.rows; ++p) {
      double mean = 0, s = 0;
      if (centered) {
        for (int64_t i = 0; i < x.cols; ++i) mean += x.row(p)[i];
        mean /= static_cast<double>(x.cols);
      }
      for (int64_t i = 0; i < x.cols; ++i) {
        u.row(p)[i] = static_cast<float>(x.row(p)[i] - mean);
        s += static_cast<double>(u.row(p)[i]) * u.row(p)[i];
      }
      r[static_cast<size_t>(p)] = std::sqrt(s / static_cast<double>(x.cols) + 1e-6);
    }
    for (int64_t i = 0; i < x.cols; ++i) {
      int64_t b = 0;
      for (int64_t p = 1; p < x.rows; ++p)
        if (std::fabs(u.row(p)[i]) > std::fabs(u.row(b)[i])) b = p;
      const float gain = bf(static_cast<float>(z.row(b)[i] * r[static_cast<size_t>(b)] / u.row(b)[i]));
      for (int64_t p = 0; p < x.rows; ++p)
        pred.row(p)[i] = static_cast<float>(gain * u.row(p)[i] / r[static_cast<size_t>(p)]);
    }
    const Err er = err(z, pred);
    std::printf("  8B final norm, %s: max abs %.2e, rel rms %.2e\n", centered ? "centered" : "not centered", er.abs, er.rel);
    if (!centered) CHECK_LT(er.rel, 1e-6);
    if (centered) CHECK_GT(er.rel, 1e-4);
  }
}
