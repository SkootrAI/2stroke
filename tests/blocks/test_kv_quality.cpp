// What a KV format costs, on the CPU reference of Qwen3 (src/ref/qwen3.*, unchanged): the attention runs on keys and
// values that were encoded and decoded, everything else is the reference. Compared with the FP16 KV, position by position.
//
// The attention is written here, in the settled conventions of the reference, because the reference has no place to put a
// codec in. With no codec it must give the reference's bits (kv_quality_harness_is_the_reference), so only the KV differs.
// Every key and value is read back from its stored form, the position's own included.
//
//   TWOSTROKE_QWEN3_MODEL_DIR    the model folder        TWOSTROKE_QWEN3_GOLDEN_DIR   its golden ids
//   TWOSTROKE_KV_QUALITY=1       also the measurements (ten minutes and all weights mapped for the 0.6B; not for a ctest run)
// Nothing here is tuned: one definition per format, and the result is printed, not enforced.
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
#include <sstream>
#include <string>
#include <vector>

#include "blocks/kv_codecs_split.h"
#include "core/test.h"
#include "ref/gemm.h"
#include "ref/io.h"
#include "ref/numeric.h"
#include "ref/parallel.h"
#include "ref/qwen3.h"
#include "weights/safetensors.h"

using namespace ts;
using namespace ts::ref;
using qwen3::Config;
using qwen3::EpsPlace;
using qwen3::LayerCache;
using qwen3::Mat;
using StFile = weights::SafetensorsFile;

namespace {

// Stores a group and reads it back, in place. False: refused.
using Codec = std::function<bool(float* x, int d, bool is_v, int g, int slot)>;

template <class C>
Codec stored(int G, int d) {
  auto block = std::make_shared<std::vector<uint8_t>>(C::block_bytes(G, d), uint8_t{0});
  return [block, G](float* x, int n, bool is_v, int g, int slot) {
    if (C::encode_group(x, block->data(), G, n, is_v, g, slot) != blocks::kKvEncodeOk) return false;
    C::decode_group(block->data(), G, n, is_v, g, slot, x);
    return true;
  };
}

// FP32 to FP16 and back, nearest, ties to even, by the definition.
float through_fp16(float x) {
  const double a = std::fabs(static_cast<double>(x));
  int e = 0;
  (void)std::frexp(a, &e);
  const double step = std::ldexp(1.0, std::max(e - 11, -24));
  const double r = std::nearbyint(a / step) * step;
  return std::copysign(static_cast<float>(r > 65504.0 ? INFINITY : r), x);
}
bool fp16(float* x, int d, bool, int, int) {
  for (int i = 0; i < d; ++i) {
    x[i] = through_fp16(x[i]);
    if (!std::isfinite(x[i])) return false;
  }
  return true;
}

struct LayerWeights {
  Bf16Rows q, k, v, o;
  const uint16_t *q_norm = nullptr, *k_norm = nullptr, *input_norm = nullptr;
};

struct Stats {
  float max_k = 0, max_v = 0;
};

class Harness {
 public:
  Harness() {
    const char *md = std::getenv("TWOSTROKE_QWEN3_MODEL_DIR"), *gd = std::getenv("TWOSTROKE_QWEN3_GOLDEN_DIR");
    if (!md || !*md || !gd || !*gd) SKIP("TWOSTROKE_QWEN3_MODEL_DIR / TWOSTROKE_QWEN3_GOLDEN_DIR not set");
    golden = std::string(gd) + "/";
    std::ifstream f(std::string(md) + "/config.json");
    std::stringstream ss;
    ss << f.rdbuf();
    auto c = qwen3::parse_config(ss.str());
    REQUIRE_OK(c);
    cfg = *c;
    std::vector<const StFile*> bound;
    for (const auto& e : std::filesystem::directory_iterator(md)) {
      if (e.path().extension() != ".safetensors") continue;
      files.push_back(std::make_unique<StFile>());
      REQUIRE_OK(files.back()->open(e.path().string()));
      bound.push_back(files.back().get());
    }
    REQUIRE_OK(model.bind(cfg, bound));
    for (int64_t l = 0; l < cfg.layers; ++l) {
      const std::string p = "model.layers." + std::to_string(l) + ".";
      LayerWeights w;
      w.q = rows(p + "self_attn.q_proj.weight");
      w.k = rows(p + "self_attn.k_proj.weight");
      w.v = rows(p + "self_attn.v_proj.weight");
      w.o = rows(p + "self_attn.o_proj.weight");
      w.q_norm = ptr(p + "self_attn.q_norm.weight");
      w.k_norm = ptr(p + "self_attn.k_norm.weight");
      w.input_norm = ptr(p + "input_layernorm.weight");
      layers.push_back(w);
    }
  }

  // Attn(N1 x) over one sequence from position 0, with keys and values from their stored form. Null codecs: as computed.
  // The layer whose groups the codecs get now.
  mutable int layer_now = 0;

  // A layer's pair scales.
  std::vector<float> pair_scales(int layer) const {
    const int d = static_cast<int>(cfg.head_dim);
    std::vector<float> g, c(static_cast<size_t>(d));
    for (int i = 0; i < d; ++i) g.push_back(bf16_to_float(layers[static_cast<size_t>(layer)].k_norm[i]));
    blocks::kv_pair_scales(g.data(), d, c.data());
    return c;
  }

  Mat attn(int layer, const Mat& x, const Codec& key_codec, const Codec& value_codec, Stats* stats) const {
    layer_now = layer;
    const LayerWeights& L = layers[static_cast<size_t>(layer)];
    const int64_t T = x.rows, H = cfg.heads, G = cfg.kv_heads, d = cfg.head_dim, half = d / 2, kv = cfg.kv_dim();
    Mat h(T, x.cols);
    for (int64_t t = 0; t < T; ++t) qwen3::rms_norm(x.row(t), L.input_norm, x.cols, cfg.rms_eps, EpsPlace::kInside, h.row(t));
    const Mat q = mul(h, L.q), k = mul(h, L.k), v = mul(h, L.v);
    Mat cs(T, d);
    for (int64_t t = 0; t < T; ++t)
      for (int64_t i = 0; i < half; ++i) {
        const double angle = static_cast<double>(t) * std::pow(cfg.rope_theta, -2.0 * i / static_cast<double>(d));
        cs.row(t)[2 * i] = static_cast<float>(std::cos(angle));
        cs.row(t)[2 * i + 1] = static_cast<float>(std::sin(angle));
      }
    auto norm_and_rotate = [&](float* z, const uint16_t* gain, int64_t t) {
      qwen3::rms_norm(z, gain, d, cfg.rms_eps, EpsPlace::kInside, z);
      for (int64_t i = 0; i < half; ++i) {
        const float u = z[i], w = z[i + half], c = cs.row(t)[2 * i], s = cs.row(t)[2 * i + 1];
        z[i] = u * c - w * s;
        z[i + half] = u * s + w * c;
      }
    };
    std::vector<float> K(static_cast<size_t>(T * kv)), V(static_cast<size_t>(T * kv));
    for (int64_t t = 0; t < T; ++t)
      for (int64_t g = 0; g < G; ++g) {
        float* kd = K.data() + t * kv + g * d;
        float* vd = V.data() + t * kv + g * d;
        std::memcpy(kd, k.row(t) + g * d, static_cast<size_t>(d) * 4);
        std::memcpy(vd, v.row(t) + g * d, static_cast<size_t>(d) * 4);
        norm_and_rotate(kd, L.k_norm, t);
        if (stats)
          for (int64_t i = 0; i < d; ++i) {
            stats->max_k = std::max(stats->max_k, std::fabs(kd[i]));
            stats->max_v = std::max(stats->max_v, std::fabs(vd[i]));
          }
        const int slot = static_cast<int>(t % blocks::kKvBlockTokens);
        if (key_codec) REQUIRE(key_codec(kd, static_cast<int>(d), false, static_cast<int>(g), slot));
        if (value_codec) REQUIRE(value_codec(vd, static_cast<int>(d), true, static_cast<int>(g), slot));
      }
    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(d)));
    Mat o(T, H * d);
    Pool::global().parallel_for(T, [&](int64_t t) {
      const int64_t n = t + 1;
      std::vector<float> qh(static_cast<size_t>(d)), score(static_cast<size_t>(n)), out(static_cast<size_t>(d));
      for (int64_t c = 0; c < H; ++c) {
        std::memcpy(qh.data(), q.row(t) + c * d, static_cast<size_t>(d) * 4);
        norm_and_rotate(qh.data(), L.q_norm, t);
        const int64_t g = c / (H / G);
        float mx = -INFINITY;
        for (int64_t p = 0; p < n; ++p) {
          const float s = dot16(qh.data(), K.data() + p * kv + g * d, d) * scale;
          score[static_cast<size_t>(p)] = s;
          mx = std::max(mx, s);
        }
        double sum = 0.0;
        for (float& s : score) {
          s = std::exp(s - mx);
          sum += s;
        }
        const float inv = static_cast<float>(1.0 / sum);
        std::fill(out.begin(), out.end(), 0.0f);
        for (int64_t p = 0; p < n; ++p) {
          const float a = score[static_cast<size_t>(p)] * inv;
          const float* vr = V.data() + p * kv + g * d;
          for (int64_t j = 0; j < d; ++j) out[static_cast<size_t>(j)] += a * vr[j];
        }
        std::memcpy(o.row(t) + c * d, out.data(), static_cast<size_t>(d) * 4);
      }
    });
    return mul(o, L.o);
  }

  // Final normed states of a sequence.
  Mat run(const std::vector<int64_t>& ids, const Codec& key_codec, const Codec& value_codec, Stats* stats = nullptr) const {
    Mat x = model.embed(ids);
    for (int l = 0; l < static_cast<int>(cfg.layers); ++l) {
      const Mat a = attn(l, x, key_codec, value_codec, stats);
      for (size_t i = 0; i < x.v.size(); ++i) x.v[i] += a.v[i];
      const Mat m = model.mlp_branch(l, x);
      for (size_t i = 0; i < x.v.size(); ++i) x.v[i] += m.v[i];
    }
    return model.final_norm(x);
  }

  std::vector<int64_t> ids(const std::string& prompt) const {
    auto r = npy_load(golden + prompt + ".ids.npy");
    REQUIRE_OK(r);
    return r->i;
  }

  Config cfg;
  qwen3::Model model;
  std::string golden;

 private:
  Mat mul(const Mat& a, const Bf16Rows& w) const {
    Mat c(a.rows, w.rows());
    matmul(a.data(), a.rows, w, c.data(), Pool::global());
    return c;
  }
  const weights::StTensor* find(const std::string& name) const {
    for (const auto& f : files)
      if (const weights::StTensor* t = f->find(name)) return t;
    REQUIRE(false);
    return nullptr;
  }
  const uint16_t* ptr(const std::string& name) const { return reinterpret_cast<const uint16_t*>(find(name)->data); }
  Bf16Rows rows(const std::string& name) const {
    const weights::StTensor* t = find(name);
    return Bf16Rows(reinterpret_cast<const uint16_t*>(t->data), t->shape[0], t->shape[1]);
  }

  std::vector<std::unique_ptr<StFile>> files;
  std::vector<LayerWeights> layers;
};

void only_when_asked() {
  const char* e = std::getenv("TWOSTROKE_KV_QUALITY");
  if (!e || std::string(e) != "1") SKIP("TWOSTROKE_KV_QUALITY is not 1");
}

// One position against the reference logits.
struct Point {
  double kl = 0;
  bool same = false, tie = false;  // tie: the argmax differs, but the reference's top two are within 0.05 logits 
};
Point compare(const float* ref, const float* ours, int64_t V) {
  double mr = -INFINITY, mo = -INFINITY;
  int64_t ar = 0, ao = 0;
  for (int64_t i = 0; i < V; ++i) {
    if (ref[i] > mr) mr = ref[ar = i];
    if (ours[i] > mo) mo = ours[ao = i];
  }
  double second = -INFINITY, sr = 0, so = 0;
  for (int64_t i = 0; i < V; ++i) {
    if (i != ar) second = std::max(second, static_cast<double>(ref[i]));
    sr += std::exp(ref[i] - mr);
    so += std::exp(ours[i] - mo);
  }
  const double lr = mr + std::log(sr), lo = mo + std::log(so);
  Point p;
  for (int64_t i = 0; i < V; ++i) {
    const double a = ref[i] - lr;
    p.kl += std::exp(a) * (a - (ours[i] - lo));
  }
  p.kl = std::max(p.kl, 0.0);
  p.same = ar == ao;
  p.tie = !p.same && mr - second < 0.05;
  return p;
}

double percentile(std::vector<double> v, double q) {
  std::sort(v.begin(), v.end());
  return v[static_cast<size_t>(std::min<double>(static_cast<double>(v.size()) - 1, std::ceil(q * static_cast<double>(v.size())) - 1))];
}


void print_row(const char* name, const char* pool, const std::vector<Point>& p, double top1_bar, double kl_bar) {
  size_t same = 0, ties = 0;
  std::vector<double> kl;
  for (const Point& x : p) {
    same += x.same;
    ties += x.tie;
    kl.push_back(x.kl);
  }
  const double n = static_cast<double>(p.size()), strict = 100.0 * static_cast<double>(same) / n,
               with_ties = 100.0 * static_cast<double>(same + ties) / n, median = percentile(kl, 0.5);
  std::printf("  %-12s %-10s n %5zu  top-1 %6.2f %% (with ties %6.2f %%, %zu ties)  KL median %.2e  p99 %.2e  max %.2e", name, pool,
              p.size(), strict, with_ties, ties, median, percentile(kl, 0.99), percentile(kl, 1.0));
  if (top1_bar > 0)
    std::printf("  bar %.0f %% / %.0e: %s", top1_bar, kl_bar, with_ties >= top1_bar && median <= kl_bar ? "pass" : "MISS");
  std::printf("\n");
}

}  // namespace

TEST(kv_quality_fp16_round_trip) {
  for (float x : {0.0f, 1.0f, -1.5f, 65504.0f, 6.1e-5f, 5.96e-8f, 1e-9f}) {
    float y = x;
    fp16(&y, 1, false, 0, 0);
    CHECK_LE(std::fabs(y - x), std::max(std::fabs(x) / 2048.0f, 3e-8f));
    float z = y;
    fp16(&z, 1, false, 0, 0);
    CHECK_EQ(z, y);
  }
  CHECK_EQ(through_fp16(1.0f + 1.0f / 2048), 1.0f);              // a tie, to even
  CHECK_EQ(through_fp16(1.0f + 3.0f / 2048), 1.0f + 2.0f / 1024);  // a tie, to even
  CHECK_EQ(through_fp16(std::ldexp(1.0f, -25)), 0.0f);
  float big = 65520.0f;
  CHECK(!fp16(&big, 1, false, 0, 0));
}

TEST(kv_quality_harness_is_the_reference) {
  Harness h;
  const std::vector<int64_t> ids = h.ids("p47");
  // Layer by layer: the same bits from the same input.
  Mat x = h.model.embed(ids);
  for (int l = 0; l < static_cast<int>(h.cfg.layers); ++l) {
    LayerCache c;
    const Mat want = h.model.attn_branch(l, c, 0, x);
    const Mat got = h.attn(l, x, nullptr, nullptr, nullptr);
    REQUIRE(want.v.size() == got.v.size());
    CHECK(std::memcmp(want.data(), got.data(), want.v.size() * 4) == 0);
    LayerCache c2;
    x = h.model.run_layer(l, c2, 0, x);
  }
  // And over the whole model, on every prompt but the longest.
  for (const char* p : {"p7", "p47", "multi", "code"}) {
    qwen3::Cache cache;
    const std::vector<int64_t> s = h.ids(p);
    const Mat want = h.model.forward(cache, s);
    const Mat got = h.run(s, nullptr, nullptr);
    CHECK(std::memcmp(want.data(), got.data(), want.v.size() * 4) == 0);
  }
  // A codec that changes a value changes the result, so the switch is in the path.
  Codec damage = [](float* v, int, bool, int, int) { return v[0] += 1.0f, true; };
  const std::vector<int64_t> s = h.ids("p7");
  CHECK(h.run(s, damage, nullptr).v != h.run(s, nullptr, nullptr).v);
  CHECK(h.run(s, nullptr, damage).v != h.run(s, nullptr, nullptr).v);
}

TEST(kv_quality_table) {
  only_when_asked();
  Harness h;
  const int G = static_cast<int>(h.cfg.kv_heads), d = static_cast<int>(h.cfg.head_dim);
  struct Case {
    const char* name;
    Codec key, value;
    double top1, kl;  // bars, 0: none
  };
  const Codec i8 = stored<blocks::KvInt8>(G, d), i4 = stored<blocks::KvInt4>(G, d), nv = stored<blocks::KvNvfp4>(G, d);
  const std::vector<Case> cases = {
      {"fp32", nullptr, nullptr, 0, 0},   {"int8", i8, i8, 98, 2e-3},  {"int4", i4, i4, 96, 1e-2}, {"nvfp4", nv, nv, 96, 1e-2},
      {"int8 K only", i8, fp16, 0, 0},    {"int8 V only", fp16, i8, 0, 0}, {"int4 K only", i4, fp16, 0, 0},
      {"int4 V only", fp16, i4, 0, 0},    {"nvfp4 K only", nv, fp16, 0, 0}, {"nvfp4 V only", fp16, nv, 0, 0}};
  // The positions of the scoring set (1,018 of natural text: all of p7, p47, p302 and multi, p1000 rows
  // 47 to 558 and its last 64), and
  // natural+: every natural-text position there is, the repeated passages of p1000 included.
  struct Prompt {
    const char* name;
    bool natural;
  };
  std::map<std::string, std::vector<std::vector<Point>>> pools;  // pool -> per case
  for (const char* p : {"natural", "natural+", "code"}) pools[p].resize(cases.size());
  std::vector<std::vector<std::pair<std::string, std::vector<Point>>>> per_prompt(cases.size());
  Stats stats;
  const int64_t V = h.cfg.vocab;
  const auto t0 = std::chrono::steady_clock::now();
  for (const Prompt& p : {Prompt{"p7", true}, {"p47", true}, {"p302", true}, {"p1000", true}, {"multi", true}, {"code", false}}) {
    const std::vector<int64_t> ids = h.ids(p.name);
    const int64_t T = static_cast<int64_t>(ids.size());
    const Mat base = h.run(ids, fp16, fp16, &stats);
    std::vector<Mat> runs;
    for (const Case& c : cases) runs.push_back(h.run(ids, c.key, c.value));
    for (size_t c = 0; c < cases.size(); ++c) per_prompt[c].push_back({p.name, {}});
    for (int64_t row = 0; row < T; row += 32) {
      const int64_t n = std::min<int64_t>(32, T - row);
      const Mat ref = h.model.head(base, row, n);
      for (size_t c = 0; c < cases.size(); ++c) {
        const Mat ours = h.model.head(runs[c], row, n);
        std::vector<Point> pts(static_cast<size_t>(n));
        Pool::global().parallel_for(n, [&](int64_t i) { pts[static_cast<size_t>(i)] = compare(ref.row(i), ours.row(i), V); });
        for (int64_t i = 0; i < n; ++i) {
          const Point& x = pts[static_cast<size_t>(i)];
          const int64_t at = row + i;
          per_prompt[c].back().second.push_back(x);
          pools[p.natural ? "natural+" : "code"][c].push_back(x);
          const bool p1000 = std::string(p.name) == "p1000";
          if (p.natural && (!p1000 || (at >= 47 && at <= 558) || at >= T - 64)) pools["natural"][c].push_back(x);
        }
      }
    }
  }
  std::printf("  against the FP16 KV; KL(fp16 || format); largest |K| %.1f, largest |V| %.1f; %.0f s\n", stats.max_k, stats.max_v,
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  for (size_t c = 0; c < cases.size(); ++c) print_row(cases[c].name, "natural", pools["natural"][c], cases[c].top1, cases[c].kl);
  for (size_t c = 0; c < 4; ++c) print_row(cases[c].name, "natural+", pools["natural+"][c], cases[c].top1, cases[c].kl);
  for (size_t c = 0; c < 4; ++c) print_row(cases[c].name, "code", pools["code"][c], 0, 0);
  for (size_t c = 1; c < 4; ++c)
    for (const auto& p : per_prompt[c]) print_row(cases[c].name, p.first.c_str(), p.second, 0, 0);
  CHECK_EQ(pools["natural"][0].size(), 1018u);
  CHECK_EQ(pools["natural+"][0].size(), 1442u);
  for (const auto& kv : pools)
    for (const auto& v : kv.second)
      for (const Point& x : v) CHECK(std::isfinite(x.kl));
}

// How the stored groups look, with the FP16 KV (a description; nothing is chosen from it): the largest value of a group over
// its root mean square, which a symmetric scale per group turns into error for all the others, and the relative error of
// each format.
TEST(kv_quality_ranges) {
  only_when_asked();
  Harness h;
  const int G = static_cast<int>(h.cfg.kv_heads), d = static_cast<int>(h.cfg.head_dim);
  const std::vector<std::pair<const char*, Codec>> formats = {{"int8", stored<blocks::KvInt8>(G, d)},
                                                              {"int4", stored<blocks::KvInt4>(G, d)},
                                                              {"nvfp4", stored<blocks::KvNvfp4>(G, d)}};
  std::vector<double> crest[2], err[2][3];
  auto look = [&](int kind) -> Codec {
    return [&, kind](float* x, int n, bool is_v, int g, int slot) {
      if (!fp16(x, n, is_v, g, slot)) return false;
      double sum = 0, max = 0;
      for (int i = 0; i < n; ++i) {
        sum += static_cast<double>(x[i]) * x[i];
        max = std::max(max, std::fabs(static_cast<double>(x[i])));
      }
      crest[kind].push_back(max / std::sqrt(sum / n));
      for (size_t f = 0; f < formats.size(); ++f) {
        std::vector<float> y(x, x + n);
        if (!formats[f].second(y.data(), n, is_v, g, slot)) return false;
        double e = 0;
        for (int i = 0; i < n; ++i) e += (static_cast<double>(y[static_cast<size_t>(i)]) - x[i]) * (static_cast<double>(y[static_cast<size_t>(i)]) - x[i]);
        err[kind][f].push_back(std::sqrt(e / sum));
      }
      return true;
    };
  };
  (void)h.run(h.ids("p302"), look(0), look(1));
  for (int kind : {0, 1}) {
    std::printf("  %s: largest / rms of a group: median %.2f, p99 %.2f, max %.2f (d %d: at most %.2f). Error / rms, median (p99):",
                kind ? "V" : "K", percentile(crest[kind], 0.5), percentile(crest[kind], 0.99), percentile(crest[kind], 1.0), d,
                std::sqrt(static_cast<double>(d)));
    for (size_t f = 0; f < formats.size(); ++f)
      std::printf(" %s %.2e (%.2e)", formats[f].first, percentile(err[kind][f], 0.5), percentile(err[kind][f], 0.99));
    std::printf("\n");
  }
  CHECK_EQ(crest[0].size(), 302u * static_cast<size_t>(h.cfg.layers * h.cfg.kv_heads));
}

namespace {
struct TableCase {
  const char* name;
  Codec codec;
  double top1, kl;
};
void run_table(Harness& h, const std::vector<TableCase>& cases) {
  std::map<std::string, std::vector<std::vector<Point>>> pools;
  for (const char* p : {"dev", "dev+", "code+multi", "p7", "p47", "p302", "p1000", "multi", "code"}) pools[p].resize(cases.size());
  for (const char* name : {"p7", "p47", "p302", "p1000", "multi", "code"}) {
    const std::string prompt = name;
    const std::vector<int64_t> ids = h.ids(prompt);
    const int64_t T = static_cast<int64_t>(ids.size());
    const Mat base = h.run(ids, fp16, fp16);
    std::vector<Mat> runs;
    for (const TableCase& c : cases) runs.push_back(h.run(ids, c.codec, c.codec));
    for (int64_t row = 0; row < T; row += 32) {
      const int64_t n = std::min<int64_t>(32, T - row);
      const Mat ref = h.model.head(base, row, n);
      for (size_t c = 0; c < cases.size(); ++c) {
        const Mat ours = h.model.head(runs[c], row, n);
        std::vector<Point> pts(static_cast<size_t>(n));
        Pool::global().parallel_for(n, [&](int64_t i) { pts[static_cast<size_t>(i)] = compare(ref.row(i), ours.row(i), h.cfg.vocab); });
        for (int64_t i = 0; i < n; ++i) {
          const Point& x = pts[static_cast<size_t>(i)];
          const int64_t at = row + i;
          pools[prompt][c].push_back(x);
          if (prompt != "code") pools["dev+"][c].push_back(x);
          if (prompt != "code" && (prompt != "p1000" || (at >= 47 && at <= 558) || at >= T - 64)) pools["dev"][c].push_back(x);
          if (prompt == "code" || prompt == "multi") pools["code+multi"][c].push_back(x);
        }
      }
    }
  }
  for (const char* pool : {"dev", "dev+", "code+multi"})
    for (size_t c = 0; c < cases.size(); ++c) print_row(cases[c].name, pool, pools[pool][c], cases[c].top1, cases[c].kl);
  for (size_t c = 0; c < cases.size(); ++c)
    for (const char* pool : {"p7", "p47", "p302", "p1000", "multi", "code"}) print_row(cases[c].name, pool, pools[pool][c], 0, 0);
  CHECK_EQ(pools["dev"][0].size(), 1018u);
  CHECK_EQ(pools["dev+"][0].size(), 1442u);
  CHECK_EQ(pools["code+multi"][0].size(), 193u);
}
}  // namespace

// The second round: formats chosen after the first table was seen, so its 1,018 positions are development
// data here. (a), (c) and (d) are the "V only" rows of that table, and must give them; (b) is new. "code+multi" are the
// prompts that were not in kv_quality_ranges; their first-round rows were seen too, and they are only 193 positions.
TEST(kv_quality_split_table) {
  only_when_asked();
  Harness h;
  const int G = static_cast<int>(h.cfg.kv_heads), d = static_cast<int>(h.cfg.head_dim);
  run_table(h, {{"a fp16+int8", stored<blocks::KvFp16Int8>(G, d), 98, 2e-3},
                {"b int8/16", stored<blocks::KvInt8g16>(G, d), 98, 2e-3},
                {"c fp16+int4", stored<blocks::KvFp16Int4>(G, d), 96, 1e-2},
                {"d fp16+nvfp4", stored<blocks::KvFp16Nvfp4>(G, d), 96, 1e-2}});
}

// The third round: one 4-bit, one NVFP4 and one key format, defined before this was run (blocks/kv_codecs_split.h). The
// same positions, so development data again.
TEST(kv_quality_third_table) {
  only_when_asked();
  Harness h;
  const int G = static_cast<int>(h.cfg.kv_heads), d = static_cast<int>(h.cfg.head_dim);
  std::vector<std::vector<float>> scales;
  for (int l = 0; l < static_cast<int>(h.cfg.layers); ++l) scales.push_back(h.pair_scales(l));
  const Codec plain = stored<blocks::KvInt8Pair>(G, d);
  const Codec pair = [&](float* x, int n, bool is_v, int g, int slot) {
    if (is_v) return plain(x, n, is_v, g, slot);
    const std::vector<float>& c = scales[static_cast<size_t>(h.layer_now)];
    for (int i = 0; i < n; ++i) x[i] = x[i] / c[static_cast<size_t>(i)];
    if (!plain(x, n, is_v, g, slot)) return false;
    for (int i = 0; i < n; ++i) x[i] = x[i] * c[static_cast<size_t>(i)];
    return true;
  };
  run_table(h, {{"e fp16+int4s", stored<blocks::KvFp16Int4s>(G, d), 96, 1e-2},
                {"f fp16+nvfp4s", stored<blocks::KvFp16Nvfp4s>(G, d), 96, 1e-2},
                {"g int8 pair", pair, 98, 2e-3}});
}
