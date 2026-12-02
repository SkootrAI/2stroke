// Host tests for the preprocessing and the bit-specified tables (src/vision/preprocess.cpp), and golden
// checks (SKIP when the files are absent):
//  - image.png decoded and preprocessed equals image.pixel_values.npy bit for bit;
//  - the vision tensors of the .2sw bind (422 tensors);
//  - the CPU reference tower / projector against image.vision_out.npy / image.projector_out.npy.
// TWOSTROKE_GOLDEN_DIR (no default), TWOSTROKE_2SW (default
// /srv/models/2stroke/inkling2-mini.2sw).
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "core/env.h"
#include "core/test.h"
#include "core/timer.h"
#include "ref/compare.h"
#include "ref/io.h"
#include "vision/bf16.h"
#include "vision/image.h"
#include "vision/preprocess.h"
#include "vision/vision_ref.h"
#include "weights/file.h"
#include "weights/vision_weights.h"

using namespace ts;
using namespace ts::vision;

namespace {

std::string golden() { return env_string("TWOSTROKE_GOLDEN_DIR", ""); }
std::string model_path() { return env_string("TWOSTROKE_2SW", "/srv/models/2stroke/inkling2-mini.2sw"); }

bool exists(const std::string& p) {
  std::ifstream f(p);
  return f.good();
}

std::vector<uint8_t> read_all(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

uint32_t bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

}  // namespace

TEST(vision_grid) {
  CHECK_EQ(image_grid(640, 480).rows, 12);
  CHECK_EQ(image_grid(640, 480).cols, 16);
  CHECK_EQ(image_grid(1280, 720).tokens(), 576);
  CHECK_EQ(image_grid(1280, 720).seq(), 2305);
  CHECK_EQ(image_grid(300, 1200).tokens(), 240);
  const Grid g = image_grid(41, 39);
  CHECK_EQ(g.rows, 1);
  CHECK_EQ(g.cols, 2);
  CHECK_EQ(g.seq(), 9);
  CHECK_EQ(image_grid(40, 40).seq(), 5);
}

TEST(vision_normalize_exact) {
  for (int v = 0; v < 256; ++v) {
    const float want = (static_cast<float>(v) - 127.5f) / 127.5f;
    CHECK_EQ(bits(normalize_pixel(v)), bits(want));
  }
  CHECK_EQ(bits(normalize_pixel(-1)), bits(-1.0078431367874146f));
  CHECK_EQ(bits(normalize_pixel(0)), bits(-1.0f));
  CHECK_EQ(bits(normalize_pixel(255)), bits(1.0f));
  const uint16_t* t = normalized_bf16_table();
  for (int v = -1; v < 256; ++v) CHECK_EQ(t[v + 1], f32_to_bf16(normalize_pixel(v)));
}

TEST(vision_pixel_values_pad_bottom_right) {
  Image im;
  im.width = 41;
  im.height = 39;
  im.rgb.assign(41 * 39 * 3, 0);
  for (size_t i = 0; i < im.rgb.size(); ++i) im.rgb[i] = static_cast<uint8_t>(i * 7);
  const std::vector<float> pv = pixel_values(im);
  REQUIRE(pv.size() == 2u * 40 * 40 * 3);
  const float pad = normalize_pixel(-1);
  for (int cell = 0; cell < 2; ++cell)
    for (int y = 0; y < 40; ++y)
      for (int x = 0; x < 40; ++x)
        for (int c = 0; c < 3; ++c) {
          const int gx = cell * 40 + x;
          const float got = pv[((static_cast<size_t>(cell) * 40 + y) * 40 + x) * 3 + c];
          if (y >= 39 || gx >= 41) {
            CHECK_EQ(bits(got), bits(pad));
          } else {
            CHECK_EQ(bits(got), bits(normalize_pixel(im.rgb[3 * (static_cast<size_t>(y) * 41 + gx) + c])));
          }
        }
}

TEST(vision_patch_order) {
  // C = 3: n = 0..3 are the 2x2 sub-patches of cell (0,0); n = 4 starts cell (0,1); n = 12 starts row 1.
  int py, px;
  patch_coord(0, 3, &py, &px);
  CHECK(py == 0 && px == 0);
  patch_coord(1, 3, &py, &px);
  CHECK(py == 0 && px == 1);
  patch_coord(2, 3, &py, &px);
  CHECK(py == 1 && px == 0);
  patch_coord(3, 3, &py, &px);
  CHECK(py == 1 && px == 1);
  patch_coord(4, 3, &py, &px);
  CHECK(py == 0 && px == 2);
  patch_coord(12, 3, &py, &px);
  CHECK(py == 2 && px == 0);
}

TEST(vision_position_resample_spec_checks) {
  // Patch grid 2x2.
  const std::vector<AxisTaps> a = position_axis(2);
  const int want[4][4] = {{231, 232, 263, 264}, {247, 248, 279, 280}, {743, 744, 775, 776}, {759, 760, 791, 792}};
  for (int n = 0; n < 4; ++n) {
    int py, px;
    patch_coord(n, 1, &py, &px);
    int rows[4];
    float w[4];
    position_terms(a[py], a[px], rows, w);
    for (int k = 0; k < 4; ++k) {
      CHECK_EQ(rows[k], want[n][k]);
      CHECK_EQ(bits(w[k]), bits(0.25f));
    }
  }
  // Patch grid 104x104, patch (0,0): s = -0.34615386, all rows 0, the listed weights.
  const std::vector<AxisTaps> b = position_axis(104);
  int rows[4];
  float w[4];
  position_terms(b[0], b[0], rows, w);
  for (int k = 0; k < 4; ++k) CHECK_EQ(rows[k], 0);
  CHECK_NEAR(w[0], 0.11982249, 1e-7);
  CHECK_NEAR(w[1], 0.22633137, 1e-7);
  CHECK_NEAR(w[2], 0.22633137, 1e-7);
  CHECK_NEAR(w[3], 0.42751479, 1e-7);
  // Same grid as the table: identity resample (weight 1 on the row itself, 0 on the neighbour).
  const std::vector<AxisTaps> c = position_axis(32);
  for (int o = 0; o < 32; ++o) {
    CHECK_EQ(c[o].t0, o);
    CHECK_EQ(bits(c[o].w0), bits(1.0f));
    CHECK_EQ(bits(c[o].w1), bits(0.0f));
  }
}

TEST(vision_rope_tables) {
  std::vector<float> cs, sn;
  rope_tables(10, &cs, &sn);
  CHECK_EQ(bits(cs[0]), bits(1.0f));
  CHECK_EQ(bits(sn[0]), bits(0.0f));
  CHECK_NEAR(cs[16 * 3 + 0], std::cos(3.0), 1e-7);
  CHECK_NEAR(sn[16 * 7 + 4], std::sin(7.0f * 0.10000000149011612f), 1e-7);
}

TEST(vision_gelu) {
  CHECK_EQ(bits(gelu_f32(0.0f)), bits(0.0f));
  CHECK_NEAR(gelu_f32(1.0f), 0.8413447460685429, 1e-6);
  CHECK_NEAR(gelu_f32(-3.0f), -0.0040496, 1e-6);
}

// ---- golden ------------------------------------------------------------------------------------------

TEST(vision_golden_pixel_values) {
  const std::string png = golden() + "/image.png", npy = golden() + "/image.pixel_values.npy";
  if (!exists(png) || !exists(npy)) SKIP("golden image files not found");
  const std::vector<uint8_t> bytes = read_all(png);
  auto img = decode(Span<const uint8_t>(bytes.data(), bytes.size()));
  REQUIRE_OK(img.status());
  CHECK_EQ(img.value().width, 640u);
  CHECK_EQ(img.value().height, 480u);
  const std::vector<float> pv = pixel_values(img.value());
  auto g = ref::npy_load(npy);
  REQUIRE_OK(g.status());
  REQUIRE(g.value().f.size() == pv.size());
  size_t diff = 0;
  for (size_t i = 0; i < pv.size(); ++i) diff += bits(pv[i]) != bits(g.value().f[i]);
  CHECK_EQ(diff, 0u);
}

TEST(vision_bind_model_tensors) {
  if (!exists(model_path())) SKIP("model file not found");
  weights::WeightFile f;
  REQUIRE_OK(f.open(model_path()));
  auto v = weights::bind_vision_tensors(f);
  REQUIRE_OK(v.status());
  CHECK_EQ(v.value().count, 422u);
  CHECK_EQ(v.value().layers.size(), 23u);
  CHECK_GT(v.value().end, v.value().begin);
  std::printf("  vision range: %.1f MB at data offset %llu\n", (v.value().end - v.value().begin) / 1e6,
              static_cast<unsigned long long>(v.value().begin));
}

// The CPU reference (full 23 layers, 769 tokens) against the golden encoder output and projector rows.
// The golden run used a fused attention backend, so this is a tolerance check.
TEST(vision_golden_cpu_reference) {
  const std::string pvp = golden() + "/image.pixel_values.npy", vop = golden() + "/image.vision_out.npy",
                    pop = golden() + "/image.projector_out.npy";
  if (!exists(model_path()) || !exists(pvp) || !exists(vop) || !exists(pop)) SKIP("model or golden files not found");
  weights::WeightFile f;
  REQUIRE_OK(f.open(model_path()));
  auto vt = weights::bind_vision_tensors(f);
  REQUIRE_OK(vt.status());
  auto pv = ref::npy_load(pvp);
  auto vo = ref::npy_load(vop);
  auto po = ref::npy_load(pop);
  REQUIRE_OK(pv.status());
  REQUIRE_OK(vo.status());
  REQUIRE_OK(po.status());
  const Grid g = image_grid(640, 480);
  Timer t;
  const std::vector<float> ours = ref_vision_tower(f, vt.value(), pv.value().f, g);
  const double tower_s = t.elapsed_s();
  REQUIRE(ours.size() == vo.value().f.size());
  const ref::TensorStats st = ref::compare_tensor(vo.value().f.data(), ours.data(), static_cast<int64_t>(ours.size()));
  std::printf("  CPU tower (%.1f s) vs golden vision_out: %s\n", tower_s, ref::format_tensor_stats(st).c_str());
  const std::vector<float> pj_g = ref_projector(f, vt.value(), vo.value().f, g);
  const ref::TensorStats sp = ref::compare_tensor(po.value().f.data(), pj_g.data(), static_cast<int64_t>(pj_g.size()));
  std::printf("  CPU projector on golden vision_out vs golden projector_out: %s\n", ref::format_tensor_stats(sp).c_str());
  const std::vector<float> pj = ref_projector(f, vt.value(), ours, g);
  const ref::TensorStats s2 = ref::compare_tensor(po.value().f.data(), pj.data(), static_cast<int64_t>(pj.size()));
  std::printf("  CPU tower + projector vs golden projector_out: %s\n", ref::format_tensor_stats(s2).c_str());
  // For the end-to-end control (test_vision_e2e.cpp, TWOSTROKE_VISION_EXTRA_ROWS): the CPU reference's rows.
  const std::string save = env_string("TWOSTROKE_VISION_SAVE_REF_ROWS", "");
  if (!save.empty()) CHECK_OK(ref::npy_save_f32(save, {g.tokens(), kTextHidden}, pj.data()));
  // Measured: tower 2.45e-2 (10.7% bit-exact), projector alone 1.4e-4 (99.6% exact), both 2.2e-2. A layout
  // error is far larger (RoPE height-first: 0.88; vision_experiment_ref_variants).
  CHECK_LT(st.rel_rms, 3.5e-2);
  CHECK_LT(sp.rel_rms, 1e-3);
  CHECK_LT(s2.rel_rms, 3.5e-2);
}

// Parity experiments on the CPU reference (rounding variants); prints the distance of each
// variant to the golden encoder output. Opt-in: run with the filter vision_experiment_*.
TEST(vision_experiment_ref_variants) {
  if (!env_bool("TWOSTROKE_VISION_EXPERIMENTS", false)) SKIP("set TWOSTROKE_VISION_EXPERIMENTS=1");
  const std::string pvp = golden() + "/image.pixel_values.npy", vop = golden() + "/image.vision_out.npy";
  if (!exists(model_path()) || !exists(pvp) || !exists(vop)) SKIP("model or golden files not found");
  weights::WeightFile f;
  REQUIRE_OK(f.open(model_path()));
  auto vt = weights::bind_vision_tensors(f);
  REQUIRE_OK(vt.status());
  auto pv = ref::npy_load(pvp);
  auto vo = ref::npy_load(vop);
  REQUIRE_OK(pv.status());
  REQUIRE_OK(vo.status());
  const Grid g = image_grid(640, 480);
  struct V {
    const char* name;
    RefTowerOptions o;
  };
  std::vector<V> vs(5);
  vs[0].name = "spec (fp32 scores and probs)";
  vs[1].name = "rope height first";
  vs[1].o.rope_height_first = true;
  vs[2].name = "bf16 scores";
  vs[2].o.round_scores_bf16 = true;
  vs[3].name = "bf16 probs";
  vs[3].o.round_probs_bf16 = true;
  vs[4].name = "bf16 scores + probs";
  vs[4].o.round_scores_bf16 = vs[4].o.round_probs_bf16 = true;
  for (const V& v : vs) {
    const std::vector<float> ours = ref_vision_tower(f, vt.value(), pv.value().f, g, v.o);
    const ref::TensorStats st = ref::compare_tensor(vo.value().f.data(), ours.data(), static_cast<int64_t>(ours.size()));
    std::printf("  %-32s %s\n", v.name, ref::format_tensor_stats(st).c_str());
  }
}
