// GPU tests of the vision encoder (src/vision), on device 0 of the visible devices:
//  - gemm_bf16 (every epilogue, ragged M) and attention against host references on random data;
//  - the encoder on the golden image against image.vision_out.npy / image.projector_out.npy;
//  - with TWOSTROKE_VISION_CPU_REF=1, also against the CPU reference after 0, 1 and 23 layers (this runs the
//    CPU reference in the test process: about 1 GB of host memory; do not set it for eGPU runs);
//  - timing of a 1280 x 720 image (printed; the target on the R9700 is < 150 ms).
// SKIP without a device, the model file (TWOSTROKE_2SW) or the golden files (TWOSTROKE_GOLDEN_DIR).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "backend/backend.h"
#include "core/env.h"
#include "core/test.h"
#include "core/timer.h"
#include "ref/compare.h"
#include "ref/io.h"
#include "vision/bf16.h"
#include "vision/encoder.h"
#include "vision/image.h"
#include "vision/preprocess.h"
#include "vision/vision_kernels.h"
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

struct Dev {
  std::unique_ptr<backend::Backend> be;
  std::unique_ptr<backend::Device> dev;
  std::unique_ptr<backend::Stream> stream;
  std::string skip;
};
Dev& dev() {
  static Dev d;
  static bool done = false;
  if (done) return d;
  done = true;
  auto be = backend::create_default_backend();
  if (!be.is_ok() || be.value()->device_count() < 1) {
    d.skip = "no device";
    return d;
  }
  d.be = std::move(be).value();
  auto dv = d.be->open_device(0);
  if (!dv.is_ok()) {
    d.skip = dv.status().to_string();
    return d;
  }
  d.dev = std::move(dv).value();
  auto s = d.dev->create_stream();
  if (!s.is_ok()) {
    d.skip = s.status().to_string();
    return d;
  }
  d.stream = std::move(s).value();
  return d;
}

struct Enc {
  std::unique_ptr<weights::WeightFile> file;
  weights::VisionTensors vt;
  std::unique_ptr<Encoder> enc;
  std::string skip;
};
Enc& enc() {
  Dev& d = dev();  // first: the device must outlive the encoder (statics are destroyed in reverse order)
  static Enc e;
  static bool done = false;
  if (done) return e;
  done = true;
  if (!d.skip.empty()) {
    e.skip = d.skip;
    return e;
  }
  if (!exists(model_path())) {
    e.skip = "no model file";
    return e;
  }
  e.file = std::make_unique<weights::WeightFile>();
  Status s = e.file->open(model_path());
  if (!s.is_ok()) {
    e.skip = s.to_string();
    return e;
  }
  auto vt = weights::bind_vision_tensors(*e.file);
  if (!vt.is_ok()) {
    e.skip = vt.status().to_string();
    return e;
  }
  e.vt = vt.value();
  Timer t;
  auto en = Encoder::create(*d.dev, *e.file);
  if (!en.is_ok()) {
    e.skip = en.status().to_string();
    return e;
  }
  e.enc = std::move(en).value();
  std::printf("  encoder created in %.2f s, %.0f MB of device memory\n", t.elapsed_s(), e.enc->device_bytes() / 1e6);
  return e;
}

uint32_t g_rng = 99;
float urand() {
  g_rng = g_rng * 1664525u + 1013904223u;
  return static_cast<float>(g_rng >> 8) / 16777216.0f;
}

std::vector<uint16_t> rand_bf16(size_t n, float lo, float hi) {
  std::vector<uint16_t> v(n);
  for (auto& x : v) x = f32_to_bf16(lo + (hi - lo) * urand());
  return v;
}

struct DevBuf {
  backend::Buffer b;
  template <typename T>
  T* p() const {
    return b.as<T>();
  }
};

DevBuf upload(const void* src, size_t bytes) {
  DevBuf d;
  auto r = dev().dev->alloc(std::max<size_t>(bytes, 256), backend::MemoryKind::kDevice);
  REQUIRE_OK(r.status());
  d.b = std::move(r).value();
  if (src && bytes) REQUIRE_OK(dev().dev->copy_to_device(d.b, 0, src, bytes));
  return d;
}

std::vector<uint16_t> download(const DevBuf& d, size_t n) {
  std::vector<uint16_t> v(n);
  REQUIRE_OK(dev().dev->copy_to_host(v.data(), d.b, 0, n * 2));
  return v;
}

std::vector<float> as_f32(const std::vector<uint16_t>& v) {
  std::vector<float> o(v.size());
  for (size_t i = 0; i < v.size(); ++i) o[i] = bf16_to_f32(v[i]);
  return o;
}

double gelu_d(double x) { return 0.5 * x * (1.0 + std::erf(x / std::sqrt(2.0))); }

std::vector<uint8_t> read_all(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

Image golden_image() {
  const std::vector<uint8_t> bytes = read_all(golden() + "/image.png");
  auto im = decode(Span<const uint8_t>(bytes.data(), bytes.size()));
  REQUIRE_OK(im.status());
  return std::move(im).value();
}

void print_stats(const char* what, const ref::TensorStats& s) { std::printf("  %-44s %s\n", what, ref::format_tensor_stats(s).c_str()); }

}  // namespace

TEST(vision_gpu_gemm_epilogues) {
  if (!dev().skip.empty()) SKIP(dev().skip);
  const int M = 300, N = 256, K = 96;
  const std::vector<uint16_t> x = rand_bf16(static_cast<size_t>(M) * K, -1, 1), w = rand_bf16(static_cast<size_t>(N) * K, -1, 1);
  const std::vector<uint16_t> bias = rand_bf16(N, -0.5f, 0.5f), gamma = rand_bf16(N, -2, 2), y0 = rand_bf16(static_cast<size_t>(M) * N, -4, 4);
  DevBuf dx = upload(x.data(), x.size() * 2), dw = upload(w.data(), w.size() * 2), db = upload(bias.data(), N * 2),
         dg = upload(gamma.data(), N * 2);
  std::vector<double> ref(static_cast<size_t>(M) * N);
  for (int i = 0; i < M; ++i)
    for (int j = 0; j < N; ++j) {
      double s = 0;
      for (int k = 0; k < K; ++k) s += static_cast<double>(bf16_to_f32(x[i * K + k])) * bf16_to_f32(w[j * K + k]);
      ref[static_cast<size_t>(i) * N + j] = s;
    }
  for (int e = 0; e <= 4; ++e) {
    DevBuf dy = upload(y0.data(), y0.size() * 2);
    kern::GemmArgs a;
    a.x = dx.p<uint16_t>();
    a.ldx = K;
    a.m = M;
    a.w = dw.p<uint16_t>();
    a.n = N;
    a.k = K;
    a.bias = db.p<uint16_t>();
    a.gamma = dg.p<uint16_t>();
    a.y = dy.p<uint16_t>();
    a.ldy = N;
    a.epi = static_cast<kern::Epi>(e);
    REQUIRE_OK(kern::gemm_bf16(*dev().stream, a));
    REQUIRE_OK(dev().stream->synchronize());
    const std::vector<uint16_t> y = download(dy, y0.size());
    int bad = 0;
    double worst = 0;
    for (int i = 0; i < M; ++i)
      for (int j = 0; j < N; ++j) {
        const size_t idx = static_cast<size_t>(i) * N + j;
        const double acc = ref[idx], b = bf16_to_f32(bias[j]);
        double want = 0;
        switch (e) {
          case 0: want = acc; break;
          case 1: want = acc + b; break;
          case 2: want = gelu_d(round_bf16(static_cast<float>(acc))); break;
          case 3: want = gelu_d(round_bf16(static_cast<float>(acc + b))); break;
          default: want = bf16_to_f32(y0[idx]) + round_bf16(bf16_to_f32(gamma[j]) * round_bf16(static_cast<float>(acc + b)));
        }
        const double got = bf16_to_f32(y[idx]);
        // one bf16 rounding of the result plus FP32 accumulation-order noise (and one intermediate rounding)
        const double tol = std::fabs(want) * (2.0 / 256) + 2e-3 * (e == 4 ? std::fabs(bf16_to_f32(gamma[j])) + 1 : 1);
        const double d = std::fabs(got - want);
        worst = std::max(worst, d);
        if (d > tol) ++bad;
      }
    std::printf("  epilogue %d: max |d| %.4g, %d of %d outside tolerance\n", e, worst, bad, M * N);
    CHECK_EQ(bad, 0);
  }
}

TEST(vision_gpu_attention) {
  if (!dev().skip.empty()) SKIP(dev().skip);
  for (int L : {5, 64, 150}) {
    const std::vector<uint16_t> qkv = rand_bf16(static_cast<size_t>(L) * 3072, -2, 2);
    DevBuf dq = upload(qkv.data(), qkv.size() * 2);
    DevBuf dout = upload(nullptr, static_cast<size_t>(L) * 1024 * 2);
    REQUIRE_OK(kern::attention(*dev().stream, dq.p<uint16_t>(), L, dout.p<uint16_t>()));
    REQUIRE_OK(dev().stream->synchronize());
    const std::vector<uint16_t> o = download(dout, static_cast<size_t>(L) * 1024);
    double worst = 0, scale = 0;
    for (int h = 0; h < 16; ++h)
      for (int s = 0; s < L; ++s) {
        std::vector<double> p(L);
        double mx = -1e300;
        for (int t = 0; t < L; ++t) {
          double d = 0;
          for (int e = 0; e < 64; ++e)
            d += static_cast<double>(bf16_to_f32(qkv[static_cast<size_t>(s) * 3072 + h * 64 + e])) *
                 bf16_to_f32(qkv[static_cast<size_t>(t) * 3072 + 1024 + h * 64 + e]);
          p[t] = d * 0.125;
          mx = std::max(mx, p[t]);
        }
        double sum = 0;
        for (int t = 0; t < L; ++t) sum += (p[t] = std::exp(p[t] - mx));
        for (int e = 0; e < 64; ++e) {
          double acc = 0;
          for (int t = 0; t < L; ++t) acc += p[t] * bf16_to_f32(qkv[static_cast<size_t>(t) * 3072 + 2048 + h * 64 + e]);
          acc /= sum;
          const double got = bf16_to_f32(o[static_cast<size_t>(s) * 1024 + h * 64 + e]);
          worst = std::max(worst, std::fabs(got - acc));
          scale = std::max(scale, std::fabs(acc));
        }
      }
    std::printf("  L=%d: max |d| %.4g (max |o| %.3g)\n", L, worst, scale);
    CHECK_LT(worst, 2e-2);
  }
}

TEST(vision_gpu_golden_image) {
  Enc& e = enc();
  if (!e.skip.empty()) SKIP(e.skip);
  const std::string vop = golden() + "/image.vision_out.npy", pop = golden() + "/image.projector_out.npy";
  if (!exists(vop) || !exists(pop) || !exists(golden() + "/image.png")) SKIP("golden image files not found");
  const Image im = golden_image();
  auto vo = ref::npy_load(vop);
  auto po = ref::npy_load(pop);
  REQUIRE_OK(vo.status());
  REQUIRE_OK(po.status());
  std::vector<uint16_t> tower, rows;
  REQUIRE_OK(e.enc->encode_debug(im, kVisLayers, &tower, &rows));
  const std::vector<float> tf = as_f32(tower), rf = as_f32(rows);
  REQUIRE(tf.size() == vo.value().f.size());
  REQUIRE(rf.size() == po.value().f.size());
  const ref::TensorStats st = ref::compare_tensor(vo.value().f.data(), tf.data(), static_cast<int64_t>(tf.size()));
  const ref::TensorStats sp = ref::compare_tensor(po.value().f.data(), rf.data(), static_cast<int64_t>(rf.size()));
  print_stats("GPU tower vs golden vision_out:", st);
  print_stats("GPU projector rows vs golden projector_out:", sp);
  CHECK_LT(st.rel_rms, 4e-2);
  CHECK_LT(sp.rel_rms, 4e-2);

  // encode() returns the same rows as encode_debug().
  std::vector<uint16_t> rows2;
  EncodeTiming tm;
  REQUIRE_OK(e.enc->encode(im, &rows2, &tm));
  CHECK(rows2 == rows);
  std::printf("  640x480 (192 tokens): upload %.2f ms, tower %.2f ms, projector %.2f ms, download %.2f ms, total %.2f ms\n",
              tm.upload_ms, tm.tower_ms, tm.projector_ms, tm.download_ms, tm.total_ms);

  if (env_bool("TWOSTROKE_VISION_CPU_REF", false)) {
    const std::vector<float> pv = pixel_values(im);
    const Grid g = image_grid(im.width, im.height);
    for (int layers : {0, 1, 23}) {
      RefTowerOptions o;
      o.layers = layers;
      const std::vector<float> r = ref_vision_tower(*e.file, e.vt, pv, g, o);
      std::vector<uint16_t> ours;
      REQUIRE_OK(e.enc->encode_debug(im, layers, &ours));
      const std::vector<float> of = as_f32(ours);
      const ref::TensorStats s = ref::compare_tensor(r.data(), of.data(), static_cast<int64_t>(r.size()));
      char what[64];
      std::snprintf(what, sizeof(what), "GPU vs CPU reference after %d layers:", layers);
      print_stats(what, s);
      if (layers == 0) CHECK_GT(static_cast<double>(s.exact) / s.n, 0.95);
      if (layers == 23) {
        const ref::TensorStats s2 = ref::compare_tensor(vo.value().f.data(), r.data(), static_cast<int64_t>(r.size()));
        print_stats("(CPU reference vs golden, for scale)", s2);
      }
    }
  }
}

TEST(vision_gpu_timing_1280x720) {
  Enc& e = enc();
  if (!e.skip.empty()) SKIP(e.skip);
  Image im;
  im.width = 1280;
  im.height = 720;
  im.rgb.resize(im.pixel_count() * 3);
  for (uint32_t y = 0; y < im.height; ++y)
    for (uint32_t x = 0; x < im.width; ++x)
      for (int c = 0; c < 3; ++c) im.rgb[3 * (static_cast<size_t>(y) * im.width + x) + c] = static_cast<uint8_t>((x * (c + 1) + y * (3 - c)) & 255);
  std::vector<uint16_t> rows;
  EncodeTiming tm;
  REQUIRE_OK(e.enc->encode(im, &rows, &tm));  // warm-up
  std::vector<double> totals, towers;
  for (int i = 0; i < 5; ++i) {
    rows.clear();
    REQUIRE_OK(e.enc->encode(im, &rows, &tm));
    totals.push_back(tm.total_ms);
    towers.push_back(tm.tower_ms + tm.projector_ms);
    std::printf("  1280x720 (576 tokens, L=2305): upload %.2f ms, tower %.2f ms, projector %.2f ms, download %.2f ms, total %.2f ms\n",
                tm.upload_ms, tm.tower_ms, tm.projector_ms, tm.download_ms, tm.total_ms);
  }
  std::sort(totals.begin(), totals.end());
  std::sort(towers.begin(), towers.end());
  std::printf("  median: tower + projector %.2f ms, encode() total %.2f ms\n", towers[2], totals[2]);
  CHECK_EQ(rows.size(), static_cast<size_t>(576) * kTextHidden);
  bool finite = true;
  for (uint16_t v : rows) finite = finite && std::isfinite(bf16_to_f32(v));
  CHECK(finite);
}

TEST(vision_gpu_limits_and_placeholders) {
  Enc& e = enc();
  if (!e.skip.empty()) SKIP(e.skip);
  Image big;
  big.width = 40 * 65;
  big.height = 40 * 64;  // 4160 tokens > 4096
  big.rgb.assign(big.pixel_count() * 3, 1);
  CHECK(e.enc->check(big).code() == StatusCode::kResourceExhausted);
  Image empty;
  CHECK(e.enc->check(empty).code() == StatusCode::kInvalidArgument);
  std::vector<uint16_t> rows;
  CHECK(e.enc->encode(big, &rows).code() == StatusCode::kResourceExhausted);

  CHECK_OK(check_placeholder_runs({1, kImageTokenId, kImageTokenId, 2, kImageTokenId, 3}, {2, 1}));
  CHECK(check_placeholder_runs({1, kImageTokenId, 2, kImageTokenId, kImageTokenId}, {2, 1}).code() == StatusCode::kInvalidArgument);
  CHECK(check_placeholder_runs({1, kImageTokenId, 2}, {2}).code() == StatusCode::kInvalidArgument);
  CHECK(check_placeholder_runs({1, kImageTokenId, 2}, {}).code() == StatusCode::kInvalidArgument);
  CHECK_OK(check_placeholder_runs({1, 2}, {}));

  // Two small images in one prompt: rows concatenated in image order, each equal to its own encode.
  Image a, b;
  a.width = 80;
  a.height = 40;
  b.width = 40;
  b.height = 120;
  a.rgb.assign(a.pixel_count() * 3, 30);
  b.rgb.assign(b.pixel_count() * 3, 200);
  std::vector<int32_t> prompt = {7, kImageTokenId, kImageTokenId, 9, kImageTokenId, kImageTokenId, kImageTokenId, 11};
  std::vector<uint16_t> all, ra, rb;
  REQUIRE_OK(image_features_for_prompt(*e.enc, prompt, {a, b}, &all));
  REQUIRE_OK(e.enc->encode(a, &ra));
  REQUIRE_OK(e.enc->encode(b, &rb));
  CHECK_EQ(all.size(), static_cast<size_t>(5) * kTextHidden);
  ra.insert(ra.end(), rb.begin(), rb.end());
  CHECK(all == ra);
}

// Padded and non-square grids (bottom / right padding in build_patches, the position resample on unequal axes,
// RoPE positions with R != C) against the CPU reference. Small images: the CPU side stays well under 100 MB.
TEST(vision_gpu_padded_grids_vs_cpu_ref) {
  Enc& e = enc();
  if (!e.skip.empty()) SKIP(e.skip);
  struct Case {
    uint32_t w, h;
  } cases[] = {{41, 39}, {300, 130}, {130, 300}, {57, 203}};
  for (const Case& c : cases) {
    Image im;
    im.width = c.w;
    im.height = c.h;
    im.rgb.resize(im.pixel_count() * 3);
    for (auto& v : im.rgb) v = static_cast<uint8_t>(urand() * 256.0f);
    const Grid g = image_grid(im.width, im.height);
    const std::vector<float> pv = pixel_values(im);
    for (int layers : {0, 1, 23}) {
      RefTowerOptions o;
      o.layers = layers;
      const std::vector<float> r = ref_vision_tower(*e.file, e.vt, pv, g, o);
      std::vector<uint16_t> ours, rows;
      REQUIRE_OK(e.enc->encode_debug(im, layers, &ours, layers == kVisLayers ? &rows : nullptr));
      const std::vector<float> of = as_f32(ours);
      REQUIRE(of.size() == r.size());
      const ref::TensorStats s = ref::compare_tensor(r.data(), of.data(), static_cast<int64_t>(r.size()));
      char what[80];
      std::snprintf(what, sizeof(what), "%ux%u (grid %dx%d) after %d layers:", c.w, c.h, g.rows, g.cols, layers);
      print_stats(what, s);
      if (layers == 0) CHECK_GT(static_cast<double>(s.exact) / s.n, 0.95);
      if (layers == 1) CHECK_LT(s.rel_rms, 1e-2);
      if (layers == kVisLayers) {
        CHECK_LT(s.rel_rms, 5e-2);
        const std::vector<float> pr = ref_projector(*e.file, e.vt, r, g);
        const std::vector<float> rf = as_f32(rows);
        REQUIRE(rf.size() == pr.size());
        const ref::TensorStats sp = ref::compare_tensor(pr.data(), rf.data(), static_cast<int64_t>(pr.size()));
        print_stats("  projector rows:", sp);
        CHECK_LT(sp.rel_rms, 5e-2);
      }
    }
  }
}
