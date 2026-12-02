// Tests for the CPU reference forward (src/ref/). The unit tests need no data; the golden smoke
// tests need the checkpoint (TWOSTROKE_MODEL_DIR, default /srv/models/inkling2-mini-hf) and the
// golden dumps (TWOSTROKE_GOLDEN_DIR, default ~/runs/2stroke-ref/golden) and SKIP without them.
#include <sys/stat.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "core/test.h"
#include "ref/compare.h"
#include "ref/gemm.h"
#include "ref/io.h"
#include "ref/model.h"
#include "ref/numeric.h"

using namespace ts::ref;

namespace {

bool file_exists(const std::string& p) {
  struct stat st;
  return stat(p.c_str(), &st) == 0;
}

std::string model_dir() {
  const char* e = std::getenv("TWOSTROKE_MODEL_DIR");
  return e ? e : "/srv/models/inkling2-mini-hf";
}

std::string golden_dir() {
  const char* e = std::getenv("TWOSTROKE_GOLDEN_DIR");
  if (e) return e;
  const char* h = std::getenv("HOME");
  return std::string(h ? h : "") + "/runs/2stroke-ref/golden";
}

std::string tmp_path(const char* name) {
  return std::string("/tmp/twostroke_ref_test_") + std::to_string(getpid()) + "_" + name;
}

}  // namespace

TEST(ref_bf16_round_nearest_even) {
  CHECK_EQ(float_to_bf16(1.0f), 0x3f80);
  // 1 + 2^-8 is exactly half way between 1 and 1 + 2^-7: ties to even (1.0).
  CHECK_EQ(float_to_bf16(1.0f + std::ldexp(1.0f, -8)), 0x3f80);
  // 1 + 3 * 2^-8 is half way between 1 + 2^-7 (odd) and 1 + 2^-6 (even): rounds up.
  CHECK_EQ(float_to_bf16(1.0f + 3 * std::ldexp(1.0f, -8)), 0x3f82);
  CHECK_EQ(float_to_bf16(1.0f + std::ldexp(1.0f, -8) + std::ldexp(1.0f, -20)), 0x3f81);
  CHECK_EQ(float_to_bf16(-2.0f), 0xc000);
  CHECK(std::isnan(bf16_to_float(float_to_bf16(NAN))));
  CHECK_EQ(bf(3.0e38f), bf16_to_float(float_to_bf16(3.0e38f)));
}

TEST(ref_fp8_and_fp4_codes) {
  CHECK_EQ(e4m3_to_float(0x38), 1.0f);    // e = 7, m = 0
  CHECK_EQ(e4m3_to_float(0x7e), 448.0f);  // max finite
  CHECK(std::isnan(e4m3_to_float(0x7f)));
  CHECK_EQ(e4m3_to_float(0x01), std::ldexp(1.0f, -9));  // smallest subnormal
  CHECK_EQ(e4m3_to_float(0xb8), -1.0f);
  CHECK_EQ(e2m1_to_float(7), 6.0f);
  CHECK_EQ(e2m1_to_float(9), -0.5f);
  CHECK_EQ(e2m1_to_float(8), 0.0f);
  CHECK_EQ(ue8m0_to_float(127), 1.0f);
  CHECK_EQ(ue8m0_to_float(120), std::ldexp(1.0f, -7));
}

TEST(ref_matmul_matches_double) {
  const int64_t M = 7, N = 70, K = 96;
  std::vector<float> A(M * K), W(N * K), C(M * N);
  uint32_t s = 1;
  auto rnd = [&] {
    s = s * 1664525u + 1013904223u;
    return static_cast<float>((s >> 8) % 2001) / 1000.0f - 1.0f;
  };
  for (float& x : A) x = rnd();
  for (float& x : W) x = rnd();
  F32Rows w(W.data(), N, K);
  matmul(A.data(), M, w, C.data(), Pool::global());
  std::vector<float> C2(M * N);
  matmul_serial(A.data(), M, w, C2.data());
  for (int64_t i = 0; i < M; ++i)
    for (int64_t j = 0; j < N; ++j) {
      double ref = 0;
      for (int64_t k = 0; k < K; ++k) ref += static_cast<double>(A[i * K + k]) * W[j * K + k];
      CHECK_NEAR(C[i * N + j], ref, 1e-4);
      CHECK_EQ(C[i * N + j], C2[i * N + j]);  // same order serial and parallel
    }
}

TEST(ref_static_conv_taps_and_history) {
  // Width 1, taps (w0..w3) = (1, 2, 3, 4): tap 3 multiplies the current token.
  const float w[4] = {1, 2, 3, 4};
  std::vector<float> hist(3, 0.0f);
  Mat z(5, 1);
  for (int t = 0; t < 5; ++t) z.row(t)[0] = static_cast<float>(t + 1);
  Mat one = static_conv(z, w, hist);
  // t = 4: y = 1*z1 + 2*z2 + 3*z3 + 4*z4 = 2 + 6 + 12 + 20 = 40; out = (40 + 5) / sqrt(5).
  CHECK_EQ(one.row(4)[0], bf(45.0f / static_cast<float>(2.23606797749979)));
  // t = 0: only the current token.
  CHECK_EQ(one.row(0)[0], bf(5.0f / static_cast<float>(2.23606797749979)));
  // Split run: the same outputs through the history.
  std::vector<float> h2(3, 0.0f);
  Mat a(2, 1), b(3, 1);
  for (int t = 0; t < 2; ++t) a.row(t)[0] = z.row(t)[0];
  for (int t = 0; t < 3; ++t) b.row(t)[0] = z.row(t + 2)[0];
  Mat oa = static_conv(a, w, h2);
  Mat ob = static_conv(b, w, h2);
  CHECK_EQ(oa.row(1)[0], one.row(1)[0]);
  for (int t = 0; t < 3; ++t) CHECK_EQ(ob.row(t)[0], one.row(t + 2)[0]);
}

TEST(ref_tau) {
  CHECK_EQ(log_scale_tau(0), 1.0f);
  CHECK_EQ(log_scale_tau(8191), 1.0f);
  CHECK_NEAR(log_scale_tau(16383), 1.0 + 0.1 * std::log(2.0), 1e-6);
}

TEST(ref_visit_table) {
  CHECK_EQ(visit_info(5).slot, 5);
  CHECK_EQ(visit_info(18).layer, 6);
  CHECK_EQ(visit_info(18).slot, 24);
  CHECK_EQ(visit_info(41).layer, 17);
  CHECK_EQ(visit_info(41).slot, 47);
  CHECK_EQ(visit_info(42).layer, 18);
  CHECK_EQ(visit_info(42).slot, 18);
}

TEST(ref_npy_roundtrip) {
  const std::string p = tmp_path("a.npy");
  std::vector<float> d = {1, 2, 3, 4, 5, 6};
  CHECK_OK(npy_save_f32(p, {2, 3}, d.data()));
  auto r = npy_load(p);
  REQUIRE(r.is_ok());
  CHECK_EQ(r->shape.size(), 2u);
  CHECK_EQ(r->shape[1], 3);
  CHECK_EQ(r->f[5], 6.0f);
  auto row = npy_load_rows(p, 1, 1);
  REQUIRE(row.is_ok());
  CHECK_EQ(row->f[0], 4.0f);
  std::remove(p.c_str());
}

TEST(ref_safetensors_reader) {
  const std::string p = tmp_path("t.safetensors");
  const std::string hdr = R"({"__metadata__":{"format":"pt"},"a":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]},"b":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}})";
  FILE* f = std::fopen(p.c_str(), "wb");
  REQUIRE(f != nullptr);
  uint64_t n = hdr.size();
  std::fwrite(&n, 8, 1, f);
  std::fwrite(hdr.data(), 1, hdr.size(), f);
  uint16_t a[2] = {0x3f80, 0x4000};
  float b = 2.5f;
  std::fwrite(a, 2, 2, f);
  std::fwrite(&b, 4, 1, f);
  std::fclose(f);
  SafetensorsFile st;
  CHECK_OK(st.open(p));
  const TensorView* ta = st.find("a");
  REQUIRE(ta != nullptr);
  CHECK_EQ(ta->dtype, std::string("BF16"));
  uint16_t a1;  // the data starts at 8 + header size: not 2-byte aligned here
  std::memcpy(&a1, static_cast<const uint8_t*>(ta->data) + 2, 2);
  CHECK_EQ(bf16_to_float(a1), 2.0f);
  const TensorView* tb = st.find("b");
  REQUIRE(tb != nullptr);
  float bv;
  std::memcpy(&bv, tb->data, 4);
  CHECK_EQ(bv, 2.5f);
  std::remove(p.c_str());
}

TEST(ref_compare_logits_identity) {
  std::vector<float> a = {1, 2, 3, 0, 0, 5};
  LogitStats s = compare_logits(a.data(), a.data(), 2, 3);
  CHECK_EQ(s.top1_agree, 2);
  CHECK_EQ(s.max_kl, 0.0);
  std::vector<float> b = {1, 2, 3, 6, 0, 5};
  LogitStats s2 = compare_logits(a.data(), b.data(), 2, 3);
  CHECK_EQ(s2.top1_agree, 1);
  CHECK(s2.max_kl > 0.0);
}

// Golden smoke: the normed embedding is bit-exact, and teacher-forced visits 0 and 5 (local and
// global) and 18 (first gated visit) are within a few bf16 ulps of the dumps.
TEST(ref_golden_story_smoke) {
  const std::string g = golden_dir();
  if (!file_exists(model_dir() + "/model-00001-of-00001.safetensors")) SKIP("no checkpoint");
  if (!file_exists(g + "/story.visit_in.npy")) SKIP("no golden dumps");
  Model m;
  CHECK_OK(m.load(model_dir()));
  auto ids = npy_load(g + "/story.ids.npy");
  REQUIRE(ids.is_ok());
  const int64_t n = static_cast<int64_t>(ids->i.size());
  Mat e = m.embed(ids->i);
  auto vin0 = npy_load_rows(g + "/story.visit_in.npy", 0, 1);
  REQUIRE(vin0.is_ok());
  TensorStats es = compare_tensor(vin0->f.data(), e.data(), n * kD);
  CHECK_EQ(es.exact, es.n);
  struct Case {
    int visit, block_offset, n_blocks;
  } cases[] = {{0, 0, 0}, {5, 4, 1}, {18, 30, 1}};
  for (const Case& c : cases) {
    auto xin = npy_load_rows(g + "/story.visit_in.npy", c.visit, 1);
    auto xout = npy_load_rows(g + "/story.visit_out.npy", c.visit, 1);
    REQUIRE(xin.is_ok() && xout.is_ok());
    Mat x(n, kD);
    x.v = xin->f;
    std::vector<Mat> blocks;
    for (int b = 0; b < c.n_blocks; ++b) {
      auto bl = npy_load_rows(g + "/story.visit_blocks.npy", c.block_offset + b, 1);
      REQUIRE(bl.is_ok());
      Mat bm(n, kD);
      bm.v = bl->f;
      blocks.push_back(bm);
    }
    Mat msg;
    if (c.visit >= 18) {
      auto mm = npy_load_rows(g + "/story.messages.npy", c.visit - 18, 1);
      REQUIRE(mm.is_ok());
      msg = Mat(n, 4 * kD);
      msg.v = mm->f;
    }
    Cache cache;
    Mat out = m.run_visit(c.visit, cache, x, blocks, c.visit >= 18 ? &msg : nullptr);
    TensorStats s = compare_tensor(xout->f.data(), out.data(), n * kD);
    std::printf("  visit %d: %s\n", c.visit, format_tensor_stats(s).c_str());
    CHECK(s.rel_rms < 1e-2);
  }
}
