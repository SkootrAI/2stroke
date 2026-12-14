// GPU tests of the dense kernels against the CPU float references (kernels/dense/dense_format.h).
// Every test runs on each visible device. Run under flock /tmp/2stroke-gpu<N>.lock.
//
// Tolerances. The reference uses the same dequantized weights (q * scale rounded to float once;
// the kernels compute the same values, or exact int8 sums scaled per group in the WMMA kernels)
// and the same dtype-rounded inputs, in double. So the kernels differ only by FP32 rounding in a different summation order plus the
// epilogue's float math. For a sum of K products, the FP32 error is at most about K * 2^-24 * S
// (S = sum |w x|) and typically sqrt(K) * 2^-24 * S, i.e. ~3e-6 S for K = 4608. We allow
// 1e-5 * S * (1 + |y|) (the (1 + |y|) covers GLU products and activations whose derivatives can
// exceed 1) plus one ulp of the output dtype. A wrong scale, group, row or column gives errors of
// order S / sqrt(K) >= 1.5e-2 S, three orders of magnitude above the tolerance.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "backend/backend.h"
#include "core/test.h"
#include "kernels/dense/dense.h"

using namespace ts::backend;
using namespace ts::kernels::dense;

namespace {

Backend* backend_or_null() {
  static auto backend = create_default_backend();
  return backend.is_ok() ? backend->get() : nullptr;
}

void for_each_device(const std::function<void(Device&, Stream&)>& fn) {
  Backend* b = backend_or_null();
  if (!b) SKIP("no GPU backend");
  for (int i = 0; i < b->device_count(); ++i) {
    auto dev = b->open_device(i);
    REQUIRE_OK(dev);
    auto stream = (*dev)->create_stream();
    REQUIRE_OK(stream);
    fn(**dev, **stream);
  }
}

Buffer upload(Device& d, const void* src, size_t bytes) {
  auto buf = d.alloc(bytes);
  if (!buf.is_ok()) throw std::runtime_error(buf.status().to_string());
  ts::Status st = d.copy_to_device(*buf, 0, src, bytes);
  if (!st.is_ok()) throw std::runtime_error(st.to_string());
  return std::move(*buf);
}

// Host values rounded to dtype t, as raw bytes in that dtype.
std::vector<uint8_t> encode(DType t, std::vector<float>& values) {
  std::vector<uint8_t> raw(values.size() * dtype_size(t));
  for (size_t i = 0; i < values.size(); ++i) {
    values[i] = round_to(t, values[i]);
    store_as(t, raw.data(), i, values[i]);
  }
  return raw;
}

std::vector<float> download(Device& d, const Buffer& b, DType t, size_t count) {
  std::vector<uint8_t> raw(count * dtype_size(t));
  ts::Status st = d.copy_to_host(raw.data(), b, 0, raw.size());
  if (!st.is_ok()) throw std::runtime_error(st.to_string());
  std::vector<float> out(count);
  for (size_t i = 0; i < count; ++i) out[i] = load_as(t, raw.data(), i);
  return out;
}

std::vector<float> random_values(size_t count, uint64_t seed, double scale) {
  Rng rng(seed);
  std::vector<float> v(count);
  for (auto& x : v) x = static_cast<float>(scale * rng.normal());
  return v;
}

double ulp_rel(DType t) { return t == DType::kF32 ? 0.0 : t == DType::kF16 ? 1.0 / 1024 : 1.0 / 128; }

// Compares got[b][n] with ref[b][n] for b < batch, n < n_out; ld = leading dimension of both.
int count_mismatches(const std::vector<float>& got, const std::vector<float>& ref, const std::vector<double>& asum,
                     int batch, int n_out, int ld, DType y_type, double alpha, const std::string& label) {
  int bad = 0;
  for (int b = 0; b < batch; ++b)
    for (int n = 0; n < n_out; ++n) {
      const double r = ref[static_cast<size_t>(b) * ld + n];
      const double g = got[static_cast<size_t>(b) * ld + n];
      const double tol = 1e-5 * std::fabs(alpha) * asum[static_cast<size_t>(b) * n_out + n] * (1.0 + std::fabs(r)) +
                         1e-6 + ulp_rel(y_type) * std::fabs(r);
      if (!(std::fabs(g - r) <= tol)) {
        if (bad < 5)
          std::fprintf(stderr, "    %s: b=%d n=%d got %.9g want %.9g (tol %.3g)\n", label.c_str(), b, n, g, r, tol);
        ++bad;
      }
    }
  return bad;
}

struct HostWeight {
  WeightType type = WeightType::kQ8;
  int n = 0, k = 0, group = kDefaultGroup;
  HostQ8Weights q8;
  HostQ6Weights q6;
  std::vector<float> f;  // the dequantized / rounded float weights the reference uses
  std::vector<uint8_t> raw;  // bf16 / f32 data
};

HostWeight make_weight(WeightType type, int n, int k, int group, uint64_t seed) {
  HostWeight hw;
  hw.type = type;
  hw.n = n;
  hw.k = k;
  hw.group = group;
  std::vector<float> w = random_values(static_cast<size_t>(n) * k, seed, 0.05);
  if (type == WeightType::kQ8) {
    auto q = quantize_q8(w.data(), n, k, group, QuantMethod::kMinMse, 4);
    if (!q.is_ok()) throw std::runtime_error(q.status().to_string());
    hw.q8 = std::move(*q);
    hw.f = hw.q8.dequantize();
  } else if (type == WeightType::kQ6) {
    auto q = quantize_q6(w.data(), n, k, QuantMethod::kMinMse, 4);
    if (!q.is_ok()) throw std::runtime_error(q.status().to_string());
    hw.q6 = std::move(*q);
    hw.f = hw.q6.dequantize();
  } else {
    hw.raw = encode(type == WeightType::kBF16 ? DType::kBF16 : DType::kF32, w);
    hw.f = w;
  }
  return hw;
}

struct DeviceWeight {
  Buffer data, scales;
  DenseWeights view;
};

DeviceWeight to_device(Device& d, const HostWeight& hw) {
  DeviceWeight dw;
  dw.view.type = hw.type;
  dw.view.n = hw.n;
  dw.view.k = hw.k;
  dw.view.group = hw.group;
  if (hw.type == WeightType::kQ8) {
    dw.data = upload(d, hw.q8.q.data(), hw.q8.q.size());
    dw.scales = upload(d, hw.q8.scales.data(), hw.q8.scales.size() * sizeof(float));
    dw.view.scales = dw.scales.as<float>();
  } else if (hw.type == WeightType::kQ6) {
    dw.data = upload(d, hw.q6.data.data(), hw.q6.data.size());
    dw.scales = upload(d, hw.q6.scales.data(), hw.q6.scales.size() * sizeof(float));
    dw.view.scales = dw.scales.as<float>();
  } else {
    dw.data = upload(d, hw.raw.data(), hw.raw.size());
  }
  dw.view.data = dw.data.data();
  return dw;
}

struct GemvCase {
  WeightType wtype = WeightType::kQ8;
  int n = 0, k = 0, group = kDefaultGroup;
  int batch = 1;
  DType x_type = DType::kF32;
  DType y_type = DType::kF32;
  Epilogue ep;  // mul / residual pointers are filled in by run_gemv (non-null = enabled)
  bool residual_in_place = false;
  GemvConfig config;
};

// Runs one GEMV case on the device and checks it against the reference; returns mismatches.
int run_gemv(Device& d, Stream& s, const GemvCase& c, uint64_t seed) {
  const bool glu = c.ep.glu != GluKind::kNone;
  HostWeight hw = make_weight(c.wtype, c.n, c.k, c.group, seed);
  HostWeight hu;
  if (glu) hu = make_weight(c.wtype, c.n, c.k, c.group, seed + 1000);
  DeviceWeight dw = to_device(d, hw);
  DeviceWeight du;
  if (glu) du = to_device(d, hu);

  const int ldx = c.k + 8, ldy = c.n + 3, ld_aux = c.n + 5;
  std::vector<float> x = random_values(static_cast<size_t>(c.batch) * ldx, seed + 7, 1.0);
  Buffer dx = upload(d, encode(c.x_type, x).data(), x.size() * dtype_size(c.x_type));

  std::vector<float> mul = random_values(static_cast<size_t>(c.batch) * ld_aux, seed + 8, 1.0);
  std::vector<float> res = random_values(static_cast<size_t>(c.batch) * (c.residual_in_place ? ldy : ld_aux), seed + 9, 1.0);
  Buffer dmul = upload(d, encode(c.y_type, mul).data(), mul.size() * dtype_size(c.y_type));
  std::vector<uint8_t> res_raw = encode(c.y_type, res);
  Buffer dres = upload(d, res_raw.data(), res_raw.size());

  // y starts as garbage (or the in-place residual).
  std::vector<float> y0 = c.residual_in_place ? res : random_values(static_cast<size_t>(c.batch) * ldy, seed + 10, 100.0);
  Buffer dy = upload(d, encode(c.y_type, y0).data(), y0.size() * dtype_size(c.y_type));

  GemvArgs a;
  a.w = dw.view;
  if (glu) a.w_up = du.view;
  a.x = dx.data();
  a.x_type = c.x_type;
  a.ldx = ldx;
  a.batch = c.batch;
  a.y = dy.data();
  a.y_type = c.y_type;
  a.ldy = ldy;
  a.ep = c.ep;
  const int aux_ld = c.residual_in_place ? ldy : ld_aux;
  a.ep.ld_aux = aux_ld;
  if (c.ep.mul) a.ep.mul = dmul.data();
  if (c.ep.residual) a.ep.residual = c.residual_in_place ? dy.data() : dres.data();
  if (c.residual_in_place && c.ep.mul) return -1;  // one ld_aux for both: not combined in tests
  ts::Status st = gemv(s, a, c.config);
  if (!st.is_ok()) {
    std::fprintf(stderr, "    gemv failed: %s\n", st.to_string().c_str());
    return -1;
  }
  if (!s.synchronize().is_ok()) return -1;

  Epilogue rep = c.ep;
  rep.ld_aux = aux_ld;
  if (c.ep.mul) rep.mul = mul.data();
  if (c.ep.residual) rep.residual = res.data();
  std::vector<float> ref = y0;  // padding columns keep their initial values
  // ref_dense stores y_type raw values; use a raw buffer and decode.
  std::vector<uint8_t> ref_raw(ref.size() * dtype_size(c.y_type));
  for (size_t i = 0; i < ref.size(); ++i) store_as(c.y_type, ref_raw.data(), i, ref[i]);
  // The reference reads mul / residual as y_type raw arrays.
  std::vector<uint8_t> mul_raw(mul.size() * dtype_size(c.y_type)), res_ref_raw(res.size() * dtype_size(c.y_type));
  for (size_t i = 0; i < mul.size(); ++i) store_as(c.y_type, mul_raw.data(), i, mul[i]);
  for (size_t i = 0; i < res.size(); ++i) store_as(c.y_type, res_ref_raw.data(), i, res[i]);
  if (c.ep.mul) rep.mul = mul_raw.data();
  if (c.ep.residual) rep.residual = res_ref_raw.data();
  const std::vector<float>* wf_ptr = &hw.f;
  const std::vector<float>* wuf_ptr = glu ? &hu.f : nullptr;
#if defined(TWOSTROKE_HAVE_METAL)
  // Metal Q8 batched BF16 kernels use simdgroup_half8x8 MMA, which rounds dequantized weights to FP16.
  std::vector<float> wf_f16;
  const bool uses_metal_q8_mma =
      c.wtype == WeightType::kQ8 && c.x_type == DType::kBF16 && !glu && (c.k & 31) == 0 && (ldx & 7) == 0 &&
      (c.batch >= 8 || ((c.k & 127) == 0 && c.batch >= 2 && (c.group == 0 || (c.group >= 16 && (c.group & 15) == 0))));
  if (uses_metal_q8_mma) {
    wf_f16 = hw.f;
    for (float& v : wf_f16) v = round_to(DType::kF16, v);
    wf_ptr = &wf_f16;
  }
#endif
  std::vector<double> asum;
  ref_dense(wf_ptr->data(), wuf_ptr ? wuf_ptr->data() : nullptr, c.n, c.k, x.data(), ldx, c.batch, rep, c.y_type,
            ref_raw.data(), ldy, &asum);
  for (size_t i = 0; i < ref.size(); ++i) ref[i] = load_as(c.y_type, ref_raw.data(), i);

  std::vector<float> got = download(d, dy, c.y_type, y0.size());
  const std::string label = std::string(weight_type_name(c.wtype)) + " " + std::to_string(c.n) + "x" +
                            std::to_string(c.k) + " g" + std::to_string(c.group) + " b" + std::to_string(c.batch) +
                            " x" + dtype_name(c.x_type) + " y" + dtype_name(c.y_type);
  int bad = count_mismatches(got, ref, asum, c.batch, c.n, ldy, c.y_type, c.ep.alpha, label);
  // Padding between rows of y must be untouched.
  for (int b = 0; b < c.batch; ++b)
    for (int n = c.n; n < ldy; ++n)
      if (got[static_cast<size_t>(b) * ldy + n] != round_to(c.y_type, y0[static_cast<size_t>(b) * ldy + n])) ++bad;
  return bad;
}

}  // namespace

TEST(dense_gemv_q8_shapes_and_batches) {
  for_each_device([](Device& d, Stream& s) {
    struct Shape {
      int n, k, group;
    };
    const Shape shapes[] = {{96, 2304, 128}, {200, 64, 128}, {64, 4608, 0}, {40, 512, 256}, {100, 3072, 128}, {33, 2304, 16}};
    uint64_t seed = 100;
    for (const Shape& sh : shapes)
      for (int batch : {1, 2, 3, 5, 8, 11, 16, 20}) {
        GemvCase c;
        c.n = sh.n;
        c.k = sh.k;
        c.group = sh.group;
        c.batch = batch;
        CHECK_EQ(run_gemv(d, s, c, seed++), 0);
      }
  });
}

TEST(dense_gemv_dtypes_and_epilogues) {
  for_each_device([](Device& d, Stream& s) {
    uint64_t seed = 300;
    const DType types[] = {DType::kF32, DType::kF16, DType::kBF16};
    for (DType xt : types)
      for (DType yt : types)
        for (int variant = 0; variant < 5; ++variant) {
          GemvCase c;
          c.n = 130;
          c.k = 1024;
          c.batch = variant == 4 ? 9 : 3;
          c.x_type = xt;
          c.y_type = yt;
          static const float kDummy = 0.0f;
          switch (variant) {
            case 0: break;
            case 1:  // LM-head style: scale + softcap
              c.ep.alpha = 3.0f;
              c.ep.softcap = 2.0f;
              break;
            case 2:  // output-gate style: sigmoid(y) * o
              c.ep.act = Activation::kSigmoid;
              c.ep.mul = &kDummy;
              break;
            case 3:  // residual add into the stream, in place
              c.ep.residual = &kDummy;
              c.residual_in_place = true;
              break;
            case 4:  // everything at once
              c.ep.alpha = 0.5f;
              c.ep.softcap = 3.0f;
              c.ep.act = Activation::kSilu;
              c.ep.mul = &kDummy;
              c.ep.residual = &kDummy;
              break;
          }
          CHECK_EQ(run_gemv(d, s, c, seed++), 0);
        }
  });
}

TEST(dense_gemv_float_weights) {
  for_each_device([](Device& d, Stream& s) {
    struct Shape {
      int n, k;
    };
    // Router (128 x 2304), controller down (64 x 4608), forget/gain (2304 x 64).
    const Shape shapes[] = {{128, 2304}, {64, 4608}, {2304, 64}};
    uint64_t seed = 500;
    for (WeightType wt : {WeightType::kBF16, WeightType::kF32})
      for (const Shape& sh : shapes)
        for (int batch : {1, 4, 16}) {
          GemvCase c;
          c.wtype = wt;
          c.n = sh.n;
          c.k = sh.k;
          c.batch = batch;
          c.x_type = batch == 4 ? DType::kBF16 : DType::kF32;
          CHECK_EQ(run_gemv(d, s, c, seed++), 0);
        }
  });
}

TEST(dense_gemv_glu) {
  for_each_device([](Device& d, Stream& s) {
    uint64_t seed = 700;
    for (WeightType wt : {WeightType::kQ8, WeightType::kBF16})
      for (GluKind g : {GluKind::kSilu, GluKind::kSoftcapSwiGlu})
        for (int batch : {1, 6, 16}) {
          GemvCase c;
          c.wtype = wt;
          c.n = 150;
          c.k = 2304;
          c.batch = batch;
          c.ep.glu = g;
          c.ep.alpha = 2.0f;  // pushes some gates into the caps
          c.y_type = DType::kBF16;
          CHECK_EQ(run_gemv(d, s, c, seed++), 0);
        }
  });
}

TEST(dense_gemv_all_configs) {
  for_each_device([](Device& d, Stream& s) {
    uint64_t seed = 900;
    for (int n : {64, 301})
      for (int lpr : {4, 8, 16, 32})
        for (int ks : {1, 2, 4, 8})
          for (int batch : {1, 7}) {
            GemvCase c;
            c.n = n;
            c.k = 4608;
            c.batch = batch;
            c.config.lanes_per_row = lpr;
            c.config.ksplit = ks;
            CHECK_EQ(run_gemv(d, s, c, seed++), 0);
          }
  });
}

TEST(dense_gemv_rejects_bad_arguments) {
  for_each_device([](Device& d, Stream& s) {
    auto buf = d.alloc(1 << 20);
    REQUIRE_OK(buf);
    GemvArgs a;
    a.w.n = 16;
    a.w.k = 64;
    a.w.data = buf->data();
    a.w.scales = buf->as<float>();
    a.x = buf->data();
    a.ldx = 64;
    a.y = buf->data();
    a.ldy = 16;
    CHECK_OK(gemv(s, a));
    GemvArgs b = a;
    b.w.k = 72;
    b.ldx = 72;
    CHECK(!gemv(s, b).is_ok());  // K not a multiple of 16
    b = a;
    b.ldx = 60;
    CHECK(!gemv(s, b).is_ok());
    b = a;
    b.batch = 0;
    CHECK(!gemv(s, b).is_ok());
    b = a;
    b.w.data = static_cast<char*>(buf->data()) + 4;
    CHECK(!gemv(s, b).is_ok());  // misaligned weights
    b = a;
    b.ep.glu = GluKind::kSilu;
    CHECK(!gemv(s, b).is_ok());  // no up weight
    b = a;
    b.w.scales = nullptr;
    CHECK(!gemv(s, b).is_ok());
    GemvConfig bad_cfg;
    bad_cfg.lanes_per_row = 3;
    CHECK(!gemv(s, a, bad_cfg).is_ok());
    CHECK_OK(s.synchronize());
  });
}

namespace {

int run_gemm(Device& d, Stream& s, int m, int n, int k, int group, DType y_type, const Epilogue& ep_in, uint64_t seed) {
  HostWeight hw = make_weight(WeightType::kQ8, n, k, group, seed);
  DeviceWeight dw = to_device(d, hw);
  // The kernel multiplies exact int8 values and scales the FP32 partial sums per group, so the
  // reference is the plain float dequantization, as for the GEMV. On Metal, dense_q8_gemm_k
  // uses simdgroup_half8x8 MMA, which rounds dequantized weights to FP16.
  std::vector<float> wf = hw.f;
#if defined(TWOSTROKE_HAVE_METAL)
  if ((k % 32) == 0) {
    for (float& v : wf) v = round_to(DType::kF16, v);
  }
#endif

  const int ldx = k + 8, ldy = n + 2, ld_aux = n + 4;
  std::vector<float> x = random_values(static_cast<size_t>(m) * ldx, seed + 1, 1.0);
  Buffer dx = upload(d, encode(DType::kF16, x).data(), x.size() * 2);
  std::vector<float> res = random_values(static_cast<size_t>(m) * ld_aux, seed + 2, 1.0);
  std::vector<uint8_t> res_raw = encode(y_type, res);
  Buffer dres = upload(d, res_raw.data(), res_raw.size());
  std::vector<float> mul = random_values(static_cast<size_t>(m) * ld_aux, seed + 3, 1.0);
  std::vector<uint8_t> mul_raw = encode(y_type, mul);
  Buffer dmul = upload(d, mul_raw.data(), mul_raw.size());
  std::vector<float> y0(static_cast<size_t>(m) * ldy, 7.0f);
  std::vector<uint8_t> y0_raw = encode(y_type, y0);
  Buffer dy = upload(d, y0_raw.data(), y0_raw.size());

  GemmArgs a;
  a.w = dw.view;
  a.x = dx.data();
  a.ldx = ldx;
  a.m = m;
  a.y = dy.data();
  a.y_type = y_type;
  a.ldy = ldy;
  a.ep = ep_in;
  a.ep.ld_aux = ld_aux;
  if (ep_in.residual) a.ep.residual = dres.data();
  if (ep_in.mul) a.ep.mul = dmul.data();
  ts::Status st = gemm_prefill(s, a);
  if (!st.is_ok()) {
    std::fprintf(stderr, "    gemm_prefill failed: %s\n", st.to_string().c_str());
    return -1;
  }
  if (!s.synchronize().is_ok()) return -1;

  Epilogue rep = ep_in;
  rep.ld_aux = ld_aux;
  if (ep_in.residual) rep.residual = res_raw.data();
  if (ep_in.mul) rep.mul = mul_raw.data();
  std::vector<uint8_t> ref_raw = y0_raw;
  std::vector<double> asum;
  ref_dense(wf.data(), nullptr, n, k, x.data(), ldx, m, rep, y_type, ref_raw.data(), ldy, &asum);
  std::vector<float> ref(y0.size());
  for (size_t i = 0; i < ref.size(); ++i) ref[i] = load_as(y_type, ref_raw.data(), i);
  std::vector<float> got = download(d, dy, y_type, y0.size());
  const std::string label = "gemm " + std::to_string(m) + "x" + std::to_string(n) + "x" + std::to_string(k);
  int bad = count_mismatches(got, ref, asum, m, n, ldy, y_type, ep_in.alpha, label);
  for (int r = 0; r < m; ++r)
    for (int c = n; c < ldy; ++c)
      if (got[static_cast<size_t>(r) * ldy + c] != 7.0f) ++bad;
  return bad;
}

}  // namespace

TEST(dense_gemm_prefill_shapes) {
  for_each_device([](Device& d, Stream& s) {
    struct Shape {
      int m, n, k, group;
    };
    const Shape shapes[] = {{256, 384, 512, 128}, {130, 200, 192, 64}, {64, 128, 2304, 0}, {513, 256, 2304, 128},
                            {17, 1000, 64, 128}, {300, 130, 4608, 256}};
    uint64_t seed = 1100;
    for (const Shape& sh : shapes) {
      Epilogue ep;
      CHECK_EQ(run_gemm(d, s, sh.m, sh.n, sh.k, sh.group, DType::kF32, ep, seed++), 0);
    }
  });
}

TEST(dense_gemm_prefill_epilogues) {
  for_each_device([](Device& d, Stream& s) {
    static const float kDummy = 0.0f;
    uint64_t seed = 1200;
    for (DType yt : {DType::kF16, DType::kBF16, DType::kF32}) {
      Epilogue ep;
      ep.alpha = 0.5f;
      ep.softcap = 4.0f;
      ep.residual = &kDummy;
      CHECK_EQ(run_gemm(d, s, 200, 160, 768, 128, yt, ep, seed++), 0);
      // Activations and the elementwise multiply (output-gate style), alone and together.
      for (Activation act : {Activation::kSigmoid, Activation::kSilu}) {
        Epilogue ea;
        ea.act = act;
        ea.mul = &kDummy;
        if (act == Activation::kSilu) ea.residual = &kDummy;
        CHECK_EQ(run_gemm(d, s, 150, 200, 512, 128, yt, ea, seed++), 0);
      }
    }
  });
}

TEST(dense_dequantize_to_f16) {
  for_each_device([](Device& d, Stream& s) {
    HostWeight hw = make_weight(WeightType::kQ8, 1000, 640, 64, 1300);  // ~80 float values tie in half
    DeviceWeight dw = to_device(d, hw);
    auto out = d.alloc(hw.f.size() * 2);
    REQUIRE_OK(out);
    REQUIRE_OK(dequantize_to_f16(s, dw.view, out->data()));
    REQUIRE_OK(s.synchronize());
    std::vector<float> got = download(d, *out, DType::kF16, hw.f.size());
    int bad = 0;
    for (size_t i = 0; i < got.size(); ++i)
      if (got[i] != round_to(DType::kF16, hw.f[i])) ++bad;
    CHECK_EQ(bad, 0);
  });
}

TEST(dense_random_fills_are_deterministic) {
  for_each_device([](Device& d, Stream& s) {
    const int n = 64, k = 256;
    auto q = d.alloc(n * k);
    auto sc = d.alloc(n * 2 * sizeof(float));
    REQUIRE_OK(q);
    REQUIRE_OK(sc);
    DenseWeights w;
    w.n = n;
    w.k = k;
    w.data = q->data();
    w.scales = sc->as<float>();
    REQUIRE_OK(fill_random_q8(s, w, 42, 0.001f, 0.002f));
    REQUIRE_OK(s.synchronize());
    std::vector<int8_t> a(n * k), b(n * k);
    REQUIRE_OK(d.copy_to_host(a.data(), *q, 0, a.size()));
    REQUIRE_OK(fill_random_q8(s, w, 42, 0.001f, 0.002f));
    REQUIRE_OK(s.synchronize());
    REQUIRE_OK(d.copy_to_host(b.data(), *q, 0, b.size()));
    CHECK(a == b);
    int out_of_range = 0, distinct_neg = 0;
    for (int8_t v : a) {
      if (v == -128) ++out_of_range;
      if (v < -100) ++distinct_neg;
    }
    CHECK_EQ(out_of_range, 0);
    CHECK_GT(distinct_neg, 0);
    std::vector<float> scales(n * 2);
    REQUIRE_OK(d.copy_to_host(scales.data(), *sc, 0, scales.size() * sizeof(float)));
    for (float v : scales) {
      CHECK_GE(v, 0.001f);
      CHECK_LT(v, 0.002f);
    }
  });
}

TEST(dense_gemv_wmma_path) {
  for_each_device([](Device& d, Stream& s) {
    struct Shape {
      int n, k, group;
    };
    // K = 64 (one block, group longer than K), per-row scales, rows not a multiple of 16.
    const Shape shapes[] = {{96, 2304, 128}, {200, 64, 128}, {64, 4608, 0}, {37, 3072, 256}, {300, 1024, 64}};
    uint64_t seed = 1500;
    for (const Shape& sh : shapes)
      for (DType xt : {DType::kF16, DType::kBF16})
        for (int batch : {1, 2, 7, 8, 16, 21}) {
          GemvCase c;
          c.n = sh.n;
          c.k = sh.k;
          c.group = sh.group;
          c.batch = batch;
          c.x_type = xt;
          c.config.path = GemvPath::kWmma;
          CHECK_EQ(run_gemv(d, s, c, seed++), 0);
        }
  });
}

TEST(dense_gemv_wmma_configs_epilogues_glu) {
  for_each_device([](Device& d, Stream& s) {
    uint64_t seed = 1700;
    static const float kDummy = 0.0f;
    for (int tiles : {1, 2})
      for (int ks : {1, 2, 4, 8})
        for (int variant = 0; variant < 3; ++variant) {
          if (tiles == 1 && variant < 2) continue;  // GLU needs 2 tiles
          GemvCase c;
          c.n = 150;
          c.k = 2304;
          c.batch = 5 + variant * 5;
          c.x_type = variant == 1 ? DType::kF16 : DType::kBF16;
          c.y_type = variant == 2 ? DType::kBF16 : DType::kF32;
          c.config.path = GemvPath::kWmma;
          c.config.wmma_tiles = tiles;
          c.config.wmma_kblock = ks == 2 ? 64 : 0;
          c.config.ksplit = ks;
          if (variant == 0) {
            c.ep.glu = GluKind::kSoftcapSwiGlu;
            c.ep.alpha = 2.0f;
          } else if (variant == 1) {
            c.ep.glu = GluKind::kSilu;
          } else {
            c.ep.alpha = 0.25f;
            c.ep.softcap = 3.0f;
            c.ep.mul = &kDummy;
            c.ep.residual = &kDummy;
          }
          CHECK_EQ(run_gemv(d, s, c, seed++), 0);
        }
  });
}

TEST(dense_gemv_wmma_rejects_unsupported) {
  for_each_device([](Device& d, Stream& s) {
    auto buf = d.alloc(1 << 20);
    REQUIRE_OK(buf);
    GemvArgs a;
    a.w.n = 16;
    a.w.k = 64;
    a.w.data = buf->data();
    a.w.scales = buf->as<float>();
    a.x = buf->data();
    a.x_type = DType::kF16;
    a.ldx = 64;
    a.y = buf->data();
    a.ldy = 16;
    GemvConfig cfg;
    cfg.path = GemvPath::kWmma;
    CHECK_OK(gemv(s, a, cfg));
    GemvArgs b = a;
    b.x_type = DType::kF32;
    CHECK(!gemv(s, b, cfg).is_ok());
    b = a;
    b.w.k = 48;
    b.ldx = 48;
    CHECK(!gemv(s, b, cfg).is_ok());  // K % 64
    b = a;
    b.w.group = 32;
    CHECK(!gemv(s, b, cfg).is_ok());
    b = a;
    b.ldx = 68;
    CHECK(!gemv(s, b, cfg).is_ok());  // rows not 16-byte aligned
    CHECK_OK(gemv(s, b));             // the automatic path falls back to FP32
    CHECK_OK(s.synchronize());
  });
}

TEST(dense_graph_capture_replay) {
  // The launchers only queue work, so a decode step's dense calls can be captured once and
  // replayed: a replay must read the current device data (new x) and match direct launches.
  for_each_device([](Device& d, Stream& s) {
    const int n = 200, k = 2304, m = 130;
    HostWeight hw = make_weight(WeightType::kQ8, n, k, kDefaultGroup, 1900);
    DeviceWeight dw = to_device(d, hw);
    auto x = d.alloc(static_cast<size_t>(m) * k * 2);
    auto y_gemv = d.alloc(static_cast<size_t>(9) * n * 4);
    auto y_gemm = d.alloc(static_cast<size_t>(m) * n * 2);
    REQUIRE_OK(x);
    REQUIRE_OK(y_gemv);
    REQUIRE_OK(y_gemm);
    auto enqueue = [&]() -> ts::Status {
      GemvArgs g;
      g.w = dw.view;
      g.x = x->data();
      g.x_type = DType::kF16;
      g.ldx = k;
      g.y = y_gemv->data();
      g.ldy = n;
      g.batch = 1;  // FP32 path
      TS_RETURN_IF_ERROR(gemv(s, g));
      g.batch = 8;  // WMMA path, into rows 1..8
      g.x = static_cast<const char*>(x->data()) + static_cast<size_t>(k) * 2;
      g.y = y_gemv->as<float>() + n;
      TS_RETURN_IF_ERROR(gemv(s, g));
      GemmArgs a;
      a.w = dw.view;
      a.x = x->data();
      a.ldx = k;
      a.m = m;
      a.y = y_gemm->data();
      a.y_type = DType::kF16;
      a.ldy = n;
      return gemm_prefill(s, a);
    };
    auto results = [&]() {
      std::vector<float> r = download(d, *y_gemv, DType::kF32, static_cast<size_t>(9) * n);
      std::vector<float> g = download(d, *y_gemm, DType::kF16, static_cast<size_t>(m) * n);
      r.insert(r.end(), g.begin(), g.end());
      return r;
    };

    REQUIRE_OK(fill_random(s, x->data(), DType::kF16, static_cast<size_t>(m) * k, 1, -1.0f, 1.0f));
    REQUIRE_OK(enqueue());
    REQUIRE_OK(s.synchronize());
    const std::vector<float> first = results();

    REQUIRE_OK(s.begin_capture());
    const ts::Status captured = enqueue();
    auto graph = s.end_capture();
    REQUIRE_OK(captured);
    REQUIRE_OK(graph);

    REQUIRE_OK(fill_random(s, x->data(), DType::kF16, static_cast<size_t>(m) * k, 2, -1.0f, 1.0f));
    REQUIRE_OK((*graph)->launch(s));
    REQUIRE_OK(s.synchronize());
    const std::vector<float> replayed = results();
    REQUIRE_OK(enqueue());
    REQUIRE_OK(s.synchronize());
    const std::vector<float> direct = results();
    CHECK(replayed == direct);  // same kernels, same data: bit-identical
    CHECK(replayed != first);   // and the replay saw the new x
    CHECK_EQ((*graph)->node_count(), 3u);
  });
}

#if defined(TWOSTROKE_HAVE_METAL)
namespace {

// Helper for kQ6 GPU verification. On Metal, batched MMA paths (batch >= 8 with F16/BF16 x, and
// gemm_prefill) dequantize weights to FP16 before simdgroup_half8x8 MMA; when mma_f16_weights is
// true, compare strictly (1e-5 * asum) against FP16-rounded weights AND verify closeness to the
// unrounded FP32 weights.
int run_q6_gemv(Device& d, Stream& s, const GemvCase& c, uint64_t seed, bool with_segments = false) {
  const bool glu = c.ep.glu != GluKind::kNone;
  HostWeight hw = make_weight(WeightType::kQ6, c.n, c.k, kQ6Group, seed);
  HostWeight hu;
  if (glu) hu = make_weight(WeightType::kQ6, c.n, c.k, kQ6Group, seed + 1000);
  DeviceWeight dw = to_device(d, hw);
  DeviceWeight du;
  if (glu) du = to_device(d, hu);

  const int ldx = c.k + 8, ldy = c.n + 3, ld_aux = c.n + 5;
  std::vector<float> x0 = random_values(static_cast<size_t>(c.batch) * ldx, seed + 7, 1.0);
  Buffer dx0 = upload(d, encode(c.x_type, x0).data(), x0.size() * dtype_size(c.x_type));
  std::vector<float> x1, x2;
  Buffer dx1, dx2;
  int seg0 = 0, seg1 = 0;
  if (with_segments && c.n > 128 && !glu) {
    seg0 = 64;
    seg1 = 128;
    x1 = random_values(static_cast<size_t>(c.batch) * ldx, seed + 17, 1.0);
    x2 = random_values(static_cast<size_t>(c.batch) * ldx, seed + 27, 1.0);
    dx1 = upload(d, encode(c.x_type, x1).data(), x1.size() * dtype_size(c.x_type));
    dx2 = upload(d, encode(c.x_type, x2).data(), x2.size() * dtype_size(c.x_type));
  }

  std::vector<float> mul = random_values(static_cast<size_t>(c.batch) * ld_aux, seed + 8, 1.0);
  std::vector<float> res =
      random_values(static_cast<size_t>(c.batch) * (c.residual_in_place ? ldy : ld_aux), seed + 9, 1.0);
  Buffer dmul = upload(d, encode(c.y_type, mul).data(), mul.size() * dtype_size(c.y_type));
  std::vector<uint8_t> res_raw = encode(c.y_type, res);
  Buffer dres = upload(d, res_raw.data(), res_raw.size());

  std::vector<float> y0 =
      c.residual_in_place ? res : random_values(static_cast<size_t>(c.batch) * ldy, seed + 10, 100.0);
  Buffer dy = upload(d, encode(c.y_type, y0).data(), y0.size() * dtype_size(c.y_type));

  GemvArgs a;
  a.w = dw.view;
  if (glu) a.w_up = du.view;
  a.x = dx0.data();
  a.x_type = c.x_type;
  a.ldx = ldx;
  a.batch = c.batch;
  a.y = dy.data();
  a.y_type = c.y_type;
  a.ldy = ldy;
  a.ep = c.ep;
  const int aux_ld = c.residual_in_place ? ldy : ld_aux;
  a.ep.ld_aux = aux_ld;
  if (c.ep.mul) a.ep.mul = dmul.data();
  if (c.ep.residual) a.ep.residual = c.residual_in_place ? dy.data() : dres.data();
  if (seg0 > 0) {
    a.x_seg[0] = dx1.data();
    a.seg_row[0] = seg0;
    a.x_seg[1] = dx2.data();
    a.seg_row[1] = seg1;
  }

  ts::Status st = gemv(s, a, c.config);
  if (!st.is_ok()) {
    std::fprintf(stderr, "    q6 gemv failed: %s\n", st.to_string().c_str());
    return -1;
  }
  if (!s.synchronize().is_ok()) return -1;

  // Determine if the dispatched Metal kernel uses FP16-rounded weights in simdgroup_half8x8 MMA.
  const bool x16 = (c.x_type == DType::kBF16 || c.x_type == DType::kF16);
  const bool uses_mma = x16 && ((!glu && c.batch >= 2) || (glu && c.batch >= 2 && c.batch <= 8));
  std::vector<float> wf = hw.f;
  std::vector<float> wuf = glu ? hu.f : std::vector<float>{};
  if (uses_mma) {
    for (float& v : wf) v = round_to(DType::kF16, v);
    for (float& v : wuf) v = round_to(DType::kF16, v);
  }
  // When segments are active, compute reference per segment by running ref_dense per row range.
  std::vector<uint8_t> ref_raw(y0.size() * dtype_size(c.y_type));
  for (size_t i = 0; i < y0.size(); ++i) store_as(c.y_type, ref_raw.data(), i, y0[i]);
  std::vector<uint8_t> mul_raw(mul.size() * dtype_size(c.y_type)), res_ref_raw(res.size() * dtype_size(c.y_type));
  for (size_t i = 0; i < mul.size(); ++i) store_as(c.y_type, mul_raw.data(), i, mul[i]);
  for (size_t i = 0; i < res.size(); ++i) store_as(c.y_type, res_ref_raw.data(), i, res[i]);
  Epilogue rep = c.ep;
  rep.ld_aux = aux_ld;
  if (c.ep.mul) rep.mul = mul_raw.data();
  if (c.ep.residual) rep.residual = res_ref_raw.data();

  std::vector<double> asum(static_cast<size_t>(c.batch) * c.n, 0.0);
  if (seg0 == 0) {
    ref_dense(wf.data(), glu ? wuf.data() : nullptr, c.n, c.k, x0.data(), ldx, c.batch, rep, c.y_type,
              ref_raw.data(), ldy, &asum);
  } else {
    const int starts[3] = {0, seg0, seg1};
    const int ends[3] = {seg0, seg1, c.n};
    const float* xs[3] = {x0.data(), x1.data(), x2.data()};
    for (int sg = 0; sg < 3; ++sg) {
      const int r0 = starts[sg], rn = ends[sg] - r0;
      Epilogue srep = rep;
      if (srep.mul) srep.mul = mul_raw.data() + static_cast<size_t>(r0) * dtype_size(c.y_type);
      if (srep.residual) srep.residual = res_ref_raw.data() + static_cast<size_t>(r0) * dtype_size(c.y_type);
      std::vector<double> sasum;
      ref_dense(wf.data() + static_cast<size_t>(r0) * c.k, nullptr, rn, c.k, xs[sg], ldx, c.batch, srep, c.y_type,
                ref_raw.data() + static_cast<size_t>(r0) * dtype_size(c.y_type), ldy, &sasum);
      for (int b = 0; b < c.batch; ++b)
        for (int r = 0; r < rn; ++r)
          asum[static_cast<size_t>(b) * c.n + r0 + r] = sasum[static_cast<size_t>(b) * rn + r];
    }
  }
  std::vector<float> ref(y0.size());
  for (size_t i = 0; i < ref.size(); ++i) ref[i] = load_as(c.y_type, ref_raw.data(), i);

  std::vector<float> got = download(d, dy, c.y_type, y0.size());
  const std::string label = std::string("Q6 ") + std::to_string(c.n) + "x" + std::to_string(c.k) + " b" +
                            std::to_string(c.batch) + " x" + dtype_name(c.x_type) + " y" + dtype_name(c.y_type);
  int bad = count_mismatches(got, ref, asum, c.batch, c.n, ldy, c.y_type, c.ep.alpha, label);
  for (int b = 0; b < c.batch; ++b)
    for (int n = c.n; n < ldy; ++n)
      if (got[static_cast<size_t>(b) * ldy + n] != round_to(c.y_type, y0[static_cast<size_t>(b) * ldy + n])) ++bad;
  return bad;
}

int run_q6_gemm(Device& d, Stream& s, int m, int n, int k, DType y_type, const Epilogue& ep_in, uint64_t seed) {
  HostWeight hw = make_weight(WeightType::kQ6, n, k, kQ6Group, seed);
  DeviceWeight dw = to_device(d, hw);
  std::vector<float> wf = hw.f;
  for (float& v : wf) v = round_to(DType::kF16, v);

  const int ldx = k + 8, ldy = n + 2, ld_aux = n + 4;
  std::vector<float> x = random_values(static_cast<size_t>(m) * ldx, seed + 1, 1.0);
  Buffer dx = upload(d, encode(DType::kF16, x).data(), x.size() * 2);
  std::vector<float> res = random_values(static_cast<size_t>(m) * ld_aux, seed + 2, 1.0);
  std::vector<uint8_t> res_raw = encode(y_type, res);
  Buffer dres = upload(d, res_raw.data(), res_raw.size());
  std::vector<float> mul = random_values(static_cast<size_t>(m) * ld_aux, seed + 3, 1.0);
  std::vector<uint8_t> mul_raw = encode(y_type, mul);
  Buffer dmul = upload(d, mul_raw.data(), mul_raw.size());
  std::vector<float> y0(static_cast<size_t>(m) * ldy, 7.0f);
  std::vector<uint8_t> y0_raw = encode(y_type, y0);
  Buffer dy = upload(d, y0_raw.data(), y0_raw.size());

  GemmArgs a;
  a.w = dw.view;
  a.x = dx.data();
  a.ldx = ldx;
  a.m = m;
  a.y = dy.data();
  a.y_type = y_type;
  a.ldy = ldy;
  a.ep = ep_in;
  a.ep.ld_aux = ld_aux;
  if (ep_in.residual) a.ep.residual = dres.data();
  if (ep_in.mul) a.ep.mul = dmul.data();
  ts::Status st = gemm_prefill(s, a);
  if (!st.is_ok()) {
    std::fprintf(stderr, "    q6 gemm_prefill failed: %s\n", st.to_string().c_str());
    return -1;
  }
  if (!s.synchronize().is_ok()) return -1;

  Epilogue rep = ep_in;
  rep.ld_aux = ld_aux;
  if (ep_in.residual) rep.residual = res_raw.data();
  if (ep_in.mul) rep.mul = mul_raw.data();
  std::vector<uint8_t> ref_raw = y0_raw;
  std::vector<double> asum;
  ref_dense(wf.data(), nullptr, n, k, x.data(), ldx, m, rep, y_type, ref_raw.data(), ldy, &asum);
  std::vector<float> ref(y0.size());
  for (size_t i = 0; i < ref.size(); ++i) ref[i] = load_as(y_type, ref_raw.data(), i);
  std::vector<float> got = download(d, dy, y_type, y0.size());
  const std::string label = "q6_gemm " + std::to_string(m) + "x" + std::to_string(n) + "x" + std::to_string(k);
  int bad = count_mismatches(got, ref, asum, m, n, ldy, y_type, ep_in.alpha, label);
  for (int r = 0; r < m; ++r)
    for (int c = n; c < ldy; ++c)
      if (got[static_cast<size_t>(r) * ldy + c] != 7.0f) ++bad;
  return bad;
}

}  // namespace

TEST(dense_q6_bytes_and_validation) {
  DenseWeights w;
  w.type = WeightType::kQ6;
  w.n = 130;
  w.k = 3072;
  w.group = 128;
  const size_t want_bytes = static_cast<size_t>(130) * (3072 / 128) * 96 +
                            static_cast<size_t>(130) * (3072 / 128) * sizeof(float);
  CHECK_EQ(w.bytes(), want_bytes);

  for_each_device([](Device& d, Stream& s) {
    auto buf = d.alloc(1 << 20);
    REQUIRE_OK(buf);
    GemvArgs a;
    a.w.type = WeightType::kQ6;
    a.w.n = 16;
    a.w.k = 128;
    a.w.group = 128;
    a.w.data = buf->data();
    a.w.scales = buf->as<float>();
    a.x = buf->data();
    a.ldx = 128;
    a.y = buf->data();
    a.ldy = 16;
    CHECK_OK(gemv(s, a));

    GemvArgs b = a;
    b.w.k = 64;
    b.ldx = 64;
    CHECK(!gemv(s, b).is_ok());  // K % 128 != 0
    b = a;
    b.w.group = 64;
    CHECK(!gemv(s, b).is_ok());  // group != 128
    b = a;
    b.w.scales = nullptr;
    CHECK(!gemv(s, b).is_ok());  // null scales
    CHECK_OK(s.synchronize());
  });
}

TEST(dense_q6_gemv_shapes_and_batches) {
  for_each_device([](Device& d, Stream& s) {
    struct Shape {
      int n, k;
    };
    const Shape shapes[] = {{33, 128}, {96, 256}, {130, 1024}, {200, 3072}};
    uint64_t seed = 2100;
    for (const Shape& sh : shapes)
      for (DType xt : {DType::kF32, DType::kF16, DType::kBF16})
        for (int batch : {1, 2, 5, 7, 8, 9, 16, 24, 33}) {
          GemvCase c;
          c.wtype = WeightType::kQ6;
          c.n = sh.n;
          c.k = sh.k;
          c.group = kQ6Group;
          c.batch = batch;
          c.x_type = xt;
          c.y_type = DType::kF32;
          CHECK_EQ(run_q6_gemv(d, s, c, seed++), 0);
        }
  });
}

TEST(dense_q6_gemv_dtypes_epilogues_segments) {
  for_each_device([](Device& d, Stream& s) {
    static const float kDummy = 0.0f;
    uint64_t seed = 2400;
    const DType types[] = {DType::kF32, DType::kF16, DType::kBF16};
    for (DType xt : types)
      for (DType yt : types)
        for (int batch : {1, 5, 8, 12}) {
          GemvCase c;
          c.wtype = WeightType::kQ6;
          c.n = 196;
          c.k = 512;
          c.group = kQ6Group;
          c.batch = batch;
          c.x_type = xt;
          c.y_type = yt;
          c.ep.alpha = 0.75f;
          c.ep.softcap = 3.0f;
          c.ep.act = (batch == 8) ? Activation::kSilu : Activation::kSigmoid;
          c.ep.mul = &kDummy;
          c.ep.residual = &kDummy;
          CHECK_EQ(run_q6_gemv(d, s, c, seed++, /*with_segments=*/(batch == 1 || batch == 8 || batch == 12)), 0);
        }
    // In-place residual add across decode and verify batches.
    for (int batch : {1, 8, 24}) {
      GemvCase c;
      c.wtype = WeightType::kQ6;
      c.n = 150;
      c.k = 1024;
      c.group = kQ6Group;
      c.batch = batch;
      c.x_type = DType::kBF16;
      c.y_type = DType::kBF16;
      c.ep.residual = &kDummy;
      c.residual_in_place = true;
      CHECK_EQ(run_q6_gemv(d, s, c, seed++), 0);
    }
  });
}

TEST(dense_q6_gemv_glu) {
  for_each_device([](Device& d, Stream& s) {
    static const float kDummy = 0.0f;
    uint64_t seed = 2700;
    for (GluKind g : {GluKind::kSilu, GluKind::kSoftcapSwiGlu})
      for (DType xt : {DType::kF32, DType::kF16, DType::kBF16})
        for (int batch : {1, 4, 8, 12}) {
          GemvCase c;
          c.wtype = WeightType::kQ6;
          c.n = 150;
          c.k = 1024;
          c.group = kQ6Group;
          c.batch = batch;
          c.x_type = xt;
          c.y_type = (batch == 8) ? DType::kBF16 : DType::kF32;
          c.ep.glu = g;
          c.ep.alpha = 1.5f;
          if (batch == 1) c.ep.residual = &kDummy;
          CHECK_EQ(run_q6_gemv(d, s, c, seed++), 0);
        }
  });
}

TEST(dense_q6_gemm_prefill_and_dequant) {
  for_each_device([](Device& d, Stream& s) {
    static const float kDummy = 0.0f;
    uint64_t seed = 3100;
    struct Shape {
      int m, n, k;
    };
    const Shape shapes[] = {{17, 130, 128}, {64, 200, 512}, {256, 384, 1024}};
    for (const Shape& sh : shapes)
      for (DType yt : {DType::kF16, DType::kBF16, DType::kF32}) {
        Epilogue ep;
        if (yt == DType::kBF16) {
          ep.alpha = 0.5f;
          ep.softcap = 4.0f;
          ep.residual = &kDummy;
        } else if (yt == DType::kF16) {
          ep.act = Activation::kSilu;
          ep.mul = &kDummy;
        }
        CHECK_EQ(run_q6_gemm(d, s, sh.m, sh.n, sh.k, yt, ep, seed++), 0);
      }

    // Exact bit-for-bit dequantize_to_f16 check.
    HostWeight hw = make_weight(WeightType::kQ6, 513, 1024, kQ6Group, 3500);
    DeviceWeight dw = to_device(d, hw);
    auto out = d.alloc(hw.f.size() * 2);
    REQUIRE_OK(out);
    REQUIRE_OK(dequantize_to_f16(s, dw.view, out->data()));
    REQUIRE_OK(s.synchronize());
    std::vector<float> got = download(d, *out, DType::kF16, hw.f.size());
    int bad = 0;
    for (size_t i = 0; i < got.size(); ++i)
      if (got[i] != round_to(DType::kF16, hw.f[i])) ++bad;
    CHECK_EQ(bad, 0);
  });
}
#endif  // TWOSTROKE_HAVE_METAL
