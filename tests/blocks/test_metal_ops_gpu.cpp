// GPU unit tests for Metal (and portable GPU) dense Q8/Q6, Sparse MoE (blocks/moe_ops.h),
// and DSpark block-diffusion drafter ops (blocks/dspark_ops.h).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

#include "backend/backend.h"
#include "blocks/dspark_ops.h"
#include "blocks/moe_ops.h"
#include "core/test.h"
#include "kernels/dense/dense.h"
#include "kernels/dense/dense_format.h"

namespace {

using ts::backend::Backend;
using ts::backend::Buffer;
using ts::backend::Device;
using ts::backend::Stream;
using ts::kernels::dense::DType;
using ts::kernels::dense::DenseWeights;
using ts::kernels::dense::Epilogue;
using ts::kernels::dense::GemvArgs;
using ts::kernels::dense::HostQ6Weights;
using ts::kernels::dense::HostQ8Weights;
using ts::kernels::dense::QuantMethod;
using ts::kernels::dense::Rng;
using ts::kernels::dense::WeightType;
using ts::kernels::dense::bf16_bits_to_float;
using ts::kernels::dense::float_to_bf16_bits;
using ts::kernels::dense::quantize_q6;
using ts::kernels::dense::quantize_q8;
using ts::kernels::dense::ref_dense;

struct GpuCtx {
  std::unique_ptr<Backend> backend;
  std::unique_ptr<Device> dev;
  std::unique_ptr<Stream> stream;
};

GpuCtx open_gpu_or_skip() {
  auto b = ts::backend::create_default_backend();
  if (!b.is_ok() || b.value()->device_count() <= 0) {
    SKIP("no GPU device available");
  }
  auto d = b.value()->open_device(0);
  REQUIRE_OK(d);
  auto s = d.value()->create_stream();
  REQUIRE_OK(s);
  GpuCtx ctx;
  ctx.backend = std::move(b).value();
  ctx.dev = std::move(d).value();
  ctx.stream = std::move(s).value();
  return ctx;
}

template <typename T>
Buffer upload_vec(Device& dev, const std::vector<T>& v) {
  const size_t bytes = v.empty() ? 16u : v.size() * sizeof(T);
  auto buf = dev.alloc(bytes);
  REQUIRE_OK(buf);
  if (!v.empty()) {
    REQUIRE_OK(dev.copy_to_device(buf.value(), 0, v.data(), v.size() * sizeof(T)));
  }
  return std::move(buf).value();
}

template <typename T>
std::vector<T> download_vec(Device& dev, Stream& stream, const Buffer& buf, size_t count) {
  REQUIRE_OK(stream.synchronize());
  std::vector<T> out(count);
  if (count > 0) {
    REQUIRE_OK(dev.copy_to_host(out.data(), buf, 0, count * sizeof(T)));
  }
  return out;
}

inline float silu_f(float x) { return x / (1.0f + std::exp(-x)); }
inline float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }

}  // namespace

TEST(metal_dense_q8_gemv) {
  GpuCtx ctx = open_gpu_or_skip();
  Rng rng(0x12345678ULL);

  const int n = 128;
  const int k = 256;
  const int group = 128;
  std::vector<float> w_f32(static_cast<size_t>(n) * k);
  for (float& v : w_f32) v = static_cast<float>(rng.normal() * 0.25);

  auto qw = quantize_q8(w_f32.data(), n, k, group, QuantMethod::kAbsMax, 1);
  REQUIRE_OK(qw);
  const HostQ8Weights& hw = qw.value();
  const std::vector<float> w_deq = hw.dequantize();

  Buffer d_q = upload_vec(*ctx.dev, hw.q);
  Buffer d_sc = upload_vec(*ctx.dev, hw.scales);

  DenseWeights dw;
  dw.type = WeightType::kQ8;
  dw.n = n;
  dw.k = k;
  dw.group = group;
  dw.data = d_q.data();
  dw.scales = d_sc.as<const float>();

  for (int batch : {1, 4}) {
    std::vector<uint16_t> x_bf16(static_cast<size_t>(batch) * k);
    std::vector<float> x_f32(static_cast<size_t>(batch) * k);
    for (size_t i = 0; i < x_bf16.size(); ++i) {
      x_bf16[i] = float_to_bf16_bits(static_cast<float>(rng.normal() * 0.5));
      x_f32[i] = bf16_bits_to_float(x_bf16[i]);
    }
    std::vector<float> res_f32(static_cast<size_t>(batch) * n);
    for (float& v : res_f32) v = static_cast<float>(rng.normal() * 0.1);

    Buffer d_x = upload_vec(*ctx.dev, x_bf16);
    Buffer d_res = upload_vec(*ctx.dev, res_f32);
    auto d_y = ctx.dev->alloc(static_cast<size_t>(batch) * n * sizeof(float));
    REQUIRE_OK(d_y);

    GemvArgs args;
    args.w = dw;
    args.x = d_x.data();
    args.x_type = DType::kBF16;
    args.ldx = k;
    args.batch = batch;
    args.y = d_y.value().data();
    args.y_type = DType::kF32;
    args.ldy = n;
    args.ep.residual = d_res.data();
    args.ep.ld_aux = n;
    REQUIRE_OK(ts::kernels::dense::gemv(*ctx.stream, args));

    std::vector<float> got = download_vec<float>(*ctx.dev, *ctx.stream, d_y.value(), static_cast<size_t>(batch) * n);
    std::vector<float> want(static_cast<size_t>(batch) * n, 0.0f);
    Epilogue ep;
    ep.residual = res_f32.data();
    ep.ld_aux = n;
    ref_dense(w_deq.data(), nullptr, n, k, x_f32.data(), k, batch, ep, DType::kF32, want.data(), n);

    for (size_t i = 0; i < got.size(); ++i) {
      CHECK_NEAR(got[i], want[i], 2e-2f + 1e-2f * std::fabs(want[i]));
    }
  }
}

TEST(metal_dense_q6_gemv) {
  GpuCtx ctx = open_gpu_or_skip();
  Rng rng(0x87654321ULL);

  const int n = 128;
  const int k = 256;
  std::vector<float> w_f32(static_cast<size_t>(n) * k);
  for (float& v : w_f32) v = static_cast<float>(rng.normal() * 0.25);

  auto qw = quantize_q6(w_f32.data(), n, k, QuantMethod::kAbsMax, 1);
  REQUIRE_OK(qw);
  const HostQ6Weights& hw = qw.value();
  const std::vector<float> w_deq = hw.dequantize();

  Buffer d_data = upload_vec(*ctx.dev, hw.data);
  Buffer d_sc = upload_vec(*ctx.dev, hw.scales);

  DenseWeights dw;
  dw.type = WeightType::kQ6;
  dw.n = n;
  dw.k = k;
  dw.group = ts::kernels::dense::kQ6Group;
  dw.data = d_data.data();
  dw.scales = d_sc.as<const float>();

  for (int batch : {1, 4}) {
    std::vector<uint16_t> x_bf16(static_cast<size_t>(batch) * k);
    std::vector<float> x_f32(static_cast<size_t>(batch) * k);
    for (size_t i = 0; i < x_bf16.size(); ++i) {
      x_bf16[i] = float_to_bf16_bits(static_cast<float>(rng.normal() * 0.5));
      x_f32[i] = bf16_bits_to_float(x_bf16[i]);
    }

    Buffer d_x = upload_vec(*ctx.dev, x_bf16);
    auto d_y = ctx.dev->alloc(static_cast<size_t>(batch) * n * sizeof(float));
    REQUIRE_OK(d_y);

    GemvArgs args;
    args.w = dw;
    args.x = d_x.data();
    args.x_type = DType::kBF16;
    args.ldx = k;
    args.batch = batch;
    args.y = d_y.value().data();
    args.y_type = DType::kF32;
    args.ldy = n;
    REQUIRE_OK(ts::kernels::dense::gemv(*ctx.stream, args));

    std::vector<float> got = download_vec<float>(*ctx.dev, *ctx.stream, d_y.value(), static_cast<size_t>(batch) * n);
    std::vector<float> want(static_cast<size_t>(batch) * n, 0.0f);
    ref_dense(w_deq.data(), nullptr, n, k, x_f32.data(), k, batch, Epilogue{}, DType::kF32, want.data(), n);

    for (size_t i = 0; i < got.size(); ++i) {
      CHECK_NEAR(got[i], want[i], 2e-2f + 1e-2f * std::fabs(want[i]));
    }
  }
}

TEST(metal_moe_topk_softmax) {
  GpuCtx ctx = open_gpu_or_skip();
  const int tokens = 3;
  const int num_experts = 16;
  const int top_k = 4;

  std::vector<uint16_t> h_logits(static_cast<size_t>(tokens) * num_experts);
  for (int t = 0; t < tokens; ++t) {
    for (int e = 0; e < num_experts; ++e) {
      float v = -1.5f + 0.25f * static_cast<float>((e * 5 + t * 3) % num_experts);
      // Force an exact tie on token 1 between experts 2 and 7.
      if (t == 1 && (e == 2 || e == 7)) v = 3.0f;
      h_logits[static_cast<size_t>(t) * num_experts + e] = float_to_bf16_bits(v);
    }
  }

  Buffer d_logits = upload_vec(*ctx.dev, h_logits);
  auto d_ids = ctx.dev->alloc(static_cast<size_t>(tokens) * top_k * sizeof(int32_t));
  auto d_w = ctx.dev->alloc(static_cast<size_t>(tokens) * top_k * sizeof(float));
  REQUIRE_OK(d_ids);
  REQUIRE_OK(d_w);

  REQUIRE_OK(ts::blocks::moe_topk(*ctx.stream, d_logits.as<const uint16_t>(), num_experts, d_ids.value().as<int32_t>(),
                                  d_w.value().as<float>(), tokens, num_experts, top_k, /*norm_topk_prob=*/true));

  auto got_ids = download_vec<int32_t>(*ctx.dev, *ctx.stream, d_ids.value(), static_cast<size_t>(tokens) * top_k);
  auto got_w = download_vec<float>(*ctx.dev, *ctx.stream, d_w.value(), static_cast<size_t>(tokens) * top_k);

  for (int t = 0; t < tokens; ++t) {
    std::vector<float> probs(num_experts);
    float mx = -std::numeric_limits<float>::infinity();
    for (int e = 0; e < num_experts; ++e) {
      probs[e] = bf16_bits_to_float(h_logits[static_cast<size_t>(t) * num_experts + e]);
      mx = std::max(mx, probs[e]);
    }
    float sum = 0.0f;
    for (int e = 0; e < num_experts; ++e) {
      probs[e] = std::exp(probs[e] - mx);
      sum += probs[e];
    }
    for (int e = 0; e < num_experts; ++e) probs[e] /= sum;

    std::vector<int> order(num_experts);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return probs[a] > probs[b]; });

    float top_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) top_sum += probs[order[k]];

    for (int k = 0; k < top_k; ++k) {
      const size_t idx = static_cast<size_t>(t) * top_k + k;
      CHECK_EQ(got_ids[idx], order[k]);
      const float want_w = probs[order[k]] / top_sum;
      CHECK_NEAR(got_w[idx], want_w, 1e-2f);
    }
  }
}

TEST(metal_moe_topk_sigmoid_bias) {
  GpuCtx ctx = open_gpu_or_skip();
  const int tokens = 2;
  const int num_experts = 16;
  const int top_k = 4;
  const float scale = 2.5f;

  std::vector<uint16_t> h_logits(static_cast<size_t>(tokens) * num_experts);
  std::vector<float> h_bias(num_experts);
  for (int e = 0; e < num_experts; ++e) h_bias[e] = (e % 3 == 0) ? 0.35f : -0.1f;
  for (int t = 0; t < tokens; ++t) {
    for (int e = 0; e < num_experts; ++e) {
      const float v = -1.0f + 0.15f * static_cast<float>((e * 7 + t * 5) % num_experts);
      h_logits[static_cast<size_t>(t) * num_experts + e] = float_to_bf16_bits(v);
    }
  }

  Buffer d_logits = upload_vec(*ctx.dev, h_logits);
  Buffer d_bias = upload_vec(*ctx.dev, h_bias);
  auto d_ids = ctx.dev->alloc(static_cast<size_t>(tokens) * top_k * sizeof(int32_t));
  auto d_w = ctx.dev->alloc(static_cast<size_t>(tokens) * top_k * sizeof(float));
  REQUIRE_OK(d_ids);
  REQUIRE_OK(d_w);

  REQUIRE_OK(ts::blocks::moe_topk_sigmoid_bias(*ctx.stream, d_logits.as<const uint16_t>(), d_bias.as<const float>(),
                                               tokens, num_experts, top_k, scale, d_ids.value().as<int32_t>(),
                                               d_w.value().as<float>()));

  auto got_ids = download_vec<int32_t>(*ctx.dev, *ctx.stream, d_ids.value(), static_cast<size_t>(tokens) * top_k);
  auto got_w = download_vec<float>(*ctx.dev, *ctx.stream, d_w.value(), static_cast<size_t>(tokens) * top_k);

  for (int t = 0; t < tokens; ++t) {
    std::vector<float> sc(num_experts);
    std::vector<float> rank_sc(num_experts);
    for (int e = 0; e < num_experts; ++e) {
      sc[e] = sigmoid_f(bf16_bits_to_float(h_logits[static_cast<size_t>(t) * num_experts + e]));
      rank_sc[e] = sc[e] + h_bias[e];
    }
    std::vector<int> order(num_experts);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return rank_sc[a] > rank_sc[b]; });
    float sum_sc = 0.0f;
    for (int k = 0; k < top_k; ++k) sum_sc += sc[order[k]];

    for (int k = 0; k < top_k; ++k) {
      const size_t idx = static_cast<size_t>(t) * top_k + k;
      CHECK_EQ(got_ids[idx], order[k]);
      CHECK_NEAR(got_w[idx], (sc[order[k]] / sum_sc) * scale, 1e-2f);
    }
  }
}

TEST(metal_moe_bf16_experts_end_to_end) {
  GpuCtx ctx = open_gpu_or_skip();
  Rng rng(0x55AA1122ULL);

  const int num_experts = 4;
  const int width = 64;
  const int ffn = 64;
  const int tokens = 3;
  const int top_k = 2;

  std::vector<uint16_t> h_x(static_cast<size_t>(tokens) * width);
  for (uint16_t& v : h_x) v = float_to_bf16_bits(static_cast<float>(rng.normal() * 0.4));

  std::vector<uint16_t> h_gu(static_cast<size_t>(num_experts) * (2 * ffn) * width);
  for (uint16_t& v : h_gu) v = float_to_bf16_bits(static_cast<float>(rng.normal() * 0.2));

  std::vector<uint16_t> h_dn(static_cast<size_t>(num_experts) * width * ffn);
  for (uint16_t& v : h_dn) v = float_to_bf16_bits(static_cast<float>(rng.normal() * 0.2));

  std::vector<int32_t> h_ids = {0, 2, 1, 3, 2, 0};
  std::vector<float> h_wts = {0.6f, 0.4f, 0.75f, 0.25f, 0.3f, 0.7f};

  std::vector<uint16_t> h_shared(static_cast<size_t>(tokens) * width);
  for (uint16_t& v : h_shared) v = float_to_bf16_bits(static_cast<float>(rng.normal() * 0.1));

  Buffer d_x = upload_vec(*ctx.dev, h_x);
  Buffer d_gu = upload_vec(*ctx.dev, h_gu);
  Buffer d_dn = upload_vec(*ctx.dev, h_dn);
  Buffer d_ids = upload_vec(*ctx.dev, h_ids);
  Buffer d_wts = upload_vec(*ctx.dev, h_wts);
  Buffer d_shared = upload_vec(*ctx.dev, h_shared);
  auto d_act = ctx.dev->alloc(static_cast<size_t>(tokens) * top_k * ffn * sizeof(uint16_t));
  auto d_out = ctx.dev->alloc(static_cast<size_t>(tokens) * width * sizeof(uint16_t));
  REQUIRE_OK(d_act);
  REQUIRE_OK(d_out);

  ts::blocks::MoeExpertsDesc gu_desc;
  gu_desc.format = ts::blocks::MoeExpertFormat::kBF16;
  gu_desc.num_experts = num_experts;
  gu_desc.n = 2 * ffn;
  gu_desc.k = width;
  gu_desc.data = d_gu.data();

  ts::blocks::MoeExpertsDesc dn_desc;
  dn_desc.format = ts::blocks::MoeExpertFormat::kBF16;
  dn_desc.num_experts = num_experts;
  dn_desc.n = width;
  dn_desc.k = ffn;
  dn_desc.data = d_dn.data();

  REQUIRE_OK(ts::blocks::moe_gate_up_silu(*ctx.stream, d_x.as<const uint16_t>(), width, gu_desc,
                                          d_ids.as<const int32_t>(), d_act.value().as<uint16_t>(), tokens, top_k));
  REQUIRE_OK(ts::blocks::moe_down_combine(*ctx.stream, d_act.value().as<const uint16_t>(), dn_desc,
                                          d_ids.as<const int32_t>(), d_wts.as<const float>(),
                                          d_shared.as<const uint16_t>(), width, nullptr, 0,
                                          d_out.value().as<uint16_t>(), width, tokens, top_k));

  auto got = download_vec<uint16_t>(*ctx.dev, *ctx.stream, d_out.value(), static_cast<size_t>(tokens) * width);

  // CPU reference.
  for (int t = 0; t < tokens; ++t) {
    std::vector<float> ref_out(width, 0.0f);
    for (int s = 0; s < top_k; ++s) {
      const int e = h_ids[static_cast<size_t>(t) * top_k + s];
      const float w = h_wts[static_cast<size_t>(t) * top_k + s];
      std::vector<float> act(ffn, 0.0f);
      for (int m = 0; m < ffn; ++m) {
        float g = 0.0f;
        float u = 0.0f;
        const size_t g_row = (static_cast<size_t>(e) * (2 * ffn) + m) * width;
        const size_t u_row = (static_cast<size_t>(e) * (2 * ffn) + ffn + m) * width;
        for (int c = 0; c < width; ++c) {
          const float xv = bf16_bits_to_float(h_x[static_cast<size_t>(t) * width + c]);
          g += bf16_bits_to_float(h_gu[g_row + c]) * xv;
          u += bf16_bits_to_float(h_gu[u_row + c]) * xv;
        }
        act[m] = bf16_bits_to_float(float_to_bf16_bits(silu_f(g) * u));
      }
      for (int d = 0; d < width; ++d) {
        float acc = 0.0f;
        const size_t d_row = (static_cast<size_t>(e) * width + d) * ffn;
        for (int m = 0; m < ffn; ++m) {
          acc += bf16_bits_to_float(h_dn[d_row + m]) * act[m];
        }
        ref_out[d] += w * acc;
      }
    }
    for (int d = 0; d < width; ++d) {
      ref_out[d] += bf16_bits_to_float(h_shared[static_cast<size_t>(t) * width + d]);
      const float got_f = bf16_bits_to_float(got[static_cast<size_t>(t) * width + d]);
      CHECK_NEAR(got_f, ref_out[d], 3e-2f + 2e-2f * std::fabs(ref_out[d]));
    }
  }
}

TEST(metal_dspark_rmsnorm_and_gather_capture) {
  GpuCtx ctx = open_gpu_or_skip();
  Rng rng(0xCAFEBABEULL);

  const int tokens = 4;
  const int width = 128;
  const float eps = 1e-5f;

  std::vector<uint16_t> h_x(static_cast<size_t>(tokens) * width);
  std::vector<float> h_gain(width);
  for (uint16_t& v : h_x) v = float_to_bf16_bits(static_cast<float>(rng.normal()));
  for (float& g : h_gain) g = static_cast<float>(0.5 + rng.uniform());

  Buffer d_x = upload_vec(*ctx.dev, h_x);
  Buffer d_gain = upload_vec(*ctx.dev, h_gain);
  auto d_y = ctx.dev->alloc(h_x.size() * sizeof(uint16_t));
  REQUIRE_OK(d_y);

  REQUIRE_OK(ts::blocks::dspark_rmsnorm(*ctx.stream, d_x.as<const uint16_t>(), width, d_y.value().as<uint16_t>(), width,
                                        d_gain.as<const float>(), tokens, width, eps));
  REQUIRE_OK(ts::blocks::dspark_rmsnorm_inplace(*ctx.stream, d_x.as<uint16_t>(), width, d_gain.as<const float>(),
                                                tokens, width, eps));

  auto got_oop = download_vec<uint16_t>(*ctx.dev, *ctx.stream, d_y.value(), h_x.size());
  auto got_inp = download_vec<uint16_t>(*ctx.dev, *ctx.stream, d_x, h_x.size());

  for (int t = 0; t < tokens; ++t) {
    float ss = 0.0f;
    for (int i = 0; i < width; ++i) {
      const float v = bf16_bits_to_float(h_x[static_cast<size_t>(t) * width + i]);
      ss += v * v;
    }
    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(width) + eps);
    for (int i = 0; i < width; ++i) {
      const size_t idx = static_cast<size_t>(t) * width + i;
      const float want = bf16_bits_to_float(h_x[idx]) * inv * h_gain[i];
      CHECK_EQ(got_oop[idx], got_inp[idx]);
      CHECK_NEAR(bf16_bits_to_float(got_oop[idx]), want, 2e-2f + 1e-2f * std::fabs(want));
    }
  }

  // Test dspark_capture_layer + dspark_gather_rows (including negative index -> zero row).
  const int ld_cap = 2 * width;
  auto d_cap = ctx.dev->alloc(static_cast<size_t>(tokens) * ld_cap * sizeof(uint16_t));
  REQUIRE_OK(d_cap);
  REQUIRE_OK(ts::blocks::dspark_capture_layer(*ctx.stream, d_y.value().as<const uint16_t>(), width,
                                              d_cap.value().as<uint16_t>(), ld_cap, /*capture_idx=*/1, tokens, width));
  std::vector<int32_t> h_idx = {2, -1, 0};
  Buffer d_idx = upload_vec(*ctx.dev, h_idx);
  auto d_gath = ctx.dev->alloc(h_idx.size() * ld_cap * sizeof(uint16_t));
  REQUIRE_OK(d_gath);
  REQUIRE_OK(ts::blocks::dspark_gather_rows(*ctx.stream, d_cap.value().as<const uint16_t>(), ld_cap,
                                            d_idx.as<const int32_t>(), d_gath.value().as<uint16_t>(), ld_cap,
                                            static_cast<int>(h_idx.size()), ld_cap));
  auto got_gath = download_vec<uint16_t>(*ctx.dev, *ctx.stream, d_gath.value(), h_idx.size() * ld_cap);
  for (int i = 0; i < width; ++i) {
    CHECK_EQ(got_gath[0 * ld_cap + width + i], got_oop[2 * width + i]);
    CHECK_EQ(got_gath[1 * ld_cap + width + i], uint16_t{0});
    CHECK_EQ(got_gath[2 * ld_cap + width + i], got_oop[0 * width + i]);
  }
}

TEST(metal_dspark_topk_f32_rows) {
  GpuCtx ctx = open_gpu_or_skip();
  Rng rng(0xDEADBEEFULL);

  const int rows = 4;
  const int cols = 257;
  const int ld = 288;
  const int k = 8;

  std::vector<float> h_logits(static_cast<size_t>(rows) * ld, -999.0f);
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      h_logits[static_cast<size_t>(r) * ld + c] = static_cast<float>(rng.normal() * 4.0);
    }
    // Inject an exact tie on row 0: smaller index (13) must beat larger index (140).
    if (r == 0) {
      h_logits[13] = 42.0f;
      h_logits[140] = 42.0f;
    }
  }

  Buffer d_logits = upload_vec(*ctx.dev, h_logits);
  auto d_ids = ctx.dev->alloc(static_cast<size_t>(rows) * k * sizeof(int32_t));
  auto d_vals = ctx.dev->alloc(static_cast<size_t>(rows) * k * sizeof(float));
  REQUIRE_OK(d_ids);
  REQUIRE_OK(d_vals);

  REQUIRE_OK(ts::blocks::dspark_topk_f32_rows(*ctx.stream, d_logits.as<const float>(), rows, ld, cols, k,
                                              d_ids.value().as<int32_t>(), d_vals.value().as<float>()));

  auto got_ids = download_vec<int32_t>(*ctx.dev, *ctx.stream, d_ids.value(), static_cast<size_t>(rows) * k);
  auto got_vals = download_vec<float>(*ctx.dev, *ctx.stream, d_vals.value(), static_cast<size_t>(rows) * k);

  for (int r = 0; r < rows; ++r) {
    std::vector<int> order(cols);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
      return h_logits[static_cast<size_t>(r) * ld + a] > h_logits[static_cast<size_t>(r) * ld + b];
    });
    for (int j = 0; j < k; ++j) {
      const size_t idx = static_cast<size_t>(r) * k + j;
      CHECK_EQ(got_ids[idx], order[j]);
      CHECK_NEAR(got_vals[idx], h_logits[static_cast<size_t>(r) * ld + order[j]], 1e-6f);
    }
  }
}

TEST(metal_dspark_grouped_conv) {
  GpuCtx ctx = open_gpu_or_skip();
  Rng rng(0x11223344ULL);

  const int block_size = 4;
  const int hidden = 64;
  const int group_size = 16;
  const int num_groups = hidden / group_size;
  const int taps = 2;
  const int ld_proj = 2 * taps * num_groups;

  std::vector<uint16_t> h_x(static_cast<size_t>(block_size) * hidden);
  std::vector<uint16_t> h_proj(static_cast<size_t>(block_size) * ld_proj);
  std::vector<uint16_t> h_base(static_cast<size_t>(2) * taps * hidden);
  std::vector<uint16_t> h_res(static_cast<size_t>(block_size) * hidden);
  for (uint16_t& v : h_x) v = float_to_bf16_bits(static_cast<float>(rng.normal() * 0.5));
  for (uint16_t& v : h_proj) v = float_to_bf16_bits(static_cast<float>(rng.normal() * 0.25));
  for (uint16_t& v : h_base) v = float_to_bf16_bits(static_cast<float>(rng.normal() * 0.25));
  for (uint16_t& v : h_res) v = float_to_bf16_bits(static_cast<float>(rng.normal() * 0.3));

  Buffer d_x = upload_vec(*ctx.dev, h_x);
  Buffer d_proj = upload_vec(*ctx.dev, h_proj);
  Buffer d_base = upload_vec(*ctx.dev, h_base);
  Buffer d_res = upload_vec(*ctx.dev, h_res);
  auto d_out = ctx.dev->alloc(h_x.size() * sizeof(uint16_t));
  REQUIRE_OK(d_out);

  for (int side : {0, 1}) {
    const uint16_t* res_ptr = side == 1 ? d_res.as<const uint16_t>() : nullptr;
    REQUIRE_OK(ts::blocks::dspark_grouped_conv(*ctx.stream, d_x.as<const uint16_t>(), hidden, d_proj.as<const uint16_t>(),
                                               ld_proj, d_base.as<const uint16_t>(), res_ptr, hidden,
                                               d_out.value().as<uint16_t>(), hidden, block_size, hidden, group_size,
                                               taps, side));
    auto got = download_vec<uint16_t>(*ctx.dev, *ctx.stream, d_out.value(), h_x.size());

    const int side_off = side * taps;
    for (int t = 0; t < block_size; ++t) {
      for (int c = 0; c < hidden; ++c) {
        const int g = c / group_size;
        float acc = 0.0f;
        for (int k = 0; k < taps; ++k) {
          if (t >= k) {
            const float bk = bf16_bits_to_float(h_base[static_cast<size_t>(side_off + k) * hidden + c]);
            const float dk = bf16_bits_to_float(
                h_proj[static_cast<size_t>(t) * ld_proj + static_cast<size_t>(side_off + k) * num_groups + g]);
            const float xv = bf16_bits_to_float(h_x[static_cast<size_t>(t - k) * hidden + c]);
            acc += (bk + dk) * xv;
          }
        }
        if (side == 1) acc += bf16_bits_to_float(h_res[static_cast<size_t>(t) * hidden + c]);
        const float got_f = bf16_bits_to_float(got[static_cast<size_t>(t) * hidden + c]);
        CHECK_NEAR(got_f, acc, 2e-2f + 1e-2f * std::fabs(acc));
      }
    }
  }
}

TEST(metal_dspark_attention_pipeline) {
  GpuCtx ctx = open_gpu_or_skip();
  Rng rng(0x99887766ULL);

  const int ctx_len = 3;
  const int block_size = 4;
  const int n_heads = 4;
  const int n_kv_heads = 2;
  const int head_dim = 128;
  const int q_dim = n_heads * head_dim;
  const int kv_dim = n_kv_heads * head_dim;
  const float eps = 1e-5f;
  const float rope_theta = 10000.0f;

  std::vector<uint16_t> h_k_in(static_cast<size_t>(ctx_len) * kv_dim);
  std::vector<uint16_t> h_v_in(static_cast<size_t>(ctx_len) * kv_dim);
  std::vector<uint16_t> h_q_blk(static_cast<size_t>(block_size) * q_dim);
  std::vector<uint16_t> h_k_blk(static_cast<size_t>(block_size) * kv_dim);
  std::vector<uint16_t> h_v_blk(static_cast<size_t>(block_size) * kv_dim);
  std::vector<float> h_q_norm(head_dim, 1.0f);
  std::vector<float> h_k_norm(head_dim, 1.0f);
  for (uint16_t& v : h_k_in) v = float_to_bf16_bits(static_cast<float>(rng.normal() * 0.3));
  for (uint16_t& v : h_v_in) v = float_to_bf16_bits(static_cast<float>(rng.normal() * 0.3));
  for (uint16_t& v : h_q_blk) v = float_to_bf16_bits(static_cast<float>(rng.normal() * 0.3));
  for (uint16_t& v : h_k_blk) v = float_to_bf16_bits(static_cast<float>(rng.normal() * 0.3));
  for (uint16_t& v : h_v_blk) v = float_to_bf16_bits(static_cast<float>(rng.normal() * 0.3));

  std::vector<int32_t> h_iota = {0, 1, 2};
  Buffer d_k_in = upload_vec(*ctx.dev, h_k_in);
  Buffer d_v_in = upload_vec(*ctx.dev, h_v_in);
  Buffer d_q_blk = upload_vec(*ctx.dev, h_q_blk);
  Buffer d_k_blk = upload_vec(*ctx.dev, h_k_blk);
  Buffer d_v_blk = upload_vec(*ctx.dev, h_v_blk);
  Buffer d_q_norm = upload_vec(*ctx.dev, h_q_norm);
  Buffer d_k_norm = upload_vec(*ctx.dev, h_k_norm);
  Buffer d_iota = upload_vec(*ctx.dev, h_iota);
  auto d_k_ctx = ctx.dev->alloc(static_cast<size_t>(ctx_len) * kv_dim * sizeof(uint16_t));
  auto d_v_ctx = ctx.dev->alloc(static_cast<size_t>(ctx_len) * kv_dim * sizeof(uint16_t));
  auto d_att = ctx.dev->alloc(static_cast<size_t>(block_size) * q_dim * sizeof(uint16_t));
  REQUIRE_OK(d_k_ctx);
  REQUIRE_OK(d_v_ctx);
  REQUIRE_OK(d_att);

  REQUIRE_OK(ts::blocks::dspark_scatter_ctx_kv(*ctx.stream, d_k_in.as<const uint16_t>(), d_v_in.as<const uint16_t>(),
                                               kv_dim, d_k_norm.as<const float>(), d_k_ctx.value().as<uint16_t>(),
                                               d_v_ctx.value().as<uint16_t>(), d_iota.as<const int32_t>(),
                                               d_iota.as<const int32_t>(), ctx_len, n_kv_heads, head_dim, eps,
                                               rope_theta, ctx_len));
  REQUIRE_OK(ts::blocks::dspark_blk_qk_norm_rope(*ctx.stream, d_q_blk.as<uint16_t>(), q_dim, d_k_blk.as<uint16_t>(),
                                                 kv_dim, d_q_norm.as<const float>(), d_k_norm.as<const float>(),
                                                 block_size, ctx_len, n_heads, n_kv_heads, head_dim, eps, rope_theta));
  REQUIRE_OK(ts::blocks::dspark_blk_gqa_sdpa(*ctx.stream, d_q_blk.as<const uint16_t>(), q_dim,
                                             d_k_blk.as<const uint16_t>(), d_v_blk.as<const uint16_t>(), kv_dim,
                                             d_k_ctx.value().as<const uint16_t>(), d_v_ctx.value().as<const uint16_t>(),
                                             d_att.value().as<uint16_t>(), q_dim, block_size, ctx_len, n_heads,
                                             n_kv_heads, head_dim));

  auto got_q = download_vec<uint16_t>(*ctx.dev, *ctx.stream, d_q_blk, h_q_blk.size());
  auto got_k_blk = download_vec<uint16_t>(*ctx.dev, *ctx.stream, d_k_blk, h_k_blk.size());
  auto got_k_ctx = download_vec<uint16_t>(*ctx.dev, *ctx.stream, d_k_ctx.value(), h_k_in.size());
  auto got_v_ctx = download_vec<uint16_t>(*ctx.dev, *ctx.stream, d_v_ctx.value(), h_v_in.size());
  auto got_att = download_vec<uint16_t>(*ctx.dev, *ctx.stream, d_att.value(), h_q_blk.size());

  // Verify v_ctx copy is exact.
  for (size_t i = 0; i < h_v_in.size(); ++i) CHECK_EQ(got_v_ctx[i], h_v_in[i]);

  // Verify SDPA output against CPU reference using the normalized+rotated Q/K tensors.
  const int total_k = ctx_len + block_size;
  const int group = n_heads / n_kv_heads;
  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));

  for (int t = 0; t < block_size; ++t) {
    for (int h = 0; h < n_heads; ++h) {
      const int kh = h / group;
      std::vector<float> scores(total_k);
      float mx = -std::numeric_limits<float>::infinity();
      for (int s = 0; s < total_k; ++s) {
        const uint16_t* kptr = (s < ctx_len) ? (got_k_ctx.data() + static_cast<size_t>(s) * kv_dim + kh * head_dim)
                                             : (got_k_blk.data() + static_cast<size_t>(s - ctx_len) * kv_dim + kh * head_dim);
        const uint16_t* qptr = got_q.data() + static_cast<size_t>(t) * q_dim + h * head_dim;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) dot += bf16_bits_to_float(qptr[d]) * bf16_bits_to_float(kptr[d]);
        scores[s] = dot * inv_sqrt_d;
        mx = std::max(mx, scores[s]);
      }
      float sum = 0.0f;
      for (int s = 0; s < total_k; ++s) {
        scores[s] = std::exp(scores[s] - mx);
        sum += scores[s];
      }
      for (int d = 0; d < head_dim; ++d) {
        float acc = 0.0f;
        for (int s = 0; s < total_k; ++s) {
          const uint16_t* vptr = (s < ctx_len)
                                     ? (got_v_ctx.data() + static_cast<size_t>(s) * kv_dim + kh * head_dim)
                                     : (h_v_blk.data() + static_cast<size_t>(s - ctx_len) * kv_dim + kh * head_dim);
          acc += (scores[s] / sum) * bf16_bits_to_float(vptr[d]);
        }
        const float got_f = bf16_bits_to_float(got_att[static_cast<size_t>(t) * q_dim + h * head_dim + d]);
        CHECK_NEAR(got_f, acc, 2e-2f + 1e-2f * std::fabs(acc));
      }
    }
  }
}
