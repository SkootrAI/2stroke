// GPU unit tests for Metal (and portable GPU) dense Q8/Q6, Sparse MoE (blocks/moe_ops.h),
// and DSpark block-diffusion drafter ops (blocks/dspark_ops.h).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

#include "backend/backend.h"
#include "blocks/attn_kv.h"
#include "blocks/dspark_ops.h"
#include "blocks/fp8.h"
#include "blocks/gdn.h"
#include "blocks/moe_ops.h"
#include "blocks/nemochonk_dsa.h"
#include "blocks/nemochonk_ops.h"
#include "blocks/qwen4_ops.h"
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

// MTP sync uses both short accepted spans and entire prefill chunks.
TEST(attn_kv_write_only) {
  using namespace ts::blocks;
  GpuCtx ctx = open_gpu_or_skip();
  auto& dev = *ctx.dev;
  auto& stream = *ctx.stream;
  const AttnShape shape{4, 1, 256};
  AttnOptions opts;
  opts.rot_dim = 64;
  auto rope = upload_vec(dev, rope_turns(1000000.0, opts.rot_dim));
  auto gain = upload_vec(dev, std::vector<uint16_t>(256, float_to_bf16_bits(1.0f)));
  for (int n : {3, 256}) {
    const int blocks = (n + kKvBlockTokens - 1) / kKvBlockTokens;
    std::vector<int32_t> ids(blocks), pos(n);
    std::iota(ids.begin(), ids.end(), 0);
    std::iota(pos.begin(), pos.end(), 0);
    auto table = upload_vec(dev, ids);
    auto positions = upload_vec(dev, pos);
    auto rows = upload_vec(dev, std::vector<int32_t>(n, 0));
    auto offsets = upload_vec(dev, std::vector<int32_t>{0, n});
    std::vector<uint16_t> input(n * 6 * 256);
    for (size_t i = 0; i < input.size(); ++i)
      input[i] = float_to_bf16_bits((static_cast<int>(i % 31) - 15) * 0.0625f);
    auto qkv = upload_vec(dev, input);
    auto workspace = dev.alloc(attn_prefill_workspace_bytes(shape, opts, n, n));
    REQUIRE_OK(workspace);
    const std::vector<uint16_t> sentinel(n * 4 * 256, 0xdead);
    for (int codec : {kKvFp16, kKvTurboQuant}) {
      const size_t bytes = attn_kv_block_bytes(codec, 1, 256);
      const std::vector<uint8_t> empty(blocks * bytes, 0);
      std::vector<uint8_t> reference;
      for (bool write_only : {false, true}) {
        auto pool = upload_vec(dev, empty);
        auto out = upload_vec(dev, sentinel);
        auto error = upload_vec(dev, std::vector<uint32_t>{0});
        const auto* off = offsets.as<int32_t>();
        AttnPrefillArgs a;
        a.step = {1, n, false, n, off, off, off + 1, off, nullptr, rows.as<int32_t>(), positions.as<int32_t>()};
        a.seqs = {off + 1, error.as<uint32_t>(), 1};
        a.kv = {pool.data(), table.as<int32_t>(), blocks, 1, 1, blocks, kKvBlockTokens, bytes, codec, 1, 256};
        a.qkv = qkv.as<uint16_t>();
        a.qkv_ld = 6 * 256;
        a.q_gain = a.k_gain = gain.as<uint16_t>();
        a.rope = rope.as<uint64_t>();
        a.workspace = workspace.value().data();
        a.out = out.as<uint16_t>();
        a.out_ld = 4 * 256;
        a.kv_write_only = write_only;
        REQUIRE_OK(attn_prefill_kv(stream, shape, opts, a));
        auto cache = download_vec<uint8_t>(dev, stream, pool, empty.size());
        CHECK_EQ(download_vec<uint32_t>(dev, stream, error, 1).front(), 0u);
        CHECK((download_vec<uint16_t>(dev, stream, out, sentinel.size()) == sentinel) == write_only);
        if (write_only) {
          CHECK(cache == reference);
#if defined(TWOSTROKE_HAVE_METAL)
          if (n == 3 && codec == kKvTurboQuant) {
            // A negative position in slot 1 must never select the last block of slot 0.
            auto slots = upload_vec(dev, std::vector<int32_t>{1});
            auto caps = upload_vec(dev, std::vector<int32_t>{n, n});
            auto errors = upload_vec(dev, std::vector<uint32_t>(2));
            auto pages = upload_vec(dev, std::vector<int32_t>{0, 1});
            auto pair = upload_vec(dev, std::vector<uint8_t>(2 * bytes));
            auto bad_pos = upload_vec(dev, std::vector<int32_t>{-1, 0, 1});
            a.step.row_seq = slots.as<int32_t>();
            a.step.tok_pos = bad_pos.as<int32_t>();
            a.seqs = {caps.as<int32_t>(), errors.as<uint32_t>(), 2};
            a.kv = {pair.data(), pages.as<int32_t>(), 2, 2, 1, 1, kKvBlockTokens, bytes, codec, 1, 256};
            REQUIRE_OK(attn_prefill_kv(stream, shape, opts, a));
            auto both = download_vec<uint8_t>(dev, stream, pair, 2 * bytes);
            CHECK(std::equal(empty.begin(), empty.end(), both.begin()));
            CHECK(!std::equal(empty.begin(), empty.end(), both.begin() + bytes));
          }
#endif
        } else {
          CHECK(cache != empty);
          reference = std::move(cache);
        }
      }
    }
  }
}

// An inactive second row forces the per-token GQA kernel on the same cache.
template <int d>
static void check_gqa_verify() {
  using namespace ts::blocks;
  GpuCtx ctx = open_gpu_or_skip();
  auto& dev = *ctx.dev;
  auto& stream = *ctx.stream;
  constexpr int past = 271, n = 5, len = past + n;
  constexpr int heads = 16, kv_heads = 2, ld = (heads + 2 * kv_heads) * d;
  constexpr int blocks = (len + kKvBlockTokens - 1) / kKvBlockTokens;
  const AttnShape shape{heads, kv_heads, d};
  AttnOptions opts;
  opts.rot_dim = 64;
  auto rope = upload_vec(dev, rope_turns(1000000.0, opts.rot_dim));
  auto gain = upload_vec(dev, std::vector<uint16_t>(d, float_to_bf16_bits(1.0f)));
  std::vector<int32_t> ids(blocks), pos(len);
  std::iota(ids.rbegin(), ids.rend(), 0);
  std::iota(pos.begin(), pos.end(), 0);
  auto table = upload_vec(dev, ids);
  auto positions = upload_vec(dev, pos);
  auto rows = upload_vec(dev, std::vector<int32_t>(len, 0));
  auto seq = upload_vec(dev, std::vector<int32_t>{0, -1});
  auto npast = upload_vec(dev, std::vector<int32_t>{past, 0});
  auto counts = upload_vec(dev, std::vector<int32_t>{n, 0});
  auto offsets = upload_vec(dev, std::vector<int32_t>{0, n, n});
  auto full = upload_vec(dev, std::vector<int32_t>{0, len});
  const auto* off = full.as<int32_t>();
  std::vector<uint16_t> input(len * ld);
  for (size_t i = 0; i < input.size(); ++i)
    input[i] = float_to_bf16_bits((static_cast<int>(i % 97) - 48) * 0.015625f);
  auto qkv = upload_vec(dev, input);
  auto workspace = dev.alloc(attn_prefill_workspace_bytes(shape, opts, len, len));
  REQUIRE_OK(workspace);
  auto out = dev.alloc(len * heads * d * sizeof(uint16_t));
  REQUIRE_OK(out);
  for (int codec : {kKvFp16, kKvTurboQuant}) {
    const size_t bytes = attn_kv_block_bytes(codec, kv_heads, d);
    auto pool = upload_vec(dev, std::vector<uint8_t>(blocks * bytes));
    auto error = upload_vec(dev, std::vector<uint32_t>{0});
    AttnPrefillArgs a;
    a.step = {1, len, false, len, off, off, off + 1, off, nullptr, rows.as<int32_t>(), positions.as<int32_t>()};
    a.seqs = {off + 1, error.as<uint32_t>(), 1};
    a.kv = {pool.data(), table.as<int32_t>(), blocks, 1, 1, blocks, kKvBlockTokens, bytes, codec, kv_heads, d};
    a.qkv = qkv.as<uint16_t>();
    a.qkv_ld = ld;
    a.q_gain = a.k_gain = gain.as<uint16_t>();
    a.rope = rope.as<uint64_t>();
    a.workspace = workspace.value().data();
    a.out = out.value().as<uint16_t>();
    a.out_ld = heads * d;
    a.kv_write_only = true;
    REQUIRE_OK(attn_prefill_kv(stream, shape, opts, a));
    a.kv_write_only = false;
    a.qkv += past * ld;
    a.step = {2, n, false, len, seq.as<int32_t>(), npast.as<int32_t>(), counts.as<int32_t>(),
              offsets.as<int32_t>(), nullptr, rows.as<int32_t>(), positions.as<int32_t>() + past};
    for (int window : {0, 17}) {
      opts.sliding_window = window;
      a.step.rows = 2;
      REQUIRE_OK(attn_prefill_kv(stream, shape, opts, a));
      auto ref = download_vec<uint16_t>(dev, stream, out.value(), n * heads * d);
      const std::vector<uint16_t> sentinel(ref.size(), 0xdead);
      REQUIRE_OK(dev.copy_to_device(out.value(), 0, sentinel.data(), sentinel.size() * sizeof(uint16_t)));
      a.step.rows = 1;
      REQUIRE_OK(attn_prefill_kv(stream, shape, opts, a));
      const auto got = download_vec<uint16_t>(dev, stream, out.value(), ref.size());
      if (d == 256) {
        CHECK(got == ref);
#if defined(TWOSTROKE_HAVE_METAL)
        // The first verification query and a plain decode at the same position
        // see identical history, including when the physical blocks are reversed.
        if (codec == kKvTurboQuant) {
          auto span = upload_vec(dev, std::vector<int32_t>{0, 1});
          AttnArgs one;
          one.step = a.step;
          one.step.decode = true;
          one.step.tokens = 1;
          one.step.row_tok0 = span.as<int32_t>();
          one.step.row_ntok = span.as<int32_t>() + 1;
          one.seqs = a.seqs;
          one.kv = a.kv;
          one.qkv = a.qkv;
          one.qkv_ld = ld;
          one.q_gain = one.k_gain = gain.as<uint16_t>();
          one.rope = a.rope;
          one.out = a.out;
          one.out_ld = heads * d;
          REQUIRE_OK(dev.copy_to_device(out.value(), 0, sentinel.data(), heads * d * sizeof(uint16_t)));
          REQUIRE_OK(attn_decode_kv(stream, shape, opts, one));
          const auto single = download_vec<uint16_t>(dev, stream, out.value(), heads * d);
          CHECK(std::equal(single.begin(), single.end(), ref.begin()));
        }
#endif
      } else {
        // The legacy paired D128 kernel sums in reverse order. Allow one BF16 rounding step.
        for (size_t i = 0; i < ref.size(); ++i) {
          const float want = bf16_bits_to_float(ref[i]);
          CHECK_NEAR(bf16_bits_to_float(got[i]), want, 1e-6f + std::abs(want) / 128.0f);
        }
      }
      CHECK_EQ(download_vec<uint32_t>(dev, stream, error, 1).front(), 0u);
    }
  }
}

TEST(metal_gqa_verify) {
  check_gqa_verify<128>();
  check_gqa_verify<256>();
}

// A speculative round can finish blocks containing rejected keys. Replaying the
// accepted prefix plus the next prompt must reproduce a single contiguous prefill.
TEST(qsa_index_continuation) {
  using namespace ts::blocks;
  auto ctx = open_gpu_or_skip();
  auto& dev = *ctx.dev;
  auto& stream = *ctx.stream;
  constexpr int len = 32, ld = 5 * 128, slots = 2;
  AttnOptions opts;
  opts.rot_dim = 64;
  auto rope = upload_vec(dev, rope_turns(1000000.0, opts.rot_dim));
  auto caps = upload_vec(dev, std::vector<int32_t>(slots, len));
  auto error = upload_vec(dev, std::vector<uint32_t>(slots));
  const std::vector<uint16_t> empty(slots * (len / 4) * 128);
  auto cache = upload_vec(dev, empty);
  auto ring = upload_vec(dev, std::vector<float>(slots * 16 * 128));
  auto update = [&](int start, int count, int accepted, int stride, bool enabled = true) {
    // Rows are permuted with a padded row in between.
    auto meta = upload_vec(dev, std::vector<int32_t>{1, -1, 0, start, 0, start, count, 0, count,
                                                     0, count, count, 2 * count});
    std::vector<uint16_t> input(2 * count * ld);
    for (int row = 0; row < 2; ++row) {
      for (int t = 0; t < count; ++t) {
        for (int i = 0; i < 128; ++i) {
          const int v = (row * 13 + (start + t) * 7 + i) % 37 - 18;
          input[(row * count + t) * ld + 512 + i] = float_to_bf16_bits(t < accepted ? v : -v);
        }
      }
    }
    auto qk = upload_vec(dev, input);
    const auto* m = meta.as<int32_t>();
    AttnPrefillArgs a;
    a.step = {3, 2 * count, false, len, m, m + 3, m + 6, m + 9};
    a.seqs = {caps.as<int32_t>(), error.as<uint32_t>(), slots};
    a.kv.blocks_per_seq = len / kKvBlockTokens;
    a.rope = rope.as<uint64_t>();
    a.qsa.qk = qk.as<uint16_t>();
    a.qsa.qk_ld = ld;
    a.qsa.k_cache = cache.as<uint16_t>();
    a.qsa.k_ring = ring.as<float>();
    a.qsa.max_blocks = len / 4;
    a.qsa.ring_size = 0;
    CHECK(!attn_qsa_update(stream, opts, a).is_ok());
    a.qsa.ring_size = stride;
    a.qsa.update_cache = enabled;
    REQUIRE_OK(attn_qsa_update(stream, opts, a));
    REQUIRE_OK(stream.synchronize());
  };
  update(0, 4, 4, 16, false);
  CHECK(download_vec<uint16_t>(dev, stream, cache, empty.size()) == empty);
  const std::vector<int32_t> short_caps(slots, 7);
  REQUIRE_OK(dev.copy_to_device(caps, 0, short_caps.data(), slots * sizeof(int32_t)));
  update(7, 1, 1, 16);
  CHECK(download_vec<uint16_t>(dev, stream, cache, empty.size()) == empty);
  CHECK(download_vec<float>(dev, stream, ring, slots * 16 * 128) == std::vector<float>(slots * 16 * 128));
  caps = upload_vec(dev, std::vector<int32_t>(slots, len));
  update(0, len, len, 4);
  const auto ref = download_vec<uint16_t>(dev, stream, cache, empty.size());
  CHECK(ref != empty);
  for (int accepted : {1, 2, 5, 9}) {
    REQUIRE_OK(dev.copy_to_device(cache, 0, empty.data(), empty.size() * sizeof(uint16_t)));
    update(0, 12, 12, 16);
    update(12, 1, 1, 16);
    update(13, 9, accepted, 16);
    const int next = 13 + accepted;
    update(next, len - next, len - next, 16);
    CHECK(download_vec<uint16_t>(dev, stream, cache, ref.size()) == ref);
  }
}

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

static void check_metal_topk_softmax(GpuCtx& ctx, int tokens, int num_experts, int top_k) {
  std::vector<uint16_t> h_logits(static_cast<size_t>(tokens) * num_experts);
  for (int t = 0; t < tokens; ++t) {
    for (int e = 0; e < num_experts; ++e) {
      float v = -1.5f + 0.25f * static_cast<float>((e * 5 + t * 3) % num_experts);
      // Force an exact tie on token 1 between experts 2 and 7.
      if (t == 1 && (e == 2 || e == 7)) v = 3.0f;
      if (num_experts == 256) {
        if (t == 0) v = 1.0f;  // Equal probabilities must favor smaller IDs.
        if (t == 1) v = e % 32 == 31 ? 5.0f : -5.0f;  // All eight winners in one lane.
        if (t == 2) v = float((e * 13) % 31) * 0.25f;
      }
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

TEST(metal_moe_topk_softmax) {
  GpuCtx ctx = open_gpu_or_skip();
  check_metal_topk_softmax(ctx, 3, 16, 4);
  check_metal_topk_softmax(ctx, 1, 256, 8);
  check_metal_topk_softmax(ctx, 3, 256, 8);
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

// Exercise both nibble positions and every signed E2M1 code in each gate/up row.
// Down projection has unit weights, so it sums each activation row.
static void check_qwen4_nvfp4(int batch) {
  using namespace ts::blocks;
  auto ctx = open_gpu_or_skip();
  auto& dev = *ctx.dev;
  auto& stream = *ctx.stream;
  constexpr int width = 2048, hidden = 512, experts = 8;
  constexpr int count = experts * width * hidden;
  constexpr uint8_t pattern[] = {0x21, 0x43, 0x65, 0x87, 0xa9, 0xcb, 0xed, 0x0f};
  std::vector<uint8_t> packed(count);
  for (int i = 0; i < count; ++i) packed[i] = pattern[i % 8];
  auto codes = upload_vec(dev, packed);
  auto down_codes = upload_vec(dev, std::vector<uint8_t>(count / 2, 0x22));
  auto scales = upload_vec(dev, std::vector<uint8_t>(count / 8, 0x38));
  auto global = upload_vec(dev, std::vector<float>(experts, 1.0f));
  MoeExpertsDesc gate{MoeExpertFormat::kNVFP4, experts, 2 * hidden, width, codes.data(), scales.data(), global.as<float>()};
  MoeExpertsDesc down{MoeExpertFormat::kNVFP4, experts, width, hidden, down_codes.data(), scales.data(), global.as<float>()};
  std::vector<int32_t> ids(batch * experts);
  for (int i = 0; i < batch * experts; ++i) ids[i] = i % experts;
  auto routes = upload_vec(dev, ids);
  std::vector<float> route_weights(ids.size(), 1.0f / experts);
  if (batch == 3) std::fill_n(route_weights.data() + 2 * experts, experts, 0.5f / experts);
  auto weights = upload_vec(dev, route_weights);
  auto offsets = upload_vec(dev, std::vector<int32_t>(experts + 1));
  auto slots = upload_vec(dev, std::vector<int32_t>(ids.size()));
  auto accum = upload_vec(dev, std::vector<float>(batch * width));
  MoeScratch scratch{offsets.as<int32_t>(), slots.as<int32_t>(), accum.as<float>()};
  // The negative half cancels the positive half with an offset of eight.
  // 18/16 - 8*18/1024 + 1/64 = 1. All inputs are exactly representable.
  std::vector<uint16_t> input(batch * width);
  for (int t = 0; t < batch; ++t)
    for (int i = 0; i < 16; ++i) {
      // Exercise both ends of the staged input while preserving the 16-code period.
      const int col = i < 8 ? i : width - 16 + i;
      input[t * width + col] = float_to_bf16_bits((i < 8 ? 1.0f / 16 : 0) + i / 1024.0f + (i == 1 ? 1.0f / 64 : 0));
    }
  if (batch == 3) std::fill_n(input.data() + width, width, 0);
  auto x = upload_vec(dev, input);
  auto act = upload_vec(dev, std::vector<uint16_t>(ids.size() * hidden));
  auto out = upload_vec(dev, std::vector<uint16_t>(batch * width));
  REQUIRE_OK(moe_gate_up_silu(stream, x.as<uint16_t>(), width, gate, routes.as<int32_t>(), act.as<uint16_t>(),
                              batch, experts, &scratch));
#if defined(TWOSTROKE_HAVE_METAL)
  if (batch == 5) CHECK(scratch.smallb_packed);
#endif
  REQUIRE_OK(moe_down_combine(stream, act.as<uint16_t>(), down, routes.as<int32_t>(), weights.as<float>(),
                             nullptr, 0, nullptr, 0, out.as<uint16_t>(), width, batch, experts, &scratch));
  const auto got = download_vec<uint16_t>(dev, stream, out, batch * width);
  const auto expected = float_to_bf16_bits(silu_f(1.0f) * hidden);
  for (int t = 0; t < batch; ++t) {
    uint16_t value = expected;
    if (batch == 3 && t == 1) value = 0;
    if (batch == 3 && t == 2) value = float_to_bf16_bits(silu_f(1.0f) * hidden * 0.5f);
    auto row = got.begin() + t * width;
    CHECK(std::all_of(row, row + width, [value](uint16_t y) { return y == value; }));
  }
}

TEST(moe_nvfp4_single_token) { check_qwen4_nvfp4(1); }

#if defined(TWOSTROKE_HAVE_METAL)
TEST(metal_moe_nvfp4_prefill_order) {
  using namespace ts::blocks;
  auto ctx = open_gpu_or_skip();
  auto& dev = *ctx.dev;
  constexpr int batch = 33, width = 2048, ld = width + 16, k = 512, top = 8;
  constexpr int rows = batch * top;
  // Each expert spans two tiles. Expert order deliberately differs from slot order.
  constexpr int route[] = {0, 2, 1, 3, 4, 5, 6, 7};
  // Keep tiny values in FP32 routing weights. Activations pass through FP16.
  constexpr float factors[] = {0.125f, 0x1p-28f, 0.125f, 0x1p-23f, 0, 0, 0, 0};
  std::vector<float> coeff(rows);
  std::vector<int32_t> offsets(top + 1), slots(rows), ids(rows);
  std::vector<uint16_t> x(rows * k);
  for (int e = 0; e <= top; ++e) offsets[e] = e * batch;
  for (int i = 0; i < rows; ++i) {
    ids[i] = route[i % top];
    slots[ids[i] * batch + i / top] = i;
    x[i * k] = float_to_bf16_bits(i % top == 2 ? -1.0f : 1.0f);
    coeff[i] = factors[i % top];
  }
  auto codes = upload_vec(dev, std::vector<uint8_t>(top * width * k / 2, 0x22));
  auto scales = upload_vec(dev, std::vector<uint8_t>(top * width * k / 16, 0x38));
  auto gs = upload_vec(dev, std::vector<float>(top, 1.0f));
  MoeExpertsDesc down{MoeExpertFormat::kNVFP4, top, width, k, codes.data(), scales.data(), gs.as<float>()};
  auto act = upload_vec(dev, x);
  auto routes = upload_vec(dev, ids);
  auto weights = upload_vec(dev, coeff);
  auto ranges = upload_vec(dev, offsets);
  auto indices = upload_vec(dev, slots);
  auto accum = upload_vec(dev, std::vector<float>(rows * width));
  MoeScratch scratch{ranges.as<int32_t>(), indices.as<int32_t>(), accum.as<float>()};
  auto out = upload_vec(dev, std::vector<uint16_t>(batch * ld, 0xdead));
  scratch.ordered_tokens = batch;
  for (int repeat = 0; repeat < 3; ++repeat) {
    REQUIRE_OK(moe_down_combine(*ctx.stream, act.as<uint16_t>(), down, routes.as<int32_t>(), weights.as<float>(),
                                nullptr, 0, nullptr, 0, out.as<uint16_t>(), ld, batch, top, &scratch));
    auto got = download_vec<uint16_t>(dev, *ctx.stream, out, batch * ld);
    for (int t = 0; t < batch; ++t) {
      auto row = got.begin() + t * ld;
      // In slot order the tiny term rounds away before cancellation.
      CHECK(std::all_of(row, row + width, [](uint16_t y) {
        return bf16_bits_to_float(y) == 0x1p-23f;
      }));
      CHECK(std::all_of(row + width, row + ld, [](uint16_t y) { return y == 0xdead; }));
    }
  }
}

TEST(metal_moe_nvfp4_three_tokens) { check_qwen4_nvfp4(3); }
TEST(metal_moe_nvfp4_small_batch) { check_qwen4_nvfp4(5); }
#endif

#if defined(TWOSTROKE_HAVE_METAL) || defined(TWOSTROKE_HAVE_HIP)
static void check_qwen4_hc_fp8(int tokens) {
  using namespace ts::blocks;
  auto ctx = open_gpu_or_skip();
  auto& dev = *ctx.dev;
  auto& stream = *ctx.stream;
  constexpr int width = 2048, channels = 4, rank = 256, n = channels * width, ld = 320;
  constexpr float inputs[] = {1.0f, -1.0f, 2.0f};
  std::vector<uint16_t> xs(n * tokens);
  for (int t = 0; t < tokens; ++t)
    std::fill_n(xs.data() + t * n, n, float_to_bf16_bits(inputs[t]));
  auto x = upload_vec(dev, xs);
  // Each half of the input contributes one signed term, including the four injection rows.
  std::vector<uint8_t> codes((rank + channels) * n);
  for (int r = 0; r < rank + channels; ++r) {
    const int c = (r * 127) % (n / 2);
    codes[r * n + c] = codes[r * n + c + n / 2] = r & 1 ? 0xb8 : 0x38;
  }
  auto weights = upload_vec(dev, codes);
  std::vector<float> down_scales(rank + channels, 2.0f);
  for (int r = rank; r < rank + channels; ++r) down_scales[r] = float(3 + r - rank);
  auto scales = upload_vec(dev, down_scales);
  auto down = upload_vec(dev, std::vector<uint16_t>(ld * tokens, 0xdead));
  Fp8Args a;
  a.w.format = MatrixFormat::kFP8;
  a.w.n = rank + channels;
  a.w.k = n;
  a.w.data = weights.data();
  a.w.scales = scales.data();
  a.tokens = tokens;
  a.x = x.as<uint16_t>();
  a.ldx = n;
  a.y = down.data();
  a.ldy = ld;
  REQUIRE_OK(fp8_gemv(stream, a));
  const auto got = download_vec<uint16_t>(dev, stream, down, ld * tokens);
  for (int t = 0; t < tokens; ++t) {
    for (int r = 0; r < rank + channels; ++r)
      CHECK_EQ(bf16_bits_to_float(got[t * ld + r]), inputs[t] * (r & 1 ? -2.0f : 2.0f) * down_scales[r]);
    for (int r = rank + channels; r < ld; ++r) CHECK_EQ(got[t * ld + r], 0xdead);
  }

  std::vector<uint8_t> up_codes(n * rank);
  for (int r = 0; r < n; ++r) up_codes[r * rank + r % rank] = 0x38;
  auto up = upload_vec(dev, up_codes);
  // Select a different stream for each output and give each stream its own scale.
  std::vector<uint16_t> norm(n * tokens);
  std::vector<float> row_scale(n);
  for (int r = 0; r < n; ++r) {
    const int channel = r / width;
    for (int t = 0; t < tokens; ++t)
      if ((r % width + t) % channels == channel) norm[t * n + r] = float_to_bf16_bits(4.0f);
    row_scale[r] = (r & 8 ? 0.125f : 0.25f) * (1 << channel);
  }
  auto h = upload_vec(dev, norm);
  auto up_scales = upload_vec(dev, row_scale);
  auto y = upload_vec(dev, std::vector<uint16_t>(width * tokens));
  a.w.n = n;
  a.w.k = rank;
  a.w.data = up.data();
  a.w.scales = up_scales.data();
  REQUIRE_OK(qwen4_hc_silu_up_mix_fp8(stream, h.as<uint16_t>(), down.as<uint16_t>(), ld, a.w,
                                     y.as<uint16_t>(), width, tokens, channels, width, rank));
  const auto mixed = download_vec<uint16_t>(dev, stream, y, width * tokens);
  for (int t = 0; t < tokens; ++t)
    for (int i = 0; i < width; ++i) {
      const float z = inputs[t] * (i & 1 ? -1.0f : 1.0f);
      const float act = bf16_bits_to_float(float_to_bf16_bits(silu_f(z)));
      const float scale = row_scale[((i + t) % channels) * width + i];
      CHECK_EQ(mixed[t * width + i], float_to_bf16_bits(sigmoid_f(act * scale)));
    }
}

TEST(qwen4_hc_fp8_single_token) { check_qwen4_hc_fp8(1); }
#if defined(TWOSTROKE_HAVE_METAL)
TEST(qwen4_hc_fp8_three_tokens) { check_qwen4_hc_fp8(3); }

TEST(metal_gdn_commit_replay_exact) {
  using namespace ts::blocks;
  auto ctx = open_gpu_or_skip();
  auto& dev = *ctx.dev;
  auto& stream = *ctx.stream;
  REQUIRE(gdn_supports_commit_replay());
  GdnArgs a;
  a.shape.v_heads = 32;
  a.shape.gate_sigmoid = true;
  a.qkv_ld = a.z_ld = a.shape.qkv_dim() + a.shape.v_dim();
  a.a_ld = a.b_ld = 2 * a.shape.v_heads;
  a.out_ld = a.shape.v_dim();
  a.seqs.max_seqs = 2;
  a.fixed_stride = a.shape.layer_state_bytes() + 256;
  a.step.decode = false;
  a.step.rows = 1;
  auto seq = upload_vec<int32_t>(dev, {1});
  a.step.row_seq = seq.as<int32_t>();
  Rng rng(0x47444eULL);
  auto values = [&](size_t n) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = float_to_bf16_bits(static_cast<float>(rng.normal() * 0.25));
    return v;
  };
  auto conv = upload_vec(dev, values(a.shape.qkv_dim() * a.shape.conv_kernel));
  auto alog = upload_vec(dev, values(a.shape.v_heads));
  auto bias = upload_vec(dev, values(a.shape.v_heads));
  auto norm = upload_vec(dev, values(a.shape.head_dim));
  auto ab = upload_vec(dev, values(6 * a.a_ld));
  a.conv_weight = conv.as<uint16_t>();
  a.a_log_bf16 = alog.as<uint16_t>();
  a.dt_bias = bias.as<uint16_t>();
  a.norm_weight = norm.as<uint16_t>();
  a.a = ab.as<uint16_t>();
  a.b = a.a + a.shape.v_heads;
  const auto initial = values(2 * a.fixed_stride / sizeof(uint16_t));
  const auto inputs = values(6 * a.qkv_ld);
  auto forward = [&](Buffer& state, int n, Buffer* save) {
    auto count = upload_vec<int32_t>(dev, {n});
    auto start = upload_vec<int32_t>(dev, {0, n});
    auto qkv = upload_vec(dev, inputs);  // Convolution overwrites its inputs.
    auto out = upload_vec(dev, std::vector<uint16_t>(n * a.out_ld, save ? 0x5555 : 0xaaaa));
    a.step.tokens = n;
    a.step.row_ntok = count.as<int32_t>();
    a.step.row_tok0 = start.as<int32_t>();
    a.fixed_data = state.data();
    a.save_steps = save ? save->data() : nullptr;
    a.save_max_steps = save ? n - 1 : 0;
    a.save_step_stride = a.fixed_stride;
    a.qkv = qkv.as<uint16_t>();
    a.z = a.qkv + a.shape.qkv_dim();
    a.out = out.as<uint16_t>();
    REQUIRE_OK(gdn_forward(stream, a));
    return download_vec<uint16_t>(dev, stream, out, n * a.out_ld);
  };
  // The grouped prefix retains FP32 recurrence state between tokens. Separate T1 calls round it.
  for (int n = 2; n <= 6; ++n) {
    for (int m = 1; m <= n; ++m) {
      auto save = upload_vec(dev, std::vector<uint8_t>((n - 1) * a.fixed_stride, 0x5a));
      auto expected = upload_vec(dev, initial);
      auto actual = upload_vec(dev, initial);
      const auto prefix = forward(expected, m, nullptr);
      const auto full = forward(actual, n, &save);
      CHECK(std::equal(prefix.begin(), prefix.end(), full.begin()));
      GdnCommitArgs c;
      c.shape = a.shape;
      c.fixed_data = actual.data();
      c.fixed_stride = c.save_step_stride = a.fixed_stride;
      c.save_steps = save.data();
      c.save_max_steps = n - 1;
      c.num_gdn_layers = c.batch = 1;
      c.seqs[0] = 1;
      c.m_steps[0] = n + 1;
      CHECK(gdn_commit_replay(stream, c).code() == ts::StatusCode::kInvalidArgument);
      c.m_steps[0] = m;
      REQUIRE_OK(gdn_commit_replay(stream, c));
      CHECK(download_vec<uint16_t>(dev, stream, actual, initial.size()) ==
            download_vec<uint16_t>(dev, stream, expected, initial.size()));
    }
  }
}

TEST(metal_gdn_single_row_parity) {
  using namespace ts::blocks;
  auto ctx = open_gpu_or_skip();
  auto& dev = *ctx.dev;
  auto& stream = *ctx.stream;
  GdnArgs a;
  a.shape.v_heads = 32;
  a.shape.gate_sigmoid = true;
  a.qkv_ld = a.z_ld = a.shape.qkv_dim() + a.shape.v_dim();
  a.a_ld = a.b_ld = 2 * a.shape.v_heads;
  a.out_ld = a.shape.v_dim();
  a.seqs.max_seqs = 2;
  a.layer_state_offset = 256;
  a.fixed_stride = a.layer_state_offset + a.shape.layer_state_bytes();
  auto seq = upload_vec<int32_t>(dev, {1, 0});
  auto count = upload_vec<int32_t>(dev, {1, 1});
  auto start = upload_vec<int32_t>(dev, {0, 1, 2});
  a.step.row_ntok = count.as<int32_t>();
  a.step.row_tok0 = start.as<int32_t>();
  Rng rng(0x47444eULL);
  auto values = [&](size_t n) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = float_to_bf16_bits(static_cast<float>(rng.normal() * 0.25));
    return v;
  };
  auto conv = upload_vec(dev, values(a.shape.qkv_dim() * a.shape.conv_kernel));
  auto alog = upload_vec(dev, values(a.shape.v_heads));
  auto bias = upload_vec(dev, values(a.shape.v_heads));
  auto norm = upload_vec(dev, values(a.shape.head_dim));
  a.conv_weight = conv.as<uint16_t>();
  a.a_log_bf16 = alog.as<uint16_t>();
  a.dt_bias = bias.as<uint16_t>();
  a.norm_weight = norm.as<uint16_t>();
  const auto initial = values(2 * a.fixed_stride / sizeof(uint16_t));
  auto batch_state = upload_vec(dev, initial);
  auto single_state = upload_vec(dev, initial);
  // Two independent rows keep the reference on the multi-token kernel with the same
  // BF16 state rounding after each step. A two-position prefill would retain FP32 state.
  for (int step = 0; step < 5; ++step) {
    const auto inputs = values(2 * a.qkv_ld);
    auto ab = upload_vec(dev, values(2 * a.a_ld));
    auto run = [&](Buffer& state, int rows) {
      auto qkv = upload_vec(dev, inputs);
      auto out = upload_vec(dev, std::vector<uint16_t>(2 * a.out_ld));
      a.fixed_data = state.data();
      a.step.rows = a.step.tokens = rows;
      for (int i = 0; i < 2; i += rows) {
        a.step.row_seq = seq.as<int32_t>() + i;
        a.qkv = qkv.as<uint16_t>() + i * a.qkv_ld;
        a.z = a.qkv + a.shape.qkv_dim();
        a.a = ab.as<uint16_t>() + i * a.a_ld;
        a.b = a.a + a.shape.v_heads;
        a.out = out.as<uint16_t>() + i * a.out_ld;
        REQUIRE_OK(gdn_forward(stream, a));
      }
      return download_vec<uint16_t>(dev, stream, out, 2 * a.out_ld);
    };
    const auto expected = run(batch_state, 2);
    CHECK(run(single_state, 1) == expected);
    CHECK(download_vec<uint16_t>(dev, stream, single_state, initial.size()) ==
          download_vec<uint16_t>(dev, stream, batch_state, initial.size()));
  }
}
#endif

#endif

#if defined(TWOSTROKE_HAVE_METAL) || defined(TWOSTROKE_HAVE_HIP)
static void check_fp8_projection(int n, int k, bool logits = false) {
  auto ctx = open_gpu_or_skip();
  auto& dev = *ctx.dev;
  const int split = n / 2;
  std::vector<uint8_t> codes(n * k);
  std::vector<uint16_t> input(k), expected(n);
  for (int c = 0; c < k; ++c) input[c] = float_to_bf16_bits(1 + c % 127);
  // One signed term in every 512-column block, including the last packed vector.
  auto dot = [k](int r, int t) {
    int sum = 0;
    for (int c = r % 512; c < k; c += 512) sum += 1 + c % 127 + t;
    return r & 1 ? -sum : sum;
  };
  for (int r = 0; r < n; ++r) {
    for (int c = r % 512; c < k; c += 512) codes[r * k + c] = r & 1 ? 0xb8 : 0x38;
    expected[r] = float_to_bf16_bits(dot(r, 0) * (r < split ? 0.5f : 2.0f));
  }
  auto w = upload_vec(dev, codes);
  auto x = upload_vec(dev, input);
  auto y = upload_vec(dev, std::vector<uint16_t>(n));
  ts::blocks::Fp8Args a;
  a.w.n = n;
  a.w.k = k;
  a.w.format = ts::blocks::MatrixFormat::kFP8;
  a.w.data = w.data();
  a.w.num_segments = 2;
  a.w.segments[0] = {0, split, 1, 0.5f};
  a.w.segments[1] = {split, n, 1, 2.0f};
  a.tokens = 1;
  a.x = x.as<uint16_t>();
  a.ldx = k;
  a.y = y.data();
  a.ldy = n;
  REQUIRE_OK(ts::blocks::fp8_gemv(*ctx.stream, a));
  CHECK(download_vec<uint16_t>(dev, *ctx.stream, y, n) == expected);

  // Also exercise three distinct rows with padded input and output strides.
  const int ldx = k + 64, ldy = n + 128;
  constexpr float values[] = {0.25f, 1.0f, 4.0f, 8.0f};
  std::vector<float> scales(n);
  std::vector<uint16_t> batch(3 * ldx), want(3 * ldy, 0x5555);
  for (int r = 0; r < n; ++r) scales[r] = values[r & 3];
  for (int t = 0; t < 3; ++t) {
    for (int c = 0; c < k; ++c) batch[t * ldx + c] = float_to_bf16_bits(1 + c % 127 + t);
    for (int r = 0; r < n; ++r)
      want[t * ldy + r] = float_to_bf16_bits(dot(r, t) * scales[r]);
  }
  auto row_scales = upload_vec(dev, scales);
  auto inputs = upload_vec(dev, batch);
  auto outputs = upload_vec(dev, std::vector<uint16_t>(want.size(), 0x5555));
  a.w.scales = row_scales.data();
  a.tokens = 3;
  a.x = inputs.as<uint16_t>();
  a.ldx = ldx;
  a.y = outputs.data();
  a.ldy = ldy;
  if (logits) {
    a.y_type = ts::kernels::dense::DType::kF32;
    for (int tokens : {1, 3}) {
      a.tokens = tokens;
      std::vector<float> ref(tokens * ldy, -9999.0f);
      auto out = upload_vec(dev, ref);
      a.y = out.data();
      for (int t = 0; t < tokens; ++t)
        for (int r = 0; r < n; ++r)
          ref[t * ldy + r] = dot(r, t) * scales[r];
      REQUIRE_OK(ts::blocks::fp8_gemv(*ctx.stream, a));
      CHECK(download_vec<float>(dev, *ctx.stream, out, ref.size()) == ref);
    }
    return;
  }
  // Replay a full projection and a single-token view with changed input/output offsets.
  auto extra = upload_vec(dev, std::vector<uint16_t>(ldy + 128, 0x5555));
  REQUIRE_OK(ctx.stream->begin_capture());
  REQUIRE_OK(ts::blocks::fp8_gemv(*ctx.stream, a));
  a.tokens = 1;
  a.x = inputs.as<uint16_t>() + ldx;
  a.y = extra.as<uint16_t>() + 128;
  REQUIRE_OK(ts::blocks::fp8_gemv(*ctx.stream, a));
  auto graph = ctx.stream->end_capture();
  REQUIRE_OK(graph);
  for (int i = 0; i < 2; ++i) REQUIRE_OK((*graph)->launch(*ctx.stream));
  CHECK(download_vec<uint16_t>(dev, *ctx.stream, outputs, want.size()) == want);
  std::vector<uint16_t> expected_extra(ldy + 128, 0x5555);
  std::copy_n(want.data() + ldy, n, expected_extra.data() + 128);
  CHECK(download_vec<uint16_t>(dev, *ctx.stream, extra, expected_extra.size()) == expected_extra);
}
TEST(qwen4_fp8_wide_projection) { check_fp8_projection(12288, 2048); }

#if defined(TWOSTROKE_HAVE_METAL)
TEST(metal_fp8_head_projection) { check_fp8_projection(32768, 2048, true); }

TEST(metal_fp8_output_projections) {
  check_fp8_projection(2048, 4096);
  check_fp8_projection(2048, 512);
}

TEST(metal_fp8_shared_gate) {
  using namespace ts::blocks;
  auto ctx = open_gpu_or_skip();
  auto& dev = *ctx.dev;
  constexpr int n = 512, k = 2048;
  std::vector<uint8_t> gate(n * k), up(n * k);
  constexpr int ldx = k + 16, ldy = n + 16;
  constexpr float values[] = {1.0f, -1.0f, 2.0f};
  std::vector<uint16_t> x(3 * ldx, 0x7fc0);
  std::vector<uint16_t> expected(3 * ldy, 0xdead);
  std::vector<float> gate_scales(n), up_scales(n);
  auto factor = [](int c) { return c & 16 ? 0.5f : 1.0f; };
  for (int t = 0; t < 3; ++t)
    for (int c = 0; c < k; ++c)
      x[t * ldx + c] = float_to_bf16_bits(values[t] * factor(c));
  for (int r = 0; r < n; ++r) {
    gate_scales[r] = r & 4 ? 0.5f : 1.0f;
    up_scales[r] = r & 8 ? 1.0f : 2.0f;
    // Four quarter-weight contributions cover all four SIMD groups.
    for (int c = r; c < k; c += n) {
      gate[r * k + c] = r & 1 ? 0xa8 : 0x28;
      up[r * k + k - 1 - c] = r & 2 ? 0xa8 : 0x28;
    }
    for (int t = 0; t < 3; ++t) {
      const float g = values[t] * factor(r) * gate_scales[r];
      const float u = values[t] * factor(k - 1 - r) * up_scales[r];
      expected[t * ldy + r] = float_to_bf16_bits(silu_f(r & 1 ? -g : g) * (r & 2 ? -u : u));
    }
  }
  auto wg = upload_vec(dev, gate);
  auto wu = upload_vec(dev, up);
  auto sg = upload_vec(dev, gate_scales);
  auto su = upload_vec(dev, up_scales);
  auto input = upload_vec(dev, x);
  Fp8Args a;
  a.w.n = n;
  a.w.k = k;
  a.w.format = MatrixFormat::kFP8;
  a.w.data = wg.data();
  a.w.scales = sg.data();
  a.w_up = a.w;
  a.w_up.data = wu.data();
  a.w_up.scales = su.data();
  a.glu = true;
  a.x = input.as<uint16_t>();
  for (int tokens : {1, 3}) {
    a.ldx = tokens == 1 ? k : ldx;
    a.ldy = tokens == 1 ? n : ldy;
    auto output = upload_vec(dev, std::vector<uint16_t>(tokens * a.ldy, 0xdead));
    a.tokens = tokens;
    a.y = output.data();
    REQUIRE_OK(fp8_gemv(*ctx.stream, a));
    CHECK(download_vec<uint16_t>(dev, *ctx.stream, output, tokens * a.ldy) ==
          std::vector<uint16_t>(expected.begin(), expected.begin() + tokens * a.ldy));
  }
}
#endif

#endif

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

TEST(nemochonk_dsa_all_8_kv_codecs) {
  using namespace ts::blocks;
  GpuCtx ctx = open_gpu_or_skip();
  auto& dev = *ctx.dev;
  auto& stream = *ctx.stream;

  const int heads = 16;
  const int kv_heads = 2;
  const int head_dim = 256;
  const int q_dim = heads * head_dim;
  const int kv_dim = kv_heads * head_dim;
  const int qkv_ld = q_dim + 2 * kv_dim;
  const int seq_len = 24;
  const int dsa_topk = 8;
  const int blocks_per_seq = (seq_len + kKvBlockTokens - 1) / kKvBlockTokens;
  const float score_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

  Rng rng(0x5EED2048u);
  std::vector<uint16_t> h_qkv(static_cast<size_t>(seq_len) * qkv_ld);
  for (size_t i = 0; i < h_qkv.size(); ++i) h_qkv[i] = float_to_bf16_bits(static_cast<float>(2.0 * rng.uniform() - 1.0));

  // Query token is the last position (pos = seq_len - 1), attending over 8 sparse positions.
  std::vector<int32_t> h_sel = {0, 3, 7, 11, 15, 16, 20, seq_len - 1};
  std::vector<int32_t> h_topk_pos(static_cast<size_t>(seq_len) * dsa_topk, -1);
  std::vector<int32_t> h_topk_cnt(seq_len, 0);
  for (int i = 0; i < dsa_topk; ++i) h_topk_pos[static_cast<size_t>(seq_len - 1) * dsa_topk + i] = h_sel[i];
  h_topk_cnt[seq_len - 1] = dsa_topk;

  // CPU FP32 reference for token t = seq_len - 1 over h_sel.
  std::vector<float> ref_out(q_dim, 0.0f);
  const int t_q = seq_len - 1;
  const int group = heads / kv_heads;
  for (int h = 0; h < heads; ++h) {
    const int g = h / group;
    std::vector<float> scores(dsa_topk);
    float mx = -std::numeric_limits<float>::infinity();
    for (int j = 0; j < dsa_topk; ++j) {
      const int pos = h_sel[j];
      float dot = 0.0f;
      for (int d = 0; d < head_dim; ++d) {
        const float qv = bf16_bits_to_float(h_qkv[static_cast<size_t>(t_q) * qkv_ld + h * head_dim + d]);
        const float kv_val = bf16_bits_to_float(h_qkv[static_cast<size_t>(pos) * qkv_ld + q_dim + g * head_dim + d]);
        dot += qv * kv_val;
      }
      scores[j] = dot * score_scale;
      mx = std::max(mx, scores[j]);
    }
    float sum = 0.0f;
    for (int j = 0; j < dsa_topk; ++j) {
      scores[j] = std::exp(scores[j] - mx);
      sum += scores[j];
    }
    for (int d = 0; d < head_dim; ++d) {
      float acc = 0.0f;
      for (int j = 0; j < dsa_topk; ++j) {
        const int pos = h_sel[j];
        const float vv =
            bf16_bits_to_float(h_qkv[static_cast<size_t>(pos) * qkv_ld + q_dim + kv_dim + g * head_dim + d]);
        acc += (scores[j] / sum) * vv;
      }
      ref_out[h * head_dim + d] = acc;
    }
  }

  std::vector<float> h_pair_scales(head_dim);
  for (int d = 0; d < head_dim; ++d) h_pair_scales[d] = 0.75f + 0.5f * static_cast<float>(d % 7) / 6.0f;

  std::vector<int32_t> h_tok_row(seq_len, 0);
  std::vector<int32_t> h_tok_pos(seq_len);
  std::iota(h_tok_pos.begin(), h_tok_pos.end(), 0);
  std::vector<int32_t> h_row_seq = {0};
  std::vector<int32_t> h_row_npast = {0};
  std::vector<int32_t> h_table(blocks_per_seq);
  std::iota(h_table.begin(), h_table.end(), 0);

  auto d_qkv = upload_vec(dev, h_qkv);
  auto d_topk_pos = upload_vec(dev, h_topk_pos);
  auto d_topk_cnt = upload_vec(dev, h_topk_cnt);
  auto d_tok_row = upload_vec(dev, h_tok_row);
  auto d_tok_pos = upload_vec(dev, h_tok_pos);
  auto d_row_seq = upload_vec(dev, h_row_seq);
  auto d_row_npast = upload_vec(dev, h_row_npast);
  auto d_table = upload_vec(dev, h_table);
  auto d_pair = upload_vec(dev, h_pair_scales);
  auto d_out = dev.alloc(static_cast<size_t>(seq_len) * q_dim * sizeof(uint16_t));
  REQUIRE_OK(d_out);

  struct CodecCase {
    int codec;
    const char* name;
    bool needs_pair;
    float max_abs_tol;
  };
  const CodecCase cases[] = {
      {kKvFp16, "fp16", false, 1.5e-2f},
      {kKvTurboQuant, "turbo4", false, 1.2e-1f},
      {kKvFp16Int8Format, "fp16+int8", false, 2.5e-2f},
      {kKvInt8PairFormat, "int8-pair", true, 3.0e-2f},
      {kKvFp16Int4sFormat, "fp16+int4s", false, 1.2e-1f},
      {kKvFp16Nvfp4sFormat, "fp16+nvfp4s", false, 1.4e-1f},
      {kKvInt4, "int4", true, 1.4e-1f},
      {kKvNvfp4, "nvfp4", true, 1.6e-1f},
  };

  StepView step{};
  step.decode = false;
  step.rows = 1;
  step.tokens = seq_len;
  step.kv_len = seq_len;
  step.tok_row = d_tok_row.as<int32_t>();
  step.tok_pos = d_tok_pos.as<int32_t>();
  step.row_seq = d_row_seq.as<int32_t>();
  step.row_npast = d_row_npast.as<int32_t>();
  SeqView seqs{};
  seqs.max_seqs = 1;

  for (const auto& c : cases) {
    const size_t raw_bytes = attn_kv_block_bytes(c.codec, kv_heads, head_dim);
    REQUIRE(raw_bytes > 0);
    const size_t block_bytes = (raw_bytes + 255u) / 256u * 256u;
    auto d_pool = dev.alloc(static_cast<size_t>(blocks_per_seq) * block_bytes);
    REQUIRE_OK(d_pool);

    KvView kv{};
    kv.pool = d_pool.value().data();
    kv.table = d_table.as<int32_t>();
    kv.num_blocks = blocks_per_seq;
    kv.max_seqs = 1;
    kv.layers = 1;
    kv.blocks_per_seq = blocks_per_seq;
    kv.block_tokens = kKvBlockTokens;
    kv.block_bytes = block_bytes;
    kv.codec = c.codec;
    kv.heads = kv_heads;
    kv.head_dim = head_dim;

    const float* ps = c.needs_pair ? d_pair.as<float>() : nullptr;
    REQUIRE_OK(nemochonk_dsa_store_kv(stream, d_qkv.as<uint16_t>(), qkv_ld, q_dim, q_dim + kv_dim, kv, 0, step, seqs,
                                      ps));
    REQUIRE_OK(nemochonk_dsa_sparse_attn(stream, d_qkv.as<uint16_t>(), qkv_ld, kv, 0, d_topk_pos.as<int32_t>(),
                                         d_topk_cnt.as<int32_t>(), d_out.value().as<uint16_t>(), q_dim, step, seqs,
                                         heads, dsa_topk, score_scale, t_q, ps));

    auto got = download_vec<uint16_t>(dev, stream, d_out.value(), static_cast<size_t>(seq_len) * q_dim);
    double dot_num = 0.0, norm_a = 0.0, norm_b = 0.0;
    float max_err = 0.0f;
    for (int i = 0; i < q_dim; ++i) {
      const float g = bf16_bits_to_float(got[static_cast<size_t>(t_q) * q_dim + i]);
      const float r = ref_out[i];
      max_err = std::max(max_err, std::fabs(g - r));
      dot_num += static_cast<double>(g) * static_cast<double>(r);
      norm_a += static_cast<double>(g) * static_cast<double>(g);
      norm_b += static_cast<double>(r) * static_cast<double>(r);
    }
    const double cos_sim = dot_num / (std::sqrt(norm_a * norm_b) + 1e-12);
    CHECK(max_err <= c.max_abs_tol);
    CHECK(cos_sim >= 0.990);
  }
}

TEST(metal_nemochonk_dual_and_add_rmsnorm_bf16) {
  GpuCtx ctx = open_gpu_or_skip();
  auto& dev = *ctx.dev;
  auto& stream = *ctx.stream;
  Rng rng(0xD0A1A0D0ULL);

  const int tokens = 3;
  const int dim = 3072;
  const int ld = 3072;
  const float eps = 1e-5f;

  auto rand_bf16 = [&](size_t n) {
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = float_to_bf16_bits(static_cast<float>(rng.uniform() * 3.0 - 1.5));
    return v;
  };
  auto h_x = rand_bf16(static_cast<size_t>(tokens) * ld);
  auto h_u1 = rand_bf16(static_cast<size_t>(tokens) * ld);
  auto h_u2 = rand_bf16(static_cast<size_t>(tokens) * ld);
  auto h_w1 = rand_bf16(dim);
  auto h_w2 = rand_bf16(dim);

  auto d_x = upload_vec(dev, h_x);
  auto d_u1 = upload_vec(dev, h_u1);
  auto d_u2 = upload_vec(dev, h_u2);
  auto d_w1 = upload_vec(dev, h_w1);
  auto d_w2 = upload_vec(dev, h_w2);
  auto d_o1 = dev.alloc(static_cast<size_t>(tokens) * ld * sizeof(uint16_t));
  auto d_o2 = dev.alloc(static_cast<size_t>(tokens) * ld * sizeof(uint16_t));
  REQUIRE_OK(d_o1);
  REQUIRE_OK(d_o2);

  REQUIRE_OK(ts::blocks::nemochonk_dual_rmsnorm_bf16(stream, d_x.as<uint16_t>(), d_w1.as<uint16_t>(),
                                                     d_o1.value().as<uint16_t>(), d_w2.as<uint16_t>(),
                                                     d_o2.value().as<uint16_t>(), tokens, ld, dim, eps));
  auto got_o1 = download_vec<uint16_t>(dev, stream, d_o1.value(), static_cast<size_t>(tokens) * ld);
  auto got_o2 = download_vec<uint16_t>(dev, stream, d_o2.value(), static_cast<size_t>(tokens) * ld);

  for (int t = 0; t < tokens; ++t) {
    double ss = 0.0;
    for (int d = 0; d < dim; ++d) {
      const float v = bf16_bits_to_float(h_x[static_cast<size_t>(t) * ld + d]);
      ss += static_cast<double>(v) * static_cast<double>(v);
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / dim) + eps);
    for (int d = 0; d < dim; ++d) {
      const size_t idx = static_cast<size_t>(t) * ld + d;
      const float vn = bf16_bits_to_float(h_x[idx]) * inv;
      const float r1 = vn * bf16_bits_to_float(h_w1[d]);
      const float r2 = vn * bf16_bits_to_float(h_w2[d]);
      CHECK_NEAR(bf16_bits_to_float(got_o1[idx]), r1, 2e-2f + 2e-2f * std::fabs(r1));
      CHECK_NEAR(bf16_bits_to_float(got_o2[idx]), r2, 2e-2f + 2e-2f * std::fabs(r2));
    }
  }

  REQUIRE_OK(ts::blocks::nemochonk_add_rmsnorm_bf16(stream, d_x.as<uint16_t>(), d_u1.as<uint16_t>(),
                                                    d_u2.as<uint16_t>(), d_w1.as<uint16_t>(),
                                                    d_o1.value().as<uint16_t>(), tokens, ld, dim, eps));
  auto got_h = download_vec<uint16_t>(dev, stream, d_x, static_cast<size_t>(tokens) * ld);
  auto got_n = download_vec<uint16_t>(dev, stream, d_o1.value(), static_cast<size_t>(tokens) * ld);
  for (int t = 0; t < tokens; ++t) {
    std::vector<float> hv(dim);
    double ss = 0.0;
    for (int d = 0; d < dim; ++d) {
      const size_t idx = static_cast<size_t>(t) * ld + d;
      const float s = bf16_bits_to_float(h_x[idx]) + bf16_bits_to_float(h_u1[idx]) + bf16_bits_to_float(h_u2[idx]);
      hv[d] = bf16_bits_to_float(float_to_bf16_bits(s));
      CHECK_NEAR(bf16_bits_to_float(got_h[idx]), hv[d], 2e-2f + 1e-2f * std::fabs(hv[d]));
      ss += static_cast<double>(hv[d]) * static_cast<double>(hv[d]);
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / dim) + eps);
    for (int d = 0; d < dim; ++d) {
      const size_t idx = static_cast<size_t>(t) * ld + d;
      const float rn = hv[d] * inv * bf16_bits_to_float(h_w1[d]);
      CHECK_NEAR(bf16_bits_to_float(got_n[idx]), rn, 2e-2f + 2e-2f * std::fabs(rn));
    }
  }
}
