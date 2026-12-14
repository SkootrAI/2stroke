// Tests of the linear blocks against the CPU reference (src/ref: matmul, rms_norm) and against each other, in two
// processes (linear_rig.h): twostroke_record_blocks_linear runs the kernels under tools/gpu-guard.sh 0, then
// twostroke_check_blocks_linear checks the records without a device.
//
// Bars: an FP32 result must be within 2e-6 of the reference in relative norm (the
// bar of one branch from equal input), and every element within 2e-6 of the sum of |products| of its row. A BF16 result
// must be the rounding of such a value: half a BF16 step plus that tolerance. Two kernels that see the same values in
// another order (decode and prefill path) are held to the same bar. Everything else is bit for bit.
#include "linear_test_util.h"
#if TS_BLOCKS_RECORD && !TS_BLOCKS_EMU
#include "blocks/fp8.h"
#include "blocks/gdn.h"
#include "blocks/moe_ops.h"
#include "blocks/qwen4_ops.h"
#include "linear_fixed.h"
#endif

using namespace ts;
using namespace ts::blocks_test;
#if TS_BLOCKS_RECORD
using namespace ts::blocks;
#endif

static void check_gdn_proj_exact(const char* name, int tokens) {
  Rig g(name);
#if TS_BLOCKS_RECORD
#if defined(TWOSTROKE_HAVE_HIP) && !TS_BLOCKS_EMU
  const bool supported = tokens == 1 && (g.dev().info().arch == "gfx1151" || g.dev().info().arch == "gfx1201");
#elif defined(TWOSTROKE_HAVE_CUDA) && !TS_BLOCKS_EMU
  const bool supported = g.dev().info().arch == "sm_120";
#else
  const bool supported = false;
#endif
  g.save_value(supported);
#else
  const bool supported = g.load_as<int32_t>(1)[0] != 0;
#endif
  if (!supported) SKIP(tokens == 3 ? "requires sm_120" : "requires gfx1151, gfx1201 or sm_120");
#if !TS_BLOCKS_RECORD || ((defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA)) && !TS_BLOCKS_EMU)
  const int rows = tokens == 3 ? 9 : 8;
  constexpr int n = 12288, ld = n + 16, n_ab = 64, ld_ab = n_ab + 16;
#if TS_BLOCKS_RECORD
  constexpr int k = 2048, ldx = k + 16;
  Fp8Args f;
  f.w.format = MatrixFormat::kFP8;
  f.w.n = n;
  f.w.k = k;
  f.w.data = g.up<uint8_t>(n * k, [](size_t i) {
    uint32_t v = static_cast<uint32_t>(i) * 2654435769u;
    v = (v ^ (v >> 16)) * 2246822519u;
    return static_cast<uint8_t>((v >> 24) & 0xbf);
  });
  f.w.scales = g.up<float>(n, [](size_t i) { return (i % 19 + 1) / 256.0f; });
  f.ldx = ldx;
  f.ldy = ld;
  LinearArgs ab;
  ab.w.format = MatrixFormat::kBF16;
  ab.w.n = n_ab;
  ab.w.k = k;
  ab.tokens = tokens;
  ab.ldx = ldx;
  ab.ldy = ld_ab;
  // Mix magnitudes so a different K reduction order can perturb output bits.
  auto bf16 = [](size_t i) {
    uint32_t v = static_cast<uint32_t>(i) * 2654435769u;
    v = (v ^ (v >> 16)) * 2246822519u;
    return static_cast<uint16_t>((v & 0x807fu) | ((115u + ((v >> 16) % 16u)) << 7));
  };
  // With x = 1, four slices lose the 1 in (-2^25 + 1), eight slices sum to 1.
  ab.w.data = g.up<uint16_t>(n_ab * k, [&](size_t i) {
    if (i >= k) return bf16(i);
    const float v = i == 0 ? 33554432.0f : i == 512 ? -33554432.0f : i == 768 ? 1.0f : 0.0f;
    return kernels::dense::float_to_bf16_bits(v);
  });
  const auto* x = g.up<uint16_t>(rows * ldx, [&](size_t i) {
    return i < k ? kernels::dense::float_to_bf16_bits(1.0f) : bf16(i + 911);
  });
  auto* out = g.filled<uint16_t>(2 * rows * ld, 0x55);
  auto* aux = g.filled<uint16_t>(2 * rows * ld_ab, 0x55);
  g.fill(out + rows * ld, rows * ld * sizeof(uint16_t), 0xaa);
  g.fill(aux + rows * ld_ab, rows * ld_ab * sizeof(uint16_t), 0xaa);
  bool launched = true;
  f.tokens = 2;
  f.x = x;
  f.y = out;
  REQUIRE_OK(try_fp8_gdn_proj(g.s(), f, ab.w, aux, ld_ab, launched));
  REQUIRE(!launched);
  f.tokens = tokens;
  for (int r = 0; r < rows; r += tokens) {
    f.x = ab.x = x + r * ldx;
    f.y = out + r * ld;
    ab.y = aux + r * ld_ab;
    REQUIRE_OK(fp8_gemv(g.s(), f));
    REQUIRE_OK(linear(g.s(), ab));
    f.y = out + (rows + r) * ld;
    REQUIRE_OK(try_fp8_gdn_proj(g.s(), f, ab.w, aux + (rows + r) * ld_ab, ld_ab, launched));
    REQUIRE(launched);
  }
  g.save_value(g.dev().info().arch == "gfx1151" || (g.dev().info().arch == "sm_120" && tokens == 1));
  g.save(out, 2 * rows * ld * sizeof(uint16_t));
  g.save(aux, 2 * rows * ld_ab * sizeof(uint16_t));
#else
  const bool eight_slices = g.load_as<int32_t>(1)[0] != 0;
  auto check = [&](int width, int stride) {
    const auto bits = g.load_as<uint16_t>(2 * rows * stride);
    if (width == n_ab) REQUIRE(bits[0] == (eight_slices ? 0x3f80u : 0u));
    for (int i = 0; i < rows * stride; ++i) {
      if (i % stride < width) {
        REQUIRE(bits[i] == bits[rows * stride + i]);
      } else {
        REQUIRE(bits[i] == 0x5555u);
        REQUIRE(bits[rows * stride + i] == 0xaaaau);
      }
    }
  };
  check(n, ld);
  check(n_ab, ld_ab);
#endif
#endif
}

static void check_hc_packed_mix_exact(const char* name, int tokens) {
  Rig g(name);
#if TS_BLOCKS_RECORD
#if defined(TWOSTROKE_HAVE_HIP) && !TS_BLOCKS_EMU
  const bool supported = tokens == 1 && g.dev().info().arch == "gfx1151";
#elif defined(TWOSTROKE_HAVE_CUDA) && !TS_BLOCKS_EMU
  const bool supported = g.dev().info().arch == "sm_120";
#else
  const bool supported = false;
#endif
  g.save_value(supported);
#else
  const bool supported = g.load_as<int32_t>(1)[0] != 0;
#endif
  if (!supported) SKIP(tokens == 3 ? "requires sm_120" : "requires sm_120 or gfx1151");
#if !TS_BLOCKS_RECORD || ((defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA)) && !TS_BLOCKS_EMU)
  constexpr int ld = 272, width = 2048, stride = width + 16;
#if TS_BLOCKS_RECORD
  auto matrix = [&](int n, int k) {
    MatrixDesc m;
    m.format = MatrixFormat::kFP8;
    m.n = n;
    m.k = k;
    m.data = g.up<uint8_t>(n * k, [](size_t i) {
      uint32_t v = static_cast<uint32_t>(i) * 2654435769u;
      v = (v ^ (v >> 16)) * 2246822519u;
      return static_cast<uint8_t>((v >> 24) & 0xbf);
    });
    m.scales = g.up<float>(n, [](size_t i) { return (i % 13 + 1) / 128.0f; });
    return m;
  };
  Fp8Args down;
  down.w = matrix(260, 8192);
  const auto up = matrix(8192, 256);
  down.x = g.up<uint16_t>(tokens * (8192 + 8), [](size_t i) { return value_bf16(291, i, 1.0f); });
  down.ldx = 8192;
  down.ldy = ld;
  down.tokens = tokens;
  const int dn_size = tokens * ld, out_size = tokens * stride;
  auto* dn = g.filled<uint16_t>(2 * dn_size, 0x55);
  auto* out = g.filled<uint16_t>(2 * out_size, 0x55);
  g.fill(dn + dn_size, dn_size * sizeof(uint16_t), 0xaa);
  g.fill(out + out_size, out_size * sizeof(uint16_t), 0xaa);
  down.y = dn;
  REQUIRE_OK(fp8_gemv(g.s(), down));
  REQUIRE_OK(qwen4_hc_silu_up_mix_fp8(g.s(), down.x, dn, ld, up, out, stride, tokens, 4, width, 256));
  bool launched = true;
  down.y = dn + dn_size + 1;
  REQUIRE_OK(try_fp8_hc_packed_mix(g.s(), down, up, out + out_size, stride, launched));
  REQUIRE(!launched);
  down.y = dn + dn_size;
  if (tokens == 3) {
    Fp8Args unsupported = down;
    unsupported.ldy = 260;
    REQUIRE_OK(try_fp8_hc_packed_mix(g.s(), unsupported, up, out + out_size, stride, launched));
    REQUIRE(!launched);
    unsupported = down;
    unsupported.ldx += 8;
    REQUIRE_OK(try_fp8_hc_packed_mix(g.s(), unsupported, up, out + out_size, stride, launched));
    REQUIRE(!launched);
  }
#if defined(TWOSTROKE_HAVE_HIP)
  Fp8Args unsupported = down;
  unsupported.w.scales = nullptr;
  REQUIRE_OK(try_fp8_hc_packed_mix(g.s(), unsupported, up, out + out_size, stride, launched));
  REQUIRE(!launched);
#endif
  // Capture both candidate buffers before the successful launch overwrites them.
  g.save(dn + dn_size, dn_size * sizeof(uint16_t));
  g.save(out + out_size, out_size * sizeof(uint16_t));
  // Exercise cacheable prefix reads with cold data. Correctness must not depend on residency.
#if defined(TWOSTROKE_HAVE_HIP)
  REQUIRE_OK(try_fp8_hc_packed_mix(g.s(), down, up, out + out_size, stride, launched, down.w.data));
#else
  REQUIRE_OK(try_fp8_hc_packed_mix(g.s(), down, up, out + out_size, stride, launched));
#endif
  REQUIRE(launched);
  g.save(dn, 2 * dn_size * sizeof(uint16_t));
  g.save(out, 2 * out_size * sizeof(uint16_t));

  // Offset segment boundaries from stream boundaries. Use explicit per-row scales as the oracle.
  auto segmented = up;
  segmented.scales = nullptr;
  segmented.num_segments = 4;
  segmented.segments[0] = {0, 2032, 1, 1.0f / 128};
  segmented.segments[1] = {2032, 4112, 1, 3.0f / 128};
  segmented.segments[2] = {4112, 6128, 1, 7.0f / 128};
  segmented.segments[3] = {6128, 8192, 1, 13.0f / 128};
  auto expanded = up;
  expanded.scales = g.up<float>(up.n, [](size_t i) {
    return (i < 2032 ? 1 : i < 4112 ? 3 : i < 6128 ? 7 : 13) / 128.0f;
  });
  g.fill(out, out_size * sizeof(uint16_t), 0x55);
  g.fill(out + out_size, out_size * sizeof(uint16_t), 0xaa);
  REQUIRE_OK(qwen4_hc_silu_up_mix_fp8(g.s(), down.x, dn, ld, expanded, out, stride, tokens, 4, width, 256));
  REQUIRE_OK(try_fp8_hc_packed_mix(g.s(), down, segmented, out + out_size, stride, launched));
  REQUIRE(launched);
  g.save(out, 2 * out_size * sizeof(uint16_t));
#else
  for (int pitch : {ld, stride}) {
    const auto untouched = g.load_as<uint16_t>(tokens * pitch);
    for (int i = 0; i < tokens * pitch; ++i) REQUIRE(untouched[i] == 0xaaaau);
  }
  auto check = [&](int first, int end, int pitch) {
    const int size = tokens * pitch;
    const auto bits = g.load_as<uint16_t>(2 * size);
    for (int row = 0; row < size; row += pitch) {
      for (int i = row + first; i < row + end; ++i) REQUIRE(bits[i] == bits[size + i]);
      for (int i = row + end; i < row + pitch; ++i) {
        REQUIRE(bits[i] == 0x5555u);
        REQUIRE(bits[size + i] == 0xaaaau);
      }
    }
  };
  check(256, 260, ld);
  check(0, width, stride);  // Per-row scales.
  check(0, width, stride);  // Segmented scales.
#endif
#endif
}

TEST(fp8_hc_packed_mix_exact) { check_hc_packed_mix_exact("fp8_hc_packed_mix_exact", 1); }
TEST(fp8_hc_packed_mix_t3_exact) { check_hc_packed_mix_exact("fp8_hc_packed_mix_t3_exact", 3); }

// A speculative commit must reproduce an ordinary forward of the accepted prefix.
// Separate T1 calls round the state after each token, so they are not the grouped reference.
TEST(gdn_commit_replay_exact) {
  Rig g("gdn_commit_replay_exact");
#if TS_BLOCKS_RECORD
#if !TS_BLOCKS_EMU && (defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA))
  REQUIRE(gdn_supports_commit_replay());
  g.save_value(1);
#else
  g.save_value(0);
  SKIP("requires HIP or CUDA GDN replay");
#endif
#else
  if (!g.load_as<int32_t>(1)[0]) SKIP("requires HIP or CUDA GDN replay");
#endif
#if !TS_BLOCKS_RECORD || (!TS_BLOCKS_EMU && (defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA)))
  // One Qwen4 sequence in slot 1. Each length selects the same split<8> recurrence.
  constexpr int width = 4096;
  for (int tokens = 2; tokens <= 6; ++tokens) {
    for (int m = 1; m <= tokens; ++m) {
#if TS_BLOCKS_RECORD
      g.reset();
      auto data = [&](size_t n, unsigned seed) {
        return g.up<uint16_t>(n, [seed](size_t i) { return value_bf16(seed, i, 0.5f); });
      };
      GdnArgs a;
      a.shape.v_heads = 32;
      a.shape.gate_sigmoid = true;
      a.step.decode = false;
      a.step.rows = 1;
      a.step.row_seq = g.up<int32_t>({1});
      a.seqs.max_seqs = 2;
      a.qkv_ld = a.z_ld = 12288;
      a.a_ld = a.b_ld = 64;
      a.out_ld = width;
      a.conv_weight = data(8192 * 4, 31);
      a.a_log_bf16 = data(32, 32);
      a.dt_bias = data(32, 33);
      a.norm_weight = data(128, 34);
      a.a = data(64 * tokens, 35);
      a.b = a.a + 32;
      a.fixed_stride = a.shape.layer_state_bytes() + 256;
      const size_t bytes = 2 * a.fixed_stride;
      auto* expected = data(bytes / 2, 42);
      auto* actual = data(bytes / 2, 42);
      auto* out = g.filled<uint16_t>((tokens + m) * width, 0x55);
      g.fill(out + tokens * width, m * width * sizeof(uint16_t), 0xaa);
      auto forward = [&](int n, uint16_t* state, uint16_t* y) {
        a.step.tokens = n;
        a.step.row_ntok = g.up<int32_t>({n});
        a.step.row_tok0 = g.up<int32_t>({0, n});
        a.fixed_data = state;
        a.qkv = data(a.qkv_ld * n, 43);  // Convolution overwrites its inputs.
        a.z = a.qkv + 8192;
        a.out = y;
        REQUIRE_OK(gdn_forward(g.s(), a));
      };
      forward(m, expected, out + tokens * width);
      a.save_max_steps = tokens - 1;
      a.save_step_stride = a.fixed_stride;
      a.save_steps = g.filled<uint8_t>(a.save_max_steps * a.save_step_stride, 0x5a);
      forward(tokens, actual, out);
      GdnCommitArgs c;
      c.shape = a.shape;
      c.fixed_data = actual;
      c.fixed_stride = a.fixed_stride;
      c.save_steps = a.save_steps;
      c.save_step_stride = a.save_step_stride;
      c.save_max_steps = a.save_max_steps;
      c.num_gdn_layers = c.batch = 1;
      c.seqs[0] = 1;
      if (tokens == 2 && m == 1) {
        c.m_steps[0] = tokens + 1;
        REQUIRE(gdn_commit_replay(g.s(), c).code() == StatusCode::kInvalidArgument);
        for (int capacity : {0, 6}) {
          auto invalid = a;
          invalid.save_max_steps = capacity;
          REQUIRE(gdn_forward(g.s(), invalid).code() == StatusCode::kInvalidArgument);
          auto commit = c;
          commit.m_steps[0] = 1;
          commit.save_max_steps = capacity;
          REQUIRE(gdn_commit_replay(g.s(), commit).code() == StatusCode::kInvalidArgument);
        }
      }
      c.m_steps[0] = m;
      REQUIRE_OK(gdn_commit_replay(g.s(), c));
      REQUIRE(g.equal(expected, actual, bytes));  // Includes convolution, SSM, padding and the inactive slot.
      g.save(out, m * width * sizeof(uint16_t));
      g.save(out + tokens * width, m * width * sizeof(uint16_t));
#else
      const auto verified = g.load_as<uint16_t>(m * width);
      REQUIRE(verified == g.load_as<uint16_t>(m * width));
#endif
    }
  }
#endif
}

TEST(gdn_recur_norm_hip_t1_exact) {
  Rig g("gdn_recur_norm_hip_t1_exact");
#if TS_BLOCKS_RECORD
#if defined(TWOSTROKE_HAVE_HIP) && !TS_BLOCKS_EMU
  const bool supported = g.dev().info().arch == "gfx1151" || g.dev().info().arch == "gfx1201";
#else
  const bool supported = false;
#endif
  g.save_value(supported);
#else
  const bool supported = g.load_as<int32_t>(1)[0] != 0;
#endif
  if (!supported) SKIP("requires gfx1151 or gfx1201");
#if !TS_BLOCKS_RECORD || (defined(TWOSTROKE_HAVE_HIP) && !TS_BLOCKS_EMU)
  constexpr int slots[] = {-1, 1, 0, 1, 0};
  constexpr int width = 4096, ld = width + 16;
#if TS_BLOCKS_RECORD
  GdnArgs a;
  a.shape.v_heads = 32;
  a.shape.gate_sigmoid = true;
  a.step.rows = a.step.tokens = 1;
  a.seqs.max_seqs = 3;
  a.layer_state_offset = 256;
  a.fixed_stride = a.shape.layer_state_bytes() + 512;
  a.qkv_ld = a.z_ld = 12288;
  a.a_ld = a.b_ld = 64;
  a.out_ld = ld;
  auto values = [&](size_t n, uint32_t seed) {
    return g.up<uint16_t>(n, [seed](size_t i) {
      uint32_t v = (static_cast<uint32_t>(i) ^ seed) * 2654435769u;
      v = (v ^ (v >> 16)) * 2246822519u;
      return kernels::dense::float_to_bf16_bits((int(v >> 24) - 128) / 256.0f);
    });
  };
  a.conv_weight = values(8192 * 4, 31);
  a.a_log_bf16 = values(32, 32);
  a.dt_bias = values(32, 33);
  a.norm_weight = values(128, 34);
  const size_t bytes = a.fixed_stride * a.seqs.max_seqs;
  const auto* initial = values(bytes / 2, 42);
  auto* reference = values(bytes / 2, 42);
  auto* candidate = values(bytes / 2, 42);
  auto bypass = [&](GdnArgs args) {
    bool launched = true;
    REQUIRE_OK(try_gdn_recur_norm(g.s(), args, launched));
    REQUIRE(!launched);
  };
  GdnArgs other = a;
  other.step.decode = false;
  bypass(other);
  other = a;
  other.step.tokens = other.step.rows = 2;
  bypass(other);
  other = a;
  other.save_steps = candidate;
  bypass(other);
  other = a;
  other.shape.gate_sigmoid = false;
  bypass(other);
  uint32_t step = 0;
#endif
  for (int slot : slots) {
#if TS_BLOCKS_RECORD
    const int live = slot >= 0 ? 1 : 0;
    a.step.row_seq = g.up<int32_t>({slot});
    a.step.row_ntok = g.up<int32_t>({live});
    a.step.row_tok0 = g.up<int32_t>({0, live});
    a.a = values(64, 100 + step);
    a.b = a.a + 32;
    auto* out = g.filled<uint16_t>(2 * ld, 0x55);
    g.fill(out + ld, ld * sizeof(uint16_t), 0xaa);
    // The separate norm pass reads the old output of an inactive row.
    if (!live) g.fill(out + ld, width * sizeof(uint16_t), 0x55);
    auto* qkv = values(a.qkv_ld, 200 + step);
    a.qkv = qkv;
    a.z = a.qkv + 8192;
    a.fixed_data = reference;
    a.out = out;
    // Decode=false excludes the fused path. T=1 still selects split<8> and the standalone norm.
    a.step.decode = false;
    REQUIRE_OK(gdn_forward(g.s(), a));
    a.step.decode = true;
    a.fixed_data = candidate;
    a.qkv = values(a.qkv_ld, 200 + step);
    a.z = a.qkv + 8192;
    a.out = out + ld;
    bool launched = false;
    REQUIRE_OK(try_gdn_recur_norm(g.s(), a, launched));
    REQUIRE(launched);
    REQUIRE(g.equal(qkv, a.qkv, a.qkv_ld * sizeof(uint16_t)));
    REQUIRE(g.equal(reference, candidate, bytes));
    if (!live) REQUIRE(g.equal(initial, candidate, bytes));
    const size_t stride = a.fixed_stride / sizeof(uint16_t);
    if (live) {
      const size_t ssm = slot * stride + (a.layer_state_offset + a.shape.conv_state_bytes()) / sizeof(uint16_t);
      REQUIRE(!g.equal(initial + ssm, candidate + ssm, a.shape.ssm_state_bytes()));
    }
    REQUIRE(g.equal(initial + 2 * stride, candidate + 2 * stride, a.fixed_stride));
    for (int i = 0; i < 2; ++i) {
      REQUIRE(g.equal(initial + i * stride, candidate + i * stride, 256));
      REQUIRE(g.equal(initial + (i + 1) * stride - 128, candidate + (i + 1) * stride - 128, 256));
    }
    g.save(out, 2 * ld * sizeof(uint16_t));
    ++step;
#else
    (void)slot;
    const auto out = g.load_as<uint16_t>(2 * ld);
    for (int i = 0; i < width; ++i) REQUIRE(out[i] == out[ld + i]);
    for (int i = width; i < ld; ++i) {
      REQUIRE(out[i] == 0x5555u);
      REQUIRE(out[ld + i] == 0xaaaau);
    }
#endif
  }
#endif
}

TEST(fp8_gdn_proj_t1_exact) { check_gdn_proj_exact("fp8_gdn_proj_t1_exact", 1); }
TEST(fp8_gdn_proj_t3_exact) { check_gdn_proj_exact("fp8_gdn_proj_t3_exact", 3); }

static void check_shared_gate_router_exact(const char* name, int tokens) {
  Rig g(name);
#if TS_BLOCKS_RECORD
#if defined(TWOSTROKE_HAVE_HIP) && !TS_BLOCKS_EMU
  const bool supported = tokens == 1 && g.dev().info().arch == "gfx1151";
#elif defined(TWOSTROKE_HAVE_CUDA) && !TS_BLOCKS_EMU
  const bool supported = g.dev().info().arch == "sm_120";
#else
  const bool supported = false;
#endif
  g.save_value(supported);
#else
  const bool supported = g.load_as<int32_t>(1)[0] != 0;
#endif
  if (!supported) SKIP(tokens == 3 ? "requires sm_120" : "requires gfx1151 or sm_120");
#if !TS_BLOCKS_RECORD || ((defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA)) && !TS_BLOCKS_EMU)
  const int rows = tokens == 3 ? 9 : 8;
  constexpr int hidden = 512, experts = 257, ld = hidden + 16, ld_logits = 272;
#if TS_BLOCKS_RECORD
  constexpr int k = 2048, ldx = k + 16;
  auto matrix = [&](uint32_t salt) {
    MatrixDesc w;
    w.format = MatrixFormat::kFP8;
    w.n = hidden;
    w.k = k;
    w.data = g.up<uint8_t>(hidden * k, [salt](size_t i) {
      uint32_t v = (static_cast<uint32_t>(i) ^ salt) * 2654435769u;
      v = (v ^ (v >> 16)) * 2246822519u;
      return static_cast<uint8_t>((v >> 24) & 0xbf);
    });
    w.scales = g.up<float>(hidden, [salt](size_t i) { return ((i + salt) % 17 + 1) / 256.0f; });
    return w;
  };
  Fp8Args f;
  f.w = matrix(13);
  f.w_up = matrix(91);
  f.glu = true;
  f.ldx = ldx;
  f.ldy = ld;
  const auto* x = g.up<uint16_t>(rows * ldx, [](size_t i) {
    if (i % ldx == 0) return kernels::dense::float_to_bf16_bits(float(i / ldx + 1));
    return kernels::dense::float_to_bf16_bits((int((i * 65537u + 17u) % 127u) - 63) / 32.0f);
  });
  const auto* router = g.up<uint16_t>(experts * k, [](size_t i) {
    // Shared gate row 256 selects the token's first input, including in the final half-full block.
    if (i >= 256 * k) return kernels::dense::float_to_bf16_bits(i == 256 * k ? 1.0f : 0.0f);
    const uint32_t v = static_cast<uint32_t>(i) * 2654435769u;
    return kernels::dense::float_to_bf16_bits((int(v >> 24) - 128) / 512.0f);
  });
  // Different sentinels detect missing writes even if both paths skip the same row.
  auto* out = g.filled<uint16_t>(2 * rows * ld, 0x55);
  auto* logits = g.filled<uint16_t>(2 * rows * ld_logits, 0x55);
  g.fill(out + rows * ld, rows * ld * sizeof(uint16_t), 0xaa);
  g.fill(logits + rows * ld_logits, rows * ld_logits * sizeof(uint16_t), 0xaa);
  f.x = x;
  f.y = out;
  f.tokens = 2;
  REQUIRE(fp8_shared_gate_router(g.s(), f, router, logits, ld_logits).code() == StatusCode::kInvalidArgument);
  f.tokens = tokens;
  REQUIRE(fp8_shared_gate_router(g.s(), f, router, logits, 256).code() == StatusCode::kInvalidArgument);
  for (int r = 0; r < rows; r += tokens) {
    f.x = x + r * ldx;
    f.y = out + r * ld;
    REQUIRE_OK(fp8_gemv(g.s(), f));
    REQUIRE_OK(qwen4_router_sgate_bf16(g.s(), router, f.x, ldx, logits + r * ld_logits, ld_logits, tokens, experts, k));
    f.y = out + (rows + r) * ld;
    REQUIRE_OK(fp8_shared_gate_router(g.s(), f, router, logits + (rows + r) * ld_logits, ld_logits));
  }
  g.save(out, 2 * rows * ld * sizeof(uint16_t));
  g.save(logits, 2 * rows * ld_logits * sizeof(uint16_t));
#else
  auto check = [&](int width, int stride) {
    const auto bits = g.load_as<uint16_t>(2 * rows * stride);
    if (width == experts) {
      for (int r = 0; r < rows; ++r)
        REQUIRE(bits[r * stride + 256] == kernels::dense::float_to_bf16_bits(float(r + 1)));
    }
    for (int i = 0; i < rows * stride; ++i) {
      if (i % stride < width) {
        REQUIRE(bits[i] == bits[rows * stride + i]);
      } else {
        REQUIRE(bits[i] == 0x5555u);
        REQUIRE(bits[rows * stride + i] == 0xaaaau);
      }
    }
  };
  check(hidden, ld);
  check(experts, ld_logits);
#endif
#endif
}

TEST(fp8_shared_gate_router_t1_exact) { check_shared_gate_router_exact("fp8_shared_gate_router_t1_exact", 1); }
TEST(fp8_shared_gate_router_t3_exact) { check_shared_gate_router_exact("fp8_shared_gate_router_t3_exact", 3); }

static void check_router_down_exact(const char* name, int tokens, bool clear = false) {
  Rig g(name);
#if TS_BLOCKS_RECORD
#if defined(TWOSTROKE_HAVE_HIP) && !TS_BLOCKS_EMU
  const bool supported = !clear && fp8_router_down_tokens(tokens, g.dev().info().arch.c_str()) &&
                         (g.dev().info().arch == "gfx1201" || g.dev().info().arch == "gfx1151");
#elif defined(TWOSTROKE_HAVE_CUDA) && !TS_BLOCKS_EMU
  const bool supported = tokens != 4 && g.dev().info().arch == "sm_120";
#else
  const bool supported = false;
#endif
  g.save_value(supported);
#else
  const bool supported = g.load_as<int32_t>(1)[0] != 0;
#endif
  if (!supported) SKIP("unsupported router/down configuration");
#if !TS_BLOCKS_RECORD || ((defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA)) && !TS_BLOCKS_EMU)
  const int rows = tokens == 3 ? 129 : 128, top = 8, n = rows * top;
#if TS_BLOCKS_RECORD
  constexpr int ld = 272;
  auto* logits = g.up<uint16_t>(rows * ld, [](size_t i) {
    const int r = static_cast<int>(i / ld), e = static_cast<int>(i % ld);
    // Equal probabilities, eight winners in one lane, underflow and repeated random logits.
    uint32_t h = static_cast<uint32_t>(i) * 2654435769u;
    h = (h ^ (h >> 16)) * 2246822519u;
    float v = static_cast<float>(static_cast<int>(h >> 24) - 128) / 16.0f;
    if (!r) v = 0;
    if (r >= 1 && r <= 32) v = (e % 32 == r - 1) ? 4.0f : -4.0f;
    if (r == 33) v = e == 255 ? 128.0f : -128.0f;
    // Two winners above a tie spanning a wave boundary and the eight-entry local shortlist.
    if (r == 34) v = (e == 189 || e == 220) ? 4.0f : (e >= 28 && e < 48 ? 0.0f : -4.0f);
    // Unequal logits collapse to identical zero probabilities. Rank by probability, then expert ID.
    if (r == 35) v = e >= 254 ? 128.0f : static_cast<float>(e - 256);
    if (r == 36 && e < 256) return static_cast<uint16_t>((e & 1) ? 0x8000 : 0);  // -0 and +0
    if (r == 37 && e < 256) return uint16_t{0xff00};  // Finite -2^127 is below the old max initializer.
    if (r == 38 && e < 256) return uint16_t{0xff80};  // All -infinity.
    if (r == 39 && e == 255) return uint16_t{0x7fc0};  // NaN in the last lane.
    return kernels::dense::float_to_bf16_bits(e < 256 ? v : 1000.0f);
  });
#endif
  for (int norm = 0; norm <= 1; ++norm) {
#if TS_BLOCKS_RECORD
    auto* ids = g.filled<int32_t>(2 * n, 0xff);
    auto* weights = g.filled<float>(2 * n, 0xff);
    Fp8Args f;
    constexpr int width = 2048, k = 512, ldy = width + 16;
    f.w.format = MatrixFormat::kFP8;
    f.w.n = width;
    f.w.k = k;
    f.w.data = g.up<uint8_t>(width * k, [](size_t i) {
      const uint32_t v = static_cast<uint32_t>(i) * 2654435769u;
      return static_cast<uint8_t>((v >> 24) & 0xbf);
    });
    f.w.scales = g.up<float>(width, [](size_t i) { return (i % 19 + 1) * 0.03125f; });
    f.tokens = tokens;
    f.ldx = tokens >= 3 ? k + 16 : k;
    f.ldy = ldy;
    const auto* input = g.up<uint16_t>(rows * f.ldx, [](size_t i) {
      return kernels::dense::float_to_bf16_bits((int((i * 65537u + 17u) % 127u) - 63) * 0.125f);
    });
    auto* out = g.filled<uint16_t>(2 * rows * ldy, 0x55);
    // Pad both ends of each independent accumulator, including between consecutive calls.
    const int stride = tokens * width + 8;
    auto* accum = clear ? g.filled<float>((rows / tokens) * stride, 0x55) : nullptr;
    REQUIRE_OK(moe_topk(g.s(), logits, ld, ids, weights, rows, 256, top, norm != 0));
    for (int r = 0; r < rows; r += tokens) {
      f.x = input + r * f.ldx;
      f.y = out + r * ldy;
      REQUIRE_OK(fp8_gemv(g.s(), f));
      f.y = out + (rows + r) * ldy;
      REQUIRE_OK(fp8_router_down(g.s(), f, logits + r * ld, ld, ids + n + r * top, weights + n + r * top,
                                 norm != 0, clear ? accum + (r / tokens) * stride + 4 : nullptr));
    }
    g.save(out, 2 * rows * ldy * sizeof(uint16_t));
    g.save(ids, 2 * n * sizeof(int32_t));
    g.save(weights, 2 * n * sizeof(float));
    if (clear) g.save(accum, (rows / tokens) * stride * sizeof(float));
#else
    constexpr int width = 2048, ldy = width + 16;
    const auto out = g.load_as<uint16_t>(2 * rows * ldy);
    for (int i = 0; i < rows * ldy; ++i) {
      REQUIRE(out[i] == out[rows * ldy + i]);
      if (i % ldy >= width) REQUIRE(out[i] == 0x5555u);
    }
    const auto ids = g.load_as<int32_t>(2 * n);
    const auto weights = g.load_as<uint32_t>(2 * n);  // Compare FP32 bits, including the sign of zero.
    if (clear) {
      const int stride = tokens * width + 8;
      const auto bits = g.load_as<uint32_t>((rows / tokens) * stride);
      for (int i = 0; i < (rows / tokens) * stride; ++i) {
        const int pos = i % stride;
        REQUIRE(bits[i] == (pos < 4 || pos >= stride - 4 ? 0x55555555u : 0u));
      }
    }
    for (int i = 0; i < n; ++i) {
      REQUIRE(ids[i] >= 0 && ids[i] < 256);
      REQUIRE(ids[i] == ids[n + i]);
      REQUIRE(weights[i] == weights[n + i]);
      const int r = i / top, j = i % top;
      if (!r || (r >= 36 && r <= 39)) REQUIRE(ids[i] == j);
      if (r == 37) REQUIRE(weights[i] == (norm ? 0x3e000000u : 0x3b800000u));  // 1/8 or 1/256.
      if (r == 38 || r == 39) REQUIRE(weights[i] == 0u);
      if (r >= 1 && r <= 32) REQUIRE(ids[i] == r - 1 + j * 32);
      if (r == 33) REQUIRE(ids[i] == (j ? j - 1 : 255));
      if (r == 34) REQUIRE(ids[i] == (j == 0 ? 189 : j == 1 ? 220 : 28 + j - 2));
      if (r == 35) {
        REQUIRE(ids[i] == (j < 2 ? 254 + j : j - 2));
        REQUIRE(weights[i] == (j < 2 ? 0x3f000000u : 0u));
      }
    }
#endif
  }
#endif
}

TEST(moe_fp8_router_down_t1_exact) { check_router_down_exact("moe_fp8_router_down_t1_exact", 1); }
TEST(moe_fp8_router_down_t3_exact) { check_router_down_exact("moe_fp8_router_down_t3_exact", 3); }
TEST(moe_fp8_router_down_t4_exact) { check_router_down_exact("moe_fp8_router_down_t4_exact", 4); }
TEST(moe_fp8_router_down_t3_clear) { check_router_down_exact("moe_fp8_router_down_t3_clear", 3, true); }

TEST(moe_nvfp4_gfx1151_gate_scales_t1) {
  Rig g("moe_nvfp4_gfx1151_gate_scales_t1");
#if TS_BLOCKS_RECORD
  const bool enabled = g.dev().info().arch == "gfx1151";
  g.save_value(enabled ? 2 : 0);
#else
  const int mode = g.load_as<int32_t>(1)[0];
  const bool enabled = mode != 0;
#endif
  if (!enabled) SKIP("requires gfx1151");
#if !TS_BLOCKS_EMU
  constexpr int top = 8, hidden = 512, count = top * hidden;
#if TS_BLOCKS_RECORD
  constexpr int experts = 256, n = 2 * hidden, k = 2048;
  constexpr size_t code_bytes = n * k / 2, scale_bytes = n * k / 16;
  constexpr int32_t ids[top] = {255, 1, 127, 63, 128, 0, 241, 32};
  // Reserve full descriptors in the rig arena, but upload only the eight routed experts.
  auto* codes = static_cast<uint8_t*>(g.raw(experts * code_bytes));
  auto* aligned = static_cast<uint8_t*>(g.raw(experts * scale_bytes));
  auto* shifted = static_cast<uint8_t*>(g.raw(experts * scale_bytes + 2)) + 2;
  REQUIRE((reinterpret_cast<uintptr_t>(aligned) & 7u) == 0u);
  REQUIRE((reinterpret_cast<uintptr_t>(shifted) & 7u) == 2u);
  for (int e : ids) {
    g.put(codes + e * code_bytes, code_bytes, [e](size_t i) {
      return static_cast<uint8_t>(((static_cast<uint32_t>(i) + 17u * e) * 2654435769u) >> 24);
    });
    auto scale = [e](size_t i) {
      const uint32_t h = (static_cast<uint32_t>(i) + 31u * e) * 2246822519u;
      return static_cast<uint8_t>(0x28 + (h >> 27));
    };
    g.put(aligned + e * scale_bytes, scale_bytes, scale);
    g.put(shifted + e * scale_bytes, scale_bytes, scale);
  }
  const auto* globals = g.up<float>(experts, [](size_t e) { return (1 + e % 7) / 256.0f; });
  const auto* routes = g.up<int32_t>(top, [&](size_t i) { return ids[i]; });
  const auto* x = g.up<uint16_t>(k, [](size_t i) { return value_bf16(296, i, 1.0f); });
  auto* act = g.filled<uint16_t>(2 * count, 0x55);
  g.fill(act + count, count * sizeof(uint16_t), 0xaa);
  MoeExpertsDesc gate{MoeExpertFormat::kNVFP4, experts, n, k, codes, shifted, globals};
  // The generic path needs two-byte alignment. Staged loads require eight.
  REQUIRE_OK(moe_gate_up_silu(g.s(), x, k, gate, routes, act, 1, top));
  gate.scales = aligned;
#if defined(TWOSTROKE_HAVE_HIP)
  if (enabled) {
    // Force the same eight experts in the same order as the generic control.
    const auto* logits = g.up<uint16_t>(experts, [&](size_t i) {
      for (int j = 0; j < top; ++j)
        if (static_cast<int>(i) == ids[j]) return kernels::dense::float_to_bf16_bits(float(top - j));
      return uint16_t{0};
    });
    Fp8Args down;
    down.w.format = MatrixFormat::kFP8;
    down.w.n = down.ldy = k;
    down.w.k = down.ldx = hidden;
    down.w.data = g.up<uint8_t>(k * hidden, [](size_t i) { return uint8_t(i & 0xbf); });
    down.w.scales = g.up<float>(k, [](size_t i) { return (1 + i % 7) / 256.0f; });
    down.tokens = 1;
    down.x = g.up<uint16_t>(hidden, [](size_t i) { return value_bf16(397, i, 1.0f); });
    auto* shared = g.filled<uint16_t>(2 * k, 0x55);
    auto* selected = g.filled<int32_t>(2 * top, 0xff);
    auto* weights = g.filled<float>(2 * top, 0xff);
    auto* planes = g.filled<uint16_t>(k, 0xff);
    down.y = shared;
    REQUIRE_OK(fp8_router_down(g.s(), down, logits, experts, selected, weights, true));
    down.y = shared + k;
    g.fill(down.y, k * sizeof(uint16_t), 0xaa);
    bool launched = true;
    auto run = [&](uint16_t* scratch) {
      return try_moe_router_gate(g.s(), down, logits, experts, selected + top, weights + top, true, x, gate,
                                 act + count, scratch, launched);
    };
    gate.scales = shifted;
    REQUIRE_OK(run(planes));
    REQUIRE(!launched);
    gate.scales = aligned;
    // Both shifted scratch spans are in-bounds and 16-byte aligned but overlap live destinations.
    REQUIRE_OK(run(act + count + 8));
    REQUIRE(!launched);
    REQUIRE_OK(run(shared + k - 8));
    REQUIRE(!launched);
    REQUIRE_OK(run(planes));
    REQUIRE(launched);
    g.save(shared, 2 * k * sizeof(uint16_t));
    g.save(selected, 2 * top * sizeof(int32_t));
    g.save(weights, 2 * top * sizeof(float));
  } else
#endif
  {
    REQUIRE_OK(moe_gate_up_silu(g.s(), x, k, gate, routes, act + count, 1, top));
  }
  g.save(act, 2 * count * sizeof(uint16_t));
#else
  if (mode == 2) {
    constexpr int k = 2048;
    const auto shared = g.load_as<uint16_t>(2 * k);
    for (int i = 0; i < k; ++i) REQUIRE(shared[i] == shared[k + i]);
    const auto selected = g.load_as<int32_t>(2 * top);
    for (int i = 0; i < top; ++i) REQUIRE(selected[i] == selected[top + i]);
    const auto weights = g.load_as<uint32_t>(2 * top);
    for (int i = 0; i < top; ++i) REQUIRE(weights[i] == weights[top + i]);
  }
  const auto bits = g.load_as<uint16_t>(2 * count);
  for (int t = 0; t < top; ++t) {
    bool nonzero = false;
    for (int i = t * hidden; i < (t + 1) * hidden; ++i) {
      REQUIRE(bits[i] == bits[count + i]);
      REQUIRE((bits[i] & 0x7f80u) != 0x7f80u);
      nonzero |= (bits[i] & 0x7fffu) != 0;
    }
    REQUIRE(nonzero);
  }
#endif
#endif
}

TEST(moe_nvfp4_gfx1151_down_transpose_t1) {
  Rig g("moe_nvfp4_gfx1151_down_transpose_t1");
#if TS_BLOCKS_RECORD
  const bool enabled = g.dev().info().arch == "gfx1151";
  g.save_value(enabled);
#else
  const bool enabled = g.load_as<int32_t>(1)[0] != 0;
#endif
  if (!enabled) SKIP("requires gfx1151");
#if !TS_BLOCKS_EMU
  constexpr int width = 2048, ld = width + 16;
#if TS_BLOCKS_RECORD
  constexpr int experts = 256, top = 8, k = 512;
  constexpr size_t code_bytes = width * k / 2, scale_bytes = width * k / 16;
  constexpr int32_t ids[top] = {254, 1, 127, 63, 128, 0, 241, 32};
  auto* codes = static_cast<uint8_t*>(g.raw(experts * code_bytes));
  auto* scales = static_cast<uint8_t*>(g.raw(experts * scale_bytes));
  for (int e : ids) {
    g.put(codes + e * code_bytes, code_bytes, [e](size_t i) {
      // Row zero isolates the gated shared contribution.
      const uint32_t h = (static_cast<uint32_t>(i) + 17u * e) * 2654435769u;
      return static_cast<uint8_t>(i < k / 2 ? 0 : h >> 24);
    });
    g.put(scales + e * scale_bytes, scale_bytes, [e](size_t i) {
      const uint32_t h = (static_cast<uint32_t>(i) + 31u * e) * 2246822519u;
      return static_cast<uint8_t>(0x28 + (h >> 27));
    });
  }
  const auto* globals = g.up<float>(experts, [](size_t e) { return (1 + e % 11) / 271.0f; });
  const auto* routes = g.up<int32_t>(top, [&](size_t i) { return ids[i]; });
  const auto* weights = g.up<float>(top, [](size_t i) { return (top - i) / 36.0f; });
  const auto* act = g.up<uint16_t>(top * k, [](size_t i) { return value_bf16(304, i, 1.0f); });
  const auto* shared = g.up<uint16_t>(ld, [](size_t i) {
    return kernels::dense::float_to_bf16_bits(i == 0 ? 1.0f : (i & 1 ? -0.125f : 0.125f));
  });
  const auto* gate = g.up<uint16_t>(1, [](size_t) { return kernels::dense::float_to_bf16_bits(1.0f); });
  auto* out = g.filled<uint16_t>(2 * ld, 0x55);
  g.fill(out + ld, ld * sizeof(uint16_t), 0xaa);
  // Only expert 255 is excluded from the generic call. All eight routes remain valid.
  MoeExpertsDesc down{MoeExpertFormat::kNVFP4, experts - 1, width, k, codes, scales, globals};
  REQUIRE_OK(moe_down_combine(g.s(), act, down, routes, weights, shared, ld, gate, 1, out, ld, 1, top));
  down.num_experts = experts;
  REQUIRE_OK(moe_down_combine(g.s(), act, down, routes, weights, shared, ld, gate, 1, out + ld, ld, 1, top));
  g.save(out, 2 * ld * sizeof(uint16_t));
#else
  const auto bits = g.load_as<uint16_t>(2 * ld);
  REQUIRE(bits[0] == kernels::dense::float_to_bf16_bits(1.0f / (1.0f + std::exp(-1.0f))));
  for (int d = 0; d < width; ++d) {
    REQUIRE(bits[d] == bits[ld + d]);
    REQUIRE((bits[d] & 0x7f80u) != 0x7f80u);
  }
  for (int d = width; d < ld; ++d) {
    REQUIRE(bits[d] == 0x5555u);
    REQUIRE(bits[ld + d] == 0xaaaau);
  }
#endif
#endif
}

template <int tokens>
static void check_ordered_moe(const char* name, const char* arch) {
  Rig g(name);
#if TS_BLOCKS_RECORD
  const bool supported = g.dev().info().arch == arch;
  g.save_value(supported);
#else
  const bool supported = g.load_as<int32_t>(1)[0] != 0;
#endif
  if (!supported) SKIP(arch);
#if !TS_BLOCKS_EMU
  constexpr int top = 8, slots = tokens * top, experts = 256, width = 2048, ld = width + 16;
  constexpr int32_t ids[] = {
      0, 1, 0, -1, 256, -1, 256, -1,
      0, 0, 1, -1, 256, -1, 256, -1,
      -1, 256, -1, 256, -1, 256, -1, 256,
      255, 0, 0, 0, 1, -1, 256, 255};
  // Tiny terms live in FP32 routing weights. In token 0 the tiny term rounds away before
  // cancellation, in token 1 it survives. Expert 0 spans two chunks of the packed kernel.
  constexpr float tiny = 0x1p-26f;
  constexpr float weights[] = {
      1, tiny, 1, 1, 1, 1, 1, 1,
      1, 1, tiny, 1, 1, 1, 1, 1,
      1, 1, 1, 1, 1, 1, 1, 1,
      0.25f, 1, 0.5f, 0.25f, 1, 1, 1, 0.5f};
  const auto activation = [](int tk) { return tk == 2 || tk == 9 ? -1.0f : 1.0f; };
  const auto gain = [](int e) { return e == 255 ? 2.0f : 1.0f; };
  constexpr float stale = 73.0f;
#if TS_BLOCKS_RECORD
  constexpr int k = 512;
  // moe_pack_smallb_warp_kernel encodes (expert, start, count) in first-occurrence order.
  std::vector<int32_t> offsets(experts + 1), packed(slots, -1);
  int used = 0;
  for (int e : {0, 1, 255}) {
    const int start = used;
    for (int tk = 0; tk < slots; ++tk)
      if (ids[tk] == e) packed[used++] = tk;
    if (used == start) continue;
    offsets[++offsets[0]] = (e << 16) | (start << 8) | (used - start);
  }
  // All codes are +1 except odd rows of expert 0 (-1). Only column zero is active.
  constexpr size_t plane = width * k / 2;
  auto* codes = g.filled<uint8_t>(experts * plane, 0x22);
  g.put(codes, plane, [](size_t i) -> uint8_t { return (i / (k / 2)) % 2 ? 0xaa : 0x22; });
  auto* scales = g.filled<uint8_t>(experts * width * k / 16, 0x38);
  auto* globals = g.up<float>(experts, [&](size_t e) { return gain(static_cast<int>(e)); });
  MoeExpertsDesc down{MoeExpertFormat::kNVFP4, experts, width, k, codes, scales, globals};
  auto* act = g.up<uint16_t>(slots * k, [&](size_t i) {
    return kernels::dense::float_to_bf16_bits(i % k ? 0.0f : activation(static_cast<int>(i / k)));
  });
  auto* routes = g.up<int32_t>(slots, [&](size_t i) { return ids[i]; });
  auto* coeff = g.up<float>(slots, [&](size_t i) { return weights[i]; });
  auto* partial = g.up<float>(slots * width, [=](size_t) { return stale; });
  MoeScratch scratch{g.up(offsets), g.up(packed), partial};
  scratch.smallb_packed = true;
  scratch.ordered_tokens = tokens;
#endif
  Out y(g, DType::kBF16, tokens, width, ld);
#if TS_BLOCKS_RECORD
  REQUIRE_OK(moe_down_combine(g.s(), act, down, routes, coeff, nullptr, 0, nullptr, 0, y.bf16(), ld,
                              tokens, top, &scratch));
  g.save(partial, slots * width * sizeof(float));
  y.save(g);
#else
  const auto partial = g.load_as<float>(slots * width);
  size_t broken = 0;
  const auto got = y.read(g, &broken);
  CHECK_EQ(broken, 0u);
  for (int t = 0; t < tokens; ++t) {
    for (int d = 0; d < width; ++d) {
      float sum = 0.0f;
      for (int j = 0; j < top; ++j) {
        const int tk = t * top + j, e = ids[tk];
        const bool valid = e >= 0 && e < experts;
        const float sign = e == 0 && d % 2 ? -1.0f : 1.0f;
        const float v = valid ? weights[tk] * gain(e) * sign * activation(tk) : stale;
        REQUIRE(partial[tk * width + d] == v);
        if (valid) sum += v;
      }
      REQUIRE(got[t * width + d] == to_float(kernels::dense::float_to_bf16_bits(sum)));
    }
  }
#endif
#endif
}

TEST(moe_nvfp4_gfx1201_ordered_t4) {
  check_ordered_moe<4>("moe_nvfp4_gfx1201_ordered_t4", "gfx1201");
}

TEST(moe_nvfp4_gfx1151_ordered_t3) {
  check_ordered_moe<3>("moe_nvfp4_gfx1151_ordered_t3", "gfx1151");
}

TEST(moe_nvfp4_gfx1151_ordered_t4) {
  check_ordered_moe<4>("moe_nvfp4_gfx1151_ordered_t4", "gfx1151");
}

static void signed_fp8_dot(const char* name, int n, int k, int tokens = 1) {
  Rig g(name);
#if TS_BLOCKS_RECORD
  const auto& arch = g.dev().info().arch;
  const bool single = ((arch == "gfx1201" || arch == "sm_120") && n == 2048 && k == 4096) ||
                      (arch == "sm_120" && k == 2048 && (n == 9216 || n == 248080)) ||
                      (arch == "gfx1201" && (n == 12288 || n == 260));
  const bool supported = (tokens == 1 && single) ||
                         (arch == "gfx1201" && (tokens == 3 || tokens == 4) && (n == 2048 || n == 9216)) ||
                         (arch == "gfx1151" && (n == 2048 || n == 260 || n == 9216));
  g.save_value(supported);
#else
  const bool supported = g.load_as<int32_t>(1)[0] != 0;
#endif
  if (!supported) SKIP("requires a supported GPU for this projection");
#if !TS_BLOCKS_EMU
  const int ld = n + 128;
  uint32_t state = 391;
  auto next = [&]() { return state = state * 1664525u + 1013904223u; };
  auto scale = [](size_t r) { return float(1 + r % 23) / 32.0f; };
  std::vector<int> x(tokens * k);
  for (int& v : x) v = (next() >> 31) ? 1 : -1;
#if TS_BLOCKS_RECORD
  Fp8Args a;
  a.w.format = MatrixFormat::kFP8;
  a.w.n = n;
  a.w.k = k;
  a.w.data = g.up<uint8_t>(n * k, [&](size_t) {
    const unsigned bits = next() >> 30;
    return static_cast<uint8_t>(((bits & 1) ? 0x40 : 0x38) | ((bits & 2) ? 0x80 : 0));
  });
  a.w.scales = g.up<float>(n, scale);
  a.x = g.up<uint16_t>(x.size(), [&](size_t j) { return kernels::dense::float_to_bf16_bits(float(x[j])); });
  a.tokens = tokens;
  a.ldx = k;
  a.ldy = ld;
#else
  std::vector<float> expected(tokens * n);
  std::vector<int> sums(tokens);
  for (int r = 0; r < n; ++r) {
    std::fill(sums.begin(), sums.end(), 0);
    constexpr int weights[] = {1, 2, -1, -2};
    for (int c = 0; c < k; ++c) {
      const int w = weights[next() >> 30];
      for (int t = 0; t < tokens; ++t) sums[t] += x[t * k + c] * w;
    }
    for (int t = 0; t < tokens; ++t) expected[t * n + r] = float(sums[t]) * scale(r);
  }
#endif
  for (DType type : {DType::kF32, DType::kBF16}) {
    Out y(g, type, tokens, n, ld);
#if TS_BLOCKS_RECORD
    a.y = y.ptr();
    a.y_type = type;
    REQUIRE_OK(fp8_gemv(g.s(), a));
    y.save(g);
#else
    size_t broken = 0;
    const auto got = y.read(g, &broken);
    CHECK_EQ(broken, 0u);
    for (int r = 0; r < tokens * n; ++r) {
      const float ref = type == DType::kF32 ? expected[r] : to_float(kernels::dense::float_to_bf16_bits(expected[r]));
      CHECK_EQ(got[r], ref);
    }
#endif
  }
#endif
}

// Exercises paired verify reads on gfx1151 (with LDS activation reads) and gfx1201.
TEST(fp8_gemv_verify_t3_signed_dot) { signed_fp8_dot("fp8_gemv_verify_t3_signed_dot", 2048, 2048, 3); }
TEST(fp8_gemv_verify_qkv_signed_dot) { signed_fp8_dot("fp8_gemv_verify_qkv_signed_dot", 9216, 2048, 4); }
TEST(fp8_gemv_verify_t4_signed_dot) { signed_fp8_dot("fp8_gemv_verify_t4_signed_dot", 2048, 4096, 4); }

// The gfx1151 packed dot perturbs signed sums even when every intermediate is exactly representable.
// N=2048 reaches the two-row wave kernel. Rows 21, 102 and 110 land exactly halfway between BF16 values.
TEST(fp8_gemv_gfx1151_signed_dot) { signed_fp8_dot("fp8_gemv_gfx1151_signed_dot", 2048, 2048); }

// Exercises the wide one-row wave BF16 path on gfx1201.
TEST(fp8_gemv_gfx1201_wide_signed_dot) { signed_fp8_dot("fp8_gemv_gfx1201_wide_signed_dot", 12288, 2048); }

// Exercises paired BF16 output projection loads on gfx1151, gfx1201, and sm_120.
TEST(fp8_gemv_out_signed_dot) { signed_fp8_dot("fp8_gemv_out_signed_dot", 2048, 4096); }

// Exercises paired BF16 QKV rows and paired FP32 head logits on sm_120 (plus generic path for the other output type).
TEST(fp8_gemv_qkv_signed_dot) { signed_fp8_dot("fp8_gemv_qkv_signed_dot", 9216, 2048); }
TEST(fp8_gemv_head_signed_dot) { signed_fp8_dot("fp8_gemv_head_signed_dot", 248080, 2048); }

// Exercises the specialized BF16 hyper-connection down path on gfx1201/gfx1151; FP32 uses the generic split reduction.
TEST(fp8_gemv_hc_down_signed_dot) { signed_fp8_dot("fp8_gemv_hc_down_signed_dot", 260, 8192); }

// ---- embed ------------------------------------------------------------------------------------------------

TEST(embed_widths_and_errors) {
  Rig g("embed");
  for (int H : {1024, 4096, 5120})
    for (DType xt : {DType::kBF16, DType::kF32})
      for (int T : {1, 2, 16, 300}) {
        if (small_run() && (T == 300 || H == 4096)) continue;
        const int V = 777, ldx = H + 64;
        const Weights table{static_cast<uint64_t>(H), V, H, 0.02f};
        std::vector<int32_t> ids(T), tok_row(T), row_seq(T);
        for (int t = 0; t < T; ++t) {
          ids[t] = (t * 131 + 5) % V;
          tok_row[t] = t;
          row_seq[t] = t % kS;
        }
        ids[0] = V - 1;
        // Token row 1: an inactive batch row; 3: an unused token row; 5, 7, 9: bad ids of slots 5, 7 and 1.
        if (T >= 16) {
          row_seq[1] = -1;
          tok_row[3] = -1;
          ids[5] = V;
          ids[7] = -1;
          ids[9] = 1 << 30;
          row_seq[11] = kS;  // not a slot: the row is skipped and nothing is written outside the words
        }
        // The second call also has a table of the host: row 0 takes it, row 5 too (its id is bad and not used), row 6
        // is out of its range.
        std::vector<int32_t> er(T, -1);
        if (T == 16) {
          er[0] = 4;
          er[5] = 0;
          er[6] = 5;
        }
        const int eld = H + 8;
        const auto host_row = [&](size_t i) { return to_float(value_bf16(4, i, 1.0f)); };
        for (int call = 0; call < (T == 16 ? 2 : 1); ++call) {
#if TS_BLOCKS_RECORD
          g.reset();
          Out x(g, xt, T, H, ldx);
          EmbedArgs a;
          a.table = up(g, table);
          a.table_rows = V;
          a.width = H;
          a.step.tokens = T;
          a.step.input_ids = g.up(ids);
          a.x = x.ptr();
          a.x_type = xt;
          a.ldx = ldx;
          std::vector<uint32_t> err(kS + 2, 0);
          err[2] = 0x100u;  // a bit of another kernel stays
          a.step.tok_row = g.up(tok_row);
          a.step.row_seq = g.up(row_seq);
          a.seqs = SeqView{nullptr, g.up(err), kS};
          if (call == 1) {
            a.step.embed_row = g.up(er);
            a.embed_rows = 5;
            a.embed_ld = eld;
            const size_t n = static_cast<size_t>(5) * eld;
            if (xt == DType::kF32)
              a.embed_table = g.up<float>(n, host_row);
            else
              a.embed_table = g.up<uint16_t>(n, [&](size_t i) { return kernels::dense::float_to_bf16_bits(host_row(i)); });
          }
          REQUIRE_OK(embed(g.s(), a));
          x.save(g);
          g.save(a.seqs.error, (kS + 2) * 4);
#else
          const auto live = [&](int t) { return tok_row[t] >= 0 && row_seq[t] >= 0 && row_seq[t] < kS; };
          size_t broken = 0, wrong = 0;
          const auto got = Out(g, xt, T, H, ldx).read(g, &broken, live);
          CHECK_EQ(broken, 0u);
          for (int t = 0; t < T; ++t) {
            if (!live(t)) continue;
            const int e = call ? er[t] : -1;
            const bool ok = e >= 0 ? e < 5 : ids[t] >= 0 && ids[t] < V;
            for (int c = 0; c < H; ++c) {
              const float want = !ok ? 0.0f
                                 : e >= 0 ? host_row(static_cast<size_t>(e) * eld + c)
                                          : to_float(table.at(static_cast<size_t>(ids[t]) * H + c));
              wrong += got[static_cast<size_t>(t) * H + c] != want;
            }
          }
          CHECK_EQ(wrong, 0u);
          const auto e = g.load_as<uint32_t>(kS + 2);
          for (int q = 0; q < kS + 2; ++q) {
            const bool bad = T >= 16 && (q == 7 || q == 1 || (call ? q == 6 : q == 5));
            CHECK_EQ(e[q], (bad ? model::kErrBadToken : 0u) | (q == 2 ? 0x100u : 0u));
          }
#endif
        }
      }
}

// ---- norm -------------------------------------------------------------------------------------------------

namespace {
// Rows of several sizes: eps visible, plain, big, tiny; with a few large channels.
float norm_x(int t, int c, int H, DType xt) {
  const float sc = t % 4 == 0 ? 2e-2f : t % 4 == 1 ? 1.0f : t % 4 == 2 ? 30.0f : 1e-6f;
  float v = value(static_cast<uint64_t>(7 + H), static_cast<size_t>(t) * H + c, sc);
  if (H > 64 && c == 63 && t % 3 == 0) v = 8950.0f;
  return xt == DType::kBF16 ? to_float(kernels::dense::float_to_bf16_bits(v)) : v;
}
}  // namespace

TEST(norm_widths_against_reference) {
  Rig g("norm");
#if !TS_BLOCKS_RECORD
  double worst = 0;
  size_t n_vals = 0, n_off = 0;
#endif
  for (int H : {1, 100, 128, 1000, 1024, 4096, 5120, 8192})
    for (DType xt : {DType::kBF16, DType::kF32})
      for (int T : {1, 2, 16, 130}) {
        if (small_run() && (T == 130 || H == 4096)) continue;
        const int ld = pad64(H) + 64;
        const Weights gain{3, 1, H, 2.0f};
#if TS_BLOCKS_RECORD
        g.reset();
        Out x(g, xt, T, H, ld), h(g, DType::kBF16, T, H, ld);
        x.set(g, [&](int r, int c) { return norm_x(r, c, H, xt); });
        NormArgs a;
        a.x = x.ptr();
        a.x_type = xt;
        a.ldx = ld;
        a.gain = up(g, gain);  // NaN behind it
        a.width = H;
        a.eps = 1e-6f;
        a.step.tokens = T;
        a.h = h.bf16();
        a.ldh = ld;
        REQUIRE_OK(rmsnorm(g.s(), a));
        h.save(g);
#else
        size_t broken = 0;
        const auto got = Out(g, DType::kBF16, T, H, ld).read(g, &broken);
        CHECK_EQ(broken, 0u);
        const auto gv = host(gain);
        std::vector<float> ref(got.size()), mag(got.size()), x(H);
        for (int t = 0; t < T; ++t) {
          for (int c = 0; c < H; ++c) x[c] = norm_x(t, c, H, xt);
          ref::qwen3::rms_norm(x.data(), gv.data(), H, 1e-6, ref::qwen3::EpsPlace::kInside, &ref[static_cast<size_t>(t) * H]);
        }
        for (size_t i = 0; i < ref.size(); ++i) {
          // An element has no cancellation: the bar is relative to the element (four FP32 steps).
          mag[i] = std::fabs(ref[i]) * static_cast<float>(4.8e-7 / kBar);
          n_off += got[i] != round_bf(ref[i]);
        }
        n_vals += ref.size();
        const Diff d = compare(got, ref, mag, DType::kBF16);
        worst = std::max(worst, d.worst);
        expect(d, DType::kBF16, "norm H=" + std::to_string(H) + " T=" + std::to_string(T));
#endif
      }
#if !TS_BLOCKS_RECORD
  std::printf("    %zu values, %zu differ from the rounded reference (ties), worst %.3f of tolerance\n", n_vals, n_off, worst);
  CHECK(n_off * 10000 < n_vals);
#endif
}

TEST(norm_errors_and_rows) {
  Rig g("norm_errors");
  for (DType xt : {DType::kBF16, DType::kF32}) {
    const int H = 1024, T = 16, B = 8, ld = 1088;
    const auto x_at = [&](int t, int c) {
      if ((t == 2 && c == 1000) || (t == 10 && c == 0) || (t == 12 && c == 0)) return std::numeric_limits<float>::quiet_NaN();
      if (t == 4 && c == 3) return std::numeric_limits<float>::infinity();
      if (t == 6 && c == 1023) return -std::numeric_limits<float>::infinity();
      return to_float(value_bf16(5, static_cast<size_t>(t) * H + c, 1.0f));
    };
    std::vector<int32_t> tok_row(T), row_seq(T);
    for (int t = 0; t < T; ++t) {
      tok_row[t] = t;
      row_seq[t] = t % kS;
    }
    row_seq[10] = -1;  // NaN in an inactive row: no error
    tok_row[12] = -1;  // and in an unused token row
    row_seq[13] = kS + 3;
    // The gather form of the head; rows 6 and 7 read NaN rows without a slot.
    const std::vector<int32_t> logit = {7, -1, 2, 0, 15, -1, 10, 12}, seq = {0, 1, 2, 3, -1, -1, -1, kS};
#if TS_BLOCKS_RECORD
    g.reset();
    Out x(g, xt, T, H, ld), h(g, DType::kBF16, T, H, ld), h2(g, DType::kBF16, B, H, ld);
    x.set(g, x_at);
    NormArgs a;
    a.x = x.ptr();
    a.x_type = xt;
    a.ldx = ld;
    a.gain = g.up(std::vector<uint16_t>(H, 0x3f80));
    a.width = H;
    a.eps = 1e-6f;
    a.step.tokens = T;
    a.h = h.bf16();
    a.ldh = ld;
    a.step.tok_row = g.up(tok_row);
    a.step.row_seq = g.up(row_seq);
    a.seqs = SeqView{nullptr, g.zeros<uint32_t>(kS + 8), kS};
    REQUIRE_OK(rmsnorm(g.s(), a));
    h.save(g);
    g.save(a.seqs.error, (kS + 8) * 4);
    a.logit_rows = true;
    a.step.rows = B;
    a.h = h2.bf16();
    a.step.row_logit = g.up(logit);
    a.step.row_seq = g.up(seq);
    a.seqs.error = g.zeros<uint32_t>(kS + 8);
    REQUIRE_OK(rmsnorm(g.s(), a));
    h2.save(g);
    g.save(a.seqs.error, (kS + 8) * 4);
#else
    (void)xt;
    size_t broken = 0;
    Out(g, DType::kBF16, T, H, ld).read(g, &broken, [&](int t) { return t != 10 && t != 12 && t != 13; });
    CHECK_EQ(broken, 0u);
    auto e = g.load_as<uint32_t>(kS + 8);
    for (int q = 0; q < kS + 8; ++q) CHECK_EQ(e[q], q == 2 || q == 4 || q == 6 ? model::kErrNonFinite : 0u);
    const auto got = Out(g, DType::kBF16, B, H, ld).read(g, &broken);
    CHECK_EQ(broken, 0u);
    e = g.load_as<uint32_t>(kS + 8);
    for (int q = 0; q < kS + 8; ++q) CHECK_EQ(e[q], q == 2 ? model::kErrNonFinite : 0u);
    std::vector<float> in(H), ref(H);
    for (int r : {0, 3, 4}) {
      for (int c = 0; c < H; ++c) in[c] = x_at(logit[r], c);
      ref::qwen3::rms_norm(in.data(), nullptr, H, 1e-6, ref::qwen3::EpsPlace::kInside, ref.data());
      size_t off = 0;
      for (int c = 0; c < H; ++c) off += std::fabs(got[static_cast<size_t>(r) * H + c] - ref[c]) > 1.001 * half_ulp(ref[c]);
      CHECK_EQ(off, 0u);
    }
    for (int r : {1, 5})
      for (int c = 0; c < H; ++c) CHECK_EQ(got[static_cast<size_t>(r) * H + c], 0.0f);
#endif
  }
}

// ---- linear -----------------------------------------------------------------------------------------------

namespace {

enum Path { kAutoPath, kGemvPath, kGemmPath };
struct LinCase {
  int m;
  DType yt;
  int residual;  // 0 none, 1 other array, 2 in place
  Path path;
};

float residual_at(int r, int c, int n, DType t) {
  const float v = value(21, static_cast<size_t>(r) * n + c, 5.0f);
  return t == DType::kBF16 ? to_float(kernels::dense::float_to_bf16_bits(v)) : v;
}

#if TS_BLOCKS_RECORD

LinearPath path_of(Path p) { return p == kGemvPath ? LinearPath::kGemv : p == kGemmPath ? LinearPath::kGemm : LinearPath::kAuto; }

// Cases share the uploaded matrix: the arena is not reset here.
void record_linear(Rig& g, const LinCase& c, const Weights& w, const uint16_t* dw, int most) {
  const int ldy = pad64(w.n) + 64;
  const Inputs x{static_cast<uint64_t>(11 + c.m), c.m, w.k, w.k + 64};
  Out y(g, c.yt, c.m, w.n, ldy);
  LinearArgs a;
  a.w = desc(dw, w.n, w.k);
  a.x = up(g, x);
  a.ldx = x.ld;
  a.tokens = c.m;
  a.y = y.ptr();
  a.y_type = c.yt;
  a.ldy = ldy;
  a.path = path_of(c.path);
  if (c.residual) {
    Out other(g, c.yt, c.residual == 1 ? c.m : 1, w.n, ldy);
    const Out& r = c.residual == 1 ? other : y;
    r.set(g, [&](int i, int j) { return residual_at(i, j, w.n, c.yt); });
    a.residual = r.ptr();
    a.ld_residual = ldy;
  }
  ok_or_throw(linear(g.s(), a));
  y.save(g, pick_rows(c.m, most));
}

#else

Diff check_linear(Rig& g, const LinCase& c, const Weights& w, const std::vector<uint16_t>& hw, int most) {
  const auto pick = pick_rows(c.m, most);
  size_t broken = 0;
  const auto got = Out(g, c.yt, c.m, w.n, pad64(w.n) + 64).read(g, pick, &broken);
  CHECK_EQ(broken, 0u);
  Sums ref = ref_sums(hw, w.n, w.k, rows_of(Inputs{static_cast<uint64_t>(11 + c.m), c.m, w.k, 0}, pick));
  for (size_t i = 0; c.residual && i < pick.size(); ++i)
    for (int j = 0; j < w.n; ++j) {
      const float r = residual_at(pick[i], j, w.n, c.yt);
      ref.v[i * w.n + j] += r;
      ref.mag[i * w.n + j] += std::fabs(r);
    }
  const Diff d = compare(got, ref.v, ref.mag, c.yt);
  expect(d, c.yt, "linear " + std::to_string(w.n) + "x" + std::to_string(w.k) + " m=" + std::to_string(c.m) +
                      (c.residual ? " res" : "") + (c.path == kGemmPath ? " gemm" : c.path == kGemvPath ? " gemv" : " auto"));
  return d;
}

#endif

// All cases of one matrix.
void run_linear(Rig& g, const Weights& w, const std::vector<LinCase>& cases, int most, Diff* worst, bool print) {
#if TS_BLOCKS_RECORD
  (void)worst;
  (void)print;
  const uint16_t* dw = nullptr;
  for (size_t i = 0; i < cases.size(); ++i) {
    g.reset();
    // The matrix is the first allocation, so it stays in place over the resets.
    if (i == 0)
      dw = up(g, w);
    else
      g.raw((w.size() + 2048) * 2);
    record_linear(g, cases[i], w, dw, most);
  }
#else
  const auto hw = host(w);
  for (const LinCase& c : cases) {
    const Diff d = check_linear(g, c, w, hw, most);
    if (c.yt == DType::kF32 && d.n >= kNormElements) worst->rel = std::max(worst->rel, d.rel);
    worst->worst = std::max(worst->worst, d.worst);
    if (print && c.yt == DType::kF32 && !c.residual)
      std::printf("    %d x %d, m %d%s: %s\n", w.n, w.k, c.m, c.path == kGemmPath ? " gemm" : c.path == kGemvPath ? " gemv" : "", d.str().c_str());
  }
#endif
}

}  // namespace

TEST(linear_small_shapes) {
  Rig g("linear_small");
  Diff worst;
  for (int k : {64, 128, 1024})
    for (int n : {1, 16, 100, 127, 128, 129, 300}) {
      if (small_run() && (k == 1024 ? n != 129 : n == 300 || n == 1)) continue;
      std::vector<LinCase> cs;
      for (int m : {1, 2, 15, 16, 17, 31, 64, 127, 128, 129, 255, 257})
        for (DType yt : {DType::kBF16, DType::kF32})
          for (int res = 0; res < 3; ++res)
            if (!res || (n != 127 && m != 31)) cs.push_back(LinCase{m, yt, res, kGemmPath});
      run_linear(g, Weights{3, n, k, 0.1f}, cs, 300, &worst, false);
    }
#if !TS_BLOCKS_RECORD
  std::printf("    gemm, small shapes: %s\n", worst.str().c_str());
#endif
}

TEST(linear_decode_widths) {
  Rig g("linear_decode");
  Diff worst;
  for (auto nk : {std::pair<int, int>{1024, 1024}, {4096, 4096}, {1024, 4096}, {4096, 5120}, {1024, 12288}, {1024, 17408}}) {
    if (small_run() && nk.first != 1024) continue;
    std::vector<LinCase> cs;
    for (int b : {1, 2, 4, 5, 16})
      for (DType yt : {DType::kBF16, DType::kF32})
        for (int res : {0, 2})
          for (Path p : {kGemvPath, kGemmPath})
            cs.push_back(LinCase{b, yt, res, p});
    cs.push_back(LinCase{16, DType::kF32, 1, kAutoPath});
    run_linear(g, Weights{5, nk.first, nk.second, 0.1f}, cs, 16, &worst, true);
  }
}

TEST(linear_prefill_widths) {
  Rig g("linear_prefill");
  Diff worst;
  for (auto nk : {std::pair<int, int>{6144, 4096}, {12288, 4096}, {8192, 5120}, {4096, 12288}, {5120, 17408}, {300, 4096}, {300, 17408}}) {
    if (small_run() && nk.first != 300) continue;
    std::vector<LinCase> cs;
    for (int m : {17, 47, 128, 513, 2048})
      if (!small_run() || m <= 128)
      cs.push_back(LinCase{m, m == 513 ? DType::kBF16 : DType::kF32, m == 2048 ? 0 : m == 47 ? 2 : 1, kAutoPath});
    run_linear(g, Weights{6, nk.first, nk.second, 0.1f}, cs, 20, &worst, true);
  }
}

// Every m from 1 to 2,048: rows do not depend on the chunk (bit for bit), and nothing past the live rows is written.
#if TS_BLOCKS_RECORD
TEST(gemm_every_m_and_chunk) {
  Rig g("every_m");
  const int k = 128, M = 2048;
  for (int n : {40, 130}) {
    if (small_run()) break;
    g.reset();
    const int ldy = n + 8;
    const size_t row = static_cast<size_t>(ldy) * 4;
    const Inputs x{9, M, k, 192};
    LinearArgs a;
    a.w = desc(up(g, Weights{8, n, k, 0.1f}), n, k);
    a.x = up(g, x);
    a.ldx = x.ld;
    a.tokens = M;
    a.ldy = ldy;
    a.y_type = DType::kF32;
    a.path = LinearPath::kGemm;
    uint8_t* full = g.filled<uint8_t>((M + 2) * row, kGuard);
    uint8_t* dst = static_cast<uint8_t*>(g.raw((M + 8) * row));
    a.y = full;
    REQUIRE_OK(linear(g.s(), a));
    size_t wrong = 0, guard = 0;
    for (int m = 1; m <= M; m += n == 40 ? 1 : 37) {
      const size_t used = (m + 2) * row;  // the live rows and two more
      g.fill(dst, used, kGuard);
      a.tokens = m;
      a.y = dst;
      REQUIRE_OK(linear(g.s(), a));
      const uint8_t* raw = g.peek(dst, used);
      const uint8_t* want = g.peek(full, m * row, Gpu::kPinned / 2);
      for (int r = 0; r < m + 2; ++r) {
        const size_t live = r < m ? static_cast<size_t>(n) * 4 : 0;
        wrong += live && std::memcmp(raw + r * row, want + r * row, live) != 0;
        for (size_t i = live; i < row; ++i) guard += raw[r * row + i] != kGuard;
      }
    }
    CHECK_EQ(wrong, 0u);
    CHECK_EQ(guard, 0u);
  }
  if (small_run()) SKIP("large");
  // One chunk against 512/512/276 and 47/1,253.
  g.reset();
  const int n = 1024, k2 = 4096, kChunkRows = 1300;
  const Inputs x{13, kChunkRows, k2, k2};
  LinearArgs a;
  a.w = desc(up(g, Weights{12, n, k2, 0.1f}), n, k2);
  const uint16_t* dx = up(g, x);
  a.ldx = k2;
  a.ldy = n;
  const auto run = [&](const std::vector<int>& chunks) {
    uint16_t* y = g.zeros<uint16_t>(static_cast<size_t>(kChunkRows) * n);
    int at = 0;
    for (int c : chunks) {
      a.x = dx + static_cast<size_t>(at) * k2;
      a.y = y + static_cast<size_t>(at) * n;
      a.tokens = c;
      ok_or_throw(linear(g.s(), a));
      at += c;
    }
    return y;
  };
  const uint16_t *one = run({1300}), *two = run({47, 1253}), *three = run({512, 512, 276});
  CHECK(g.equal(one, two, static_cast<size_t>(kChunkRows) * n * 2));
  CHECK(g.equal(one, three, static_cast<size_t>(kChunkRows) * n * 2));
}
#endif

// The decode kernel and the GEMM (both tiles) compute the same sums in another order.
TEST(gemm_equals_gemv) {
  Rig g("gemm_gemv");
  for (auto nk : {std::pair<int, int>{1024, 1024}, {2048, 4096}, {1024, 5120}, {512, 12288}, {512, 17408}}) {
    const int n = nk.first, k = nk.second;
    if (small_run() && (n != 512)) continue;
    const Weights w{15, n, k, 0.1f};
#if !TS_BLOCKS_RECORD
    const auto hw = host(w);
#endif
    for (int m : {1, 2, 7, 16, 160}) {
      const Inputs x{17, m, k, k};
      std::vector<int> all;
      for (int i = 0; i < m; ++i) all.push_back(i);
#if !TS_BLOCKS_RECORD
      const float mag0 = ref_sums(hw, n, k, rows_of(x, {0})).mag[0];
#endif
      for (DType yt : {DType::kF32, DType::kBF16}) {
#if TS_BLOCKS_RECORD
        g.reset();
        LinearArgs a;
        a.w = desc(up(g, w), n, k);
        const uint16_t* dx = up(g, x);
        a.x = dx;
        a.ldx = k;
        a.tokens = m;
        a.y_type = yt;
        a.ldy = n;
        a.path = LinearPath::kGemm;
        Out ya(g, yt, m, n, n), yb(g, yt, m, n, n);
        a.y = ya.ptr();
        REQUIRE_OK(linear(g.s(), a));
        a.path = LinearPath::kGemv;
        for (int t = 0; t < m; t += 16) {
          a.x = dx + static_cast<size_t>(t) * k;
          a.y = static_cast<uint8_t*>(yb.ptr()) + static_cast<size_t>(t) * n * esize(yt);
          a.tokens = std::min(16, m - t);
          REQUIRE_OK(linear(g.s(), a));
        }
        ya.save(g);
        yb.save(g);
#else
        size_t broken = 0;
        const auto ga = Out(g, yt, m, n, n).read(g, &broken), gb = Out(g, yt, m, n, n).read(g, &broken);
        CHECK_EQ(broken, 0u);
        if (yt == DType::kF32) {
          const double rel = rel_between(ga, gb);
          CHECK(rel <= kBar);
          if (m == 160 || rel > kBar) std::printf("    %d x %d, m %d: gemm against gemv rel %.2e\n", n, k, m, rel);
        } else {
          // Equal, or neighbours when the sum is within the bar of a rounding boundary.
          size_t diff = 0, far = 0;
          for (size_t i = 0; i < ga.size(); ++i)
            if (ga[i] != gb[i]) {
              ++diff;
              far += std::fabs(ga[i] - gb[i]) > 2.0 * half_ulp(std::max(std::fabs(ga[i]), std::fabs(gb[i]))) + 4e-6 * mag0;
            }
          CHECK_EQ(far, 0u);
          CHECK(diff * 500 <= ga.size() + 5000);
          if (m == 160) std::printf("    %d x %d, m %d: %zu of %zu bf16 values differ by a rounding\n", n, k, m, diff, ga.size());
        }
#endif
      }
    }
  }
}

// The decode kernel with the inputs cut among eight waves, as some devices run it (decode_split.h), asked for
// by its configuration so that every device and the emulation run it: the bars of every other linear test, the guards, the
// kernel's own cut within the same bar, and rows that do not depend on the others of their step.
TEST(decode_split_sums) {
  Rig g("decode_split");
  namespace kd = kernels::dense;
  for (auto nk : {std::pair<int, int>{1, 4096}, {33, 4096}, {100, 4096}, {64, 12288}, {1, 1024}, {100, 1024}, {100, 2048}, {100, 3072}, {1030, 4096}, {1030, 1024}, {4096, 12288}}) {
    const int n = nk.first, k = nk.second;
    if (small_run() && n > 100) continue;
    for (bool glu : {false, true}) {
      if (glu && k != 4096 && k != 1024) continue;
      const Weights w{41, n, k, 0.1f}, wu{42, n, k, 0.1f};
      const int most = 16;
      const Inputs x{43, most, k, k + 64};
      const int ld = pad64(n) + 64;
#if TS_BLOCKS_RECORD
      g.reset();
      const uint16_t *dw = up(g, w), *du = glu ? up(g, wu) : nullptr, *dx = up(g, x);
      backend::Stream& s = g.s();
#else
      const auto hw = host(w), hu = glu ? host(wu) : std::vector<uint16_t>();
      std::vector<int> all;
      for (int i = 0; i < most; ++i) all.push_back(i);
      const Sums rw = ref_sums(hw, n, k, rows_of(x, all)), ru = glu ? ref_sums(hu, n, k, rows_of(x, all)) : Sums();
#endif
      for (DType yt : {DType::kF32, DType::kBF16}) {
        if (glu && yt == DType::kF32) continue;
#if TS_BLOCKS_RECORD
        kd::GemvArgs v;
        v.w.type = kd::WeightType::kBF16;
        v.w.n = n;
        v.w.k = k;
        v.w.data = dw;
        if (glu) {
          v.w_up = v.w;
          v.w_up.data = du;
          v.ep.glu = kd::GluKind::kSilu;
        }
        v.x_type = DType::kBF16;
        v.ldx = x.ld;
        v.y_type = yt;
        v.ldy = ld;
        kd::GemvConfig cfg = decode_split("gfx1151", v);
        CHECK_EQ(cfg.lanes_per_row, k == 1024 || k == 3072 ? 16 : 32);
        CHECK_EQ(cfg.ksplit, 8);
        const auto run = [&](int b, int first, const Out& y, int row, const kd::GemvConfig& c) {
          v.batch = b;
          v.x = dx + static_cast<size_t>(first) * x.ld;
          v.y = static_cast<uint8_t*>(y.ptr()) + static_cast<size_t>(row) * y.row_bytes();
          REQUIRE_OK(kd::gemv(s, v, c));
        };
        Out one(g, yt, most, n, ld), own(g, yt, most, n, ld);
        for (int i = 0; i < most; ++i) run(1, i, one, i, cfg);
        run(most, 0, own, 0, kd::GemvConfig{});
        for (int b : {2, 3, 4, 5, 16}) {
          Out y(g, yt, most, n, ld);
          for (int i = 0; i < most; i += b) run(std::min(b, most - i), i, y, i, cfg);
          CHECK(g.equal(one.base, y.base, one.bytes()));
        }
#if !TS_BLOCKS_EMU
        // What the engine launches is the cut of this device's architecture.
        Out eng(g, yt, most, n, ld), here(g, yt, most, n, ld);
        for (int i = 0; i < most; i += 4) {
          run(4, i, here, i, decode_split(g.dev().info().arch.c_str(), v));
          v.y = static_cast<uint8_t*>(eng.ptr()) + static_cast<size_t>(i) * eng.row_bytes();
          REQUIRE_OK(decode(s, v));
        }
        CHECK(g.equal(here.base, eng.base, here.bytes()));
#endif
        one.save(g);
        own.save(g);
#else
        size_t broken = 0;
        const auto a = Out(g, yt, most, n, ld).read(g, &broken), o = Out(g, yt, most, n, ld).read(g, &broken);
        CHECK_EQ(broken, 0u);
        std::vector<float> ref(rw.v), mag(rw.mag);
        for (size_t i = 0; glu && i < ref.size(); ++i) {
          const double gd = rw.v[i], ud = ru.v[i], sg = 1.0 / (1.0 + std::exp(-gd));
          ref[i] = static_cast<float>(gd * sg * ud);
          mag[i] = static_cast<float>(1.1 * rw.mag[i] * std::fabs(ud) + std::fabs(gd * sg) * ru.mag[i] + std::fabs(ref[i]));
        }
        const std::string what = std::to_string(n) + "x" + std::to_string(k) + (glu ? " swiglu" : "");
        const Diff d = compare(a, ref, mag, yt), e = compare(o, ref, mag, yt);
        expect(d, yt, "split sums " + what);
        expect(e, yt, "the kernel's own cut " + what);
        if (yt == DType::kF32) {
          if (a.size() >= kNormElements) CHECK(rel_between(a, o) <= kBar);
          std::printf("    %s: 8 waves: %s; own cut: %s\n", what.c_str(), d.str().c_str(), e.str().c_str());
        }
#endif
      }
    }
  }
}

// ---- SwiGLU -----------------------------------------------------------------------------------------------

TEST(swiglu_both_paths) {
  Rig rig("swiglu");
  for (auto nk : {std::pair<int, int>{1, 64}, {64, 64}, {65, 128}, {200, 1024}, {3072, 1024}, {12288, 4096}, {17408, 5120}}) {
    const int n = nk.first, k = nk.second;
    if (small_run() && n > 3072) continue;
    const Weights wg{31, n, k, 0.08f}, wu{32, n, k, 0.08f};
#if TS_BLOCKS_RECORD
    const uint16_t *dg = nullptr, *du = nullptr;
#else
    const auto hg = host(wg), hu = host(wu);
#endif
    for (int m : {1, 2, 16, 17, 129, 600}) {
      const int ldy = pad64(n) + 64;
      const Inputs x{33, m, k, k + 64};
      if (small_run() && n == 3072 && m > 17) continue;
      const auto pick = pick_rows(m, 17);
      for (Path path : {kGemvPath, kGemmPath}) {
        if (path == kGemvPath && m > 16) continue;
#if TS_BLOCKS_RECORD
        rig.reset();
        if (!dg) {
          dg = up(rig, wg);
          du = up(rig, wu);
        } else {
          rig.raw((wg.size() + 2048) * 2);
          rig.raw((wu.size() + 2048) * 2);
        }
        Out y(rig, DType::kBF16, m, n, ldy);
        SwigluArgs a;
        a.gate = desc(dg, n, k);
        a.up = desc(du, n, k);
        a.h = up(rig, x);
        a.ldh = x.ld;
        a.tokens = m;
        a.y = y.bf16();
        a.ldy = ldy;
        a.path = path_of(path);
        REQUIRE_OK(swiglu(rig.s(), a));
        y.save(rig, pick);
#else
        size_t broken = 0;
        const auto got = Out(rig, DType::kBF16, m, n, ldy).read(rig, pick, &broken);
        CHECK_EQ(broken, 0u);
        const auto in = rows_of(x, pick);
        const Sums rg = ref_sums(hg, n, k, in), ru = ref_sums(hu, n, k, in);
        std::vector<float> ref(rg.v.size()), mag(rg.v.size());
        for (size_t i = 0; i < ref.size(); ++i) {
          const double gd = rg.v[i], ud = ru.v[i], sg = 1.0 / (1.0 + std::exp(-gd));
          ref[i] = static_cast<float>(gd * sg * ud);
          mag[i] = static_cast<float>(1.1 * rg.mag[i] * std::fabs(ud) + std::fabs(gd * sg) * ru.mag[i] + std::fabs(ref[i]));  // d(silu) <= 1.1 |dg|
        }
        expect(compare(got, ref, mag, DType::kBF16), DType::kBF16,
               "swiglu " + std::to_string(n) + "x" + std::to_string(k) + " m=" + std::to_string(m));
#endif
      }
    }
  }
}

// ---- head -------------------------------------------------------------------------------------------------

TEST(head_rows_and_logits) {
  Rig g("head");
  for (int H : {1024, 4096, 5120})
    for (DType xt : {DType::kBF16, DType::kF32})
      for (int B : {1, 2, 16}) {
        const int V = 2001, T = 40, ldx = H + 64, ldl = 2048;
        const Weights w{41, V + 7, H, 0.1f}, gain{43, 1, H, 1.0f};  // more rows stored than sampled
        const auto x_at = [&](int t, int c) {
          const float v = value(42, static_cast<size_t>(t) * H + c, 1.5f);
          return xt == DType::kBF16 ? to_float(kernels::dense::float_to_bf16_bits(v)) : v;
        };
        std::vector<int32_t> logit(B), seq(B);
        for (int b = 0; b < B; ++b) {
          logit[b] = b % 5 == 4 ? -1 : (b * 7 + 3) % T;
          seq[b] = logit[b] < 0 ? -1 : b % kS;
        }
#if TS_BLOCKS_RECORD
        g.reset();
        Out x(g, xt, T, H, ldx), scratch(g, DType::kBF16, B, H, ldx), lg(g, DType::kF32, B, V, ldl);
        x.set(g, x_at);
        HeadArgs a;
        a.x = x.ptr();
        a.x_type = xt;
        a.ldx = ldx;
        a.gain = up(g, gain);
        a.eps = 1e-6f;
        a.w = desc(up(g, w), V, H);
        a.step.rows = B;
        a.step.row_logit = g.up(logit);
        a.step.row_seq = g.up(seq);
        a.seqs = SeqView{nullptr, g.zeros<uint32_t>(kS), kS};
        a.scratch = scratch.bf16();
        a.ld_scratch = ldx;
        a.logits = static_cast<float*>(lg.ptr());
        a.ld_logits = ldl;
        REQUIRE_OK(head(g.s(), a));
        scratch.save(g);
        lg.save(g);
        g.save(a.seqs.error, kS * 4);
#else
        size_t broken = 0;
        const auto h = Out(g, DType::kBF16, B, H, ldx).read(g, &broken);
        const auto got = Out(g, DType::kF32, B, V, ldl).read(g, &broken);
        CHECK_EQ(broken, 0u);
        for (uint32_t e : g.load_as<uint32_t>(kS)) CHECK_EQ(e, 0u);
        const auto gv = host(gain);
        size_t off = 0;
        for (int b = 0; b < B; ++b) {
          std::vector<float> in(H), r(H, 0.0f);
          for (int c = 0; logit[b] >= 0 && c < H; ++c) in[c] = x_at(logit[b], c);
          if (logit[b] >= 0) ref::qwen3::rms_norm(in.data(), gv.data(), H, 1e-6, ref::qwen3::EpsPlace::kInside, r.data());
          for (int c = 0; c < H; ++c) off += std::fabs(h[static_cast<size_t>(b) * H + c] - r[c]) > 1.0001 * half_ulp(r[c]);
        }
        CHECK_EQ(off, 0u);
        auto hw = host(w);
        hw.resize(static_cast<size_t>(V) * H);
        const Sums r = ref_sums(hw, V, H, h);
        expect(compare(got, r.v, r.mag, DType::kF32), DType::kF32, "head H=" + std::to_string(H) + " B=" + std::to_string(B));
        size_t nonzero = 0;
        for (int b = 0; b < B; ++b)
          for (int c = 0; logit[b] < 0 && c < V; ++c) nonzero += got[static_cast<size_t>(b) * V + c] != 0.0f;
        CHECK_EQ(nonzero, 0u);
#endif
      }
}

// ---- bit checks that need no reference: the GPU process does them with the pinned buffer only --------------

#if TS_BLOCKS_RECORD

TEST(step_end_and_gather) {
  Rig g("step_end");
  const auto is = [&](const int32_t* p, const std::vector<int32_t>& v) { return std::memcmp(g.peek(p, v.size() * 4), v.data(), v.size() * 4) == 0; };
  for (int B : {1, 2, 16, 64, 65, 200}) {
    g.reset();
    const int S = 300;
    std::vector<int32_t> seq(B + 2, 5), last(S), tok(B + 2), np(B + 2), pos(B + 2), ids(B + 2, -7);
    for (int i = 0; i < S; ++i) last[i] = 1000 + i;
    for (int b = 0; b < B + 2; ++b) {
      if (b < B) seq[b] = b % 3 == 1 ? -1 : S - 1 - b;
      tok[b] = 5000 + b;
      np[b] = 10 * b;
      pos[b] = 20 * b;
    }
    int32_t *dseq = g.up(seq), *dlast = g.up(last), *dtok = g.up(tok), *dnp = g.up(np), *dpos = g.up(pos), *dids = g.up(ids);
    REQUIRE_OK(gather_inputs(g.s(), B, dseq, dlast, dids));
    for (int b = 0; b < B; ++b) ids[b] = seq[b] < 0 ? 0 : last[seq[b]];
    CHECK(is(dids, ids));
    // Prefill form: only last_tok moves.
    REQUIRE_OK(step_end(g.s(), B, dseq, dtok, dlast, nullptr, nullptr, nullptr));
    for (int b = 0; b < B; ++b)
      if (seq[b] >= 0) last[seq[b]] = tok[b];
    CHECK(is(dlast, last));
    CHECK(is(dnp, np));
    CHECK(is(dpos, pos));
    REQUIRE_OK(step_end(g.s(), B, dseq, dtok, dlast, dnp, dpos, dids));
    for (int b = 0; b < B; ++b)
      if (seq[b] >= 0) {
        ++np[b];
        ++pos[b];
        ids[b] = tok[b];
      }
    CHECK(is(dlast, last));
    CHECK(is(dnp, np));
    CHECK(is(dpos, pos));
    CHECK(is(dids, ids));
  }
  int32_t* d = g.zeros<int32_t>(4);
  CHECK(!gather_inputs(g.s(), 0, d, d, d).is_ok());
  CHECK(!step_end(g.s(), 1, d, d, d, d, nullptr, nullptr).is_ok());
  CHECK(!step_end(g.s(), 1, d, d, d, nullptr, nullptr, d).is_ok());
}

// The launches of one layer's linear work, captured: the node counts are a budget, and a replay reads
// ids, rows and states from device memory.
TEST(graph_nodes_and_replay) {
  Rig g("graph");
  const int H = 1024, F = 3072, V = 500, T = 16;
  backend::Stream& s = g.s();
  std::vector<int32_t> ids(T), rows(T), seq(T, 0);
  for (int t = 0; t < T; ++t) rows[t] = t;
  int32_t *dids = g.zeros<int32_t>(T), *dseq = g.zeros<int32_t>(T);
  uint32_t* err = g.zeros<uint32_t>(kS);
  StepView step;
  step.rows = step.tokens = T;
  step.input_ids = dids;
  step.tok_row = step.row_logit = g.up(rows);
  step.row_seq = dseq;
  const SeqView seqs{nullptr, err, kS};
  uint16_t* x = g.zeros<uint16_t>(static_cast<size_t>(T) * H);
  uint16_t* h = g.zeros<uint16_t>(static_cast<size_t>(T) * H);
  uint16_t* q = g.zeros<uint16_t>(static_cast<size_t>(T) * H);
  uint16_t* f = g.zeros<uint16_t>(static_cast<size_t>(T) * F);
  const size_t lbytes = static_cast<size_t>(T) * V * 4;
  float *logits = g.zeros<float>(lbytes / 4), *want = g.zeros<float>(lbytes / 4);
  EmbedArgs e;
  e.table = up(g, Weights{1, V, H, 0.5f});
  e.table_rows = V;
  e.width = H;
  e.step = step;
  e.seqs = seqs;
  e.x = x;
  e.ldx = H;
  NormArgs n;
  n.x = x;
  n.ldx = H;
  n.gain = up(g, Weights{2, 1, H, 1.0f});
  n.width = H;
  n.eps = 1e-6f;
  n.step = step;
  n.seqs = seqs;
  n.h = h;
  n.ldh = H;
  LinearArgs l;
  l.w = desc(up(g, Weights{3, H, H, 0.05f}), H, H);
  l.x = h;
  l.ldx = H;
  l.tokens = T;
  l.y = q;
  l.ldy = H;
  SwigluArgs sg;
  sg.gate = desc(up(g, Weights{4, F, H, 0.05f}), F, H);
  sg.up = desc(up(g, Weights{5, F, H, 0.05f}), F, H);
  sg.h = h;
  sg.ldh = H;
  sg.tokens = T;
  sg.y = f;
  sg.ldy = F;
  LinearArgs dn;
  dn.w = desc(up(g, Weights{6, H, F, 0.05f}), H, F);
  dn.x = f;
  dn.ldx = F;
  dn.tokens = T;
  dn.y = x;
  dn.ldy = H;
  dn.residual = x;
  dn.ld_residual = H;
  HeadArgs hd;
  hd.x = x;
  hd.ldx = H;
  hd.gain = n.gain;
  hd.eps = 1e-6f;
  hd.w = desc(e.table, V, H);  // tied
  hd.step = step;
  hd.seqs = seqs;
  hd.scratch = h;
  hd.ld_scratch = H;
  hd.logits = logits;
  hd.ld_logits = V;
  const auto nodes = [&](const std::function<Status()>& fn) -> size_t {
    g.sync();
    ok_or_throw(s.begin_capture());
    const Status st = fn();
    auto gr = s.end_capture();
    ok_or_throw(st);
    ok_or_throw(gr.status());
    return gr.value()->node_count();
  };
  for (LinearPath path : {LinearPath::kGemv, LinearPath::kGemm, LinearPath::kAuto}) {
    l.path = sg.path = dn.path = path;
    CHECK_EQ(nodes([&] { return embed(s, e); }), 1u);
    CHECK_EQ(nodes([&] { return rmsnorm(s, n); }), 1u);
    CHECK_EQ(nodes([&] { return linear(s, l); }), 1u);
    CHECK_EQ(nodes([&] { return swiglu(s, sg); }), 1u);
    CHECK_EQ(nodes([&] { return linear(s, dn); }), 1u);
    CHECK_EQ(nodes([&] { return head(s, hd); }), 2u);
    CHECK_EQ(nodes([&] { return gather_inputs(s, T, dseq, dids, dids); }), 1u);
    CHECK_EQ(nodes([&] { return step_end(s, T, dseq, dids, dids, dids, dids, dids); }), 1u);
    const auto all = [&]() -> Status {
      TS_RETURN_IF_ERROR(embed(s, e));
      TS_RETURN_IF_ERROR(rmsnorm(s, n));
      TS_RETURN_IF_ERROR(linear(s, l));
      TS_RETURN_IF_ERROR(swiglu(s, sg));
      TS_RETURN_IF_ERROR(linear(s, dn));
      return head(s, hd);
    };
    g.sync();
    REQUIRE_OK(s.begin_capture());
    const Status st = all();
    auto gr = s.end_capture();
    REQUIRE_OK(st);
    REQUIRE_OK(gr);
    // Other ids, other rows, one inactive: the replay must match an eager run from the same state bit for bit.
    for (int round = 0; round < 3; ++round) {
      for (int t = 0; t < T; ++t) {
        ids[t] = (t * 17 + round * 5) % V;
        seq[t] = (t + round) % kS;
      }
      if (round == 2) seq[4] = -1;
      g.put(dids, T, [&](size_t i) { return ids[i]; });
      g.put(dseq, T, [&](size_t i) { return seq[i]; });
      const auto clear = [&] {
        for (uint16_t* a : {x, h}) g.fill(a, static_cast<size_t>(T) * H * 2, 0);
      };
      clear();
      hd.logits = want;
      REQUIRE_OK(all());
      hd.logits = logits;
      clear();
      g.fill(logits, lbytes, kGuard);
      g.sync();
      REQUIRE_OK(gr.value()->launch(s));
      CHECK(g.equal(logits, want, lbytes));
    }
    const uint32_t* er = reinterpret_cast<const uint32_t*>(g.peek(err, kS * 4));
    for (int i = 0; i < kS; ++i) CHECK_EQ(er[i], 0u);
  }
}

TEST(linear_refusals) {
  Rig g("refusals");
  backend::Stream& s = g.s();
  uint16_t* d = g.zeros<uint16_t>(1 << 20);
  uint16_t* y = g.zeros<uint16_t>(1 << 20);
  LinearArgs a;
  a.w = desc(d, 128, 128);
  a.x = d;
  a.ldx = 128;
  a.tokens = 4;
  a.y = y;
  a.ldy = 128;
  REQUIRE_OK(linear(s, a));
  const auto bad = [&](const std::function<void(LinearArgs&)>& f) {
    for (LinearPath path : {LinearPath::kGemv, LinearPath::kGemm}) {
      LinearArgs b = a;
      b.path = path;
      f(b);
      CHECK(!linear(s, b).is_ok());
    }
  };
  bad([](LinearArgs& b) { b.w.k = 112; });
  bad([](LinearArgs& b) { b.w.format = MatrixFormat::kNVFP4; });
  bad([](LinearArgs& b) { b.w.format = MatrixFormat::kFP8; });
  bad([](LinearArgs& b) { b.tokens = 0; });
  bad([](LinearArgs& b) { b.ldx = 120; });
  bad([](LinearArgs& b) { b.ldx = 132; });
  bad([](LinearArgs& b) { b.ldy = 127; });
  bad([](LinearArgs& b) { b.x = b.x + 1; });
  bad([](LinearArgs& b) { b.y_type = DType::kF16; });
  bad([](LinearArgs& b) {
    b.residual = b.y;
    b.ld_residual = 100;
  });
  LinearArgs c = a;
  c.tokens = 17;
  c.path = LinearPath::kGemv;
  CHECK(!linear(s, c).is_ok());
  SwigluArgs w;
  w.gate = desc(d, 128, 128);
  w.up = desc(d, 128, 64);
  w.h = d;
  w.ldh = 128;
  w.tokens = 4;
  w.y = y;
  w.ldy = 128;
  CHECK(!swiglu(s, w).is_ok());
  NormArgs n;
  n.x = d;
  n.ldx = 128;
  n.gain = d;
  n.width = kMaxNormWidth + 1;
  n.step.tokens = 1;
  n.h = y;
  n.ldh = 128;
  CHECK(!rmsnorm(s, n).is_ok());
  n.width = 125;
  n.ldh = 124;
  CHECK(!rmsnorm(s, n).is_ok());
  HeadArgs h;
  h.x = d;
  h.ldx = 128;
  h.gain = d;
  h.w = desc(d, 128, 128);
  h.step.rows = 17;
  h.step.row_logit = h.step.row_seq = reinterpret_cast<const int32_t*>(d);
  h.scratch = y;
  h.ld_scratch = 128;
  h.logits = reinterpret_cast<float*>(y);
  h.ld_logits = 128;
  CHECK(!head(s, h).is_ok());
  EmbedArgs e;
  e.table = d;
  e.table_rows = 4;
  e.width = 100;
  e.step.tokens = 1;
  e.step.input_ids = reinterpret_cast<const int32_t*>(d);
  e.x = y;
  e.ldx = 104;
  CHECK(!embed(s, e).is_ok());
}

// The compiled shapes of the 2 % gate and the tile variants give the bits of the library build. Values made on the
// device; comparisons through the pinned buffer.
#if !TS_BLOCKS_EMU
TEST(fixed_builds_match) {
  Rig g("fixed");
  struct Sh {
    int n, k;
    bool glu, res;
  };
  namespace kd = kernels::dense;
  backend::Stream& s = g.s();
  for (const Sh& sh : {Sh{6144, 4096, false, false}, Sh{4096, 12288, false, true}, Sh{12288, 4096, true, false},
                       Sh{5120, 17408, false, true}, Sh{17408, 5120, true, false}}) {
    g.reset();
    const size_t e = static_cast<size_t>(sh.n) * sh.k;
    const int m = 2048;
    const size_t out = static_cast<size_t>(m) * sh.n, xn = static_cast<size_t>(m) * sh.k;
    const auto rnd = [&](size_t n, uint64_t seed, float lim) {
      uint16_t* p = static_cast<uint16_t*>(g.raw(n * 2));
      ok_or_throw(kd::fill_random(s, p, DType::kBF16, n, seed, -lim, lim));
      return p;
    };
    const uint16_t* w = rnd(e, 1, 0.1f);
    const uint16_t* u = sh.glu ? rnd(e, 2, 0.1f) : nullptr;
    const uint16_t* x = rnd(xn, 3, 1.0f);
    const uint16_t* r = rnd(out, 4, 1.0f);
    uint16_t *y0 = g.zeros<uint16_t>(out), *y1 = g.zeros<uint16_t>(out);
    GemmBf16Args a;
    a.w = w;
    a.w_up = u;
    a.n = sh.n;
    a.k = sh.k;
    a.x = x;
    a.ldx = sh.k;
    a.ldy = sh.n;
    a.residual = sh.res ? r : nullptr;
    a.ld_residual = sh.n;
    for (int mm : {2048, 16}) {
      const size_t bytes = static_cast<size_t>(mm) * sh.n * 2;
      a.m = mm;
      a.y = y0;
      REQUIRE_OK(gemm_bf16(s, a));
      a.y = y1;
      for (int v = -1; v < (mm == 16 ? 5 : 2); ++v)
        for (int mf : {0, 1}) {
          if (v < 0 && mf) continue;
          g.fill(y1, bytes, kGuard);
          REQUIRE_OK(v < 0 ? blocks_fixed::gemm(s, a) : blocks_fixed::gemm_variant(s, a, v, mf));
          CHECK(g.equal(y0, y1, bytes));
        }
    }
    for (int b : {1, 4}) {
      kd::GemvArgs v;
      v.w.type = kd::WeightType::kBF16;
      v.w.n = sh.n;
      v.w.k = sh.k;
      v.w.data = w;
      v.w_up = v.w;
      v.w_up.data = u;
      v.x = x;
      v.x_type = DType::kBF16;
      v.ldx = sh.k;
      v.batch = b;
      v.y = y0;
      v.y_type = DType::kBF16;
      v.ldy = sh.n;
      v.ep.glu = sh.glu ? kd::GluKind::kSilu : kd::GluKind::kNone;
      v.ep.residual = sh.res ? r : nullptr;
      v.ep.ld_aux = sh.n;
      REQUIRE_OK(kd::gemv(s, v, decode_config(s, v)));
      v.y = y1;
      REQUIRE_OK(blocks_fixed::gemv(s, v));
      CHECK(g.equal(y0, y1, static_cast<size_t>(b) * sh.n * 2));
    }
  }
}

// A compiled copy of the decode kernel against the generic build: one shape and one batch a process (run them one by one).
void copy_matches(const char* name, int n, int k, bool residual, int batch) {
  Rig g(name);
  namespace kd = kernels::dense;
  backend::Stream& s = g.s();
  const auto rnd = [&](size_t count, uint64_t seed, float lim) {
    uint16_t* p = static_cast<uint16_t*>(g.raw(count * 2));
    ok_or_throw(kd::fill_random(s, p, DType::kBF16, count, seed, -lim, lim));
    return p;
  };
  const size_t bytes = static_cast<size_t>(batch) * n * 2, row = static_cast<size_t>(n) * 2;
  kd::GemvArgs v;
  v.w.type = kd::WeightType::kBF16;
  v.w.n = n;
  v.w.k = k;
  v.w.data = rnd(static_cast<size_t>(n) * k, 1, 0.1f);
  v.x = rnd(static_cast<size_t>(batch) * k, 3, 1.0f);
  v.x_type = DType::kBF16;
  v.ldx = k;
  v.batch = batch;
  v.y_type = DType::kBF16;
  v.ldy = n;
  const uint16_t* r = rnd(static_cast<size_t>(batch) * n, 4, 1.0f);
  if (residual) v.ep.residual = r;
  v.ep.ld_aux = n;
  uint16_t *y0 = g.filled<uint16_t>(static_cast<size_t>(batch) * n, 0), *y1 = g.filled<uint16_t>(static_cast<size_t>(batch + 1) * n, kGuard);
  std::printf("  generic\n");
  std::fflush(stdout);
  v.y = y0;
  REQUIRE_OK(kd::gemv(s, v, decode_config(s, v)));
  g.sync();
  std::printf("  copy\n");
  std::fflush(stdout);
  v.y = y1;
  CHECK(has_decode_copy(v));
  REQUIRE_OK(decode(s, v));
  g.sync();
  std::printf("  compare\n");
  std::fflush(stdout);
  CHECK(g.equal(y0, y1, bytes));
  const uint8_t* past = g.peek(reinterpret_cast<uint8_t*>(y1) + bytes, row);
  size_t touched = 0;
  for (size_t i = 0; i < row; ++i) touched += past[i] != kGuard;
  CHECK_EQ(touched, 0u);
  kd::GemvArgs o = v;
  o.batch = 5;
  CHECK(!has_decode_copy(o));
  o = v;
  o.ldx += 64;
  CHECK(!has_decode_copy(o));
  o = v;
  o.ep.residual = residual ? nullptr : r;
  CHECK(!has_decode_copy(o));
  o = v;
  o.y_type = DType::kF32;
  CHECK(!has_decode_copy(o));
}
TEST(copy_4096x4096_b1) { copy_matches("copy_4096_1", 4096, 4096, true, 1); }
TEST(copy_4096x4096_b2) { copy_matches("copy_4096_2", 4096, 4096, true, 2); }
TEST(copy_4096x4096_b3) { copy_matches("copy_4096_3", 4096, 4096, true, 3); }
TEST(copy_4096x4096_b4) { copy_matches("copy_4096_4", 4096, 4096, true, 4); }
TEST(copy_6144x4096_b1) { copy_matches("copy_6144_1", 6144, 4096, false, 1); }
TEST(copy_6144x4096_b2) { copy_matches("copy_6144_2", 6144, 4096, false, 2); }
TEST(copy_6144x4096_b3) { copy_matches("copy_6144_3", 6144, 4096, false, 3); }
TEST(copy_6144x4096_b4) { copy_matches("copy_6144_4", 6144, 4096, false, 4); }

// A compiled copy with the cut of decode_split.h against the generic build with the same cut, on any device: one shape a process.
void split_copy_matches(const char* name, int n, int k, bool glu, bool residual, bool f32) {
  Rig g(name);
  namespace kd = kernels::dense;
  backend::Stream& s = g.s();
  const auto rnd = [&](size_t count, uint64_t seed, float lim) {
    uint16_t* p = static_cast<uint16_t*>(g.raw(count * 2));
    ok_or_throw(kd::fill_random(s, p, DType::kBF16, count, seed, -lim, lim));
    return p;
  };
  const size_t el = f32 ? 4 : 2, row = static_cast<size_t>(n) * el;
  kd::GemvArgs v;
  v.w.type = kd::WeightType::kBF16;
  v.w.n = n;
  v.w.k = k;
  v.w.data = rnd(static_cast<size_t>(n) * k, 1, 0.1f);
  if (glu) {
    v.w_up = v.w;
    v.w_up.data = rnd(static_cast<size_t>(n) * k, 2, 0.1f);
    v.ep.glu = kd::GluKind::kSilu;
  }
  v.x = rnd(static_cast<size_t>(5) * k, 3, 1.0f);
  v.x_type = DType::kBF16;
  v.ldx = k;
  v.y_type = f32 ? DType::kF32 : DType::kBF16;
  v.ldy = n;
  const uint16_t* r = rnd(static_cast<size_t>(5) * n, 4, 1.0f);
  if (residual) v.ep.residual = r;
  v.ep.ld_aux = n;
  uint8_t *y0 = g.filled<uint8_t>(5 * row, 0), *y1 = g.filled<uint8_t>(6 * row, kGuard);
  v.batch = 1;
  const kd::GemvConfig cut = decode_split("gfx1151", v);
  for (int b = 1; b <= 4; ++b) {
    v.batch = b;
    v.y = y0;
    REQUIRE_OK(kd::gemv(s, v, cut));
    g.fill(y1, 6 * row, kGuard);
    v.y = y1;
    CHECK(has_split_copy(v, cut));
    REQUIRE_OK(decode_split_copy(s, v, cut));
    g.sync();
    CHECK(g.equal(y0, y1, static_cast<size_t>(b) * row));
    g.fill(y0, row, kGuard);
    g.sync();
    CHECK(g.equal(y0, y1 + static_cast<size_t>(b) * row, row));
  }
  kd::GemvArgs o = v;
  o.batch = 5;
  CHECK(!has_split_copy(o, cut));
  CHECK(!has_split_copy(v, kd::GemvConfig{}));
  o = v;
  o.ldx += 64;
  CHECK(!has_split_copy(o, cut));
  o = v;
  o.ep.residual = residual ? nullptr : r;
  CHECK(!has_split_copy(o, cut));
  o = v;
  o.y_type = f32 ? DType::kBF16 : DType::kF32;
  CHECK(!has_split_copy(o, cut));
}
TEST(split_copy_4096x4096) { split_copy_matches("split_copy_o", 4096, 4096, false, true, false); }
TEST(split_copy_6144x4096) { split_copy_matches("split_copy_qkv", 6144, 4096, false, false, false); }
TEST(split_copy_4096x12288) { split_copy_matches("split_copy_down", 4096, 12288, false, true, false); }
TEST(split_copy_4096x1024) { split_copy_matches("split_copy_qkv06", 4096, 1024, false, false, false); }
TEST(split_copy_1024x2048) { split_copy_matches("split_copy_o06", 1024, 2048, false, true, false); }
TEST(split_copy_3072x1024_swiglu) { split_copy_matches("split_copy_gate06", 3072, 1024, true, false, false); }
TEST(split_copy_1024x3072) { split_copy_matches("split_copy_down06", 1024, 3072, false, true, false); }
TEST(split_copy_151669x1024) { split_copy_matches("split_copy_head06", 151669, 1024, false, false, true); }

#endif  // !TS_BLOCKS_EMU
#endif  // TS_BLOCKS_RECORD

template <int tokens>
static void check_strix_prefill(const char* name) {
  Rig g(name);
#if TS_BLOCKS_RECORD
  const bool supported = g.dev().info().arch == "gfx1151";
  g.save_value(supported);
#else
  const bool supported = g.load_as<int32_t>(1)[0] != 0;
#endif
  if (!supported) SKIP("requires gfx1151");
#if TS_BLOCKS_RECORD && !TS_BLOCKS_EMU
  constexpr int top = 8, width = 2048, hidden = 512, experts = 256;
  constexpr int slots = tokens * top, acts = slots * hidden, outputs = tokens * width;
  // Exercise the two tails around a full tile, plus experts spanning multiple stripes.
  constexpr int tile = tokens == 4096 ? 128 : 64;
  auto* ids = g.up<int32_t>(slots, [](size_t i) {
    const int j = i % top;
    return j < 3 && i / top >= static_cast<size_t>(tile - 1 + j) ? j + 8 : j;
  });
  auto* weights = g.zeros<float>(slots);
  // Share storage across both descriptors. Only experts 0..10 are referenced.
  constexpr size_t plane = 2 * hidden * width;
  auto* codes = static_cast<uint8_t*>(g.raw(experts * plane / 2));
  auto* scales = static_cast<uint8_t*>(g.raw(experts * plane / 16));
  g.put(codes, 11 * plane / 2, [](size_t i) {
    return static_cast<uint8_t>((static_cast<uint32_t>(i) * 2654435769u) >> 24);
  });
  g.put(scales, 11 * plane / 16, [](size_t i) { return static_cast<uint8_t>(0x30 + i % 9); });
  auto* globals = g.up<float>(experts, [](size_t) { return 1.0f / 16; });
  MoeExpertsDesc gate{MoeExpertFormat::kNVFP4, experts, 2 * hidden, width, codes, scales, globals};
  MoeExpertsDesc down{MoeExpertFormat::kNVFP4, experts, width, hidden, codes, scales, globals};
  auto* x = g.up<uint16_t>(outputs, [](size_t i) { return value_bf16(409, i, 0.25f); });
  auto* a = g.up<uint16_t>(acts, [](size_t i) {
    return kernels::dense::float_to_bf16_bits((static_cast<uint32_t>(i) * 2246822519u) >> 31 ? 1.f : -1.f);
  });
  auto* act = g.filled<uint16_t>(2 * acts, 0x55);
  g.fill(act + acts, acts * sizeof(uint16_t), 0xaa);
  auto* y = g.filled<uint16_t>(2 * outputs, 0x55);
  g.fill(y + outputs, outputs * sizeof(uint16_t), 0xaa);
  auto* sums = g.zeros<float>(2 * outputs);
  MoeScratch scratch{g.zeros<int32_t>(experts + 1), g.zeros<int32_t>(slots), sums};
  REQUIRE(((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(a)) & 15u) == 0);
  // Compare each rank separately to avoid comparing two different atomic orders.
  // Then bound both full sums by the measured magnitudes of the eight partials.
  std::vector<double> ref(outputs), magnitude(outputs);
  for (int rank = 0; rank <= top; ++rank) {
    g.put(weights, slots, [rank](size_t i) {
      const int j = i % top;
      return rank == top || j == rank ? (1 + j) / 16.0f : 0.0f;
    });
    // The 1024-token control stays below the threshold even with split flags enabled.
    for (int count : {1024, tokens}) {
      for (int t = 0; t < tokens; t += count) {
        const int dst = (count == tokens ? tokens : 0) + t;
        scratch.down_accum = sums + dst * width;
        REQUIRE_OK(moe_gate_up_silu(g.s(), x + t * width, width, gate, ids + t * top,
                                    act + dst * top * hidden, count, top, &scratch));
        REQUIRE_OK(moe_down_combine(g.s(), a + t * top * hidden, down, ids + t * top, weights + t * top,
                                    nullptr, 0, nullptr, 0, y + dst * width, width, count, top, &scratch));
      }
    }
    g.sync();
    if (rank < top) {
      REQUIRE(g.equal(sums, sums + outputs, outputs * sizeof(float)));
      REQUIRE(g.equal(y, y + outputs, outputs * sizeof(uint16_t)));
      const auto* v = reinterpret_cast<const float*>(g.peek(sums, outputs * sizeof(float)));
      for (int i = 0; i < outputs; ++i) {
        ref[i] += v[i];
        magnitude[i] += std::abs(v[i]);
      }
    }
  }
  g.save_value(g.equal(act, act + acts, acts * sizeof(uint16_t)));
  for (int base : {0, outputs}) {
    double err2 = 0, norm2 = 0;
    bool ok = true;
    // Keep the two simultaneous reads within the existing 32 MiB staging buffer.
    constexpr int chunk = 2048 * width;
    static_assert(outputs % chunk == 0);
    for (int off = 0; off < outputs; off += chunk) {
      const auto* v = reinterpret_cast<const float*>(g.peek(sums + base + off, chunk * sizeof(float)));
      const auto* bits = reinterpret_cast<const uint16_t*>(
          g.peek(y + base + off, chunk * sizeof(uint16_t), chunk * sizeof(float)));
      for (int i = 0; i < chunk; ++i) {
        const double delta = v[i] - ref[off + i];
        err2 += delta * delta;
        norm2 += ref[off + i] * ref[off + i];
        if (std::abs(delta) > 2e-6 * magnitude[off + i] ||
            bits[i] != kernels::dense::float_to_bf16_bits(v[i]))
          ok = false;
      }
    }
    g.save_value(ok && norm2 > 0 && err2 <= 4e-12 * norm2);
  }
#elif !TS_BLOCKS_RECORD && !TS_BLOCKS_EMU
  CHECK_EQ(g.load_as<int32_t>(1)[0], 1);
  CHECK_EQ(g.load_as<int32_t>(1)[0], 1);
  CHECK_EQ(g.load_as<int32_t>(1)[0], 1);
#endif
}

TEST(moe_nvfp4_gfx1151_prefill_exact) {
  check_strix_prefill<2048>("moe_nvfp4_gfx1151_prefill_exact");
}

TEST(moe_nvfp4_gfx1151_prefill4096_exact) {
  check_strix_prefill<4096>("moe_nvfp4_gfx1151_prefill4096_exact");
}
