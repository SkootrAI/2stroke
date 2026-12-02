// GPU tests of the MoE kernels (kernels/moe/moe.h) against the CPU references (moe_format.h), on each
// visible device. Run under flock /tmp/2stroke-gpu<N>.lock (ctest does).
//
// Tolerances. The kernels compute the RefMode::kKernel math (exact E2M1 * blk * gs weights, FP16
// inputs) with FP32 sums in another order, so a pre-rounding value differs from the double reference
// by about sqrt(K) 2^-24 S (S = sum |w x|), and the bf16 output by at most one bf16 ulp near a rounding
// boundary. We allow 1 bf16 ulp + 2e-5 S. A wrong nibble, scale or row gives errors of order S / 50.
// The weighted sum, conv and residual use the same f32 operations as the host, so they are bit-exact
// given the kernel's own o / y values. One-hot inputs make the expert outputs equal to single weights:
// those are checked bit for bit against the reference bf16 weights (RefMode::kExact).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "backend/backend.h"
#include "core/env.h"
#include "core/test.h"
#include "kernels/dense/dense_format.h"
#include "kernels/moe/moe.h"
#include "kernels/moe/moe_format.h"
#include "ref/io.h"
#include "ref/model.h"

using namespace ts;
using namespace ts::backend;
using namespace ts::kernels::moe;
using ts::kernels::dense::bf16_bits_to_float;
using ts::kernels::dense::float_to_bf16_bits;
using ts::kernels::dense::float_to_half_bits;
using ts::kernels::dense::half_bits_to_float;
using ts::kernels::dense::Rng;
using ts::model::ExpertFormat;

namespace {

constexpr int H = ts::model::kHidden, I = ts::model::kInter, R13 = ts::model::kW13Rows, K8 = ts::model::kTopK;
constexpr float kActScale = 256.0f;  // the decode act copy is fp16(act * 256) (moe.h)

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
    std::printf("    device %d: %s\n", i, (*dev)->info().arch.c_str());
    fn(**dev, **stream);
  }
}

Buffer alloc(Device& d, size_t bytes) {
  auto buf = d.alloc(std::max<size_t>(bytes, 256));
  if (!buf.is_ok()) throw std::runtime_error(buf.status().to_string());
  return std::move(*buf);
}

Buffer upload(Device& d, const void* src, size_t bytes) {
  Buffer b = alloc(d, bytes);
  if (bytes) {
    Status st = d.copy_to_device(b, 0, src, bytes);
    if (!st.is_ok()) throw std::runtime_error(st.to_string());
  }
  return b;
}

template <typename T>
Buffer upload_vec(Device& d, const std::vector<T>& v) {
  return upload(d, v.data(), v.size() * sizeof(T));
}

template <typename T>
std::vector<T> download(Device& d, const Buffer& b, size_t count) {
  std::vector<T> v(count);
  Status st = d.copy_to_host(v.data(), b, 0, count * sizeof(T));
  if (!st.is_ok()) throw std::runtime_error(st.to_string());
  return v;
}

// ---- host experts --------------------------------------------------------------------------------------------
struct HostLayer {
  ExpertFormat f = ExpertFormat::kNvfp4;
  int experts = 0;
  std::vector<uint8_t> c13, s13, c2, s2;  // T16 planes, experts back to back
  std::vector<float> gs13, gs2;
  HostExpertMatrix m13(int e) const {
    const ts::model::ExpertMatrix d{f, R13, H, nullptr, nullptr, nullptr};
    return HostExpertMatrix{f, R13, H, c13.data() + e * d.code_plane(), s13.data() + e * d.scale_plane(), gs13[e]};
  }
  HostExpertMatrix m2(int e) const {
    const ts::model::ExpertMatrix d{f, H, I, nullptr, nullptr, nullptr};
    return HostExpertMatrix{f, H, I, c2.data() + e * d.code_plane(), s2.data() + e * d.scale_plane(), gs2[e]};
  }
};

// scale_mode: 0 = realistic block scales; 1 = every scale byte value cycled (bit-level tests).
void random_matrix(ExpertFormat f, int rows, int cols, Rng& rng, int scale_mode, std::vector<uint8_t>& c16,
                   std::vector<uint8_t>& s16) {
  const int rcb = ts::model::expert_row_code_bytes(f, cols), rsb = ts::model::expert_row_scale_bytes(f, cols);
  std::vector<uint8_t> codes(static_cast<size_t>(rows) * rcb), scales(static_cast<size_t>(rows) * rsb);
  for (auto& b : codes) {
    b = static_cast<uint8_t>(rng.next_u64());
    if (f == ExpertFormat::kMxfp8 && (b & 0x7f) == 0x7f) b = static_cast<uint8_t>(b - 1);
  }
  size_t i = 0;
  for (auto& b : scales) {
    if (f == ExpertFormat::kNvfp4) {
      b = scale_mode ? static_cast<uint8_t>(i % 127) : static_cast<uint8_t>(((4 + rng.next_u64() % 7) << 3) | (rng.next_u64() & 7));
    } else {
      b = scale_mode ? static_cast<uint8_t>(100 + i % 40) : static_cast<uint8_t>(119 + rng.next_u64() % 7);
    }
    ++i;
  }
  const size_t c0 = c16.size(), s0 = s16.size();
  c16.resize(c0 + codes.size());
  s16.resize(s0 + scales.size());
  Status st = pack_t16(f, rows, cols, RowMajorExpert{codes.data(), scales.data()}, c16.data() + c0, s16.data() + s0);
  if (!st.is_ok()) throw std::runtime_error(st.to_string());
}

HostLayer random_layer(ExpertFormat f, int experts, uint64_t seed, int scale_mode = 0) {
  HostLayer L;
  L.f = f;
  L.experts = experts;
  Rng rng(seed);
  for (int e = 0; e < experts; ++e) {
    random_matrix(f, R13, H, rng, scale_mode, L.c13, L.s13);
    random_matrix(f, H, I, rng, scale_mode, L.c2, L.s2);
    L.gs13.push_back(static_cast<float>((0.5 + 0.5 * rng.uniform()) / 1024));
    L.gs2.push_back(static_cast<float>((0.5 + 0.5 * rng.uniform()) / 1024));
  }
  return L;
}

struct DevLayer {
  Buffer c13, s13, c2, s2, g13, g2;
  ts::model::ExpertWeights w;
};

DevLayer upload_layer(Device& d, const HostLayer& L) {
  DevLayer D;
  D.c13 = upload_vec(d, L.c13);
  D.s13 = upload_vec(d, L.s13);
  D.c2 = upload_vec(d, L.c2);
  D.s2 = upload_vec(d, L.s2);
  D.g13 = upload_vec(d, L.gs13);
  D.g2 = upload_vec(d, L.gs2);
  const bool nv = L.f == ExpertFormat::kNvfp4;
  D.w.w13 = ts::model::ExpertMatrix{L.f, R13, H, D.c13.as<uint8_t>(), D.s13.as<uint8_t>(), nv ? D.g13.as<float>() : nullptr};
  D.w.w2 = ts::model::ExpertMatrix{L.f, H, I, D.c2.as<uint8_t>(), D.s2.as<uint8_t>(), nv ? D.g2.as<float>() : nullptr};
  return D;
}

struct DevDispatch {
  Buffer topk, weight, count, offset, sorted, ntiles, texp, tbeg, tlen, ticket;
  ts::model::MoeDispatch d;
};

// Empty (zeroed) dispatch arrays sized for `tokens`.
DevDispatch alloc_dispatch(Device& dev, int tokens, int tile_tokens) {
  DevDispatch D;
  const int max_tiles = ts::model::moe_max_tiles(tokens, tile_tokens);
  auto z = [&](Buffer& b, size_t bytes) {
    std::vector<uint8_t> zero(std::max<size_t>(bytes, 4), 0);
    b = upload(dev, zero.data(), zero.size());
  };
  z(D.topk, tokens * K8 * 4);
  z(D.weight, tokens * K8 * 4);
  z(D.count, 128 * 4);
  z(D.offset, 129 * 4);
  z(D.sorted, tokens * K8 * 4);
  z(D.ntiles, 4);
  z(D.texp, max_tiles * 4);
  z(D.tbeg, max_tiles * 4);
  z(D.tlen, max_tiles * 4);
  z(D.ticket, 4);
  D.d.topk_expert = D.topk.as<int32_t>();
  D.d.topk_weight = D.weight.as<float>();
  D.d.expert_count = D.count.as<int32_t>();
  D.d.expert_offset = D.offset.as<int32_t>();
  D.d.sorted_pair = D.sorted.as<int32_t>();
  D.d.num_tiles = D.ntiles.as<int32_t>();
  D.d.tile_expert = D.texp.as<int32_t>();
  D.d.tile_begin = D.tbeg.as<int32_t>();
  D.d.tile_len = D.tlen.as<int32_t>();
  D.d.ticket = D.ticket.as<int32_t>();
  D.d.tile_tokens = tile_tokens;
  D.d.max_tiles = max_tiles;
  return D;
}

DevDispatch upload_dispatch(Device& dev, const HostDispatch& h, int tokens, int tile_tokens) {
  DevDispatch D = alloc_dispatch(dev, tokens, tile_tokens);
  auto put = [&](Buffer& b, const void* src, size_t bytes) {
    if (bytes) REQUIRE_OK(dev.copy_to_device(b, 0, src, bytes));
  };
  put(D.topk, h.topk_expert.data(), h.topk_expert.size() * 4);
  put(D.weight, h.topk_weight.data(), h.topk_weight.size() * 4);
  put(D.count, h.expert_count.data(), h.expert_count.size() * 4);
  put(D.offset, h.expert_offset.data(), h.expert_offset.size() * 4);
  put(D.sorted, h.sorted_pair.data(), h.sorted_pair.size() * 4);
  put(D.ntiles, &h.num_tiles, 4);
  put(D.texp, h.tile_expert.data(), h.tile_expert.size() * 4);
  put(D.tbeg, h.tile_begin.data(), h.tile_begin.size() * 4);
  put(D.tlen, h.tile_len.data(), h.tile_len.size() * 4);
  return D;
}

// x rows (bf16-valued floats) -> fp16 pair-order bits.
std::vector<uint16_t> pair_order_f16(ExpertFormat f, const std::vector<float>& x, int rows, int cols) {
  std::vector<uint16_t> out(x.size());
  for (int r = 0; r < rows; ++r)
    for (int k = 0; k < cols; ++k)
      out[static_cast<size_t>(r) * cols + pair_order_pos(f, k)] = float_to_half_bits(x[static_cast<size_t>(r) * cols + k]);
  return out;
}
std::vector<float> from_pair_order_f16(ExpertFormat f, const std::vector<uint16_t>& v, int rows, int cols) {
  std::vector<float> out(v.size());
  for (int r = 0; r < rows; ++r)
    for (int k = 0; k < cols; ++k)
      out[static_cast<size_t>(r) * cols + k] = half_bits_to_float(v[static_cast<size_t>(r) * cols + pair_order_pos(f, k)]);
  return out;
}
std::vector<float> bf16_to_f32(const std::vector<uint16_t>& v) {
  std::vector<float> out(v.size());
  for (size_t i = 0; i < v.size(); ++i) out[i] = bf16_bits_to_float(v[i]);
  return out;
}

std::vector<float> random_bf16(size_t n, uint64_t seed, double scale) {
  Rng rng(seed);
  std::vector<float> v(n);
  for (auto& x : v) x = bf16_round(static_cast<float>(scale * rng.normal()));
  return v;
}

// Random selections: 8 distinct ascending experts in [0, experts) per token.
std::vector<int32_t> random_topk(int tokens, int experts, uint64_t seed) {
  Rng rng(seed);
  std::vector<int32_t> topk;
  for (int t = 0; t < tokens; ++t) {
    std::vector<int> pick;
    while (pick.size() < 8) {
      const int e = static_cast<int>(rng.next_u64() % experts);
      if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
    }
    std::sort(pick.begin(), pick.end());
    topk.insert(topk.end(), pick.begin(), pick.end());
  }
  return topk;
}

struct Stats {
  size_t n = 0, exact = 0, bad = 0;
  double max_ulps = 0.0;
  void add(double got, double want, double abs_sum) {
    ++n;
    const double d = std::fabs(got - want);
    if (d == 0.0) ++exact;
    const double u = bf16_ulp(want);
    max_ulps = std::max(max_ulps, d / u);
    if (!(d <= 1.01 * u + 2e-5 * abs_sum)) ++bad;
  }
  void print(const char* what) const {
    std::printf("    %-28s %8zu values, %6.2f%% bit-equal, max %.2f bf16 ulp, %zu outside tolerance\n", what, n,
                100.0 * exact / std::max<size_t>(n, 1), max_ulps, bad);
  }
};

// Runs gate_up_decode + down_combine_decode (no conv) on the given tokens; returns gate/up, act, o and y.
struct DecodeOut {
  std::vector<float> gate_up;  // [pairs sorted][2304]
  std::vector<float> act;      // [pairs sorted][1152]
  std::vector<float> o;        // [t*8+j][2304]
  std::vector<float> y;        // [t][2304]
};

DecodeOut run_decode(Device& d, Stream& s, const DevLayer& L, ExpertFormat f, const HostDispatch& hd, int tokens,
                     int tile_tokens, const std::vector<float>& x) {
  DevDispatch D = upload_dispatch(d, hd, tokens, tile_tokens);
  Buffer xh = upload_vec(d, pair_order_f16(f, x, tokens, H));
  Buffer act = alloc(d, static_cast<size_t>(tokens) * K8 * I * 2);
  Buffer gu = alloc(d, static_cast<size_t>(tokens) * K8 * R13 * 2);
  Buffer eo = alloc(d, static_cast<size_t>(tokens) * K8 * H * 2);
  Buffer y = alloc(d, static_cast<size_t>(tokens) * H * 2);
  ExpertsDecodeArgs a;
  a.w = L.w;
  a.dispatch = D.d;
  a.tokens = tokens;
  a.xh = xh.as<uint16_t>();
  a.act = act.as<uint16_t>();
  a.debug_gate_up = gu.as<uint16_t>();
  REQUIRE_OK(gate_up_decode(s, a));
  DownCombineArgs b;
  b.w = L.w;
  b.dispatch = D.d;
  b.tokens = tokens;
  b.act = act.as<uint16_t>();
  b.y = y.as<uint16_t>();
  b.expert_out = eo.as<uint16_t>();
  REQUIRE_OK(down_combine_decode(s, b));
  REQUIRE_OK(s.synchronize());
  DecodeOut out;
  out.gate_up = bf16_to_f32(download<uint16_t>(d, gu, static_cast<size_t>(tokens) * K8 * R13));
  out.act = from_pair_order_f16(f, download<uint16_t>(d, act, static_cast<size_t>(tokens) * K8 * I), tokens * K8, I);
  for (float& v : out.act) v /= kActScale;
  out.o = bf16_to_f32(download<uint16_t>(d, eo, static_cast<size_t>(tokens) * K8 * H));
  out.y = bf16_to_f32(download<uint16_t>(d, y, static_cast<size_t>(tokens) * H));
  return out;
}

// Inverse of sorted_pair.
std::vector<int> sorted_index(const HostDispatch& hd, int tokens) {
  std::vector<int> inv(static_cast<size_t>(tokens) * K8, -1);
  for (int s = 0; s < hd.expert_offset[128]; ++s) inv[hd.sorted_pair[s]] = s;
  return inv;
}

// Checks one decode run against the kKernel reference; returns false if anything is out of tolerance.
void check_decode(const HostLayer& L, const HostDispatch& hd, int tokens, const std::vector<float>& x, const DecodeOut& g,
                  const char* label) {
  const std::vector<int> inv = sorted_index(hd, tokens);
  Stats sgu, sact, so, sy;
  size_t swiglu_bad = 0;
  std::vector<float> gu(R13), act(I), o(H);
  std::vector<double> agu(R13), ao(H);
  for (int t = 0; t < tokens; ++t) {
    const float* orow[8];
    for (int j = 0; j < K8; ++j) {
      const int e = hd.topk_expert[t * K8 + j];
      const int si = inv[t * K8 + j];
      const HostExpertMatrix m13 = L.m13(e), m2 = L.m2(e);
      // gate/up and act from the GPU's x; o from the GPU's own act (isolates each kernel).
      ref_expert(m13, m2, &x[static_cast<size_t>(t) * H], RefMode::kKernel, gu.data(), act.data(), o.data(), agu.data(), ao.data(),
                 &g.act[static_cast<size_t>(si) * I]);
      for (int n = 0; n < R13; ++n) sgu.add(g.gate_up[static_cast<size_t>(si) * R13 + n], gu[n], agu[n]);
      for (int i = 0; i < I; ++i) {
        sact.add(g.act[static_cast<size_t>(si) * I + i], act[i], 0.0);
        // The SwiGLU itself on the GPU's gate/up: within 1 bf16 ulp (device tanh / exp).
        const float want = ref_swiglu(g.gate_up[static_cast<size_t>(si) * R13 + 2 * i], g.gate_up[static_cast<size_t>(si) * R13 + 2 * i + 1]);
        if (std::fabs(g.act[static_cast<size_t>(si) * I + i] - f16_round(want * kActScale) / kActScale) > 1.01 * bf16_ulp(want)) ++swiglu_bad;
      }
      for (int n = 0; n < H; ++n) so.add(g.o[static_cast<size_t>(t * K8 + j) * H + n], o[n], ao[n]);
      orow[j] = &g.o[static_cast<size_t>(t * K8 + j) * H];
    }
    std::vector<float> y(H);
    ref_weighted_sum(orow, &hd.topk_weight[t * K8], K8, H, y.data());
      for (int n = 0; n < H; ++n) sy.add(g.y[static_cast<size_t>(t) * H + n], y[n], 0.0);
  }
  std::printf("    [%s]\n", label);
  sgu.print("gate/up vs kernel-math ref");
  sact.print("act (info: fp16 copy)");
  so.print("o vs ref on GPU act");
  sy.print("y vs f32 sum of GPU o");
  CHECK_EQ(sgu.bad, 0u);
  CHECK_EQ(so.bad, 0u);
  CHECK_EQ(swiglu_bad, 0u);
  CHECK_EQ(sy.exact, sy.n);  // same f32 operations in the same order
}

}  // namespace

// One-hot inputs: every expert output is one weight, which must equal the reference bf16 weight exactly.
// Covers all 16 E2M1 codes / all E4M3 bytes, every scale byte position and chunk / word / band edges.
TEST(moe_decode_one_hot_exact) {
  for (ExpertFormat f : {ExpertFormat::kNvfp4, ExpertFormat::kMxfp8}) {
    const HostLayer L = random_layer(f, 8, 100 + static_cast<int>(f), /*scale_mode=*/1);
    for_each_device([&](Device& d, Stream& s) {
      const DevLayer D = upload_layer(d, L);
      // One token per probed column k; each token takes all 8 experts.
      const std::vector<int> ks13 = {0, 1, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128, 1151, 1152, 2303};
      const int tokens = static_cast<int>(ks13.size());
      std::vector<int32_t> topk;
      for (int t = 0; t < tokens; ++t)
        for (int j = 0; j < K8; ++j) topk.push_back(j);
      std::vector<float> wts(topk.size(), 1.0f);
      const HostDispatch hd = ref_dispatch(topk.data(), wts.data(), tokens, 16);
      std::vector<float> x(static_cast<size_t>(tokens) * H, 0.0f);
      for (int t = 0; t < tokens; ++t) x[static_cast<size_t>(t) * H + ks13[t]] = 1.0f;
      const DecodeOut g = run_decode(d, s, D, f, hd, tokens, 16, x);
      const std::vector<int> inv = sorted_index(hd, tokens);
      size_t bad13 = 0, n13 = 0;
      for (int t = 0; t < tokens; ++t)
        for (int j = 0; j < K8; ++j) {
          const HostExpertMatrix m = L.m13(j);
          for (int n = 0; n < R13; ++n, ++n13) {
            const float want = static_cast<float>(ref_weight(m, n, ks13[t], RefMode::kExact));
            if (g.gate_up[static_cast<size_t>(inv[t * K8 + j]) * R13 + n] != want) ++bad13;
          }
        }
      std::printf("    W13 one-hot: %zu of %zu gate/up values differ from the spec bf16 weight\n", bad13, n13);
      CHECK_EQ(bad13, 0u);
      // W2: put a one-hot act straight into the down kernel.
      const std::vector<int> ks2 = {0, 1, 7, 8, 31, 32, 63, 64, 575, 576, 1151};
      const int t2 = static_cast<int>(ks2.size());
      std::vector<int32_t> topk2;
      for (int t = 0; t < t2; ++t)
        for (int j = 0; j < K8; ++j) topk2.push_back(j);
      std::vector<float> w2(topk2.size(), 1.0f);
      const HostDispatch hd2 = ref_dispatch(topk2.data(), w2.data(), t2, 16);
      const std::vector<int> inv2 = sorted_index(hd2, t2);
      std::vector<float> a(static_cast<size_t>(t2) * K8 * I, 0.0f);
      for (int t = 0; t < t2; ++t)
        for (int j = 0; j < K8; ++j) a[static_cast<size_t>(inv2[t * K8 + j]) * I + ks2[t]] = kActScale;  // act 1.0
      DevDispatch DD = upload_dispatch(d, hd2, t2, 16);
      Buffer act = upload_vec(d, pair_order_f16(f, a, t2 * K8, I));
      Buffer eo = alloc(d, static_cast<size_t>(t2) * K8 * H * 2);
      DownCombineArgs b;
      b.w = D.w;
      b.dispatch = DD.d;
      b.tokens = t2;
      b.act = act.as<uint16_t>();
      b.expert_out = eo.as<uint16_t>();
      REQUIRE_OK(down_combine_decode(s, b));
      REQUIRE_OK(s.synchronize());
      const std::vector<float> o = bf16_to_f32(download<uint16_t>(d, eo, static_cast<size_t>(t2) * K8 * H));
      size_t bad2 = 0;
      for (int t = 0; t < t2; ++t)
        for (int j = 0; j < K8; ++j) {
          const HostExpertMatrix m = L.m2(j);
          for (int n = 0; n < H; ++n)
            if (o[static_cast<size_t>(t * K8 + j) * H + n] != static_cast<float>(ref_weight(m, n, ks2[t], RefMode::kExact))) ++bad2;
        }
      std::printf("    W2 one-hot: %zu of %zu outputs differ from the spec bf16 weight\n", bad2, static_cast<size_t>(t2) * K8 * H);
      CHECK_EQ(bad2, 0u);
    });
  }
}

// Random data, a batch with shared experts and tiles split below the expert's token count.
TEST(moe_decode_random) {
  for (ExpertFormat f : {ExpertFormat::kNvfp4, ExpertFormat::kMxfp8}) {
    const HostLayer L = random_layer(f, 12, 200 + static_cast<int>(f));
    for_each_device([&](Device& d, Stream& s) {
      const DevLayer D = upload_layer(d, L);
      for (int tokens : {1, 5}) {
        for (int tile : {16, 2}) {
          if (tokens == 1 && tile == 2) continue;
          const std::vector<int32_t> topk = random_topk(tokens, 12, 300 + tokens);
          std::vector<float> wts(topk.size());
          Rng rng(7);
          for (auto& w : wts) w = static_cast<float>(0.2 + 1.6 * rng.uniform());
          const HostDispatch hd = ref_dispatch(topk.data(), wts.data(), tokens, tile);
          const std::vector<float> x = random_bf16(static_cast<size_t>(tokens) * H, 400 + tokens, 1.0);
          const DecodeOut g = run_decode(d, s, D, f, hd, tokens, tile, x);
          char label[96];
          std::snprintf(label, sizeof label, "%s, %d tokens, tile %d", f == ExpertFormat::kNvfp4 ? "nvfp4" : "mxfp8", tokens, tile);
          check_decode(L, hd, tokens, x, g, label);
        }
      }
    });
  }
}

// The mlp_sconv + residual epilogue with conv history and positions, inactive and unrouted rows.
TEST(moe_decode_conv_residual) {
  const ExpertFormat f = ExpertFormat::kNvfp4;
  const HostLayer L = random_layer(f, 8, 77);
  for_each_device([&](Device& d, Stream& s) {
    const DevLayer D = upload_layer(d, L);
    const int tokens = 4, max_seqs = 3, slot = 37;
    // Token rows 0..3 = batch rows 0..3: rows 0, 1, 3 live (seqs 2, 0, 1), row 2 inactive (not routed).
    std::vector<int32_t> tok_row = {0, 1, -1, 3}, row_seq = {2, 0, -1, 1}, tok_pos = {0, 2, 0, 9};
    std::vector<int32_t> topk = random_topk(tokens, 8, 5);
    for (int j = 0; j < K8; ++j) topk[2 * K8 + j] = -1;
    std::vector<float> wts(topk.size(), 0.5f);
    const HostDispatch hd = ref_dispatch(topk.data(), wts.data(), tokens, 16);
    DevDispatch DD = upload_dispatch(d, hd, tokens, 16);
    const std::vector<float> x = random_bf16(static_cast<size_t>(tokens) * H, 9, 1.0);
    std::vector<float> a = random_bf16(static_cast<size_t>(tokens) * K8 * I, 10, kActScale);
    Buffer act = upload_vec(d, pair_order_f16(f, a, tokens * K8, I));
    // Conv frames: random bf16; sequence 2 at position 0 keeps zeros (a fresh sequence).
    const size_t conv_elems = static_cast<size_t>(max_seqs) * ts::model::kSlots * ts::model::kConvFrames * ts::model::kConvWidth;
    std::vector<uint16_t> conv(conv_elems);
    Rng rng(11);
    for (auto& c : conv) c = float_to_bf16_bits(static_cast<float>(rng.normal()));
    for (int fr = 0; fr < 4; ++fr)
      for (int c = 0; c < ts::model::kConvWidth; ++c) conv[ts::model::conv_index(2, slot, fr, c)] = 0;
    std::vector<float> taps(static_cast<size_t>(H) * 4), h(static_cast<size_t>(tokens) * H);
    for (auto& v : taps) v = bf16_round(static_cast<float>(0.5 * rng.normal()));
    for (auto& v : h) v = static_cast<float>(3.0 * rng.normal());
    std::vector<uint16_t> xout0(static_cast<size_t>(tokens) * H, 0x7fc0);
    Buffer dconv = upload_vec(d, conv), dtaps = upload_vec(d, taps), dh = upload_vec(d, h), dxo = upload_vec(d, xout0);
    Buffer dtr = upload_vec(d, tok_row), drs = upload_vec(d, row_seq), dtp = upload_vec(d, tok_pos);
    Buffer y = alloc(d, static_cast<size_t>(tokens) * H * 2);
    DownCombineArgs b;
    b.w = D.w;
    b.dispatch = DD.d;
    b.tokens = tokens;
    b.act = act.as<uint16_t>();
    b.y = y.as<uint16_t>();
    b.conv = ts::model::ConvStateView{dconv.as<uint16_t>(), max_seqs};
    b.slot = slot;
    b.taps = dtaps.as<float>();
    b.tok_row = dtr.as<int32_t>();
    b.row_seq = drs.as<int32_t>();
    b.tok_pos = dtp.as<int32_t>();
    b.h = dh.as<float>();
    b.x_out = dxo.as<uint16_t>();
    REQUIRE_OK(down_combine_decode(s, b));
    REQUIRE_OK(s.synchronize());
    const std::vector<float> gy = bf16_to_f32(download<uint16_t>(d, y, static_cast<size_t>(tokens) * H));
    const std::vector<uint16_t> gx = download<uint16_t>(d, dxo, static_cast<size_t>(tokens) * H);
    const std::vector<uint16_t> gconv = download<uint16_t>(d, dconv, conv_elems);
    size_t bad = 0, frames_bad = 0, untouched_bad = 0;
    for (int t = 0; t < tokens; ++t) {
      for (int n = 0; n < H; ++n) {
        const size_t at = static_cast<size_t>(t) * H + n;
        if (tok_row[t] < 0) {
          untouched_bad += gx[at] != 0x7fc0;
          continue;
        }
        const int seq = row_seq[tok_row[t]], p = tok_pos[t];
        float hist[3];
        for (int lag = 1; lag <= 3; ++lag)
          hist[lag - 1] = bf16_bits_to_float(conv[ts::model::conv_index(seq, slot, (p - lag) & (ts::model::kConvFrames - 1), ts::model::kConvOffMlp + n)]);
        const float want = ref_conv_residual(gy[at], hist, &taps[static_cast<size_t>(n) * 4], h[at]);
        bad += bf16_bits_to_float(gx[at]) != want;
        frames_bad += gconv[ts::model::conv_index(seq, slot, p & (ts::model::kConvFrames - 1), ts::model::kConvOffMlp + n)] != float_to_bf16_bits(gy[at]);
      }
    }
    // Only frame (p % kConvFrames) of the mlp channels of the live sequences changed.
    size_t other_changed = 0;
    for (size_t i = 0; i < conv_elems; ++i) {
      if (gconv[i] == conv[i]) continue;
      bool expected = false;
      for (int t = 0; t < tokens; ++t) {
        if (tok_row[t] < 0) continue;
        const int seq = row_seq[tok_row[t]];
        const size_t base = ts::model::conv_index(seq, slot, tok_pos[t] & (ts::model::kConvFrames - 1), ts::model::kConvOffMlp);
        if (i >= base && i < base + H) expected = true;
      }
      other_changed += !expected;
    }
    CHECK_EQ(bad, 0u);
    CHECK_EQ(frames_bad, 0u);
    CHECK_EQ(untouched_bad, 0u);
    CHECK_EQ(other_changed, 0u);
  });
}

// Launcher argument checks.
TEST(moe_decode_rejects_bad_args) {
  for_each_device([&](Device&, Stream& s) {
    ExpertsDecodeArgs a;
    CHECK(gate_up_decode(s, a).code() == StatusCode::kInvalidArgument);
    DownCombineArgs b;
    CHECK(down_combine_decode(s, b).code() == StatusCode::kInvalidArgument);
  });
}

// ---- router -----------------------------------------------------------------------------------------------------
namespace {

// Depth read + mlp_norm of one token in double, rounded to bf16.
std::vector<float> ref_depth_norm(const std::vector<const float*>& src, const float* q, const float* w) {
  const size_t n = src.size();
  std::vector<double> r(n), lg(n);
  for (size_t j = 0; j < n; ++j) {
    double ss = 0, dq = 0;
    for (int c = 0; c < H; ++c) {
      ss += static_cast<double>(src[j][c]) * src[j][c];
      dq += static_cast<double>(q[c]) * src[j][c];
    }
    r[j] = 1.0 / std::sqrt(ss / H + 1e-6);
    lg[j] = dq * r[j] / 48.0;
  }
  double m = lg[0], den = 0;
  for (double v : lg) m = std::max(m, v);
  for (double& v : lg) den += (v = std::exp(v - m));
  std::vector<double> out(H, 0.0);
  for (size_t j = 0; j < n; ++j)
    for (int c = 0; c < H; ++c) out[c] += lg[j] / den * src[j][c] * r[j];
  double ss = 0;
  for (double v : out) ss += v * v;
  const double rr = 1.0 / std::sqrt(ss / H + 1e-6);
  std::vector<float> x(H);
  for (int c = 0; c < H; ++c) x[c] = bf16_round(static_cast<float>(w[c] * (out[c] * rr)));
  return x;
}

struct RouteSetup {
  std::vector<uint16_t> router;
  std::vector<float> bias;
};

RouteSetup random_router(uint64_t seed) {
  RouteSetup r;
  Rng rng(seed);
  r.router.resize(static_cast<size_t>(128) * H);
  for (auto& v : r.router) v = float_to_bf16_bits(static_cast<float>(0.03 * rng.normal()));
  r.bias.resize(128);
  for (auto& v : r.bias) v = static_cast<float>(0.02 * rng.normal());
  return r;
}

}  // namespace

// Router on random inputs: selections, weights, logits and the whole dispatch, for the split (<= 64
// tokens) and the unsplit path, with unrouted rows (tok_row -1) and a live-token bound.
TEST(moe_route_random) {
  const RouteSetup R = random_router(31);
  for_each_device([&](Device& d, Stream& s) {
    Buffer router = upload_vec(d, R.router), bias = upload_vec(d, R.bias);
    for (int tokens : {1, 5, 16, 64, 100, 700}) {
      for (int tile : {16, 64}) {
        const std::vector<float> x = random_bf16(static_cast<size_t>(tokens) * H, 50 + tokens, 1.0);
        std::vector<uint16_t> xb(x.size());
        for (size_t i = 0; i < x.size(); ++i) xb[i] = float_to_bf16_bits(x[i]);
        std::vector<int32_t> tok_row(tokens);
        for (int t = 0; t < tokens; ++t) tok_row[t] = (t % 7 == 3) ? -1 : t;
        const int live = tokens > 4 ? tokens - 2 : tokens;
        Buffer dx = upload_vec(d, xb), dtr = upload_vec(d, tok_row), dlive = upload(d, &live, 4);
        Buffer lg = alloc(d, static_cast<size_t>(tokens) * 128 * 4), xh = alloc(d, static_cast<size_t>(tokens) * H * 2);
        DevDispatch D = alloc_dispatch(d, tokens, tile);
        RouteArgs a;
        a.tokens = tokens;
        a.live_tokens = dlive.as<int32_t>();
        a.tok_row = dtr.as<int32_t>();
        a.x = dx.as<uint16_t>();
        a.router = router.as<uint16_t>();
        a.bias = bias.as<float>();
        a.format = ExpertFormat::kMxfp8;
        a.xh = xh.as<uint16_t>();
        a.logits = lg.as<float>();
        a.dispatch = D.d;
        REQUIRE_OK(route(s, a));
        REQUIRE_OK(route(s, a));  // twice: the ticket must have returned to zero
        REQUIRE_OK(s.synchronize());
        const auto topk = download<int32_t>(d, D.topk, static_cast<size_t>(tokens) * 8);
        const auto wts = download<float>(d, D.weight, static_cast<size_t>(tokens) * 8);
        const auto ticket = download<int32_t>(d, D.ticket, 1);
        CHECK_EQ(ticket[0], 0);
        int mism = 0, close = 0;
        double max_w = 0;
        for (int t = 0; t < tokens; ++t) {
          const bool lv = t < live && tok_row[t] >= 0;
          if (!lv) {
            for (int j = 0; j < 8; ++j) CHECK_EQ(topk[t * 8 + j], -1);
            continue;
          }
          const RouteResult rr = ref_route(&x[static_cast<size_t>(t) * H], R.router.data(), R.bias.data());
          bool same = true;
          for (int j = 0; j < 8; ++j) same = same && topk[t * 8 + j] == rr.expert[j];
          if (!same) {
            if (rr.gap < 1e-5) ++close;
            else ++mism;
            continue;
          }
          for (int j = 0; j < 8; ++j) max_w = std::max(max_w, static_cast<double>(std::fabs(wts[t * 8 + j] - rr.weight[j]) / rr.weight[j]));
        }
        CHECK_EQ(mism, 0);
        CHECK_LT(max_w, 1e-5);
        // Dispatch = the reference dispatch of the GPU's own selections.
        const HostDispatch hd = ref_dispatch(topk.data(), wts.data(), tokens, tile);
        CHECK(download<int32_t>(d, D.count, 128) == hd.expert_count);
        CHECK(download<int32_t>(d, D.offset, 129) == hd.expert_offset);
        const auto sorted = download<int32_t>(d, D.sorted, static_cast<size_t>(tokens) * 8);
        CHECK(std::equal(sorted.begin(), sorted.begin() + hd.expert_offset[128], hd.sorted_pair.begin()));
        const int nt = download<int32_t>(d, D.ntiles, 1)[0];
        CHECK_EQ(nt, hd.num_tiles);
        const auto te = download<int32_t>(d, D.texp, nt), tb = download<int32_t>(d, D.tbeg, nt), tl = download<int32_t>(d, D.tlen, nt);
        CHECK(te == hd.tile_expert);
        CHECK(tb == hd.tile_begin);
        CHECK(tl == hd.tile_len);
        // xh: the pair-order fp16 copy of x for routed rows.
        const auto gxh = download<uint16_t>(d, xh, static_cast<size_t>(tokens) * H);
        int xh_bad = 0;
        for (int t = 0; t < tokens; ++t) {
          if (!(t < live && tok_row[t] >= 0)) continue;
          for (int k = 0; k < H; ++k)
            xh_bad += gxh[static_cast<size_t>(t) * H + pair_order_pos(ExpertFormat::kMxfp8, k)] != float_to_half_bits(x[static_cast<size_t>(t) * H + k]);
        }
        CHECK_EQ(xh_bad, 0);
        if (tile == 16) std::printf("    %4d tokens: selections equal (%d near-ties skipped), weights rel. diff <= %.2g\n", tokens, close, max_w);
      }
    }
  });
}

// Depth-read prologue (non-gated visits): x_out vs a double reference, then the routing of x_out.
TEST(moe_route_depth_read) {
  const RouteSetup R = random_router(41);
  for_each_device([&](Device& d, Stream& s) {
    Buffer router = upload_vec(d, R.router), bias = upload_vec(d, R.bias);
    for (int nblocks : {1, 4}) {
      const int tokens = 9;
      Rng rng(60 + nblocks);
      std::vector<std::vector<float>> blocks(nblocks);
      std::vector<Buffer> dblocks;
      for (int j = 0; j < nblocks; ++j) {
        blocks[j] = random_bf16(static_cast<size_t>(tokens) * H, 70 + j, 1.0 + 2.0 * j);
        std::vector<uint16_t> b(blocks[j].size());
        for (size_t i = 0; i < b.size(); ++i) b[i] = float_to_bf16_bits(blocks[j][i]);
        dblocks.push_back(upload_vec(d, b));
      }
      std::vector<float> h(static_cast<size_t>(tokens) * H), q(H), w(H);
      for (auto& v : h) v = static_cast<float>(0.7 * rng.normal());
      for (auto& v : q) v = static_cast<float>(2.0 * rng.normal());
      for (auto& v : w) v = bf16_round(static_cast<float>(1.0 + 0.3 * rng.normal()));
      Buffer dh = upload_vec(d, h), dq = upload_vec(d, q), dw = upload_vec(d, w);
      Buffer xo = alloc(d, static_cast<size_t>(tokens) * H * 2), lg = alloc(d, static_cast<size_t>(tokens) * 128 * 4);
      DevDispatch D = alloc_dispatch(d, tokens, 16);
      RouteArgs a;
      a.tokens = tokens;
      a.depth.nblocks = nblocks;
      for (int j = 0; j < nblocks; ++j) a.depth.blocks[j] = dblocks[j].as<uint16_t>();
      a.depth.h = dh.as<float>();
      a.depth.query = dq.as<float>();
      a.depth.norm = dw.as<float>();
      a.x_out = xo.as<uint16_t>();
      a.router = router.as<uint16_t>();
      a.bias = bias.as<float>();
      a.logits = lg.as<float>();
      a.dispatch = D.d;
      REQUIRE_OK(route(s, a));
      REQUIRE_OK(s.synchronize());
      const std::vector<float> gx = bf16_to_f32(download<uint16_t>(d, xo, static_cast<size_t>(tokens) * H));
      const auto topk = download<int32_t>(d, D.topk, static_cast<size_t>(tokens) * 8);
      Stats st;
      int mism = 0;
      for (int t = 0; t < tokens; ++t) {
        std::vector<const float*> src;
        for (int j = 0; j < nblocks; ++j) src.push_back(&blocks[j][static_cast<size_t>(t) * H]);
        src.push_back(&h[static_cast<size_t>(t) * H]);
        const std::vector<float> want = ref_depth_norm(src, q.data(), w.data());
        // Values near zero: allow an absolute 2e-6 (the fp32 sums of the prologue) besides 1 bf16 ulp.
        for (int c = 0; c < H; ++c) st.add(gx[static_cast<size_t>(t) * H + c], want[c], 0.1);
        const RouteResult rr = ref_route(&gx[static_cast<size_t>(t) * H], R.router.data(), R.bias.data());
        for (int j = 0; j < 8; ++j) mism += rr.gap >= 1e-5 && topk[t * 8 + j] != rr.expert[j];
      }
      char label[64];
      std::snprintf(label, sizeof label, "depth read x, %d blocks", nblocks);
      st.print(label);
      CHECK_EQ(st.bad, 0u);
      CHECK_EQ(mism, 0);
    }
  });
}

// ---- prefill ----------------------------------------------------------------------------------------------------
// Grouped WMMA GEMMs on a 150-token batch over 12 experts (tiles of 64, several tiles per expert).
// NVFP4 prefill weights are fp16(code * fp16 scale): about 11 bits, so the tolerance there is
// 1 bf16 ulp + 5e-4 S; MXFP8 weights are exact (1 ulp + 2e-5 S).
TEST(moe_prefill_random) {
  for (ExpertFormat f : {ExpertFormat::kNvfp4, ExpertFormat::kMxfp8}) {
    const HostLayer L = random_layer(f, 12, 500 + static_cast<int>(f));
    for_each_device([&](Device& d, Stream& s) {
      const DevLayer D = upload_layer(d, L);
      const int tokens = 150, tile = 64;
      const std::vector<int32_t> topk = random_topk(tokens, 12, 600);
      std::vector<float> wts(topk.size(), 1.0f);
      const HostDispatch hd = ref_dispatch(topk.data(), wts.data(), tokens, tile);
      DevDispatch DD = upload_dispatch(d, hd, tokens, tile);
      const std::vector<float> x = random_bf16(static_cast<size_t>(tokens) * H, 700, 1.0);
      std::vector<uint16_t> xb(x.size());
      for (size_t i = 0; i < x.size(); ++i) xb[i] = float_to_bf16_bits(x[i]);
      Buffer dx = upload_vec(d, xb);
      Buffer act = alloc(d, static_cast<size_t>(tokens) * K8 * I * 2), eo = alloc(d, static_cast<size_t>(tokens) * K8 * H * 2);
      ExpertsPrefillArgs a;
      a.w = D.w;
      a.dispatch = DD.d;
      a.tokens = tokens;
      a.x = dx.as<uint16_t>();
      a.act = act.as<uint16_t>();
      a.expert_out = eo.as<uint16_t>();
      REQUIRE_OK(gate_up_prefill(s, a));
      REQUIRE_OK(down_prefill(s, a));
      REQUIRE_OK(s.synchronize());
      const std::vector<float> gact = bf16_to_f32(download<uint16_t>(d, act, static_cast<size_t>(tokens) * K8 * I));
      const std::vector<float> go = bf16_to_f32(download<uint16_t>(d, eo, static_cast<size_t>(tokens) * K8 * H));
      const std::vector<int> inv = sorted_index(hd, tokens);
      const double tol = f == ExpertFormat::kNvfp4 ? 5e-4 : 2e-5;
      Stats sact, so;
      size_t bad_act = 0, bad_o = 0;
      std::vector<float> gu(R13), ract(I), o(H);
      std::vector<double> agu(R13), ao(H);
      for (int t = 0; t < tokens; t += 7) {  // a sample of tokens (the CPU reference is slow)
        for (int j = 0; j < K8; ++j) {
          const int e = topk[t * K8 + j], si = inv[t * K8 + j];
          ref_expert(L.m13(e), L.m2(e), &x[static_cast<size_t>(t) * H], RefMode::kKernel, gu.data(), ract.data(), o.data(), agu.data(),
                     ao.data(), &gact[static_cast<size_t>(si) * I]);
          for (int i = 0; i < I; ++i) {
            const double got = gact[static_cast<size_t>(si) * I + i], want = ract[i];
            sact.add(got, want, 0.0);
            // act through the SwiGLU: allow the gate/up tolerance times a slope bound of 30.
            const double sg = std::max(agu[2 * i], agu[2 * i + 1]);
            if (std::fabs(got - want) > 2.02 * bf16_ulp(want) + 30 * tol * sg) ++bad_act;
          }
          for (int n = 0; n < H; ++n) {
            const double got = go[static_cast<size_t>(t * K8 + j) * H + n];
            so.add(got, o[n], ao[n]);
            if (std::fabs(got - o[n]) > 1.01 * bf16_ulp(o[n]) + tol * ao[n]) ++bad_o;
          }
        }
      }
      std::printf("    [prefill %s]\n", f == ExpertFormat::kNvfp4 ? "nvfp4" : "mxfp8");
      sact.print("act vs kernel-math ref");
      so.print("o vs ref on GPU act");
      CHECK_EQ(bad_act, 0u);
      CHECK_EQ(bad_o, 0u);
    });
  }
}

// Prefill combine: 3 batch rows (one inactive), chunks of 1, 70 and 130 tokens after some history.
TEST(moe_combine_prefill) {
  for_each_device([&](Device& d, Stream& s) {
    const int rows = 4, max_seqs = 4, slot = 9;
    const std::vector<int32_t> row_seq = {1, -1, 3, 0}, row_npast = {5, 0, 0, 1000}, row_ntok = {70, 0, 1, 130};
    std::vector<int32_t> row_tok0(rows + 1, 0);
    for (int b = 0; b < rows; ++b) row_tok0[b + 1] = row_tok0[b] + row_ntok[b];
    const int tokens = row_tok0[rows];
    Rng rng(91);
    std::vector<uint16_t> eo(static_cast<size_t>(tokens) * K8 * H);
    for (auto& v : eo) v = float_to_bf16_bits(static_cast<float>(rng.normal()));
    std::vector<float> w(static_cast<size_t>(tokens) * K8), h(static_cast<size_t>(tokens) * H), taps(static_cast<size_t>(H) * 4);
    for (auto& v : w) v = static_cast<float>(0.2 + rng.uniform());
    for (auto& v : h) v = static_cast<float>(2 * rng.normal());
    for (auto& v : taps) v = bf16_round(static_cast<float>(0.4 * rng.normal()));
    const size_t conv_elems = static_cast<size_t>(max_seqs) * ts::model::kSlots * ts::model::kConvFrames * ts::model::kConvWidth;
    std::vector<uint16_t> conv(conv_elems);
    for (auto& v : conv) v = float_to_bf16_bits(static_cast<float>(rng.normal()));
    Buffer drs = upload_vec(d, row_seq), drn = upload_vec(d, row_npast), drt = upload_vec(d, row_ntok), dr0 = upload_vec(d, row_tok0);
    Buffer deo = upload_vec(d, eo), dw = upload_vec(d, w), dh = upload_vec(d, h), dt = upload_vec(d, taps), dc = upload_vec(d, conv);
    Buffer dxo = alloc(d, static_cast<size_t>(tokens) * H * 2), dy = alloc(d, static_cast<size_t>(tokens) * H * 2);
    ts::model::StepBatch sb;
    sb.row_seq = drs.as<int32_t>();
    sb.row_npast = drn.as<int32_t>();
    sb.row_ntok = drt.as<int32_t>();
    sb.row_tok0 = dr0.as<int32_t>();
    CombineArgs a;
    a.tokens = tokens;
    a.rows = rows;
    a.batch = &sb;
    a.dispatch.topk_weight = dw.as<float>();
    a.expert_out = deo.as<uint16_t>();
    a.conv = ts::model::ConvStateView{dc.as<uint16_t>(), max_seqs};
    a.slot = slot;
    a.taps = dt.as<float>();
    a.h = dh.as<float>();
    a.x_out = dxo.as<uint16_t>();
    a.y = dy.as<uint16_t>();
    REQUIRE_OK(combine_prefill(s, a));
    REQUIRE_OK(s.synchronize());
    const auto gx = download<uint16_t>(d, dxo, static_cast<size_t>(tokens) * H);
    const auto gconv = download<uint16_t>(d, dc, conv_elems);
    size_t bad = 0, bad_frames = 0;
    std::vector<uint16_t> want_conv = conv;
    for (int b = 0; b < rows; ++b) {
      if (row_seq[b] < 0) continue;
      for (int n = 0; n < H; ++n) {
        float hist[3];  // z[p-1], z[p-2], z[p-3]
        for (int lag = 1; lag <= 3; ++lag) {
          const int pos = row_npast[b] - lag;
          hist[lag - 1] = pos >= 0 ? bf16_bits_to_float(conv[ts::model::conv_index(row_seq[b], slot, pos & (ts::model::kConvFrames - 1), ts::model::kConvOffMlp + n)]) : 0.0f;
        }
        for (int i = 0; i < row_ntok[b]; ++i) {
          const int t = row_tok0[b] + i;
          const float* orow[8];
          std::vector<float> ov(8);
          for (int j = 0; j < K8; ++j) ov[j] = bf16_bits_to_float(eo[static_cast<size_t>(t * K8 + j) * H + n]);
          for (int j = 0; j < K8; ++j) orow[j] = &ov[j];
          float y;
          ref_weighted_sum(orow, &w[static_cast<size_t>(t) * K8], K8, 1, &y);
          const float want = ref_conv_residual(y, hist, &taps[static_cast<size_t>(n) * 4], h[static_cast<size_t>(t) * H + n]);
          bad += bf16_bits_to_float(gx[static_cast<size_t>(t) * H + n]) != want;
          hist[2] = hist[1], hist[1] = hist[0], hist[0] = y;
          want_conv[ts::model::conv_index(row_seq[b], slot, (row_npast[b] + i) & (ts::model::kConvFrames - 1), ts::model::kConvOffMlp + n)] = float_to_bf16_bits(y);
        }
        // Positions p - 1 .. p - 3 after the chunk must hold the last three z.
        const int p_end = row_npast[b] + row_ntok[b];
        for (int lag = 1; lag <= 3 && p_end - lag >= 0; ++lag) {
          const size_t at = ts::model::conv_index(row_seq[b], slot, (p_end - lag) & (ts::model::kConvFrames - 1), ts::model::kConvOffMlp + n);
          bad_frames += gconv[at] != want_conv[at];
        }
      }
    }
    CHECK_EQ(bad, 0u);
    CHECK_EQ(bad_frames, 0u);
  });
}

// ---- real weights -------------------------------------------------------------------------------------------------
// Layer 0 (NVFP4) and layer 20 (MXFP8) of the checkpoint on real activations: the independent CPU reference
// forward (src/ref) runs the "story" prompt's first tokens and taps the MoE input, the selections and the MoE
// output of visits 0 and 44; the GPU runs route -> gate_up_decode -> down_combine_decode on that input with
// the checkpoint's router and experts (T16-packed here) and must give the same selections and an output
// within a few bf16 ulps (the reference uses the bf16 weights, the kernels the exact ones).
namespace {

std::string model_dir() {
  const char* e = std::getenv("TWOSTROKE_MODEL_DIR");
  return e ? e : "/srv/models/inkling2-mini-hf";
}

class MoeTap : public ts::ref::Tap {
 public:
  explicit MoeTap(std::vector<int> visits) : visits_(std::move(visits)) {}
  bool wants(int visit, const std::string& name) const override {
    return std::find(visits_.begin(), visits_.end(), visit) != visits_.end() &&
           (name == "mlp_in" || name == "router_select" || name == "router_weight" || name == "moe_out");
  }
  void tensor(int visit, const std::string& name, const ts::ref::Mat& m) override { got[visit][name] = m; }
  std::map<int, std::map<std::string, ts::ref::Mat>> got;

 private:
  std::vector<int> visits_;
};

}  // namespace

TEST(moe_real_weights_vs_reference) {
  const std::string dir = model_dir();
  ts::ref::Model model;
  {
    FILE* f = std::fopen((dir + "/config.json").c_str(), "r");
    if (!f) SKIP("model directory not found (TWOSTROKE_MODEL_DIR)");
    std::fclose(f);
  }
  REQUIRE_OK(model.load(dir));
  ts::ref::SafetensorsFile st;
  REQUIRE_OK(st.open(dir + "/model-00001-of-00001.safetensors"));
  // The first ids of the golden "story" prompt.
  std::vector<int64_t> ids = {371, 186077, 133997, 220, 118570, 150105};  // golden story.ids.npy[0..5]
  const int T = 3;
  ids.resize(T);
  MoeTap tap({0, 44});
  ts::ref::Cache cache;
  (void)model.forward(cache, ids, 1, &tap);
  for (int visit : {0, 44}) {
    const int layer = visit == 0 ? 0 : 20;
    const ExpertFormat f = layer < 20 ? ExpertFormat::kNvfp4 : ExpertFormat::kMxfp8;
    const std::string pre = "model.llm.layers." + std::to_string(layer) + ".mlp.";
    const auto* w13 = st.find(pre + "experts.w13_weight");
    const auto* s13 = st.find(pre + "experts.w13_weight_scale");
    const auto* w2 = st.find(pre + "experts.w2_weight");
    const auto* s2 = st.find(pre + "experts.w2_weight_scale");
    const auto* gw = st.find(pre + "gate.weight");
    const auto* gb = st.find(pre + "gate.bias");
    REQUIRE(w13 && s13 && w2 && s2 && gw && gb);
    const ts::ref::Mat& xin = tap.got[visit]["mlp_in"];
    const ts::ref::Mat& rsel = tap.got[visit]["router_select"];
    const ts::ref::Mat& rout = tap.got[visit]["moe_out"];
    REQUIRE(xin.rows == T && rsel.rows == T && rout.rows == T);
    // Host T16 planes for all 128 experts (only the selected ones are filled and uploaded).
    const ts::model::ExpertMatrix d13{f, R13, H, nullptr, nullptr, nullptr}, d2{f, H, I, nullptr, nullptr, nullptr};
    std::vector<bool> used(128, false);
    for (int t = 0; t < T; ++t)
      for (int j = 0; j < K8; ++j) used[static_cast<int>(rsel.row(t)[j])] = true;
    std::vector<float> gs13(128, 1.0f), gs2(128, 1.0f);
    if (f == ExpertFormat::kNvfp4) {
      const float* a13 = reinterpret_cast<const float*>(st.find(pre + "experts.w13_weight_amax")->data);
      const float* a2 = reinterpret_cast<const float*>(st.find(pre + "experts.w2_weight_amax")->data);
      const float den13 = *reinterpret_cast<const float*>(st.find(pre + "experts.w13_weight_outer_scale_denominator")->data);
      const float den2 = *reinterpret_cast<const float*>(st.find(pre + "experts.w2_weight_outer_scale_denominator")->data);
      CHECK_EQ(den13, 2688.0f);
      for (int e = 0; e < 128; ++e) gs13[e] = nvfp4_global_scale(a13[e], den13), gs2[e] = nvfp4_global_scale(a2[e], den2);
    }
    // Host check of token 0 with both references, to separate the weight rounding from the kernels.
    {
      std::vector<uint8_t> hc13(d13.code_plane()), hs13(d13.scale_plane()), hc2(d2.code_plane()), hs2(d2.scale_plane());
      for (int mode = 0; mode < 2; ++mode) {
        std::vector<std::vector<float>> o(K8, std::vector<float>(H));
        std::vector<float> g(K8);
        const float* orow[8];
        for (int j = 0; j < K8; ++j) {
          const int e = static_cast<int>(rsel.row(0)[j]);
          REQUIRE_OK(pack_t16(f, R13, H, RowMajorExpert{w13->data + e * d13.code_plane(), s13->data + e * d13.scale_plane()}, hc13.data(), hs13.data()));
          REQUIRE_OK(pack_t16(f, H, I, RowMajorExpert{w2->data + e * d2.code_plane(), s2->data + e * d2.scale_plane()}, hc2.data(), hs2.data()));
          const HostExpertMatrix m13{f, R13, H, hc13.data(), hs13.data(), gs13[e]}, m2{f, H, I, hc2.data(), hs2.data(), gs2[e]};
          ref_expert(m13, m2, xin.row(0), mode == 0 ? RefMode::kExact : RefMode::kKernel, nullptr, nullptr, o[j].data());
          g[j] = tap.got[visit]["router_weight"].row(0)[j];
          orow[j] = o[j].data();
        }
        std::vector<float> yv(H);
        ref_weighted_sum(orow, g.data(), K8, H, yv.data());
        double ss = 0, sd = 0;
        size_t eq = 0;
        for (int n = 0; n < H; ++n) {
          ss += static_cast<double>(rout.row(0)[n]) * rout.row(0)[n];
          sd += static_cast<double>(yv[n] - rout.row(0)[n]) * (yv[n] - rout.row(0)[n]);
          eq += yv[n] == rout.row(0)[n];
        }
        std::printf("    layer %d token 0, host %s reference vs CPU forward: %.2f%% bit-equal, rms(diff) / rms(y) %.2e\n", layer,
                    mode == 0 ? "spec (bf16 weights)" : "kernel-math", 100.0 * eq / H, std::sqrt(sd / ss));
      }
    }
    for_each_device([&](Device& d, Stream& s) {
      Buffer c13 = alloc(d, d13.code_plane() * 128), sc13 = alloc(d, d13.scale_plane() * 128);
      Buffer c2 = alloc(d, d2.code_plane() * 128), sc2 = alloc(d, d2.scale_plane() * 128);
      std::vector<uint8_t> pc(d13.code_plane()), ps(d13.scale_plane());
      for (int e = 0; e < 128; ++e) {
        if (!used[e]) continue;
        REQUIRE_OK(pack_t16(f, R13, H, RowMajorExpert{w13->data + e * d13.code_plane(), s13->data + e * d13.scale_plane()}, pc.data(), ps.data()));
        REQUIRE_OK(d.copy_to_device(c13, e * d13.code_plane(), pc.data(), d13.code_plane()));
        REQUIRE_OK(d.copy_to_device(sc13, e * d13.scale_plane(), ps.data(), d13.scale_plane()));
        REQUIRE_OK(pack_t16(f, H, I, RowMajorExpert{w2->data + e * d2.code_plane(), s2->data + e * d2.scale_plane()}, pc.data(), ps.data()));
        REQUIRE_OK(d.copy_to_device(c2, e * d2.code_plane(), pc.data(), d2.code_plane()));
        REQUIRE_OK(d.copy_to_device(sc2, e * d2.scale_plane(), ps.data(), d2.scale_plane()));
      }
      Buffer g13 = upload_vec(d, gs13), g2 = upload_vec(d, gs2);
      ts::model::ExpertWeights W;
      const bool nv = f == ExpertFormat::kNvfp4;
      W.w13 = ts::model::ExpertMatrix{f, R13, H, c13.as<uint8_t>(), sc13.as<uint8_t>(), nv ? g13.as<float>() : nullptr};
      W.w2 = ts::model::ExpertMatrix{f, H, I, c2.as<uint8_t>(), sc2.as<uint8_t>(), nv ? g2.as<float>() : nullptr};
      Buffer router = upload(d, gw->data, gw->nbytes), bias = upload(d, gb->data, gb->nbytes);
      std::vector<uint16_t> xb(static_cast<size_t>(T) * H);
      for (size_t i = 0; i < xb.size(); ++i) xb[i] = float_to_bf16_bits(xin.v[i]);
      Buffer dx = upload_vec(d, xb), xh = alloc(d, xb.size() * 2), lg = alloc(d, T * 128 * 4);
      DevDispatch D = alloc_dispatch(d, T, 16);
      RouteArgs ra;
      ra.tokens = T;
      ra.x = dx.as<uint16_t>();
      ra.router = router.as<uint16_t>();
      ra.bias = bias.as<float>();
      ra.format = f;
      ra.xh = xh.as<uint16_t>();
      ra.logits = lg.as<float>();
      ra.dispatch = D.d;
      REQUIRE_OK(route(s, ra));
      Buffer act = alloc(d, static_cast<size_t>(T) * K8 * I * 2), y = alloc(d, xb.size() * 2);
      ExpertsDecodeArgs ga;
      ga.w = W;
      ga.dispatch = D.d;
      ga.tokens = T;
      ga.xh = xh.as<uint16_t>();
      ga.act = act.as<uint16_t>();
      REQUIRE_OK(gate_up_decode(s, ga));
      DownCombineArgs da;
      da.w = W;
      da.dispatch = D.d;
      da.tokens = T;
      da.act = act.as<uint16_t>();
      da.y = y.as<uint16_t>();
      REQUIRE_OK(down_combine_decode(s, da));
      REQUIRE_OK(s.synchronize());
      const auto topk = download<int32_t>(d, D.topk, static_cast<size_t>(T) * K8);
      int sel_bad = 0;
      for (int t = 0; t < T; ++t)
        for (int j = 0; j < K8; ++j) sel_bad += topk[t * K8 + j] != static_cast<int>(rsel.row(t)[j]);
      CHECK_EQ(sel_bad, 0);
      const std::vector<float> gy = bf16_to_f32(download<uint16_t>(d, y, xb.size()));
      size_t eq = 0, le1 = 0, le2 = 0;
      double worst_rel_rms = 0;
      for (int t = 0; t < T; ++t) {
        double ss = 0, sd = 0;
        for (int n = 0; n < H; ++n) {
          const double a = gy[static_cast<size_t>(t) * H + n], b = rout.row(t)[n];
          const double u = std::fabs(a - b) / bf16_ulp(b);
          eq += a == b;
          le1 += u <= 1.0;
          le2 += u <= 2.0;
          ss += b * b;
          sd += (a - b) * (a - b);
        }
        worst_rel_rms = std::max(worst_rel_rms, std::sqrt(sd / ss));
      }
      const double n = static_cast<double>(T) * H;
      std::printf("    layer %d (%s), %d tokens: selections %s; y: %.2f%% bit-equal, %.2f%% <= 1 ulp, %.2f%% <= 2 ulp, "
                  "rms(diff) / rms(y) <= %.2e\n",
                  layer, nv ? "nvfp4" : "mxfp8", T, sel_bad ? "DIFFER" : "equal", 100 * eq / n, 100 * le1 / n, 100 * le2 / n,
                  worst_rel_rms);
      // MXFP8 weights are exact in both: only summation order differs. NVFP4: the reference rounds each
      // weight to bf16 (relative error up to 2^-9), the kernels do not. The host check above shows that
      // this alone gives ~2.8e-3 relative RMS (the spec-exact host reference: 1.6e-4); measured on the
      // GPU: 3.9e-3 over 3 tokens.
      CHECK_LT(worst_rel_rms, nv ? 6e-3 : 5e-4);
      if (!nv) CHECK_GE(le1 / n, 0.995);
    });
  }
}
