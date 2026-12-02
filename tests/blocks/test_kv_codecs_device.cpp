// The device side of the compressed KV formats (blocks/kv_codecs_device.h), run on the host lane by lane as a decode kernel
// of 512 lanes would: the bytes are those of the host format, what is read back is its values, and the score is the one of
// the stored keys. Exact comparisons.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "blocks/kv_codecs_device.h"
#include "core/test.h"

using namespace ts;
using namespace ts::blocks;

namespace {

constexpr int kLanes = 512;

std::vector<float> vec(std::mt19937& rng, int d, float scale, bool outlier) {
  std::normal_distribution<float> n;
  std::vector<float> x;
  const int at = static_cast<int>(rng() % static_cast<unsigned>(d));
  for (int i = 0; i < d; ++i) x.push_back(n(rng) * scale * (outlier && i == at ? 20.0f : 1.0f));
  return x;
}

// max |x| the way a kernel gets it: each wave of 32 lanes by halves, then the waves.
float wave_max(const std::vector<float>& x) {
  float m = 0;
  for (size_t w = 0; w < x.size(); w += 32) {
    float lane[32];
    for (int l = 0; l < 32; ++l) lane[l] = blk_abs(x[w + static_cast<size_t>(l)]);
    for (int q = 1; q < 32; q <<= 1) {
      float next[32];
      for (int l = 0; l < 32; ++l) next[l] = std::max(lane[l], lane[l ^ q]);
      std::memcpy(lane, next, sizeof lane);
    }
    m = std::max(m, lane[0]);
  }
  return m;
}

// The two vectors of one (position, head) written by lanes: lane t holds element t, t + 512, ... of K then V.
template <class C>
bool write(const std::vector<float>& key, const std::vector<float>& value, const std::vector<float>& pair, std::vector<uint8_t>* block, int G,
           int d, int g, int slot) {
  std::vector<float> k = key;
  if (C::kPairScales)
    for (int i = 0; i < d; ++i) k[static_cast<size_t>(i)] = KvDevInt8Pair::scaled_key(k[static_cast<size_t>(i)], pair[static_cast<size_t>(i)]);
  bool finite = true;
  (void)kv_max_abs(k.data(), d, &finite);
  (void)kv_max_abs(value.data(), d, &finite);
  const float km = wave_max(k), vm = wave_max(value);
  if (!finite || !C::key_fits(km) || !C::value_fits(vm)) return false;
  const float ks = C::key_scale_of(km), vs = C::value_scale_of(vm);
  for (int tid = 0; tid < kLanes; ++tid)
    for (int e = tid; e < 2 * d; e += kLanes) {
      const int ci = e % d;
      if (e < d) {
        const typename C::KeyCode c = C::encode_key(k[static_cast<size_t>(ci)], ks);
        std::memcpy(block->data() + C::key_offset(G, d, g, slot) + static_cast<size_t>(ci) * sizeof c, &c, sizeof c);
      } else {
        const typename C::ValueCode c = C::encode_value(value[static_cast<size_t>(ci)], vs);
        std::memcpy(block->data() + C::value_offset(G, d, g, slot) + static_cast<size_t>(ci), &c, 1);
      }
    }
  if constexpr (C::kKeyScale) std::memcpy(block->data() + C::key_scale_offset(G, d, g, slot), &ks, 4);
  std::memcpy(block->data() + C::value_scale_offset(G, d, g, slot), &vs, 4);
  return true;
}

template <class C>
void check_format(int G, int d) {
  using Split = typename C::Split;
  std::mt19937 rng(31);
  std::vector<float> gains, pair(static_cast<size_t>(d));
  for (int i = 0; i < d; ++i) gains.push_back(i == 7 ? 30.0f : 0.5f + static_cast<float>(rng() % 100) / 50.0f);
  kv_pair_scales(gains.data(), d, pair.data());
  const size_t n = Split::block_bytes(G, d);
  // The block as the kernel has it: 16-byte aligned.
  std::vector<uint8_t> mem(n + 16), host(n, 0);
  std::vector<uint8_t> device(n, 0);
  struct Pos {
    std::vector<float> k, v;
  };
  std::vector<Pos> all;
  for (int slot = 0; slot < kKvBlockTokens; ++slot)
    for (int g = 0; g < G; ++g) {
      Pos p{vec(rng, d, std::ldexp(1.0f, static_cast<int>(rng() % 12) - 4), slot % 3 == 0), vec(rng, d, 0.7f, slot % 4 == 1)};
      if (slot == 2) std::fill(p.k.begin(), p.k.end(), 0.0f);
      if (slot == 5) std::fill(p.v.begin(), p.v.end(), -0.0f);
      REQUIRE(write<C>(p.k, p.v, pair, &device, G, d, g, slot));
      std::vector<float> k = p.k;
      if (C::kPairScales)
        for (int i = 0; i < d; ++i) k[static_cast<size_t>(i)] = k[static_cast<size_t>(i)] / pair[static_cast<size_t>(i)];
      REQUIRE(Split::encode_group(k.data(), host.data(), G, d, false, g, slot) == kKvEncodeOk);
      REQUIRE(Split::encode_group(p.v.data(), host.data(), G, d, true, g, slot) == kKvEncodeOk);
      all.push_back(p);
    }
  CHECK(device == host);
  uint8_t* block = mem.data() + (16 - reinterpret_cast<uintptr_t>(mem.data()) % 16) % 16;
  std::memcpy(block, device.data(), n);
  for (int slot = 0; slot < kKvBlockTokens; ++slot)
    for (int g = 0; g < G; ++g) {
      std::vector<float> k(static_cast<size_t>(d)), v(static_cast<size_t>(d)), got(static_cast<size_t>(d));
      Split::decode_group(block, G, d, false, g, slot, k.data());
      Split::decode_group(block, G, d, true, g, slot, v.data());
      // Keys: 64 channels a lane, eight times 8.
      const float ks = C::key_scale(block, G, d, g, slot);
      for (int seg = 0; seg < d / 64; ++seg) {
        const typename C::Raw64 r = C::load64(block + C::key_offset(G, d, g, slot), seg);
        for (int j = 0; j < 8; ++j) {
          const blk_half8 h = C::eighth(r, j);
          for (int e = 0; e < 8; ++e) got[static_cast<size_t>(seg * 64 + j * 8 + e)] = ks * static_cast<float>(h[e]);
        }
      }
      CHECK(std::memcmp(got.data(), k.data(), static_cast<size_t>(d) * 4) == 0);
      // Values: 8 channels a lane.
      const float vs = C::value_scale(block, G, d, g, slot);
      for (int eight = 0; eight < d / 8; ++eight) {
        const typename C::Raw8 r = C::load8(block + C::value_offset(G, d, g, slot), eight);
        const blk_half8 h = C::values(r, eight);
        for (int e = 0; e < 8; ++e) got[static_cast<size_t>(eight * 8 + e)] = vs * static_cast<float>(h[e]);
      }
      CHECK(std::memcmp(got.data(), v.data(), static_cast<size_t>(d) * 4) == 0);
      const blk_half8 zero = C::values(C::zero8(), 1);
      for (int e = 0; e < 8; ++e) CHECK(zero[e] == 0);
    }
  // A score, the way the kernel forms it: FP16 query (scaled for pair scales) times codes, summed, times the position's scale.
  for (int t = 0; t < 200; ++t) {
    const std::vector<float> q = vec(rng, d, 1.5f, t % 2 == 0);
    const int g = static_cast<int>(rng() % static_cast<unsigned>(G)), slot = static_cast<int>(rng() % 16);
    const float ks = C::key_scale(block, G, d, g, slot);
    double codes = 0, want = 0, size = 0;
    for (int seg = 0; seg < d / 64; ++seg) {
      const typename C::Raw64 r = C::load64(block + C::key_offset(G, d, g, slot), seg);
      for (int j = 0; j < 8; ++j) {
        const blk_half8 h = C::eighth(r, j);
        for (int e = 0; e < 8; ++e) {
          const size_t i = static_cast<size_t>(seg * 64 + j * 8 + e);
          const float c = C::kPairScales ? pair[i] : 1.0f;
          const float qh = kv_f16_value(C::kPairScales ? KvDevInt8Pair::scaled_query(q[i], c) : kv_f16_bits(q[i]));
          CHECK(blk_finite(qh));
          const float product = qh * static_cast<float>(h[e]);  // exact in FP32: 11 and at most 11 bits
          CHECK_EQ(static_cast<double>(product), static_cast<double>(qh) * static_cast<double>(static_cast<float>(h[e])));
          codes += static_cast<double>(product);
          const double key = static_cast<double>(ks) * static_cast<double>(static_cast<float>(h[e])) * c;
          want += static_cast<double>(q[i]) * key;
          size += std::fabs(static_cast<double>(q[i]) * key);
        }
      }
    }
    // The query is rounded to FP16 once (2^-11 of each term), scaled or not.
    CHECK_LE(std::fabs(codes * ks - want), size / 2048.0 * (1 + 1e-6) + 1e-9);
  }
  // Refusals: nothing is written.
  const std::vector<uint8_t> before = device;
  for (float bad : {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
    std::vector<float> k = all[0].k, v = all[0].v;
    k[3] = bad;
    CHECK(!write<C>(k, v, pair, &device, G, d, 0, 0));
    k = all[0].k;
    v[static_cast<size_t>(d) - 1] = bad;
    CHECK(!write<C>(k, v, pair, &device, G, d, 0, 0));
  }
  CHECK(device == before);
}

}  // namespace

TEST(kv_device_int8_to_half) {
  for (int q = -128; q <= 127; ++q)
    for (int byte = 0; byte < 4; ++byte) {
      const uint32_t w = (static_cast<uint32_t>(q) & 0xffu) << (8 * byte) | (byte ? 0x5au : 0x5a00u);
      CHECK_EQ(static_cast<float>(kv_i8_half(w, byte)), static_cast<float>(q));
    }
}

TEST(kv_device_fp16_int8) {
  for (auto s : {std::pair<int, int>{8, 128}, {4, 256}, {1, 64}}) check_format<KvDevFp16Int8>(s.first, s.second);
}
TEST(kv_device_int8_pair) {
  for (auto s : {std::pair<int, int>{8, 128}, {4, 256}, {1, 64}}) check_format<KvDevInt8Pair>(s.first, s.second);
}
