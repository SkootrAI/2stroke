// The decode and prefill attention of a KV format, two builds in turns, over KV that the caches do not hold.
// twostroke_bench_attn_kv 32x8x128|16x8x128 decode|prefill FORMAT BUILD FORMAT2 BUILD2 [first last]
//   FORMAT fp16, "fp16 policy", fp16+int8, ...; BUILD any (sizes at run time) or copy (the exact copy of the shape)
//   The first is the base: it runs twice a round. The last column is what the second costs against its mean.
// Exit 1 if the second is slower by more than 2 % than the base, 3 if the base against itself differs by more than that (nothing was
// measured). Run under tools/gpu-guard.sh. TWOSTROKE_ATTN_QUICK: a few launches of everything, no verdict.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "test_attn_prefill_rig.h"

using namespace ts;
using namespace ts::attn_rig;

namespace {

bool quick() { return std::getenv("TWOSTROKE_ATTN_QUICK") != nullptr; }

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

struct Config {
  int npast, tokens, rows;  // decode: one token a row
};

struct Setup {
  std::unique_ptr<PrefillRig> rig;
  AttnArgs dec;
  AttnPrefillArgs pre;
  backend::Buffer ones;  // pair scales
  bool decode = false;
  int layers = 2, iters = 1;
};

struct Build2 {
  int format = kKvFp16;
  bool copy = false;
};

double time_us(Setup& u, const Build2& b, int iters) {
  Machine& m = machine();
  auto e0 = rig_value(m.dev->create_event(true));
  auto e1 = rig_value(m.dev->create_event(true));
  AttnOptions o = u.rig->opt;
  o.build = b.copy ? AttnBuild::kCopy : AttnBuild::kRuntime;
  AttnKvArgs kv;
  if (b.format == kKvInt8PairFormat) kv.pair_scales = u.ones.as<float>();
  const size_t bytes = (attn_kv_block_bytes(b.format, u.rig->shape.kv_heads, u.rig->shape.head_dim) + 255) / 256 * 256;
  RIG_OK(e0->record(*m.st));
  for (int i = 0; i < iters; ++i) {
    if (u.decode) {
      AttnArgs a = u.dec;
      a.layer = i % u.layers;
      a.kv.codec = b.format;
      a.kv.block_bytes = bytes;
      RIG_OK(attn_decode_kv(*m.st, u.rig->shape, o, a, kv));
    } else {
      AttnPrefillArgs a = u.pre;
      a.layer = i % u.layers;
      a.kv.codec = b.format;
      a.kv.block_bytes = bytes;
      RIG_OK(attn_prefill_kv(*m.st, u.rig->shape, o, a, kv));
    }
  }
  RIG_OK(e1->record(*m.st));
  RIG_OK(e1->synchronize());
  return static_cast<double>(rig_value(e1->elapsed_ms_since(*e0))) * 1000.0 / iters;
}

int bucket(int keys) {
  int b = 1024;
  while (b < keys) b *= 2;
  return b;
}

Setup make(const AttnShape& s, const Config& c, bool decode) {
  Setup u;
  u.decode = decode;
  const int ctx = c.npast + c.tokens;
  const size_t layer_bytes = static_cast<size_t>(ctx) * 4 * static_cast<size_t>(s.kv_heads * s.head_dim) * static_cast<size_t>(c.rows);
  u.layers = quick() ? 2 : static_cast<int>(std::min<size_t>(256, std::max<size_t>(2, (size_t{320} << 20) / layer_bytes + 1)));
  u.rig = std::make_unique<PrefillRig>(nullptr, s, c.rows, backend::div_up(ctx, kKvBlockTokens) * kKvBlockTokens, u.layers, c.rows, 1.2, false);
  const std::vector<float> one(256, 1.0f);
  u.ones = u.rig->alloc(one.size() * 4);
  u.rig->put(u.ones, 0, one.data(), one.size() * 4);
  std::vector<std::vector<uint16_t>> some, qkv;
  for (int i = 0; i < 32; ++i) some.push_back(u.rig->projections(3, i));
  if (decode) {
    std::vector<Row> rows;
    for (int b = 0; b < c.rows; ++b) {
      rows.push_back({b, ctx - 1, -1});
      qkv.push_back(some[static_cast<size_t>(b % 32)]);
    }
    u.rig->upload_rows(rows);
    u.rig->upload_qkv(qkv);
    u.dec = u.rig->args(c.rows, bucket(ctx), 0);
  } else {
    std::vector<PRow> rows;
    for (int b = 0; b < c.rows; ++b) {
      rows.push_back({b, c.npast, c.tokens});
      for (int i = 0; i < c.tokens; ++i) qkv.push_back(some[static_cast<size_t>(i % 32)]);
    }
    u.pre = u.rig->prepare(rows, qkv, bucket(ctx), 0);
  }
  u.iters = 2;
  if (!quick()) {  // about 20 ms a measurement, at most 1,000 launches queued (decode), 200 (prefill)
    time_us(u, {}, 2);
    u.iters = static_cast<int>(std::min(decode ? 1000.0 : 200.0, std::max(2.0, 20000.0 / time_us(u, {}, 2))));
  }
  return u;
}

}  // namespace

int main(int argc, char** argv) {
  const AttnShape all[] = {{32, 8, 128}, {16, 8, 128}};
  const AttnShape* s = nullptr;
  for (const AttnShape& x : all)
    if (argc > 1 && std::to_string(x.heads) + "x" + std::to_string(x.kv_heads) + "x" + std::to_string(x.head_dim) == argv[1]) s = &x;
  const bool decode = argc > 2 && !std::strcmp(argv[2], "decode");
  if (!s || (!decode && (argc < 3 || std::strcmp(argv[2], "prefill")))) {
    std::fprintf(stderr, "usage: %s SHAPE decode|prefill FORMAT BUILD FORMAT2 BUILD2 [first last]\n", argv[0]);
    return 2;
  }
  Build2 base, test;
  auto parse = [&](int i, Build2* b) {
    if (argc <= i + 1) return false;
    for (int id : {static_cast<int>(kKvFp16), static_cast<int>(kKvPolicyFp16), static_cast<int>(kKvFp16Int8Format), static_cast<int>(kKvInt8PairFormat),
                   static_cast<int>(kKvFp16Int4sFormat), static_cast<int>(kKvFp16Nvfp4sFormat)})
      if (!std::strcmp(argv[i], attn_kv_name(id))) {
        b->format = id;
        b->copy = !std::strcmp(argv[i + 1], "copy");
        return b->copy || !std::strcmp(argv[i + 1], "any");
      }
    return false;
  };
  if (!parse(3, &base) || !parse(5, &test)) {
    std::fprintf(stderr, "FORMAT BUILD FORMAT2 BUILD2: a format's name and any or copy, twice\n");
    return 2;
  }
  const std::vector<Config> configs = decode ? std::vector<Config>{{47, 1, 1}, {1023, 1, 1}, {4095, 1, 1}, {47, 1, 16}, {1023, 1, 16}, {4095, 1, 16}}
                                             : std::vector<Config>{{0, 32, 1}, {0, 512, 1}, {1024, 512, 1}, {8192, 512, 1}, {0, 64, 16}, {4096, 1, 1}};
  const int n = static_cast<int>(configs.size());
  const int first = argc > 7 ? std::max(0, std::atoi(argv[7])) : 0, last = argc > 8 ? std::min(n, std::atoi(argv[8])) : n;
  if (first >= last) {
    std::fprintf(stderr, "no configuration %d .. %d of %d\n", first, last, n);
    return 2;
  }
  machine();
  std::printf("== %s %s: %s %s (base) against %s %s: us a layer, medians of 15 rounds in turns ==\n%7s %6s %3s %10s %10s %10s %9s %7s\n", argv[1], argv[2], argv[3], argv[4],
              argv[5], argv[6], "npast", "tokens", "B", "base", "base'", "test", "cost %", "A/A %");
  int slow = 0, noisy = 0;
  for (int c = first; c < last; ++c) {
    const Config& k = configs[static_cast<size_t>(c)];
    Setup u = make(*s, k, decode);
    const Build2 order[3] = {base, test, base};
    std::vector<double> t[3];
    for (const Build2& f : order) time_us(u, f, u.iters);
    for (int round = 0; round < (quick() ? 2 : 15); ++round)
      for (int j = 0; j < 3; ++j) {
        const int i = round % 2 ? 2 - j : j;
        t[i].push_back(time_us(u, order[i], u.iters));
      }
    const double a = median(t[0]), p = median(t[1]), a2 = median(t[2]), cost = 100 * (p / (0.5 * (a + a2)) - 1), self = 100 * (a2 / a - 1);
    std::printf("%7d %6d %3d %10.2f %10.2f %10.2f %+9.2f %+7.2f\n", k.npast, k.tokens, k.rows, a, a2, p, cost, self);
    std::fflush(stdout);
    if (std::fabs(self) > 2.0) ++noisy;
    else if (cost > 2.0) ++slow;
  }
  if (quick()) return 0;
  std::printf("%d configurations: %d slower than 2 %%, %d too noisy to say\n", last - first, slow, noisy);
  return slow ? 1 : noisy ? 3 : 0;
}
