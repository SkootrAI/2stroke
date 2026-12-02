// Speed of the prefill attention and the 2 % gate: every build of a shape, in turns, over KV that the caches do not hold.
// twostroke_bench_attn_prefill [32x8x128|16x8x128] gate [first last] | sweep [first last] | chunks | launch
// One shape and one mode a process, and first and last pick configurations, so that a process stays short. Run under
// tools/gpu-guard.sh. TWOSTROKE_ATTN_QUICK: a few launches of everything, to see that the modes run.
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

int bucket(int keys) {
  int b = 1024;
  while (b < keys) b *= 2;
  return b;
}

struct Config {
  int npast, tokens, rows;
};

struct Setup {
  std::unique_ptr<PrefillRig> rig;
  AttnPrefillArgs args;
  int layers = 2, iters = 1;
};

double time_us(Setup& u, PrefillBuild b, int iters) {
  Machine& m = machine();
  auto e0 = rig_value(m.dev->create_event(true));
  auto e1 = rig_value(m.dev->create_event(true));
  RIG_OK(e0->record(*m.st));
  for (int i = 0; i < iters; ++i) {
    AttnPrefillArgs a = u.args;
    a.layer = i % u.layers;
    RIG_OK(prefill_build(b, *m.st, u.rig->shape, u.rig->opt, a));
  }
  RIG_OK(e1->record(*m.st));
  RIG_OK(e1->synchronize());
  return static_cast<double>(rig_value(e1->elapsed_ms_since(*e0))) * 1000.0 / iters;
}

Setup make(const AttnShape& s, const Config& c, int chunk = 0) {
  Setup u;
  const int ctx = c.npast + c.tokens;
  const size_t layer_bytes = static_cast<size_t>(ctx) * 4 * static_cast<size_t>(s.kv_heads * s.head_dim) * static_cast<size_t>(c.rows);
  u.layers = quick() ? 2 : static_cast<int>(std::min<size_t>(256, std::max<size_t>(2, (size_t{320} << 20) / layer_bytes + 1)));
  u.rig = std::make_unique<PrefillRig>(nullptr, s, c.rows, backend::div_up(ctx, kKvBlockTokens) * kKvBlockTokens, u.layers, c.rows, 1.2, false);
  u.rig->opt.chunk = chunk;
  std::vector<PRow> rows;
  std::vector<std::vector<uint16_t>> some, qkv;
  for (int i = 0; i < 32; ++i) some.push_back(u.rig->projections(3, i));
  for (int b = 0; b < c.rows; ++b) {
    rows.push_back({b, c.npast, c.tokens});
    for (int i = 0; i < c.tokens; ++i) qkv.push_back(some[static_cast<size_t>(i % 32)]);
  }
  u.args = u.rig->prepare(rows, qkv, bucket(ctx), 0);
  u.iters = 2;
  if (!quick()) {  // about 20 ms a measurement, at most 400 launches queued
    time_us(u, PrefillBuild::kRuntime, 2);
    u.iters = static_cast<int>(std::min(200.0, std::max(2.0, 20000.0 / time_us(u, PrefillBuild::kRuntime, 2))));
  }
  return u;
}

std::string name(const AttnShape& s) {
  return std::to_string(s.heads) + "x" + std::to_string(s.kv_heads) + "x" + std::to_string(s.head_dim);
}

std::vector<Config> pick(std::vector<Config> all, int first, int last) {
  if (quick()) all = {{0, 17, 1}, {20, 16, 2}};
  const int n = static_cast<int>(all.size());
  first = std::max(0, std::min(first, n));
  last = std::max(first, std::min(last, n));
  return {all.begin() + first, all.begin() + last};
}

void gate(const AttnShape& s, int first, int last) {
  std::printf("== 2 %% gate %s: us a layer, medians of 15 rounds in turns; A/A: the fixed build against itself ==\n%7s %6s %3s %10s %10s "
              "%10s %10s %9s %9s %7s\n", name(s).c_str(), "npast", "tokens", "B", "fixed", "fixed'", "copy", "runtime", "copy %", "runtime %", "A/A %");
  for (const Config& c : pick({{0, 32, 1}, {0, 512, 1}, {1024, 512, 1}, {8192, 512, 1}, {0, 2048, 1}, {0, 64, 16}, {4096, 1, 1}}, first, last)) {
    Setup u = make(s, c);
    const PrefillBuild order[4] = {PrefillBuild::kFixed, PrefillBuild::kCopy, PrefillBuild::kRuntime, PrefillBuild::kFixed};
    std::vector<double> t[4];
    for (PrefillBuild b : order) time_us(u, b, u.iters);
    for (int round = 0; round < (quick() ? 2 : 15); ++round)
      for (int k = 0; k < 4; ++k) {
        const int i = round % 2 ? 3 - k : k;
        t[i].push_back(time_us(u, order[i], u.iters));
      }
    const double f = median(t[0]), cl = median(t[1]), e = median(t[2]), f2 = median(t[3]), fm = 0.5 * (f + f2);
    std::printf("%7d %6d %3d %10.2f %10.2f %10.2f %10.2f %+9.2f %+9.2f %+7.2f\n", c.npast, c.tokens, c.rows, f, f2, cl, e, 100 * (cl / fm - 1),
                100 * (e / fm - 1), 100 * (f2 / f - 1));
    std::fflush(stdout);
  }
}

void sweep(const AttnShape& s, int first, int last) {
  std::printf("== exact copy %s ==\n%7s %6s %3s %10s %10s %12s\n", name(s).c_str(), "npast", "tokens", "B", "us", "us a token", "Mkeys a s");
  for (const Config& c : pick({{0, 1, 1}, {0, 16, 1}, {0, 64, 1}, {0, 256, 1}, {0, 1024, 1}, {0, 2048, 1}, {1024, 512, 1}, {4096, 16, 1},
                               {4096, 512, 1}, {16384, 512, 1}, {32768, 256, 1}, {0, 64, 16}, {0, 16, 16}}, first, last)) {
    Setup u = make(s, c);
    std::vector<double> t;
    for (int i = 0; i < (quick() ? 2 : 7); ++i) t.push_back(time_us(u, PrefillBuild::kCopy, u.iters));
    const double us = median(t), T = static_cast<double>(c.tokens) * c.rows;
    const double pairs = T * s.heads * (c.npast + 0.5 * (c.tokens + 1));
    std::printf("%7d %6d %3d %10.2f %10.3f %12.1f\n", c.npast, c.tokens, c.rows, us, us / T, pairs / us);
    std::fflush(stdout);
  }
}

void chunks(const AttnShape& s) {
  std::printf("== %s: keys a workgroup, us a layer ==\n", name(s).c_str());
  for (const Config& c : pick({{0, 512, 1}, {8192, 512, 1}}, 0, 2))
    for (int chunk : {256, 512, 1024, 2048, 4096}) {
      Setup u = make(s, c, chunk);
      std::vector<double> t;
      for (int i = 0; i < (quick() ? 2 : 7); ++i) t.push_back(time_us(u, PrefillBuild::kRuntime, u.iters));
      std::printf("npast %6d tokens %5d chunk %5d: %10.2f\n", c.npast, c.tokens, chunk, median(t));
      std::fflush(stdout);
    }
}

// The launches alone: a step with no live row.
void launch(const AttnShape& s) {
  Setup u = make(s, {0, 16, 1});
  std::vector<int32_t> off(1, -1);
  u.rig->put(u.rig->d_prow, 0, off.data(), 4);
  std::vector<double> t;
  for (int i = 0; i < 7; ++i) t.push_back(time_us(u, PrefillBuild::kCopy, quick() ? 2 : 200));
  std::printf("%s: no live row: %.2f us\n", name(s).c_str(), median(t));
}

}  // namespace

int main(int argc, char** argv) {
  const AttnShape all[] = {{32, 8, 128}, {16, 8, 128}};
  const AttnShape* s = nullptr;
  for (const AttnShape& x : all)
    if (argc > 1 && name(x) == argv[1]) s = &x;
  const char* mode = argc > 2 ? argv[2] : "";
  const int first = argc > 3 ? std::atoi(argv[3]) : 0, last = argc > 4 ? std::atoi(argv[4]) : 1 << 20;
  if (!s || (std::strcmp(mode, "gate") && std::strcmp(mode, "sweep") && std::strcmp(mode, "chunks") && std::strcmp(mode, "launch"))) {
    std::fprintf(stderr, "usage: %s SHAPE gate|sweep|chunks|launch [first last]\n", argv[0]);
    return 2;
  }
  machine();
  if (!std::strcmp(mode, "gate")) gate(*s, first, last);
  if (!std::strcmp(mode, "sweep")) sweep(*s, first, last);
  if (!std::strcmp(mode, "chunks")) chunks(*s);
  if (!std::strcmp(mode, "launch")) launch(*s);
  return 0;
}
