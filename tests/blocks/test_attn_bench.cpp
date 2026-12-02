// Speed of the decode attention and the 2 % gate: every build of a shape, in turns (A/B/A/B), over KV
// that the caches do not hold. twostroke_bench_attn_decode [gate|depth|chunks]. Run under tools/gpu-guard.sh.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "test_attn_rig.h"

using namespace ts;
using namespace ts::attn_rig;

namespace {

double time_us(backend::Device& dev, backend::Stream& st, int iters, int layers, Rig& rig, Build b, int rows, int kvb) {
  auto e0 = rig_value(dev.create_event(true));
  auto e1 = rig_value(dev.create_event(true));
  const AttnArgs a0 = rig.args(rows, kvb, 0);
  RIG_OK(e0->record(st));
  for (int i = 0; i < iters; ++i) {
    AttnArgs a = a0;
    a.layer = i % layers;
    RIG_OK(launch_build(b, st, rig.shape, rig.opt, a));
  }
  RIG_OK(e1->record(st));
  RIG_OK(e1->synchronize());
  return static_cast<double>(rig_value(e1->elapsed_ms_since(*e0))) * 1000.0 / iters;
}

// TWOSTROKE_ATTN_QUICK: a few launches of everything, to see that the modes run (no numbers worth reading).
bool quick() { return std::getenv("TWOSTROKE_ATTN_QUICK") != nullptr; }

// TWOSTROKE_ATTN_ROWS: only this number of rows, to keep a process short on a slow device.
bool rows_wanted(int rows) {
  const char* e = std::getenv("TWOSTROKE_ATTN_ROWS");
  return !e || std::atoi(e) == rows;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

int bucket(int keys) {
  int b = 1024;
  while (b < keys) b *= 2;
  return b;
}

const AttnShape kAll[] = {{32, 8, 128}, {16, 8, 128}};
std::vector<AttnShape> kShapes;  // all, or the one named on the command line (32x8x128): one short process a shape

struct Setup {
  std::unique_ptr<Rig> rig;
  int rows, kvb, layers, iters;
  size_t bytes;  // KV one launch reads
};

Setup make(const AttnShape& s, int ctx, int rows) {
  Setup u;
  u.rows = rows;
  const size_t per = static_cast<size_t>(ctx) * 4 * static_cast<size_t>(s.kv_heads) * static_cast<size_t>(s.head_dim);
  u.bytes = per * static_cast<size_t>(rows);
  u.layers = quick() ? 2 : static_cast<int>(std::min<size_t>(512, std::max<size_t>(2, (size_t{320} << 20) / u.bytes + 1)));
  u.kvb = bucket(ctx);
  u.rig = std::make_unique<Rig>(nullptr, s, rows, backend::div_up(ctx, 16) * 16, u.layers, rows, 1.2, false);
  std::vector<Row> r;
  std::vector<std::vector<uint16_t>> q;
  for (int b = 0; b < rows; ++b) {
    r.push_back({b, ctx - 1, -1});
    q.push_back(u.rig->projections(3, b));
  }
  u.rig->upload_rows(r);
  u.rig->upload_qkv(q);
  u.iters = quick() ? 4 : ctx <= 1024 ? 1024 : ctx <= 8192 ? 400 : 100;
  return u;
}

void bench_gate(backend::Device& dev, backend::Stream& st) {
  std::printf("\n== 2 %% gate: us a step (launches of one layer), medians of 15 rounds in turns; A/A: the fixed build against itself ==\n"
              "%-10s %7s %3s %9s %9s %9s %9s  %8s %8s %7s\n",
              "shape", "keys", "B", "fixed", "fixed'", "copy", "class", "copy %", "class %", "A/A %");
  for (const AttnShape& s : kShapes)
    for (int rows : {1, 16})
      for (int ctx : {48, 1024, 4096}) {
        if (!rows_wanted(rows)) continue;
        Setup u = make(s, ctx, rows);
        std::vector<double> t[4];
        const Build order[4] = {Build::kFixed, Build::kCopy, Build::kClass, Build::kFixed};
        for (int i = 0; i < 4; ++i) time_us(dev, st, std::max(1, u.iters / 4), u.layers, *u.rig, order[i], rows, u.kvb);
        for (int round = 0; round < (quick() ? 2 : 15); ++round)
          for (int k = 0; k < 4; ++k) {
            const int i = round % 2 ? 3 - k : k;
            t[i].push_back(time_us(dev, st, u.iters, u.layers, *u.rig, order[i], rows, u.kvb));
          }
        const double f = median(t[0]), c = median(t[1]), r = median(t[2]), f2 = median(t[3]), fm = 0.5 * (f + f2);
        std::printf("%2dx%dx%-4d %7d %3d %9.2f %9.2f %9.2f %9.2f  %+8.2f %+8.2f %+7.2f\n", s.heads, s.kv_heads, s.head_dim, ctx, rows, f,
                    f2, c, r, 100 * (c / fm - 1), 100 * (r / fm - 1), 100 * (f2 / f - 1));
        std::fflush(stdout);
      }
}

void bench_four_chains(backend::Device& dev, backend::Stream& st) {
  std::printf("\n== the engine's compensated dot against plain dot products (class, B = 1), in turns ==\n");
  for (const AttnShape& s : kShapes)
    for (int ctx : {48, 1024, 4096}) {
      Setup u = make(s, ctx, 1);
      std::vector<double> a, b;
      for (int round = 0; round < (quick() ? 2 : 16); ++round) {
        const bool first = round % 2 == 0;
        const double x = time_us(dev, st, u.iters, u.layers, *u.rig, first ? Build::kClass : Build::kFourChains, 1, u.kvb);
        const double y = time_us(dev, st, u.iters, u.layers, *u.rig, first ? Build::kFourChains : Build::kClass, 1, u.kvb);
        if (round == 0) continue;  // warm-up
        a.push_back(first ? x : y);
        b.push_back(first ? y : x);
      }
      std::printf("%2dx%dx%-4d keys %5d: compensated %.2f us, plain %.2f us; compensated costs %+.2f %%\n", s.heads, s.kv_heads, s.head_dim, ctx, median(a),
                  median(b), 100 * (median(a) / median(b) - 1));
      std::fflush(stdout);
    }
}

void bench_depth(backend::Device& dev, backend::Stream& st) {
  std::printf("\n== what the engine runs: us a layer, KV read GB/s, and the budget (KV bytes at 600 GB/s + 5.5 us a launch) ==\n%-10s %7s %3s %10s %9s %10s\n", "shape", "keys", "B", "us", "GB/s", "budget us");
  for (const AttnShape& s : kShapes)
    for (int rows : {1, 4, 16})
      for (int ctx : {48, 256, 1024, 2048, 4096, 8192, 32768, 40960}) {
        if (!rows_wanted(rows) || static_cast<size_t>(ctx) * static_cast<size_t>(rows) > 140000) continue;
        Setup u = make(s, ctx, rows);
        std::vector<double> t;
        for (int i = 0; i < (quick() ? 1 : 7); ++i) t.push_back(time_us(dev, st, u.iters, u.layers, *u.rig, Build::kAuto, rows, u.kvb));
        const double us = median(t);
        std::printf("%2dx%dx%-4d %7d %3d %10.2f %9.1f %10.2f\n", s.heads, s.kv_heads, s.head_dim, ctx, rows, us,
                    static_cast<double>(u.bytes) / us * 1e-3, static_cast<double>(u.bytes) / 600e3 + (ctx > kAttnChunk ? 11.0 : 5.5));
        std::fflush(stdout);
      }
  // The launch alone: no live row.
  for (const AttnShape& s : kShapes) {
    Setup u = make(s, 48, 1);
    u.rig->upload_rows({Row{}});
    std::vector<double> t;
    for (int i = 0; i < (quick() ? 1 : 7); ++i) t.push_back(time_us(dev, st, 1024, u.layers, *u.rig, Build::kAuto, 1, 1024));
    std::printf("%2dx%dx%-4d launch with no live row: %.2f us\n", s.heads, s.kv_heads, s.head_dim, median(t));
  }
}

void bench_chunks(backend::Device& dev, backend::Stream& st) {
  std::printf("\n== keys a workgroup, us a layer ==\n");
  for (const AttnShape& s : kShapes)
    for (int ctx : {1024, 4096, 32768})
      for (int chunk : {256, 512, 1024, 2048, 4096}) {
        Setup u = make(s, ctx, 1);
        u.rig->opt.chunk = chunk;
        std::vector<double> t;
        for (int i = 0; i < (quick() ? 1 : 5); ++i) t.push_back(time_us(dev, st, u.iters, u.layers, *u.rig, Build::kClass, 1, u.kvb));
        std::printf("%2dx%dx%-4d keys %6d chunk %5d: %9.2f\n", s.heads, s.kv_heads, s.head_dim, ctx, chunk, median(t));
        std::fflush(stdout);
      }
}

}  // namespace

int main(int argc, char** argv) {
  Machine& m = machine();
  for (const AttnShape& a : kAll) {
    const std::string name = std::to_string(a.heads) + "x" + std::to_string(a.kv_heads) + "x" + std::to_string(a.head_dim);
    bool want = true;
    for (int i = 1; i < argc; ++i)
      if (std::strchr(argv[i], 'x')) want = name == argv[i];
    if (want) kShapes.push_back(a);
  }
  int ran = 0;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "gate")) { bench_gate(*m.dev, *m.st); ++ran; }
    if (!std::strcmp(argv[i], "four_chains")) { bench_four_chains(*m.dev, *m.st); ++ran; }
    if (!std::strcmp(argv[i], "depth")) { bench_depth(*m.dev, *m.st); ++ran; }
    if (!std::strcmp(argv[i], "chunks")) { bench_chunks(*m.dev, *m.st); ++ran; }
  }
  if (ran == 0 || kShapes.empty()) {
    std::fprintf(stderr, "nothing selected: [shape] gate | depth | chunks | four_chains\n");
    return 1;
  }
  return 0;
}
