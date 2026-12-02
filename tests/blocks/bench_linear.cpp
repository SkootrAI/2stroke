// Timing of the linear blocks and the 2 % gate (a block is within 2 % of its build for one exact size), on the first visible device:
//
//   twostroke_bench_blocks_linear [gate | tiles | decode-low | decode-high | prefill | small | nvfp4-gate | nvfp4]...     (default: gate)
//
// gate     every block, run-time sizes against the build with constants, at the sizes of Qwen3-8B and the 27B.
// tiles    the GEMM's tile variants.
// decode-low, decode-high  GB/s per shape at batch 1 to 4 and at 8 and 16, and what it makes of one decode step of 8B.
// prefill  TFLOP/s of the GEMM per shape and chunk, and what it makes of a prefill chunk.
// small    norm, embed and the two core kernels.
// memory   reads alone: the decode kernel's order of a matrix against others, by matrix size, waves in flight and footprint.
// splits   the decode kernel with other lanes a row and K splits, per shape, at 1 and 4 rows.
// steady   one decode shape for about 3 s, GB/s each 0.2 s (for the memory clock, read beside it).
// nvfp4-gate  the NVFP4 kernels, run-time sizes against constants, at the sizes of Qwen3-8B.
// nvfp4-cuts   the NVFP4 decode kernel by K split and by where its waves start.
// nvfp4-table  the NVFP4 GEMM by its expansion of the weights and token rows; nvfp4-table-gate the 2 % gate of the copies.
// nvfp4-waves  the NVFP4 decode kernel by waves a SIMD, at 1, 2 and 4 rows.
// nvfp4    GB/s and TFLOP/s of the NVFP4 kernels, the decode kernel against the batch tile, and what 8B makes of it.
//
// Run one mode per process (each is well under 3 minutes). One device arena and one pinned buffer for the whole process;
// all large data is made on the device and nothing large crosses the host link.
//
// Weights rotate over at least 1 GiB of distinct matrices, so a call reads memory and not the cache. The two builds
// of a pair run in turn (A B B A ...), and the table shows the median and the spread (quartiles) of each.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "backend/backend.h"
#include "blocks/embed.h"
#include "blocks/gemm_bf16.h"
#include "blocks/decode_copies.h"
#include "blocks/head.h"
#include "blocks/norm.h"
#include "blocks/nvfp4.h"
#include "blocks/nvfp4_table.h"
#include "blocks/nvfp4_format.h"
#include "blocks/rows.h"
#include "blocks/step_end.h"
#include "device_trace.h"
#include "linear_fixed.h"
#include "read_patterns.h"
#include "speed_gate.h"

using namespace ts;
using namespace ts::backend;
using namespace ts::blocks;
namespace kd = ts::kernels::dense;
using kd::DType;

namespace {

void must(const Status& s) {
  if (!s.is_ok()) {
    std::fprintf(stderr, "%s\n", s.to_string().c_str());
    std::exit(1);
  }
}
template <typename T>
T must(Result<T> r) {
  must(r.status());
  return std::move(*r);
}

// Only labels with $TWOSTROKE_BENCH_FILTER in them, so that a process stays short and does one kind of thing.
bool wanted(const std::string& label) {
  const char* f = std::getenv("TWOSTROKE_BENCH_FILTER");
  return !f || !*f || label.find(f) != std::string::npos;
}

using Fn = std::function<Status(int)>;

struct Stats {
  double med = 0, q1 = 0, q3 = 0;
  double spread() const { return (q3 - q1) / med * 100; }
};
Stats stats(std::vector<double> t) {
  std::sort(t.begin(), t.end());
  return Stats{t[t.size() / 2], t[t.size() / 4], t[t.size() * 3 / 4]};
}

// Device memory of the arena, valid until the next Rig::reset().
struct Mem {
  void* p = nullptr;
  void* data() const { return p; }
  template <typename T>
  T* as() const { return static_cast<T*>(p); }
};

struct Rig {
  static constexpr size_t kArena = size_t{4} << 30, kPinned = size_t{1} << 20;
  std::unique_ptr<Backend> backend;
  std::unique_ptr<blocks_test::TracedDevice> traced;
  Device* dev = nullptr;
  std::unique_ptr<Stream> s;
  std::unique_ptr<Event> e0, e1;
  Buffer arena, pinned;
  size_t used = 0;

  Rig() {
    backend = must(create_default_backend());
    traced = std::make_unique<blocks_test::TracedDevice>(must(backend->open_device(0)));
    dev = traced->dev.get();
    s = must(dev->create_stream());
    e0 = must(dev->create_event(true));
    e1 = must(dev->create_event(true));
    arena = must(dev->alloc(kArena));
    pinned = must(dev->alloc(kPinned, MemoryKind::kHostPinned));
  }
  void reset() {
    must(s->synchronize());
    used = 0;
  }
  Mem alloc(size_t bytes) {
    const size_t off = used;
    used = (used + bytes + 511) / 256 * 256;
    if (used > kArena) must(out_of_range("the bench arena is too small"));
    return Mem{arena.as<uint8_t>() + off};
  }
  void put(const Mem& m, const void* src, size_t bytes) {
    if (bytes > kPinned) must(out_of_range("the bench's pinned buffer is too small"));
    must(s->synchronize());
    std::memcpy(pinned.data(), src, bytes);
    must(dev->copy_to_device_async(arena, static_cast<size_t>(m.as<uint8_t>() - arena.as<uint8_t>()), pinned.data(), bytes, *s));
    must(s->synchronize());
  }
  Mem random(size_t count, uint64_t seed, float lim) {
    Mem b = alloc(count * 2);
    must(kd::fill_random(*s, b.data(), DType::kBF16, count, seed, -lim, lim));
    must(s->synchronize());
    return b;
  }
  // us per call of `calls` calls queued back to back.
  double once(int calls, const Fn& fn) {
    must(e0->record(*s));
    for (int i = 0; i < calls; ++i) must(fn(i));
    must(e1->record(*s));
    must(e1->synchronize());
    return must(e1->elapsed_ms_since(*e0)) * 1000.0 / calls;
  }
  int calls_for(const Fn& fn, double ms) {
    once(2, fn);
    const double us = once(4, fn);
    return std::max(4, std::min(4000, static_cast<int>(ms * 1000 / us)));
  }
  Stats time(const Fn& fn, double ms = 25, int reps = 9) {
    const int c = calls_for(fn, ms);
    std::vector<double> t;
    for (int i = 0; i < reps; ++i) t.push_back(once(c, fn));
    return stats(t);
  }
  // Two builds in turn; speed_gate.h has the rule. Every reading is printed.
  int misses = 0;
  void pair(const char* what, const Fn& a, const Fn& b, double ms = 25, int reps = 24) {
    if (!wanted(what)) return;
    const blocks_test::GateReading first = pair_once(what, a, b, ms, reps);
    std::vector<double> got = {first.ratio};
    if (blocks_test::gate_repeats(first))
      for (int i = 0; i < 2; ++i) got.push_back(pair_once(what, a, b, ms, reps).ratio);
    const double r = blocks_test::gate_ratio(got);
    if (got.size() > 1) std::printf("%-44s median of three %+.2f %%\n", what, (r - 1) * 100);
    const blocks_test::GateVerdict v = blocks_test::gate_verdict(r);
    misses += v != blocks_test::GateVerdict::kOk;
    std::printf("%-44s %s\n", what, blocks_test::gate_name(v));
    std::fflush(stdout);
  }
  blocks_test::GateReading pair_once(const char* what, const Fn& a, const Fn& b, double ms, int reps) {
    const int c = calls_for(a, ms);
    once(c, b);
    std::vector<double> ta, tb, ratio;
    for (int i = 0; i < reps; ++i) {
      double x, y;
      if (i & 1) {
        y = once(c, b);
        x = once(c, a);
      } else {
        x = once(c, a);
        y = once(c, b);
      }
      ta.push_back(x);
      tb.push_back(y);
      ratio.push_back(x / y);
    }
    const Stats sa = stats(ta), sb = stats(tb), r = stats(ratio);
    std::printf("%-44s %10.2f us (%.1f %%) %10.2f us (%.1f %%)  %+6.2f %%\n", what, sa.med, sa.spread(), sb.med, sb.spread(), (r.med - 1) * 100);
    return {r.med, sa.spread(), sb.spread()};
  }
};

struct Shape {
  const char* name;
  int n, k;
  bool glu, res, f32;
};

const Shape k8B[] = {{"8B q/k/v stacked 6144 x 4096", 6144, 4096, false, false, false},
                     {"8B o 4096 x 4096 + residual", 4096, 4096, false, true, false},
                     {"8B gate, up 12288 x 4096 SwiGLU", 12288, 4096, true, false, false},
                     {"8B down 4096 x 12288 + residual", 4096, 12288, false, true, false}};
const Shape k27B[] = {{"27B q/k/v stacked 8192 x 5120", 8192, 5120, false, false, false},
                      {"27B gate, up 17408 x 5120 SwiGLU", 17408, 5120, true, false, false},
                      {"27B down 5120 x 17408 + residual", 5120, 17408, false, true, false}};
// Narrow matrices, of a model of 1,024 channels.
const Shape k06B[] = {{"0.6B q/k/v stacked 4096 x 1024", 4096, 1024, false, false, false},
                      {"0.6B o 1024 x 2048 + residual", 1024, 2048, false, true, false},
                      {"0.6B gate, up 3072 x 1024 SwiGLU", 3072, 1024, true, false, false},
                      {"0.6B down 1024 x 3072 + residual", 1024, 3072, false, true, false}};
const Shape kHead06 = {"0.6B head 151669 x 1024, f32", 151669, 1024, false, false, true};
const Shape kHead = {"8B head 151669 x 4096, f32", 151669, 4096, false, false, true};

// The matrices of one shape, enough copies for `bytes` of distinct weights, and its vectors.
struct Set {
  Shape sh;
  std::vector<Mem> w, u;
  Mem x, y, r;
  Set(Rig& g, const Shape& shape, int m, size_t bytes = size_t{1} << 30) : sh(shape) {
    g.reset();
    const size_t e = static_cast<size_t>(sh.n) * sh.k;
    const size_t per = e * 2 * (sh.glu ? 2 : 1);
    const int copies = static_cast<int>(std::max<size_t>(1, (bytes + per - 1) / per));
    for (int i = 0; i < copies; ++i) {
      w.push_back(g.random(e, 10 + i, 0.1f));
      if (sh.glu) u.push_back(g.random(e, 50 + i, 0.1f));
    }
    x = g.random(static_cast<size_t>(m) * sh.k, 3, 1.0f);
    y = g.alloc(static_cast<size_t>(m) * sh.n * 4);
    r = g.random(static_cast<size_t>(m) * sh.n, 4, 1.0f);
  }
  size_t bytes_per_call() const { return static_cast<size_t>(sh.n) * sh.k * 2 * (sh.glu ? 2 : 1); }
  kd::GemvArgs gemv(int i, int b) const {
    const size_t c = static_cast<size_t>(i) % w.size();
    kd::GemvArgs v;
    v.w.type = kd::WeightType::kBF16;
    v.w.n = sh.n;
    v.w.k = sh.k;
    v.w.data = w[c].data();
    if (sh.glu) {
      v.w_up = v.w;
      v.w_up.data = u[c].data();
      v.ep.glu = kd::GluKind::kSilu;
    }
    v.x = x.data();
    v.x_type = DType::kBF16;
    v.ldx = sh.k;
    v.batch = b;
    v.y = y.data();
    v.y_type = sh.f32 ? DType::kF32 : DType::kBF16;
    v.ldy = sh.n;
    if (sh.res) v.ep.residual = r.data();
    v.ep.ld_aux = sh.n;
    return v;
  }
  GemmBf16Args gemm(int i, int m) const {
    const size_t c = static_cast<size_t>(i) % w.size();
    GemmBf16Args a;
    a.w = w[c].as<uint16_t>();
    if (sh.glu) a.w_up = u[c].as<uint16_t>();
    a.n = sh.n;
    a.k = sh.k;
    a.x = x.as<uint16_t>();
    a.ldx = sh.k;
    a.m = m;
    a.y = y.data();
    a.ldy = sh.n;
    if (sh.f32) a.y_type = DType::kF32;
    if (sh.res) a.residual = r.data();
    a.ld_residual = sh.n;
    return a;
  }
  double flop(int m) const { return 2.0 * sh.n * sh.k * (sh.glu ? 2 : 1) * m; }
};

struct Small {
  Mem table, x, h, gain, ids, rows, seq, err;
  int H, T;
  Small(Rig& g, int width, int t) : H(width), T(t) {
    g.reset();
    table = g.random(static_cast<size_t>(60000) * H, 1, 0.1f);
    x = g.random(static_cast<size_t>(T) * H, 2, 1.0f);
    h = g.alloc(static_cast<size_t>(T) * H * 2);
    gain = g.random(H, 3, 1.0f);
    std::vector<int32_t> a(T), b(T), c(T, 0);
    for (int i = 0; i < T; ++i) {
      a[i] = (i * 7919) % 60000;
      b[i] = i % 16;
    }
    ids = g.alloc(T * 4);
    rows = g.alloc(T * 4);
    seq = g.alloc(T * 4);
    err = g.alloc(256);
    g.put(ids, a.data(), T * 4);
    g.put(rows, b.data(), T * 4);
    g.put(seq, c.data(), T * 4);
    g.put(err, std::vector<uint8_t>(256, 0).data(), 256);
  }
  StepView step(int t) const {
    StepView v;
    v.tokens = t;
    v.input_ids = ids.as<int32_t>();
    v.tok_row = rows.as<int32_t>();
    v.row_seq = seq.as<int32_t>();
    return v;
  }
  SeqView seqs() const { return SeqView{nullptr, err.as<uint32_t>(), 16}; }
  EmbedArgs embed(int t) const {
    EmbedArgs e;
    e.table = table.as<uint16_t>();
    e.table_rows = 60000;
    e.width = H;
    e.step = step(t);
    e.seqs = seqs();
    e.x = h.data();
    e.ldx = H;
    return e;
  }
  NormArgs norm(int t) const {
    NormArgs n;
    n.x = x.data();
    n.ldx = H;
    n.gain = gain.as<uint16_t>();
    n.width = H;
    n.eps = 1e-6f;
    n.step = step(t);
    n.seqs = seqs();
    n.h = h.as<uint16_t>();
    n.ldh = H;
    return n;
  }
};

std::string lab(const char* fmt, const char* a, int b) {
  char t[128];
  std::snprintf(t, sizeof t, fmt, a, b);
  return t;
}

void gate(Rig& g) {
  std::printf("%-44s %24s %24s  run-time over fixed\n", "block", "run-time sizes (spread)", "constants (spread)");
  for (int H : {4096, 5120}) {
    if (!wanted(lab("%s H %d", "embed", H)) && !wanted(lab("%s H %d", "norm", H)) && std::getenv("TWOSTROKE_BENCH_FILTER")) continue;
    Small m(g, H, 2048);
    for (int t : {1, 16, 2048}) {
      const EmbedArgs e = m.embed(t);
      g.pair(lab("%s H %d", "embed", H).append(", T ").append(std::to_string(t)).c_str(), [&](int) { return embed(*g.s, e); },
             [&](int) { return blocks_fixed::embed(*g.s, e); });
      const NormArgs n = m.norm(t);
      g.pair(lab("%s H %d", "norm", H).append(", T ").append(std::to_string(t)).c_str(), [&](int) { return rmsnorm(*g.s, n); },
             [&](int) { return blocks_fixed::rmsnorm(*g.s, n); });
    }
  }
  std::vector<Shape> all(std::begin(k8B), std::end(k8B));
  all.insert(all.end(), std::begin(k27B), std::end(k27B));
  for (const Shape& sh : all) {
    bool any = false;
    for (const char* k : {", decode 1", ", decode 4", ", gemm 16", ", gemm 2048"}) any = any || wanted(std::string(sh.name) + k);
    if (!any) continue;
    Set st(g, sh, 2048);
    for (int b : {1, 4})
      g.pair(lab("%s, decode %d", sh.name, b).c_str(), [&](int i) { return decode(*g.s, st.gemv(i, b)); },
             [&](int i) { return blocks_fixed::gemv(*g.s, st.gemv(i, b)); }, 20, 16);
    for (int m : {16, 2048})
      g.pair(lab("%s, gemm %d", sh.name, m).c_str(), [&](int i) { return gemm_bf16(*g.s, st.gemm(i, m)); },
             [&](int i) { return blocks_fixed::gemm(*g.s, st.gemm(i, m)); }, 30, 16);
  }
  // The narrow shapes have fixed decode builds only for the cuts of decode_split.h: rows where the device takes them.
  std::vector<Shape> narrow(std::begin(k06B), std::end(k06B));
  narrow.push_back(kHead06);
  for (const Shape& sh : narrow) {
    if (!wanted(std::string(sh.name) + ", decode 1") && !wanted(std::string(sh.name) + ", decode 4")) continue;
    Set st(g, sh, 16);
    if (!decode_config(*g.s, st.gemv(0, 1)).ksplit) continue;
    for (int b : {1, 4})
      g.pair(lab("%s, decode %d", sh.name, b).c_str(), [&](int i) { return decode(*g.s, st.gemv(i, b)); },
             [&](int i) { return blocks_fixed::gemv(*g.s, st.gemv(i, b)); }, 20, 16);
  }
  if (!wanted(kHead.name) && !wanted(std::string(kHead.name) + ", decode 1") && !wanted(std::string(kHead.name) + ", gemm 16")) return;
  Set st(g, kHead, 16);
  for (int b : {1, 4})
    g.pair(lab("%s, decode %d", kHead.name, b).c_str(), [&](int i) { return decode(*g.s, st.gemv(i, b)); },
           [&](int i) { return blocks_fixed::gemv(*g.s, st.gemv(i, b)); }, 20, 16);
  g.pair(lab("%s, gemm %d", kHead.name, 16).c_str(), [&](int i) { return gemm_bf16(*g.s, st.gemm(i, 16)); },
         [&](int i) { return blocks_fixed::gemm(*g.s, st.gemm(i, 16)); }, 20, 16);
}

void tiles(Rig& g) {
  std::printf("GEMM tiles, m = 2048, TFLOP/s (median)\n%-40s  K32 2buf n-first  m-first   K64 1buf n-first  m-first\n", "shape");
  std::vector<Shape> all(std::begin(k8B), std::end(k8B));
  all.insert(all.end(), std::begin(k27B), std::end(k27B));
  for (const Shape& sh : all) {
    Set st(g, sh, 2048);
    std::printf("%-40s", sh.name);
    for (int v : {0, 1})
      for (int mf : {0, 1}) {
        const Stats t = g.time([&](int i) { return blocks_fixed::gemm_variant(*g.s, st.gemm(i, 2048), v, mf); }, 50, 5);
        std::printf(" %10.1f", st.flop(2048) / t.med * 1e-6);
      }
    std::printf("\n");
    std::fflush(stdout);
  }
  all.push_back(kHead);
  std::printf("batch tiles, us: decode kernel, then big tile, K128, K64 1 buf, K64 2 buf\n");
  for (const Shape& sh : all) {
    Set st(g, sh, 16);
    for (int m : {1, 2, 4, 8, 16}) {
      std::printf("%-40s m %2d:", sh.name, m);
      std::printf(" %8.1f", g.time([&](int i) { return decode(*g.s, st.gemv(i, m)); }, 15, 5).med);
      for (int v : {1, 2, 3, 4})
        std::printf(" %8.1f", g.time([&](int i) { return blocks_fixed::gemm_variant(*g.s, st.gemm(i, m), v, -1); }, 15, 5).med);
      std::printf("\n");
      std::fflush(stdout);
    }
  }
}

// low: batches that take the decode kernel; else the GEMM's tile. One process does one of them.
void decode_speed(Rig& g, bool low) {
  std::printf("linear, 8B, automatic path (decode kernel up to %d rows), GB/s of weights (us)\n", kDecodeAutoTokens);
  const std::vector<int> batches = low ? std::vector<int>{1, 2, 4} : std::vector<int>{8, 16};
  std::vector<double> step(batches.size(), 0.0);
  size_t bytes = 0;
  std::vector<std::pair<Shape, int>> list;
  for (const Shape& sh : k8B) list.push_back({sh, 36});
  list.push_back({kHead, 1});
  for (const auto& it : list) {
    Set st(g, it.first, 16);
    std::printf("%-40s", it.first.name);
    for (size_t j = 0; j < batches.size(); ++j) {
      const int b = batches[j];
      const Stats t = g.time([&](int i) { return low ? decode(*g.s, st.gemv(i, b)) : gemm_bf16(*g.s, st.gemm(i, b)); });
      std::printf("  B %2d %5.0f (%8.1f)", b, st.bytes_per_call() / t.med * 1e-3, t.med);
      step[j] += it.second * t.med;
    }
    bytes += it.second * st.bytes_per_call();
    std::printf("\n");
    std::fflush(stdout);
  }
  Small m(g, 4096, 16);
  for (size_t j = 0; j < batches.size(); ++j) {
    const NormArgs n = m.norm(batches[j]);
    const EmbedArgs e = m.embed(batches[j]);
    step[j] += 73 * g.time([&](int) { return rmsnorm(*g.s, n); }).med + g.time([&](int) { return embed(*g.s, e); }).med;
    std::printf("8B linear work of one step, batch %2d: %.2f ms (%.2f GB), %.1f tok/s\n", batches[j], step[j] * 1e-3, bytes * 1e-9,
                batches[j] * 1e6 / step[j]);
  }
}

void prefill(Rig& g) {
  std::printf("GEMM, TFLOP/s (us)\n%-40s", "shape");
  const int ms[] = {17, 64, 128, 512, 2048};
  for (int m : ms) std::printf("        m %-8d", m);
  std::printf("\n");
  double chunk8 = 0, flop8 = 0;
  std::vector<Shape> all(std::begin(k8B), std::end(k8B));
  int idx = 0;
  for (const Shape& sh : all) {
    Set st(g, sh, 2048);
    std::printf("%-40s", sh.name);
    for (int m : ms) {
      const Stats t = g.time([&](int i) { return gemm_bf16(*g.s, st.gemm(i, m)); }, 40, 7);
      std::printf(" %5.1f (%9.1f)", st.flop(m) / t.med * 1e-6, t.med);
      if (m == 2048 && idx < 4) {
        chunk8 += 36 * t.med;
        flop8 += 36 * st.flop(m);
      }
    }
    ++idx;
    std::printf("\n");
    std::fflush(stdout);
  }
  Small m(g, 4096, 2048);
  const NormArgs n = m.norm(2048);
  const EmbedArgs e = m.embed(2048);
  const double nt = g.time([&](int) { return rmsnorm(*g.s, n); }).med, et = g.time([&](int) { return embed(*g.s, e); }).med;
  chunk8 += 72 * nt + et;
  std::printf("8B linear work of a 2,048-token chunk: %.1f ms, %.1f TFLOP/s, %.0f tok/s without attention; norm %.0f us, embed %.0f us\n",
              chunk8 * 1e-3, flop8 / chunk8 * 1e-6, 2048e6 / chunk8, nt, et);
}

struct Extent {
  const char* name;
  int rows, row_bytes;
};
// The sizes of the shapes above, as rows of bytes.
const Extent kExtents[] = {{"o 33.6 MB, 8 KB rows", 4096, 8192},    {"q/k/v 50 MB, 8 KB rows", 6144, 8192},   {"gate+up 201 MB, 8 KB rows", 24576, 8192},
                           {"down 101 MB, 24 KB rows", 4096, 24576}, {"head 1.24 GB, 8 KB rows", 151664, 8192}};

void memory(Rig& g) {
  for (const Extent& e : kExtents) {
    if (!wanted(e.name)) continue;
    const size_t bytes = static_cast<size_t>(e.rows) * e.row_bytes;
    const int copies = static_cast<int>(std::max<size_t>(1, ((size_t{1} << 30) + bytes - 1) / bytes));
    g.reset();
    std::vector<Mem> w;
    for (int i = 0; i < copies; ++i) w.push_back(g.random(bytes / 2, 10 + i, 0.1f));
    Mem sink = g.alloc(256);
    std::printf("%s, GB/s (us), columns: waves limited by 0, 16, 32, 60 KB of local memory a group\n", e.name);
    for (int p = 0; p < blocks_test::kReadPatterns; ++p) {
      std::printf("  %-26s", blocks_test::read_pattern_name(p));
      for (int pad : {0, 16, 32, 60}) {
        const Stats t = g.time([&](int i) {
          return blocks_test::read_matrix(*g.s, w[static_cast<size_t>(i) % w.size()].data(), e.rows, e.row_bytes, sink.as<uint32_t>(),
                                          static_cast<blocks_test::ReadPattern>(p), pad);
        }, 25, 5);
        std::printf("  %6.1f (%8.1f)", static_cast<double>(bytes) / t.med * 1e-3, t.med);
      }
      std::printf("\n");
      std::fflush(stdout);
    }
    // the same bytes over and over: two matrices at most (behind the caches), against all copies
    for (int few : {2, 4}) {
      if (few >= copies) continue;
      const Stats t = g.time([&](int i) {
        return blocks_test::read_matrix(*g.s, w[static_cast<size_t>(i % few)].data(), e.rows, e.row_bytes, sink.as<uint32_t>(), blocks_test::kRows, 0);
      }, 25, 5);
      std::printf("  rows, only %d matrices in turn  %6.1f (%8.1f)\n", few, static_cast<double>(bytes) / t.med * 1e-3, t.med);
    }
    // launches that read an eighth: what a launch costs whatever it reads
    const Stats t = g.time([&](int i) {
      return blocks_test::read_matrix(*g.s, w[static_cast<size_t>(i) % w.size()].data(), e.rows / 64 * 8, e.row_bytes, sink.as<uint32_t>(), blocks_test::kRows, 0);
    }, 25, 5);
    std::printf("  rows, an eighth of the matrix  %6.1f (%8.1f)\n", static_cast<double>(e.rows / 64 * 8) * e.row_bytes / t.med * 1e-3, t.med);
    std::fflush(stdout);
  }
}

void splits(Rig& g) {
  std::vector<Shape> all(std::begin(k8B), std::end(k8B));
  all.insert(all.end(), std::begin(k27B), std::end(k27B));
  all.insert(all.end(), std::begin(k06B), std::end(k06B));
  all.push_back(kHead06);
  all.push_back(kHead);
  for (const Shape& sh : all) {
    if (!wanted(sh.name)) continue;
    Set st(g, sh, 16);
    for (int b : {1, 4}) {
      const Stats own = g.time([&](int i) { return kd::gemv(*g.s, st.gemv(i, b)); }, 25, 5), eng = g.time([&](int i) { return decode(*g.s, st.gemv(i, b)); }, 25, 5);
      std::printf("%s, %d rows: GB/s, the kernel's own cut %.1f, the engine's %.1f; by K split 1 2 4 8\n", sh.name, b, st.bytes_per_call() / own.med * 1e-3,
                  st.bytes_per_call() / eng.med * 1e-3);
      for (int lpr : {8, 16, 32}) {
        std::printf("  lanes a row %2d", lpr);
        for (int ks : {1, 2, 4, 8}) {
          kd::GemvConfig c;
          c.lanes_per_row = lpr;
          c.ksplit = ks;
          if (!kd::gemv(*g.s, st.gemv(0, b), c).is_ok()) {
            std::printf("       -");
            continue;
          }
          const Stats t = g.time([&](int i) { return kd::gemv(*g.s, st.gemv(i, b), c); }, 25, 5);
          std::printf("  %6.1f", st.bytes_per_call() / t.med * 1e-3);
        }
        std::printf("\n");
        std::fflush(stdout);
      }
    }
  }
}

void steady(Rig& g) {
  for (const Shape& sh : {k8B[1], kHead}) {
    if (!wanted(sh.name)) continue;
    Set st(g, sh, 16);
    const Fn fn = [&](int i) { return decode(*g.s, st.gemv(i, 1)); };
    const int c = g.calls_for(fn, 200);
    std::printf("%s, GB/s in turn of 0.2 s:", sh.name);
    for (int i = 0; i < 15; ++i) std::printf(" %.0f", st.bytes_per_call() / g.once(c, fn) * 1e-3);
    std::printf("\n");
    std::fflush(stdout);
  }
}

void small(Rig& g) {
  for (int H : {1024, 4096, 5120}) {
    Small m(g, H, 2048);
    for (int t : {1, 2, 16, 2048}) {
      const NormArgs n = m.norm(t);
      const EmbedArgs e = m.embed(t);
      std::printf("H %d, T %4d: norm %8.2f us, embed %8.2f us\n", H, t, g.time([&](int) { return rmsnorm(*g.s, n); }).med,
                  g.time([&](int) { return embed(*g.s, e); }).med);
    }
  }
  Small m(g, 1024, 64);
  Mem buf = g.alloc(4096);
  g.put(buf, std::vector<uint8_t>(4096, 0).data(), 4096);
  int32_t* d = buf.as<int32_t>();
  std::printf("gather %.2f us, step_end %.2f us\n", g.time([&](int) { return gather_inputs(*g.s, 16, m.seq.as<int32_t>(), d, d + 64); }).med,
              g.time([&](int) { return step_end(*g.s, 16, m.seq.as<int32_t>(), d, d + 64, d + 128, d + 192, d + 256); }).med);
}

// NVFP4 matrices: random codes; every scale byte is 0x38 (1.0), which is legal; no branch of the kernels
// depends on a value.
struct NvSet {
  Shape sh;
  std::vector<Nvfp4Args> calls;
  NvSet(Rig& g, const Shape& shape, int m, size_t bytes = size_t{1} << 30) : sh(shape) {
    g.reset();
    const size_t cb = nvfp4::code_bytes(sh.n, sh.k), sb = nvfp4::scale_bytes(sh.n, sh.k);
    const size_t per = (cb + sb) * (sh.glu ? 2 : 1);
    const int copies = static_cast<int>(std::max<size_t>(1, (bytes + per - 1) / per));
    const Mem x = g.random(static_cast<size_t>(m) * sh.k, 3, 1.0f), y = g.alloc(static_cast<size_t>(m) * sh.n * 4),
              r = g.random(static_cast<size_t>(m) * sh.n, 4, 1.0f);
    const auto matrix = [&](uint64_t seed) {
      MatrixDesc d;
      d.n = sh.n;
      d.k = sh.k;
      d.format = MatrixFormat::kNVFP4;
      Mem c = g.alloc(cb), s = g.alloc(sb);
      must(kd::fill_random_bytes(*g.s, c.data(), cb, seed));
      must(g.dev->fill_bytes_async(g.arena, static_cast<size_t>(s.as<uint8_t>() - g.arena.as<uint8_t>()), 0x38, sb, *g.s));
      must(g.s->synchronize());
      d.data = c.data();
      d.scales = s.data();
      d.num_segments = 1;
      d.segments[0] = ScaleSegment{0, sh.n, 1, 1e-4f};
      return d;
    };
    for (int i = 0; i < copies; ++i) {
      Nvfp4Args a;
      a.w = matrix(10 + i);
      if (sh.glu) a.w_up = matrix(60 + i);
      a.glu = sh.glu;
      a.x = x.as<uint16_t>();
      a.ldx = sh.k;
      a.y = y.data();
      a.ldy = sh.n;
      if (sh.res) a.residual = r.data();
      a.ld_residual = sh.n;
      calls.push_back(a);
    }
  }
  Nvfp4Args call(int i, int m) const {
    Nvfp4Args a = calls[static_cast<size_t>(i) % calls.size()];
    a.tokens = m;
    return a;
  }
  size_t bytes_per_call() const { return (nvfp4::code_bytes(sh.n, sh.k) + nvfp4::scale_bytes(sh.n, sh.k)) * (sh.glu ? 2 : 1); }
  double flop(int m) const { return 2.0 * sh.n * sh.k * (sh.glu ? 2 : 1) * m; }
};

void nvfp4_gate(Rig& g) {
  std::printf("%-44s %24s %24s  run-time over fixed\n", "NVFP4 block", "run-time sizes (spread)", "constants (spread)");
  for (const Shape& sh : k8B) {
    NvSet st(g, sh, 2048);
    for (int b : {1, 2, 3, 4}) {
      // Where there are several builds with constants, the fastest of them is the baseline.
      int best = 0;
      if (sh.glu && b == 1 && wanted(lab("%s, decode %d", sh.name, b))) {
        double least = 0;
        for (int v = 0; v < blocks_fixed::nvfp4_variants(); ++v) {
          const Stats t = g.time([&](int i) { return blocks_fixed::nvfp4_gemv(*g.s, st.call(i, b), v); });
          std::printf("  %s, decode %d, constants as: %-40s %8.2f us (%.1f %%)\n", sh.name, b, blocks_fixed::nvfp4_variant_name(v), t.med, t.spread());
          if (v == 0 || t.med < least) least = t.med, best = v;
        }
      }
      g.pair(lab("%s, decode %d", sh.name, b).c_str(), [&](int i) { return nvfp4_gemv(*g.s, st.call(i, b)); },
             [&](int i) { return blocks_fixed::nvfp4_gemv(*g.s, st.call(i, b), best); });
    }
    for (int m : {16, 2048})
      g.pair(lab("%s, gemm %d", sh.name, m).c_str(), [&](int i) { return nvfp4_gemm(*g.s, st.call(i, m)); },
             [&](int i) { return blocks_fixed::nvfp4_gemm(*g.s, st.call(i, m)); }, 40, 16);
  }
}

// The decode kernel by waves a SIMD, every shape, in turns; "engine" is what nvfp4_gemv() runs. One shape a process
// (TWOSTROKE_BENCH_FILTER). The lines that start with "waves" are for the script that chooses. Then every K split, for 8 and 12 waves (its
// sums are in another order: only a measurement).
void nvfp4_waves_sweep(Rig& g) {
  for (const Shape& sh : k8B) {
    if (!wanted(sh.name)) continue;
    NvSet st(g, sh, 16);
    for (int b : {1, 2, 4}) {
      std::vector<int> ws = {0};  // 0: the engine's
      ws.insert(ws.end(), std::begin(blocks_fixed::kNvfp4Waves), std::end(blocks_fixed::kNvfp4Waves));
      const auto call = [&](int w) -> Fn {
        return [&g, &st, w, b](int i) { return w ? blocks_fixed::nvfp4_gemv_waves(*g.s, st.call(i, b), w) : nvfp4_gemv(*g.s, st.call(i, b)); };
      };
      const int c = g.calls_for(call(0), 20);
      std::vector<std::vector<double>> t(ws.size());
      for (int w : ws) g.once(c, call(w));
      for (int round = 0; round < 12; ++round)
        for (size_t j = 0; j < ws.size(); ++j) {
          const size_t k = round % 2 ? ws.size() - 1 - j : j;
          t[k].push_back(g.once(c, call(ws[k])));
        }
      for (size_t k = 0; k < ws.size(); ++k) {
        const Stats s = stats(t[k]);
        std::printf("waves %s rows %d %s %.2f us spread %.1f %%\n", sh.name, b, ws[k] ? std::to_string(ws[k]).c_str() : "engine", s.med, s.spread());
      }
      for (int w : {8, 12}) {
        std::printf("splits %s rows %d waves %d, us by K split 1 2 4 8:", sh.name, b, w);
        for (int sp = 0; sp <= (sh.glu ? 2 : 3); ++sp)
          std::printf(" %.2f", g.time([&](int i) { return blocks_fixed::nvfp4_gemv_waves(*g.s, st.call(i, b), w, sp); }, 20, 7).med);
        std::printf("\n");
      }
      std::fflush(stdout);
    }
  }
}

// The decode kernel by K split and by where the waves start, every shape, in turns, against what the engine runs. One shape a process
// (TWOSTROKE_BENCH_FILTER). The lines that start with "cut" are for the script that chooses.
void nvfp4_cuts(Rig& g) {
  std::vector<Shape> all(std::begin(k8B), std::end(k8B));
  all.insert(all.end(), std::begin(k06B), std::end(k06B));
  for (const Shape& sh : all) {
    if (!wanted(sh.name)) continue;
    NvSet st(g, sh, 16);
    for (int b : {1, 2, 4}) {
      struct Cut {
        int turned, split;  // turned -1: the engine
      };
      std::vector<Cut> cuts = {{-1, 0}};
      for (int turned : {0, 1})
        for (int sp = 0; sp <= (sh.glu ? 2 : 3); ++sp)
          if ((sh.k / 64) >> sp >= 2) cuts.push_back({turned, sp});
      const auto call = [&](const Cut& c) -> Fn {
        return [&g, &st, c, b](int i) {
          return c.turned < 0 ? nvfp4_gemv(*g.s, st.call(i, b)) : blocks_fixed::nvfp4_gemv_cut(*g.s, st.call(i, b), c.turned != 0, c.split);
        };
      };
      const int c = g.calls_for(call(cuts[0]), 20);
      std::vector<std::vector<double>> t(cuts.size());
      for (const Cut& x : cuts) g.once(c, call(x));
      for (int round = 0; round < 12; ++round)
        for (size_t j = 0; j < cuts.size(); ++j) {
          const size_t k = round % 2 ? cuts.size() - 1 - j : j;
          t[k].push_back(g.once(c, call(cuts[k])));
        }
      for (size_t k = 0; k < cuts.size(); ++k) {
        const Stats s = stats(t[k]);
        const std::string what = cuts[k].turned < 0 ? "engine" : std::string(cuts[k].turned ? "turned" : "straight") + "/" + std::to_string(1 << cuts[k].split);
        std::printf("cut %s rows %d %s %.2f us spread %.1f %% %.0f GB/s\n", sh.name, b, what.c_str(), s.med, s.spread(),
                    static_cast<double>(nvfp4::code_bytes(sh.n, sh.k) + nvfp4::scale_bytes(sh.n, sh.k)) * (sh.glu ? 2 : 1) / s.med * 1e-3);
      }
      std::fflush(stdout);
    }
  }
}

// The GEMM's two expansions of the weights, the second as a run-time build and as a copy where there is one, against what the engine
// runs, by token rows; and the BF16 GEMM of the same shape. The lines that start with "table" are for the script.
void nvfp4_table_ways(Rig& g) {
  std::vector<Shape> all(std::begin(k8B), std::end(k8B));
  all.insert(all.end(), std::begin(k06B), std::end(k06B));
  all.insert(all.end(), std::begin(k27B), std::end(k27B));
  for (const Shape& sh : all) {
    if (!wanted(sh.name)) continue;
    NvSet st(g, sh, 2048);
    for (int m : {17, 64, 128, 129, 256, 384, 512, 768, 1024, 1300, 2048}) {
      std::vector<std::pair<const char*, Fn>> ways = {{"engine", [&](int i) { return nvfp4_gemm(*g.s, st.call(i, m)); }},
                                                      {"plain", [&](int i) { return nvfp4_gemm_plain(*g.s, st.call(i, m)); }},
                                                      {"run-time", [&](int i) { return nvfp4_gemm_table(*g.s, st.call(i, m), false); }}};
      if (has_table_copy(st.call(0, m))) ways.push_back({"copy", [&](int i) { return nvfp4_gemm_table(*g.s, st.call(i, m), true); }});
      const int c = g.calls_for(ways[1].second, 20);
      std::vector<std::vector<double>> t(ways.size());
      for (int round = 0; round < 9; ++round)
        for (size_t j = 0; j < ways.size(); ++j) {
          const size_t k = round % 2 ? ways.size() - 1 - j : j;
          t[k].push_back(g.once(c, ways[k].second));
        }
      for (size_t k = 0; k < ways.size(); ++k) {
        const Stats s = stats(t[k]);
        std::printf("table %s m %d %s %.2f us spread %.1f %%\n", sh.name, m, ways[k].first, s.med, s.spread());
      }
      std::fflush(stdout);
    }
  }
}

// The 2 % gate of the copies, whatever the engine runs: they are for the devices that take them.
void nvfp4_table_gate(Rig& g) {
  for (const Shape& sh : k8B) {
    if (!wanted(sh.name)) continue;
    NvSet st(g, sh, 2048);
    for (int m : {64, 256, 2048})
      g.pair(lab("%s, table %d", sh.name, m).c_str(), [&](int i) { return nvfp4_gemm_table(*g.s, st.call(i, m), true); },
             [&](int i) { return blocks_fixed::nvfp4_gemm_table(*g.s, st.call(i, m)); }, 40, 16);
  }
}

void nvfp4_speed(Rig& g) {
  const int bs[] = {1, 2, 4, 8, 16};
  double step[5] = {};
  double chunk = 0, flop = 0;
  std::vector<Shape> all(std::begin(k8B), std::end(k8B));
  all.insert(all.end(), std::begin(k27B), std::end(k27B));
  int idx = 0;
  for (const Shape& sh : all) {
    NvSet st(g, sh, 2048);
    std::printf("%-40s", sh.name);
    for (int j = 0; j < 5; ++j) {
      const int b = bs[j];
      const double tile = g.time([&](int i) { return nvfp4_gemm(*g.s, st.call(i, b)); }, 15, 5).med;
      double best = tile;
      if (b <= kNvfp4GemvMax) {
        const double dec = g.time([&](int i) { return nvfp4_gemv(*g.s, st.call(i, b)); }, 15, 5).med;
        std::printf(" | B%d decode %.0f GB/s (%.1f us), tile %.0f (%.1f)", b, st.bytes_per_call() / dec * 1e-3, dec, st.bytes_per_call() / tile * 1e-3, tile);
        best = std::min(best, dec);
      } else {
        std::printf(" | B%d tile %.0f GB/s (%.1f us)", b, st.bytes_per_call() / tile * 1e-3, tile);
      }
      if (idx < 4) step[j] += 36 * best;
    }
    const double t = g.time([&](int i) { return nvfp4_gemm(*g.s, st.call(i, 2048)); }, 40, 7).med;
    std::printf(" | chunk 2048 %.1f TFLOP/s (%.0f us)\n", st.flop(2048) / t * 1e-6, t);
    std::fflush(stdout);
    if (idx < 4) {
      chunk += 36 * t;
      flop += 36 * st.flop(2048);
    }
    ++idx;
  }
  for (int j = 0; j < 5; ++j)
    std::printf("8B NVFP4 matrices of one step, batch %2d: %.2f ms (without the BF16 head, norms and attention)\n", bs[j], step[j] * 1e-3);
  std::printf("8B NVFP4 matrices of a 2,048-token chunk: %.1f ms, %.1f TFLOP/s\n", chunk * 1e-3, flop / chunk * 1e-6);
}

}  // namespace

int main(int argc, char** argv) {
  Rig g;
  std::printf("device %s\n", g.dev->info().arch.c_str());
  std::vector<std::string> modes(argv + 1, argv + argc);
  if (modes.empty()) modes.push_back("gate");
  for (const std::string& m : modes) {
    if (m == "gate") gate(g);
    else if (m == "tiles") tiles(g);
    else if (m == "decode-low") decode_speed(g, true);
    else if (m == "decode-high") decode_speed(g, false);
    else if (m == "prefill") prefill(g);
    else if (m == "small") small(g);
    else if (m == "memory") memory(g);
    else if (m == "splits") splits(g);
    else if (m == "steady") steady(g);
    else if (m == "nvfp4-gate") nvfp4_gate(g);
    else if (m == "nvfp4") nvfp4_speed(g);
    else if (m == "nvfp4-waves") nvfp4_waves_sweep(g);
    else if (m == "nvfp4-cuts") nvfp4_cuts(g);
    else if (m == "nvfp4-table") nvfp4_table_ways(g);
    else if (m == "nvfp4-table-gate") nvfp4_table_gate(g);
    else {
      std::fprintf(stderr, "unknown mode %s\n", m.c_str());
      return 2;
    }
  }
  if (g.misses) std::printf("%d MISS\n", g.misses);
  return g.misses ? 1 : 0;
}
