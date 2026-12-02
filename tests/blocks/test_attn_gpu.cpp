// The decode attention on the device against the FP64 reference, in two processes (test_attn_rig.h): the GPU binary
// writes <TWOSTROKE_ATTN_REC>/<test>.rec, the host binary of the same source reads them and checks. Every build of a
// shape (runtime sizes, compiled class, fixed size) runs every check.
#include <cmath>
#include <map>
#include <set>

#include "core/test.h"
#include "core/device_error.h"
#include "test_attn_rig.h"

namespace {

using namespace ts;
using namespace ts::attn_rig;
using Words = std::vector<uint16_t>;
constexpr bool kCheck = TS_ATTN_RECORD == 0;

struct File {
  FILE* f = nullptr;
  explicit File(const char* name) {
    const char* dir = std::getenv("TWOSTROKE_ATTN_REC");
    if (!dir && kCheck) SKIP("TWOSTROKE_ATTN_REC is not set");
    REQUIRE(dir != nullptr);  // a run that records nothing is a failure
    const std::string path = std::string(dir) + "/" + name + ".rec";
    f = std::fopen(path.c_str(), kCheck ? "rb" : "wb");
    REQUIRE(f != nullptr);
#if TS_ATTN_RECORD == 1
    (void)machine();  // the pinned buffer exists before any work
#endif
  }
  ~File() {
    if (!f) return;
    if (kCheck) {
      char c;
      CHECK_EQ(std::fread(&c, 1, 1, f), 0u);  // the whole record was used
    }
    std::fclose(f);
  }
};

const AttnShape kShapes[] = {{32, 8, 128}, {16, 8, 128}, {24, 4, 256}};
// The d = 256 shape has no compiled class: it shows that the runtime-size build is right for a shape of its own.
std::vector<Build> builds_of(const AttnShape& s) {
  if (s.head_dim == 256) return {Build::kRuntime};
  return {Build::kRuntime, Build::kClass, Build::kCopy, Build::kFixed};
}
Build best_of(const AttnShape& s) { return s.head_dim == 256 ? Build::kRuntime : Build::kClass; }
std::string name_of(const AttnShape& s, Build b) {
  return std::to_string(s.heads) + "x" + std::to_string(s.kv_heads) + "x" + std::to_string(s.head_dim) + " " + build_name(b);
}
int bucket(int keys) {
  int b = 1024;
  while (b < keys) b *= 2;
  return b;
}
bool all_sentinel(const Words& w, size_t from = 0) {
  return std::all_of(w.begin() + static_cast<long>(from), w.end(), [](uint16_t x) { return x == Rig::kSentinel; });
}

struct Stats {
  double over = 0;         // (|out - ref| - half a BF16 step) / rms of the head vector, every head
  double rel = 0;          // ||out - ref|| / ||ref||, the BF16 rounding included
  double same = 0, n = 0;  // outputs equal to the rounded reference
  double k_n = 0, k_fp64 = 0;  // K codes; how many differ from the exact value's code
  int q_wrong = 0;         // q codes (where recorded) that are not the recipe's
  int k_wrong = 0;         // K codes that are not the recipe's
  int k_unexplained = 0;   // K codes that differ from the exact value's by more than the derived bound allows
  bool v_equal = true;
  void print(const std::string& what) const {
    std::printf("%s: beyond the BF16 rounding %.2e, equal to the rounded reference %.3f %%, relative %.2e; q and K codes not the "
                "recipe's %d and %d, not FP64's %.4f %% (unexplained %d), V %s\n",
                what.c_str(), over, 100 * same / std::max(1.0, n), rel, q_wrong, k_wrong, 100 * k_fp64 / std::max(1.0, k_n),
                k_unexplained, v_equal ? "equal" : "DIFFERENT");
  }
  void check() const {
    CHECK(over < 5e-6);
    CHECK_EQ(q_wrong, 0);
    CHECK_EQ(k_wrong, 0);
    CHECK_EQ(k_unexplained, 0);
    CHECK(v_equal);
  }
};

void add_out(Stats& st, const Rig& rig, const uint16_t* out, const std::vector<double>& ref) {
  const int d = rig.shape.head_dim;
  double num = 0, den = 0;
  for (int h = 0; h < rig.shape.heads; ++h) {
    const size_t at = static_cast<size_t>(h) * static_cast<size_t>(d);
    double ss = 0;
    for (int j = 0; j < d; ++j) ss += ref[at + static_cast<size_t>(j)] * ref[at + static_cast<size_t>(j)];
    const double rms = std::sqrt(ss / d) + 1e-30;
    for (int j = 0; j < d; ++j) {
      const double r = ref[at + static_cast<size_t>(j)];
      const uint16_t w = out[at + static_cast<size_t>(j)];
      const double e = std::fabs(attn_ref::bf16_value(w) - r);
      st.over = std::max(st.over, std::isfinite(e) ? (e - 0.5 * attn_ref::bf16_ulp(r)) / rms : 1e9);
      st.same += w == attn_ref::to_bf16(r);
      st.n += 1;
      num += e * e;
      den += r * r;
    }
  }
  st.rel = std::max(st.rel, std::sqrt(num / den));
}

// What the checks expect of each row of a step.
struct Expect {
  bool out = true, kv = true, compare = true;
};

// Checks a step: every row's output and new K and V against the reference, nothing else of the pool or the tables
// changed. keep: the host's pool becomes the device's.
void check_step(Rig& rig, const Step& s, const std::vector<Row>& rows, const std::vector<Words>& qkv, int layer, bool keep, Stats& st,
                const std::vector<Expect>& expect = {}) {
  if (!kCheck) return;
  CHECK(s.table_same);
  const size_t n = rig.block_bytes / 2;
  const size_t d = static_cast<size_t>(rig.shape.head_dim);
  std::map<int, Words> old;  // what the changed blocks held
  for (size_t i = 0; i < s.changed.size(); ++i) {
    Words& o = old[s.changed[i]];
    const auto at = rig.pool.begin() + static_cast<long>(static_cast<size_t>(s.changed[i]) * n);
    o.assign(at, at + static_cast<long>(n));
  }
  // the pool as the device holds it, but only the groups a row may write
  std::map<int, Words> left;
  for (size_t i = 0; i < s.changed.size(); ++i) left[s.changed[i]] = s.blocks[i];
  std::vector<attn_ref::Token> toks(rows.size());
  for (size_t b = 0; b < rows.size(); ++b) {
    const Row& r = rows[b];
    const Expect e = b < expect.size() ? expect[b] : Expect{};
    const bool live = r.seq >= 0 && r.seq < rig.seqs;
    if (!live || !e.out) CHECK(all_sentinel(s.out[b]));
    else CHECK(all_sentinel(s.out[b], rig.qdim()));
    if (!s.q.empty() && (!live || !e.out)) CHECK(all_sentinel(s.q[b]));
    if (!live) continue;
    toks[b] = rig.token(qkv[b], r.angle_pos >= 0 ? r.angle_pos : r.npast);
    if (!s.q.empty() && e.out)  // NaN inputs: their payload is not compared
      for (size_t i = 0; i < rig.qdim(); ++i) {
        const uint16_t want = attn_ref::to_f16(static_cast<double>(toks[b].fq[i]));
        const bool nan = (want & 0x7c00) == 0x7c00 && (s.q[b][i] & 0x7c00) == 0x7c00;
        st.q_wrong += !nan && s.q[b][i] != want;
      }
    if (!e.kv) continue;
    for (int g = 0; g < rig.shape.kv_heads; ++g)
      for (bool is_v : {false, true}) {
        const size_t p = rig.group_at(r.seq, layer, r.npast, is_v, g);
        const auto it = left.find(static_cast<int>(p / n));
        for (size_t j = 0; j < d; ++j) {
          const uint16_t got = it == left.end() ? rig.pool[p + j] : it->second[p % n + j];
          if (e.compare) {
            const size_t i = static_cast<size_t>(g) * d + j;
            if (is_v) {
              st.v_equal = st.v_equal && attn_ref::to_f16(toks[b].v[i]) == got;
            } else {
              const double x = toks[b].k[i];
              const double y = toks[b].k[static_cast<size_t>(g) * d + (j < d / 2 ? j + d / 2 : j - d / 2)];
              st.k_n += 1;
              st.k_wrong += got != attn_ref::to_f16(static_cast<double>(toks[b].fk[i]));
              st.k_fp64 += got != attn_ref::to_f16(x);
              st.k_unexplained += !attn_ref::codes_agree(got, x, std::hypot(x, y), rig.shape.head_dim);
            }
          }
          rig.pool[p + j] = got;  // as stored: what the reference reads
          if (it != left.end()) it->second[p % n + j] = old[it->first][p % n + j];
        }
      }
  }
  for (auto& l : left) CHECK(l.second == old[l.first]);  // nothing else changed
  for (size_t b = 0; b < rows.size(); ++b) {
    const Row& r = rows[b];
    const Expect e = b < expect.size() ? expect[b] : Expect{};
    if (r.seq < 0 || r.seq >= rig.seqs || !e.out || !e.compare) continue;
    add_out(st, rig, s.out[b].data(), rig.reference(r, toks[b], layer));
  }
  if (!keep)
    for (auto& o : old) std::copy(o.second.begin(), o.second.end(), rig.pool.begin() + static_cast<long>(static_cast<size_t>(o.first) * n));
}

void check_no_errors(const Step& s) {
  if (kCheck)
    for (uint32_t e : s.err) CHECK_EQ(e, 0u);
}

TEST(attn_gpu_positions) {
  File f("positions");
  for (const AttnShape& s : kShapes) {
    Rig rig(f.f, s, 1, 4112, 1, 2);
    for (Build b : builds_of(s)) {
      const bool padded = b == Build::kRuntime || b == Build::kClass;
      rig.pad_qkv = padded ? 5 : 0;
      rig.pad_out = padded ? 3 : 0;
      Stats st;
      for (int pos : {0, 1, 7, 8, 15, 16, 17, 46, 127, 255, 256, 511, 1022, 1023, 1024, 1025, 2047, 2048, 4096}) {
        const std::vector<Row> rows = {{0, pos, -1}};
        const std::vector<Words> q = {rig.projections(7, pos)};
        const Step step = rig.run(b, rows, q, bucket(pos + 1));
        check_step(rig, step, rows, q, 0, false, st);
        check_no_errors(step);
      }
      if (kCheck) {
        st.print("positions " + name_of(s, b));
        st.check();
      }
    }
  }
}

// 32,000 and the last position of the model (40,959; 262,143).
TEST(attn_gpu_deep) {
  File f("deep");
  for (const AttnShape& s : kShapes) {
    const int ctx = s.head_dim == 256 ? 262144 : 40960;
    Rig rig(f.f, s, 1, ctx, 1, 1);
    for (int pos : {32000, ctx - 1}) {
      std::vector<Build> builds = builds_of(s);
      builds.push_back(Build::kAuto);
      for (Build b : builds) {
        const std::vector<Row> rows = {{0, pos, -1}};
        const std::vector<Words> q = {rig.projections(7, pos)};
        const Step step = rig.run(b, rows, q, std::min(bucket(pos + 1), ctx));
        Stats st;
        check_step(rig, step, rows, q, 0, false, st);
        check_no_errors(step);
        if (kCheck) {
          st.print("position " + std::to_string(pos) + " " + name_of(s, b));
          st.check();
        }
      }
    }
  }
}

// Three sequences of different starts, every K and V from the kernel; batch rows move around; layer 1 of 2.
TEST(attn_gpu_free_run) {
  File f("free_run");
  for (const AttnShape& s : kShapes)
    for (Build b : builds_of(s)) {
      Rig rig(f.f, s, 3, 96, 2, 4);
      Stats st;
      double exact_rel = 0;  // FP16 KV and FP16 q against everything exact
      std::vector<std::vector<attn_ref::Token>> hist(3);
      int n[3] = {0, 0, 0};
      for (int step = 0; step < 70; ++step) {
        std::vector<Row> rows(4);
        std::vector<Words> qkv(4);
        for (int q = 0; q < 3; ++q) {
          if (q == 2 && step % 3 == 0) continue;
          const size_t at = static_cast<size_t>((q + step) % 4);
          rows[at] = {q, n[q], -1};
          qkv[at] = rig.projections(50 + static_cast<uint64_t>(q), n[q], q == 1 ? 30.0 : 1.0);
        }
        const Step r = rig.run(b, rows, qkv, 1024, 1, true);
        check_step(rig, r, rows, qkv, 1, true, st);
        check_no_errors(r);
        for (size_t i = 0; i < 4; ++i) {
          if (rows[i].seq < 0) continue;
          ++n[rows[i].seq];
          if (!kCheck) continue;
          auto& h = hist[static_cast<size_t>(rows[i].seq)];
          h.push_back(rig.token(qkv[i], rows[i].npast));
          if (step % 23) continue;
          const std::vector<double> ref = rig.reference(rows[i], h.back(), 1);
          const attn_ref::Spec sp = rig.spec();
          double num = 0, den = 0;
          for (int c = 0; c < s.heads; ++c) {
            std::vector<double> o(static_cast<size_t>(s.head_dim));
            const size_t base = static_cast<size_t>(c / sp.group() * s.head_dim);
            attn_ref::attend(sp, &h.back().q[static_cast<size_t>(c * s.head_dim)], static_cast<int64_t>(h.size()),
                             [&](int64_t p, int j) { return h[static_cast<size_t>(p)].k[base + static_cast<size_t>(j)]; },
                             [&](int64_t p, int j) { return h[static_cast<size_t>(p)].v[base + static_cast<size_t>(j)]; }, o.data());
            for (int j = 0; j < s.head_dim; ++j) {
              const double w = ref[static_cast<size_t>(c * s.head_dim + j)] - o[static_cast<size_t>(j)];
              num += w * w;
              den += o[static_cast<size_t>(j)] * o[static_cast<size_t>(j)];
            }
          }
          exact_rel = std::max(exact_rel, std::sqrt(num / den));
        }
      }
      if (kCheck) {
        st.print("free run " + name_of(s, b));
        std::printf("  FP16 KV and q against everything exact: relative %.2e\n", exact_rel);
        st.check();
      }
    }
}

// The FP32 result itself, from the partials of a step whose bucket has two splits; flat and peaked scores.
// 64 tokens of one sequence (2,048 heads of 32x8x128, 1,536 of 24x4x256), a worst head over all of them. gate: the bar is
// checked; otherwise it is only printed.
void fp32_accuracy(FILE* file, const AttnShape& s, const std::vector<Build>& builds, bool gate) {
  std::vector<int> positions = {0, 46, 511, 1023};
  for (int p = 100; p < 160; ++p) positions.push_back(p);
  for (double gain : {1.2, 4.0}) {
    Rig rig(file, s, 1, 1024, 1, 1, gain);
    for (Build b : builds) {
      double num = 0, den = 0, worst_head = 0;
      int over = 0, heads = 0;
      for (int pos : positions) {
        const std::vector<Row> rows = {{0, pos, -1}};
        const std::vector<Words> q = {rig.projections(9, pos)};
        const Step step = rig.run(b, rows, q, 2048, 0, false, true);
        if (!kCheck) continue;
        Stats st;
        const std::vector<uint16_t> before = rig.pool;
        check_step(rig, step, rows, q, 0, true, st);  // keep: the reference below reads the new token
        if (gate) CHECK_EQ(st.k_wrong + st.q_wrong, 0);
        const attn_ref::Token tok = rig.token(q[0], pos);
        const std::vector<double> ref = rig.reference(rows[0], tok);
        rig.pool = before;
        const int d = s.head_dim;
        for (int c = 0; c < s.heads; ++c) {
          const float* p = &step.part[static_cast<size_t>(c) * 2 * static_cast<size_t>(d + 4)];
          double hn = 0, hd = 0;
          for (int j = 0; j < d; ++j) {
            const double r = ref[static_cast<size_t>(c * d + j)], o = static_cast<double>(p[4 + j]) / p[1];
            hn += (o - r) * (o - r);
            hd += r * r;
          }
          const double rel = std::sqrt(hn / hd);
          worst_head = std::max(worst_head, std::isfinite(rel) ? rel : 1e9);
          ++heads;
          over += !(rel < 5e-6);
          num += hn;
          den += hd;
        }
      }
      if (kCheck) {
        std::printf("FP32 result %s gain %.1f: relative error %.2e, worst of %d heads %.2e, %d over 5e-6\n", name_of(s, b).c_str(),
                    gain, std::sqrt(num / den), heads, worst_head, over);
        if (gate) CHECK(worst_head < 5e-6);  // every head
      }
    }
  }
}

TEST(attn_gpu_fp32_accuracy) {
  File f("fp32_accuracy");
  for (const AttnShape& s : kShapes) fp32_accuracy(f.f, s, builds_of(s), true);
}

// Plain dot products on the same data: a comparison, not a gate.
TEST(attn_gpu_four_chains) {
  File f("four_chains");
  for (const AttnShape& s : kShapes)
    if (s.head_dim == 128) fp32_accuracy(f.f, s, {Build::kFourChains}, false);
}

// Batches of 1 to 16 rows of mixed lengths over split buckets, with inactive rows between.
TEST(attn_gpu_batches) {
  File f("batches");
  const int lens[] = {0, 15, 16, 1023, 1024, 1025, 40, 2100, 300, 2047, 2048, 5, 700, 1500, 1, 999};
  for (const AttnShape& s : kShapes) {
    Rig rig(f.f, s, 18, 2304, 1, 16);
    for (Build b : builds_of(s)) {
      Stats st;
      for (int n = 1; n <= 16; ++n) {
        std::vector<Row> rows(static_cast<size_t>(n));
        std::vector<Words> qkv(static_cast<size_t>(n));
        std::set<int> used;
        for (int i = 0; i < n; ++i) {
          qkv[static_cast<size_t>(i)] = rig.projections(300 + static_cast<uint64_t>(n), i);
          const int seq = (i * 5 + n) % 18;
          if (n > 2 && i % 4 == 1) continue;  // inactive, with garbage projections
          if (used.insert(seq).second) rows[static_cast<size_t>(i)] = {seq, lens[i], -1};
        }
        const Step r = rig.run(b, rows, qkv, n % 2 ? 2304 : 4096);
        check_step(rig, r, rows, qkv, 0, false, st);
        check_no_errors(r);
      }
      if (kCheck) {
        st.print("batches 1 to 16 " + name_of(s, b));
        st.check();
      }
    }
  }
}

// A row gives the same bits alone, again, and in a batch.
TEST(attn_gpu_repeatable) {
  File f("repeatable");
  for (const AttnShape& s : kShapes) {
    Rig rig(f.f, s, 4, 2304, 1, 16);
    for (Build b : builds_of(s)) {
      const Words q0 = rig.projections(1, 0), q1 = rig.projections(2, 0);
      const Step alone = rig.run(b, {{2, 1800, -1}}, {q0}, 2304);
      const Step twice = rig.run(b, {{2, 1800, -1}}, {q0}, 2304);
      const Step both = rig.run(b, {{0, 33, -1}, {-1, 0, -1}, {2, 1800, -1}}, {q1, q1, q0}, 2304);
      if (kCheck) {
        CHECK(alone.out[0] == twice.out[0]);
        CHECK(alone.out[0] == both.out[2]);
      }
    }
  }
}

// The exact copies, the classes and the runtime-size build give the same bits: outputs, KV, errors, on batches that mix
// lengths and inactive rows, one split and several.
TEST(attn_gpu_copies_equal_class) {
  File f("copies");
  for (const AttnShape& s : kShapes) {
    if (s.head_dim != 128) continue;
    Rig rig(f.f, s, 8, 4112, 1, 8);
    const int lens[][8] = {{0, 15, 16, 47, 1023, 3, 500, 8}, {1024, 1025, 2047, 4096, 40, 3000, 1, 2048}, {47, 100, 1000, 4000, 7, 2500, 31, 1500}};
    for (int c = 0; c < 3; ++c)
      for (int n : {1, 3, 8}) {
        std::vector<Row> rows(static_cast<size_t>(n));
        std::vector<Words> qkv(static_cast<size_t>(n));
        int longest = 0;
        for (int i = 0; i < n; ++i) {
          qkv[static_cast<size_t>(i)] = rig.projections(900 + static_cast<uint64_t>(c), i);
          if (i == 1) continue;  // inactive
          rows[static_cast<size_t>(i)] = {i, lens[c][i], -1};
          longest = std::max(longest, lens[c][i] + 1);
        }
        std::vector<Step> r;
        for (Build b : {Build::kClass, Build::kCopy, Build::kFixed, Build::kRuntime}) {
          r.push_back(rig.run(b, rows, qkv, bucket(longest)));
          Stats st;
          check_step(rig, r.back(), rows, qkv, 0, false, st);
          check_no_errors(r.back());
          if (kCheck) st.check();
        }
        if (kCheck)
          for (size_t i = 1; i < r.size(); ++i) {
            CHECK(r[i].out == r[0].out);
            CHECK(r[i].changed == r[0].changed);
            CHECK(r[i].blocks == r[0].blocks);
          }
      }
  }
}

// Other cuts of the keys give the same result within the tolerance.
TEST(attn_gpu_split_merge) {
  File f("split_merge");
  for (const AttnShape& s : kShapes) {
    Rig rig(f.f, s, 1, 4112, 1, 1);
    for (Build b : s.head_dim == 256 ? std::vector<Build>{Build::kRuntime} : std::vector<Build>{Build::kRuntime, Build::kClass})
      for (int chunk : {64, 192, 256, 1024, 2048, 4096}) {
        rig.opt.chunk = chunk;
        const std::vector<Row> rows = {{0, 3001, -1}};
        const std::vector<Words> q = {rig.projections(4, 0)};
        const Step r = rig.run(b, rows, q, 4096);
        Stats st;
        check_step(rig, r, rows, q, 0, false, st);
        check_no_errors(r);
        if (kCheck) st.check();
      }
  }
}

// Only relative positions matter: the same content with the angles of base 0 and of base P, up to the end of 262,144
// positions. The cache index stays small; the angle position is tok_pos.
TEST(attn_gpu_angle_shift) {
  File f("angle_shift");
  const int bases[] = {0, 1000, 40000, 100003, 262143 - 47};
  for (const AttnShape& s : kShapes) {
    Rig rig(f.f, s, 5, 64, 1, 5);
    Stats st;
    Step last;
    for (int p = 0; p < 48; ++p) {
      std::vector<Row> rows;
      for (int q = 0; q < 5; ++q) rows.push_back({q, p, bases[q] + p});
      const std::vector<Words> qkv(5, rig.projections(21, p));
      last = rig.run(best_of(s), rows, qkv, 1024, 0, true);
      check_step(rig, last, rows, qkv, 0, true, st);
    }
    if (!kCheck) continue;
    st.print("angle bases up to 262,096 " + name_of(s, best_of(s)));
    st.check();
    for (int q = 1; q < 5; ++q) {
      double num = 0, den = 0;
      for (size_t i = 0; i < rig.qdim(); ++i) {
        const double a = attn_ref::bf16_value(last.out[0][i]), c = attn_ref::bf16_value(last.out[static_cast<size_t>(q)][i]);
        num += (a - c) * (a - c);
        den += a * a;
      }
      std::printf("  shift by %d: relative %.2e (FP16 q and K, BF16 output)\n", bases[q], std::sqrt(num / den));
      CHECK(std::sqrt(num / den) < 4e-3);
    }
  }
}

TEST(attn_gpu_options) {
  File f("options");
  for (const AttnShape& s : kShapes)
    for (Build b : s.head_dim == 256 ? std::vector<Build>{Build::kRuntime} : std::vector<Build>{Build::kRuntime, Build::kClass}) {
      Rig rig(f.f, s, 1, 64, 1, 1);
      Stats st;
      auto one = [&] {
        const std::vector<Row> rows = {{0, 33, -1}};
        const std::vector<Words> q = {rig.projections(4, 0)};
        const Step r = rig.run(b, rows, q, 1024);
        check_step(rig, r, rows, q, 0, false, st);
        check_no_errors(r);
      };
      rig.use_gains = false;
      one();
      rig.use_gains = true;
      rig.opt.score_scale = 0.25f;
      one();
      rig.opt.score_scale = 0;
      rig.opt.norm_eps = 0.3;
      one();
      if (kCheck) st.check();
    }
}

// A shape without a class runs the runtime build.
TEST(attn_gpu_shape_without_class) {
  File f("no_class");
  for (const AttnShape& s : {AttnShape{4, 4, 128}, AttnShape{6, 2, 256}, AttnShape{25, 5, 128}}) {
    Rig rig(f.f, s, 1, 1200, 1, 1);
    CHECK_EQ(attn_class_name(s), std::string("runtime"));
    for (int pos : {0, 77, 1100}) {
      const std::vector<Row> rows = {{0, pos, -1}};
      const std::vector<Words> q = {rig.projections(4, pos)};
      const Step r = rig.run(Build::kRuntime, rows, q, bucket(pos + 1));
      Stats st;
      check_step(rig, r, rows, q, 0, false, st);
      if (kCheck) st.check();
    }
  }
}

// Captured with two splits; replayed with other rows, lengths and projections.
TEST(attn_gpu_graph) {
  File f("graph");
  const AttnShape s = kShapes[0];
  Rig rig(f.f, s, 2, 2304, 1, 4);
#if TS_ATTN_RECORD == 1
  const AttnArgs a = rig.args(4, 2048, 0);
  RIG_OK(rig.st().begin_capture());
  RIG_OK(attn_decode(rig.st(), s, rig.opt, a));
  auto graph = rig_value(rig.st().end_capture());
  CHECK_EQ(graph->node_count(), 2u);
#endif
  for (int it = 0; it < 4; ++it) {
    std::vector<Row> rows(4);
    rows[static_cast<size_t>(it)] = {it % 2, 300 + 500 * it, -1};
    std::vector<Words> qkv(4);
    qkv[static_cast<size_t>(it)] = rig.projections(60, it);
    const Step want = rig.run(Build::kClass, rows, qkv, 2048);
#if TS_ATTN_RECORD == 1
    rig.run_with([&] { RIG_OK(graph->launch(rig.st())); }, rows, qkv, 2048, false, false);
#else
    const Step got = rig.run(Build::kClass, rows, qkv, 2048);
    if (kCheck) {
      CHECK(want.out == got.out);
      CHECK(want.blocks == got.blocks);
    }
#endif
  }
}

// ---- errors ----------------------------------------------------------------------------------------------------------

// Rows {the bad one on slot 0, inactive, a good one on slot 1}: only slot 0 gets the bits, the good row is right, and
// nothing else of the pool changed. One shape and build a test run is enough device work; all are run.
struct ErrorRig {
  Rig rig;
  Build build;
  Stats st;
  ErrorRig(FILE* f, const AttnShape& s, Build b) : rig(f, s, 4, 2304, 1, 3), build(b) {}
  void one(const std::string& name, uint32_t want, Expect e, Row bad, const Words& w, int kv_len = 1024) {
    rig.sync_host();
    const std::vector<Row> rows = {bad, Row{}, {1, 40, -1}};
    const Words gq = rig.projections(88, 40);
    const std::vector<Words> qkv = {w, gq, gq};
    const Step s = rig.run(build, rows, qkv, kv_len);
    if (!kCheck) {
      std::printf("case '%s' %s recorded\n", name.c_str(), name_of(rig.shape, build).c_str());
      std::fflush(stdout);  // a device that stops is then known by its case
      return;
    }
    const int before = test::current_failures();
    for (size_t i = 0; i < s.err.size(); ++i) CHECK_EQ(s.err[i], static_cast<int>(i) == bad.seq ? want : 0u);
    e.compare = false;
    check_step(rig, s, rows, qkv, 0, false, st, {e, {}, {}});
    if (test::current_failures() != before) std::printf("  in case '%s' %s\n", name.c_str(), name_of(rig.shape, build).c_str());
  }
};

void error_cases(const char* name, int shape_index) {
  File f(name);
  using namespace ts::model;
  const AttnShape& s = kShapes[shape_index];
  const Expect all{true, true, false}, none{false, false, false}, out_only{true, false, false};
  for (Build b : builds_of(s)) {
    ErrorRig t(f.f, s, b);
    Rig& rig = t.rig;
    const Words ok = rig.projections(5, 5);
    t.one("none", 0, all, {0, 100, -1}, ok);
    rig.cap[0] = 100;
    t.one("at the cap", kErrPastCap, none, {0, 100, -1}, ok);
    t.one("below the cap", 0, all, {0, 99, -1}, ok);
    t.one("at the cap, two splits", kErrPastCap, none, {0, 1500, -1}, ok, 2048);
    rig.cap[0] = 1 << 20;
    t.one("past the table", kErrPastCap, none, {0, 2304, -1}, ok, 4096);
    t.one("past the bucket", kErrPastCap, none, {0, 1024, -1}, ok, 1024);
    t.one("negative", kErrPastCap, none, {0, -1, 3}, ok);
    rig.cap[0] = 2304;
    auto with_block = [&](int idx, int32_t id, const char* what, uint32_t want, Expect e, Row r, const Words& w, int kv_len = 1024) {
      const int32_t keep = rig.table[static_cast<size_t>(idx)];
      rig.table[static_cast<size_t>(idx)] = id;
      t.one(what, want, e, r, w, kv_len);
      rig.table[static_cast<size_t>(idx)] = keep;
    };
    with_block(2, -1, "history block missing", kErrKvBlockMissing, all, {0, 100, -1}, ok);
    with_block(2, rig.num_blocks, "history block out of the pool", kErrKvBlockMissing, all, {0, 100, -1}, ok);
    with_block(6, -1, "own block missing", kErrKvBlockMissing, out_only, {0, 100, -1}, ok);
    with_block(6, -1, "own new block missing", kErrKvBlockMissing, out_only, {0, 96, -1}, ok);
    with_block(0, -1, "first block missing, two splits", kErrKvBlockMissing, all, {0, 1500, -1}, ok, 2048);
    with_block(7, -1, "the next block is not needed", 0, all, {0, 111, -1}, ok);
    for (size_t i : {size_t{3}, rig.qdim() - 1, rig.qdim() + 5, rig.qdim() + rig.kdim() + 9})
      for (uint16_t x : {uint16_t{0x7fc0}, uint16_t{0x7f80}}) {
        Words w = ok;
        w[i] = x;
        t.one("non-finite input " + std::to_string(i), kErrNonFinite, all, {0, 100, -1}, w);
        t.one("non-finite input, two splits " + std::to_string(i), kErrNonFinite, all, {0, 1100, -1}, w, 2048);
      }
    Words w = ok;
    w[3] = 0x7fc0;
    with_block(2, -1, "missing and non-finite", kErrKvBlockMissing | kErrNonFinite, all, {0, 100, -1}, w);
    // a slot outside the table touches nothing (kErrBadSeq has no word to go to)
    t.one("bad slot", 0, none, {rig.seqs, 100, -1}, ok);
    t.one("negative slot", 0, none, {-7, 100, -1}, ok);
    if (kCheck) t.st.check();
  }
}
TEST(attn_gpu_errors_32x8x128) { error_cases("errors0", 0); }
TEST(attn_gpu_errors_16x8x128) { error_cases("errors1", 1); }
TEST(attn_gpu_errors_24x4x256) { error_cases("errors2", 2); }

TEST(attn_gpu_errors_are_sticky) {
  File f("sticky");
  Rig rig(f.f, kShapes[0], 2, 64, 1, 2);
  rig.error = {model::kErrBadToken, model::kErrBadSeq};
  rig.cap[0] = 3;
  rig.sync_host();
  const Step s = rig.run(Build::kClass, {{0, 5, -1}, {1, 5, -1}}, {rig.projections(1, 1), rig.projections(1, 2)}, 1024);
  if (!kCheck) return;
  CHECK_EQ(s.err[0], model::kErrBadToken | model::kErrPastCap);
  CHECK_EQ(s.err[1], static_cast<uint32_t>(model::kErrBadSeq));
}

// FP16 range: values as large as the model's residual (about 8,950) and up to the largest BF16 that FP16 holds are kept
// exactly; what FP16 cannot hold sets the non-finite bit. Keys and queries are normalized: their size is the gain's.
TEST(attn_gpu_fp16_range) {
  File f("fp16_range");
  for (const AttnShape& s : kShapes)
    for (Build b : builds_of(s)) {
      Rig rig(f.f, s, 1, 64, 1, 1);
      const std::vector<Row> rows = {{0, 20, -1}};
      const size_t v0 = rig.qdim() + rig.kdim();
      Stats st;
      for (double big : {1e-9, 3e-5, 6560.0, 8950.0, 30000.0, 65280.0}) {
        Words w = rig.projections(5, 5, big / 4);
        w[v0 + 3] = attn_ref::to_bf16(big);
        w[v0 + 4] = attn_ref::to_bf16(-big);
        w[0] = attn_ref::to_bf16(big);  // a large q and k element before the norm
        w[rig.qdim()] = attn_ref::to_bf16(big);
        const Step r = rig.run(b, rows, {w}, 1024);
        check_step(rig, r, rows, {w}, 0, false, st);
        check_no_errors(r);
      }
      if (kCheck) {
        st.print("FP16 range " + name_of(s, b));
        st.check();
      }
      for (double big : {65536.0, -1e30}) {
        Words w = rig.projections(5, 5);
        w[v0 + 7] = attn_ref::to_bf16(big);
        rig.sync_host();
        const Step r = rig.run(b, rows, {w}, 1024);
        if (kCheck) CHECK_EQ(r.err[0], static_cast<uint32_t>(model::kErrNonFinite));
      }
    }
  // a gain of 7,000 on a one-hot key or query: 7,000 x sqrt(128) does not fit
  for (Build b : builds_of(kShapes[0]))
    for (bool key : {false, true}) {
      Rig rig(f.f, kShapes[0], 1, 64, 1, 1);
      (key ? rig.k_gain : rig.q_gain)[2] = attn_ref::to_bf16(7000.0);
      rig.sync_gains();
      Words w = rig.projections(5, 5);
      const size_t base = key ? rig.qdim() : 0;
      for (size_t i = 0; i < 128; ++i) w[base + i] = i == 2 ? attn_ref::to_bf16(1.0) : 0;
      const Step r = rig.run(b, {{0, 0, 0}}, {w}, 1024);  // position 0: no rotation
      if (kCheck) CHECK_EQ(r.err[0], static_cast<uint32_t>(model::kErrNonFinite));
    }
}

}  // namespace
