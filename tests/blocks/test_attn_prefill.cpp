// Prefill attention against the FP64 reference, record and check apart (test_attn_rig.h): the q, K and V codes are the
// recipe's bits (decode's), every head vector before the BF16 rounding is within 5e-6, nothing else changes.
#include <cmath>
#include <map>

#include "core/test.h"
#include "core/device_error.h"
#include "gfx11_f16.h"
#include "test_attn_prefill_bound.h"
#include "test_attn_prefill_rig.h"

namespace {

using namespace ts;
using namespace ts::attn_rig;
using Words = std::vector<uint16_t>;
constexpr bool kCheck = TS_ATTN_RECORD == 0;

struct File {
  FILE* f = nullptr;
  explicit File(const char* name) {
    const char* dir = std::getenv("TWOSTROKE_ATTN_REC");
    if (!dir) SKIP("TWOSTROKE_ATTN_REC is not set");
    f = std::fopen((std::string(dir) + "/prefill_" + name + ".rec").c_str(), kCheck ? "rb" : "wb");
    if (!f && kCheck) SKIP("no record");
    REQUIRE(f != nullptr);
  }
  ~File() {
    if (!f) return;
    char c;
    if (kCheck) CHECK_EQ(std::fread(&c, 1, 1, f), 0u);
    std::fclose(f);
  }
};

const AttnShape kShapes[] = {{32, 8, 128}, {16, 8, 128}, {24, 4, 256}};
std::string shape_name(const AttnShape& s) {
  return std::to_string(s.heads) + "x" + std::to_string(s.kv_heads) + "x" + std::to_string(s.head_dim);
}
int bucket(int keys) {
  int b = 64;
  while (b < keys) b *= 2;
  return b;
}

struct Stats {
  double head = 0;  // worst relative error of a head vector, FP32 result
  int q_wrong = 0, k_wrong = 0, v_wrong = 0, out_wrong = 0, unexplained = 0;
  void print(const std::string& what) const {
    std::printf("%s: worst head %.2e; codes not the recipe's: q %d, K %d, V %d (not FP64's beyond the bound %d); BF16 output not "
                "the FP32 result's %d\n",
                what.c_str(), head, q_wrong, k_wrong, v_wrong, unexplained, out_wrong);
  }
  void check() const {
    CHECK(head < 5e-6);
    CHECK_EQ(q_wrong, 0);
    CHECK_EQ(k_wrong, 0);
    CHECK_EQ(v_wrong, 0);
    CHECK_EQ(unexplained, 0);
    CHECK_EQ(out_wrong, 0);
  }
};

struct Expect {
  bool live = true;      // the row is processed
  bool compare = true;   // its numbers are compared
  int no_kv_block = -1;  // positions of this block are not written
};

// Checks a step. keep: the host's pool becomes the device's.
void check_prefill(PrefillRig& rig, const PStep& s, const std::vector<PRow>& rows, const std::vector<Words>& qkv, int layer, bool keep,
                   Stats& st, const std::vector<Expect>& expect = {}) {
  if (!kCheck) return;
  CHECK(s.table_same);
  const size_t n = rig.block_bytes / 2, d = static_cast<size_t>(rig.shape.head_dim), qd = rig.qdim();
  std::map<int, Words> old, left;
  for (size_t i = 0; i < s.changed.size(); ++i) {
    const auto at = rig.pool.begin() + static_cast<long>(static_cast<size_t>(s.changed[i]) * n);
    old[s.changed[i]].assign(at, at + static_cast<long>(n));
    left[s.changed[i]] = s.blocks[i];
  }
  std::vector<attn_ref::Token> toks(qkv.size());
  size_t t0 = 0;
  for (size_t b = 0; b < rows.size(); ++b) {
    const PRow& r = rows[b];
    if (r.seq < 0) continue;
    const Expect e = b < expect.size() ? expect[b] : Expect{};
    for (int i = 0; i < r.ntok; ++i) {
      const size_t t = t0 + static_cast<size_t>(i);
      const int pos = r.npast + i;
      const uint16_t* out = &s.out[t * rig.out_ld()];
      bool untouched = true;
      for (size_t c = e.live ? qd : 0; c < rig.out_ld(); ++c) untouched = untouched && out[c] == Rig::kSentinel;
      CHECK(untouched);
      if (!e.live) {
        bool same = true;
        for (size_t c = 0; c < qd; ++c) same = same && s.f32[t * qd + c] == kF32Sentinel && s.q[t * qd + c] == Rig::kSentinel;
        CHECK(same);
        continue;
      }
      toks[t] = rig.token(qkv[t], pos);
      if (e.compare)
        for (size_t c = 0; c < qd; ++c) {
          st.q_wrong += s.q[t * qd + c] != attn_ref::to_f16(static_cast<double>(toks[t].fq[c]));
          st.out_wrong += out[c] != blk_to_bf16(s.f32[t * qd + c]);
        }
      if (e.no_kv_block >= 0 && pos / kKvBlockTokens == e.no_kv_block) continue;
      for (int g = 0; g < rig.shape.kv_heads; ++g)
        for (bool is_v : {false, true}) {
          const size_t p = rig.group_at(r.seq, layer, pos, is_v, g);
          const auto it = left.find(static_cast<int>(p / n));
          for (size_t j = 0; j < d; ++j) {
            const uint16_t got = it == left.end() ? rig.pool[p + j] : it->second[p % n + j];
            if (e.compare) {
              const size_t at = static_cast<size_t>(g) * d + j;
              if (is_v) {
                st.v_wrong += got != attn_ref::to_f16(toks[t].v[at]);
              } else {
                const double y = toks[t].k[static_cast<size_t>(g) * d + (j < d / 2 ? j + d / 2 : j - d / 2)];
                st.k_wrong += got != attn_ref::to_f16(static_cast<double>(toks[t].fk[at]));
                st.unexplained += !attn_ref::codes_agree(got, toks[t].k[at], std::hypot(toks[t].k[at], y), rig.shape.head_dim);
              }
            }
            rig.pool[p + j] = got;
            if (it != left.end()) it->second[p % n + j] = old[it->first][p % n + j];
          }
        }
    }
    t0 += static_cast<size_t>(r.ntok);
  }
  for (auto& l : left) CHECK(l.second == old[l.first]);  // nothing else changed
  t0 = 0;
  for (size_t b = 0; b < rows.size(); ++b) {
    const PRow& r = rows[b];
    if (r.seq < 0) continue;
    const Expect e = b < expect.size() ? expect[b] : Expect{};
    for (int i = 0; e.live && e.compare && i < r.ntok; ++i) {
      const size_t t = t0 + static_cast<size_t>(i);
      const std::vector<double> ref = rig.reference({r.seq, r.npast + i, -1}, toks[t], layer);
      for (size_t h = 0; h < qd; h += d) {
        double num = 0, den = 0;
        for (size_t j = h; j < h + d; ++j) {
          const double x = static_cast<double>(s.f32[t * qd + j]) - ref[j];
          num += x * x;
          den += ref[j] * ref[j];
        }
        const double rel = std::sqrt(num / den);
        st.head = std::max(st.head, std::isfinite(rel) ? rel : 1e9);
      }
    }
    t0 += static_cast<size_t>(r.ntok);
  }
  if (!keep)
    for (auto& o : old) std::copy(o.second.begin(), o.second.end(), rig.pool.begin() + static_cast<long>(static_cast<size_t>(o.first) * n));
}

std::vector<Words> prompt(const PrefillRig& rig, uint64_t data, int npast, int n) {
  std::vector<Words> q;
  for (int i = 0; i < n; ++i) q.push_back(rig.projections(data, npast + i));
  return q;
}
void append(std::vector<Words>& a, const std::vector<Words>& b) { a.insert(a.end(), b.begin(), b.end()); }
void check_no_errors(const PStep& s) {
  if (kCheck)
    for (uint32_t e : s.err) CHECK_EQ(e, 0u);
}

// Chunk sizes and starts around tiles, blocks and the split of 1,024 keys.
TEST(attn_prefill_chunks) {
  File f("chunks");
  for (const AttnShape& s : kShapes) {
    PrefillRig rig(f.f, s, 1, 1200, 1, 1);
    Stats st;
    for (auto c : {std::pair<int, int>{0, 1}, {0, 15}, {0, 16}, {0, 17}, {3, 14}, {5, 40}, {16, 16}, {1000, 30}, {1023, 2}, {1024, 5}}) {
      const std::vector<PRow> rows = {{0, c.first, c.second}};
      const std::vector<Words> q = prompt(rig, 7, c.first, c.second);
      const PStep r = rig.run_prefill(rows, q, bucket(c.first + c.second));
      check_prefill(rig, r, rows, q, 0, false, st);
      check_no_errors(r);
    }
    if (kCheck) {
      st.print("prefill chunks " + shape_name(s));
      st.check();
    }
  }
}

// Flat and peaked scores, 60 tokens (1,920 heads of 32x8x128); the emulation tries every order inside a matrix step.
TEST(attn_prefill_peaked) {
  File f("peaked");
  for (const AttnShape& s : kShapes)
    for (double gain : {1.2, 4.0}) {
      PrefillRig rig(f.f, s, 1, 256, 1, 1, gain);
      // A device has the order it has: one run, which the record says.
      int32_t orders = TS_ATTN_RECORD == 1 ? 1 : static_cast<int>(Order::kCount);
      if (!kCheck) REQUIRE(std::fwrite(&orders, 4, 1, f.f) == 1);
      else REQUIRE(std::fread(&orders, 4, 1, f.f) == 1);
      for (int o = 0; o < orders; ++o) {
        rig.order = static_cast<Order>(o);
        Stats st;
        const std::vector<PRow> rows = {{0, 100, 60}};
        const std::vector<Words> q = prompt(rig, 9, 100, 60);
        const PStep r = rig.run_prefill(rows, q, 256);
        check_prefill(rig, r, rows, q, 0, false, st);
        if (kCheck) {
          std::printf("%-26s gain %.1f %s: worst of %d heads %.2e\n", order_name(rig.order), gain, shape_name(s).c_str(), 60 * s.heads, st.head);
          st.check();
        }
      }
    }
}

// The same prompt in one chunk, in several, and token by token through decode: the KV is the same bits.
TEST(attn_prefill_cuts_and_decode_give_the_same_kv) {
  File f("cuts");
  for (const AttnShape& s : kShapes) {
    PrefillRig rig(f.f, s, 4, 128, 2, 1);
    const int N = 70;
    const std::vector<std::vector<int>> cuts = {{70}, {16, 16, 38}, {1, 47, 22}};
    Stats st;
    for (int c = 0; c < 3; ++c) {
      int n = 0;
      for (int len : cuts[static_cast<size_t>(c)]) {
        const std::vector<PRow> rows = {{c, n, len}};
        const std::vector<Words> q = prompt(rig, 31, n, len);
        const PStep r = rig.run_prefill(rows, q, 128, 1, true);
        check_prefill(rig, r, rows, q, 1, true, st);
        check_no_errors(r);
        n += len;
      }
    }
    Words decode_out;
    for (int p = 0; p < N; ++p) {
      const std::vector<Row> rows = {{3, p, -1}};
      const std::vector<Words> q = {rig.projections(31, p)};
      const Step r = rig.run(s.head_dim == 256 ? Build::kRuntime : Build::kClass, rows, q, 1024, 1, true);
      if (kCheck)
        for (size_t i = 0; i < r.changed.size(); ++i)
          std::copy(r.blocks[i].begin(), r.blocks[i].end(), rig.pool.begin() + static_cast<long>(static_cast<size_t>(r.changed[i]) * rig.block_bytes / 2));
    }
    if (!kCheck) continue;
    st.print("prefill cuts " + shape_name(s));
    st.check();
    const size_t d = static_cast<size_t>(s.head_dim);
    for (int other : {1, 2, 3})
      for (int p = 0; p < N; ++p)
        for (int g = 0; g < s.kv_heads; ++g)
          for (bool is_v : {false, true}) {
            const auto a = rig.pool.begin() + static_cast<long>(rig.group_at(0, 1, p, is_v, g));
            const auto b = rig.pool.begin() + static_cast<long>(rig.group_at(other, 1, p, is_v, g));
            const bool same = std::equal(a, a + static_cast<long>(d), b);
            if (!same) CHECK(same);
          }
  }
}

// Several rows in one step, with an inactive one; other slots and layers untouched.
TEST(attn_prefill_rows) {
  File f("rows");
  for (const AttnShape& s : kShapes) {
    PrefillRig rig(f.f, s, 4, 128, 2, 4);
    Stats st;
    const std::vector<PRow> rows = {{2, 5, 20}, {-1, 0, 0}, {0, 0, 33}, {3, 47, 1}};
    std::vector<Words> q = prompt(rig, 1, 5, 20);
    append(q, prompt(rig, 2, 0, 33));
    append(q, prompt(rig, 3, 47, 1));
    const PStep r = rig.run_prefill(rows, q, 128, 1);
    check_prefill(rig, r, rows, q, 1, false, st);
    check_no_errors(r);
    if (kCheck) st.check();
  }
}

// Scores of about 1,500, where an FP32 number is 1.2e-4 apart: four channels of every q and k are large, all in one half of
// the head (each half in turn; pairs that turn slowly, so the other half stays small), and gains make every code 11 bits long.
// A grid that is too fine for the large half makes the step sums inexact; a score without its low part, or weights, decay or
// partials that do not all refer to the same maximum, are wrong by up to 6e-5. `ties`: all keys are the same before they are
// turned, so the high parts of the scores tie and the low ones differ; the values do not.
TEST(attn_prefill_large_scores) {
  File f("large_scores");
  for (const AttnShape& s : kShapes)
    for (int half : {0, 1})
      for (bool ties : {false, true})
        for (int chunk : {0, 64}) {
          PrefillRig rig(f.f, s, 1, 128, 1, 1);
          rig.opt.chunk = chunk;
          const int d = s.head_dim, at = half * d / 2 + d / 2 - 4;  // the last four channels of the half
          for (int j = 0; j < 4; ++j) {
            rig.q_gain[static_cast<size_t>(at + j)] = attn_ref::to_bf16(12.0 + 0.0625 * j);
            rig.k_gain[static_cast<size_t>(at + j)] = attn_ref::to_bf16(12.0 + 0.125 * j);
          }
#if TS_ATTN_RECORD == 1
          rig.sync_gains();
#endif
          const std::vector<PRow> rows = {{0, 0, 90}};
          std::vector<Words> q = prompt(rig, 17, 0, 90);
          const size_t D = static_cast<size_t>(d), qd = rig.qdim(), kd = rig.kdim();
          for (size_t t = 0; t < q.size(); ++t)
            for (size_t h = 0; h < (qd + kd) / D; ++h) {
              const bool key = h * D >= qd;
              if (key && ties) std::copy_n(q[0].begin() + static_cast<long>(h * D), D, q[t].begin() + static_cast<long>(h * D));
              if (key && ties && t > 0) continue;
              for (size_t c = 0; c < D; ++c) {
                uint16_t& w = q[t][h * D + c];
                const int j = static_cast<int>(c) - at;
                if (j >= 0 && j < 4) w = attn_ref::to_bf16(20.0 * (1.0 + 0.02 * attn_ref::noise(55, key ? (ties ? h : t * 64 + h) : t * 64 + h, static_cast<uint64_t>(j))));
                else if (ties && !key) w = attn_ref::to_bf16(attn_ref::bf16_value(w) / 64.0);  // the scores differ by little
              }
            }
          const PStep r = rig.run_prefill(rows, q, 128);
          Stats st;
          check_prefill(rig, r, rows, q, 0, false, st);
          check_no_errors(r);
          if (kCheck) {  // the data is what it should be: one large half, one small
            float large = 0, small = 0;
            for (size_t i = 0; i < r.q.size(); ++i) {
              const float x = std::fabs(static_cast<float>(attn_ref::f16_value(r.q[i])));
              float& m = (static_cast<int>(i % D) >= d / 2) == (half == 1) ? large : small;
              m = std::max(m, x);
            }
            CHECK(large > 60.0f && small < 5.0f);
          }
          if (kCheck) {
            std::printf("prefill large scores %s, large half %d%s, chunk %d: worst head %.2e\n", shape_name(s).c_str(), half, ties ? ", tied" : "", chunk, st.head);
            st.check();
          }
        }
}

// Scores of hundreds made of many products of the largest size: the exact sums of the steps add up to more units of the grid
// than an FP32 number counts, so the low part of the sum over the steps matters (with few large channels it is zero).
TEST(attn_prefill_dense_scores) {
  File f("dense_scores");
  for (const AttnShape& s : kShapes)
    for (int chunk : {0, 64}) {
      PrefillRig rig(f.f, s, 1, 128, 1, 1);
      rig.opt.chunk = chunk;
      for (size_t c = 0; c < static_cast<size_t>(s.head_dim); ++c) {
        rig.q_gain[c] = attn_ref::to_bf16(8.0 + 0.03125 * static_cast<double>(c % 16));
        rig.k_gain[c] = attn_ref::to_bf16(8.0 + 0.0625 * static_cast<double>(c % 8));
      }
#if TS_ATTN_RECORD == 1
      rig.sync_gains();
#endif
      const std::vector<PRow> rows = {{0, 0, 90}};
      std::vector<Words> q = prompt(rig, 19, 0, 90);
      const size_t D = static_cast<size_t>(s.head_dim);
      for (size_t t = 0; t < q.size(); ++t)
        for (size_t i = 0; i < rig.qdim() + rig.kdim(); ++i) {
          // one sign pattern in the pairs that turn slowly, zero in the others: no token is far from the others' scores
          const bool slow = i % D % (D / 2) >= D / 2 * 5 / 8;
          q[t][i] = attn_ref::to_bf16(!slow ? 0.0 : (attn_ref::noise(77, 0, i % D) < 0 ? -1.0 : 1.0) * (1.0 + 0.02 * attn_ref::noise(78, t, i)));
        }
      const PStep r = rig.run_prefill(rows, q, 128);
      Stats st;
      check_prefill(rig, r, rows, q, 0, false, st);
      check_no_errors(r);
      if (kCheck) {
        std::printf("prefill dense scores %s, chunk %d: worst head %.2e\n", shape_name(s).c_str(), chunk, st.head);
        st.check();
      }
    }
}

// A few channels with gains far above the others', as trained models have them, and scores of up to about 500. Errors of the step sums
// that go one way, and not the same for every key, do not cancel in the softmax.
TEST(attn_prefill_channel_gains) {
  File f("channel_gains");
  for (const AttnShape& s : kShapes)
    for (double gain : {1.2, 4.0})
      for (int chunk : {0, 64}) {
        PrefillRig rig(f.f, s, 1, 128, 1, 1, gain);
        rig.opt.chunk = chunk;
        for (size_t c = 3; c < static_cast<size_t>(s.head_dim); c += 7) rig.q_gain[c] = rig.k_gain[c] = attn_ref::to_bf16(gain * 4.0);
#if TS_ATTN_RECORD == 1
        rig.sync_gains();
#endif
        const std::vector<PRow> rows = {{0, 0, 90}};
        const std::vector<Words> q = prompt(rig, 23, 0, 90);
        const PStep r = rig.run_prefill(rows, q, 128);
        Stats st;
        check_prefill(rig, r, rows, q, 0, false, st);
        check_no_errors(r);
        if (kCheck) {
          std::printf("prefill channel gains %s, gain %.1f, chunk %d: worst head %.2e\n", shape_name(s).c_str(), gain, chunk, st.head);
          st.check();
        }
      }
}

// What lies behind the chunk, in its last block and in later ones, may be anything: NaN and infinities here.
TEST(attn_prefill_not_finite_behind) {
  File f("behind");
  for (const AttnShape& s : kShapes)
    for (int chunk : {0, 64}) {
      PrefillRig rig(f.f, s, 2, 128, 1, 2);
      rig.opt.chunk = chunk;
      const std::vector<PRow> rows = {{0, 60, 17}, {1, 47, 1}};
      rig.poison(0, 0, 77, 128);
      rig.poison(1, 0, 48, 128);
      std::vector<Words> q = prompt(rig, 3, 60, 17);
      append(q, prompt(rig, 5, 47, 1));
      const PStep r = rig.run_prefill(rows, q, 128);
      Stats st;
      check_prefill(rig, r, rows, q, 0, false, st);
      check_no_errors(r);
      if (kCheck) st.check();
    }
}

// The same tokens cut in chunks in four ways, and as rows of one batch in two orders: how far the outputs (before the BF16
// rounding) are the same bits. A score depends on q, k and nothing else. A value sum takes 16 keys at a time, among them keys the
// token does not see, with weight zero: on gfx12 (and wherever a zero adds nothing) the bits are the same. On gfx11 a zero times a
// negative value is a negative product, which costs a unit of the pair (test_attn_prefill_bound.h), and a key that is not there yet is
// zero instead: the results may differ in the last places. They are within 5e-6 of the reference in every cut, and the KV does not
// change; what differs is counted.
TEST(attn_prefill_same_outputs) {
  File f("same_outputs");
  int32_t gfx = 12;  // the rules the record was made under
#if TS_ATTN_RECORD == 1
  gfx = generation();
#endif
  if (!kCheck) REQUIRE(std::fwrite(&gfx, 4, 1, f.f) == 1);
  else REQUIRE(std::fread(&gfx, 4, 1, f.f) == 1);
  for (const AttnShape& s : kShapes) {
    PrefillRig rig(f.f, s, 6, 128, 1, 2);
    const int N = 70;
    const size_t qd = rig.qdim();
    std::vector<std::vector<float>> out;  // a variant's outputs: [N][Hq d]
    Stats st;
    const std::vector<std::vector<int>> cuts = {{70}, {16, 16, 38}, {1, 47, 22}, {7, 9, 31, 1, 22}};
    for (int c = 0; c < 4; ++c) {
      std::vector<float> all;
      int n = 0;
      for (int len : cuts[static_cast<size_t>(c)]) {
        const std::vector<PRow> rows = {{c, n, len}};
        const std::vector<Words> q = prompt(rig, 31, n, len);
        const PStep r = rig.run_prefill(rows, q, 128, 0, true);
        check_prefill(rig, r, rows, q, 0, true, st);
        check_no_errors(r);
        all.insert(all.end(), r.f32.begin(), r.f32.end());
        n += len;
      }
      out.push_back(all);
    }
    for (int order = 0; order < 2; ++order) {  // beside another row, before it and after it
      const std::vector<PRow> rows = order ? std::vector<PRow>{{5, 0, 33}, {4, 0, N}} : std::vector<PRow>{{4, 0, N}, {5, 0, 33}};
      std::vector<Words> q = prompt(rig, order ? 99 : 31, 0, order ? 33 : N);
      append(q, prompt(rig, order ? 31 : 99, 0, order ? N : 33));
      const PStep r = rig.run_prefill(rows, q, 128);
      check_prefill(rig, r, rows, q, 0, false, st);
      const auto at = r.f32.begin() + static_cast<long>(order ? 33 * qd : 0);
      if (kCheck) out.emplace_back(at, at + static_cast<long>(static_cast<size_t>(N) * qd));
    }
    if (!kCheck) continue;
    st.check();
    const char* names[] = {"one chunk", "16 16 38", "1 47 22", "7 9 31 1 22", "first of two rows", "second of two rows"};
    for (size_t v = 1; v < out.size(); ++v) {
      size_t differ = 0;
      double worst = 0;
      REQUIRE(out[v].size() == out[0].size());
      const size_t D = static_cast<size_t>(s.head_dim);
      for (size_t h = 0; h < out[0].size(); h += D) {
        double num = 0, den = 0;
        for (size_t j = h; j < h + D; ++j) {
          differ += out[v][j] != out[0][j];
          num += std::pow(static_cast<double>(out[v][j]) - out[0][j], 2);
          den += std::pow(static_cast<double>(out[0][j]), 2);
        }
        worst = std::max(worst, std::sqrt(num / den));
      }
      std::printf("prefill %s, %s against one chunk: %zu of %zu outputs differ, worst head by %.2e\n", shape_name(s).c_str(), names[v], differ, out[0].size(), worst);
      if (gfx == 12 || v >= 4) CHECK_EQ(differ, 0u);  // a batch's other rows change nothing anywhere
      CHECK(worst < 5e-6);
    }
  }
}

// The builds of a shape (the 2 % gate compares their speed) give the same bits; the copies have no FP32 output to look at.
TEST(attn_prefill_builds) {
  File f("builds");
  for (const AttnShape& s : kShapes)
    for (int npast : {30, 1010}) {
      PrefillRig rig(f.f, s, 1, 1152, 1, 1);
      const std::vector<PRow> rows = {{0, npast, 20}};
      const std::vector<Words> q = prompt(rig, 4, npast, 20);
      PStep first;
      for (PrefillBuild b : {PrefillBuild::kRuntime, PrefillBuild::kCopy, PrefillBuild::kFixed}) {
        if (s.head_dim == 256 && b != PrefillBuild::kRuntime) continue;  // no exact copy of that shape
        rig.build = b;
        const PStep r = rig.run_prefill(rows, q, 1152);
        if (!kCheck) continue;
        check_no_errors(r);
        if (b == PrefillBuild::kRuntime) {
          first = r;
          Stats st;
          check_prefill(rig, r, rows, q, 0, false, st);
          st.check();
          continue;
        }
        CHECK(r.table_same);
        CHECK(r.out == first.out);
        CHECK(r.changed == first.changed);
        CHECK(r.blocks == first.blocks);
      }
    }
}

TEST(attn_prefill_options) {
  File f("options");
  for (const AttnShape& s : kShapes) {
    PrefillRig rig(f.f, s, 1, 128, 1, 1);
    Stats st;
    rig.pad_qkv = 5;
    rig.pad_out = 3;
    auto one = [&] {
      const std::vector<PRow> rows = {{0, 30, 20}};
      const std::vector<Words> q = prompt(rig, 4, 30, 20);
      const PStep r = rig.run_prefill(rows, q, 128);
      check_prefill(rig, r, rows, q, 0, false, st);
      check_no_errors(r);
    };
    rig.use_gains = false;
    one();
    rig.use_gains = true;
    rig.opt.score_scale = 0.25f;
    one();
    rig.opt.score_scale = 0;
    rig.opt.chunk = 64;  // splits and a combine
    one();
    if (kCheck) st.check();
  }
}

TEST(attn_prefill_errors) {
  File f("errors");
  using namespace ts::model;
  for (const AttnShape& s : kShapes) {
    PrefillRig rig(f.f, s, 3, 128, 1, 3);
    Stats st;
    // a bad row of slot 0 beside a good one of slot 1
    auto one = [&](const char* what, uint32_t want, Expect e, int npast, int ntok, std::vector<Words> q, int kv_len = 128) {
      rig.sync_host();
      const std::vector<PRow> rows = {{0, npast, ntok}, {1, 9, 20}};
      append(q, prompt(rig, 88, 9, 20));
      const PStep r = rig.run_prefill(rows, q, kv_len);
      if (!kCheck) return;
      const int before = test::current_failures();
      for (size_t i = 0; i < r.err.size(); ++i) CHECK_EQ(r.err[i], i == 0 ? want : 0u);
      check_prefill(rig, r, rows, q, 0, false, st, {e, {}});
      if (test::current_failures() != before) std::printf("  in case '%s' %s\n", what, shape_name(s).c_str());
    };
    const Expect all{true, true, -1}, shown{true, false, -1}, none{false, false, -1};
    const std::vector<Words> q = prompt(rig, 5, 30, 24);
    one("none", 0, all, 30, 24, q);
    rig.cap[0] = 53;
    one("last token past the cap", kErrPastCap, none, 30, 24, q);
    rig.cap[0] = 54;
    one("up to the cap", 0, all, 30, 24, q);
    rig.cap[0] = 1 << 20;
    one("past the table", kErrPastCap, none, 110, 24, prompt(rig, 5, 110, 24), 256);
    rig.cap[0] = 128;
    one("past the bucket", kErrPastCap, none, 30, 24, q, 53);
    auto with_block = [&](const char* what, int idx, Expect e) {
      const int32_t keep = rig.table[static_cast<size_t>(idx)];
      rig.table[static_cast<size_t>(idx)] = -1;
      one(what, kErrKvBlockMissing, e, 30, 24, q);
      rig.table[static_cast<size_t>(idx)] = keep;
    };
    with_block("history block missing", 0, {true, false, -1});
    with_block("a block of the chunk missing", 2, {true, false, 2});
    for (size_t at : {size_t{3}, rig.qdim() + 5, rig.qdim() + rig.kdim() + 9})
      for (uint16_t x : {uint16_t{0x7fc0}, uint16_t{0x7f80}}) {
        std::vector<Words> w = q;
        w[11][at] = x;
        one("non-finite input", kErrNonFinite, shown, 30, 24, w);
      }
    std::vector<Words> w = q;
    w[23][rig.qdim() + rig.kdim()] = attn_ref::to_bf16(65536.0);
    one("V past FP16", kErrNonFinite, shown, 30, 24, w);
    if (kCheck) st.check();
  }
}

// Large prompts: one chunk, 512 / 512 / 276 and 47 / 1,253. Too slow to emulate: for the device.
TEST(attn_prefill_long) {
  if (TS_ATTN_RECORD == 2) SKIP("for the device");
  File f("long");
  PrefillRig rig(f.f, kShapes[0], 3, 1300, 1, 1);
  Stats st;
  const std::vector<std::vector<int>> cuts = {{1300}, {512, 512, 276}, {47, 1253}};
  for (int c = 0; c < 3; ++c) {
    int n = 0;
    for (int len : cuts[static_cast<size_t>(c)]) {
      const std::vector<PRow> rows = {{c, n, len}};
      const std::vector<Words> q = prompt(rig, 31, n, len);
      const PStep r = rig.run_prefill(rows, q, bucket(n + len), 0, true);
      check_prefill(rig, r, rows, q, 0, true, st);
      n += len;
    }
  }
  if (kCheck) st.check();
}

#if TS_ATTN_RECORD == 0
// Without a record: what the weight format alone costs, and the refusals.
TEST(attn_prefill_split_weight) {
  double worst = 0, worst16 = 0;
  for (int i = 0; i < 200000; ++i) {
    const float w = static_cast<float>(std::exp(-24.0 * i / 200000.0));
    const SplitWeight s = split_weight(w, f16_round);
    const double e = std::fabs(static_cast<double>(s.hi) + static_cast<double>(s.lo) / 2048 - w);
    worst = std::max(worst, e / std::max(1.0 * w, 1e-4));
    worst16 = std::max(worst16, std::fabs(static_cast<double>(s.hi) - w) / std::max(1.0 * w, 1e-4));
  }
  std::printf("a weight as two FP16: error %.2e of it (of 1e-4 below that); as one: %.2e\n", worst, worst16);
  CHECK(worst < 3e-7);
  CHECK(worst16 > 1e-4);
}

// The score pair and the split grid against their bound. attn_prefill_large_scores and attn_prefill_dense_scores hold the kernels
// to them by their results; test_wmma_probe.cpp asks a device whether a step sum of split operands is exact. Two changes have no
// effect to see, so no test looks for them: each half of a q row on a grid of its own (a step lies in one half, and its sums are
// exact on either grid), and the running maximum without its low part wherever it is used (every weight, the decay and the
// partials then refer to the same other number, and a common factor leaves o / l).
// The score construction: the splits are exact FP16 numbers, step sums of A are exact in every order, and the pair is within
// the derived bound of the exact score, for every order.
TEST(attn_prefill_score_bound) {
  auto is_f16 = [](float x) { return f16_round(x) == x; };
  for (int d : {128, 256})
    for (auto [gain, outliers] : {std::pair<double, double>{1.2, 1.0}, {4.0, 1.0}, {0.02, 12.0}, {1.2, 12.0}, {4.0, 12.0}, {30.0, 12.0}}) {
      const double exact_scale = 1.0 / std::sqrt(static_cast<double>(d));
      const float scale = static_cast<float>(exact_scale), scale_lo = static_cast<float>(exact_scale - static_cast<double>(scale));
      double worst = 0, worst_bound = 0, ratio = 0, smax = 0;
      bool split_ok = true, a_ok = true;
      for (int t = 0; t < 300; ++t) {
        std::vector<float> q, k;
        for (int i = 0; i < d; ++i) {
          const double big = t % 5 == 0 && i % 37 == 0 ? outliers : 1.0;  // a few large channels, as real gains have
          q.push_back(f16_round(static_cast<float>(gain * big * attn_ref::noise(1, t, i))));
          k.push_back(f16_round(static_cast<float>(gain * big * (0.5 * attn_ref::noise(1, t, i) + attn_ref::noise(2, t, i)) * (t % 3 ? 1 : 1e-3))));
        }
        const SplitVec qs(q.data(), d), ks(k.data(), d);
        double exact = 0;
        for (size_t i = 0; i < q.size(); ++i) {
          split_ok = split_ok && is_f16(qs.hi[i]) && is_f16(qs.lo[i]) && is_f16(ks.hi[i]) && is_f16(ks.lo[i]) &&
                     static_cast<double>(qs.hi[i]) + qs.lo[i] / 1024.0 == q[i] && static_cast<double>(ks.hi[i]) + ks.lo[i] / 1024.0 == k[i];
          exact += static_cast<double>(q[i]) * k[i];
        }
        exact *= exact_scale;
        smax = std::max(smax, std::fabs(exact));
        for (int c = 0; c < d; c += 16) {
          float p[16];
          double e = 0;
          for (int i = 0; i < 16; ++i) {
            p[i] = qs.hi[static_cast<size_t>(c + i)] * ks.hi[static_cast<size_t>(c + i)];
            e += p[i];
          }
          for (int o = 0; o < static_cast<int>(Order::kCount); ++o) a_ok = a_ok && step_sum(0.0f, p, static_cast<Order>(o)) == e;
        }
        const double bound = prefill_score_bound(qs.hi, qs.lo, k.data(), ks.hi, ks.lo, d, exact_scale);
        worst_bound = std::max(worst_bound, bound);
        for (int o = 0; o < static_cast<int>(Order::kCount); ++o) {
          const Score2 s = prefill_score(qs, q.data(), ks, k.data(), d, scale, scale_lo, static_cast<Order>(o));
          const double err = std::fabs(static_cast<double>(s.hi) + s.lo - exact);
          worst = std::max(worst, err);
          ratio = std::max(ratio, err / bound);
        }
      }
      std::printf("score pair d %d gain %.2f outliers x%.0f, |score| up to %.3g: worst error %.2e, worst bound %.2e, largest error / bound %.2f\n", d, gain, outliers,
                  smax, worst, worst_bound, ratio);
      CHECK(split_ok);
      CHECK(a_ok);
      CHECK(ratio <= 1.0);
      if (gain <= 4.0 && outliers == 1.0) CHECK(worst_bound < 5e-6);  // the data of the accuracy tests
    }
}

// The same for gfx11, whose step is gfx11_f16.h: the splits are exact FP16 numbers, every rounded step sum of A is exact, and the pair is
// within the derived bound.
TEST(attn_prefill_score_bound_gfx11) {
  const auto step = blocks_test::gfx11_f16_step;
  const auto is_f16 = [](float x) { return f16_round(x) == x; };
  for (int d : {128, 256})
    for (auto [gain, outliers] : {std::pair<double, double>{1.2, 1.0}, {4.0, 1.0}, {0.02, 12.0}, {1.2, 12.0}, {4.0, 12.0}, {30.0, 12.0}, {1e-5, 1.0}, {1e-3, 1.0}}) {
      const double exact_scale = 1.0 / std::sqrt(static_cast<double>(d));
      const float scale = static_cast<float>(exact_scale), scale_lo = static_cast<float>(exact_scale - static_cast<double>(scale));
      double worst = 0, worst_bound = 0, ratio = 0, smax = 0;
      bool split_ok = true, a_ok = true;
      long raw_wrong = 0;
      for (int t = 0; t < 300; ++t) {
        std::vector<float> q, k;
        for (int i = 0; i < d; ++i) {
          const double big = t % 5 == 0 && i % 37 == 0 ? outliers : 1.0;
          q.push_back(f16_round(static_cast<float>(gain * big * attn_ref::noise(1, t, i))));
          k.push_back(f16_round(static_cast<float>((gain < 0.01 ? 4.0 : gain) * big * (0.5 * attn_ref::noise(1, t, i) + attn_ref::noise(2, t, i)) * (t % 3 ? 1 : 1e-3))));
        }
        if (t % 7 == 0)  // the worst steps: all of the largest size, signs that cancel or not
          for (size_t i = 0; i < q.size(); ++i) q[i] = std::copysign(q[0], q[i]), k[i] = std::copysign(k[0], k[i]);
        const SplitVec8 qs(q.data(), d, true), ks(k.data(), d, false);
        const float gq = qs.grid.g, gk = ks.grid.g;
        std::vector<float> kh;  // the hi parts as numbers
        for (float x : ks.hi) kh.push_back(x * gk);
        double exact = 0;
        for (size_t i = 0; i < q.size(); ++i) {
          split_ok = split_ok && is_f16(qs.hi[i]) && is_f16(qs.lo[i]) && is_f16(ks.hi[i]) && is_f16(ks.lo[i]) &&
                     (static_cast<double>(qs.hi[i]) + qs.lo[i] / 256.0) * gq == q[i] && static_cast<double>(kh[i]) + ks.lo[i] / 256.0 == k[i];
          exact += static_cast<double>(q[i]) * k[i];
        }
        exact *= exact_scale;
        smax = std::max(smax, std::fabs(exact));
        float a = 0, al = 0, b = 0;
        for (size_t c = 0; c < q.size(); c += 16) {
          double e = 0;
          for (size_t i = c; i < c + 16; ++i) e += static_cast<double>(qs.hi[i]) * ks.hi[i];
          const float raw = step(0.0f, &qs.hi[c], &ks.hi[c]);
          const float sum = rintf(raw);
          raw_wrong += raw != e;
          a_ok = a_ok && sum == e;
          attn_two_sum(a, al, sum);
          b = b + step(step(0.0f, &qs.hi[c], &ks.lo[c]), &qs.lo[c], &k[c]);
        }
        const Score2 s = attn_score2(a * (gq * gk), al * (gq * gk), b * gq, scale, scale_lo, kSplitLo8);
        const double err = std::fabs(static_cast<double>(s.hi) + s.lo - exact);
        const double bound = prefill_score_bound_gfx11(qs.hi, qs.lo, k.data(), kh, ks.lo, d, exact_scale * gq);
        worst = std::max(worst, err);
        worst_bound = std::max(worst_bound, bound);
        if (bound > 0) ratio = std::max(ratio, err / bound);
      }
      std::printf("gfx11 score pair d %d gain %g outliers x%.0f, |score| up to %.3g: worst error %.2e, worst bound %.2e, largest error / bound %.2f, %ld step sums "
                  "not exact before the rounding\n", d, gain, outliers, smax, worst, worst_bound, ratio, raw_wrong);
      CHECK(split_ok);
      CHECK(a_ok);
      CHECK(ratio <= 1.0);
      if (gain == 4.0) CHECK(raw_wrong > 100);  // the data needs the rounding
      if (d == 128 && gain <= 4.0 && outliers == 1.0) CHECK(worst_bound < 5e-6);  // the data of the accuracy tests
    }
}

// Pairs whose maximum is tied, zero vectors, and the largest FP16 numbers.
TEST(attn_prefill_score_edges) {
  const std::vector<float> zero(128, 0.0f);
  const SplitVec z(zero.data(), 128);
  const Score2 s0 = prefill_score(z, zero.data(), z, zero.data(), 128, 0.0884f, 0.0f, Order::kForward);
  CHECK(s0.hi == 0.0f && s0.lo == 0.0f);
  std::vector<float> one(128, 0.0f);
  one[7] = 5.9604645e-8f;  // the smallest FP16 number
  const SplitVec t(one.data(), 128);
  CHECK(static_cast<double>(t.hi[7]) + t.lo[7] / 1024.0 == 5.9604645e-8f);
  one[7] = 32768.0f;
  const SplitVec big(one.data(), 128);
  CHECK(big.hi[7] == 32768.0f && big.lo[7] == 0.0f);
  for (float x : {65504.0f, -65504.0f, 65472.0f}) {  // the last FP16 numbers: hi must not round up to infinity
    one[7] = x;
    const SplitVec last(one.data(), 128);
    CHECK(std::fabs(last.hi[7]) == 65472.0f && f16_round(last.lo[7]) == last.lo[7]);
    CHECK(static_cast<double>(last.hi[7]) + last.lo[7] / 1024.0 == x);
  }
  const Score2 a{10.0f, 1e-7f}, b{10.0f, -1e-7f};
  CHECK(attn_score_max(a, b).lo == 1e-7f && attn_score_max(b, a).lo == 1e-7f);
  CHECK_NEAR(attn_score_diff(b, a), -2e-7, 1e-12);
}

// What an exact copy is chosen for, and what keeps a step from it.
TEST(attn_prefill_copy_choice) {
  uint16_t w = 0;
  float f = 0;
  AttnPrefillArgs a;
  a.q_gain = a.k_gain = &w;
  a.kv.block_bytes = size_t{4} * 8 * kKvBlockTokens * 128;
  const AttnShape s8{32, 8, 128};
  CHECK(attn_prefill_copy(s8, {}, a) == "32x8x128");
  CHECK(attn_prefill_copy({16, 8, 128}, {}, a) == "16x8x128");
  CHECK(attn_prefill_copy({24, 4, 256}, {}, a).empty());
  CHECK(attn_prefill_copy({32, 4, 128}, {}, a).empty());
  a.qkv_ld = 4096 + 2048;
  a.out_ld = 4096;
  a.k_off = 4096;
  a.v_off = 5120;
  CHECK(attn_prefill_copy(s8, {}, a) == "32x8x128");
  AttnOptions o;
  o.chunk = 512;
  CHECK(attn_prefill_copy(s8, o, a).empty());
  o.chunk = kAttnChunk;
  CHECK(attn_prefill_copy(s8, o, a) == "32x8x128");
  o.norm_eps = 1e-5;
  CHECK(attn_prefill_copy(s8, o, a).empty());
  o = {};
  o.score_scale = 0.1f;
  CHECK(attn_prefill_copy(s8, o, a).empty());
  const auto kept_off = [&](auto change) {
    AttnPrefillArgs b = a;
    change(b);
    return attn_prefill_copy(s8, {}, b).empty();
  };
  CHECK(kept_off([](AttnPrefillArgs& b) { b.qkv_ld += 8; }));
  CHECK(kept_off([](AttnPrefillArgs& b) { b.out_ld += 8; }));
  CHECK(kept_off([](AttnPrefillArgs& b) { b.q_off = 8; }));
  CHECK(kept_off([](AttnPrefillArgs& b) { b.k_off = 0; }));
  CHECK(kept_off([](AttnPrefillArgs& b) { b.v_off = 0; }));
  CHECK(kept_off([](AttnPrefillArgs& b) { b.q_gain = nullptr; }));
  CHECK(kept_off([](AttnPrefillArgs& b) { b.k_gain = nullptr; }));
  CHECK(kept_off([&](AttnPrefillArgs& b) { b.q_codes = &w; }));
  CHECK(kept_off([&](AttnPrefillArgs& b) { b.out_f32 = &f; }));
  CHECK(kept_off([](AttnPrefillArgs& b) { b.kv.block_bytes += 64; }));
}

TEST(attn_prefill_refusals) {
  int32_t i32[8] = {};
  uint32_t err[1] = {};
  uint16_t bf[1] = {};
  uint64_t turns[1] = {};
  AttnPrefillArgs a;
  a.step.rows = 1;
  a.step.tokens = 8;
  a.step.decode = false;
  a.step.kv_len = 64;
  a.step.row_seq = a.step.row_npast = a.step.row_ntok = a.step.row_tok0 = a.step.tok_row = a.step.tok_pos = i32;
  a.seqs = {i32, err, 1};
  a.kv.pool = err;
  a.kv.table = i32;
  a.kv.num_blocks = a.kv.max_seqs = a.kv.layers = a.kv.blocks_per_seq = 1;
  a.kv.block_tokens = 16;
  a.kv.block_bytes = 65536;
  a.kv.heads = 8;
  a.kv.head_dim = 128;
  a.qkv = a.out = bf;
  a.rope = turns;
  a.workspace = err;
  const AttnShape s{32, 8, 128};
  CHECK_OK(attn_prefill_check(s, {}, a));
  auto with = [&](auto f) {
    AttnPrefillArgs x = a;
    f(x);
    return attn_prefill_check(s, {}, x).is_ok();
  };
  CHECK(!with([](AttnPrefillArgs& x) { x.step.decode = true; }));
  CHECK(!with([](AttnPrefillArgs& x) { x.step.tok_row = nullptr; }));
  CHECK(!with([](AttnPrefillArgs& x) { x.workspace = nullptr; }));
  CHECK(!with([](AttnPrefillArgs& x) { x.kv.codec = kKvInt8; }));
  CHECK(!with([](AttnPrefillArgs& x) { x.kv.heads = 4; }));
  CHECK(!with([](AttnPrefillArgs& x) { x.layer = -1; }));
  CHECK(!with([](AttnPrefillArgs& x) { x.qkv_ld = 100; }));
  CHECK(!with([](AttnPrefillArgs& x) { x.out_ld = 4095; }));
  CHECK(with([](AttnPrefillArgs& x) { x.step.pos3 = x.step.tok_pos; }));
  CHECK(!attn_prefill_check({32, 8, 64}, {}, a).is_ok());
  CHECK_EQ(attn_prefill_workspace_bytes(s, {}, 2048, 1024), size_t{2048} * 4096 * 2 + size_t{2048} * 32 * 8 * 132 * 4);
  CHECK_EQ(attn_prefill_workspace_bytes(s, {}, 4, 2048), size_t{4} * 4096 * 2 + size_t{4} * 32 * 8 * 132 * 4);
  AttnOptions fixed_chunk;
  fixed_chunk.chunk = 1024;
  CHECK_EQ(attn_prefill_workspace_bytes(s, fixed_chunk, 2048, 1024), size_t{2048} * 4096 * 2);
  CHECK_EQ(attn_prefill_workspace_bytes(s, fixed_chunk, 4, 2048), size_t{4} * 4096 * 2 + size_t{4} * 32 * 2 * 132 * 4);
}
#endif

}  // namespace
