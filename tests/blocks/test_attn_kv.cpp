// Decode and prefill attention over the KV formats (blocks/attn_kv.h), record and check apart (test_attn_rig.h). Every block
// of the pool is compared whole with what the host format (KvSplit) stores, the q codes with the recipe, and every head vector
// with the FP64 reference over the stored keys and values as the host format reads them back.
//
// TWOSTROKE_KV_FORMAT=name: only that format (both processes the same).
#include <cmath>
#include <cstring>
#include <limits>

#include "blocks/kv_codecs_split.h"
#include "core/test.h"
#include "core/device_error.h"
#include "test_attn_prefill_rig.h"

namespace {

using namespace ts;
using namespace ts::attn_rig;
using Words = std::vector<uint16_t>;
constexpr bool kCheck = TS_ATTN_RECORD == 0;

struct File {
  FILE* f = nullptr;
  explicit File(const std::string& name) {
    const char* dir = std::getenv("TWOSTROKE_ATTN_REC");
    if (!dir && kCheck) SKIP("TWOSTROKE_ATTN_REC is not set");
    REQUIRE(dir != nullptr);
    f = std::fopen((std::string(dir) + "/kv_" + name + ".rec").c_str(), kCheck ? "rb" : "wb");
    REQUIRE(f != nullptr);
#if TS_ATTN_RECORD == 1
    (void)machine();
#endif
  }
  ~File() {
    char c;
    if (f && kCheck) CHECK_EQ(std::fread(&c, 1, 1, f), 0u);  // the whole record was used
    if (f) std::fclose(f);
  }
};

struct Format {
  int id;
  const char* name;
  bool pairs;
  KvEncodeResult (*encode)(const float*, uint8_t*, int, int, bool, int, int);
  void (*decode)(const uint8_t*, int, int, bool, int, int, float*);
  size_t (*f32_at)(int, int, bool, int, int);  // where the group's FP32 scale is in the block, or kNone
};
constexpr size_t kNone = ~size_t{0};
template <class K, class V>
size_t f32_of(KvSplit<K, V>*, int kv_heads, int d, bool is_v, int g, int slot) {
  const size_t n = is_v ? V::kF32Bytes : K::kF32Bytes;
  return n > 0 ? KvSplit<K, V>::place(kv_heads, d, is_v, g, slot).f32 : kNone;
}
const Format kFormats[] = {
#define TS_X(id, ns, split, name, pairs) {id, name, pairs, split::encode_group, split::decode_group, \
   [](int h, int d, bool v, int g, int slot) { return f32_of(static_cast<split*>(nullptr), h, d, v, g, slot); }},
    TS_ATTN_KV_FORMATS(TS_X)
#undef TS_X
};
std::vector<Format> formats() {
  std::vector<Format> r;
  const char* only = std::getenv("TWOSTROKE_KV_FORMAT");
  for (const Format& f : kFormats)
    if (!only || !std::strcmp(only, f.name)) r.push_back(f);
  REQUIRE(!r.empty());
  return r;
}

const AttnShape kShapes[] = {{32, 8, 128}, {16, 8, 128}, {24, 4, 256}};
size_t pool_block(const Format& f, const AttnShape& s) { return (attn_kv_block_bytes(f.id, s.kv_heads, s.head_dim) + 255) / 256 * 256; }

double worst_prefill = 0, worst_decode = 0;

struct KvRig : PrefillRig {
  Format fmt;
  std::vector<float> pair;
  // The pool holds keys and values of every position of every sequence, stored by the host format: keys of about the gains,
  // values of about one, times a size that differs from position to position; a few have an outlier.
  KvRig(FILE* file, const Format& f, AttnShape s, int seqs_, int ctx, int layers_ = 1, int rows_ = 4, double gain_ = 1.2)
      : PrefillRig(file, s, seqs_, ctx, layers_, rows_, gain_, true, pool_block(f, s)), fmt(f) {
#if TS_ATTN_RECORD != 0
    pool.assign(block_bytes / 2 * static_cast<size_t>(num_blocks), 0);
#endif
    for (uint16_t& w : pool) w = 0x3c5a;
    const int d = s.head_dim;
    pair.assign(static_cast<size_t>(d), 1.0f);
    std::vector<float> gains;
    for (int j = 0; j < d; ++j) {  // some channels are much larger than others: that is what pair scales are for
      if (j % 7 == 3) q_gain[static_cast<size_t>(j)] = k_gain[static_cast<size_t>(j)] = attn_ref::to_bf16(gain * 4.0);
      gains.push_back(blk_bf16(k_gain[static_cast<size_t>(j)]));
    }
    kv_pair_scales(gains.data(), d, pair.data());
    if (!fmt.pairs) pair.assign(static_cast<size_t>(d), 1.0f);
    std::vector<float> x(static_cast<size_t>(d));
    for (int q = 0; q < seqs; ++q)
      for (int l = 0; l < layers; ++l)
        for (int p = 0; p < blocks_per_seq * kKvBlockTokens; ++p)
          for (int g = 0; g < s.kv_heads; ++g)
            for (bool is_v : {false, true}) {
              const uint64_t a = static_cast<uint64_t>((((q * 8 + l) * 4096 + p) * 16 + g) * 2 + is_v);
              for (int j = 0; j < d; ++j) {
                x[static_cast<size_t>(j)] = static_cast<float>(attn_ref::noise(301, a, static_cast<uint64_t>(j)));
                if (is_v) x[static_cast<size_t>(j)] *= size_at(p);
                else x[static_cast<size_t>(j)] *= gains[static_cast<size_t>(j)] / pair[static_cast<size_t>(j)];
              }
              if (p % 5 == 4) x[static_cast<size_t>((p * 37 + g) % d)] *= 9.0f;
              REQUIRE(fmt.encode(x.data(), bytes(pool) + at(q, l, p), s.kv_heads, d, is_v, g, p % kKvBlockTokens) == kKvEncodeOk);
            }
#if TS_ATTN_RECORD == 1
    kv_format = fmt.id;
    put(d_pool, 0, pool.data(), pool.size() * 2);
    put(d_shadow, 0, pool.data(), pool.size() * 2);
    sync_gains();
    if (fmt.pairs) {
      d_pair = alloc(pair.size() * 4);
      put(d_pair, 0, pair.data(), pair.size() * 4);
    }
    pool.clear();
#endif
  }
  static float size_at(int p) { return p % 4 == 1 ? 8.0f : p % 4 == 3 ? 0.125f : 1.0f; }
  static uint8_t* bytes(Words& w) { return reinterpret_cast<uint8_t*>(w.data()); }
  // Byte offset of the block of a position.
  size_t at(int seq, int layer, int pos) const { return static_cast<size_t>(block_of(seq, layer, pos)) * block_bytes; }
  int pos_block(int seq, int layer, int pos) const {
    if (pos >= blocks_per_seq * kKvBlockTokens) return -1;
    const int id = block_of(seq, layer, pos);
    return id < num_blocks ? id : -1;
  }
  // What storing a token does: the pool, and the error bits.
  uint32_t store(const attn_ref::Token& t, int seq, int layer, int pos) {
    const int d = shape.head_dim;
    uint32_t bits = 0;
    if (pos_block(seq, layer, pos) < 0) return model::kErrKvBlockMissing;
    std::vector<float> x(static_cast<size_t>(d));
    for (int g = 0; g < shape.kv_heads; ++g)
      for (bool is_v : {false, true}) {
        for (int j = 0; j < d; ++j) {
          const size_t i = static_cast<size_t>(g * d + j);
          x[static_cast<size_t>(j)] = is_v ? static_cast<float>(t.v[i]) : t.fk[i] / pair[static_cast<size_t>(j)];
        }
        if (fmt.encode(x.data(), bytes(pool) + at(seq, layer, pos), shape.kv_heads, d, is_v, g, pos % kKvBlockTokens) != kKvEncodeOk)
          bits |= model::kErrNonFinite;
      }
    return bits;
  }
  uint16_t q_code(const attn_ref::Token& t, size_t i) const {
    const float y = t.fq[i] * pair[i % static_cast<size_t>(shape.head_dim)];
    return attn_ref::to_f16(static_cast<double>(fmt.pairs ? y : t.fq[i]));
  }
  std::vector<double> kv_reference(const attn_ref::Token& t, int seq, int layer, int pos) {
    const int d = shape.head_dim;
    const size_t D = static_cast<size_t>(d), n = static_cast<size_t>(pos) + 1;
    std::vector<double> out(qdim());
    const attn_ref::Spec s = spec();
    std::vector<float> one(D);
    std::vector<double> kv(2 * static_cast<size_t>(shape.kv_heads) * n * D);
    auto group = [&](bool is_v, int g, size_t p) { return &kv[(static_cast<size_t>((is_v ? shape.kv_heads : 0) + g) * n + p) * D]; };
    for (size_t p = 0; p < n; ++p)
      for (int g = 0; g < shape.kv_heads; ++g)
        for (bool is_v : {false, true}) {  // exact: the FP32 scale is taken out, and multiplied in FP64
          uint8_t* blk = bytes(pool) + at(seq, layer, static_cast<int>(p));
          const int slot = static_cast<int>(p) % kKvBlockTokens;
          const size_t f = fmt.f32_at(shape.kv_heads, d, is_v, g, slot);
          float s = 1.0f;
          const float unit = 1.0f;
          if (f != kNone) {
            std::memcpy(&s, blk + f, 4);
            std::memcpy(blk + f, &unit, 4);
          }
          fmt.decode(blk, shape.kv_heads, d, is_v, g, slot, one.data());
          if (f != kNone) std::memcpy(blk + f, &s, 4);
          for (size_t j = 0; j < D; ++j) group(is_v, g, p)[j] = static_cast<double>(one[j]) * static_cast<double>(s);
        }
    parallel(shape.heads, [&](int c) {
      std::vector<double> q(D);
      for (size_t j = 0; j < D; ++j) q[j] = attn_ref::f16_value(q_code(t, static_cast<size_t>(c) * D + j));
      const int g = c / s.group();
      const double *k = group(false, g, 0), *v = group(true, g, 0);
      attn_ref::attend(s, q.data(), static_cast<int64_t>(n),
                       [&](int64_t p, int j) { return k[static_cast<size_t>(p) * D + static_cast<size_t>(j)]; },
                       [&](int64_t p, int j) { return v[static_cast<size_t>(p) * D + static_cast<size_t>(j)]; },
                       &out[static_cast<size_t>(c) * D]);
    });
    return out;
  }
  // Every block: the device's content (what changed, else what was there) is the expected pool.
  void check_pool(const Words& before, const std::vector<int32_t>& changed, const std::vector<Words>& blocks) {
    const size_t n = block_bytes / 2;
    Words got = before;
    for (size_t i = 0; i < changed.size(); ++i)
      std::copy(blocks[i].begin(), blocks[i].end(), got.begin() + static_cast<long>(static_cast<size_t>(changed[i]) * n));
    int wrong = 0;
    for (size_t i = 0; i < got.size(); ++i) wrong += got[i] != pool[i];
    CHECK_EQ(wrong, 0);
  }

  struct Want {
    bool live = true;     // processed (not past a limit)
    bool numbers = true;  // its outputs are compared
    uint32_t bits = 0;    // errors beside those of the stored form
    uint32_t maybe = 0;   // errors that may or may not be there
  };
  // One decode step, recorded or checked.
  void decode(const std::vector<Row>& rows, const std::vector<Words>& qkv, int kv_len, int layer = 0, bool keep = false,
              const std::vector<Want>& want = {}) {
    const Step s = run(Build::kRuntime, rows, qkv, kv_len, layer, keep);
    if (!kCheck) return;
    CHECK(s.table_same);
    const Words before = pool;
    std::vector<attn_ref::Token> toks(rows.size());
    std::vector<uint32_t> err(error.size(), 0), maybe(error.size(), 0);
    for (size_t b = 0; b < rows.size(); ++b) {
      const Want w = b < want.size() ? want[b] : Want{};
      const bool live = rows[b].seq >= 0 && w.live;
      for (size_t i = live ? qdim() : 0; i < out_ld(); ++i) CHECK_EQ(s.out[b][i], kSentinel);
      if (rows[b].seq >= 0) err[static_cast<size_t>(rows[b].seq)] |= w.bits, maybe[static_cast<size_t>(rows[b].seq)] |= w.maybe;
      if (!live) continue;
      toks[b] = token(qkv[b], rows[b].npast);
      uint32_t bits = store(toks[b], rows[b].seq, layer, rows[b].npast);
      int q_wrong = 0;
      for (size_t i = 0; i < qdim(); ++i) {
        const uint16_t q = q_code(toks[b], i);
        const bool inf = (q & 0x7c00) == 0x7c00;
        if (inf) bits |= model::kErrNonFinite;
        if (!kv_copy) q_wrong += inf ? (s.q[b][i] & 0x7c00) != 0x7c00 : s.q[b][i] != q;
      }
      CHECK_EQ(q_wrong, 0);
      err[static_cast<size_t>(rows[b].seq)] |= bits;
    }
    for (size_t i = 0; i < err.size(); ++i) CHECK_EQ(s.err[i] & ~maybe[i], err[i] & ~maybe[i]);
    check_pool(before, s.changed, s.blocks);
    for (size_t b = 0; b < rows.size(); ++b) {
      const Want w = b < want.size() ? want[b] : Want{};
      if (rows[b].seq < 0 || !w.live || !w.numbers) continue;
      const std::vector<double> ref = kv_reference(toks[b], rows[b].seq, layer, rows[b].npast);
      const size_t D = static_cast<size_t>(shape.head_dim);
      for (size_t h = 0; h < qdim(); h += D) {
        double ss = 0;
        for (size_t j = h; j < h + D; ++j) ss += ref[j] * ref[j];
        const double rms = std::sqrt(ss / static_cast<double>(D)) + 1e-30;
        double over = -1;
        for (size_t j = h; j < h + D; ++j) {
          const double e = std::fabs(attn_ref::bf16_value(s.out[b][j]) - ref[j]);
          over = std::max(over, std::isfinite(e) ? (e - 0.5 * attn_ref::bf16_ulp(ref[j])) / rms : 1e9);
        }
        worst_decode = std::max(worst_decode, over);
        CHECK(over < 5e-6);
      }
    }
    if (!keep) pool = before;
  }
  // One prefill step.
  void prefill(const std::vector<PRow>& rows, const std::vector<Words>& qkv, int kv_len, int layer = 0, bool keep = false,
               const std::vector<Want>& want = {}) {
    const PStep s = run_prefill(rows, qkv, kv_len, layer, keep);
    if (!kCheck) return;
    CHECK(s.table_same);
    const Words before = pool;
    std::vector<attn_ref::Token> toks(qkv.size());
    std::vector<uint32_t> err(error.size(), 0), maybe(error.size(), 0);
    size_t t0 = 0;
    for (size_t b = 0; b < rows.size(); ++b) {
      if (rows[b].seq < 0) continue;
      const Want w = b < want.size() ? want[b] : Want{};
      uint32_t bits = w.bits;
      maybe[static_cast<size_t>(rows[b].seq)] |= w.maybe;
      for (int i = 0; i < rows[b].ntok; ++i) {
        const size_t t = t0 + static_cast<size_t>(i);
        int untouched = 0, q_wrong = 0;
        for (size_t c = w.live ? qdim() : 0; c < out_ld(); ++c) untouched += s.out[t * out_ld() + c] != kSentinel;
        CHECK_EQ(untouched, 0);
        if (!w.live) continue;
        toks[t] = token(qkv[t], rows[b].npast + i);
        bits |= store(toks[t], rows[b].seq, layer, rows[b].npast + i);
        for (size_t c = 0; c < qdim(); ++c) {
          const uint16_t q = q_code(toks[t], c), got = s.q[t * qdim() + c];
          const bool inf = (q & 0x7c00) == 0x7c00;
          if (inf) bits |= model::kErrNonFinite;
          if (kv_copy) continue;
          q_wrong += inf ? (got & 0x7c00) != 0x7c00 : got != q;
          if (w.numbers) q_wrong += s.out[t * out_ld() + c] != blk_to_bf16(s.f32[t * qdim() + c]);
        }
        CHECK_EQ(q_wrong, 0);
      }
      err[static_cast<size_t>(rows[b].seq)] |= bits;
      t0 += static_cast<size_t>(rows[b].ntok);
    }
    for (size_t i = 0; i < err.size(); ++i) CHECK_EQ(s.err[i] & ~maybe[i], err[i] & ~maybe[i]);
    check_pool(before, s.changed, s.blocks);
    t0 = 0;
    for (size_t b = 0; b < rows.size(); ++b) {
      if (rows[b].seq < 0) continue;
      const Want w = b < want.size() ? want[b] : Want{};
      for (int i = 0; w.live && w.numbers && i < rows[b].ntok; ++i) {
        const size_t t = t0 + static_cast<size_t>(i), D = static_cast<size_t>(shape.head_dim);
        const std::vector<double> ref = kv_reference(toks[t], rows[b].seq, layer, rows[b].npast + i);
        for (size_t h = 0; h < qdim(); h += D) {
          double num = 0, den = 0;
          for (size_t j = h; j < h + D; ++j) {
            const double x = static_cast<double>(s.f32[t * qdim() + j]) - ref[j];
            num += x * x;
            den += ref[j] * ref[j];
          }
          if (kv_copy) {  // no FP32 result: the BF16 output, as decode
            double over = -1;
            for (size_t j = h; j < h + D; ++j) {
              const double e = std::fabs(attn_ref::bf16_value(s.out[t * out_ld() + j]) - ref[j]);
              over = std::max(over, std::isfinite(e) ? (e - 0.5 * attn_ref::bf16_ulp(ref[j])) / (std::sqrt(den / static_cast<double>(D)) + 1e-30) : 1e9);
            }
            CHECK(over < 5e-6);
            continue;
          }
          const double rel = std::isfinite(num) ? std::sqrt(num / (den + 1e-60)) : 1e9;
          worst_prefill = std::max(worst_prefill, rel);
          CHECK(rel < 5e-6);
        }
      }
      t0 += static_cast<size_t>(rows[b].ntok);
    }
    if (!keep) pool = before;
  }
  // Projections of a position; values as those of the pool: sizes differ, some have an outlier.
  Words tokens_at(uint64_t data, int pos) const {
    Words w = projections(data, pos, static_cast<double>(size_at(pos)));
    if (pos % 5 == 2)
      for (int g = 0; g < shape.kv_heads; ++g) {
        uint16_t& x = w[qdim() + kdim() + static_cast<size_t>(g * shape.head_dim + (pos * 31 + g) % shape.head_dim)];
        x = attn_ref::to_bf16(11.0 * attn_ref::bf16_value(x));
      }
    return w;
  }
  std::vector<Words> prompt(uint64_t data, int npast, int n) const {
    std::vector<Words> r;
    for (int i = 0; i < n; ++i) r.push_back(tokens_at(data, npast + i));
    return r;
  }
};

void summary(const char* what) {
  if (kCheck) std::printf("%s: worst decode head beyond the BF16 rounding %.2e, worst prefill head %.2e\n", what, worst_decode, worst_prefill);
}

void append(std::vector<Words>& a, const std::vector<Words>& b) { a.insert(a.end(), b.begin(), b.end()); }

TEST(attn_kv_decode_positions) {
  File f("decode_positions");
  for (const Format& fmt : formats())
    for (const AttnShape& s : kShapes) {
      KvRig rig(f.f, fmt, s, 1, 208, 1, 1);
      for (int chunk : {0, 64}) {
        rig.opt.chunk = chunk;
        for (int pos : {0, 1, 15, 16, 17, 63, 64, 130, 207}) rig.decode({{0, pos, -1}}, {rig.tokens_at(7, pos)}, 208);
      }
    }
  summary("decode positions");
}

// Over the split limit of the default chunk. The last position of the context.
TEST(attn_kv_decode_long) {
  File f("decode_long");
  for (const Format& fmt : formats()) {
    KvRig rig(f.f, fmt, kShapes[1], 1, 1040, 1, 1);
    for (int pos : {1023, 1024, 1039}) rig.decode({{0, pos, -1}}, {rig.tokens_at(7, pos)}, 1040);
  }
  summary("decode long");
}

// Rows move around, one is inactive, layer 1 of 2; every key and value of the run is the kernel's own.
TEST(attn_kv_decode_rows) {
  File f("decode_rows");
  for (const Format& fmt : formats())
    for (const AttnShape& s : kShapes) {
      KvRig rig(f.f, fmt, s, 3, 48, 2, 4);
      rig.pad_qkv = 5;
      rig.pad_out = 3;
      int n[3] = {0, 14, 31};
      for (int step = 0; step < 6; ++step) {
        std::vector<Row> rows(4);
        std::vector<Words> qkv(4);
        for (int q = 0; q < 3; ++q) {
          if (q == 2 && step % 3 == 0) continue;
          const size_t at = static_cast<size_t>((q + step) % 4);
          rows[at] = {q, n[q], -1};
          qkv[at] = rig.tokens_at(50 + static_cast<uint64_t>(q), n[q]);
          ++n[q];
        }
        rig.decode(rows, qkv, 48, 1, true);
      }
    }
  summary("decode rows");
}

TEST(attn_kv_prefill_chunks) {
  File f("prefill_chunks");
  for (const Format& fmt : formats())
    for (const AttnShape& s : kShapes)
      for (double gain : {1.2, 4.0}) {
        KvRig rig(f.f, fmt, s, 1, 128, 1, 1, gain);
        for (int chunk : {0, 64}) {
          rig.opt.chunk = chunk;
          for (const std::pair<int, int>& c : {std::pair<int, int>{0, 1}, {0, 17}, {5, 20}, {100, 28}})
            rig.prefill({{0, c.first, c.second}}, rig.prompt(9, c.first, c.second), 128);
        }
      }
  summary("prefill chunks");
}

TEST(attn_kv_prefill_rows) {
  File f("prefill_rows");
  for (const Format& fmt : formats())
    for (const AttnShape& s : kShapes) {
      KvRig rig(f.f, fmt, s, 4, 64, 2, 4);
      rig.pad_qkv = 5;
      rig.pad_out = 3;
      std::vector<Words> q = rig.prompt(1, 5, 20);
      append(q, rig.prompt(2, 0, 33));
      append(q, rig.prompt(3, 47, 1));
      rig.prefill({{2, 5, 20}, {-1, 0, 0}, {0, 0, 33}, {3, 47, 1}}, q, 64, 1);
    }
  summary("prefill rows");
}

// The same tokens in chunks of prefill and one by one through decode: the stored bytes are those of the host format both times
// (checked by every step), and what follows reads them.
TEST(attn_kv_prefill_then_decode) {
  File f("prefill_then_decode");
  for (const Format& fmt : formats())
    for (const AttnShape& s : kShapes) {
      KvRig rig(f.f, fmt, s, 2, 48, 1, 2);
      rig.prefill({{0, 0, 19}}, rig.prompt(31, 0, 19), 48, 0, true);
      rig.prefill({{0, 19, 15}}, rig.prompt(31, 19, 15), 48, 0, true);
      for (int p = 0; p < 4; ++p) rig.decode({{1, p, -1}}, {rig.tokens_at(31, p)}, 48, 0, true);
      for (int p = 34; p < 37; ++p) rig.decode({{0, p, -1}}, {rig.tokens_at(31, p)}, 48, 0, true);
    }
  summary("prefill then decode");
}

TEST(attn_kv_options) {
  File f("options");
  for (const Format& fmt : formats())
    for (const AttnShape& s : kShapes) {
      KvRig rig(f.f, fmt, s, 1, 64, 1, 1);
      auto one = [&] {
        rig.prefill({{0, 30, 9}}, rig.prompt(4, 30, 9), 64);
        rig.decode({{0, 33, -1}}, {rig.tokens_at(4, 33)}, 64);
      };
      rig.use_gains = false;
      one();
      rig.use_gains = true;
      rig.opt.score_scale = 0.25f;
      one();
      rig.opt.score_scale = 0;
      // a value that is all zero, and one whose largest is at the end of a wave or in the last wave
      for (int c = 0; c < 4; ++c) {
        Words w = rig.tokens_at(4, 33);
        const size_t v = rig.qdim() + rig.kdim(), d = static_cast<size_t>(s.head_dim);
        for (int g = 0; g < s.kv_heads; ++g)
          for (size_t j = 0; j < d; ++j) {
            uint16_t& x = w[v + static_cast<size_t>(g) * d + j];
            if (c == 0) x = 0;
            if (c == 1 && j == 31) x = attn_ref::to_bf16(40.0);
            if (c == 2 && j == 32) x = attn_ref::to_bf16(-40.0);
            if (c == 3 && j == d - 1) x = attn_ref::to_bf16(-40.0);
          }
        rig.decode({{0, 33, -1}}, {w}, 64);
        rig.prefill({{0, 33, 1}}, {w}, 64);
      }
    }
  summary("options");
}

// The exact copies of the served shapes: the same steps, stored bytes and bar.
TEST(attn_kv_copies) {
  File f("copies");
  for (const Format& fmt : formats())
    for (int i : {0, 1}) {
      KvRig rig(f.f, fmt, kShapes[i], 2, 1104, 1, 2);
      rig.kv_copy = true;
      for (int pos : {0, 16, 47, 130, 1040}) rig.decode({{1, pos, -1}}, {rig.tokens_at(7, pos)}, 1104);
      rig.decode({{1, 40, -1}, {0, 9, -1}}, {rig.tokens_at(3, 40), rig.tokens_at(4, 9)}, 64);
      for (const std::pair<int, int>& c : {std::pair<int, int>{0, 1}, {3, 30}, {1020, 20}}) rig.prefill({{0, c.first, c.second}}, rig.prompt(9, c.first, c.second), 1104);
    }
  summary("copies");
}

TEST(attn_kv_errors) {
  File f("errors");
  using namespace ts::model;
  for (const Format& fmt : formats()) {
    if (fmt.id == kKvPolicyFp16) continue;  // FP16 is written with the infinity in it; it has records of its own
    for (const AttnShape& s : kShapes) {
      KvRig rig(f.f, fmt, s, 3, 64, 1, 3);
      const size_t d = static_cast<size_t>(s.head_dim);
      // slot 0 has the case, slot 1 a good row beside it
      auto both = [&](const KvRig::Want& w, int npast, const Words& token) {
        rig.sync_host();
        rig.decode({{0, npast, -1}, {1, 9, -1}}, {token, rig.tokens_at(88, 9)}, 64, 0, false, {w, {}});
        rig.sync_host();
        std::vector<Words> q = rig.prompt(5, npast - 2, 2);
        q.push_back(token);
        append(q, rig.prompt(5, npast + 1, 1));
        append(q, rig.prompt(88, 9, 3));
        rig.prefill({{0, npast - 2, 4}, {1, 9, 3}}, q, 64, 0, false, {w, {}});
      };
      KvRig::Want none, shown;
      none.live = false;
      none.bits = kErrPastCap;
      shown.numbers = false;
      const Words good = rig.tokens_at(5, 33);
      both({}, 33, good);
      rig.cap[0] = 33;
      both(none, 33, good);
      rig.cap[0] = 64;
      for (int idx : {0, 2}) {  // a block of the history, and the one that is written
        const int32_t keep = rig.table[static_cast<size_t>(idx)];
        rig.table[static_cast<size_t>(idx)] = -1;
        KvRig::Want missing = shown;
        missing.bits = kErrKvBlockMissing;
        both(missing, 33, good);
        rig.table[static_cast<size_t>(idx)] = keep;
      }
      rig.use_gains = false;
      const size_t heads[2] = {0, static_cast<size_t>(s.kv_heads - 1) * d};
      for (bool is_v : {false, true})
        for (size_t head : heads)
          for (size_t j : {size_t{0}, d / 2 + 3, d - 1})
            for (uint16_t x : {uint16_t{0x7f80}, uint16_t{0xff80}, uint16_t{0x7fc0}, attn_ref::to_bf16(-70000.0), uint16_t{0x7f7f}}) {
              if (head && x != 0x7fc0) continue;
              Words w = good;
              w[rig.qdim() + (is_v ? rig.kdim() : 0) + head + j] = x;
              KvRig::Want big = shown;
              if (x == 0x7f7f) big.maybe = kErrNonFinite;  // can be stored, but the scores or the sums of it can be infinite
              both(big, 33, w);
            }
    }
  }
  summary("errors");
}

}  // namespace
