// A prefill step over the decode tests' Rig (test_attn_rig.h): recorded on a device or on the host device layer
// (test_attn_prefill_device.inc), or emulated here, and checked.
#pragma once

#include "blocks/attn_prefill.h"
#include "test_attn_rig.h"
#include "test_prefill_fixed.h"

namespace ts {
namespace attn_rig {

#if TS_ATTN_RECORD == 1
// The generation a record is made under: 11 for a gfx11 device and for the emulation of its matrix step, else 12.
inline int32_t generation() {
  const char* order = std::getenv("TWOSTROKE_EMU_ORDER");
  if (order && !std::strcmp(order, "8") && machine().dev->info().arch == "host") return 11;
  return machine().dev->info().arch.compare(0, 5, "gfx11") == 0 ? 11 : 12;
}
#endif

struct PRow {
  int seq = -1;
  int npast = 0;
  int ntok = 0;
};

// How the emulation multiplies weights and values.
enum class Weights { kFp32, kSplit, kFp16 };

struct PStep {
  std::vector<uint16_t> out;  // [T][out_ld]
  std::vector<float> f32;     // [T][Hq d]
  std::vector<uint16_t> q;    // [T][Hq d]
  std::vector<uint32_t> err;
  std::vector<int32_t> changed;
  std::vector<std::vector<uint16_t>> blocks;
  bool table_same = false;
};

constexpr float kF32Sentinel = -12345.5f;

inline float f16_round(float x) { return static_cast<float>(attn_ref::f16_value(attn_ref::to_f16(static_cast<double>(x)))); }

// The order in which a matrix step adds its 16 products (the hardware's is not documented). In each, the accumulator comes
// first, in the middle of the order, or last.
enum class Order { kForward, kBackward, kTree, kOddEven, kShuffled, kSorted, kAccLast, kAccMiddle, kCount };
inline const char* order_name(Order o) {
  const char* n[] = {"in order", "backward", "tree", "odd then even", "shuffled", "by size, largest first", "accumulator last",
                     "accumulator in the middle"};
  return n[static_cast<int>(o)];
}
inline float step_sum(float acc, const float* p, Order o) {
  float v[16];
  std::copy_n(p, 16, v);
  if (o == Order::kTree || o == Order::kAccLast) {
    for (int n = 8; n > 0; n /= 2)
      for (int e = 0; e < n; ++e) v[e] = v[e] + v[e + n];
    return v[0] + acc;
  }
  if (o == Order::kSorted) std::sort(v, v + 16, [](float a, float b) { return std::fabs(a) > std::fabs(b); });
  float s = o == Order::kAccMiddle ? 0.0f : acc;
  for (int e = 0; e < 16; ++e) {
    if (o == Order::kAccMiddle && e == 8) s = s + acc;
    const int i = o == Order::kBackward ? 15 - e : o == Order::kOddEven ? (e < 8 ? 2 * e + 1 : 2 * e - 16) : o == Order::kShuffled ? (e * 7 + 3) & 15 : e;
    s = s + v[i];
  }
  return s;
}

struct SplitVec {
  std::vector<float> hi, lo;
  SplitVec(const float* x, int d) {
    float m = 0;
    for (int i = 0; i < d; ++i) m = std::fmax(m, std::fabs(x[i]));
    const SplitGrid g = split_grid(m);
    for (int i = 0; i < d; ++i) {
      const SplitElem e = split_elem(x[i], g);
      hi.push_back(e.hi);
      lo.push_back(e.lo);
    }
  }
};

// The split of gfx11: of a query or a key.
struct SplitVec8 {
  std::vector<float> hi, lo;
  SplitGrid grid;
  SplitVec8(const float* x, int d, bool is_q) {
    float m = 0;
    for (int i = 0; i < d; ++i) m = std::fmax(m, std::fabs(x[i]));
    grid = split_grid8(m);
    for (int i = 0; i < d; ++i) {
      const SplitElem e = is_q ? split_q8(x[i], grid) : split_k8(x[i], grid);
      hi.push_back(e.hi);
      lo.push_back(e.lo);
    }
  }
};

inline Score2 prefill_score(const SplitVec& q, const float* qf, const SplitVec& k, const float* kf, int d, float scale, float scale_lo,
                            Order o) {
  (void)qf;
  float a = 0, al = 0, b = 0;
  for (int c = 0; c < d; c += 16) {
    float pa[16], p1[16], p2[16];
    for (int e = 0; e < 16; ++e) {
      pa[e] = q.hi[static_cast<size_t>(c + e)] * k.hi[static_cast<size_t>(c + e)];
      p1[e] = q.hi[static_cast<size_t>(c + e)] * k.lo[static_cast<size_t>(c + e)];
      p2[e] = q.lo[static_cast<size_t>(c + e)] * kf[c + e];
    }
    attn_two_sum(a, al, step_sum(0.0f, pa, o));
    b = b + step_sum(step_sum(0.0f, p1, o), p2, o);
  }
  return attn_score2(a, al, b, scale, scale_lo);
}

struct PSoft {
  Score2 m{-INFINITY, 0.0f};
  float l = 0;
  std::vector<float> o;
};
inline PSoft prefill_combine(const std::vector<PSoft>& parts, int d) {
  PSoft r;
  r.o.assign(static_cast<size_t>(d), 0.0f);
  for (const PSoft& p : parts)
    if (p.m.hi != -INFINITY) r.m = r.m.hi == -INFINITY ? p.m : attn_score_max(r.m, p.m);
  for (const PSoft& p : parts) {
    const float f = p.m.hi == -INFINITY ? 0.0f : std::exp(attn_score_diff(p.m, r.m));
    r.l += p.l * f;
    for (size_t j = 0; j < r.o.size(); ++j) r.o[j] += p.o[j] * f;
  }
  return r;
}

// One query over keys [kb, ke), blocks of 16 keys one after the other.
template <class Key, class Value>
PSoft prefill_split(const SplitVec& qs, const float* q, int d, float scale, float scale_lo, int kb, int ke, Weights mode, Order order,
                    Key key, Value value) {
  PSoft a;
  const size_t D = static_cast<size_t>(d);
  a.o.assign(D, 0.0f);
  for (int k0 = kb; k0 < ke; k0 += 16) {
    Score2 x[16], mn = a.m;
    for (int i = 0; i < 16; ++i) {
      const float* k = k0 + i < ke ? key(k0 + i) : nullptr;
      x[i] = {-INFINITY, 0.0f};
      if (!k) continue;
      x[i] = prefill_score(qs, q, SplitVec(k, d), k, d, scale, scale_lo, order);
      mn = mn.hi == -INFINITY ? x[i] : attn_score_max(mn, x[i]);
    }
    const float alpha = a.m.hi == -INFINITY ? 0.0f : std::exp(attn_score_diff(a.m, mn));
    a.m = mn;
    a.l *= alpha;
    for (float& y : a.o) y *= alpha;
    float w[16] = {}, v16[16][256] = {};
    for (int i = 0; i < 16; ++i) {
      if (x[i].hi == -INFINITY) continue;
      w[i] = std::exp(attn_score_diff(x[i], mn));
      a.l += w[i];
      std::copy_n(value(k0 + i), d, v16[i]);
    }
    // two matrix steps over the block's 16 keys
    for (size_t j = 0; j < D; ++j) {
      float ph[16], pl[16], exact = 0;
      for (int i = 0; i < 16; ++i) {
        const SplitWeight s = split_weight(w[i], f16_round);
        ph[i] = s.hi * v16[i][j];
        pl[i] = s.lo * v16[i][j];
        exact = std::fma(w[i], v16[i][j], exact);
      }
      if (mode == Weights::kFp32) a.o[j] += exact;
      else a.o[j] += step_sum(0.0f, ph, order) + (mode == Weights::kSplit ? step_sum(0.0f, pl, order) * (1.0f / kSplitScale) : 0.0f);
    }
  }
  return a;
}

struct PrefillRig : Rig {
  using Rig::Rig;
  Weights weights = Weights::kSplit;
  Order order = Order::kForward;
  PrefillBuild build = PrefillBuild::kRuntime;  // the emulation has one

  static int tokens(const std::vector<PRow>& rows) {
    int t = 0;
    for (const PRow& r : rows) t += r.seq >= 0 ? r.ntok : 0;
    return t;
  }
  // Keys and values of positions [from, to) of a sequence become NaN and infinities, in the pool and in its copy.
  void poison(int seq, int layer, int from, int to) {
    const uint16_t bad[3] = {0x7e00, 0x7c00, 0xfc00};
    const size_t d = static_cast<size_t>(shape.head_dim);
    std::vector<uint16_t> x(d);
    for (int p = from; p < to; ++p)
      for (int g = 0; g < shape.kv_heads; ++g)
        for (bool is_v : {false, true}) {
          for (size_t j = 0; j < d; ++j) x[j] = bad[(j + static_cast<size_t>(p)) % 3];
          const size_t at = group_at(seq, layer, p, is_v, g);
#if TS_ATTN_RECORD == 1
          put(d_pool, at * 2, x.data(), d * 2);
          put(d_shadow, at * 2, x.data(), d * 2);
#else
          std::copy(x.begin(), x.end(), pool.begin() + static_cast<long>(at));
#endif
        }
  }
  // qkv: one row of projections a token, rows after each other.
#if TS_ATTN_RECORD == 2
  PStep run_prefill(const std::vector<PRow>& rows, const std::vector<std::vector<uint16_t>>& qkv, int kv_len, int layer = 0,
                    bool keep = false) {
    if (dev_err.empty()) dev_err = error;
    const std::vector<uint16_t> before = pool;
    const double exact_scale = opt.score_scale > 0 ? static_cast<double>(opt.score_scale) : 1.0 / std::sqrt(static_cast<double>(shape.head_dim));
    const float scale_lo = static_cast<float>(exact_scale - static_cast<double>(static_cast<float>(exact_scale)));
    const int R = shape.heads / shape.kv_heads, d = shape.head_dim, chunk = opt.chunk ? opt.chunk : kAttnChunk;
    const size_t D = static_cast<size_t>(d), T = qkv.size();
    const float scale = opt.score_scale > 0 ? opt.score_scale : static_cast<float>(1.0 / std::sqrt(static_cast<double>(d)));
    std::vector<uint16_t> out(T * out_ld(), kSentinel), q(T * qdim(), kSentinel);
    std::vector<float> f32(T * qdim(), kF32Sentinel);
    std::vector<float> lut;
    for (int h = 0; h < 65536; ++h) lut.push_back(static_cast<float>(attn_ref::f16_value(static_cast<uint16_t>(h))));
    auto block = [&](int seq, int pos) {
      if (pos >= blocks_per_seq * kKvBlockTokens) return -1;
      const int id = block_of(seq, layer, pos);
      return id >= 0 && id < num_blocks ? id : -1;
    };
    size_t t0 = 0;
    for (const PRow& r : rows) {
      if (r.seq < 0) continue;
      const size_t first = t0;
      t0 += static_cast<size_t>(r.ntok);
      if (r.seq >= seqs) continue;
      uint32_t& err = dev_err[static_cast<size_t>(r.seq)];
      const int end = r.npast + r.ntok;
      if (r.npast < 0 || end > cap[static_cast<size_t>(r.seq)] || end > blocks_per_seq * kKvBlockTokens || end > kv_len) {
        err |= model::kErrPastCap;
        continue;
      }
      for (int p = 0; p < end; p += kKvBlockTokens)
        if (block(r.seq, p) < 0) err |= model::kErrKvBlockMissing;
      auto inf = [](uint16_t h) { return (h & 0x7c00) == 0x7c00; };
      for (int i = 0; i < r.ntok; ++i) {
        const size_t t = first + static_cast<size_t>(i);
        const attn_ref::Token tok = token(qkv[t], r.npast + i);
        bool bad = false;
        for (size_t c = 0; c < qdim(); ++c) {
          q[t * qdim() + c] = attn_ref::to_f16(static_cast<double>(tok.fq[c]));
          bad = bad || inf(q[t * qdim() + c]);
        }
        const bool own = block(r.seq, r.npast + i) >= 0;
        for (int g = 0; g < shape.kv_heads; ++g)
          for (size_t c = 0; c < D; ++c) {
            const size_t at = static_cast<size_t>(g) * D + c;
            const uint16_t k = attn_ref::to_f16(static_cast<double>(tok.fk[at])), v = attn_ref::to_f16(tok.v[at]);
            bad = bad || inf(k) || inf(v);
            if (!own || mutate("no_write")) continue;
            pool[group_at(r.seq, layer, r.npast + i, false, g) + c] = k;
            pool[group_at(r.seq, layer, r.npast + i, true, g) + c] = v;
          }
        if (bad) err |= model::kErrNonFinite;
      }
      parallel(16, [&](int part) {
        for (int i = part; i < r.ntok; i += 16) {
          const size_t t = first + static_cast<size_t>(i);
          const int pos = r.npast + i;
          std::vector<float> qv(D), kb(D), vb(D);
          for (int c = 0; c < shape.heads; ++c) {
            for (size_t j = 0; j < D; ++j) qv[j] = lut[q[t * qdim() + static_cast<size_t>(c) * D + j]];
            auto load = [&](int p, bool is_v, std::vector<float>& to) -> const float* {
              if (block(r.seq, p) < 0) return nullptr;
              const size_t at = group_at(r.seq, layer, p, is_v, c / R);
              for (size_t j = 0; j < D; ++j) to[j] = lut[pool[at + j]];
              return to.data();
            };
            const int last = mutate("sees_next") && i + 1 < r.ntok ? pos + 2 : pos + 1;
            const SplitVec qs(qv.data(), d);
            std::vector<PSoft> parts;
            for (int s = 0; s * chunk < last; ++s)
              parts.push_back(prefill_split(qs, qv.data(), d, scale, scale_lo, s * chunk, std::min((s + 1) * chunk, last), weights, order,
                                            [&](int p) { return load(p, false, kb); }, [&](int p) { return load(p, true, vb); }));
            const PSoft a = parts.size() > 1 ? prefill_combine(parts, d) : parts[0];
            for (size_t j = 0; j < D; ++j) {
              const float o = a.o[j] / a.l;
              f32[t * qdim() + static_cast<size_t>(c) * D + j] = o;
              out[t * out_ld() + static_cast<size_t>(c) * D + j] = blk_to_bf16(o);
            }
          }
        }
      });
      for (size_t i = first * qdim(); i < t0 * qdim(); ++i)
        if (!blk_finite(f32[i])) err |= model::kErrNonFinite;
      if (mutate("k_code")) pool[group_at(r.seq, layer, r.npast, false, 1) + 5] ^= 1;
      if (mutate("v_code")) pool[group_at(r.seq, layer, end - 1, true, 1) + 5] ^= 1;
      if (mutate("q_record")) q[first * qdim() + 3] ^= 1;
      if (mutate("out_code")) out[first * out_ld() + 1] ^= 64;
      if (mutate("f32_1e5")) f32[first * qdim() + 1] *= 1.0002f;
    }
    if (mutate("stray_block")) pool.back() ^= 1;
    if (mutate("past_the_chunk") && rows[0].seq >= 0 && block(rows[0].seq, rows[0].npast + rows[0].ntok) >= 0)
      pool[group_at(rows[0].seq, layer, rows[0].npast + rows[0].ntok, false, 0)] ^= 1;
    write(out.data(), out.size() * 2);
    write(f32.data(), f32.size() * 4);
    write(q.data(), q.size() * 2);
    std::vector<uint32_t> e = dev_err;
    if (mutate("error_lost"))
      for (uint32_t& x : e) x = 0;
    if (mutate("error_other_slot")) e.back() |= 1;
    write(e.data(), e.size() * 4);
    std::vector<int32_t> changed;
    const size_t n = block_bytes / 2;
    for (int b = 0; b < num_blocks; ++b)
      if (std::memcmp(&pool[static_cast<size_t>(b) * n], &before[static_cast<size_t>(b) * n], block_bytes)) changed.push_back(b);
    const int32_t head[2] = {static_cast<int32_t>(changed.size()), mutate("table") ? 0 : 1};
    write(head, 8);
    for (int32_t b : changed) {
      write(&b, 4);
      write(&pool[static_cast<size_t>(b) * n], block_bytes);
    }
    if (!keep) pool = before;
    return PStep{};
  }
#elif TS_ATTN_RECORD == 0
  PStep run_prefill(const std::vector<PRow>&, const std::vector<std::vector<uint16_t>>& qkv, int, int = 0, bool = false) {
    PStep s;
    const size_t T = qkv.size();
    s.out.resize(T * out_ld());
    s.f32.resize(T * qdim());
    s.q.resize(T * qdim());
    s.err.resize(error.size());
    read(s.out.data(), s.out.size() * 2);
    read(s.f32.data(), s.f32.size() * 4);
    read(s.q.data(), s.q.size() * 2);
    read(s.err.data(), s.err.size() * 4);
    int32_t head[2];
    read(head, 8);
    s.table_same = head[1] == 1;
    if (head[0] < 0 || head[0] > num_blocks) std::exit(4);
    for (int i = 0; i < head[0]; ++i) {
      int32_t id;
      read(&id, 4);
      if (id < 0 || id >= num_blocks) std::exit(4);
      s.changed.push_back(id);
      s.blocks.emplace_back(block_bytes / 2);
      read(s.blocks.back().data(), block_bytes);
    }
    return s;
  }
#else
#include "test_attn_prefill_device.inc"
#endif
};

}  // namespace attn_rig
}  // namespace ts
