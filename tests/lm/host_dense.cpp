#include "lm/host_dense.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "backend/host/host_backend.h"
#include "blocks/attn_kv.h"
#include "blocks/embed.h"
#include "blocks/kv_codecs_split.h"
#include "blocks/linear.h"
#include "blocks/mlp.h"
#include "blocks/norm.h"
#include "blocks/nvfp4_format.h"
#include "core/device_error.h"

namespace ts {

namespace {
using kernels::dense::DType;

float from_bf16(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
uint16_t to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
float from_f16(uint16_t h) {
  const int s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
  const float v = e == 0 ? std::ldexp(static_cast<float>(m), -24) : e == 31 ? (m ? NAN : INFINITY) : std::ldexp(static_cast<float>(m + 1024), e - 25);
  return s ? -v : v;
}
uint16_t to_f16(float f) {  // nearest, ties to even
  const uint16_t s = std::signbit(f) ? 0x8000 : 0;
  const float a = std::fabs(f);
  if (std::isnan(f)) return 0x7e00;
  if (a >= 65520.0f) return static_cast<uint16_t>(s | 0x7c00);
  if (a < std::ldexp(1.0f, -14)) return static_cast<uint16_t>(s | static_cast<uint16_t>(std::lrint(std::ldexp(a, 24))));
  int e;
  const float m = std::frexp(a, &e);  // a = m 2^e, m in [0.5, 1)
  uint32_t r = static_cast<uint32_t>(std::lrint(std::ldexp(m, 11)));  // 1024..2048
  return static_cast<uint16_t>(s | (((static_cast<uint32_t>(e + 14) << 10) + (r - 1024)) & 0x7fff));
}
float load(const void* p, DType t, size_t i) { return t == DType::kF32 ? static_cast<const float*>(p)[i] : from_bf16(static_cast<const uint16_t*>(p)[i]); }
void store(void* p, DType t, size_t i, float f) {
  if (t == DType::kF32)
    static_cast<float*>(p)[i] = f;
  else
    static_cast<uint16_t*>(p)[i] = to_bf16(f);
}
bool live(const int32_t* tok_row, const int32_t* row_seq, int t, int* seq) {
  const int b = tok_row ? tok_row[t] : 0;
  *seq = b >= 0 ? row_seq[b] : -1;
  return *seq >= 0;
}
Status planned(const char* name) {
  auto& log = test_lm::host_dense_log();
  log.launches += 1;
  return log.fail == name ? device_error("planned fault in %s", name) : Status::ok();
}
}  // namespace

namespace test_lm {
HostDenseLog& host_dense_log() {
  static HostDenseLog log;
  return log;
}
}  // namespace test_lm

namespace blocks {

Status embed(backend::Stream& s, const EmbedArgs& a) {
  TS_RETURN_IF_ERROR(planned("embed"));
  if (!a.table || !a.x || a.width % 8 != 0 || a.ldx < a.width || a.step.tokens < 1) return invalid_argument("embed: bad arguments");
  return backend::host::enqueue(s, "embed", [a] {
    for (int t = 0; t < a.step.tokens; ++t) {
      int seq;
      if (!live(a.step.tok_row, a.step.row_seq, t, &seq)) continue;
      const int id = a.step.input_ids[t];
      const bool ok = id >= 0 && id < a.table_rows;
      if (!ok) a.seqs.error[seq] |= model::kErrBadToken;
      for (int i = 0; i < a.width; ++i)
        store(a.x, a.x_type, static_cast<size_t>(t) * a.ldx + i, ok ? from_bf16(a.table[static_cast<size_t>(id) * a.width + i]) : 0.0f);
    }
  });
}

Status rmsnorm(backend::Stream& s, const NormArgs& a) {
  TS_RETURN_IF_ERROR(planned("rmsnorm"));
  if (!a.x || !a.gain || !a.h || a.width < 1 || a.ldx < a.width || a.ldh < a.width) return invalid_argument("rmsnorm: bad arguments");
  return backend::host::enqueue(s, "rmsnorm", [a] {
    const int rows = a.logit_rows ? a.step.rows : a.step.tokens;
    for (int r = 0; r < rows; ++r) {
      int seq, from = r;
      if (a.logit_rows) {
        seq = a.step.row_seq[r];
        if (seq < 0) continue;
        from = a.step.row_logit[r];
        if (from < 0) {
          std::memset(a.h + static_cast<size_t>(r) * a.ldh, 0, static_cast<size_t>(a.width) * 2);
          continue;
        }
      } else if (!live(a.step.tok_row, a.step.row_seq, r, &seq)) {
        continue;
      }
      double m = 0;
      for (int i = 0; i < a.width; ++i) {
        const double v = load(a.x, a.x_type, static_cast<size_t>(from) * a.ldx + i);
        m += v * v;
      }
      if (!std::isfinite(m)) a.seqs.error[seq] |= model::kErrNonFinite;
      const float scale = static_cast<float>(1.0 / std::sqrt(m / a.width + a.eps));
      for (int i = 0; i < a.width; ++i)
        a.h[static_cast<size_t>(r) * a.ldh + i] = to_bf16(load(a.x, a.x_type, static_cast<size_t>(from) * a.ldx + i) * scale * from_bf16(a.gain[i]));
    }
  });
}

namespace {
// NVFP4: the row out of the kernels' layout, FP32 sums of the exact products, the row's S at the end.
float nvfp4_row_sum(const MatrixDesc& w, int i, const uint16_t* x) {
  const size_t k = static_cast<size_t>(w.k), band = static_cast<size_t>(i / 16) * 16;
  std::vector<uint8_t> codes(k / 2 * 16), scales(k / 16 * 16);
  nvfp4::unpack_codes(static_cast<const uint8_t*>(w.data) + band * (k / 2), w.k, 0, 16, codes.data());
  nvfp4::unpack_scales(static_cast<const uint8_t*>(w.scales) + band * (k / 16), w.k, 0, 16, scales.data());
  const uint8_t *c = &codes[static_cast<size_t>(i % 16) * (k / 2)], *s = &scales[static_cast<size_t>(i % 16) * (k / 16)];
  float f = 0;
  for (size_t j = 0; j < k; ++j) f += nvfp4::e2m1(nvfp4::code_at(c, j)) * nvfp4::e4m3(s[j / 16]) * from_bf16(x[j]);
  for (int g = 0; g < w.num_segments; ++g)
    if (i >= w.segments[g].row_begin && i < w.segments[g].row_end) return f * w.segments[g].scale;
  return NAN;
}
float row_sum(const MatrixDesc& w, int i, const uint16_t* x) {
  if (w.format == MatrixFormat::kNVFP4) return nvfp4_row_sum(w, i, x);
  const uint16_t* r = static_cast<const uint16_t*>(w.data) + static_cast<size_t>(i) * w.k;
  float f = 0;
  for (int j = 0; j < w.k; ++j) f += from_bf16(r[j]) * from_bf16(x[j]);
  return f;
}
}  // namespace

Status linear(backend::Stream& s, const LinearArgs& a) {
  TS_RETURN_IF_ERROR(planned("linear"));
  TS_RETURN_IF_ERROR(check_matrix(a.w, "linear"));
  if (!a.x || !a.y || a.tokens < 1 || a.w.k % 64 != 0 || a.ldx < a.w.k || a.ldy < a.w.n || (a.residual && a.ld_residual < a.w.n))
    return invalid_argument("linear: bad arguments");
  return backend::host::enqueue(s, "linear", [a] {
    for (int t = 0; t < a.tokens; ++t)
      for (int i = 0; i < a.w.n; ++i) {
        float f = row_sum(a.w, i, a.x + static_cast<size_t>(t) * a.ldx);
        if (a.residual) f += load(a.residual, a.y_type, static_cast<size_t>(t) * a.ld_residual + i);
        store(a.y, a.y_type, static_cast<size_t>(t) * a.ldy + i, f);
      }
  });
}

Status swiglu(backend::Stream& s, const SwigluArgs& a) {
  TS_RETURN_IF_ERROR(planned("swiglu"));
  TS_RETURN_IF_ERROR(check_matrix(a.gate, "gate"));
  TS_RETURN_IF_ERROR(check_matrix(a.up, "up"));
  if (!a.h || !a.y || a.gate.n != a.up.n || a.gate.k != a.up.k || a.ldh < a.gate.k || a.ldy < a.gate.n) return invalid_argument("swiglu: bad arguments");
  return backend::host::enqueue(s, "swiglu", [a] {
    for (int t = 0; t < a.tokens; ++t)
      for (int i = 0; i < a.gate.n; ++i) {
        const uint16_t* h = a.h + static_cast<size_t>(t) * a.ldh;
        const float g = row_sum(a.gate, i, h);
        a.y[static_cast<size_t>(t) * a.ldy + i] = to_bf16(g / (1.0f + std::exp(-g)) * row_sum(a.up, i, h));
      }
  });
}

}  // namespace blocks

namespace test_lm {

namespace {

// The pages of one slot and layer, FP16: K[G][16][d], then V[G][16][d].
uint16_t* group(const blocks::KvView& kv, int seq, int layer, int pos, bool v, int g) {
  const int j = pos / kv.block_tokens;
  if (j >= kv.blocks_per_seq) return nullptr;
  const int32_t b = kv.table[(static_cast<size_t>(seq) * kv.layers + layer) * kv.blocks_per_seq + j];
  if (b < 0) return nullptr;
  uint16_t* e = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(kv.pool) + static_cast<size_t>(b) * kv.block_bytes);
  return e + (static_cast<size_t>((v ? kv.heads : 0) + g) * kv.block_tokens + pos % kv.block_tokens) * kv.head_dim;
}

// One group of a compressed format by the host form of it, which says what its kernels store.
uint8_t* block_of(const blocks::KvView& kv, int seq, int layer, int pos) {
  const int j = pos / kv.block_tokens;
  if (j >= kv.blocks_per_seq) return nullptr;
  const int32_t b = kv.table[(static_cast<size_t>(seq) * kv.layers + layer) * kv.blocks_per_seq + j];
  return b < 0 ? nullptr : static_cast<uint8_t*>(kv.pool) + static_cast<size_t>(b) * kv.block_bytes;
}
bool put_group(const blocks::KvView& kv, uint8_t* blk, int pos, bool v, int g, const float* x) {
  using namespace blocks;
#define TS_X(id, ns, split, name, pairs) \
  if (kv.codec == id) return split::encode_group(x, blk, kv.heads, kv.head_dim, v, g, pos % kv.block_tokens) == kKvEncodeOk;
  TS_ATTN_KV_SERVED(TS_X)
#undef TS_X
  return false;
}
void get_group(const blocks::KvView& kv, const uint8_t* blk, int pos, bool v, int g, float* x) {
  using namespace blocks;
#define TS_X(id, ns, split, name, pairs) \
  if (kv.codec == id) split::decode_group(blk, kv.heads, kv.head_dim, v, g, pos % kv.block_tokens, x);
  TS_ATTN_KV_SERVED(TS_X)
#undef TS_X
}

// turns[i]: what pair i turns at each position, as a fraction of a turn.
void attend(const lm::AttentionSpec& sp, const lm::AttentionArgs& a, const std::vector<double>& turns, const float* pairs = nullptr) {
  const bool fp16 = a.kv.codec == blocks::kKvFp16;
  const int d = sp.head_dim, H = sp.heads, G = sp.kv_heads;
  std::vector<float> q(static_cast<size_t>(d));
  auto rotated = [&](const uint16_t* in, const uint16_t* gain, int pos, float* out) {
    double m = 0;
    for (int i = 0; i < d; ++i) m += static_cast<double>(from_bf16(in[i])) * from_bf16(in[i]);
    const double r = 1.0 / std::sqrt(m / d + sp.norm_eps);
    std::vector<double> x(static_cast<size_t>(d));
    for (int i = 0; i < d; ++i) x[static_cast<size_t>(i)] = from_bf16(in[i]) * r * from_bf16(gain[i]);
    const int half = sp.rope_dims / 2;
    for (int i = 0; i < half; ++i) {
      const double at = pos * turns[static_cast<size_t>(i)], th = 6.283185307179586 * (at - std::floor(at));
      const int u = sp.rope_half ? i : 2 * i, w = sp.rope_half ? i + half : 2 * i + 1;
      out[u] = static_cast<float>(x[static_cast<size_t>(u)] * std::cos(th) - x[static_cast<size_t>(w)] * std::sin(th));
      out[w] = static_cast<float>(x[static_cast<size_t>(u)] * std::sin(th) + x[static_cast<size_t>(w)] * std::cos(th));
    }
  };
  auto each = [&](const std::function<void(int t, int seq, int pos)>& fn) {
    for (int t = 0; t < a.step.tokens; ++t) {
      int seq;
      if (live(a.step.tok_row, a.step.row_seq, t, &seq)) fn(t, seq, a.step.tok_pos[t]);
    }
  };
  // Every new key and value first: a chunk's tokens see each other.
  each([&](int t, int seq, int pos) {
    if (pos >= a.seqs.cap[seq]) {
      a.seqs.error[seq] |= model::kErrPastCap;
      return;
    }
    const uint16_t* in = a.qkv + static_cast<size_t>(t) * a.qkv_ld;
    std::vector<float> k(static_cast<size_t>(d));
    for (int g = 0; g < G && !fp16; ++g) {
      uint8_t* blk = block_of(a.kv, seq, a.kv_layer, pos);
      if (!blk) {
        a.seqs.error[seq] |= model::kErrKvBlockMissing;
        continue;
      }
      rotated(in + (H + g) * d, a.k_gain, pos, k.data());
      for (int i = 0; pairs && i < d; ++i) k[static_cast<size_t>(i)] /= pairs[i];
      std::vector<float> v;
      for (int i = 0; i < d; ++i) v.push_back(from_bf16(in[(H + G + g) * d + i]));
      if (host_dense_log().refuse_pos == pos) v[3] = INFINITY;
      if (!put_group(a.kv, blk, pos, false, g, k.data())) a.seqs.error[seq] |= model::kErrNonFinite;
      if (!put_group(a.kv, blk, pos, true, g, v.data())) a.seqs.error[seq] |= model::kErrNonFinite;
    }
    for (int g = 0; g < G && fp16; ++g) {
      uint16_t *kp = group(a.kv, seq, a.kv_layer, pos, false, g), *vp = group(a.kv, seq, a.kv_layer, pos, true, g);
      if (!kp) {
        a.seqs.error[seq] |= model::kErrKvBlockMissing;
        continue;
      }
      rotated(in + (H + g) * d, a.k_gain, pos, k.data());
      for (int i = 0; i < d; ++i) {
        kp[i] = to_f16(k[static_cast<size_t>(i)]);
        vp[i] = to_f16(from_bf16(in[(H + G + g) * d + i]));
      }
    }
  });
  each([&](int t, int seq, int pos) {
    if (pos >= a.seqs.cap[seq]) return;
    const uint16_t* in = a.qkv + static_cast<size_t>(t) * a.qkv_ld;
    std::vector<std::vector<float>> keys, vals;  // [g * (pos + 1) + p], of a compressed format
    for (int g = 0; g < G && !fp16; ++g)
      for (int p = 0; p <= pos; ++p) {
        keys.emplace_back(static_cast<size_t>(d));
        vals.emplace_back(static_cast<size_t>(d));
        const uint8_t* blk = block_of(a.kv, seq, a.kv_layer, p);
        if (!blk) continue;
        get_group(a.kv, blk, p, false, g, keys.back().data());
        get_group(a.kv, blk, p, true, g, vals.back().data());
      }
    for (int c = 0; c < H; ++c) {
      rotated(in + c * d, a.q_gain, pos, q.data());
      for (int i = 0; pairs && i < d; ++i) q[static_cast<size_t>(i)] *= pairs[i];
      const int g = c / (H / G);
      std::vector<double> score(static_cast<size_t>(pos) + 1);
      double top = -INFINITY;
      for (int p = 0; p <= pos; ++p) {
        const uint16_t* kp = fp16 ? group(a.kv, seq, a.kv_layer, p, false, g) : nullptr;
        double dot = 0;
        const size_t at = static_cast<size_t>(g * (pos + 1) + p);
        for (int i = 0; i < d; ++i)
          dot += static_cast<double>(q[static_cast<size_t>(i)]) * (fp16 ? from_f16(kp[i]) : keys[at][static_cast<size_t>(i)]);
        score[static_cast<size_t>(p)] = dot * sp.score_scale;
        top = std::max(top, score[static_cast<size_t>(p)]);
      }
      double sum = 0;
      for (double& x : score) sum += x = std::exp(x - top);
      for (int i = 0; i < d; ++i) {
        double o = 0;
        for (int p = 0; p <= pos; ++p) o += score[static_cast<size_t>(p)] / sum * (fp16 ? from_f16(group(a.kv, seq, a.kv_layer, p, true, g)[i])
                                                                            : vals[static_cast<size_t>(g * (pos + 1) + p)][static_cast<size_t>(i)]);
        a.out[static_cast<size_t>(t) * a.out_ld + c * d + i] = to_bf16(static_cast<float>(o));
      }
    }
  });
}

class HostAttention final : public lm::Attention {
 public:
  explicit HostAttention(HostAttentionOptions o) : opt_(o) {}
  Status allocate(backend::Device& dev, backend::Stream&, const lm::AttentionSpec& spec, const blocks::KvLayout& kv, const lm::Limits&) override {
    if (opt_.refuse) return unimplemented("host attention: planned refusal");
    if (kv.format != "fp16") return unimplemented("host attention: KV %s", kv.format.c_str());
    spec_ = spec;
    TS_ASSIGN_OR_RETURN(workspace_, dev.alloc(1024));
    return Status::ok();
  }
  Status run(backend::Stream& s, const lm::AttentionArgs& a) override {
    TS_RETURN_IF_ERROR(planned("attention"));
    host_dense_log().attention_calls += 1;
    if (opt_.fail_run) return device_error("planned fault in attention");
    if (!a.qkv || !a.out || !a.q_gain || !a.k_gain || a.qkv_ld < spec_.qkv_width() || a.out_ld < spec_.out_width() || a.kv_layer < 0 || a.kv_layer >= a.kv.layers)
      return invalid_argument("host attention: bad arguments");
    const lm::AttentionSpec sp = spec_;
    std::vector<double> turns;
    for (int i = 0; i < sp.rope_dims / 2; ++i) turns.push_back(std::pow(sp.rope_theta, -2.0 * i / sp.rope_dims) / 6.283185307179586);
    return backend::host::enqueue(s, "attention", [sp, a, turns] { attend(sp, a, turns); });
  }

 private:
  HostAttentionOptions opt_;
  lm::AttentionSpec spec_;
  backend::Buffer workspace_;
};

void compare(const blocks::ScoreArgs& a) {
  for (int b = 0; b < a.rows; ++b) {
    const float *x = a.logits + static_cast<size_t>(b) * a.ld, *r = a.ref + static_cast<size_t>(b) * a.ref_ld;
    blocks::ScoreRow o;
    auto best = [&](const float* v, int32_t* ids) {
      std::vector<int> i(static_cast<size_t>(a.vocab));
      for (int k = 0; k < a.vocab; ++k) i[static_cast<size_t>(k)] = k;
      auto at = [&](int k) { return std::isfinite(v[k]) ? v[k] : -INFINITY; };
      std::partial_sort(i.begin(), i.begin() + blocks::kScoreTop, i.end(), [&](int p, int q) { return at(p) > at(q) || (at(p) == at(q) && p < q); });
      std::copy(i.begin(), i.begin() + blocks::kScoreTop, ids);
    };
    best(x, o.top);
    best(r, o.ref_top);
    o.margin = r[o.ref_top[0]] - r[o.ref_top[1]];
    auto lse = [&](const float* v) {
      double top = -INFINITY, sum = 0;
      for (int k = 0; k < a.vocab; ++k)
        if (std::isfinite(v[k])) top = std::max(top, static_cast<double>(v[k]));
      for (int k = 0; k < a.vocab; ++k)
        if (std::isfinite(v[k])) sum += std::exp(v[k] - top);
      return top + std::log(sum);
    };
    const double lx = lse(x), lr = lse(r);
    for (int k = 0; k < a.vocab; ++k) {
      o.bad += !std::isfinite(x[k]);
      o.ref_bad += !std::isfinite(r[k]);
      if (std::isfinite(x[k]) && std::isfinite(r[k])) o.max_abs = std::max(o.max_abs, std::fabs(x[k] - r[k]));
      const double p = std::isfinite(r[k]) ? std::exp(r[k] - lr) : 0.0;
      if (p > 0) o.kl += std::isfinite(x[k]) ? p * ((r[k] - lr) - (x[k] - lx)) : INFINITY;
    }
    a.out[b] = o;
  }
}

}  // namespace

// What both attention launchers share: the arguments as the host attention's, the rotary table read when it runs.
template <class Args>
Status host_block(backend::Stream& s, const blocks::AttnShape& shape, const blocks::AttnOptions& o, const Args& a, bool copy,
                  const float* pairs = nullptr) {
  lm::AttentionSpec sp;
  sp.heads = shape.heads;
  sp.kv_heads = shape.kv_heads;
  sp.head_dim = sp.rope_dims = shape.head_dim;
  sp.norm_eps = o.norm_eps;
  sp.score_scale = o.score_scale > 0 ? o.score_scale : static_cast<float>(1.0 / std::sqrt(static_cast<double>(shape.head_dim)));
  lm::AttentionArgs b;
  b.step = a.step;
  b.seqs = a.seqs;
  b.kv = a.kv;
  b.kv_layer = a.layer;
  b.q_gain = a.q_gain;
  b.k_gain = a.k_gain;
  b.qkv = a.qkv;
  b.qkv_ld = a.qkv_ld ? a.qkv_ld : sp.qkv_width();
  b.out = a.out;
  b.out_ld = a.out_ld ? a.out_ld : sp.out_width();
  const uint64_t* rope = a.rope;  // device memory
  host_dense_log().exact_copies += copy;
  return backend::host::enqueue(s, "attention", [sp, b, rope, pairs] {
    std::vector<double> turns;
    for (int i = 0; i < sp.rope_dims / 2; ++i) turns.push_back(std::ldexp(static_cast<double>(rope[i]), -64));
    attend(sp, b, turns, pairs);
  });
}

Status host_attn_decode(backend::Stream& s, const blocks::AttnShape& shape, const blocks::AttnOptions& o, const blocks::AttnArgs& a) {
  TS_RETURN_IF_ERROR(planned("attention"));
  host_dense_log().attention_calls += 1;
  TS_RETURN_IF_ERROR(blocks::attn_check(shape, o, a));
  return host_block(s, shape, o, a, !blocks::attn_copy(shape, o, a).empty());
}

Status host_attn_prefill(backend::Stream& s, const blocks::AttnShape& shape, const blocks::AttnOptions& o, const blocks::AttnPrefillArgs& a) {
  TS_RETURN_IF_ERROR(planned("attention"));
  host_dense_log().prefill_calls += 1;
  TS_RETURN_IF_ERROR(blocks::attn_prefill_check(shape, o, a));
  return host_block(s, shape, o, a, !blocks::attn_prefill_copy(shape, o, a).empty());
}

template <class Args>
void note_kv(const Args& a, const blocks::AttnKvArgs& kv, const std::string& copy) {
  HostDenseLog& log = host_dense_log();
  log.kv_calls += 1;
  log.kv_codec = a.kv.codec;
  log.kv_layer = a.layer;
  log.kv_pairs = kv.pair_scales;
  log.kv_copy = copy;
}
Status host_attn_decode_kv(backend::Stream& s, const blocks::AttnShape& shape, const blocks::AttnOptions& o, const blocks::AttnArgs& a, const blocks::AttnKvArgs& kv) {
  if (a.kv.codec == blocks::kKvFp16) return host_attn_decode(s, shape, o, a);
  TS_RETURN_IF_ERROR(planned("attention"));
  TS_RETURN_IF_ERROR(blocks::attn_decode_kv_check(shape, o, a, kv));
  const std::string copy = blocks::attn_kv_copy(shape, o, a);
  note_kv(a, kv, copy);
  return host_block(s, shape, o, a, !copy.empty(), kv.pair_scales);
}
Status host_attn_prefill_kv(backend::Stream& s, const blocks::AttnShape& shape, const blocks::AttnOptions& o, const blocks::AttnPrefillArgs& a, const blocks::AttnKvArgs& kv) {
  if (a.kv.codec == blocks::kKvFp16) return host_attn_prefill(s, shape, o, a);
  TS_RETURN_IF_ERROR(planned("attention"));
  TS_RETURN_IF_ERROR(blocks::attn_prefill_kv_check(shape, o, a, kv));
  const std::string copy = blocks::attn_prefill_kv_copy(shape, o, a);
  note_kv(a, kv, copy);
  return host_block(s, shape, o, a, !copy.empty(), kv.pair_scales);
}

lm::MakeAttention host_attention(HostAttentionOptions o) {
  return [o]() -> Result<std::unique_ptr<lm::Attention>> { return std::unique_ptr<lm::Attention>(new HostAttention(o)); };
}

Status host_score_diff(backend::Stream& s, const blocks::ScoreArgs& a, blocks::DiffRow* out) {
  if (!out) return invalid_argument("score_diff: no output");
  return backend::host::enqueue(s, "score_diff", [a, out] {
    for (int b = 0; b < a.rows; ++b) {
      const float *x = a.logits + static_cast<size_t>(b) * a.ld, *r = a.ref + static_cast<size_t>(b) * a.ref_ld;
      blocks::DiffRow o;
      std::vector<int> ids;
      double top = -INFINITY, sum = 0;
      for (int k = 0; k < a.vocab; ++k)
        if (std::isfinite(x[k]) && std::isfinite(r[k])) {
          ids.push_back(k);
          top = std::max(top, static_cast<double>(r[k]));
        }
      for (int k : ids) sum += std::exp(r[k] - top);
      for (int k : ids) {
        const double v = r[k], d = x[k] - v, p = std::exp(v - top) / sum;
        o.n += 1, o.d += d, o.dd += d * d, o.r += v, o.rr += v * v, o.dr += d * v, o.pd += p * d, o.pdd += p * d * d;
        const int band = p > 1e-3 ? 0 : p > 1e-6 ? 1 : p > 1e-9 ? 2 : 3;
        o.band[band].n += 1, o.band[band].d += d, o.band[band].dd += d * d;
        o.max_abs[band] = std::max(o.max_abs[band], static_cast<float>(std::fabs(d)));
        if (o.worst_id < 0 || static_cast<float>(std::fabs(d)) > std::fabs(static_cast<float>(static_cast<double>(o.worst_logit) - o.worst_ref))) {
          o.worst_id = k;
          o.worst_logit = x[k];
          o.worst_ref = r[k];
          o.worst_logp = v - top - std::log(sum);
        }
      }
      for (int k : ids) o.max_dev = std::max(o.max_dev, static_cast<float>(std::fabs(x[k] - static_cast<double>(r[k]) - o.d / o.n)));
      out[b] = o;
    }
  });
}

Status host_score(backend::Stream& s, const blocks::ScoreArgs& a) {
  TS_RETURN_IF_ERROR(blocks::score_check(a));
  return backend::host::enqueue(s, "score", [a] { compare(a); });
}

}  // namespace test_lm

namespace blocks {
Status attn_qsa_update(backend::Stream&, const AttnOptions&, const AttnPrefillArgs&) {
  return unimplemented("host dense attention: no QSA index");
}
Status attn_decode(backend::Stream& s, const AttnShape& shape, const AttnOptions& o, const AttnArgs& a) { return test_lm::host_attn_decode(s, shape, o, a); }
Status attn_prefill(backend::Stream& s, const AttnShape& shape, const AttnOptions& o, const AttnPrefillArgs& a) { return test_lm::host_attn_prefill(s, shape, o, a); }
Status attn_decode_kv(backend::Stream& s, const AttnShape& shape, const AttnOptions& o, const AttnArgs& a, const AttnKvArgs& kv) { return test_lm::host_attn_decode_kv(s, shape, o, a, kv); }
Status attn_prefill_kv(backend::Stream& s, const AttnShape& shape, const AttnOptions& o, const AttnPrefillArgs& a, const AttnKvArgs& kv) { return test_lm::host_attn_prefill_kv(s, shape, o, a, kv); }
}  // namespace blocks
}  // namespace ts
