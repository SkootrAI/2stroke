#include "kernels/attn/attn_ref.h"

#include <algorithm>
#include <cmath>
#include <thread>

#include "kernels/attn/attn_common.h"

namespace ts {
namespace kernels {
namespace attn {
namespace ref {

using namespace ::ts::model;

namespace {

float bf(float x) { return round_bf16(x); }

float tau_of(int64_t p) {
  float r = static_cast<float>(p + 1) / kLogScaleFloor;
  r = std::max(r, 1.0f);
  return std::log(r) * kLogScaleAlpha + 1.0f;
}

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// Scaled L2 clip of one head , result bf16-valued. Returns true if it scaled down.
bool clip_head(const float* raw, const float* scale, int dim, float thr, float tau, bool global, float* out) {
  double ss = 0.0;
  float u[kHeadDim];
  for (int i = 0; i < dim; ++i) {
    u[i] = scale ? raw[i] * scale[i] : raw[i];
    ss += static_cast<double>(u[i]) * u[i];
  }
  const float n = static_cast<float>(std::sqrt(ss));
  const float f = std::min(thr / (n + kClipEps), 1.0f);
  for (int i = 0; i < dim; ++i) {
    float v = bf(u[i] * f);
    if (global) v = bf(v * tau);
    out[i] = v;
  }
  return f < 1.0f;
}

}  // namespace

RefLayer make_test_layer(bool global, uint64_t seed) {
  RefLayer L;
  L.global = global;
  L.q_scale.resize(kQDim);
  L.rel_scale.resize(kHeads * kRelDim);
  L.rel_table.resize(kRelExtent * kRelDim);
  L.k_taps.resize(kKvDim * 4);
  L.v_taps.resize(kKvDim * 4);
  for (int i = 0; i < kQDim; ++i) L.q_scale[i] = 1.0f + bf16_bits_to_f32(test_value_bf16(seed, 1, i, 128, 8));
  for (int i = 0; i < kHeads * kRelDim; ++i)
    L.rel_scale[i] = 1.0f + bf16_bits_to_f32(test_value_bf16(seed, 2, i, 128, 8));
  for (int i = 0; i < kRelExtent * kRelDim; ++i) L.rel_table[i] = test_value_bf16(seed, 3, i, 256, 8);
  const uint32_t tm = global ? 128 : 256;
  for (int i = 0; i < kKvDim * 4; ++i) {
    L.k_taps[i] = bf16_bits_to_f32(test_value_bf16(seed, 4, i, tm, 8));
    L.v_taps[i] = bf16_bits_to_f32(test_value_bf16(seed, 5, i, tm, 8));
  }
  // The clip scales are bf16 in the checkpoint: keep them bf16-valued.
  for (float& x : L.q_scale) x = bf(x);
  for (float& x : L.rel_scale) x = bf(x);
  return L;
}

RefSequence::RefSequence(const RefLayer& layer, uint64_t proj_seed, KvDType dtype)
    : L_(layer), seed_(proj_seed), dtype_(dtype) {}

float RefSequence::proj(int64_t p, int col) const {
  return bf16_bits_to_f32(proj_test_value(seed_, p, static_cast<uint32_t>(col)));
}

void RefSequence::ensure(int64_t p) {
  if (p < have_) return;
  const size_t need = static_cast<size_t>(p + 1) * kKvDim;
  k_.resize(need);
  v_.resize(need);
  kc_.resize(need);
  vc_.resize(need);
  for (int64_t t = have_; t <= p; ++t) {
    for (int kv = 0; kv < 2; ++kv) {
      const int off = kv ? kProjV : kProjK;
      const int woff = kv ? kProjVw : kProjKw;
      const std::vector<float>& taps = kv ? L_.v_taps : L_.k_taps;
      float out[kKvDim];
      for (int c = 0; c < kKvDim; ++c) {
        float z[4];
        for (int l = 0; l < 4; ++l) z[l] = t - l >= 0 ? proj(t - l, off + c) : 0.0f;
        const float* tp = &taps[static_cast<size_t>(c) * 4];
        if (L_.global) {
          // Dynamic conv: W_l = static_w[l][c] + a_t[g*4 + l]; y = sum from lag 0; (y + z) / 3.
          float y = 0.0f;
          for (int l = 0; l < 4; ++l) {
            const float wt = tp[l] + proj(t, woff + (c / kHeadDim) * 4 + l);
            if (l == 0) y = wt * z[0];
            else y += wt * z[l];
          }
          out[c] = bf((y + z[0]) / kDynConvDiv);
        } else {
          // Static conv: checkpoint tap 3 = current token (lag-order tap 0); summed from the oldest.
          float y = tp[3] * z[3];
          y += tp[2] * z[2];
          y += tp[1] * z[1];
          y += tp[0] * z[0];
          out[c] = bf((y + z[0]) / kStaticConvDiv);
        }
      }
      for (int g = 0; g < kKvHeads; ++g) {
        float* x = out + g * kHeadDim;
        double ss = 0.0;
        for (int i = 0; i < kHeadDim; ++i) ss += static_cast<double>(x[i]) * x[i];
        float f;
        if (kv == 0) {
          f = std::min(kQkClip / (static_cast<float>(std::sqrt(ss)) + kClipEps), 1.0f);
          ++k_tot_;
          if (f < 1.0f) ++k_clip_;
        } else {
          const float ms = static_cast<float>(ss / kHeadDim);
          f = 1.0f / std::sqrt(ms + kRmsEps);
        }
        for (int i = 0; i < kHeadDim; ++i) x[i] = bf(x[i] * f);
      }
      float* dst = (kv ? v_.data() : k_.data()) + static_cast<size_t>(t) * kKvDim;
      uint32_t* cd = (kv ? vc_.data() : kc_.data()) + static_cast<size_t>(t) * kKvDim;
      for (int c = 0; c < kKvDim; ++c) {
        if (dtype_ == KvDType::kFp8E4M3) {
          cd[c] = f32_to_e4m3(out[c]);
          dst[c] = e4m3_to_f32(static_cast<uint8_t>(cd[c]));
        } else {
          cd[c] = f32_to_f16_bits(out[c]);
          dst[c] = f16_bits_to_f32(static_cast<uint16_t>(cd[c]));
        }
      }
    }
  }
  have_ = p + 1;
}

void RefSequence::query(int64_t p, float* q, float* rel) const {
  const float tau = tau_of(p);
  float raw[kHeadDim];
  for (int h = 0; h < kHeads; ++h) {
    for (int i = 0; i < kHeadDim; ++i) raw[i] = proj(p, kProjQ + h * kHeadDim + i);
    if (clip_head(raw, &L_.q_scale[h * kHeadDim], kHeadDim, kQkClip, tau, L_.global, q + h * kHeadDim)) ++q_clip_;
    for (int i = 0; i < kRelDim; ++i) raw[i] = proj(p, kProjRel + h * kRelDim + i);
    if (clip_head(raw, &L_.rel_scale[h * kRelDim], kRelDim, kRelClip, tau, L_.global, rel + h * kRelDim)) ++r_clip_;
  }
  q_tot_ += kHeads;
  r_tot_ += kHeads;
}

RefSequence::ClipCounts RefSequence::clip_counts() const {
  ClipCounts c;
  c.q_clipped = q_clip_;
  c.q_total = q_tot_;
  c.r_clipped = r_clip_;
  c.r_total = r_tot_;
  c.k_clipped = k_clip_;
  c.k_total = k_tot_;
  return c;
}

void RefSequence::attend_head(int64_t p, int h, const float* q, const float* rel, bool round_weights,
                              float* out) const {
  const int g = h / kGqa;
  const int64_t lo = L_.global ? 0 : std::max<int64_t>(0, p - (kWindow - 1));
  const int64_t cnt = p - lo + 1;
  std::vector<float> sc(static_cast<size_t>(cnt));
  const float* qh = q + h * kHeadDim;
  const float* sh = rel + h * kRelDim;
  const float sink = proj(p, kProjSink + h);
  float mx = sink;
  for (int64_t j = 0; j < cnt; ++j) {
    const float* kr = key(lo + j) + g * kHeadDim;
    double d = 0.0;
    for (int i = 0; i < kHeadDim; ++i) d += static_cast<double>(qh[i]) * kr[i];
    float x = bf(static_cast<float>(d));
    x = bf(x * kAttnScale);
    const int64_t delta = p - (lo + j);
    if (delta < kRelExtent) {
      float b = 0.0f;
      for (int i = 0; i < kRelDim; ++i) b += sh[i] * bf16_bits_to_f32(L_.rel_table[delta * kRelDim + i]);
      x = bf(x + bf(b));
    }
    sc[j] = x;
    mx = std::max(mx, x);
  }
  double sum = std::exp(static_cast<double>(sink) - mx);
  for (int64_t j = 0; j < cnt; ++j) {
    sc[j] = static_cast<float>(std::exp(static_cast<double>(sc[j]) - mx));
    sum += sc[j];
  }
  double acc[kHeadDim] = {};
  for (int64_t j = 0; j < cnt; ++j) {
    const double w = round_weights ? bf(static_cast<float>(sc[j] / sum)) : sc[j] / sum;
    const float* vr = value(lo + j) + g * kHeadDim;
    for (int i = 0; i < kHeadDim; ++i) acc[i] += w * vr[i];
  }
  for (int i = 0; i < kHeadDim; ++i) {
    const float o = bf(static_cast<float>(acc[i]));
    const float gate = sigmoid(proj(p, kProjGate + h * kHeadDim + i));
    out[h * kHeadDim + i] = bf(o * gate);
  }
}

void RefSequence::attend(int64_t p, bool round_weights, float* out) const {
  float q[kQDim], rel[kHeads * kRelDim];
  query(p, q, rel);
  for (int h = 0; h < kHeads; ++h) attend_head(p, h, q, rel, round_weights, out);
}

void RefSequence::attend_many(const std::vector<int64_t>& positions, bool round_weights,
                              std::vector<float>* out) const {
  const size_t nq = positions.size();
  out->assign(nq * kQDim, 0.0f);
  std::vector<float> qs(nq * kQDim), rs(nq * kHeads * kRelDim);
  for (size_t i = 0; i < nq; ++i) query(positions[i], &qs[i * kQDim], &rs[i * kHeads * kRelDim]);
  const size_t tasks = nq * kHeads;
  unsigned nt = std::thread::hardware_concurrency();
  if (nt == 0) nt = 4;
  if (nt > 64) nt = 64;
  std::vector<std::thread> pool;
  for (unsigned w = 0; w < nt; ++w) {
    pool.emplace_back([&, w]() {
      for (size_t task = w; task < tasks; task += nt) {
        const size_t i = task / kHeads;
        const int h = static_cast<int>(task % kHeads);
        attend_head(positions[i], h, &qs[i * kQDim], &rs[i * kHeads * kRelDim], round_weights,
                    out->data() + i * kQDim);
      }
    });
  }
  for (auto& th : pool) th.join();
}

}  // namespace ref
}  // namespace attn
}  // namespace kernels
}  // namespace ts
