#include "vision/vision_ref.h"

#include <algorithm>
#include <cmath>

#include "ref/gemm.h"
#include "ref/parallel.h"
#include "vision/bf16.h"

namespace ts {
namespace vision {

namespace {

using weights::TensorInfo;

std::vector<float> to_f32(const weights::WeightFile& f, const TensorInfo* t) {
  const uint16_t* p = weights::host_bf16(f, t);
  std::vector<float> o(static_cast<size_t>(t->numel()));
  for (size_t i = 0; i < o.size(); ++i) o[i] = bf16_to_f32(p[i]);
  return o;
}

ref::Bf16Rows rows(const weights::WeightFile& f, const TensorInfo* t) {
  return ref::Bf16Rows(weights::host_bf16(f, t), t->shape[0], t->shape[1]);
}

// y = bf16(x W^T + b) (b optional), x [m][k].
std::vector<float> linear(const std::vector<float>& x, int64_t m, const weights::WeightFile& f, const TensorInfo* w,
                          const TensorInfo* b) {
  const int64_t n = w->shape[0];
  std::vector<float> y(static_cast<size_t>(m * n));
  ref::matmul(x.data(), m, rows(f, w), y.data(), ref::Pool::global());
  std::vector<float> bias = b ? to_f32(f, b) : std::vector<float>();
  for (int64_t i = 0; i < m; ++i)
    for (int64_t j = 0; j < n; ++j) {
      float& v = y[static_cast<size_t>(i * n + j)];
      v = round_bf16(b ? v + bias[static_cast<size_t>(j)] : v);
    }
  return y;
}

std::vector<float> layer_norm(const std::vector<float>& x, int64_t m, const weights::WeightFile& f, const TensorInfo* w,
                              const TensorInfo* b) {
  const int D = kVisHidden;
  const std::vector<float> wf = to_f32(f, w), bf = to_f32(f, b);
  std::vector<float> y(x.size());
  ref::Pool::global().parallel_for(m, [&](int64_t i) {
    const float* r = &x[static_cast<size_t>(i) * D];
    float s = 0.0f;
    for (int j = 0; j < D; ++j) s += r[j];
    const float mean = s / D;
    float q = 0.0f;
    for (int j = 0; j < D; ++j) {
      const float d = r[j] - mean;
      q += d * d;
    }
    const float rstd = 1.0f / std::sqrt(q / D + kLnEps);
    for (int j = 0; j < D; ++j) {
      const float n = (r[j] - mean) * rstd;
      const float t = n * wf[j];
      y[static_cast<size_t>(i) * D + j] = round_bf16(t + bf[j]);
    }
  });
  return y;
}

// x = bf16(x + bf16(gamma * o))
void scale_residual(std::vector<float>* x, const std::vector<float>& o, const std::vector<float>& gamma) {
  const int D = kVisHidden;
  for (size_t i = 0; i < x->size(); ++i) {
    const float t = round_bf16(gamma[i % D] * o[i]);
    (*x)[i] = round_bf16((*x)[i] + t);
  }
}

}  // namespace

std::vector<float> ref_vision_tower(const weights::WeightFile& f, const weights::VisionTensors& v,
                                    const std::vector<float>& pv, const Grid& g, const RefTowerOptions& opt) {
  const int D = kVisHidden;
  const int64_t P = g.patches(), L = g.seq();
  // patch vectors (y, x, c) of each sub-patch, in sequence order, bf16
  std::vector<float> patches(static_cast<size_t>(P) * kPatchDim);
  for (int64_t n = 0; n < P; ++n) {
    const int64_t cell = n / 4, sub = n % 4;
    const int i = static_cast<int>(sub / 2), j = static_cast<int>(sub % 2);
    for (int y = 0; y < kPatch; ++y)
      for (int x = 0; x < kPatch; ++x)
        for (int c = 0; c < 3; ++c) {
          const size_t src = ((static_cast<size_t>(cell) * kCell + (20 * i + y)) * kCell + (20 * j + x)) * 3 + c;
          patches[static_cast<size_t>(n) * kPatchDim + (y * kPatch + x) * 3 + c] = round_bf16(pv[src]);
        }
  }
  std::vector<float> e = linear(patches, P, f, v.patch_w, nullptr);
  const std::vector<AxisTaps> ay = position_axis(g.patch_rows()), ax = position_axis(g.patch_cols());
  const uint16_t* table = weights::host_bf16(f, v.pos_table);
  std::vector<float> x(static_cast<size_t>(L) * D);
  {
    const uint16_t* c0 = weights::host_bf16(f, v.cls);
    const uint16_t* c1 = weights::host_bf16(f, v.cls_pos);
    for (int d = 0; d < D; ++d) x[d] = round_bf16(bf16_to_f32(c0[d]) + bf16_to_f32(c1[d]));
  }
  for (int64_t n = 0; n < P; ++n) {
    int py, px;
    patch_coord(static_cast<int>(n), g.cols, &py, &px);
    int r[4];
    float w[4];
    position_terms(ay[py], ax[px], r, w);
    for (int d = 0; d < D; ++d) {
      float p[4];
      for (int k = 0; k < 4; ++k) p[k] = bf16_to_f32(table[static_cast<size_t>(r[k]) * D + d]) * w[k];
      const float pe = round_bf16(((p[0] + p[1]) + p[2]) + p[3]);
      x[static_cast<size_t>(n + 1) * D + d] = round_bf16(e[static_cast<size_t>(n) * D + d] + pe);
    }
  }
  x = layer_norm(x, L, f, v.ln_pre_w, v.ln_pre_b);

  // RoPE tables and per-token (h, w) positions
  std::vector<float> cs, sn;
  rope_tables(std::max(g.patch_rows(), g.patch_cols()), &cs, &sn);
  std::vector<int> ph(static_cast<size_t>(L), 0), pw(static_cast<size_t>(L), 0);
  for (int64_t n = 0; n < P; ++n) {
    int py, px;
    patch_coord(static_cast<int>(n), g.cols, &py, &px);
    ph[static_cast<size_t>(n + 1)] = py + 1;
    pw[static_cast<size_t>(n + 1)] = px + 1;
  }
  auto rope = [&](std::vector<float>* t) {
    for (int64_t s = 0; s < L; ++s)
      for (int h = 0; h < kVisHeads; ++h) {
        float* q = &(*t)[static_cast<size_t>(s) * D + h * kVisHeadDim];
        for (int m = 0; m < 32; ++m) {
          const bool first = m < 16;
          const int pos = (first != opt.rope_height_first) ? pw[static_cast<size_t>(s)] : ph[static_cast<size_t>(s)];
          const float c = cs[static_cast<size_t>(pos) * 16 + (m & 15)], si = sn[static_cast<size_t>(pos) * 16 + (m & 15)];
          const float x1 = q[2 * m], x2 = q[2 * m + 1];
          const float a = x1 * c, b = -x2 * si, a2 = x2 * c, b2 = x1 * si;
          q[2 * m] = round_bf16(a + b);
          q[2 * m + 1] = round_bf16(a2 + b2);
        }
      }
  };

  for (int l = 0; l < opt.layers; ++l) {
    const weights::VisionLayerTensors& T = v.layers[l];
    std::vector<float> a = layer_norm(x, L, f, T.ln1_w, T.ln1_b);
    std::vector<float> q = linear(a, L, f, T.q_w, T.q_b);
    std::vector<float> k = linear(a, L, f, T.k_w, T.k_b);
    std::vector<float> vv = linear(a, L, f, T.v_w, T.v_b);
    rope(&q);
    rope(&k);
    std::vector<float> ao(static_cast<size_t>(L) * D);
    ref::Pool::global().parallel_for(L * kVisHeads, [&](int64_t idx) {
      const int64_t s = idx / kVisHeads;
      const int h = static_cast<int>(idx % kVisHeads);
      const float* qs = &q[static_cast<size_t>(s) * D + h * kVisHeadDim];
      std::vector<float> sc(static_cast<size_t>(L));
      float mx = -INFINITY;
      for (int64_t t = 0; t < L; ++t) {
        const float* kt = &k[static_cast<size_t>(t) * D + h * kVisHeadDim];
        float d = 0.0f;
        for (int e = 0; e < kVisHeadDim; ++e) d += qs[e] * kt[e];
        sc[static_cast<size_t>(t)] = opt.round_scores_bf16 ? round_bf16(round_bf16(d) * 0.125f) : d * 0.125f;
        mx = std::max(mx, sc[static_cast<size_t>(t)]);
      }
      float sum = 0.0f;
      for (int64_t t = 0; t < L; ++t) {
        sc[static_cast<size_t>(t)] = std::exp(sc[static_cast<size_t>(t)] - mx);
        sum += sc[static_cast<size_t>(t)];
      }
      if (opt.round_probs_bf16) {
        for (int64_t t = 0; t < L; ++t) sc[static_cast<size_t>(t)] = round_bf16(sc[static_cast<size_t>(t)] / sum);
        sum = 1.0f;
      }
      float o[kVisHeadDim] = {0};
      for (int64_t t = 0; t < L; ++t) {
        const float* vt = &vv[static_cast<size_t>(t) * D + h * kVisHeadDim];
        for (int e = 0; e < kVisHeadDim; ++e) o[e] += sc[static_cast<size_t>(t)] * vt[e];
      }
      for (int e = 0; e < kVisHeadDim; ++e) ao[static_cast<size_t>(s) * D + h * kVisHeadDim + e] = round_bf16(o[e] / sum);
    });
    std::vector<float> o = linear(ao, L, f, T.o_w, T.o_b);
    scale_residual(&x, o, to_f32(f, T.ls1));
    a = layer_norm(x, L, f, T.ln2_w, T.ln2_b);
    std::vector<float> hdn = linear(a, L, f, T.fc1_w, T.fc1_b);
    for (float& z : hdn) z = round_bf16(gelu_f32(z));
    std::vector<float> m = linear(hdn, L, f, T.fc2_w, T.fc2_b);
    scale_residual(&x, m, to_f32(f, T.ls2));
  }
  return x;
}

std::vector<float> ref_projector(const weights::WeightFile& f, const weights::VisionTensors& v,
                                 const std::vector<float>& vo, const Grid& g) {
  const int64_t T = g.tokens();
  std::vector<float> z(vo.begin() + kVisHidden, vo.end());  // drop CLS: [4RC][1024] = [RC][4096]
  std::vector<float> y = linear(z, T, f, v.proj_in, nullptr);
  for (float& t : y) t = round_bf16(gelu_f32(t));
  return linear(y, T, f, v.proj_out, nullptr);
}

}  // namespace vision
}  // namespace ts
