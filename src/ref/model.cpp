#include "ref/model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

#include "ref/numeric.h"

namespace ts {
namespace ref {

namespace {

// fp32 constants, each rounded to fp32 first.
const float kEps = 1e-6f;
const float kDepthScale = static_cast<float>(1.0 / 48.0);  // 2304^-0.5
const float kQkClip = static_cast<float>(22.627416997969522);
const float kRelClip = 8.0f;
const float kAttnScale = static_cast<float>(0.08838834764831845);
const float kSqrt5 = static_cast<float>(2.23606797749979);  // sqrt(K + 1)
const float kDynDiv = 3.0f;                                   // sqrt(2K + 1)
const float kRouteScale = 8.0f;
const float kGateCap = 4.0f, kUpCap = 25.0f, kLogitCap = 30.0f;

// 1 / sqrt(mean(x^2) + eps) (unweighted RMS, multiply-by-rsqrt form).
inline float rms_scale(const float* x, int64_t n, float eps) {
  double s = 0.0;
  for (int64_t i = 0; i < n; ++i) s += static_cast<double>(x[i]) * x[i];
  const float ms = static_cast<float>(s / static_cast<double>(n));
  return 1.0f / std::sqrt(ms + eps);
}

inline float l2norm(const float* x, int64_t n) {
  double s = 0.0;
  for (int64_t i = 0; i < n; ++i) s += static_cast<double>(x[i]) * x[i];
  return static_cast<float>(std::sqrt(s));
}

inline float sigmoidf(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float softcap(float v, float c) { return c * std::tanh(v / c); }

void round_bf16(Mat& m) {
  for (float& x : m.v) x = bf(x);
}

Mat mm(const Mat& a, const RowSource& w) {
  Mat c(a.rows, w.rows());
  matmul(a.data(), a.rows, w, c.data(), Pool::global());
  return c;
}

Mat mm_bf(const Mat& a, const RowSource& w) {
  Mat c = mm(a, w);
  round_bf16(c);
  return c;
}

// RMSNorm_w over each row, fp32 result (the caller rounds).
Mat weighted_norm(const Mat& x, const uint16_t* w) {
  Mat out(x.rows, x.cols);
  Pool::global().parallel_for(x.rows, [&](int64_t t) {
    const float* xr = x.row(t);
    float* o = out.row(t);
    const float r = rms_scale(xr, x.cols, kEps);
    for (int64_t c = 0; c < x.cols; ++c) o[c] = bf16_to_float(w[c]) * (xr[c] * r);
  });
  return out;
}

// DepthRead of nq query rows over the given sources, per token. Result [T, nq * D].
Mat depth_read(const float* q, int nq, const std::vector<const Mat*>& src) {
  const int64_t T = src[0]->rows;
  const int ns = static_cast<int>(src.size());
  Mat out(T, nq * kD);
  Pool::global().parallel_for(T, [&](int64_t t) {
    std::vector<float> nrm(static_cast<size_t>(ns * kD));
    for (int j = 0; j < ns; ++j) {
      const float* s = src[j]->row(t);
      const float r = rms_scale(s, kD, 1e-6f);
      for (int64_t c = 0; c < kD; ++c) nrm[j * kD + c] = s[c] * r;
    }
    for (int r = 0; r < nq; ++r) {
      float logit[8];
      float mx = -INFINITY;
      for (int j = 0; j < ns; ++j) {
        const float d = dot16(q + r * kD, &nrm[j * kD], kD);
        logit[j] = d * kDepthScale;
        mx = std::max(mx, logit[j]);
      }
      float sum = 0.0f;
      for (int j = 0; j < ns; ++j) {
        logit[j] = std::exp(logit[j] - mx);
        sum += logit[j];
      }
      float* o = out.row(t) + r * kD;
      for (int64_t c = 0; c < kD; ++c) o[c] = 0.0f;
      for (int j = 0; j < ns; ++j) {
        const float a = logit[j] / sum;
        for (int64_t c = 0; c < kD; ++c) o[c] += a * nrm[j * kD + c];
      }
    }
  });
  return out;
}

Mat slice_cols(const Mat& m, int64_t c0, int64_t width) {
  Mat out(m.rows, width);
  for (int64_t t = 0; t < m.rows; ++t) std::memcpy(out.row(t), m.row(t) + c0, sizeof(float) * width);
  return out;
}

// Scaled L2 clip per head, in place on bf16-valued data, result bf16.
void l2_clip_heads(Mat& x, int64_t heads, int64_t hd, const float* scale, float thr) {
  Pool::global().parallel_for(x.rows, [&](int64_t t) {
    float* r = x.row(t);
    for (int64_t h = 0; h < heads; ++h) {
      float u[kHeadDim];
      for (int64_t i = 0; i < hd; ++i) u[i] = scale ? r[h * hd + i] * scale[h * hd + i] : r[h * hd + i];
      const float n = l2norm(u, hd);
      const float f = std::min(thr / (n + kEps), 1.0f);
      for (int64_t i = 0; i < hd; ++i) r[h * hd + i] = bf(u[i] * f);
    }
  });
}

std::vector<float> bf16_vec(const uint16_t* p, int64_t n) {
  std::vector<float> v(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i) v[i] = bf16_to_float(p[i]);
  return v;
}

float e4m3_table[256];
struct E4m3Init {
  E4m3Init() {
    for (int i = 0; i < 256; ++i) e4m3_table[i] = e4m3_to_float(static_cast<uint8_t>(i));
  }
} e4m3_init;

}  // namespace

// ---- weights -------------------------------------------------------------------------------------

struct ExpertSet {
  bool nvfp4 = true;
  const uint8_t* w13 = nullptr;
  const uint8_t* w13s = nullptr;
  const uint8_t* w2 = nullptr;
  const uint8_t* w2s = nullptr;
  std::vector<float> gs13, gs2;  // NVFP4 global scales per expert
};

// Dequantized expert matrix rows, in the reference row order.
class ExpertRows : public RowSource {
 public:
  ExpertRows(const ExpertSet& s, int64_t e, bool w13) : s_(s), e_(e), w13_(w13) {}
  int64_t rows() const override { return kD; }
  int64_t cols() const override { return w13_ ? kD : kInter; }
  void fill(int64_t n0, int64_t count, float* dst) const override {
    const int64_t K = cols();
    for (int64_t r = n0; r < n0 + count; ++r) {
      const int64_t stored = w13_ ? (r < kInter ? 2 * r : 2 * (r - kInter) + 1) : r;
      const int64_t row = e_ * kD + stored;
      float* o = dst + (r - n0) * K;
      if (s_.nvfp4) {
        const uint8_t* codes = (w13_ ? s_.w13 : s_.w2) + row * (K / 2);
        const uint8_t* sc = (w13_ ? s_.w13s : s_.w2s) + row * (K / 16);
        const float gs = (w13_ ? s_.gs13 : s_.gs2)[e_];
        for (int64_t k = 0; k < K; k += 2) {
          const uint8_t b = codes[k / 2];
          const float blk = e4m3_table[sc[k / 16]];
          o[k] = bf((e2m1_to_float(b & 15) * blk) * gs);
          o[k + 1] = bf((e2m1_to_float(b >> 4) * blk) * gs);
        }
      } else {
        const uint8_t* q = (w13_ ? s_.w13 : s_.w2) + row * K;
        const uint8_t* sc = (w13_ ? s_.w13s : s_.w2s) + row * (K / 32);
        for (int64_t k = 0; k < K; ++k) o[k] = bf(e4m3_table[q[k]] * ue8m0_to_float(sc[k / 32]));
      }
    }
  }

 private:
  const ExpertSet& s_;
  int64_t e_;
  bool w13_;
};

struct LayerWeights {
  int index = 0;
  bool global = false;
  bool loop = false;
  const uint16_t* attn_norm = nullptr;
  const uint16_t* qkv_norm[3] = {nullptr, nullptr, nullptr};
  const uint16_t* mlp_norm = nullptr;
  Bf16Rows wq, wk, wv, wr, sink, gate_attn, wo;
  std::vector<float> q_clip_scale, rel_clip_scale, rel_proj;  // rel_proj [16][1024]
  std::vector<float> kv_conv[2];                              // local: [1024 * 4] taps
  std::vector<float> kv_static[2];                            // global: [4][1024]
  Bf16Rows kv_wproj[2];                                       // global: [32, 2304]
  std::vector<float> attn_sconv, mlp_sconv;                   // [2304 * 4]
  Bf16Rows ctrl_down[4];
  std::vector<float> ctrl_f[4], ctrl_g[4];  // [2304][64]
  Bf16Rows router;
  std::vector<float> router_bias;
  ExpertSet ex;
};

VisitInfo visit_info(int v) {
  if (v < 6) return {v, 0, v};
  if (v < 18) return {v, 1, v};
  if (v < 30) return {v - 12, 2, 24 + (v - 18)};
  if (v < 42) return {v - 24, 3, 36 + (v - 30)};
  return {v - 24, 0, v - 24};
}

Cache::Cache() { reset(); }

void Cache::reset() {
  n = 0;
  slots.assign(kSlots, SlotState());
  for (auto& s : slots) {
    s.conv[0].assign(3 * kKvDim, 0.0f);
    s.conv[1].assign(3 * kKvDim, 0.0f);
    s.conv[2].assign(3 * kD, 0.0f);
    s.conv[3].assign(3 * kD, 0.0f);
  }
}

Model::Model() = default;
Model::~Model() = default;

namespace {

// Finds the first numeric value of "key" after `from` in a JSON text (enough for config checks).
bool json_number(const std::string& text, const std::string& key, size_t from, double& out) {
  size_t k = text.find("\"" + key + "\"", from);
  if (k == std::string::npos) return false;
  k = text.find(':', k);
  if (k == std::string::npos) return false;
  out = std::strtod(text.c_str() + k + 1, nullptr);
  return true;
}

}  // namespace

Status Model::load(const std::string& dir) {
  // Config checks: reject a checkpoint this reference does not implement.
  {
    std::ifstream f(dir + "/config.json");
    if (!f) return io_error("cannot read %s/config.json", dir.c_str());
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string cfg = ss.str();
    const size_t tc = cfg.find("\"text_config\"");
    if (tc == std::string::npos) return invalid_argument("config.json: no text_config");
    const struct {
      const char* key;
      double value;
    } expect[] = {{"hidden_size", 2304},        {"num_hidden_layers", 24},   {"num_attention_heads", 24},
                  {"num_key_value_heads", 8},   {"head_dim", 128},           {"d_rel", 16},
                  {"rel_extent", 1024},         {"log_scaling_n_floor", 8192}, {"log_scaling_alpha", 0.1},
                  {"rms_norm_eps", 1e-6},       {"qk_l2_clip_threshold", 22.627416997969522},
                  {"rel_l2_clip_threshold", 8}, {"sconv_kernel_size", 4},    {"unpadded_vocab_size", 200058},
                  {"final_logit_softcapping", 30}, {"sliding_window_size", 1024},
                  {"n_layers_per_attn_res_block", 6}, {"n_routed_experts", 128}, {"num_experts_per_tok", 8},
                  {"n_shared_experts", 0},      {"intermediate_size", 1152}, {"mlp_gate_softcap", 4},
                  {"mlp_up_softcap", 25},       {"route_scale", 8},          {"core_start", 6},
                  {"core_end", 18},             {"num_passes", 3},           {"gate_rank", 64}};
    for (const auto& e : expect) {
      double v;
      if (!json_number(cfg, e.key, tc, v)) return invalid_argument("config.json: missing %s", e.key);
      if (std::fabs(v - e.value) > 1e-12 * std::max(1.0, std::fabs(e.value)))
        return invalid_argument("config.json: %s = %g, this reference implements %g", e.key, v, e.value);
    }
  }

  Status st = file_.open(dir + "/model-00001-of-00001.safetensors");
  if (!st) return st;

  std::string err;
  auto get = [&](const std::string& name, const char* dtype, std::vector<int64_t> shape) -> const uint8_t* {
    const TensorView* t = file_.find("model.llm." + name);
    if (!t) {
      if (err.empty()) err = "missing tensor " + name;
      return nullptr;
    }
    if (t->dtype != dtype || t->shape != shape) {
      if (err.empty()) err = "unexpected dtype/shape for " + name;
      return nullptr;
    }
    return t->data;
  };
  auto bf16p = [&](const std::string& name, std::vector<int64_t> shape) {
    return reinterpret_cast<const uint16_t*>(get(name, "BF16", shape));
  };
  auto f32v = [&](const std::string& name, std::vector<int64_t> shape) {
    const float* p = reinterpret_cast<const float*>(get(name, "F32", shape));
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return p ? std::vector<float>(p, p + n) : std::vector<float>();
  };
  auto bf16v = [&](const std::string& name, std::vector<int64_t> shape) {
    const uint16_t* p = bf16p(name, shape);
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return p ? bf16_vec(p, n) : std::vector<float>();
  };
  auto rows = [&](const std::string& name, int64_t r, int64_t c) { return Bf16Rows(bf16p(name, {r, c}), r, c); };

  embed_ = rows("embed.weight", kVocabPadded, kD);
  // LM head: rows 0..200057 only.
  unembed_ = Bf16Rows(bf16p("unembed.weight", {kVocabPadded, kD}), kVocab, kD);
  embed_norm_ = bf16p("embed_norm.weight", {kD});
  final_norm_ = bf16p("norm.weight", {kD});
  output_query_ = f32v("attn_res.output_query", {kD});

  attn_queries_.assign(kLayers, {});
  mlp_queries_.assign(kLayers, {});
  for (int i = 0; i < kLayers; ++i) {
    const bool global = (i + 1) % 6 == 0;
    if (i > 0) {
      const std::string n = "attn_res.attn_queries." + std::to_string(i - 1);
      attn_queries_[i] = global ? f32v(n, {3, kD}) : f32v(n, {kD});
    }
    mlp_queries_[i] = f32v("attn_res.mlp_queries." + std::to_string(i), {kD});
  }
  // Message queries: q = Q[2j], k = KV[2j], v = KV[2j + 1], mlp = Q[2j + 1].
  {
    const std::vector<float> Q = f32v("middle_cycle_cross_pass_queries", {24, kD});
    const std::vector<float> KV = f32v("middle_cycle_cross_pass_kv_queries", {24, kD});
    if (!Q.empty() && !KV.empty()) {
      msg_queries_.assign(12 * 4 * kD, 0.0f);
      for (int j = 0; j < 12; ++j) {
        const float* src[4] = {&Q[(2 * j) * kD], &KV[(2 * j) * kD], &KV[(2 * j + 1) * kD], &Q[(2 * j + 1) * kD]};
        for (int r = 0; r < 4; ++r) std::copy(src[r], src[r] + kD, &msg_queries_[(j * 4 + r) * kD]);
      }
    }
  }

  layers_.clear();
  for (int i = 0; i < kLayers; ++i) {
    auto L = std::make_unique<LayerWeights>();
    L->index = i;
    L->global = (i + 1) % 6 == 0;
    L->loop = i >= kLoopStart && i < kLoopEnd;
    const std::string p = "layers." + std::to_string(i) + ".";
    // Layer kind from the checkpoint must agree with the rule.
    const bool has_q_norm = file_.has("model.llm." + p + "q_input_norm.weight");
    if (has_q_norm != L->global) return invalid_argument("layer %d: global/local kind mismatch", i);
    if (L->global) {
      L->qkv_norm[0] = bf16p(p + "q_input_norm.weight", {kD});
      L->qkv_norm[1] = bf16p(p + "k_input_norm.weight", {kD});
      L->qkv_norm[2] = bf16p(p + "v_input_norm.weight", {kD});
    } else {
      L->attn_norm = bf16p(p + "attn_norm.weight", {kD});
    }
    L->mlp_norm = bf16p(p + "mlp_norm.weight", {kD});
    const std::string a = p + "attn.";
    L->wq = rows(a + "wq_du.weight", kQDim, kD);
    L->wk = rows(a + "wk_dv.weight", kKvDim, kD);
    L->wv = rows(a + "wv_dv.weight", kKvDim, kD);
    L->wr = rows(a + "wr_du.weight", kHeads * kRelDim, kD);
    L->sink = rows(a + "attn_sink_proj.weight", kHeads, kD);
    L->gate_attn = rows(a + "gate_attn.weight", kQDim, kD);
    L->wo = rows(a + "wo_ud.weight", kD, kQDim);
    L->q_clip_scale = bf16v(a + "q_l2_clip.scale", {kHeads, kHeadDim});
    L->rel_clip_scale = bf16v(a + "rel_l2_clip.scale", {kHeads, kRelDim});
    L->rel_proj = bf16v(a + "rel_logits_proj.proj", {kRelDim, kRelExtent});
    const char* kv[2] = {"k_sconv.", "v_sconv."};
    for (int r = 0; r < 2; ++r) {
      if (L->global) {
        L->kv_static[r] = bf16v(a + kv[r] + "static_w", {4, kKvDim});
        L->kv_wproj[r] = rows(a + kv[r] + "weight_proj", 32, kD);
      } else {
        L->kv_conv[r] = bf16v(a + kv[r] + "weight", {kKvDim, 1, 4});
      }
    }
    L->attn_sconv = bf16v(p + "attn_sconv.weight", {kD, 1, 4});
    L->mlp_sconv = bf16v(p + "mlp_sconv.weight", {kD, 1, 4});
    if (L->loop) {
      const char* roles[4] = {"attn", "k", "v", "mlp"};
      for (int r = 0; r < 4; ++r) {
        const std::string c = p + "controllers." + roles[r] + ".";
        L->ctrl_down[r] = rows(c + "down_weight", kGateRank, 2 * kD);
        L->ctrl_f[r] = bf16v(c + "forget_weight", {kD, kGateRank});
        L->ctrl_g[r] = bf16v(c + "gain_weight", {kD, kGateRank});
      }
    }
    L->router = rows(p + "mlp.gate.weight", kExperts, kD);
    L->router_bias = f32v(p + "mlp.gate.bias", {kExperts});
    const std::string e = p + "mlp.experts.";
    L->ex.nvfp4 = i < 20;
    if (L->ex.nvfp4) {
      L->ex.w13 = get(e + "w13_weight", "U8", {kExperts, 2 * kInter, kD / 2});
      L->ex.w13s = get(e + "w13_weight_scale", "F8_E4M3", {kExperts, 2 * kInter, kD / 16});
      L->ex.w2 = get(e + "w2_weight", "U8", {kExperts, kD, kInter / 2});
      L->ex.w2s = get(e + "w2_weight_scale", "F8_E4M3", {kExperts, kD, kInter / 16});
      const char* which[2] = {"w13", "w2"};
      for (int w = 0; w < 2; ++w) {
        const std::vector<float> amax = f32v(e + which[w] + "_weight_amax", {kExperts});
        const std::vector<float> den = f32v(e + which[w] + "_weight_outer_scale_denominator", {1});
        if (amax.empty() || den.empty()) break;
        if (den[0] != 2688.0f) return invalid_argument("layer %d %s: outer_scale_denominator %g != 2688", i, which[w], den[0]);
        std::vector<float>& gs = w == 0 ? L->ex.gs13 : L->ex.gs2;
        gs.resize(kExperts);
        // gs = f32(bf16(amax)) / f32(bf16(den)).
        for (int64_t x = 0; x < kExperts; ++x) gs[x] = bf(amax[x]) / bf(den[0]);
      }
    } else {
      L->ex.w13 = get(e + "w13_weight", "F8_E4M3", {kExperts, 2 * kInter, kD});
      L->ex.w13s = get(e + "w13_weight_scale", "U8", {kExperts, 2 * kInter, kD / 32});
      L->ex.w2 = get(e + "w2_weight", "F8_E4M3", {kExperts, kD, kInter});
      L->ex.w2s = get(e + "w2_weight_scale", "U8", {kExperts, kD, kInter / 32});
    }
    layers_.push_back(std::move(L));
  }
  if (!err.empty()) return invalid_argument("%s", err.c_str());
  return Status::ok();
}

// ---- pieces --------------------------------------------------------------------------------------

float log_scale_tau(int64_t p) {
  float r = static_cast<float>(p + 1) / 8192.0f;
  r = std::max(r, 1.0f);
  return std::log(r) * 0.1f + 1.0f;
}

Mat static_conv(const Mat& z, const float* w, std::vector<float>& hist) {
  const int64_t T = z.rows, W = z.cols;
  Mat out(T, W);
  auto at = [&](int64_t idx, int64_t c) -> float { return idx < 0 ? hist[(3 + idx) * W + c] : z.row(idx)[c]; };
  Pool::global().parallel_for(T, [&](int64_t t) {
    float* o = out.row(t);
    for (int64_t c = 0; c < W; ++c) {
      const float* k = w + c * 4;
      float y = k[0] * at(t - 3, c);
      y += k[1] * at(t - 2, c);
      y += k[2] * at(t - 1, c);
      y += k[3] * at(t, c);
      o[c] = bf((y + z.row(t)[c]) / kSqrt5);
    }
  });
  std::vector<float> nh(3 * W);
  for (int64_t f = 0; f < 3; ++f)
    for (int64_t c = 0; c < W; ++c) nh[f * W + c] = at(T - 3 + f, c);
  hist.swap(nh);
  return out;
}

// Dynamic conv of the global layers.
static Mat dynamic_conv(const Mat& z, const Mat& x, const std::vector<float>& static_w, const Bf16Rows& wproj,
                        std::vector<float>& hist) {
  const int64_t T = z.rows, W = z.cols;
  Mat a = mm_bf(x, wproj);  // [T, 32], bf16 then used as fp32
  Mat out(T, W);
  auto at = [&](int64_t idx, int64_t c) -> float { return idx < 0 ? hist[(3 + idx) * W + c] : z.row(idx)[c]; };
  Pool::global().parallel_for(T, [&](int64_t t) {
    float* o = out.row(t);
    const float* at_t = a.row(t);
    for (int64_t c = 0; c < W; ++c) {
      const int64_t g = c / kHeadDim;
      float y = 0.0f;
      for (int64_t l = 0; l < 4; ++l) {
        const float wt = static_w[l * W + c] + at_t[g * 4 + l];
        if (l == 0) y = wt * at(t, c);
        else y += wt * at(t - l, c);
      }
      o[c] = bf((y + z.row(t)[c]) / kDynDiv);
    }
  });
  std::vector<float> nh(3 * W);
  for (int64_t f = 0; f < 3; ++f)
    for (int64_t c = 0; c < W; ++c) nh[f * W + c] = at(T - 3 + f, c);
  hist.swap(nh);
  return out;
}

Mat Model::embed(const std::vector<int64_t>& ids) const {
  const int64_t T = static_cast<int64_t>(ids.size());
  Mat e(T, kD);
  for (int64_t t = 0; t < T; ++t) {
    const uint16_t* r = embed_.data() + ids[t] * kD;
    for (int64_t c = 0; c < kD; ++c) e.row(t)[c] = bf16_to_float(r[c]);
  }
  Mat n = weighted_norm(e, embed_norm_);
  round_bf16(n);
  return n;
}

Mat Model::gate(const LayerWeights& L, int role, const Mat& h, const Mat& m) const {
  const int64_t T = h.rows;
  Mat u(T, 2 * kD);
  Pool::global().parallel_for(T, [&](int64_t t) {
    const float rh = rms_scale(h.row(t), kD, kEps);
    const float rm = rms_scale(m.row(t), kD, kEps);
    float* o = u.row(t);
    for (int64_t c = 0; c < kD; ++c) {
      o[c] = bf(h.row(t)[c] * rh);
      o[kD + c] = bf(m.row(t)[c] * rm);
    }
  });
  Mat z = mm_bf(u, L.ctrl_down[role]);  // [T, 64]
  Mat f = mm(z, F32Rows(L.ctrl_f[role].data(), kD, kGateRank));
  Mat g = mm(z, F32Rows(L.ctrl_g[role].data(), kD, kGateRank));
  Mat out(T, kD);
  for (int64_t i = 0; i < T * kD; ++i) {
    const float fv = std::tanh(f.v[i]), gv = std::tanh(g.v[i]);
    out.v[i] = (1.0f - fv) * h.v[i] + gv * m.v[i];
  }
  return out;
}

Mat Model::attention(const LayerWeights& L, int visit, SlotState& slot, int64_t n0, const Mat& uq, const Mat& uk,
                     const Mat& uv, Tap* tap) const {
  auto emit = [&](const char* name, const Mat& m) {
    if (tap && tap->wants(visit, name)) tap->tensor(visit, name, m);
  };
  const int64_t T = uq.rows;
  // Query.
  Mat q = mm_bf(uq, L.wq);
  l2_clip_heads(q, kHeads, kHeadDim, L.q_clip_scale.data(), kQkClip);
  // Relative states.
  Mat s = mm_bf(uq, L.wr);
  l2_clip_heads(s, kHeads, kRelDim, L.rel_clip_scale.data(), kRelClip);
  if (L.global) {
    for (int64_t t = 0; t < T; ++t) {
      const float tau = log_scale_tau(n0 + t);
      for (int64_t i = 0; i < kQDim; ++i) q.row(t)[i] = bf(q.row(t)[i] * tau);
      for (int64_t i = 0; i < kHeads * kRelDim; ++i) s.row(t)[i] = bf(s.row(t)[i] * tau);
    }
  }
  emit("q", q);
  emit("rel_s", s);
  Mat sink = mm_bf(uq, L.sink);
  emit("sink", sink);
  Mat gate = mm_bf(uq, L.gate_attn);
  for (float& x : gate.v) x = sigmoidf(x);
  emit("gate", gate);
  // Keys and values.
  Mat kl = mm_bf(uk, L.wk), vl = mm_bf(uv, L.wv);
  emit("k_lin", kl);
  emit("v_lin", vl);
  Mat k, v;
  if (L.global) {
    k = dynamic_conv(kl, uk, L.kv_static[0], L.kv_wproj[0], slot.conv[0]);
    v = dynamic_conv(vl, uv, L.kv_static[1], L.kv_wproj[1], slot.conv[1]);
  } else {
    k = static_conv(kl, L.kv_conv[0].data(), slot.conv[0]);
    v = static_conv(vl, L.kv_conv[1].data(), slot.conv[1]);
  }
  emit("k_conv", k);
  emit("v_conv", v);
  l2_clip_heads(k, kKvHeads, kHeadDim, nullptr, kQkClip);
  Pool::global().parallel_for(T, [&](int64_t t) {
    float* r = v.row(t);
    for (int64_t g = 0; g < kKvHeads; ++g) {
      float* x = r + g * kHeadDim;
      const float sc = rms_scale(x, kHeadDim, kEps);
      for (int64_t i = 0; i < kHeadDim; ++i) x[i] = bf(x[i] * sc);
    }
  });
  emit("k", k);
  emit("v", v);
  if (static_cast<int64_t>(slot.k.size()) != n0 * kKvDim) std::abort();  // cache out of step
  slot.k.insert(slot.k.end(), k.v.begin(), k.v.end());
  slot.v.insert(slot.v.end(), v.v.begin(), v.v.end());

  // Core: bf16 scores, bias, window, sink, fp32 softmax, bf16 weights.
  Mat o(T, kQDim);
  const float* K = slot.k.data();
  const float* V = slot.v.data();
  const float* proj = L.rel_proj.data();
  Pool::global().parallel_for(T * kHeads, [&](int64_t task) {
    const int64_t t = task / kHeads, h = task % kHeads, g = h / 3;
    const int64_t pos = n0 + t;
    const int64_t lo = L.global ? 0 : std::max<int64_t>(0, pos - (kWindow - 1));
    const int64_t cnt = pos - lo + 1;
    thread_local std::vector<float> sc, R;
    if (static_cast<int64_t>(sc.size()) < cnt) sc.resize(cnt);
    R.assign(kRelExtent, 0.0f);
    const int64_t nrel = std::min(cnt, kRelExtent);
    const float* sh = s.row(t) + h * kRelDim;
    for (int64_t i = 0; i < kRelDim; ++i) {
      const float si = sh[i];
      const float* pr = proj + i * kRelExtent;
      for (int64_t c = 0; c < nrel; ++c) R[c] += si * pr[c];
    }
    for (int64_t c = 0; c < nrel; ++c) R[c] = bf(R[c]);
    const float* qh = q.row(t) + h * kHeadDim;
    const float sk = sink.row(t)[h];
    float mx = sk;
    for (int64_t j = lo; j <= pos; ++j) {
      const int64_t d = pos - j;
      float x = bf(dot16(qh, K + j * kKvDim + g * kHeadDim, kHeadDim));
      x = bf(x * kAttnScale);
      if (d < kRelExtent) x = bf(x + R[d]);
      sc[j - lo] = x;
      mx = std::max(mx, x);
    }
    float sum = 0.0f;
    for (int64_t j = 0; j < cnt; ++j) {
      sc[j] = std::exp(sc[j] - mx);
      sum += sc[j];
    }
    sum += std::exp(sk - mx);
    float acc[kHeadDim] = {};
    for (int64_t j = 0; j < cnt; ++j) {
      const float w = bf(sc[j] / sum);
      const float* vr = V + (lo + j) * kKvDim + g * kHeadDim;
      for (int64_t i = 0; i < kHeadDim; ++i) acc[i] += w * vr[i];
    }
    float* orow = o.row(t) + h * kHeadDim;
    for (int64_t i = 0; i < kHeadDim; ++i) orow[i] = bf(acc[i]);
  });
  emit("attn_core", o);
  // Output gate and projection.
  for (int64_t i = 0; i < T * kQDim; ++i) o.v[i] = bf(o.v[i] * gate.v[i]);
  Mat out = mm_bf(o, L.wo);
  emit("attn_out", out);
  return out;
}

Mat Model::moe(const LayerWeights& L, int visit, const Mat& x, Tap* tap) const {
  auto emit = [&](const char* name, const Mat& m) {
    if (tap && tap->wants(visit, name)) tap->tensor(visit, name, m);
  };
  const int64_t T = x.rows;
  Mat logits = mm(x, L.router);  // fp32 router
  emit("router_logits", logits);
  Mat sel(T, kTopK), wts(T, kTopK);
  std::vector<std::vector<std::pair<int64_t, float>>> by_expert(kExperts);  // (token, weight)
  for (int64_t t = 0; t < T; ++t) {
    float s[kExperts], key[kExperts];
    int idx[kExperts];
    for (int64_t e = 0; e < kExperts; ++e) {
      s[e] = sigmoidf(logits.row(t)[e]);
      key[e] = s[e] + L.router_bias[e];
      idx[e] = static_cast<int>(e);
    }
    std::partial_sort(idx, idx + kTopK, idx + kExperts, [&](int a, int b) {
      return key[a] > key[b] || (key[a] == key[b] && a < b);  // exact tie: lower index wins
    });
    std::sort(idx, idx + kTopK);
    float sum = 0.0f;
    for (int k = 0; k < kTopK; ++k) sum += s[idx[k]];
    for (int k = 0; k < kTopK; ++k) {
      const float g = kRouteScale * (s[idx[k]] / (sum + 1e-20f));
      sel.row(t)[k] = static_cast<float>(idx[k]);
      wts.row(t)[k] = g;
      by_expert[idx[k]].push_back({t, g});
    }
  }
  if (tap && tap->wants(visit, "router_key")) {
    Mat key(T, kExperts);
    for (int64_t t = 0; t < T; ++t)
      for (int64_t e = 0; e < kExperts; ++e) key.row(t)[e] = sigmoidf(logits.row(t)[e]) + L.router_bias[e];
    emit("router_key", key);
  }
  emit("router_select", sel);
  emit("router_weight", wts);
  // Experts in increasing index; contributions added into an fp32 accumulator.
  Mat acc(T, kD);
  for (int64_t e = 0; e < kExperts; ++e) {
    const auto& toks = by_expert[e];
    if (toks.empty()) continue;
    const int64_t ne = static_cast<int64_t>(toks.size());
    Mat xe(ne, kD);
    for (int64_t i = 0; i < ne; ++i) std::memcpy(xe.row(i), x.row(toks[i].first), sizeof(float) * kD);
    Mat gu = mm_bf(xe, ExpertRows(L.ex, e, true));
    Mat act(ne, kInter);
    for (int64_t i = 0; i < ne; ++i)
      for (int64_t c = 0; c < kInter; ++c) {
        const float g = gu.row(i)[c], u = gu.row(i)[kInter + c];
        act.row(i)[c] = bf(softcap(g, kGateCap) * sigmoidf(g) * softcap(u, kUpCap));
      }
    Mat oe = mm_bf(act, ExpertRows(L.ex, e, false));
    for (int64_t i = 0; i < ne; ++i) {
      float* a = acc.row(toks[i].first);
      const float* r = oe.row(i);
      const float w = toks[i].second;
      for (int64_t c = 0; c < kD; ++c) a[c] += w * r[c];
    }
  }
  round_bf16(acc);
  emit("moe_out", acc);
  return acc;
}

Mat Model::messages(int j, const Mat& a_prev, const Mat& c_prev) const {
  return depth_read(&msg_queries_[j * 4 * kD], 4, {&a_prev, &c_prev});
}

Mat Model::run_visit(int visit, Cache& cache, const Mat& x_in, std::vector<Mat>& blocks, const Mat* msgs,
                     Tap* tap) const {
  auto emit = [&](const char* name, const Mat& m) {
    if (tap && tap->wants(visit, name)) tap->tensor(visit, name, m);
  };
  const VisitInfo vi = visit_info(visit);
  const LayerWeights& L = *layers_[vi.layer];
  SlotState& slot = cache.slots[vi.slot];
  const int64_t n0 = cache.n;
  const int64_t T = x_in.rows;
  const bool bnd = vi.layer % 6 == 0;
  emit("x_in", x_in);
  Mat mrole[4];
  if (msgs) {
    for (int r = 0; r < 4; ++r) mrole[r] = slice_cols(*msgs, r * kD, kD);
  }
  // Attention-side read, message gates, pre-attention norms.
  std::vector<const Mat*> src;
  for (const Mat& b : blocks) src.push_back(&b);
  src.push_back(&x_in);
  Mat uq, uk, uv;
  if (!L.global) {
    Mat a = vi.layer == 0 ? x_in : depth_read(attn_queries_[vi.layer].data(), 1, src);
    emit("attn_read", a);
    if (msgs) {
      Mat gin[3];
      for (int r = 0; r < 3; ++r) gin[r] = gate(L, r, a, mrole[r]);
      emit("gated_q", gin[0]);
      emit("gated_k", gin[1]);
      emit("gated_v", gin[2]);
      uq = weighted_norm(gin[0], L.attn_norm);
      uk = weighted_norm(gin[1], L.attn_norm);
      uv = weighted_norm(gin[2], L.attn_norm);
      round_bf16(uq);
      round_bf16(uk);
      round_bf16(uv);
    } else {
      uq = weighted_norm(a, L.attn_norm);
      round_bf16(uq);
      uk = uq;
      uv = uq;
    }
  } else {
    Mat r3 = depth_read(attn_queries_[vi.layer].data(), 3, src);
    Mat in[3];
    const char* rn[3] = {"attn_read_q", "attn_read_k", "attn_read_v"};
    const char* gn[3] = {"gated_q", "gated_k", "gated_v"};
    for (int r = 0; r < 3; ++r) {
      in[r] = slice_cols(r3, r * kD, kD);
      emit(rn[r], in[r]);
      if (msgs) {
        in[r] = gate(L, r, in[r], mrole[r]);
        emit(gn[r], in[r]);
      }
    }
    uq = weighted_norm(in[0], L.qkv_norm[0]);
    uk = weighted_norm(in[1], L.qkv_norm[1]);
    uv = weighted_norm(in[2], L.qkv_norm[2]);
    round_bf16(uq);
    round_bf16(uk);
    round_bf16(uv);
  }
  emit("u_q", uq);
  emit("u_k", uk);
  emit("u_v", uv);
  // Attention, post-attention short conv.
  Mat o = attention(L, visit, slot, n0, uq, uk, uv, tap);
  Mat c = static_conv(o, L.attn_sconv.data(), slot.conv[2]);
  emit("attn_sconv", c);
  // Residual or boundary.
  Mat h;
  if (bnd) {
    blocks.push_back(x_in);
    h = c;
  } else {
    h = Mat(T, kD);
    for (int64_t i = 0; i < T * kD; ++i) h.v[i] = x_in.v[i] + c.v[i];
  }
  emit("h", h);
  // MLP-side read and message gate.
  src.clear();
  for (const Mat& b : blocks) src.push_back(&b);
  src.push_back(&h);
  Mat r = depth_read(mlp_queries_[vi.layer].data(), 1, src);
  emit("mlp_read", r);
  if (msgs) {
    r = gate(L, 3, r, mrole[3]);
    emit("gated_mlp", r);
  }
  // MoE, post-MoE conv, output.
  Mat xn = weighted_norm(r, L.mlp_norm);
  round_bf16(xn);
  emit("mlp_in", xn);
  Mat y = moe(L, visit, xn, tap);
  Mat d = static_conv(y, L.mlp_sconv.data(), slot.conv[3]);
  emit("mlp_sconv", d);
  Mat out(T, kD);
  for (int64_t i = 0; i < T * kD; ++i) out.v[i] = bf(h.v[i] + d.v[i]);
  emit("x_out", out);
  return out;
}

Mat Model::final_read(const std::vector<const Mat*>& sources) const {
  return depth_read(output_query_.data(), 1, sources);
}

Mat Model::final_norm(const Mat& y) const { return weighted_norm(y, final_norm_); }

Mat Model::head(const Mat& normed) const {
  Mat x = normed;
  round_bf16(x);
  Mat l = mm_bf(x, unembed_);
  for (float& v : l.v) v = softcap(v, kLogitCap);
  return l;
}

Mat Model::forward(Cache& cache, const std::vector<int64_t>& ids, int64_t n_logits, Tap* tap) const {
  const int64_t T = static_cast<int64_t>(ids.size());
  Mat E = embed(ids);
  if (tap && tap->wants(-1, "embed")) tap->tensor(-1, "embed", E);
  std::vector<Mat> B;
  Mat x = E;
  for (int v = 0; v < 6; ++v) x = run_visit(v, cache, x, B, nullptr, tap);
  const Mat x_pre = x;
  Mat A, C;
  for (int p = 1; p <= kPasses; ++p) {
    std::vector<Mat> msgs;
    if (p >= 2) {
      for (int j = 0; j < 12; ++j) {
        msgs.push_back(messages(j, A, C));
        const int v = 18 + 12 * (p - 2) + j;
        if (tap && tap->wants(v, "msg")) tap->tensor(v, "msg", msgs.back());
      }
    }
    B.assign(1, E);
    x = x_pre;
    for (int j = 0; j < 12; ++j) {
      const int v = p == 1 ? 6 + j : 18 + 12 * (p - 2) + j;
      if (j == 6) A = x;  // stream entering layer 12
      x = run_visit(v, cache, x, B, p >= 2 ? &msgs[j] : nullptr, tap);
    }
    C = x;
  }
  B.assign(1, E);
  B.push_back(x_pre);
  B.push_back(A);
  x = C;
  for (int v = 42; v < 48; ++v) x = run_visit(v, cache, x, B, nullptr, tap);
  cache.n += T;
  // Final read, norm, head, only for the rows kept.
  n_logits = std::min(n_logits, T);
  const int64_t r0 = T - n_logits;
  auto tail = [&](const Mat& m) {
    Mat o(n_logits, m.cols);
    std::memcpy(o.data(), m.row(r0), sizeof(float) * n_logits * m.cols);
    return o;
  };
  std::vector<Mat> fsrc;
  for (const Mat& b : B) fsrc.push_back(tail(b));
  fsrc.push_back(tail(x));
  std::vector<const Mat*> fp;
  for (const Mat& m : fsrc) fp.push_back(&m);
  Mat y = final_read(fp);
  if (tap && tap->wants(-1, "final_read")) tap->tensor(-1, "final_read", y);
  Mat yn = final_norm(y);
  if (tap && tap->wants(-1, "final_normed")) tap->tensor(-1, "final_normed", yn);
  Mat logits = head(yn);
  if (tap && tap->wants(-1, "logits")) tap->tensor(-1, "logits", logits);
  return logits;
}

}  // namespace ref
}  // namespace ts
