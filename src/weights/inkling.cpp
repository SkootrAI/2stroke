#include "weights/inkling.h"

#include <cmath>
#include <cstring>
#include <vector>

namespace ts {
namespace weights {

namespace m = ::ts::model;
using kernels::dense::DenseWeights;
using kernels::dense::WeightType;

std::string layer_name(int layer, const char* suffix) { return "layers." + std::to_string(layer) + "." + suffix; }

std::string dense_values_name(const std::string& name, DenseMode mode) {
  return name + (mode == DenseMode::kQ8 ? ".q" : ".w");
}
std::string dense_scales_name(const std::string& name) { return name + ".s"; }

void t16_tile(const uint8_t* src, int rows, int row_bytes, int unit, uint8_t* dst) {
  const int chunks = row_bytes / unit;
  for (int n = 0; n < rows; ++n) {
    const uint8_t* s = src + static_cast<size_t>(n) * row_bytes;
    uint8_t* band = dst + static_cast<size_t>(n / 16) * 16 * row_bytes + static_cast<size_t>(n % 16) * unit;
    for (int c = 0; c < chunks; ++c) std::memcpy(band + static_cast<size_t>(c) * 16 * unit, s + c * unit, unit);
  }
}

void t16_untile(const uint8_t* src, int rows, int row_bytes, int unit, uint8_t* dst) {
  const int chunks = row_bytes / unit;
  for (int n = 0; n < rows; ++n) {
    uint8_t* d = dst + static_cast<size_t>(n) * row_bytes;
    const uint8_t* band = src + static_cast<size_t>(n / 16) * 16 * row_bytes + static_cast<size_t>(n % 16) * unit;
    for (int c = 0; c < chunks; ++c) std::memcpy(d + c * unit, band + static_cast<size_t>(c) * 16 * unit, unit);
  }
}

namespace {
float bf16_round(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return f;  // NaN
  u += 0x7fffu + ((u >> 16) & 1u);
  u &= 0xffff0000u;
  float r;
  std::memcpy(&r, &u, 4);
  return r;
}
}  // namespace

float nvfp4_global_scale(float amax, float denominator) { return bf16_round(amax) / bf16_round(denominator); }

ModelConfig expected_config() {
  ModelConfig c;
  std::memset(&c, 0, sizeof(c));
  c.hidden = m::kHidden;
  c.layers = m::kLayers;
  c.heads = m::kHeads;
  c.kv_heads = m::kKvHeads;
  c.head_dim = m::kHeadDim;
  c.d_rel = m::kRelDim;
  c.rel_extent = m::kRelExtent;
  c.window = m::kWindow;
  c.experts = m::kExperts;
  c.top_k = m::kTopK;
  c.inter = m::kInter;
  c.vocab = m::kVocab;
  c.vocab_embed = m::kVocabEmbed;
  c.conv_taps = m::kConvTaps;
  c.gate_rank = m::kGateRank;
  c.loop_begin = m::kLoopBegin;
  c.loop_end = m::kLoopEnd;
  c.passes = m::kPasses;
  c.block_every = m::kBlockEvery;
  c.nvfp4_layers = m::kNvfp4Layers;
  for (int l = 0; l < m::kLayers; ++l)
    if (m::layer_is_global(l)) c.global_mask |= 1u << l;
  c.eos_token_id = 200006;
  c.rms_eps = m::kRmsEps;
  c.qk_clip = m::kQkClip;
  c.rel_clip = m::kRelClip;
  c.log_floor = m::kLogScaleFloor;
  c.log_alpha = m::kLogScaleAlpha;
  c.gate_cap = m::kGateCap;
  c.up_cap = m::kUpCap;
  c.route_scale = m::kRouteScale;
  c.logit_cap = m::kLogitCap;
  c.nvfp4_denominator = 2688.0f;
  return c;
}

Status check_config(const ModelConfig& cfg) {
  const ModelConfig e = expected_config();
#define TS_CFG_INT(f)                                                                                     \
  if (cfg.f != e.f) return invalid_argument("model config: " #f " is %lld, the layout contract has %lld", \
                                            static_cast<long long>(cfg.f), static_cast<long long>(e.f));
#define TS_CFG_FLT(f) \
  if (cfg.f != e.f) return invalid_argument("model config: " #f " is %.9g, the layout contract has %.9g", cfg.f, e.f);
  TS_CFG_INT(hidden) TS_CFG_INT(layers) TS_CFG_INT(heads) TS_CFG_INT(kv_heads) TS_CFG_INT(head_dim)
  TS_CFG_INT(d_rel) TS_CFG_INT(rel_extent) TS_CFG_INT(window) TS_CFG_INT(experts) TS_CFG_INT(top_k)
  TS_CFG_INT(inter) TS_CFG_INT(vocab) TS_CFG_INT(vocab_embed) TS_CFG_INT(conv_taps) TS_CFG_INT(gate_rank)
  TS_CFG_INT(loop_begin) TS_CFG_INT(loop_end) TS_CFG_INT(passes) TS_CFG_INT(block_every)
  TS_CFG_INT(nvfp4_layers) TS_CFG_INT(global_mask)
  TS_CFG_FLT(rms_eps) TS_CFG_FLT(qk_clip) TS_CFG_FLT(rel_clip) TS_CFG_FLT(log_floor) TS_CFG_FLT(log_alpha)
  TS_CFG_FLT(gate_cap) TS_CFG_FLT(up_cap) TS_CFG_FLT(route_scale) TS_CFG_FLT(logit_cap)
  TS_CFG_FLT(nvfp4_denominator)
#undef TS_CFG_INT
#undef TS_CFG_FLT
  return Status::ok();
}

// ---- binding ---------------------------------------------------------------------------------------
namespace {

class Binder {
 public:
  Binder(const WeightFile& f, const void* base, const std::unordered_map<std::string, float>* host_scalars)
      : f_(f), base_(static_cast<const uint8_t*>(base)), host_scalars_(host_scalars) {}

  template <typename T>
  Status get(const std::string& name, DType dtype, Layout layout, std::vector<int64_t> shape, const T** out) {
    const TensorInfo* t = f_.find(name);
    if (!t) return not_found("weight file has no tensor '%s'", name.c_str());
    if (t->dtype != dtype || t->layout != layout || t->shape != shape || t->group != Group::kText) {
      TensorInfo want;
      want.dtype = dtype;
      want.layout = layout;
      want.shape = shape;
      return invalid_argument("tensor '%s' is %s, the layout contract needs %s", name.c_str(), t->describe().c_str(),
                              want.describe().c_str());
    }
    *out = reinterpret_cast<const T*>(base_ + t->offset);
    return Status::ok();
  }

  Status dense(const std::string& name, int n, int k, DenseWeights* w) {
    w->n = n;
    w->k = k;
    switch (f_.dense_mode()) {
      case DenseMode::kNvfp4: {
        if (f_.find(name + ".codes") != nullptr) {
          w->type = WeightType::kNvfp4;
          w->group = 16;
          w->scales = nullptr;
          const uint8_t* codes = nullptr;
          TS_RETURN_IF_ERROR(get(name + ".codes", DType::kU8, Layout::kT16Nvfp4Codes, {n, k / 2}, &codes));
          TS_RETURN_IF_ERROR(get(name + ".scales", DType::kU8, Layout::kT16Nvfp4Scales, {n, k / 16}, &w->nvfp4_scales));
          const TensorInfo* gs_t = f_.find(name + ".gscale");
          if (!gs_t || gs_t->dtype != DType::kF32 || gs_t->nbytes != sizeof(float))
            return invalid_argument("nvfp4 dense tensor '%s.gscale' missing or invalid", name.c_str());
          float gs = 1.0f;
          auto it = host_scalars_ ? host_scalars_->find(name + ".gscale") : std::unordered_map<std::string, float>::const_iterator{};
          if (host_scalars_ && it != host_scalars_->end()) {
            gs = it->second;
          } else {
            std::memcpy(&gs, f_.data(*gs_t), sizeof(float));
          }
          w->nvfp4_gscale = gs;
          w->data = codes;
          return Status::ok();
        }
        // Fall through to Q8 for matrices kept in Q8 (e.g. lm_head).
        [[fallthrough]];
      }
      case DenseMode::kQ8: {
        const int group = static_cast<int>(f_.header().q8_group);
        w->type = WeightType::kQ8;
        w->group = group;
        const int8_t* q = nullptr;
        TS_RETURN_IF_ERROR(get(dense_values_name(name, DenseMode::kQ8), DType::kI8, Layout::kQ8Values, {n, k}, &q));
        TS_RETURN_IF_ERROR(get(dense_scales_name(name), DType::kF32, Layout::kQ8Scales,
                               {n, kernels::dense::groups_per_row(k, group)}, &w->scales));
        w->data = q;
        return Status::ok();
      }
      case DenseMode::kBF16: {
        w->type = WeightType::kBF16;
        w->scales = nullptr;
        const uint16_t* p = nullptr;
        TS_RETURN_IF_ERROR(get(dense_values_name(name, DenseMode::kBF16), DType::kBF16, Layout::kPlain, {n, k}, &p));
        w->data = p;
        return Status::ok();
      }
      case DenseMode::kF16: break;
    }
    return unimplemented("dense mode f16 has no kernel weight type; tensor '%s' is readable by name only",
                         name.c_str());
  }

  Status experts(int l, bool w13, m::ExpertMatrix* x) {
    const bool nv = m::layer_is_nvfp4(l);
    x->format = nv ? m::ExpertFormat::kNvfp4 : m::ExpertFormat::kMxfp8;
    x->rows = m::kW13Rows;
    x->cols = w13 ? m::kHidden : m::kInter;
    const std::string base = layer_name(l, w13 ? "experts.w13" : "experts.w2");
    const int cb = m::expert_row_code_bytes(x->format, x->cols);
    const int sb = m::expert_row_scale_bytes(x->format, x->cols);
    TS_RETURN_IF_ERROR(get(base + ".codes", DType::kU8, nv ? Layout::kT16Nvfp4Codes : Layout::kT16Mxfp8Codes,
                           {m::kExperts, x->rows, cb}, &x->codes));
    TS_RETURN_IF_ERROR(get(base + ".scales", DType::kU8, nv ? Layout::kT16Nvfp4Scales : Layout::kT16Mxfp8Scales,
                           {m::kExperts, x->rows, sb}, &x->scales));
    x->gscale = nullptr;
    if (nv) TS_RETURN_IF_ERROR(get(base + ".gscale", DType::kF32, Layout::kPlain, {m::kExperts}, &x->gscale));
    return Status::ok();
  }

 private:
  const WeightFile& f_;
  const uint8_t* base_;
  const std::unordered_map<std::string, float>* host_scalars_;
};

}  // namespace

Status bind_model_weights(const ModelConfig& cfg, DenseMode dense_mode, uint32_t q8_group,
                          const std::vector<TensorInfo>& tensors, const void* base, model::ModelWeights* out,
                          const std::unordered_map<std::string, float>* host_scalars) {
  WeightFile mem;
  FileHeader h{};
  h.model_id = kModelInkling2Mini;
  h.dense_mode = static_cast<uint32_t>(dense_mode);
  h.q8_group = q8_group;
  mem.open_memory(h, cfg, tensors, {}, "<device>");
  return bind_model_weights(mem, base, out, host_scalars);
}

Status bind_model_weights(const WeightFile& file, const void* base, model::ModelWeights* out,
                          const std::unordered_map<std::string, float>* host_scalars) {
  if (!base) return invalid_argument("bind_model_weights: null base");
  if (reinterpret_cast<uintptr_t>(base) % kTensorAlign != 0)
    return invalid_argument("bind_model_weights: base is not %zu-byte aligned", kTensorAlign);
  if (file.header().model_id != kModelInkling2Mini) return invalid_argument("not an Inkling 2 Mini weight file");
  TS_RETURN_IF_ERROR(check_config(file.config()));
  Binder b(file, base, host_scalars);
  model::ModelWeights w;
  constexpr int H = m::kHidden;
  TS_RETURN_IF_ERROR(b.get("embed", DType::kBF16, Layout::kPlain, {m::kVocabEmbed, H}, &w.embed));
  TS_RETURN_IF_ERROR(b.get("embed_norm", DType::kF32, Layout::kPlain, {H}, &w.embed_norm));
  TS_RETURN_IF_ERROR(b.get("final_norm", DType::kF32, Layout::kPlain, {H}, &w.final_norm));
  TS_RETURN_IF_ERROR(b.get("output_query", DType::kF32, Layout::kPlain, {H}, &w.output_query));
  TS_RETURN_IF_ERROR(b.get("msg_queries", DType::kF32, Layout::kPlain, {m::kLoopLayers, 4, H}, &w.msg_queries));
  TS_RETURN_IF_ERROR(b.dense("lm_head", m::kVocab, H, &w.lm_head));

  for (int l = 0; l < m::kLayers; ++l) {
    model::LayerWeights& L = w.layers[l];
    const bool global = m::layer_is_global(l);
    auto n = [l](const char* s) { return layer_name(l, s); };
    if (l > 0) TS_RETURN_IF_ERROR(b.get(n("attn_query"), DType::kF32, Layout::kPlain, {global ? 3 : 1, H}, &L.attn_query));
    TS_RETURN_IF_ERROR(b.get(n("mlp_query"), DType::kF32, Layout::kPlain, {H}, &L.mlp_query));
    if (global) {
      TS_RETURN_IF_ERROR(b.get(n("q_norm"), DType::kF32, Layout::kPlain, {H}, &L.in_norm[0]));
      TS_RETURN_IF_ERROR(b.get(n("k_norm"), DType::kF32, Layout::kPlain, {H}, &L.in_norm[1]));
      TS_RETURN_IF_ERROR(b.get(n("v_norm"), DType::kF32, Layout::kPlain, {H}, &L.in_norm[2]));
    } else {
      TS_RETURN_IF_ERROR(b.get(n("attn_norm"), DType::kF32, Layout::kPlain, {H}, &L.in_norm[0]));
      L.in_norm[1] = L.in_norm[2] = L.in_norm[0];
    }
    TS_RETURN_IF_ERROR(b.get(n("mlp_norm"), DType::kF32, Layout::kPlain, {H}, &L.mlp_norm));
    TS_RETURN_IF_ERROR(b.get(n("attn_sconv_taps"), DType::kF32, Layout::kPlain, {H, m::kConvTaps}, &L.attn_sconv_taps));
    TS_RETURN_IF_ERROR(b.get(n("mlp_sconv_taps"), DType::kF32, Layout::kPlain, {H, m::kConvTaps}, &L.mlp_sconv_taps));

    model::AttnWeights& A = L.attn;
    const int kv_rows = global ? m::kWkSideRowsGlobal : m::kWkSideRowsLocal;
    TS_RETURN_IF_ERROR(b.dense(n("attn.wq_side"), m::kWqSideRows, H, &A.wq_side));
    TS_RETURN_IF_ERROR(b.dense(n("attn.wk_side"), kv_rows, H, &A.wk_side));
    TS_RETURN_IF_ERROR(b.dense(n("attn.wv_side"), kv_rows, H, &A.wv_side));
    TS_RETURN_IF_ERROR(b.dense(n("attn.wo"), H, m::kQDim, &A.wo));
    TS_RETURN_IF_ERROR(b.get(n("attn.q_clip_scale"), DType::kF32, Layout::kPlain, {m::kHeads, m::kHeadDim}, &A.q_clip_scale));
    TS_RETURN_IF_ERROR(b.get(n("attn.rel_clip_scale"), DType::kF32, Layout::kPlain, {m::kHeads, m::kRelDim}, &A.rel_clip_scale));
    TS_RETURN_IF_ERROR(b.get(n("attn.rel_table"), DType::kBF16, Layout::kPlain, {m::kRelExtent, m::kRelDim}, &A.rel_table));
    TS_RETURN_IF_ERROR(b.get(n("attn.k_taps"), DType::kF32, Layout::kPlain, {m::kKvDim, m::kConvTaps}, &A.k_taps));
    TS_RETURN_IF_ERROR(b.get(n("attn.v_taps"), DType::kF32, Layout::kPlain, {m::kKvDim, m::kConvTaps}, &A.v_taps));

    TS_RETURN_IF_ERROR(b.get(n("router"), DType::kBF16, Layout::kPlain, {m::kExperts, H}, &L.router));
    TS_RETURN_IF_ERROR(b.get(n("router_bias"), DType::kF32, Layout::kPlain, {m::kExperts}, &L.router_bias));
    TS_RETURN_IF_ERROR(b.experts(l, true, &L.experts.w13));
    TS_RETURN_IF_ERROR(b.experts(l, false, &L.experts.w2));
    if (m::layer_is_loop(l)) {
      TS_RETURN_IF_ERROR(b.get(n("gates.down"), DType::kBF16, Layout::kPlain, {4, m::kGateRank, m::kGateIn}, &L.gates.down));
      TS_RETURN_IF_ERROR(b.get(n("gates.fg"), DType::kBF16, Layout::kPlain, {4, H, 2 * m::kGateRank}, &L.gates.fg));
    }
  }
  *out = w;
  return Status::ok();
}

}  // namespace weights
}  // namespace ts
