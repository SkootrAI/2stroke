// Checkpoint tests: a converted .2sw file against the original safetensors checkpoint.
//   TWOSTROKE_MODEL_DIR  (default /srv/models/inkling2-mini-hf)
//   TWOSTROKE_2SW        (default /srv/models/2stroke/inkling2-mini.2sw)
// Each test SKIPs when either is missing. Tensors are read back from the .2sw through the bound
// model::ModelWeights view (host mapping) and the contract's offset formulas, turned into floats,
// and compared with the checkpoint:
//  - experts: dequantized to bf16 with the CPU reference's scalar formats (src/ref/numeric.h) on
//    both sides, which must agree bit for bit; gs from amax / denominator;
//  - dense Q8G: every sampled row must equal a fresh quantization of the checkpoint row, and the
//    dequantized matrix error against BF16 is reported; BF16 mode must be bit-identical;
//  - everything else: exact (upcasts, re-orders, merges, slices).
#include <sys/stat.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "core/test.h"
#include "kernels/dense/dense_format.h"
#include "blocks/inkling2/layout.h"
#include "ref/numeric.h"
#include "weights/file.h"
#include "weights/inkling.h"
#include "weights/safetensors.h"

using namespace ts;
using namespace ts::weights;
namespace m = ts::model;
namespace dense = ts::kernels::dense;

namespace {

std::string env_or(const char* key, const char* fallback) {
  const char* e = std::getenv(key);
  return e && *e ? e : fallback;
}

bool exists(const std::string& p) {
  struct stat st;
  return ::stat(p.c_str(), &st) == 0;
}

struct Fixture {
  SafetensorsFile st;
  WeightFile w2;
  m::ModelWeights mw;
  bool ok = false;
};

Fixture* fixture() {
  static std::unique_ptr<Fixture> f;
  static bool tried = false;
  if (!tried) {
    tried = true;
    const std::string ck = env_or("TWOSTROKE_MODEL_DIR", "/srv/models/inkling2-mini-hf") + "/model-00001-of-00001.safetensors";
    const std::string w = env_or("TWOSTROKE_2SW", "/srv/models/2stroke/inkling2-mini.2sw");
    if (!exists(ck) || !exists(w)) return nullptr;
    f.reset(new Fixture);
    Status s = f->st.open(ck);
    if (s.is_ok()) s = f->w2.open(w);
    if (s.is_ok()) s = bind_model_weights(f->w2, f->w2.data_base(), &f->mw);
    if (!s.is_ok()) std::fprintf(stderr, "fixture: %s\n", s.to_string().c_str());
    f->ok = s.is_ok();
  }
  return f && f->ok ? f.get() : nullptr;
}

#define NEED_FIXTURE()                                                    \
  Fixture* fx = fixture();                                                \
  if (!fx) SKIP("needs the checkpoint and the converted .2sw (see file header)")

const StTensor* src(Fixture* fx, const std::string& name) {
  const StTensor* t = fx->st.find("model.llm." + name);
  if (!t) ::ts::test::report_failure(__FILE__, __LINE__, "checkpoint lacks " + name);
  return t;
}

const uint16_t* bf16(const StTensor* t) { return reinterpret_cast<const uint16_t*>(t->data); }
const float* f32(const StTensor* t) { return reinterpret_cast<const float*>(t->data); }
uint32_t bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}
float up(uint16_t b) { return ref::bf16_to_float(b); }

std::string L(int l, const char* s) { return "layers." + std::to_string(l) + "." + s; }

// ---- expert oracle ---------------------------------------------------------------------------------
// One dequantized row (bf16 values as floats) from the checkpoint tensors.
void oracle_row(Fixture* fx, int l, bool w13, int e, int n, std::vector<float>* out) {
  const bool nv = l < m::kNvfp4Layers;
  const int K = w13 ? m::kHidden : m::kInter;
  const std::string base = L(l, w13 ? "mlp.experts.w13" : "mlp.experts.w2");
  const StTensor* codes = src(fx, base + "_weight");
  const StTensor* scales = src(fx, base + "_weight_scale");
  out->assign(K, 0.0f);
  const size_t row = static_cast<size_t>(e) * m::kW13Rows + n;
  if (nv) {
    const float gs = ref::bf(f32(src(fx, base + "_weight_amax"))[e]) /
                     ref::bf(f32(src(fx, base + "_weight_outer_scale_denominator"))[0]);
    const uint8_t* c = codes->data + row * (K / 2);
    const uint8_t* s = scales->data + row * (K / 16);
    for (int k = 0; k < K; ++k) {
      const uint8_t code = (k & 1) ? c[k / 2] >> 4 : c[k / 2] & 15;
      (*out)[k] = ref::bf((ref::e2m1_to_float(code) * ref::e4m3_to_float(s[k / 16])) * gs);
    }
  } else {
    const uint8_t* q = codes->data + row * K;
    const uint8_t* s = scales->data + row * (K / 32);
    for (int k = 0; k < K; ++k) (*out)[k] = ref::bf(ref::e4m3_to_float(q[k]) * ref::ue8m0_to_float(s[k / 32]));
  }
}

// The same row read back from the .2sw (T16 offsets of layout.h, gs from the file).
void w2_row(const m::ExpertMatrix& x, int e, int n, std::vector<float>* out) {
  const int K = x.cols;
  const int cb = m::expert_row_code_bytes(x.format, K);
  const int sb = m::expert_row_scale_bytes(x.format, K);
  const uint8_t* codes = x.codes + static_cast<size_t>(e) * x.code_plane();
  const uint8_t* scales = x.scales + static_cast<size_t>(e) * x.scale_plane();
  out->assign(K, 0.0f);
  auto scale_byte = [&](int blk) { return scales[m::t16_scale_offset(sb, n, blk / 4) + blk % 4]; };
  if (x.format == m::ExpertFormat::kNvfp4) {
    const float gs = x.gscale[e];
    for (int k = 0; k < K; ++k) {
      const int j = k / 2;
      const uint8_t byte = codes[m::t16_code_offset(cb, n, j / 16) + j % 16];
      const uint8_t code = (k & 1) ? byte >> 4 : byte & 15;
      (*out)[k] = ref::bf((ref::e2m1_to_float(code) * ref::e4m3_to_float(scale_byte(k / 16))) * gs);
    }
  } else {
    for (int k = 0; k < K; ++k) {
      const uint8_t q = codes[m::t16_code_offset(cb, n, k / 16) + k % 16];
      (*out)[k] = ref::bf(ref::e4m3_to_float(q) * ref::ue8m0_to_float(scale_byte(k / 32)));
    }
  }
}

// ---- dense helpers ---------------------------------------------------------------------------------
struct DenseCheck {
  long rows = 0, bad_rows = 0;
  double err2 = 0.0, ref2 = 0.0;  // over the checked rows: sum (w - wq)^2, sum w^2
};

// Checks row `r` of a bound dense matrix against a BF16 source row.
void check_dense_row(Fixture* fx, const dense::DenseWeights& w, int r, const uint16_t* src_row, DenseCheck* dc) {
  const int K = w.k;
  ++dc->rows;
  if (w.type == dense::WeightType::kBF16) {
    if (std::memcmp(static_cast<const uint16_t*>(w.data) + static_cast<size_t>(r) * K, src_row, K * 2) != 0) ++dc->bad_rows;
    return;
  }
  const int group = w.group;
  const int G = dense::groups_per_row(K, group);
  auto q = dense::quantize_q8_bf16(src_row, 1, K, group, static_cast<dense::QuantMethod>(fx->w2.header().q8_method), 1);
  if (!q.is_ok()) {
    ++dc->bad_rows;
    return;
  }
  const int8_t* fq = static_cast<const int8_t*>(w.data) + static_cast<size_t>(r) * K;
  const float* fs = w.scales + static_cast<size_t>(r) * G;
  bool same = std::memcmp(fq, q.value().q.data(), K) == 0;
  for (int g = 0; g < G; ++g) same = same && bits(fs[g]) == bits(q.value().scales[g]);
  if (!same) ++dc->bad_rows;
  const int eg = dense::effective_group(K, group);
  for (int k = 0; k < K; ++k) {
    const double a = up(src_row[k]);
    const double b = static_cast<double>(fq[k]) * fs[k / eg];
    dc->err2 += (a - b) * (a - b);
    dc->ref2 += a * a;
  }
}

}  // namespace

TEST(model_file_header_and_binding) {
  NEED_FIXTURE();
  const FileHeader& h = fx->w2.header();
  CHECK_EQ(h.layout_version, kLayoutVersion);
  CHECK(check_config(fx->w2.config()).is_ok());
  CHECK_EQ(reinterpret_cast<uintptr_t>(fx->mw.embed) % 256, 0u);
  // Every text tensor of the file is reachable from the bound view or is part of a dense pair /
  // expert set; the count per layer kind is fixed by the contract.
  size_t text = 0, vision = 0;
  for (const TensorInfo& t : fx->w2.tensors()) (t.group == Group::kText ? text : vision)++;
  const size_t dense_per = fx->w2.dense_mode() == DenseMode::kQ8 ? 2 : 1;
  // globals: embed, embed_norm, final_norm, output_query, msg_queries, lm_head
  size_t expect = 5 + dense_per;
  for (int l = 0; l < m::kLayers; ++l) {
    const bool g = m::layer_is_global(l);
    expect += (l > 0) + 1 + (g ? 3 : 1) + 1 + 2;        // queries, norms, branch conv taps
    expect += 4 * dense_per + 5;                         // projections, clips, rel table, k/v taps
    expect += 2;                                         // router, bias
    expect += m::layer_is_nvfp4(l) ? 6 : 4;              // experts
    expect += m::layer_is_loop(l) ? 2 : 0;               // gates
  }
  CHECK_EQ(text, expect);
  if (h.flags & 1) CHECK_EQ(vision, 422u);
  std::printf("    .2sw: %zu text + %zu vision tensors, text %.3f GB, data %.3f GB, dense %s\n", text, vision,
              static_cast<double>(h.text_bytes) / 1e9, static_cast<double>(h.data_bytes) / 1e9,
              dense_mode_name(fx->w2.dense_mode()));
}

TEST(model_experts_bit_exact) {
  NEED_FIXTURE();
  dense::Rng rng(7);
  std::vector<float> a, b;
  long rows = 0, bad = 0;
  for (int l = 0; l < m::kLayers; ++l) {
    const m::ExpertWeights& ex = fx->mw.layers[l].experts;
    for (int w13 = 0; w13 < 2; ++w13) {
      const m::ExpertMatrix& x = w13 ? ex.w13 : ex.w2;
      // gs table, exactly
      if (x.format == m::ExpertFormat::kNvfp4) {
        const std::string base = L(l, w13 ? "mlp.experts.w13" : "mlp.experts.w2");
        const float den = f32(src(fx, base + "_weight_outer_scale_denominator"))[0];
        CHECK_EQ(den, 2688.0f);
        for (int e = 0; e < m::kExperts; ++e)
          CHECK_EQ(bits(x.gscale[e]), bits(ref::bf(f32(src(fx, base + "_weight_amax"))[e]) / ref::bf(den)));
      }
      const bool heavy = l == 0 || l == 19 || l == 20 || l == 23;
      const int experts[] = {0, 63, 127, static_cast<int>(rng.next_u64() % 128)};
      for (int e : experts) {
        const int nrows = heavy ? 48 : 8;
        for (int i = 0; i < nrows; ++i) {
          const int n = i == 0 ? 0 : i == 1 ? m::kW13Rows - 1 : static_cast<int>(rng.next_u64() % m::kW13Rows);
          oracle_row(fx, l, w13 != 0, e, n, &a);
          w2_row(x, e, n, &b);
          ++rows;
          if (std::memcmp(a.data(), b.data(), a.size() * 4) != 0) ++bad;
        }
      }
    }
  }
  std::printf("    experts: %ld sampled rows (all 24 layers, W13 and W2), %ld differ from the reference dequant\n", rows, bad);
  CHECK_EQ(bad, 0);
}

TEST(model_expert_planes_untile_to_source) {
  NEED_FIXTURE();
  // Whole planes for a few experts per layer: untiling gives the checkpoint bytes back.
  long planes = 0, bad = 0;
  std::vector<uint8_t> back;
  for (int l = 0; l < m::kLayers; ++l)
    for (int w13 = 0; w13 < 2; ++w13) {
      const m::ExpertMatrix& x = w13 ? fx->mw.layers[l].experts.w13 : fx->mw.layers[l].experts.w2;
      const std::string base = L(l, w13 ? "mlp.experts.w13" : "mlp.experts.w2");
      const StTensor* codes = src(fx, base + "_weight");
      const StTensor* scales = src(fx, base + "_weight_scale");
      const int cb = m::expert_row_code_bytes(x.format, x.cols), sb = m::expert_row_scale_bytes(x.format, x.cols);
      for (int e : {1, 77, 126}) {
        back.resize(x.code_plane());
        t16_untile(x.codes + e * x.code_plane(), x.rows, cb, kT16CodeUnit, back.data());
        bad += std::memcmp(back.data(), codes->data + e * x.code_plane(), back.size()) != 0;
        back.resize(x.scale_plane());
        t16_untile(x.scales + e * x.scale_plane(), x.rows, sb, kT16ScaleUnit, back.data());
        bad += std::memcmp(back.data(), scales->data + e * x.scale_plane(), back.size()) != 0;
        planes += 2;
      }
    }
  std::printf("    expert planes: %ld untiled, %ld differ\n", planes, bad);
  CHECK_EQ(bad, 0);
}

TEST(model_dense_projections) {
  NEED_FIXTURE();
  dense::Rng rng(11);
  DenseCheck all;
  for (int l = 0; l < m::kLayers; ++l) {
    const m::AttnWeights& A = fx->mw.layers[l].attn;
    const bool g = m::layer_is_global(l);
    const std::string P = "layers." + std::to_string(l) + ".attn.";
    // (stacked row range start, source tensor, source rows)
    struct Seg {
      const dense::DenseWeights* w;
      int row0;
      const char* name;
      int rows;
    };
    std::vector<Seg> segs = {{&A.wq_side, m::kProjQ, "wq_du.weight", m::kQDim},
                             {&A.wq_side, m::kProjGate, "gate_attn.weight", m::kQDim},
                             {&A.wq_side, m::kProjRel, "wr_du.weight", m::kHeads * m::kRelDim},
                             {&A.wq_side, m::kProjSink, "attn_sink_proj.weight", m::kHeads},
                             {&A.wk_side, 0, "wk_dv.weight", m::kKvDim},
                             {&A.wv_side, 0, "wv_dv.weight", m::kKvDim},
                             {&A.wo, 0, "wo_ud.weight", m::kHidden}};
    if (g) {
      segs.push_back({&A.wk_side, m::kKvDim, "k_sconv.weight_proj", m::kDynTaps});
      segs.push_back({&A.wv_side, m::kKvDim, "v_sconv.weight_proj", m::kDynTaps});
    }
    for (const Seg& s : segs) {
      const StTensor* t = src(fx, P + s.name);
      const int K = s.w->k;
      for (int i = 0; i < 6; ++i) {
        const int r = i == 0 ? 0 : i == 1 ? s.rows - 1 : static_cast<int>(rng.next_u64() % s.rows);
        check_dense_row(fx, *s.w, s.row0 + r, bf16(t) + static_cast<size_t>(r) * K, &all);
      }
    }
    // wq_side padding rows are zero.
    if (A.wq_side.type == dense::WeightType::kQ8) {
      const int8_t* q = static_cast<const int8_t*>(A.wq_side.data);
      for (int r = m::kProjSink + m::kHeads; r < m::kWqSideRows; ++r) {
        for (int k = 0; k < m::kHidden; ++k) CHECK_EQ(q[static_cast<size_t>(r) * m::kHidden + k], 0);
        CHECK_EQ(A.wq_side.scales[static_cast<size_t>(r) * dense::groups_per_row(m::kHidden, A.wq_side.group)], 0.0f);
      }
    }
    CHECK_EQ(A.wk_side.n, g ? m::kWkSideRowsGlobal : m::kWkSideRowsLocal);
  }
  const double rel = std::sqrt(all.err2 / all.ref2);
  if (fx->w2.dense_mode() == DenseMode::kQ8)
    std::printf("    dense: %ld sampled rows, %ld differ from a fresh quantization; Q8G rel RMS error on them %.4f%%\n",
                all.rows, all.bad_rows, 100.0 * rel);
  else
    std::printf("    dense: %ld sampled rows, %ld differ from the checkpoint (BF16, exact)\n", all.rows, all.bad_rows);
  CHECK_EQ(all.bad_rows, 0);
  if (fx->w2.dense_mode() == DenseMode::kQ8) CHECK_LT(rel, 0.02);
}

TEST(model_lm_head_and_embedding) {
  NEED_FIXTURE();
  const StTensor* un = src(fx, "unembed.weight");
  const StTensor* em = src(fx, "embed.weight");
  CHECK_EQ(fx->mw.lm_head.n, m::kVocab);
  dense::Rng rng(5);
  DenseCheck dc;
  for (int i = 0; i < 64; ++i) {
    const int r = i == 0 ? 0 : i == 1 ? m::kVocab - 1 : static_cast<int>(rng.next_u64() % m::kVocab);
    check_dense_row(fx, fx->mw.lm_head, r, bf16(un) + static_cast<size_t>(r) * m::kHidden, &dc);
  }
  std::printf("    lm_head: %ld rows, %ld differ; rel RMS %.4f%%\n", dc.rows, dc.bad_rows,
              dc.ref2 > 0 ? 100.0 * std::sqrt(dc.err2 / dc.ref2) : 0.0);
  CHECK_EQ(dc.bad_rows, 0);
  // The embedding is stored whole and unchanged (all 201024 rows).
  CHECK(std::memcmp(fx->mw.embed, em->data, em->nbytes) == 0);
}

TEST(model_small_tensors_exact) {
  NEED_FIXTURE();
  constexpr int H = m::kHidden;
  auto same_up = [](const float* got, const uint16_t* want, size_t n) {
    for (size_t i = 0; i < n; ++i)
      if (bits(got[i]) != bits(up(want[i]))) return false;
    return true;
  };
  CHECK(same_up(fx->mw.embed_norm, bf16(src(fx, "embed_norm.weight")), H));
  CHECK(same_up(fx->mw.final_norm, bf16(src(fx, "norm.weight")), H));
  CHECK(std::memcmp(fx->mw.output_query, src(fx, "attn_res.output_query")->data, H * 4) == 0);
  // Merged message queries: q = Q[2l], k = KV[2l], v = KV[2l+1], mlp = Q[2l+1].
  const float* Q = f32(src(fx, "middle_cycle_cross_pass_queries"));
  const float* KV = f32(src(fx, "middle_cycle_cross_pass_kv_queries"));
  for (int l = 0; l < m::kLoopLayers; ++l) {
    const float* row = fx->mw.msg_queries + static_cast<size_t>(l) * 4 * H;
    CHECK(std::memcmp(row + 0 * H, Q + (2 * l) * H, H * 4) == 0);
    CHECK(std::memcmp(row + 1 * H, KV + (2 * l) * H, H * 4) == 0);
    CHECK(std::memcmp(row + 2 * H, KV + (2 * l + 1) * H, H * 4) == 0);
    CHECK(std::memcmp(row + 3 * H, Q + (2 * l + 1) * H, H * 4) == 0);
  }
  for (int l = 0; l < m::kLayers; ++l) {
    const m::LayerWeights& W = fx->mw.layers[l];
    const bool g = m::layer_is_global(l);
    const std::string P = "layers." + std::to_string(l) + ".";
    // Attention-side query: tensor l-1 (index shift +1); none for layer 0.
    if (l == 0) {
      CHECK(W.attn_query == nullptr);
    } else {
      const StTensor* q = src(fx, "attn_res.attn_queries." + std::to_string(l - 1));
      CHECK(std::memcmp(W.attn_query, q->data, q->nbytes) == 0);
      CHECK_EQ(q->nbytes, static_cast<uint64_t>((g ? 3 : 1) * H * 4));
    }
    CHECK(std::memcmp(W.mlp_query, src(fx, "attn_res.mlp_queries." + std::to_string(l))->data, H * 4) == 0);
    if (g) {
      CHECK(same_up(W.in_norm[0], bf16(src(fx, P + "q_input_norm.weight")), H));
      CHECK(same_up(W.in_norm[1], bf16(src(fx, P + "k_input_norm.weight")), H));
      CHECK(same_up(W.in_norm[2], bf16(src(fx, P + "v_input_norm.weight")), H));
    } else {
      CHECK(same_up(W.in_norm[0], bf16(src(fx, P + "attn_norm.weight")), H));
      CHECK(W.in_norm[1] == W.in_norm[0] && W.in_norm[2] == W.in_norm[0]);
    }
    CHECK(same_up(W.mlp_norm, bf16(src(fx, P + "mlp_norm.weight")), H));
    // Lag-order taps: static taps[c][lag] = w[c][0][3 - lag].
    auto static_ok = [&](const float* taps, const char* name, int C) {
      const uint16_t* w = bf16(src(fx, P + name));
      for (int c = 0; c < C; ++c)
        for (int lag = 0; lag < 4; ++lag)
          if (bits(taps[c * 4 + lag]) != bits(up(w[c * 4 + 3 - lag]))) return false;
      return true;
    };
    CHECK(static_ok(W.attn_sconv_taps, "attn_sconv.weight", H));
    CHECK(static_ok(W.mlp_sconv_taps, "mlp_sconv.weight", H));
    if (g) {
      // Dynamic: taps[c][lag] = static_w[lag][c].
      for (int kv = 0; kv < 2; ++kv) {
        const uint16_t* sw = bf16(src(fx, P + (kv ? "attn.v_sconv.static_w" : "attn.k_sconv.static_w")));
        const float* taps = kv ? W.attn.v_taps : W.attn.k_taps;
        bool ok = true;
        for (int c = 0; c < m::kKvDim; ++c)
          for (int lag = 0; lag < 4; ++lag) ok = ok && bits(taps[c * 4 + lag]) == bits(up(sw[lag * m::kKvDim + c]));
        CHECK(ok);
      }
    } else {
      CHECK(static_ok(W.attn.k_taps, "attn.k_sconv.weight", m::kKvDim));
      CHECK(static_ok(W.attn.v_taps, "attn.v_sconv.weight", m::kKvDim));
    }
    CHECK(same_up(W.attn.q_clip_scale, bf16(src(fx, P + "attn.q_l2_clip.scale")), m::kHeads * m::kHeadDim));
    CHECK(same_up(W.attn.rel_clip_scale, bf16(src(fx, P + "attn.rel_l2_clip.scale")), m::kHeads * m::kRelDim));
    {
      const uint16_t* proj = bf16(src(fx, P + "attn.rel_logits_proj.proj"));  // [16][1024]
      bool ok = true;
      for (int c = 0; c < m::kRelExtent; ++c)
        for (int i = 0; i < m::kRelDim; ++i) ok = ok && W.attn.rel_table[c * m::kRelDim + i] == proj[i * m::kRelExtent + c];
      CHECK(ok);
    }
    CHECK(std::memcmp(W.router, src(fx, P + "mlp.gate.weight")->data, m::kExperts * H * 2) == 0);
    CHECK(std::memcmp(W.router_bias, src(fx, P + "mlp.gate.bias")->data, m::kExperts * 4) == 0);
    if (m::layer_is_loop(l)) {
      const char* roles[4] = {"attn", "k", "v", "mlp"};
      for (int r = 0; r < 4; ++r) {
        const std::string C = P + "controllers." + roles[r] + ".";
        CHECK(std::memcmp(W.gates.down + static_cast<size_t>(r) * m::kGateRank * m::kGateIn,
                          src(fx, C + "down_weight")->data, m::kGateRank * m::kGateIn * 2) == 0);
        const uint16_t* fo = bf16(src(fx, C + "forget_weight"));
        const uint16_t* ga = bf16(src(fx, C + "gain_weight"));
        bool ok = true;
        for (int c = 0; c < H; ++c) {
          const uint16_t* row = W.gates.fg + (static_cast<size_t>(r) * H + c) * 128;
          ok = ok && std::memcmp(row, fo + c * 64, 128) == 0 && std::memcmp(row + 64, ga + c * 64, 128) == 0;
        }
        CHECK(ok);
      }
    } else {
      CHECK(W.gates.down == nullptr);
    }
  }
}

TEST(model_vision_as_stored) {
  NEED_FIXTURE();
  if (!(fx->w2.header().flags & 1)) SKIP("file has no vision tower");
  long n = 0, bad = 0;
  for (const StTensor& t : fx->st.tensors()) {
    if (t.name.compare(0, 13, "model.visual.") != 0) continue;
    const TensorInfo* w = fx->w2.find("vis." + t.name.substr(13));
    ++n;
    if (!w || w->group != Group::kVision || w->nbytes != t.nbytes || std::memcmp(fx->w2.data(*w), t.data, t.nbytes) != 0)
      ++bad;
  }
  CHECK_EQ(n, 422);
  CHECK_EQ(bad, 0);
}

TEST(model_checksums) {
  NEED_FIXTURE();
  CHECK_OK(fx->w2.verify_checksums());
}
