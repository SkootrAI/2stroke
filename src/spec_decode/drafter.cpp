// The DSpark drafter (spec_decode/drafter.h).
#include "spec_decode/drafter.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "kernels/misc/misc.h"
#include "spec_decode/drafter_kernels.h"
#include "weights/drafter_convert.h"
#include "weights/loader.h"

namespace ts {
namespace spec {

namespace dense = kernels::dense;

namespace {
size_t align256(size_t n) { return (n + 255) & ~size_t{255}; }
float bf16_host(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
}  // namespace

Drafter::~Drafter() { (void)stream_.synchronize(); }

Result<void*> Drafter::alloc(size_t bytes) {
  bytes = align256(bytes == 0 ? 256 : bytes);
  TS_ASSIGN_OR_RETURN(backend::Buffer b, dev_.alloc(bytes));
  TS_RETURN_IF_ERROR(dev_.fill_bytes_async(b, 0, 0, bytes, stream_));
  void* p = b.data();
  device_bytes_ += bytes;
  allocs_.push_back(std::move(b));
  return p;
}

Result<backend::Buffer*> Drafter::find_alloc(const void* p, size_t* off) {
  for (backend::Buffer& b : allocs_) {
    const uint8_t* base = static_cast<const uint8_t*>(b.data());
    if (p >= base && static_cast<const uint8_t*>(p) < base + b.size()) {
      *off = static_cast<const uint8_t*>(p) - base;
      return &b;
    }
  }
  return internal_error("drafter: pointer is not inside a drafter allocation");
}

Result<std::unique_ptr<Drafter>> Drafter::create(backend::Device& device, backend::Stream& stream,
                                                 const weights::WeightFile& file, const model::ModelWeights& target,
                                                 const DrafterOptions& options) {
  if (options.max_seqs < 1 || options.max_context < 16 || options.max_rows < 1 || options.max_rows > 64 ||
      options.max_tokens < 1 || options.window < 1)
    return invalid_argument("drafter: bad options");
  if (file.header().model_id != weights::kModelInkling2MiniDrafter)
    return invalid_argument("drafter: %s is not a drafter file (model id %u)", file.path().c_str(), file.header().model_id);
  std::unique_ptr<Drafter> d(new Drafter(device, stream, target, options));
  TS_RETURN_IF_ERROR(d->init(file));
  return d;
}

Status Drafter::init(const weights::WeightFile& file) {
  weights::UploadOptions uo;
  weights::UploadStats us;
  TS_ASSIGN_OR_RETURN(wbuf_, weights::upload_data(dev_, file, uo, &us));
  device_bytes_ += wbuf_.size();
  const uint8_t* base = static_cast<const uint8_t*>(wbuf_.data());
  auto tensor = [&](const std::string& name, std::vector<int64_t> shape) -> Result<const weights::TensorInfo*> {
    const weights::TensorInfo* t = file.find(name);
    if (!t) return not_found("drafter file: tensor %s is missing", name.c_str());
    if (t->dtype != weights::DType::kBF16 || t->shape != shape) return invalid_argument("drafter file: %s is %s", name.c_str(), t->describe().c_str());
    if (t->offset + t->nbytes > wbuf_.size()) return invalid_argument("drafter file: %s is outside the upload", name.c_str());
    return t;
  };
  auto mat = [&](const std::string& name, int n, int k) -> Result<DenseWeights> {
    TS_ASSIGN_OR_RETURN(const weights::TensorInfo* t, tensor(name, {n, k}));
    DenseWeights w;
    w.type = dense::WeightType::kBF16;
    w.n = n;
    w.k = k;
    w.group = 0;
    w.data = base + t->offset;
    return w;
  };
  // small vectors -> f32 on the device (one buffer)
  std::vector<float> smalls;
  std::vector<std::pair<const float**, size_t>> fixups;
  auto vec = [&](const std::string& name, int n, const float** dst) -> Status {
    TS_ASSIGN_OR_RETURN(const weights::TensorInfo* t, tensor(name, {n}));
    const uint16_t* src = reinterpret_cast<const uint16_t*>(file.data(*t));
    const size_t at = smalls.size();
    for (int i = 0; i < n; ++i) smalls.push_back(bf16_host(src[i]));
    while (smalls.size() % 64) smalls.push_back(0.0f);
    fixups.emplace_back(dst, at);
    return Status::ok();
  };
  for (int l = 0; l < kDLayers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    DrafterLayer& L = w_.layers[l];
    TS_ASSIGN_OR_RETURN(L.qkv, mat(p + "qkv", kDQkv, kDHidden));
    TS_ASSIGN_OR_RETURN(L.kv_ctx, mat(p + "kv_ctx", 2 * kDKv, kDHidden));
    TS_ASSIGN_OR_RETURN(L.o, mat(p + "self_attn.o_proj.weight", kDHidden, kDQ));
    TS_ASSIGN_OR_RETURN(L.gate, mat(p + "mlp.gate_proj.weight", kDInter, kDHidden));
    TS_ASSIGN_OR_RETURN(L.up, mat(p + "mlp.up_proj.weight", kDInter, kDHidden));
    TS_ASSIGN_OR_RETURN(L.down, mat(p + "mlp.down_proj.weight", kDHidden, kDInter));
    TS_RETURN_IF_ERROR(vec(p + "dflare_norm.weight", kDHidden, &L.dflare_norm));
    TS_RETURN_IF_ERROR(vec(p + "input_layernorm.weight", kDHidden, &L.in_norm));
    TS_RETURN_IF_ERROR(vec(p + "post_attention_layernorm.weight", kDHidden, &L.post_norm));
    TS_RETURN_IF_ERROR(vec(p + "self_attn.q_norm.weight", kDHeadDim, &L.q_norm));
    TS_RETURN_IF_ERROR(vec(p + "self_attn.k_norm.weight", kDHeadDim, &L.k_norm));
    TS_RETURN_IF_ERROR(vec(p + "self_attn.k_norm_ctx.weight", kDHeadDim, &L.k_norm_ctx));
  }
  TS_RETURN_IF_ERROR(vec("mask_embed", kDHidden, &w_.mask_embed));
  TS_RETURN_IF_ERROR(vec("norm.weight", kDHidden, &w_.norm));
  TS_RETURN_IF_ERROR(vec("markov_head.rnn_proj.bias", 3 * kRank, &w_.rnn_bias));
  TS_RETURN_IF_ERROR(vec("markov_head.hidden_out.bias", kDHidden, &w_.hidden_bias));
  TS_RETURN_IF_ERROR(vec("markov_head.dflare_norm.weight", kDHidden, &w_.markov_norm));
  {
    TS_ASSIGN_OR_RETURN(const weights::TensorInfo* t, tensor("fuse_weight", {4, 4}));
    const uint16_t* src = reinterpret_cast<const uint16_t*>(file.data(*t));
    const size_t at = smalls.size();
    for (int c = 0; c < 4; ++c) {
      float m = -INFINITY;
      for (int j = 0; j < 4; ++j) m = std::max(m, bf16_host(src[c * 4 + j]));
      float s = 0.0f, e[4];
      for (int j = 0; j < 4; ++j) s += (e[j] = std::exp(bf16_host(src[c * 4 + j]) - m));
      for (int j = 0; j < 4; ++j) {
        w_.alpha_host[c][j] = e[j] / s;
        smalls.push_back(w_.alpha_host[c][j]);
      }
    }
    while (smalls.size() % 64) smalls.push_back(0.0f);
    fixups.emplace_back(&w_.alpha, at);
  }
  {
    TS_ASSIGN_OR_RETURN(const weights::TensorInfo* t, tensor("markov_head.markov_w1.weight", {model::kVocabEmbed, kRank}));
    w_.markov_code = reinterpret_cast<const uint16_t*>(base + t->offset);
  }
  TS_ASSIGN_OR_RETURN(w_.rnn, mat("markov_head.rnn_proj.weight", 3 * kRank, kZ));
  TS_ASSIGN_OR_RETURN(w_.hidden_out, mat("markov_head.hidden_out.weight", kDHidden, kRank));
  {
    TS_ASSIGN_OR_RETURN(void* p, alloc(smalls.size() * 4));
    size_t off = 0;
    TS_ASSIGN_OR_RETURN(backend::Buffer * b, find_alloc(p, &off));
    TS_RETURN_IF_ERROR(stream_.synchronize());
    TS_RETURN_IF_ERROR(dev_.copy_to_device(*b, off, smalls.data(), smalls.size() * 4));
    for (auto& f : fixups) *f.first = static_cast<const float*>(p) + f.second;
  }

  // ---- context state ----
  const size_t S = static_cast<size_t>(opt_.max_seqs);
  for (int l = 0; l < kDLayers; ++l) {
    ctx_positions_[l] = l == 1 ? opt_.max_context : kCtxRing;
    TS_ASSIGN_OR_RETURN(void* p, alloc(S * ctx_positions_[l] * 2 * kDKv * 2));
    ctx_[l] = static_cast<uint16_t*>(p);
  }
  cm_slots_ = opt_.keep_all_cm ? opt_.max_context : 16;
  {
    TS_ASSIGN_OR_RETURN(void* p, alloc(S * cm_slots_ * kDHidden * 2));
    cm_ = static_cast<uint16_t*>(p);
  }
  // ---- capture scratch ----
  const size_t T = static_cast<size_t>(opt_.max_tokens);
  {
    TS_ASSIGN_OR_RETURN(void* p, alloc(T * 4 * kDHidden * 2));
    fused_ = static_cast<uint16_t*>(p);
  }
  {
    TS_ASSIGN_OR_RETURN(void* p, alloc(T * 2 * kDKv * 2));
    kvraw_ = static_cast<uint16_t*>(p);
  }
  {
    TS_ASSIGN_OR_RETURN(void* p, alloc(3 * T * 4));
    tok_meta_ = static_cast<int32_t*>(p);
  }
  TS_ASSIGN_OR_RETURN(tok_meta_host_, dev_.alloc(align256(3 * T * 4), backend::MemoryKind::kHostPinned));
  // ---- draft scratch ----
  const size_t R = static_cast<size_t>(opt_.max_rows), RS = R * kMaxSlots;
  {
    TS_ASSIGN_OR_RETURN(void* p, alloc(3 * R * 4));
    row_meta_ = static_cast<int32_t*>(p);
  }
  TS_ASSIGN_OR_RETURN(row_meta_host_, dev_.alloc(align256(3 * R * 4), backend::MemoryKind::kHostPinned));
  struct {
    void** p;
    size_t bytes;
  } bufs[] = {
      {reinterpret_cast<void**>(&x_), RS * kDHidden * 4},
      {reinterpret_cast<void**>(&a_), RS * kDHidden * 2},
      {reinterpret_cast<void**>(&qkv_), RS * kDQkv * 2},
      {reinterpret_cast<void**>(&att_), RS * kDQ * 2},
      {reinterpret_cast<void**>(&mlp_), RS * kDInter * 2},
      {reinterpret_cast<void**>(&y_), RS * kDHidden * 2},
      {reinterpret_cast<void**>(&z_), R * kZ * 2},
      {reinterpret_cast<void**>(&rnn_out_), R * 3 * kRank * 4},
      {reinterpret_cast<void**>(&state_), R * kRank * 4},
      {reinterpret_cast<void**>(&yhat_), R * kDHidden * 2},
      {reinterpret_cast<void**>(&raw_), R * model::kLogitsLd * 2},
      {reinterpret_cast<void**>(&logits_), R * model::kLogitsLd * 4},
      {reinterpret_cast<void**>(&drafts_), R * kMaxDraft * 4},
      {reinterpret_cast<void**>(&logp_), R * kMaxDraft * 4},
      {reinterpret_cast<void**>(&pmax_), R * kMaxDraft * 4},
  };
  for (auto& b : bufs) {
    TS_ASSIGN_OR_RETURN(void* p, alloc(b.bytes));
    *b.p = p;
  }

  // Precompute factored Markov LM-head projection M_proj = LM_head * W_out ([kVocab, kRank] Q8_g128).
  // Cuts draft LM-head DRAM reads from k * 460 MB to 1 * 460 MB + k * 52.8 MB (~3.9x reduction at k=7).
  const char* factor_env = std::getenv("TS_DRAFTER_FACTOR");
  const bool allow_factor = !(factor_env && factor_env[0] == '0');
  if (allow_factor && target_.lm_head.data != nullptr && target_.lm_head.n == model::kVocab &&
      target_.lm_head.k == kDHidden) {
    TS_ASSIGN_OR_RETURN(const weights::TensorInfo* wout_t,
                        tensor("markov_head.hidden_out.weight", {kDHidden, kRank}));
    const uint16_t* wout_host = reinterpret_cast<const uint16_t*>(file.data(*wout_t));
    std::vector<uint16_t> wout_T(static_cast<size_t>(kRank) * kDHidden);
    for (int h = 0; h < kDHidden; ++h) {
      for (int c = 0; c < kRank; ++c) {
        wout_T[static_cast<size_t>(c) * kDHidden + h] = wout_host[static_cast<size_t>(h) * kRank + c];
      }
    }
    TS_ASSIGN_OR_RETURN(backend::Buffer d_wout_T, dev_.alloc(align256(wout_T.size() * 2)));
    TS_RETURN_IF_ERROR(dev_.copy_to_device(d_wout_T, 0, wout_T.data(), wout_T.size() * 2));
    constexpr int kChunk = 16;
    constexpr int kGroup = 128;
    static_assert(kRank == 2 * kGroup, "kRank must be 2 * 128");
    TS_ASSIGN_OR_RETURN(backend::Buffer d_tmp,
                        dev_.alloc(align256(static_cast<size_t>(kChunk) * model::kVocab * 2)));
    std::vector<uint16_t> h_half(static_cast<size_t>(kGroup) * model::kVocab);
    std::vector<int8_t> q8_host(static_cast<size_t>(model::kVocab) * kRank);
    std::vector<float> sc_host(static_cast<size_t>(model::kVocab) * (kRank / kGroup));

    for (int g_idx = 0; g_idx < 2; ++g_idx) {
      const int c_base = g_idx * kGroup;
      for (int c0 = 0; c0 < kGroup; c0 += kChunk) {
        dense::GemvArgs g;
        g.w = target_.lm_head;
        g.x = static_cast<const uint16_t*>(d_wout_T.data()) + static_cast<size_t>(c_base + c0) * kDHidden;
        g.x_type = dense::DType::kBF16;
        g.ldx = kDHidden;
        g.batch = kChunk;
        g.y = d_tmp.data();
        g.y_type = dense::DType::kBF16;
        g.ldy = model::kVocab;
        TS_RETURN_IF_ERROR(dense::gemv(stream_, g));
        TS_RETURN_IF_ERROR(stream_.synchronize());
        TS_RETURN_IF_ERROR(dev_.copy_to_host(
            h_half.data() + static_cast<size_t>(c0) * model::kVocab, d_tmp, 0,
            static_cast<size_t>(kChunk) * model::kVocab * 2));
      }
      for (int v = 0; v < model::kVocab; ++v) {
        float vals[kGroup];
        float amax = 0.0f;
        for (int c = 0; c < kGroup; ++c) {
          const float f = bf16_host(h_half[static_cast<size_t>(c) * model::kVocab + v]);
          vals[c] = f;
          amax = std::max(amax, std::fabs(f));
        }
        const float sc = amax > 0.0f ? (amax / 127.0f) : 0.0f;
        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        sc_host[static_cast<size_t>(v) * 2 + g_idx] = sc;
        int8_t* dst = q8_host.data() + static_cast<size_t>(v) * kRank + c_base;
        for (int c = 0; c < kGroup; ++c) {
          const int q = static_cast<int>(std::lrintf(vals[c] * inv));
          dst[c] = static_cast<int8_t>(std::clamp(q, -127, 127));
        }
      }
    }

    TS_ASSIGN_OR_RETURN(void* q8_dev, alloc(q8_host.size()));
    TS_ASSIGN_OR_RETURN(void* sc_dev, alloc(sc_host.size() * sizeof(float)));
    TS_RETURN_IF_ERROR(stream_.synchronize());
    {
      size_t off = 0;
      TS_ASSIGN_OR_RETURN(backend::Buffer* qb, find_alloc(q8_dev, &off));
      TS_RETURN_IF_ERROR(dev_.copy_to_device(*qb, off, q8_host.data(), q8_host.size()));
    }
    {
      size_t off = 0;
      TS_ASSIGN_OR_RETURN(backend::Buffer* sb, find_alloc(sc_dev, &off));
      TS_RETURN_IF_ERROR(dev_.copy_to_device(*sb, off, sc_host.data(), sc_host.size() * sizeof(float)));
    }
    m_proj_.type = dense::WeightType::kQ8;
    m_proj_.n = model::kVocab;
    m_proj_.k = kRank;
    m_proj_.group = kGroup;
    m_proj_.data = q8_dev;
    m_proj_.scales = static_cast<const float*>(sc_dev);

    TS_ASSIGN_OR_RETURN(void* yb_p, alloc(R * kMaxDraft * kDHidden * 2));
    y_bias_ = static_cast<uint16_t*>(yb_p);
    TS_ASSIGN_OR_RETURN(void* bl_p, alloc(R * kMaxDraft * model::kLogitsLd * 4));
    base_logits_ = static_cast<float*>(bl_p);
    TS_ASSIGN_OR_RETURN(void* mu_p, alloc(R * kRank * 2));
    markov_u_ = static_cast<uint16_t*>(mu_p);
    factored_head_ = true;
  }
  return stream_.synchronize();
}

Status Drafter::consume(const model::CaptureView& v) {
  const int T = v.tokens;
  if (T <= 0) return Status::ok();
  if (T > opt_.max_tokens) return invalid_argument("drafter: capture of %d tokens (max_tokens %d)", T, opt_.max_tokens);
  const size_t cap = static_cast<size_t>(opt_.max_tokens);
  if (v.verify && v.final_pos_major && v.rows > 0 && T % v.rows == 0 && v.d_row_seq && v.d_tok_pos && T <= 1024) {
    // Pure device path for verify captures: avoids host staging and stays capturable in HIP graphs.
    TS_RETURN_IF_ERROR(dk::fill_verify_meta(stream_, v.rows, T / v.rows, v.d_row_seq, v.d_tok_pos, tok_meta_, cap));
  } else {
    int32_t* h = static_cast<int32_t*>(tok_meta_host_.data());
    for (int b = 0; b < v.rows; ++b) {
      const int seq = v.seq[b];
      if (seq >= opt_.max_seqs) return invalid_argument("drafter: sequence slot %d (max_seqs %d)", seq, opt_.max_seqs);
      for (int i = 0; i < v.ntok[b]; ++i) {
        const int t = v.tok0[b] + i;
        const int pos = v.npast[b] + i;
        if (pos >= opt_.max_context) return out_of_range("drafter: position %d (max_context %d)", pos, opt_.max_context);
        h[t] = seq;
        h[cap + t] = pos;
        h[2 * cap + t] = v.final_row(b, i);
      }
    }
    size_t off = 0;
    TS_ASSIGN_OR_RETURN(backend::Buffer * mb, find_alloc(tok_meta_, &off));
    TS_RETURN_IF_ERROR(dev_.copy_to_device_async(*mb, off, h, 3 * cap * 4, stream_));
  }
  dk::FuseArgs f;
  for (int j = 0; j < 3; ++j) f.h[j] = v.h[j];
  f.final_y = v.final_y;
  f.tokens = T;
  f.tok_seq = tok_meta_;
  f.tok_pos = tok_meta_ + cap;
  f.tok_final = tok_meta_ + 2 * cap;
  f.alpha = w_.alpha;
  for (int l = 0; l < kDLayers; ++l) f.norm[l] = w_.layers[l].dflare_norm;
  f.norm[3] = w_.markov_norm;
  f.fused = fused_;
  f.cm = cm_;
  f.cm_slots = cm_slots_;
  f.max_seqs = opt_.max_seqs;
  TS_RETURN_IF_ERROR(dk::fuse_context(stream_, f));
  for (int l = 0; l < kDLayers; ++l) {
    dense::GemvArgs g;
    g.w = w_.layers[l].kv_ctx;
    g.x = fused_ + static_cast<size_t>(l) * kDHidden;
    g.x_type = dense::DType::kBF16;
    g.ldx = 4 * kDHidden;
    g.batch = T;
    g.y = kvraw_;
    g.y_type = dense::DType::kBF16;
    g.ldy = 2 * kDKv;
    TS_RETURN_IF_ERROR(dense::gemv(stream_, g));
    dk::CtxPostArgs c;
    c.kvraw = kvraw_;
    c.tokens = T;
    c.tok_seq = tok_meta_;
    c.tok_pos = tok_meta_ + cap;
    c.k_norm = w_.layers[l].k_norm_ctx;
    c.ctx = ctx_[l];
    c.positions = ctx_positions_[l];
    c.ring = l != 1;
    c.max_seqs = opt_.max_seqs;
    TS_RETURN_IF_ERROR(dk::ctx_post(stream_, c));
  }
  return Status::ok();
}

Status Drafter::enqueue_draft(int R, int k, bool forced, bool target) {
  const int S = std::max(kTrainedSlots, k + 1);
  const int RS = R * S;
  const int32_t* row_seq = row_meta_;
  const int32_t* row_pos = row_meta_ + opt_.max_rows;
  {
    dk::BlockInputArgs b;
    b.rows = R;
    b.S = S;
    b.row_seq = row_seq;
    b.anchor_ids = cur_anchor_ids_;
    b.last_tok = cur_last_tok_;
    b.embed = target_.embed;
    b.embed_norm = target_.embed_norm;
    b.mask_embed = w_.mask_embed;
    b.x = x_;
    TS_RETURN_IF_ERROR(dk::block_input(stream_, b));
  }
  for (int l = 0; l < kDLayers; ++l) {
    const DrafterLayer& L = w_.layers[l];
    TS_RETURN_IF_ERROR(dk::rmsnorm_rows(stream_, x_, RS, L.in_norm, a_));
    {
      dense::GemvArgs g;
      g.w = L.qkv;
      g.x = a_;
      g.x_type = dense::DType::kBF16;
      g.ldx = kDHidden;
      g.batch = RS;
      g.y = qkv_;
      g.y_type = dense::DType::kBF16;
      g.ldy = kDQkv;
      TS_RETURN_IF_ERROR(dense::gemv(stream_, g));
    }
    {
      dk::BlockPostArgs p;
      p.qkv = qkv_;
      p.rows = R;
      p.S = S;
      p.row_pos = row_pos;
      p.q_norm = L.q_norm;
      p.k_norm = L.k_norm;
      TS_RETURN_IF_ERROR(dk::block_post(stream_, p));
    }
    {
      dk::BlockAttnArgs at;
      at.qkv = qkv_;
      at.out = att_;
      at.rows = R;
      at.S = S;
      at.row_seq = row_seq;
      at.row_pos = row_pos;
      at.ctx = ctx_[l];
      at.positions = ctx_positions_[l];
      at.ring = l != 1;
      at.window = l != 1 ? opt_.window : 0;
      at.causal = opt_.causal_block;
      at.max_seqs = opt_.max_seqs;
      TS_RETURN_IF_ERROR(dk::block_attention(stream_, at));
    }
    {
      dense::GemvArgs g;
      g.w = L.o;
      g.x = att_;
      g.x_type = dense::DType::kBF16;
      g.ldx = kDQ;
      g.batch = RS;
      g.y = x_;
      g.y_type = dense::DType::kF32;
      g.ldy = kDHidden;
      g.ep.residual = x_;
      g.ep.ld_aux = kDHidden;
      TS_RETURN_IF_ERROR(dense::gemv(stream_, g));
    }
    TS_RETURN_IF_ERROR(dk::rmsnorm_rows(stream_, x_, RS, L.post_norm, a_));
    {
      dense::GemvArgs g;
      g.w = L.gate;
      g.w_up = L.up;
      g.ep.glu = dense::GluKind::kSilu;
      g.x = a_;
      g.x_type = dense::DType::kBF16;
      g.ldx = kDHidden;
      g.batch = RS;
      g.y = mlp_;
      g.y_type = dense::DType::kBF16;
      g.ldy = kDInter;
      TS_RETURN_IF_ERROR(dense::gemv(stream_, g));
    }
    {
      dense::GemvArgs g;
      g.w = L.down;
      g.x = mlp_;
      g.x_type = dense::DType::kBF16;
      g.ldx = kDInter;
      g.batch = RS;
      g.y = x_;
      g.y_type = dense::DType::kF32;
      g.ldy = kDHidden;
      g.ep.residual = x_;
      g.ep.ld_aux = kDHidden;
      TS_RETURN_IF_ERROR(dense::gemv(stream_, g));
    }
  }
  TS_RETURN_IF_ERROR(dk::rmsnorm_rows(stream_, x_, RS, w_.norm, y_));
  if (factored_head_) {
    // One batched LM-head pass over all R*k slots: base_logits[(j-1)*R + r] = LM_head * (Y[r*S + j] + b_out).
    TS_RETURN_IF_ERROR(dk::add_bias_slots(stream_, y_, w_.hidden_bias, y_bias_, R, S, k));
    {
      dense::GemvArgs g;
      g.w = target_.lm_head;
      g.x = y_bias_;
      g.x_type = dense::DType::kBF16;
      g.ldx = kDHidden;
      g.batch = R * k;
      g.y = base_logits_;
      g.y_type = dense::DType::kF32;
      g.ldy = model::kLogitsLd;
      TS_RETURN_IF_ERROR(dense::gemv(stream_, g));
    }
  }
  for (int j = 1; j <= k; ++j) {
    {
      dk::MarkovZArgs z;
      z.rows = R;
      z.S = S;
      z.j = j;
      z.row_seq = row_seq;
      z.row_pos = row_pos;
      z.anchor_ids = cur_anchor_ids_;
      z.last_tok = cur_last_tok_;
      z.prev = forced ? cur_forced_ : drafts_;
      z.prev_ld = forced ? cur_forced_ld_ : kMaxDraft;
      z.state = state_;
      z.code = w_.markov_code;
      z.y = y_;
      z.cm = cm_;
      z.cm_slots = cm_slots_;
      z.g_zero = opt_.g_zero;
      z.z = z_;
      TS_RETURN_IF_ERROR(dk::markov_z(stream_, z));
    }
    {
      dense::GemvArgs g;
      g.w = w_.rnn;
      g.x = z_;
      g.x_type = dense::DType::kBF16;
      g.ldx = kZ;
      g.batch = R;
      g.y = rnn_out_;
      g.y_type = dense::DType::kF32;
      g.ldy = 3 * kRank;
      TS_RETURN_IF_ERROR(dense::gemv(stream_, g));
    }
    if (factored_head_) {
      TS_RETURN_IF_ERROR(dk::markov_step_u(stream_, rnn_out_, w_.rnn_bias, state_, markov_u_, R, j));
      {
        dense::GemvArgs g;
        g.w = m_proj_;
        g.x = markov_u_;
        g.x_type = dense::DType::kBF16;
        g.ldx = kRank;
        g.batch = R;
        g.y = logits_;
        g.y_type = dense::DType::kF32;
        g.ldy = model::kLogitsLd;
        g.ep.residual = base_logits_ + static_cast<size_t>(j - 1) * static_cast<size_t>(R) * model::kLogitsLd;
        g.ep.ld_aux = model::kLogitsLd;
        TS_RETURN_IF_ERROR(dense::gemv(stream_, g));
      }
      TS_RETURN_IF_ERROR(dk::softcap_inplace(stream_, logits_, R));
    } else {
      {
        dk::MarkovCellArgs c;
        c.rows = R;
        c.S = S;
        c.j = j;
        c.rnn_out = rnn_out_;
        c.rnn_bias = w_.rnn_bias;
        c.state = state_;
        c.w_out = static_cast<const uint16_t*>(w_.hidden_out.data);
        c.b_out = w_.hidden_bias;
        c.y = y_;
        c.yhat = yhat_;
        TS_RETURN_IF_ERROR(dk::markov_cell(stream_, c));
      }
      {
        kernels::misc::HeadArgs h;
        h.w = &target_;
        h.y = yhat_;
        h.rows = R;
        h.raw = raw_;
        h.logits = logits_;
        TS_RETURN_IF_ERROR(kernels::misc::lm_head(stream_, h));
      }
    }
    {
      dk::SelectArgs s;
      s.rows = R;
      s.j = j;
      s.logits = logits_;
      s.drafts = drafts_;
      s.target = target ? cur_target_ : nullptr;
      s.target_ld = cur_target_ld_;
      s.logp = logp_;
      s.pmax = pmax_;
      TS_RETURN_IF_ERROR(dk::select(stream_, s));
    }
  }
  return Status::ok();
}

Status Drafter::draft(const DraftArgs& a) {
  const int R = static_cast<int>(a.seq.size());
  if (R < 1 || R > opt_.max_rows || a.pos.size() != a.seq.size())
    return invalid_argument("drafter: %d rows (max %d) / %zu positions", R, opt_.max_rows, a.pos.size());
  if (a.k < 1 || a.k > kMaxDraft) return invalid_argument("drafter: k = %d not in 1..%d", a.k, kMaxDraft);
  if (!a.anchor_ids && !a.last_tok) return invalid_argument("drafter: no anchor ids");
  if (a.forced && a.forced_ld < a.k - 1) return invalid_argument("drafter: forced_ld < k - 1");
  if (a.target && a.target_ld < a.k) return invalid_argument("drafter: target_ld < k");
  for (int r = 0; r < R; ++r) {
    if (a.seq[r] < 0 || a.seq[r] >= opt_.max_seqs) return invalid_argument("drafter: row %d: sequence %d", r, a.seq[r]);
    if (a.pos[r] < 1 || a.pos[r] + kMaxSlots > opt_.max_context)
      return out_of_range("drafter: row %d: anchor position %d (max_context %d)", r, a.pos[r], opt_.max_context);
  }
  TS_RETURN_IF_ERROR(stream_.synchronize());  // the pinned row staging is reused
  int32_t* h = static_cast<int32_t*>(row_meta_host_.data());
  for (int r = 0; r < opt_.max_rows; ++r) {
    h[r] = r < R ? a.seq[r] : -1;
    h[opt_.max_rows + r] = r < R ? a.pos[r] : 1;
    h[2 * opt_.max_rows + r] = 0;
  }
  size_t off = 0;
  TS_ASSIGN_OR_RETURN(backend::Buffer * mb, find_alloc(row_meta_, &off));
  TS_RETURN_IF_ERROR(dev_.copy_to_device_async(*mb, off, h, 3 * static_cast<size_t>(opt_.max_rows) * 4, stream_));
  cur_anchor_ids_ = a.anchor_ids;
  cur_last_tok_ = a.anchor_ids ? nullptr : a.last_tok;
  cur_forced_ = a.forced;
  cur_forced_ld_ = a.forced_ld;
  cur_target_ = a.target;
  cur_target_ld_ = a.target_ld;
  if (!graphs_) return enqueue_draft(R, a.k, a.forced != nullptr, a.target != nullptr);
  const auto key = std::make_tuple(R, a.k, (a.forced ? 1 : 0) | (a.target ? 2 : 0), static_cast<const void*>(cur_anchor_ids_),
                                   static_cast<const void*>(cur_last_tok_), static_cast<const void*>(cur_forced_),
                                   static_cast<const void*>(cur_target_));
  auto it = graphs_map_.find(key);
  if (it == graphs_map_.end()) {
    TS_RETURN_IF_ERROR(stream_.synchronize());
    TS_RETURN_IF_ERROR(stream_.begin_capture());
    const Status st = enqueue_draft(R, a.k, a.forced != nullptr, a.target != nullptr);
    auto g = stream_.end_capture();
    TS_RETURN_IF_ERROR(st);
    if (!g.is_ok()) return g.status();
    it = graphs_map_.emplace(key, std::move(g).value()).first;
  }
  return it->second->launch(stream_);
}

Status Drafter::read_results(int rows, std::vector<int32_t>* drafts, std::vector<float>* logp) {
  TS_RETURN_IF_ERROR(stream_.synchronize());
  size_t off = 0;
  if (drafts) {
    drafts->resize(static_cast<size_t>(rows) * kMaxDraft);
    TS_ASSIGN_OR_RETURN(backend::Buffer * b, find_alloc(drafts_, &off));
    TS_RETURN_IF_ERROR(dev_.copy_to_host(drafts->data(), *b, off, drafts->size() * 4));
  }
  if (logp) {
    logp->resize(static_cast<size_t>(rows) * kMaxDraft);
    TS_ASSIGN_OR_RETURN(backend::Buffer * b, find_alloc(logp_, &off));
    TS_RETURN_IF_ERROR(dev_.copy_to_host(logp->data(), *b, off, logp->size() * 4));
  }
  return Status::ok();
}

}  // namespace spec
}  // namespace ts
