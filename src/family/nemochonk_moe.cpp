// NemoChonk MoE hybrid family recipe and ForwardModel (NemoChonk-Nano-95B-A7B-Preview).
// Wide Residual (3 streams) + Gated Delta Product (GDP) + NoPE MQA Attention +
// Shortcut Latent MXFP4 MoE + Multi-Token Prediction (depth=3) + Pixtral Vision Encoder.
#include "family/nemochonk_moe.h"
#include "family/powerband_ngram.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__APPLE__) || defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "blocks/decode_copies.h"
#include "blocks/embed.h"
#include "blocks/fp8.h"
#include "blocks/gdn.h"
#include "blocks/linear.h"
#include "blocks/nemochonk_dsa.h"
#include "blocks/nemochonk_ops.h"
#include "blocks/norm.h"
#include "blocks/nvfp4.h"
#include "blocks/nvfp4_format.h"
#include "blocks/pixtral_vision.h"
#include "blocks/qwen4_ops.h"
#include "core/log.h"
#include "engine/reply_format.h"
#include "lm/attention.h"
#include "lm/block_ops.h"
#include "lm/block_sampler.h"
#include "lm/step_blocks.h"
#include "lm/upload.h"

namespace ts {
#if defined(TWOSTROKE_HAVE_METAL) || defined(TWOSTROKE_HAVE_CUDA)
namespace blocks {
Status nemochonk_q8_0_split_linear_f32(backend::Stream& stream, const uint16_t* x, int ldx, const int8_t* w_codes,
                                       const uint16_t* w_scales, float* out, int ldo, int tokens, int out_rows,
                                       int in_dim);
}  // namespace blocks
#endif
namespace family {

namespace {

using weights::StDType;
using weights::StTensor;
using weights::TensorList;
using weights::TensorPart;
using weights::TensorPlan;
using weights::TensorRole;

constexpr const char* kId = "nemochonk_moe";
constexpr size_t kKvAutoLimit = size_t{8} << 30;

inline int up64(int n) { return (n + 63) / 64 * 64; }
inline size_t up256(size_t n) { return (n + 255) / 256 * 256; }

inline float bf16_to_f32(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline uint16_t f32_to_bf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
  const uint32_t r = 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>((u + r) >> 16);
}

inline float fp16_to_f32(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1fu;
  const uint32_t mant = h & 0x03ffu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      uint32_t m = mant;
      int32_t e = -14;
      while ((m & 0x0400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x03ffu;
      bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7f800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

inline void release_mmap_pages(const void* ptr, size_t nbytes) {
#if defined(__APPLE__) || defined(__linux__)
  constexpr size_t kMinBytes = size_t{1} << 20;  // 1 MiB
  if (!ptr || nbytes < kMinBytes) return;
  static const size_t page_size = []() {
    const long ps = ::sysconf(_SC_PAGESIZE);
    return ps > 0 ? static_cast<size_t>(ps) : size_t{4096};
  }();
  const uintptr_t raw_start = reinterpret_cast<uintptr_t>(ptr);
  const uintptr_t raw_end = raw_start + nbytes;
  if (raw_end < raw_start) return;
  const uintptr_t aligned_start = (raw_start + page_size - 1) & ~(page_size - 1);
  const uintptr_t aligned_end = raw_end & ~(page_size - 1);
  if (aligned_end > aligned_start) {
    (void)::madvise(reinterpret_cast<void*>(aligned_start), static_cast<size_t>(aligned_end - aligned_start),
                    MADV_DONTNEED);
  }
#else
  (void)ptr;
  (void)nbytes;
#endif
}

std::optional<int> get_env_optional_nonneg_int(const char* name) {
  const char* env = std::getenv(name);
  if (!env || !*env) return std::nullopt;
  const int v = std::atoi(env);
  return v > 0 ? v : 0;
}

template <typename Fn>
void parallel_for(size_t n, Fn&& fn) {
  if (n == 0) return;
  const unsigned hw = std::thread::hardware_concurrency();
  const unsigned max_t = std::min(16u, hw > 0 ? hw : 4u);
  const size_t n_threads = std::min<size_t>(max_t, n);
  if (n_threads <= 1) {
    for (size_t i = 0; i < n; ++i) fn(i);
    return;
  }
  std::vector<std::thread> pool;
  pool.reserve(n_threads - 1);
  const size_t chunk = (n + n_threads - 1) / n_threads;
  for (size_t t = 1; t < n_threads; ++t) {
    const size_t begin = t * chunk;
    const size_t end = std::min(n, begin + chunk);
    if (begin >= end) break;
    pool.emplace_back([begin, end, &fn]() {
      for (size_t i = begin; i < end; ++i) fn(i);
    });
  }
  const size_t main_end = std::min(n, chunk);
  for (size_t i = 0; i < main_end; ++i) fn(i);
  for (std::thread& th : pool) th.join();
}

// ---- Hybrid Layer Pattern Parsing ----

enum class NemoLayerKind : uint8_t {
  kGdpOnly = 0,   // Group 0: 'M'
  kDenseFfn = 1,  // Group 1: '-'
  kAttnMoe = 2,   // Group 2: '*E'
  kGdpMoe = 3,    // Group 3: 'ME'
  kAttnOnly = 4,  // Optional standalone '*'
};

struct ParsedLayer {
  int layer_idx = 0;  // physical layers.<layer_idx> index from hybrid_layer_pattern
  NemoLayerKind kind = NemoLayerKind::kGdpOnly;
  int sub_index = -1;  // 0..n_gdp-1 for GDP, 0..n_kv-1 for Attention, -1 for Dense FFN
};

struct PatternSummary {
  std::vector<ParsedLayer> layers;
  int n_gdp = 0;
  int n_kv = 0;
  int n_dense = 0;
  int n_moe = 0;
};

Result<PatternSummary> parse_layer_pattern(const std::string& pat) {
  if (pat.empty()) return invalid_argument("nemochonk_moe: empty hybrid_layer_pattern");
  PatternSummary ps;
  for (size_t i = 0; i < pat.size();) {
    const char ch = pat[i];
    if (ch == 'M') {
      ParsedLayer pl;
      pl.layer_idx = static_cast<int>(i);
      pl.sub_index = ps.n_gdp++;
      if (i + 1 < pat.size() && pat[i + 1] == 'E') {
        pl.kind = NemoLayerKind::kGdpMoe;
        ++ps.n_moe;
        i += 2;
      } else {
        pl.kind = NemoLayerKind::kGdpOnly;
        i += 1;
      }
      ps.layers.push_back(pl);
    } else if (ch == '-') {
      ParsedLayer pl;
      pl.layer_idx = static_cast<int>(i);
      pl.kind = NemoLayerKind::kDenseFfn;
      pl.sub_index = -1;
      ++ps.n_dense;
      ps.layers.push_back(pl);
      i += 1;
    } else if (ch == '*') {
      ParsedLayer pl;
      pl.layer_idx = static_cast<int>(i);
      pl.sub_index = ps.n_kv++;
      if (i + 1 < pat.size() && pat[i + 1] == 'E') {
        pl.kind = NemoLayerKind::kAttnMoe;
        ++ps.n_moe;
        i += 2;
      } else {
        pl.kind = NemoLayerKind::kAttnOnly;
        i += 1;
      }
      ps.layers.push_back(pl);
    } else {
      return invalid_argument("nemochonk_moe: invalid hybrid_layer_pattern char '%c' at index %zu", ch, i);
    }
  }
  return ps;
}

// ---- Per-Sequence GDP Fixed State Layout ----

struct GdpStateLayout {
  size_t qkv_conv_off = 0;
  size_t s_state_off = 0;
  size_t qkv_conv_bytes = 0;
  size_t s_state_bytes = 0;
  size_t layer_stride = 0;
};

GdpStateLayout compute_gdp_state_layout(const weights::NemoChonkConfig& n) {
  const size_t conv_hist = static_cast<size_t>(std::max<int64_t>(0, n.gdp_conv_kernel_size - 1));
  const size_t q_dim = static_cast<size_t>(n.gdp_n_qk_heads * n.gdp_qk_head_dim);
  const size_t k_dim = static_cast<size_t>(n.gdp_n_qk_heads * n.gdp_num_householder * n.gdp_qk_head_dim);
  const size_t v_dim = static_cast<size_t>(n.gdp_n_v_heads * n.gdp_num_householder * n.gdp_v_head_dim);

  GdpStateLayout gl;
  gl.qkv_conv_bytes = conv_hist * (q_dim + k_dim + v_dim) * sizeof(uint16_t);
  gl.s_state_bytes = static_cast<size_t>(n.gdp_n_v_heads * n.gdp_v_head_dim * n.gdp_qk_head_dim) * sizeof(float);

  gl.qkv_conv_off = 0;
  gl.s_state_off = up256(gl.qkv_conv_off + gl.qkv_conv_bytes);
  gl.layer_stride = up256(gl.s_state_off + gl.s_state_bytes);
  return gl;
}

// ---- Weight Structs ----

struct WideConnWeights {
  const uint16_t* read_logit = nullptr;   // [num_residuals] BF16
  const uint16_t* write_logit = nullptr;  // [num_residuals] BF16
  const uint16_t* ret_logit = nullptr;    // [num_residuals] BF16
};

struct GdpWeights {
  const uint16_t* attn_norm = nullptr;  // [dim] BF16
  blocks::MatrixDesc qkvg;              // stacked [wq, wk, wv, wo_gate] (+ [w_decay, w_beta] when ab_stacked_in_qkvg)
  blocks::MatrixDesc ab;                // stacked [w_decay, w_beta] when !ab_stacked_in_qkvg
  bool ab_stacked_in_qkvg = false;
  blocks::MatrixDesc wo;                // [dim, gdp_o]
  const uint16_t* qkv_conv1d = nullptr;  // stacked [gdp_q + gdp_k + gdp_v, conv_k] BF16
  const uint16_t* a_log = nullptr;      // [gdp_n_v_heads] BF16
  const uint16_t* dt_bias = nullptr;    // [gdp_n_v_heads] BF16
  const uint16_t* o_norm = nullptr;     // [gdp_o] BF16
};

struct DsaWeights {
  bool present = false;
  const uint16_t* q_input_norm_w = nullptr;  // [dim] BF16
  const uint16_t* q_input_norm_b = nullptr;  // [dim] BF16
  const uint16_t* k_norm_w = nullptr;        // [dsa_head_dim] BF16
  const uint16_t* k_norm_b = nullptr;        // [dsa_head_dim] BF16
  blocks::MatrixDesc wq_b;                   // [dsa_n_heads * dsa_head_dim, dim]
  blocks::MatrixDesc wk;                     // [dsa_head_dim, dim]
  blocks::MatrixDesc weights_proj;           // [dsa_n_heads, dim]
};

struct MqaWeights {
  const uint16_t* attn_norm = nullptr;  // [dim] BF16
  blocks::MatrixDesc qkv;               // stacked [q_dim + 2*kv_dim, dim] BF16
  blocks::MatrixDesc wo;                // [dim, q_dim] BF16
  DsaWeights dsa;
};

struct MoeWeights {
  const uint16_t* ffn_norm = nullptr;                // [dim] BF16
  const uint16_t* shortcut_moe_pre_norm = nullptr;   // [dim] BF16
  const uint16_t* shortcut_moe_read_logit = nullptr; // [num_residuals] BF16 (main layers only)
  blocks::MatrixDesc gate;                           // [num_experts, dim] (or stacked [gate, routed_down])
  bool gate_down_stacked = false;
  const float* router_biases = nullptr;              // [num_experts] F32
  blocks::MatrixDesc routed_down;                    // [exp_lat, dim] (unused when gate_down_stacked)
  const uint16_t* routed_norm = nullptr;             // [exp_lat] BF16 (when expert_latent_rms_norm)
  blocks::MatrixDesc routed_up;                      // [dim, exp_lat] BF16
  blocks::MatrixDesc shared_w1;                      // [shared_h, dim] BF16
  blocks::MatrixDesc shared_w2;                      // [dim, shared_h] BF16
  const uint8_t* shared_w2_col = nullptr;            // optional FP8 column-major [shared_h, dim] side-car
  const uint8_t* w1_u8 = nullptr;                    // [num_experts, exp_h, exp_lat / 2] U8
  const uint8_t* w1_scale_u8 = nullptr;              // [num_experts, exp_h, exp_lat / 32] U8
  const uint8_t* w2_u8 = nullptr;                    // [num_experts, exp_lat, exp_h / 2] U8
  const uint8_t* w2_scale_u8 = nullptr;              // [num_experts, exp_lat, exp_h / 32] U8
  bool host_offloaded = false;                       // true when expert weights reside in pinned host RAM
  int host_layer_id = -1;                            // 0..host_moe_layers-1 for LRU cache key
  bool w2_colmajor = false;                          // true when w2_u8/w2_scale_u8 are repacked col-major on GPU
};

struct NemoLayer {
  NemoLayerKind kind = NemoLayerKind::kGdpOnly;
  int sub_index = -1;

  WideConnWeights attn_conn;
  WideConnWeights ffn_conn;

  GdpWeights gdp;
  MqaWeights mqa;
  MoeWeights moe;

  // Group 1 ('-'): standalone dense clamped squared-ReLU FFN
  const uint16_t* dense_ffn_norm = nullptr;  // [dim] BF16
  blocks::MatrixDesc dense_w1;               // [ffn_dim, dim] BF16
  blocks::MatrixDesc dense_w2;               // [dim, ffn_dim] BF16
  const uint8_t* dense_w2_col = nullptr;     // optional FP8 column-major [ffn_dim, dim] side-car
};

struct NemoMtpWeights {
  bool present = false;
  int kv_layer_idx = -1;
  const uint16_t* norm_e = nullptr;  // [dim] BF16
  const uint16_t* norm_h = nullptr;  // [dim] BF16
  blocks::MatrixDesc linear;         // [dim, 2 * dim] BF16
  const uint16_t* norm = nullptr;    // [dim] BF16
  MqaWeights mqa;
  bool is_moe = true;
  MoeWeights moe;
};

struct NemoChonkModelData {
  int width = 0;
  int ffn_dim = 0;
  int num_residuals = 3;
  float max_forget = 0.1f;
  double rms_eps = 1e-5;
  int embed_rows = 0;
  int sample_rows = 0;
  int head_rows = 0;

  // MoE
  int num_experts = 512;
  int top_k = 10;
  float routed_scale = 3.16f;
  int expert_hidden = 4096;
  int expert_latent = 768;
  bool expert_latent_rms_norm = true;
  int num_shared_experts = 1;
  int shared_h = 4096;
  float sq_relu_clamp = 16.0f;
  bool has_colmajor_w2 = false;
  int host_moe_layers = 0;
  int host_moe_cache_mb = 0;

  // GDP
  int gdp_n_v_heads = 24;
  int gdp_qk_head_dim = 128;
  int gdp_v_head_dim = 64;
  int gdp_conv_kernel = 4;
  int gdp_num_householder = 3;
  int gdp_q_dim = 3072;
  int gdp_k_dim = 9216;
  int gdp_v_dim = 4608;
  int gdp_o_dim = 1536;
  int gdp_beta_dim = 72;
  int n_gdp_layers = 0;
  GdpStateLayout gdp_state;

  // MTP
  int mtp_depth = 3;

  // DSA (>2K sparse attention indexing)
  int dsa_topk = 2048;
  int dsa_n_heads = 4;
  int dsa_head_dim = 128;
  float dsa_norm_eps = 1e-6f;
  int total_kv_layers = 0;
  bool has_dsa = false;
  size_t gpu_weight_bytes = 0;

  // Vision
  int image_token_id = 10;

  lm::AttentionSpec attention;
  blocks::StateLayout state;

  // Uploaded via lm::upload_plan (or converted if F32), or kept in host RAM on tight-VRAM Apple Metal
  const uint16_t* embedding = nullptr;
  bool embedding_q8_0 = false;
  bool host_embedding = false;
  std::vector<uint8_t> host_embedding_data;
  const uint16_t* final_norm = nullptr;
  blocks::MatrixDesc head;
  bool head_q8_0 = false;
  const uint8_t* head_q8_0_data = nullptr;
#if defined(TWOSTROKE_HAVE_METAL) || defined(TWOSTROKE_HAVE_CUDA)
  backend::Buffer head_q8_0_split_buf;
  const int8_t* head_q8_0_codes = nullptr;
  const uint16_t* head_q8_0_scales = nullptr;
#endif

  // Uploaded via NemoChonkImageBuilder
  const uint16_t* final_read_logit = nullptr;
  std::vector<NemoLayer> layers;
  NemoMtpWeights mtp;
};

// ---- Device Image Builder ----

enum class EntryOp : uint8_t {
  kRaw = 0,
  kF32ToBF16,
  kBF16ToF32,
  kTransposeFp8,
  kPackNvfp4Codes,
  kPackNvfp4Scales,
};

struct UploadEntry {
  const StTensor* src = nullptr;
  size_t offset = 0;
  size_t nbytes = 0;
  EntryOp op = EntryOp::kRaw;
  bool split_ok = true;
};

struct UploadedImage {
  struct Chunk {
    size_t start = 0;
    size_t end = 0;
    backend::Buffer buf;
  };
  std::vector<Chunk> chunks;
  const uint8_t* resolve(uintptr_t off) const {
    for (const Chunk& c : chunks) {
      if (off >= c.start && off < c.end) return c.buf.as<uint8_t>() + (off - c.start);
    }
    return nullptr;
  }
};

class NemoChonkImageBuilder {
 public:
  explicit NemoChonkImageBuilder(const TensorList& tl) : tl_(tl) {}

  Result<const uint16_t*> add_bf16_vec(const std::string& name) {
    const StTensor* t = tl_.find(name);
    if (!t || !t->data) return not_found("nemochonk: missing tensor '%s'", name.c_str());
    if (t->dtype != StDType::kBF16 && t->dtype != StDType::kF32)
      return unimplemented("nemochonk: unsupported dtype for '%s'", name.c_str());
    UploadEntry e;
    e.src = t;
    e.op = (t->dtype == StDType::kF32) ? EntryOp::kF32ToBF16 : EntryOp::kRaw;
    e.nbytes = (e.op == EntryOp::kF32ToBF16) ? (t->nbytes / 2) : t->nbytes;
    e.offset = up256(total_bytes_);
    total_bytes_ = e.offset + e.nbytes;
    entries_.push_back(e);
    return reinterpret_cast<const uint16_t*>(e.offset);
  }

  Result<const uint16_t*> add_stacked_bf16_vecs(const std::vector<std::string>& names) {
    if (names.empty()) return invalid_argument("nemochonk: add_stacked_bf16_vecs with empty names");
    const size_t base_off = up256(total_bytes_);
    size_t cur_off = base_off;
    for (size_t i = 0; i < names.size(); ++i) {
      const StTensor* t = tl_.find(names[i]);
      if (!t || !t->data) return not_found("nemochonk: missing tensor '%s'", names[i].c_str());
      if (t->dtype != StDType::kBF16 && t->dtype != StDType::kF32)
        return unimplemented("nemochonk: unsupported dtype for '%s'", names[i].c_str());
      UploadEntry e;
      e.src = t;
      e.op = (t->dtype == StDType::kF32) ? EntryOp::kF32ToBF16 : EntryOp::kRaw;
      e.nbytes = (e.op == EntryOp::kF32ToBF16) ? (t->nbytes / 2) : t->nbytes;
      e.offset = cur_off;
      e.split_ok = (i == 0);
      cur_off += e.nbytes;
      entries_.push_back(e);
    }
    total_bytes_ = cur_off;
    return reinterpret_cast<const uint16_t*>(base_off);
  }

  Result<const float*> add_f32_vec(const std::string& name) {
    const StTensor* t = tl_.find(name);
    if (!t || !t->data) return not_found("nemochonk: missing tensor '%s'", name.c_str());
    if (t->dtype != StDType::kF32 && t->dtype != StDType::kBF16)
      return unimplemented("nemochonk: unsupported dtype for '%s'", name.c_str());
    UploadEntry e;
    e.src = t;
    e.op = (t->dtype == StDType::kBF16) ? EntryOp::kBF16ToF32 : EntryOp::kRaw;
    e.nbytes = (e.op == EntryOp::kBF16ToF32) ? (t->nbytes * 2) : t->nbytes;
    e.offset = up256(total_bytes_);
    total_bytes_ = e.offset + e.nbytes;
    entries_.push_back(e);
    return reinterpret_cast<const float*>(e.offset);
  }

  Result<blocks::MatrixDesc> add_linear(const std::string& base, int n, int k) {
    const StTensor* w = tl_.find(base + ".weight");
    if (!w || !w->data) return not_found("nemochonk: missing weight '%s.weight'", base.c_str());
    if (w->dtype == StDType::kU8) {
      TS_RETURN_IF_ERROR(blocks::nvfp4::check_shape(n, k, base.c_str()));
      if (w->shape.size() != 2 || w->shape[0] != n || w->shape[1] != k / 2)
        return invalid_argument("nemochonk: '%s.weight' NVFP4 shape mismatch (expected [%d, %d])", base.c_str(), n,
                                k / 2);
      const StTensor* sc = tl_.find(base + ".weight_scale");
      const StTensor* gs = tl_.find(base + ".weight_scale_2");
      if (!sc || !sc->data || !gs || !gs->data)
        return not_found("nemochonk: missing NVFP4 scale tensors '%s.{weight_scale,weight_scale_2}'", base.c_str());
      if (sc->dtype != StDType::kF8E4M3 || sc->shape.size() != 2 || sc->shape[0] != n || sc->shape[1] != k / 16)
        return invalid_argument("nemochonk: '%s.weight_scale' NVFP4 shape/dtype mismatch", base.c_str());
      if (gs->dtype != StDType::kF32 || gs->nbytes != sizeof(float))
        return invalid_argument("nemochonk: '%s.weight_scale_2' must be scalar F32", base.c_str());
      float gsf = 1.0f;
      std::memcpy(&gsf, gs->data, sizeof(float));
      TS_RETURN_IF_ERROR(blocks::nvfp4::check_s(gsf, base.c_str()));
      TS_RETURN_IF_ERROR(blocks::nvfp4::check_scales(sc->data, static_cast<size_t>(sc->nbytes), base.c_str()));

      UploadEntry ew;
      ew.src = w;
      ew.op = EntryOp::kPackNvfp4Codes;
      ew.nbytes = blocks::nvfp4::code_bytes(n, k);
      ew.offset = up256(total_bytes_);
      total_bytes_ = ew.offset + ew.nbytes;
      entries_.push_back(ew);

      UploadEntry es;
      es.src = sc;
      es.op = EntryOp::kPackNvfp4Scales;
      es.nbytes = blocks::nvfp4::scale_bytes(n, k);
      es.offset = up256(total_bytes_);
      total_bytes_ = es.offset + es.nbytes;
      entries_.push_back(es);

      blocks::MatrixDesc d;
      d.format = blocks::MatrixFormat::kNVFP4;
      d.n = n;
      d.k = k;
      d.data = reinterpret_cast<const void*>(ew.offset);
      d.scales = reinterpret_cast<const void*>(es.offset);
      d.num_segments = 1;
      d.segments[0] = blocks::ScaleSegment{0, n, 1, gsf};
      return d;
    }
    if (w->shape.size() != 2 || w->shape[0] != n || w->shape[1] != k)
      return invalid_argument("nemochonk: '%s.weight' shape mismatch (expected [%d, %d])", base.c_str(), n, k);
    if (w->dtype == StDType::kF8E4M3) {
      const StTensor* sc = tl_.find(base + ".weight_scale");
      if (!sc || !sc->data) return not_found("nemochonk: missing FP8 scale '%s.weight_scale'", base.c_str());
      UploadEntry ew;
      ew.src = w;
      ew.op = EntryOp::kRaw;
      ew.nbytes = static_cast<size_t>(n) * static_cast<size_t>(k);
      ew.offset = up256(total_bytes_);
      total_bytes_ = ew.offset + ew.nbytes;
      entries_.push_back(ew);

      blocks::MatrixDesc d;
      d.format = blocks::MatrixFormat::kFP8;
      d.n = n;
      d.k = k;
      d.data = reinterpret_cast<const void*>(ew.offset);
      if (sc->shape.empty()) {
        float s = 1.0f;
        if (sc->dtype == StDType::kF32) std::memcpy(&s, sc->data, sizeof(float));
        else if (sc->dtype == StDType::kBF16) {
          uint16_t b = 0;
          std::memcpy(&b, sc->data, sizeof(uint16_t));
          s = bf16_to_f32(b);
        }
        d.num_segments = 1;
        d.segments[0] = blocks::ScaleSegment{0, n, 1, s};
      } else {
        UploadEntry es;
        es.src = sc;
        es.op = (sc->dtype == StDType::kBF16) ? EntryOp::kBF16ToF32 : EntryOp::kRaw;
        es.nbytes = static_cast<size_t>(n) * sizeof(float);
        es.offset = up256(total_bytes_);
        total_bytes_ = es.offset + es.nbytes;
        entries_.push_back(es);
        d.scales = reinterpret_cast<const void*>(es.offset);
      }
      return d;
    }
    if (w->dtype != StDType::kBF16 && w->dtype != StDType::kF32)
      return unimplemented("nemochonk: unsupported dtype for '%s.weight'", base.c_str());

    UploadEntry e;
    e.src = w;
    e.op = (w->dtype == StDType::kF32) ? EntryOp::kF32ToBF16 : EntryOp::kRaw;
    e.nbytes = static_cast<size_t>(n) * static_cast<size_t>(k) * sizeof(uint16_t);
    e.offset = up256(total_bytes_);
    total_bytes_ = e.offset + e.nbytes;
    entries_.push_back(e);

    blocks::MatrixDesc d;
    d.format = blocks::MatrixFormat::kBF16;
    d.n = n;
    d.k = k;
    d.data = reinterpret_cast<const void*>(e.offset);
    return d;
  }

  Result<blocks::MatrixDesc> add_stacked_linears(const std::vector<std::pair<std::string, int>>& parts, int k) {
    if (parts.empty()) return invalid_argument("nemochonk: empty stacked linear");
    const StTensor* first_w = tl_.find(parts[0].first + ".weight");
    if (!first_w || !first_w->data) return not_found("nemochonk: missing weight '%s.weight'", parts[0].first.c_str());

    if (first_w->dtype == StDType::kU8) {
      std::vector<const StTensor*> ws, scs;
      std::vector<float> gsfs;
      ws.reserve(parts.size());
      scs.reserve(parts.size());
      gsfs.reserve(parts.size());
      int total_n = 0;
      for (const auto& [base, n] : parts) {
        TS_RETURN_IF_ERROR(blocks::nvfp4::check_shape(n, k, base.c_str()));
        const StTensor* w = tl_.find(base + ".weight");
        const StTensor* sc = tl_.find(base + ".weight_scale");
        const StTensor* gs = tl_.find(base + ".weight_scale_2");
        if (!w || !w->data || !sc || !sc->data || !gs || !gs->data)
          return not_found("nemochonk: missing NVFP4 tensors '%s.{weight,weight_scale,weight_scale_2}'", base.c_str());
        if (w->dtype != StDType::kU8 || w->shape.size() != 2 || w->shape[0] != n || w->shape[1] != k / 2)
          return invalid_argument("nemochonk: '%s.weight' NVFP4 shape/dtype mismatch", base.c_str());
        if (sc->dtype != StDType::kF8E4M3 || sc->shape.size() != 2 || sc->shape[0] != n || sc->shape[1] != k / 16)
          return invalid_argument("nemochonk: '%s.weight_scale' NVFP4 shape/dtype mismatch", base.c_str());
        if (gs->dtype != StDType::kF32 || gs->nbytes != sizeof(float))
          return invalid_argument("nemochonk: '%s.weight_scale_2' must be scalar F32", base.c_str());
        float gsf = 1.0f;
        std::memcpy(&gsf, gs->data, sizeof(float));
        TS_RETURN_IF_ERROR(blocks::nvfp4::check_s(gsf, base.c_str()));
        TS_RETURN_IF_ERROR(blocks::nvfp4::check_scales(sc->data, static_cast<size_t>(sc->nbytes), base.c_str()));
        ws.push_back(w);
        scs.push_back(sc);
        gsfs.push_back(gsf);
        total_n += n;
      }

      blocks::MatrixDesc d;
      d.format = blocks::MatrixFormat::kNVFP4;
      d.n = total_n;
      d.k = k;

      // Merge adjacent parts with identical weight_scale_2 into one ScaleSegment
      // (e.g., dup_mqa_kv wq/wk/wk/wv/wv merges 5 parts into 3 segments <= kMaxScaleSegments).
      int row_cursor = 0;
      for (size_t i = 0; i < parts.size(); ++i) {
        const int n = parts[i].second;
        if (d.num_segments > 0 && d.segments[d.num_segments - 1].scale == gsfs[i] &&
            d.segments[d.num_segments - 1].row_end == row_cursor) {
          d.segments[d.num_segments - 1].row_end = row_cursor + n;
        } else {
          if (d.num_segments >= blocks::kMaxScaleSegments)
            return invalid_argument("nemochonk: stacked NVFP4 linear has > %d scale segments",
                                    blocks::kMaxScaleSegments);
          d.segments[d.num_segments++] = blocks::ScaleSegment{row_cursor, row_cursor + n, 1, gsfs[i]};
        }
        row_cursor += n;
      }

      const size_t data_base = up256(total_bytes_);
      total_bytes_ = data_base;
      for (size_t i = 0; i < parts.size(); ++i) {
        UploadEntry ew;
        ew.src = ws[i];
        ew.op = EntryOp::kPackNvfp4Codes;
        ew.nbytes = blocks::nvfp4::code_bytes(parts[i].second, k);
        ew.offset = total_bytes_;
        ew.split_ok = (i == 0);
        total_bytes_ += ew.nbytes;
        entries_.push_back(ew);
      }

      const size_t scale_base = up256(total_bytes_);
      total_bytes_ = scale_base;
      for (size_t i = 0; i < parts.size(); ++i) {
        UploadEntry es;
        es.src = scs[i];
        es.op = EntryOp::kPackNvfp4Scales;
        es.nbytes = blocks::nvfp4::scale_bytes(parts[i].second, k);
        es.offset = total_bytes_;
        es.split_ok = (i == 0);
        total_bytes_ += es.nbytes;
        entries_.push_back(es);
      }

      d.data = reinterpret_cast<const void*>(data_base);
      d.scales = reinterpret_cast<const void*>(scale_base);
      return d;
    }

    if (first_w->dtype == StDType::kF8E4M3) {
      std::vector<const StTensor*> ws, scs;
      ws.reserve(parts.size());
      scs.reserve(parts.size());
      int total_n = 0;
      bool all_row_scales = true;
      for (const auto& [base, n] : parts) {
        const StTensor* w = tl_.find(base + ".weight");
        const StTensor* sc = tl_.find(base + ".weight_scale");
        if (!w || !w->data || !sc || !sc->data)
          return not_found("nemochonk: missing FP8 weight/scale '%s.{weight,weight_scale}'", base.c_str());
        if (w->dtype != StDType::kF8E4M3 || w->shape.size() != 2 || w->shape[0] != n || w->shape[1] != k)
          return invalid_argument("nemochonk: '%s.weight' FP8 shape/dtype mismatch", base.c_str());
        const bool valid_sc_dtype = (sc->dtype == StDType::kF32 || sc->dtype == StDType::kBF16);
        const size_t sc_elem_bytes = (sc->dtype == StDType::kBF16) ? sizeof(uint16_t) : sizeof(float);
        if (!valid_sc_dtype || sc->shape.empty() || sc->nbytes != static_cast<size_t>(n) * sc_elem_bytes)
          all_row_scales = false;
        ws.push_back(w);
        scs.push_back(sc);
        total_n += n;
      }
      if (!all_row_scales)
        return unimplemented("nemochonk: stacked FP8 linear requires per-row weight_scale");

      const size_t data_base = up256(total_bytes_);
      total_bytes_ = data_base;
      for (size_t i = 0; i < parts.size(); ++i) {
        UploadEntry ew;
        ew.src = ws[i];
        ew.op = EntryOp::kRaw;
        ew.nbytes = static_cast<size_t>(parts[i].second) * static_cast<size_t>(k);
        ew.offset = total_bytes_;
        ew.split_ok = (i == 0);
        total_bytes_ += ew.nbytes;
        entries_.push_back(ew);
      }

      const size_t scale_base = up256(total_bytes_);
      total_bytes_ = scale_base;
      for (size_t i = 0; i < parts.size(); ++i) {
        UploadEntry es;
        es.src = scs[i];
        es.op = (scs[i]->dtype == StDType::kBF16) ? EntryOp::kBF16ToF32 : EntryOp::kRaw;
        es.nbytes = static_cast<size_t>(parts[i].second) * sizeof(float);
        es.offset = total_bytes_;
        es.split_ok = (i == 0);
        total_bytes_ += es.nbytes;
        entries_.push_back(es);
      }

      blocks::MatrixDesc d;
      d.format = blocks::MatrixFormat::kFP8;
      d.n = total_n;
      d.k = k;
      d.data = reinterpret_cast<const void*>(data_base);
      d.scales = reinterpret_cast<const void*>(scale_base);
      return d;
    }

    const size_t base_off = up256(total_bytes_);
    total_bytes_ = base_off;
    int total_n = 0;
    size_t part_idx = 0;
    for (const auto& [base, n] : parts) {
      const StTensor* w = tl_.find(base + ".weight");
      if (!w || !w->data) return not_found("nemochonk: missing weight '%s.weight'", base.c_str());
      if (w->shape.size() != 2 || w->shape[0] != n || w->shape[1] != k)
        return invalid_argument("nemochonk: '%s.weight' shape mismatch (expected [%d, %d])", base.c_str(), n, k);
      if (w->dtype != StDType::kBF16 && w->dtype != StDType::kF32)
        return unimplemented("nemochonk: unsupported dtype for '%s.weight'", base.c_str());
      UploadEntry e;
      e.src = w;
      e.op = (w->dtype == StDType::kF32) ? EntryOp::kF32ToBF16 : EntryOp::kRaw;
      e.nbytes = static_cast<size_t>(n) * static_cast<size_t>(k) * sizeof(uint16_t);
      e.offset = total_bytes_;
      e.split_ok = (part_idx == 0);
      total_bytes_ += e.nbytes;
      entries_.push_back(e);
      total_n += n;
      ++part_idx;
    }
    blocks::MatrixDesc d;
    d.format = blocks::MatrixFormat::kBF16;
    d.n = total_n;
    d.k = k;
    d.data = reinterpret_cast<const void*>(base_off);
    return d;
  }

  bool can_stack_linears(const std::vector<std::string>& bases) const {
    if (bases.size() < 2) return false;
    const StTensor* first_w = tl_.find(bases[0] + ".weight");
    if (!first_w || !first_w->data) return false;
    const bool is_nvfp4 = (first_w->dtype == StDType::kU8);
    const bool is_fp8 = (first_w->dtype == StDType::kF8E4M3);
    const bool is_bf16_like = (first_w->dtype == StDType::kBF16 || first_w->dtype == StDType::kF32);
    if (!is_nvfp4 && !is_fp8 && !is_bf16_like) return false;
    int nvfp4_segments = 0;
    float prev_gsf = 0.0f;
    for (const std::string& base : bases) {
      const StTensor* w = tl_.find(base + ".weight");
      if (!w || !w->data) return false;
      if (is_nvfp4) {
        if (w->dtype != StDType::kU8 || w->shape.size() != 2) return false;
        if ((w->shape[0] % 16) != 0 || (w->shape[1] % 32) != 0) return false;
        const StTensor* sc = tl_.find(base + ".weight_scale");
        const StTensor* gs = tl_.find(base + ".weight_scale_2");
        if (!sc || !sc->data || !gs || !gs->data) return false;
        if (sc->dtype != StDType::kF8E4M3 || sc->shape.size() != 2 || sc->shape[0] != w->shape[0] ||
            sc->shape[1] != w->shape[1] / 8) {
          return false;
        }
        if (gs->dtype != StDType::kF32 || gs->nbytes != sizeof(float)) return false;
        float gsf = 0.0f;
        std::memcpy(&gsf, gs->data, sizeof(float));
        if (nvfp4_segments == 0 || gsf != prev_gsf) {
          ++nvfp4_segments;
          prev_gsf = gsf;
        }
        if (nvfp4_segments > blocks::kMaxScaleSegments) return false;
      } else if (is_fp8) {
        if (w->dtype != StDType::kF8E4M3 || w->shape.size() != 2) return false;
        const StTensor* sc = tl_.find(base + ".weight_scale");
        if (!sc || !sc->data || sc->shape.empty()) return false;
        if (sc->dtype != StDType::kF32 && sc->dtype != StDType::kBF16) return false;
        const size_t sc_elem_bytes = (sc->dtype == StDType::kBF16) ? sizeof(uint16_t) : sizeof(float);
        if (sc->nbytes != static_cast<size_t>(w->shape[0]) * sc_elem_bytes) return false;
      } else {
        if (w->dtype != StDType::kBF16 && w->dtype != StDType::kF32) return false;
      }
    }
    return true;
  }

  Result<const uint8_t*> add_colmajor_fp8_sidecar(const std::string& base, const blocks::MatrixDesc& w,
                                                  size_t* added_bytes = nullptr) {
    if (w.format != blocks::MatrixFormat::kFP8 || !w.scales || w.n <= 0 || w.k <= 0 || (w.n % 512) != 0 ||
        (w.k % 128) != 0) {
      return static_cast<const uint8_t*>(nullptr);
    }
    const StTensor* t = tl_.find(base + ".weight");
    if (!t || !t->data || t->dtype != StDType::kF8E4M3 || t->shape.size() != 2 || t->shape[0] != w.n ||
        t->shape[1] != w.k) {
      return static_cast<const uint8_t*>(nullptr);
    }
    UploadEntry e;
    e.src = t;
    e.op = EntryOp::kTransposeFp8;
    e.nbytes = static_cast<size_t>(w.n) * static_cast<size_t>(w.k);
    e.offset = up256(total_bytes_);
    total_bytes_ = e.offset + e.nbytes;
    entries_.push_back(e);
    if (added_bytes) *added_bytes += e.nbytes;
    return reinterpret_cast<const uint8_t*>(e.offset);
  }

  Status add_mxfp4_experts(const std::string& prefix, int num_experts, int n, int k, const std::string& suffix,
                           const uint8_t** out_codes, const uint8_t** out_scales) {
    if (k <= 0 || (k % 32) != 0 || n <= 0 || num_experts <= 0)
      return invalid_argument("nemochonk: invalid MXFP4 expert shape E=%d N=%d K=%d", num_experts, n, k);
    const size_t code_bytes = static_cast<size_t>(n) * static_cast<size_t>(k / 2);
    const size_t scale_bytes = static_cast<size_t>(n) * static_cast<size_t>(k / 32);

    // Fast path: stacked 3D expert tensors from Option 1 .2sw ("<prefix>experts.<suffix>.{weight,weight_scale}").
    const std::string stacked_base = prefix + "experts." + suffix;
    if (const StTensor* sw = tl_.find(stacked_base + ".weight")) {
      const StTensor* ss = tl_.find(stacked_base + ".weight_scale");
      if (!sw->data || !ss || !ss->data)
        return not_found("nemochonk: missing stacked MXFP4 scale '%s.weight_scale'", stacked_base.c_str());
      const size_t total_code_bytes = static_cast<size_t>(num_experts) * code_bytes;
      const size_t total_scale_bytes = static_cast<size_t>(num_experts) * scale_bytes;
      if (sw->dtype != StDType::kU8 || sw->nbytes != total_code_bytes)
        return invalid_argument("nemochonk: bad stacked MXFP4 weight '%s.weight'", stacked_base.c_str());
      if (ss->dtype != StDType::kU8 || ss->nbytes != total_scale_bytes)
        return invalid_argument("nemochonk: bad stacked MXFP4 scale '%s.weight_scale'", stacked_base.c_str());

      const size_t codes_base = up256(total_bytes_);
      total_bytes_ = codes_base + total_code_bytes;
      entries_.push_back(UploadEntry{sw, codes_base, total_code_bytes, EntryOp::kRaw});

      const size_t scales_base = up256(total_bytes_);
      total_bytes_ = scales_base + total_scale_bytes;
      entries_.push_back(UploadEntry{ss, scales_base, total_scale_bytes, EntryOp::kRaw});

      *out_codes = reinterpret_cast<const uint8_t*>(codes_base);
      *out_scales = reinterpret_cast<const uint8_t*>(scales_base);
      return Status::ok();
    }

    // Raw HF folder path: per-expert 2D tensors "<prefix>experts.<e>.<suffix>.{weight,weight_scale}".
    std::vector<const StTensor*> code_tensors(static_cast<size_t>(num_experts), nullptr);
    std::vector<const StTensor*> scale_tensors(static_cast<size_t>(num_experts), nullptr);
    for (int e = 0; e < num_experts; ++e) {
      const std::string base = prefix + "experts." + std::to_string(e) + "." + suffix;
      const StTensor* wt = tl_.find(base + ".weight");
      const StTensor* sc = tl_.find(base + ".weight_scale");
      if (!wt || !wt->data || !sc || !sc->data)
        return not_found("nemochonk: missing MXFP4 expert '%s.{weight,weight_scale}'", base.c_str());
      if (wt->dtype != StDType::kU8 || wt->nbytes != code_bytes)
        return invalid_argument("nemochonk: bad MXFP4 weight '%s.weight' (got %llu bytes, expected %zu)", base.c_str(),
                                static_cast<unsigned long long>(wt->nbytes), code_bytes);
      if (sc->dtype != StDType::kU8 || sc->nbytes != scale_bytes)
        return invalid_argument("nemochonk: bad MXFP4 scale '%s.weight_scale' (got %llu bytes, expected %zu)",
                                base.c_str(), static_cast<unsigned long long>(sc->nbytes), scale_bytes);
      code_tensors[static_cast<size_t>(e)] = wt;
      scale_tensors[static_cast<size_t>(e)] = sc;
    }

    const size_t codes_base = up256(total_bytes_);
    total_bytes_ = codes_base;
    for (int e = 0; e < num_experts; ++e) {
      UploadEntry ue;
      ue.src = code_tensors[static_cast<size_t>(e)];
      ue.offset = total_bytes_;
      ue.nbytes = code_bytes;
      ue.op = EntryOp::kRaw;
      ue.split_ok = (e == 0);
      total_bytes_ += code_bytes;
      entries_.push_back(ue);
    }

    const size_t scales_base = up256(total_bytes_);
    total_bytes_ = scales_base;
    for (int e = 0; e < num_experts; ++e) {
      UploadEntry ue;
      ue.src = scale_tensors[static_cast<size_t>(e)];
      ue.offset = total_bytes_;
      ue.nbytes = scale_bytes;
      ue.op = EntryOp::kRaw;
      ue.split_ok = (e == 0);
      total_bytes_ += scale_bytes;
      entries_.push_back(ue);
    }

    *out_codes = reinterpret_cast<const uint8_t*>(codes_base);
    *out_scales = reinterpret_cast<const uint8_t*>(scales_base);
    return Status::ok();
  }

  Status add_wide_conn(const std::string& pfx, WideConnWeights* out) {
    TS_ASSIGN_OR_RETURN(out->read_logit, add_bf16_vec(pfx + ".reader.read_logit"));
    TS_ASSIGN_OR_RETURN(out->write_logit, add_bf16_vec(pfx + ".writer.write_logit"));
    TS_ASSIGN_OR_RETURN(out->ret_logit, add_bf16_vec(pfx + ".writer.discount.retention_logit"));
    return Status::ok();
  }

  void process_entry(const UploadEntry& e, uint8_t* dst, bool allow_parallel = true) const {
    if (e.op == EntryOp::kF32ToBF16) {
      const size_t cnt = e.nbytes / sizeof(uint16_t);
      uint16_t* dst16 = reinterpret_cast<uint16_t*>(dst);
      for (size_t i = 0; i < cnt; ++i) {
        float f = 0.0f;
        std::memcpy(&f, e.src->data + i * sizeof(float), sizeof(float));
        dst16[i] = f32_to_bf16(f);
      }
      return;
    }

    if (e.op == EntryOp::kBF16ToF32) {
      const size_t cnt = e.nbytes / sizeof(float);
      float* dst32 = reinterpret_cast<float*>(dst);
      for (size_t i = 0; i < cnt; ++i) {
        uint16_t b = 0;
        std::memcpy(&b, e.src->data + i * sizeof(uint16_t), sizeof(uint16_t));
        dst32[i] = bf16_to_f32(b);
      }
      return;
    }

    if (e.op == EntryOp::kTransposeFp8) {
      const size_t n = static_cast<size_t>(e.src->shape[0]);
      const size_t k = static_cast<size_t>(e.src->shape[1]);
      const uint8_t* src = e.src->data;
      constexpr size_t kTile = 32;
      const size_t n_tiles = (n + kTile - 1) / kTile;
      auto transpose_tile_row = [&](size_t nt) {
        const size_t r0 = nt * kTile;
        const size_t r1 = std::min(n, r0 + kTile);
        for (size_t c0 = 0; c0 < k; c0 += kTile) {
          const size_t c1 = std::min(k, c0 + kTile);
          for (size_t r = r0; r < r1; ++r) {
            const uint8_t* srow = src + r * k;
            for (size_t c = c0; c < c1; ++c) {
              dst[c * n + r] = srow[c];
            }
          }
        }
      };
      if (allow_parallel) {
        parallel_for(n_tiles, transpose_tile_row);
      } else {
        for (size_t nt = 0; nt < n_tiles; ++nt) transpose_tile_row(nt);
      }
      return;
    }

    if (e.op == EntryOp::kPackNvfp4Codes) {
      const int rows = static_cast<int>(e.src->shape[0]);
      const int k = static_cast<int>(e.src->shape[1]) * 2;
      blocks::nvfp4::pack_codes(e.src->data, k, 0, rows, dst);
      return;
    }

    if (e.op == EntryOp::kPackNvfp4Scales) {
      const int rows = static_cast<int>(e.src->shape[0]);
      const int k = static_cast<int>(e.src->shape[1]) * 16;
      blocks::nvfp4::pack_scales(e.src->data, k, 0, rows, dst);
      return;
    }

    std::memcpy(dst, e.src->data, e.nbytes);
  }

  Result<UploadedImage> upload(backend::Device& dev, backend::Stream& s) {
    UploadedImage result;
    if (entries_.empty()) return result;

    // Partition entries into chunks <= 2 GiB (respecting split_ok so contiguous multi-entry
    // tensors stay inside one buffer). This satisfies Metal's per-buffer maxBufferLength limit
    // while keeping zero runtime overhead after load-time pointer rebasing.
    constexpr size_t kMaxChunkBytes = size_t{2} << 30;
    struct Range {
      size_t first_idx = 0;
      size_t last_idx = 0;
      size_t start_off = 0;
      size_t end_off = 0;
    };
    std::vector<Range> ranges;
    size_t i = 0;
    while (i < entries_.size()) {
      Range r;
      r.first_idx = i;
      r.start_off = entries_[i].offset;
      r.end_off = entries_[i].offset + entries_[i].nbytes;
      r.last_idx = i + 1;
      ++i;
      while (i < entries_.size()) {
        // Group consecutive non-splittable entries together.
        size_t g_end = i + 1;
        while (g_end < entries_.size() && !entries_[g_end].split_ok) ++g_end;
        const size_t next_end = entries_[g_end - 1].offset + entries_[g_end - 1].nbytes;
        if (next_end - r.start_off > kMaxChunkBytes) break;
        r.end_off = next_end;
        r.last_idx = g_end;
        i = g_end;
      }
      ranges.push_back(r);
    }

    constexpr size_t kPinChunk = size_t{64} << 20;
    TS_ASSIGN_OR_RETURN(backend::Buffer pin, dev.alloc(kPinChunk, backend::MemoryKind::kHostPinned));
    uint8_t* pin_u8 = pin.as<uint8_t>();

    std::vector<const UploadEntry*> pending;
    std::vector<uint8_t> stage;
    for (const Range& r : ranges) {
      TS_ASSIGN_OR_RETURN(backend::Buffer img, dev.alloc(std::max<size_t>(r.end_off - r.start_off, 256)));
      size_t batch_dst = 0;
      size_t batch_len = 0;
      auto flush_batch = [&]() -> Status {
        if (pending.empty()) return Status::ok();
        if (pending.size() == 1) {
          const UploadEntry* e = pending[0];
          process_entry(*e, pin_u8 + (e->offset - r.start_off - batch_dst), true);
        } else {
          parallel_for(pending.size(), [&](size_t idx) {
            const UploadEntry* e = pending[idx];
            process_entry(*e, pin_u8 + (e->offset - r.start_off - batch_dst), false);
          });
        }
        TS_RETURN_IF_ERROR(dev.copy_to_device_async(img, batch_dst, pin_u8, batch_len, s));
        TS_RETURN_IF_ERROR(s.synchronize());
        for (const UploadEntry* e : pending) {
          release_mmap_pages(e->src->data, static_cast<size_t>(e->src->nbytes));
        }
        pending.clear();
        batch_len = 0;
        return Status::ok();
      };

      for (size_t idx = r.first_idx; idx < r.last_idx; ++idx) {
        const UploadEntry& e = entries_[idx];
        const size_t rel_off = e.offset - r.start_off;
        if (e.nbytes <= kPinChunk) {
          if (!pending.empty() && (batch_dst + batch_len != rel_off || batch_len + e.nbytes > kPinChunk)) {
            TS_RETURN_IF_ERROR(flush_batch());
          }
          if (pending.empty()) batch_dst = rel_off;
          pending.push_back(&e);
          batch_len += e.nbytes;
        } else if (e.op == EntryOp::kRaw) {
          TS_RETURN_IF_ERROR(flush_batch());
          for (size_t off = 0; off < e.nbytes; off += kPinChunk) {
            const size_t chunk = std::min(kPinChunk, e.nbytes - off);
            std::memcpy(pin_u8, e.src->data + off, chunk);
            release_mmap_pages(e.src->data + off, chunk);
            TS_RETURN_IF_ERROR(dev.copy_to_device_async(img, rel_off + off, pin_u8, chunk, s));
            TS_RETURN_IF_ERROR(s.synchronize());
          }
          release_mmap_pages(e.src->data, static_cast<size_t>(e.src->nbytes));
        } else {
          TS_RETURN_IF_ERROR(flush_batch());
          stage.resize(e.nbytes);
          process_entry(e, stage.data());
          release_mmap_pages(e.src->data, static_cast<size_t>(e.src->nbytes));
          for (size_t off = 0; off < e.nbytes; off += kPinChunk) {
            const size_t chunk = std::min(kPinChunk, e.nbytes - off);
            std::memcpy(pin_u8, stage.data() + off, chunk);
            TS_RETURN_IF_ERROR(dev.copy_to_device_async(img, rel_off + off, pin_u8, chunk, s));
            TS_RETURN_IF_ERROR(s.synchronize());
          }
        }
      }
      TS_RETURN_IF_ERROR(flush_batch());
      result.chunks.push_back(UploadedImage::Chunk{r.start_off, r.end_off, std::move(img)});
    }
    TS_RETURN_IF_ERROR(s.synchronize());
    return result;
  }

  Result<backend::Buffer> upload_host_pinned(backend::Device& dev) {
    if (entries_.empty()) return backend::Buffer{};
    TS_ASSIGN_OR_RETURN(backend::Buffer img,
                        dev.alloc(std::max<size_t>(total_bytes_, 256), backend::MemoryKind::kHostPinned));
    uint8_t* base = img.as<uint8_t>();
    parallel_for(entries_.size(), [&](size_t idx) {
      const UploadEntry& e = entries_[idx];
      process_entry(e, base + e.offset, false);
      release_mmap_pages(e.src->data, static_cast<size_t>(e.src->nbytes));
    });
    return img;
  }

  size_t total_bytes() const { return total_bytes_; }
  bool empty() const { return entries_.empty(); }

 private:
  const TensorList& tl_;
  std::vector<UploadEntry> entries_;
  size_t total_bytes_ = 256;  // start at 256 so offset 0 never collides with nullptr during rebasing
};

template <typename T>
const T* rebase_ptr(const uint8_t* base, const T* offset_as_ptr) {
  if (!offset_as_ptr) return nullptr;
  return reinterpret_cast<const T*>(base + reinterpret_cast<uintptr_t>(offset_as_ptr));
}

template <typename T>
const T* rebase_ptr(const UploadedImage& img, const T* offset_as_ptr) {
  if (!offset_as_ptr) return nullptr;
  return reinterpret_cast<const T*>(img.resolve(reinterpret_cast<uintptr_t>(offset_as_ptr)));
}

void rebase_matrix(const UploadedImage& img, blocks::MatrixDesc& m) {
  if (m.data) m.data = img.resolve(reinterpret_cast<uintptr_t>(m.data));
  if (m.scales) m.scales = img.resolve(reinterpret_cast<uintptr_t>(m.scales));
}

void rebase_wide_conn(const UploadedImage& img, WideConnWeights& wc) {
  wc.read_logit = rebase_ptr(img, wc.read_logit);
  wc.write_logit = rebase_ptr(img, wc.write_logit);
  wc.ret_logit = rebase_ptr(img, wc.ret_logit);
}

void rebase_gdp(const UploadedImage& img, GdpWeights& g) {
  g.attn_norm = rebase_ptr(img, g.attn_norm);
  rebase_matrix(img, g.qkvg);
  rebase_matrix(img, g.ab);
  rebase_matrix(img, g.wo);
  g.qkv_conv1d = rebase_ptr(img, g.qkv_conv1d);
  g.a_log = rebase_ptr(img, g.a_log);
  g.dt_bias = rebase_ptr(img, g.dt_bias);
  g.o_norm = rebase_ptr(img, g.o_norm);
}

void rebase_mqa(const UploadedImage& img, MqaWeights& a) {
  a.attn_norm = rebase_ptr(img, a.attn_norm);
  rebase_matrix(img, a.qkv);
  rebase_matrix(img, a.wo);
  if (a.dsa.present) {
    a.dsa.q_input_norm_w = rebase_ptr(img, a.dsa.q_input_norm_w);
    a.dsa.q_input_norm_b = rebase_ptr(img, a.dsa.q_input_norm_b);
    a.dsa.k_norm_w = rebase_ptr(img, a.dsa.k_norm_w);
    a.dsa.k_norm_b = rebase_ptr(img, a.dsa.k_norm_b);
    rebase_matrix(img, a.dsa.wq_b);
    rebase_matrix(img, a.dsa.wk);
    rebase_matrix(img, a.dsa.weights_proj);
  }
}

void rebase_moe(const UploadedImage& extra_img, const uint8_t* host_base, MoeWeights& m) {
  m.ffn_norm = rebase_ptr(extra_img, m.ffn_norm);
  m.shortcut_moe_pre_norm = rebase_ptr(extra_img, m.shortcut_moe_pre_norm);
  m.shortcut_moe_read_logit = rebase_ptr(extra_img, m.shortcut_moe_read_logit);
  rebase_matrix(extra_img, m.gate);
  m.router_biases = rebase_ptr(extra_img, m.router_biases);
  rebase_matrix(extra_img, m.routed_down);
  m.routed_norm = rebase_ptr(extra_img, m.routed_norm);
  rebase_matrix(extra_img, m.routed_up);
  rebase_matrix(extra_img, m.shared_w1);
  rebase_matrix(extra_img, m.shared_w2);
  m.shared_w2_col = rebase_ptr(extra_img, m.shared_w2_col);
  if (m.host_offloaded) {
    m.w1_u8 = rebase_ptr(host_base, m.w1_u8);
    m.w1_scale_u8 = rebase_ptr(host_base, m.w1_scale_u8);
    m.w2_u8 = rebase_ptr(host_base, m.w2_u8);
    m.w2_scale_u8 = rebase_ptr(host_base, m.w2_scale_u8);
  } else {
    m.w1_u8 = rebase_ptr(extra_img, m.w1_u8);
    m.w1_scale_u8 = rebase_ptr(extra_img, m.w1_scale_u8);
    m.w2_u8 = rebase_ptr(extra_img, m.w2_u8);
    m.w2_scale_u8 = rebase_ptr(extra_img, m.w2_scale_u8);
  }
}

// ---- NemoChonkMoeForward (ForwardModel) ----

class NemoChonkMoeForward final : public lm::ForwardModel {
 public:
  NemoChonkMoeForward(NemoChonkModelData model, backend::Buffer plan_image, UploadedImage extra_image,
                      backend::Buffer host_moe_image, std::unique_ptr<lm::Attention> attention,
                      std::unique_ptr<blocks::PixtralVisionEncoder> vision = nullptr,
                      PowerbandNgram powerband_ngram = PowerbandNgram{})
      : m_(std::move(model)),
        plan_image_(std::move(plan_image)),
        extra_image_(std::move(extra_image)),
        host_moe_image_(std::move(host_moe_image)),
        attention_(std::move(attention)),
        vision_(std::move(vision)),
        powerband_ngram_(std::move(powerband_ngram)) {
    ld_ = up64(m_.width);
    ld_qkv_ = up64(m_.attention.qkv_width());
    ld_att_ = up64(std::max(m_.attention.out_width(), m_.gdp_o_dim));
    const int gdp_qkvg_dim = m_.gdp_q_dim + m_.gdp_k_dim + m_.gdp_v_dim + m_.gdp_o_dim;
    const int gdp_ab_dim = m_.gdp_n_v_heads + m_.gdp_beta_dim;
    bool any_gdp_ab_in_qkvg = false;
    bool any_gate_down_stacked = (m_.mtp.present && m_.mtp.is_moe && m_.mtp.moe.gate_down_stacked);
    for (const NemoLayer& ly : m_.layers) {
      if ((ly.kind == NemoLayerKind::kGdpOnly || ly.kind == NemoLayerKind::kGdpMoe) && ly.gdp.ab_stacked_in_qkvg) {
        any_gdp_ab_in_qkvg = true;
      }
      if ((ly.kind == NemoLayerKind::kAttnMoe || ly.kind == NemoLayerKind::kGdpMoe) && ly.moe.gate_down_stacked) {
        any_gate_down_stacked = true;
      }
    }
    ld_gdp_qkvg_ = up64(any_gdp_ab_in_qkvg ? (gdp_qkvg_dim + gdp_ab_dim) : gdp_qkvg_dim);
    ld_gdp_ab_ = up64(gdp_ab_dim);
    ld_ffn_ = up64(std::max(m_.ffn_dim, m_.shared_h));
    ld_router_ = up64(any_gate_down_stacked ? (m_.num_experts + m_.expert_latent) : m_.num_experts);
    ld_lat_ = up64(m_.expert_latent);
    ld_logits_ = up64(m_.head_rows);
    ld_dsa_q_ = up64(m_.dsa_n_heads * m_.dsa_head_dim);
    ld_dsa_k_ = up64(m_.dsa_head_dim);
    ld_dsa_w_ = up64(m_.dsa_n_heads);

    {
      int dv = 32768;
      if (const char* env = std::getenv("TS_NEMOCHONK_MTP_DRAFT_VOCAB"); env && *env) {
        char* end = nullptr;
        const long parsed = std::strtol(env, &end, 10);
        if (end != env && *end == '\0' && parsed >= 0) {
          dv = static_cast<int>(std::min<long>(parsed, m_.sample_rows));
        }
      }
      if (dv <= 0 || m_.sample_rows < 1024) {
        draft_vocab_ = 0;
      } else {
        dv = std::max(1024, std::min(dv, m_.sample_rows));
        dv = (dv / 64) * 64;
        draft_vocab_ = (dv < m_.sample_rows) ? dv : 0;
      }
    }
  }

  ~NemoChonkMoeForward() override {
    if (host_moe_cache_enabled_ && (cache_hits_ + cache_misses_) > 0) {
      const uint64_t total = cache_hits_ + cache_misses_;
      const double hit_pct = 100.0 * static_cast<double>(cache_hits_) / static_cast<double>(total);
      const double dma_gib = static_cast<double>(cache_misses_) * static_cast<double>(expert_total_bytes_) /
                             (1024.0 * 1024.0 * 1024.0);
      TS_LOG_INFO(
          "nemochonk host-moe cache summary: hits=%llu misses=%llu (%.2f%% hit rate, %.2f GiB PCIe DMA, %d slots)",
          static_cast<unsigned long long>(cache_hits_), static_cast<unsigned long long>(cache_misses_), hit_pct,
          dma_gib, host_moe_slots_);
    } else if (m_.host_moe_layers > 0 && !host_moe_cache_enabled_ && uncached_transfers_ > 0) {
      const double dma_gib = static_cast<double>(uncached_transfers_) * static_cast<double>(expert_total_bytes_) /
                             (1024.0 * 1024.0 * 1024.0);
      TS_LOG_INFO("nemochonk host-moe uncached summary: %llu expert transfers (%.2f GiB PCIe DMA, %d staging slots)",
                  static_cast<unsigned long long>(uncached_transfers_), dma_gib, host_moe_slots_);
    }
  }

  lm::ModelShape shape() const override { return {m_.embed_rows, m_.sample_rows, ld_logits_}; }
  blocks::StateLayout state() const override { return m_.state; }
  bool supports_graphs() const override {
    const char* po = std::getenv("TWOSTROKE_POWERBAND_PREFILL_ONLY");
    const bool prefill_only = (po && po[0] == '1');
    return m_.host_moe_layers == 0 && !m_.host_embedding && (!powerband_ngram_.active() || prefill_only);
  }
  bool has_mtp() const override { return m_.mtp.present; }
  int max_draft() const override { return m_.mtp.present ? m_.mtp_depth : 0; }
  int draft_vocab() const override { return draft_vocab_; }
  int mtp_pos_offset() const override { return 1; }
  bool sync_mtp_on_decode() const override { return true; }

  bool supports_images() const override { return vision_ != nullptr; }
  int image_token_id() const override { return m_.image_token_id; }
  int embed_width() const override { return m_.width; }

  Status encode_images(const std::vector<vision::Image>& images, std::vector<uint16_t>* rows,
                       std::vector<std::pair<int, int>>* grids) override {
    if (!vision_) return unimplemented("nemochonk: vision encoder not loaded");
    if (!dev_) return internal_error("nemochonk: device not initialized before encode_images");
    TS_ASSIGN_OR_RETURN(std::unique_ptr<backend::Stream> vstream, dev_->create_stream());
    rows->clear();
    grids->clear();
    std::vector<uint16_t> one;
    for (const vision::Image& img : images) {
      int h_tok = 0, w_tok = 0;
      TS_RETURN_IF_ERROR(vision_->encode(*vstream, img, &one, &h_tok, &w_tok));
      rows->insert(rows->end(), one.begin(), one.end());
      grids->push_back({h_tok, w_tok});
    }
    return Status::ok();
  }

  bool uses_gdn_replay() const override { return m_.n_gdp_layers > 0; }

  Status commit_fixed_states(backend::Stream& s, void* fixed_data, size_t fixed_stride, const void* save_steps,
                             size_t save_step_stride, int save_max_steps, const int* seqs, const int* m_steps,
                             int batch) override {
    if (!fixed_data || !save_steps || fixed_stride == 0 || m_.n_gdp_layers <= 0) return Status::ok();
    for (int i = 0; i < batch; ++i) {
      if (seqs[i] < 0 || m_steps[i] < 1) continue;
      // When m_steps[i] - 1 >= save_max_steps, all drafted tokens were accepted and fixed_data[seq] already holds
      // the final post-verify state.
      if (m_steps[i] - 1 >= save_max_steps) continue;
      TS_RETURN_IF_ERROR(blocks::nemochonk_restore_gdp_state(s, fixed_data, fixed_stride, save_steps, save_step_stride,
                                                             0, fixed_stride, save_max_steps, seqs[i], i, m_steps[i]));
    }
    return Status::ok();
  }

  Status commit_verify_hidden(backend::Stream& s, int seq, int tok_idx) override {
    if (!m_.mtp.present || !last_hidden_.valid() || !x_.valid() || !dev_) return Status::ok();
    if (seq < 0 || seq >= limits_.max_seqs || tok_idx < 0 || tok_idx >= limits_.max_tokens)
      return invalid_argument("nemochonk commit_verify_hidden: seq %d tok_idx %d out of range", seq, tok_idx);
    const size_t row_bytes = static_cast<size_t>(ld_) * sizeof(uint16_t);
    return dev_->copy_device_async(last_hidden_, static_cast<size_t>(seq) * row_bytes, x_,
                                   static_cast<size_t>(tok_idx) * row_bytes, row_bytes, s);
  }

  Status argmax_logits(backend::Stream& s, const float* logits, int rows, int ld, int32_t* out_ids) override {
    return blocks::argmax_f32_rows(s, logits, rows, ld, m_.sample_rows, out_ids);
  }

  Status transpose_ids(backend::Stream& s, const int32_t* src, int32_t* dst, int rows, int cols) override {
    return blocks::transpose_i32(s, src, dst, rows, cols);
  }

  Status allocate(backend::Device& dev, backend::Stream& s, const lm::Limits& l) override {
    dev_ = &dev;
    limits_ = l;
    const size_t T = static_cast<size_t>(l.max_tokens);
    const size_t R = static_cast<size_t>(l.max_rows);
    const size_t S = static_cast<size_t>(l.max_seqs);

    TS_ASSIGN_OR_RETURN(x_, dev.alloc(T * ld_ * 2));
    TS_ASSIGN_OR_RETURN(R_, dev.alloc(T * static_cast<size_t>(m_.num_residuals) * static_cast<size_t>(m_.width) * 2));
    TS_ASSIGN_OR_RETURN(h_, dev.alloc(T * ld_ * 2));
    TS_ASSIGN_OR_RETURN(h_sc_, dev.alloc(T * ld_ * 2));
    TS_ASSIGN_OR_RETURN(u_mixer_, dev.alloc(T * ld_ * 2));
    TS_ASSIGN_OR_RETURN(u_routed_, dev.alloc(T * ld_ * 2));
    TS_ASSIGN_OR_RETURN(u_shared_, dev.alloc(T * ld_ * 2));
    TS_ASSIGN_OR_RETURN(qkv_, dev.alloc(T * ld_qkv_ * 2));
    TS_ASSIGN_OR_RETURN(att_, dev.alloc(T * ld_att_ * 2));
    TS_ASSIGN_OR_RETURN(gdp_ab_, dev.alloc(T * ld_gdp_ab_ * 2));
    TS_ASSIGN_OR_RETURN(router_logits_, dev.alloc(T * ld_router_ * 2));
    TS_ASSIGN_OR_RETURN(topk_ids_, dev.alloc(T * static_cast<size_t>(m_.top_k) * sizeof(int32_t)));
    TS_ASSIGN_OR_RETURN(topk_weights_, dev.alloc(T * static_cast<size_t>(m_.top_k) * sizeof(float)));
    TS_ASSIGN_OR_RETURN(moe_lat_in_, dev.alloc(T * ld_lat_ * 2));
    TS_ASSIGN_OR_RETURN(moe_lat_out_, dev.alloc(T * ld_lat_ * 2));

    // Single owning scratch pool for buffers with proven-disjoint lifetimes:
    // moe_mid_, gdp_qkvg_ (+ non-overlapping conv_out tail), ffn_mid_, and (mtp_concat_ + mtp_sync_e_).
    const size_t moe_mid_bytes =
        T * static_cast<size_t>(m_.top_k) * static_cast<size_t>(m_.expert_hidden) * sizeof(uint16_t);
    const size_t gdp_qkvg_bytes = T * static_cast<size_t>(ld_gdp_qkvg_) * sizeof(uint16_t);
    const size_t ffn_mid_bytes = T * static_cast<size_t>(ld_ffn_) * sizeof(uint16_t);
    const size_t mtp_concat_bytes =
        m_.mtp.present ? (T * static_cast<size_t>(2 * m_.width) * sizeof(uint16_t)) : 0u;
    mtp_sync_e_off_ = m_.mtp.present ? up256(mtp_concat_bytes) : 0u;
    const size_t mtp_sync_e_bytes = m_.mtp.present ? (T * static_cast<size_t>(ld_) * sizeof(uint16_t)) : 0u;
    const size_t mtp_total_bytes = m_.mtp.present ? (mtp_sync_e_off_ + mtp_sync_e_bytes) : 0u;
    const size_t shared_scratch_bytes =
        std::max({moe_mid_bytes, gdp_qkvg_bytes, ffn_mid_bytes, mtp_total_bytes, size_t{256}});
    TS_ASSIGN_OR_RETURN(moe_mid_, dev.alloc(shared_scratch_bytes));
    gdp_qkvg_ = moe_mid_.as<uint16_t>();
    ffn_mid_ = moe_mid_.as<uint16_t>();
    TS_ASSIGN_OR_RETURN(head_h_, dev.alloc(R * ld_ * 2));

    if (m_.host_embedding) {
      const size_t stage_elems = std::max(T, R) * static_cast<size_t>(ld_);
      auto stage_buf = dev.alloc(stage_elems * sizeof(uint16_t), backend::MemoryKind::kHostPinned);
      if (stage_buf.is_ok()) {
        host_embed_stage_buf_ = std::move(*stage_buf);
      } else {
        host_embed_stage_.assign(stage_elems, 0);
      }
    }

    if (m_.mtp.present) {
      TS_ASSIGN_OR_RETURN(last_hidden_, dev.alloc(S * ld_ * 2));
      TS_ASSIGN_OR_RETURN(mtp_h_, dev.alloc(R * ld_ * 2));
      TS_ASSIGN_OR_RETURN(mtp_e_, dev.alloc(R * ld_ * 2));
      mtp_concat_ = moe_mid_.as<uint16_t>();
      mtp_sync_e_ = reinterpret_cast<uint16_t*>(moe_mid_.as<uint8_t>() + mtp_sync_e_off_);
    } else {
      mtp_concat_ = nullptr;
      mtp_sync_e_ = nullptr;
    }

    dsa_enabled_ = false;
    const char* env_dsa = std::getenv("TS_NEMOCHONK_DSA");
    const bool allow_dsa = !(env_dsa && env_dsa[0] == '0' && env_dsa[1] == '\0');
    if (allow_dsa && m_.has_dsa && m_.total_kv_layers > 0 && l.max_context > m_.dsa_topk &&
        m_.dsa_head_dim <= 256 && m_.attention.head_dim <= 256 &&
        (m_.state.kv.codec == blocks::kKvFp16 || (m_.attention.head_dim & 31) == 0)) {
      // Size DSA index key cache dynamically from context limit and live free device memory,
      // always reserving headroom for KvPool::init_pool's safety margin + KV cache blocks.
      const size_t per_tok_all_layers_bytes =
          static_cast<size_t>(m_.total_kv_layers) * S * static_cast<size_t>(m_.dsa_head_dim) * sizeof(uint16_t);
      size_t free_b = 0, total_b = 0;
      if (!dev.memory_usage(&free_b, &total_b).is_ok() || total_b == 0) {
        const backend::DeviceInfo di = dev.info();
        total_b = di.total_memory;
        free_b = (di.free_memory > 0) ? di.free_memory
                                      : ((total_b > m_.gpu_weight_bytes) ? (total_b - m_.gpu_weight_bytes) : 0);
      }
      const size_t kv_reserve = std::min(total_b / 5, size_t{2} << 30);
      const size_t avail_for_dsa = (free_b > kv_reserve) ? (free_b - kv_reserve) : 0;
      const size_t dsa_budget_bytes = avail_for_dsa / 4;
      const int max_ctx_by_budget = (per_tok_all_layers_bytes > 0 && dsa_budget_bytes > 0)
                                        ? static_cast<int>(dsa_budget_bytes / per_tok_all_layers_bytes)
                                        : 0;
      dsa_max_ctx_ = std::min(l.max_context, max_ctx_by_budget);
      if (dsa_max_ctx_ > m_.dsa_topk) {
      dsa_layer_k_elems_ = S * static_cast<size_t>(dsa_max_ctx_) * static_cast<size_t>(m_.dsa_head_dim);
      const size_t per_tok_score_bytes = static_cast<size_t>(dsa_max_ctx_) * sizeof(uint32_t);
      const size_t max_chunk_by_mem = (per_tok_score_bytes > 0) ? ((size_t{16} << 20) / per_tok_score_bytes) : 1u;
      dsa_score_chunk_ = std::max(1, std::min(l.max_tokens, static_cast<int>(std::max<size_t>(1u, max_chunk_by_mem))));
      dsa_scores_scratch_elems_ = static_cast<size_t>(dsa_score_chunk_) * static_cast<size_t>(dsa_max_ctx_);

      const size_t k_cache_bytes = static_cast<size_t>(m_.total_kv_layers) * dsa_layer_k_elems_ * sizeof(uint16_t);
      auto r_kc = dev.alloc(k_cache_bytes);
      auto r_qin = dev.alloc(T * static_cast<size_t>(ld_) * sizeof(uint16_t));
      auto r_q = dev.alloc(T * static_cast<size_t>(ld_dsa_q_) * sizeof(uint16_t));
      auto r_kt = dev.alloc(T * static_cast<size_t>(ld_dsa_k_) * sizeof(uint16_t));
      auto r_w = dev.alloc(T * static_cast<size_t>(ld_dsa_w_) * sizeof(uint16_t));
      auto r_sc = dev.alloc(static_cast<size_t>(dsa_score_chunk_) * per_tok_score_bytes);
      auto r_pos = dev.alloc(T * static_cast<size_t>(m_.dsa_topk) * sizeof(int32_t));
      auto r_cnt = dev.alloc(T * sizeof(int32_t));
      if (r_kc.is_ok() && r_qin.is_ok() && r_q.is_ok() && r_kt.is_ok() && r_w.is_ok() && r_sc.is_ok() &&
          r_pos.is_ok() && r_cnt.is_ok()) {
        dsa_k_cache_ = std::move(*r_kc);
        dsa_q_in_ = std::move(*r_qin);
        dsa_q_ = std::move(*r_q);
        dsa_k_tmp_ = std::move(*r_kt);
        dsa_w_ = std::move(*r_w);
        dsa_scores_scratch_ = std::move(*r_sc);
        dsa_topk_pos_ = std::move(*r_pos);
        dsa_topk_cnt_ = std::move(*r_cnt);
#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA)
        auto r_wk_cnt = dev.alloc(256);
        if (r_wk_cnt.is_ok()) {
          const uint32_t zero = 0u;
          if (dev.copy_to_device(*r_wk_cnt, 0, &zero, sizeof(zero)).is_ok()) {
            dsa_wk_done_cnt_ = std::move(*r_wk_cnt);
          }
        }
#endif
        dsa_enabled_ = true;
        TS_LOG_INFO("nemochonk: DSA >%d sparse attention enabled (%d layers, H_idx=%d, d_idx=%d, %.1f MiB index cache)",
                    m_.dsa_topk, m_.total_kv_layers, m_.dsa_n_heads, m_.dsa_head_dim,
                    static_cast<double>(k_cache_bytes) / (1024.0 * 1024.0));
      } else {
        TS_LOG_WARN("nemochonk: DSA index cache allocation failed (%.1f MiB); falling back to dense attention",
                    static_cast<double>(k_cache_bytes) / (1024.0 * 1024.0));
      }
      }
    }

    if (m_.host_moe_layers > 0) {
      w1_exp_bytes_ = static_cast<size_t>(m_.expert_hidden) * static_cast<size_t>(m_.expert_latent / 2);
      w1_sc_exp_bytes_ = static_cast<size_t>(m_.expert_hidden) * static_cast<size_t>(m_.expert_latent / 32);
      w2_exp_bytes_ = static_cast<size_t>(m_.expert_latent) * static_cast<size_t>(m_.expert_hidden / 2);
      w2_sc_exp_bytes_ = static_cast<size_t>(m_.expert_latent) * static_cast<size_t>(m_.expert_hidden / 32);
      expert_total_bytes_ = w1_exp_bytes_ + w1_sc_exp_bytes_ + w2_exp_bytes_ + w2_sc_exp_bytes_;

      host_moe_cache_enabled_ = (m_.host_moe_cache_mb > 0);
      if (host_moe_cache_enabled_) {
        const size_t cache_bytes = static_cast<size_t>(m_.host_moe_cache_mb) << 20;
        host_moe_slots_ = std::max(m_.top_k, static_cast<int>(cache_bytes / expert_total_bytes_));
      } else {
        const int max_needed = std::max(m_.top_k, l.max_tokens * m_.top_k);
        host_moe_slots_ = std::max(m_.top_k, std::min(max_needed, 64));
      }

      size_t off = 0;
      vram_w1_off_ = off;
      off = up256(off + static_cast<size_t>(host_moe_slots_) * w1_exp_bytes_);
      vram_w1_sc_off_ = off;
      off = up256(off + static_cast<size_t>(host_moe_slots_) * w1_sc_exp_bytes_);
      vram_w2_off_ = off;
      off = up256(off + static_cast<size_t>(host_moe_slots_) * w2_exp_bytes_);
      vram_w2_sc_off_ = off;
      off = up256(off + static_cast<size_t>(host_moe_slots_) * w2_sc_exp_bytes_);

      TS_ASSIGN_OR_RETURN(host_moe_vram_, dev.alloc(off));
      const size_t topk_bytes = T * static_cast<size_t>(m_.top_k) * sizeof(int32_t);
      TS_ASSIGN_OR_RETURN(topk_ids_remap_, dev.alloc(topk_bytes));
      TS_ASSIGN_OR_RETURN(host_topk_in_, dev.alloc(topk_bytes, backend::MemoryKind::kHostPinned));
      TS_ASSIGN_OR_RETURN(host_topk_remap_, dev.alloc(topk_bytes, backend::MemoryKind::kHostPinned));

      exp_to_local_.assign(static_cast<size_t>(m_.num_experts), -1);
      chunk_unique_.reserve(static_cast<size_t>(host_moe_slots_));
      if (host_moe_cache_enabled_) {
        lru_key_to_slot_.assign(static_cast<size_t>(m_.host_moe_layers) * static_cast<size_t>(m_.num_experts), -1);
        lru_slots_.assign(static_cast<size_t>(host_moe_slots_), CacheSlot{});
        lru_next_free_ = 0;
        lru_clock_ = 0;
        lru_chunk_gen_ = 0;
      }

      TS_LOG_INFO(
          "nemochonk: host-moe tier active (%d layers, %.2f GiB pinned host RAM, %s, %d VRAM slots = %.1f MiB)",
          m_.host_moe_layers, static_cast<double>(host_moe_image_.size()) / (1024.0 * 1024.0 * 1024.0),
          host_moe_cache_enabled_ ? "VRAM LRU cache" : "uncached PCIe streaming", host_moe_slots_,
          static_cast<double>(off) / (1024.0 * 1024.0));
    }

    TS_RETURN_IF_ERROR(blocks::nemochonk_mxfp4_prealloc(s, l.max_tokens, m_.expert_latent));
#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA) || defined(TWOSTROKE_HAVE_METAL)
    if (m_.has_colmajor_w2) {
      TS_RETURN_IF_ERROR(blocks::fp8_colmajor_sparse_prealloc(
          s, std::min(std::max(limits_.max_rows, limits_.max_tokens), 4), m_.width));
    }
#endif
#if defined(TWOSTROKE_HAVE_HIP)
    if (dev.info().arch.rfind("gfx115", 0) == 0) {
      auto up128 = [](size_t n) -> size_t { return (n + 127u) / 128u * 128u; };
      const size_t gdp_n = static_cast<size_t>(m_.gdp_q_dim + m_.gdp_k_dim + m_.gdp_v_dim + m_.gdp_o_dim +
                                               m_.gdp_n_v_heads + m_.gdp_n_v_heads * m_.gdp_num_householder);
      const size_t max_fp8_nk = std::max({
          up128(gdp_n) * static_cast<size_t>(m_.width),
          up128(static_cast<size_t>(m_.ffn_dim)) * static_cast<size_t>(m_.width),
          up128(static_cast<size_t>(m_.width)) * static_cast<size_t>(m_.ffn_dim),
          up128(static_cast<size_t>(m_.shared_h)) * static_cast<size_t>(m_.width),
          up128(static_cast<size_t>(m_.attention.qkv_width())) * static_cast<size_t>(m_.width),
      });
      auto r_scratch = dev.alloc(max_fp8_nk * sizeof(uint16_t));
      if (r_scratch.is_ok()) {
        fp8_prefill_scratch_ = std::move(*r_scratch);
      }
    }
#endif
    return attention_->allocate(dev, s, m_.attention, m_.state.kv, l).with_context("nemochonk attention");
  }

  Status forward(backend::Stream& s, const lm::ForwardArgs& a) override {
    using kernels::dense::DType;
    const int T = a.step.tokens;
    const float eps = static_cast<float>(m_.rms_eps);

    auto run_lin = [&](const blocks::MatrixDesc& w, const uint16_t* in, int ldin, void* out, DType out_t,
                       int ldout, float sq_relu_clamp = 0.0f,
                       const blocks::MatrixDesc* next_w = nullptr) -> Status {
      if (w.format == blocks::MatrixFormat::kNVFP4 && next_w != nullptr &&
          next_w->format == blocks::MatrixFormat::kNVFP4) {
        blocks::Nvfp4Args v;
        v.w = w;
        v.x = in;
        v.ldx = ldin;
        v.tokens = T;
        v.y = out;
        v.y_type = out_t;
        v.ldy = ldout;
        v.residual = nullptr;
        v.sq_relu_clamp = sq_relu_clamp;
        v.next_w = next_w;
#if defined(TWOSTROKE_HAVE_HIP)
        if (fp8_prefill_scratch_.valid() && fp8_prefill_scratch_.kind() == backend::MemoryKind::kDevice) {
          v.prefill_scratch = fp8_prefill_scratch_.data();
          v.prefill_scratch_bytes = fp8_prefill_scratch_.size();
        }
#endif
        const bool decode = (T <= blocks::nvfp4_auto_gemv_max(blocks::device_arch(s)));
        return decode ? blocks::nvfp4_gemv(s, v) : blocks::nvfp4_gemm(s, v);
      }
      blocks::LinearArgs la;
      la.w = w;
      la.x = in;
      la.ldx = ldin;
      la.tokens = T;
      la.y = out;
      la.y_type = out_t;
      la.ldy = ldout;
      la.residual = nullptr;
      la.sq_relu_clamp = sq_relu_clamp;
#if defined(TWOSTROKE_HAVE_HIP)
      la.fp8_prefill_scratch = fp8_prefill_scratch_.valid() ? &fp8_prefill_scratch_ : nullptr;
#endif
      return blocks::linear(s, la);
    };

    auto run_gdp = [&](const GdpWeights& g, int gdp_sub_idx, uint16_t* out_u) -> Status {
      const size_t base_off = static_cast<size_t>(gdp_sub_idx) * m_.gdp_state.layer_stride;
      uint16_t* q_ptr = gdp_qkvg_;
      uint16_t* k_ptr = q_ptr + m_.gdp_q_dim;
      uint16_t* v_ptr = k_ptr + m_.gdp_k_dim;
      const uint16_t* z_ptr = v_ptr + m_.gdp_v_dim;
      const uint16_t* a_ptr = nullptr;
      const uint16_t* b_ptr = nullptr;
      int ld_ab = 0;
      if (g.ab_stacked_in_qkvg) {
        TS_RETURN_IF_ERROR(run_lin(g.qkvg, h_.as<uint16_t>(), ld_, gdp_qkvg_, DType::kBF16, ld_gdp_qkvg_));
        a_ptr = z_ptr + m_.gdp_o_dim;
        b_ptr = a_ptr + m_.gdp_n_v_heads;
        ld_ab = ld_gdp_qkvg_;
      } else {
        TS_RETURN_IF_ERROR(run_fp8_bf16_paired_or_lin(s, g.qkvg, g.ab, h_.as<uint16_t>(), ld_, T, q_ptr,
                                                      ld_gdp_qkvg_, gdp_ab_.as<uint16_t>(), ld_gdp_ab_));
        a_ptr = gdp_ab_.as<uint16_t>();
        b_ptr = a_ptr + m_.gdp_n_v_heads;
        ld_ab = ld_gdp_ab_;
      }

      const int qkv_conv_dim = m_.gdp_q_dim + m_.gdp_k_dim + m_.gdp_v_dim;
      const size_t conv_off_bytes = up256(static_cast<size_t>(T) * static_cast<size_t>(ld_gdp_qkvg_) * sizeof(uint16_t));
      const size_t conv_need_bytes = static_cast<size_t>(T) * static_cast<size_t>(qkv_conv_dim) * sizeof(uint16_t);
      const bool use_conv_scratch = (!a.step.decode && conv_off_bytes + conv_need_bytes <= moe_mid_.size());
      uint16_t* conv_out =
          use_conv_scratch ? reinterpret_cast<uint16_t*>(moe_mid_.as<uint8_t>() + conv_off_bytes) : q_ptr;
      const int ld_conv = use_conv_scratch ? qkv_conv_dim : ld_gdp_qkvg_;
#if defined(TWOSTROKE_HAVE_CUDA)
      if (T >= 512 && g.wo.format == blocks::MatrixFormat::kNVFP4) {
        blocks::nvfp4_prefetch_detile(s, g.wo, T);
      }
#endif
      TS_RETURN_IF_ERROR(blocks::nemochonk_gdp_conv1d_silu(
          s, q_ptr, ld_gdp_qkvg_, g.qkv_conv1d, a.fixed.data, a.fixed.stride,
          base_off + m_.gdp_state.qkv_conv_off, conv_out, ld_conv, a.step, a.seqs, qkv_conv_dim, m_.gdp_conv_kernel,
          a.save_steps, a.save_step_stride, a.save_max_steps));

      uint16_t* q_rec = conv_out;
      uint16_t* k_rec = q_rec + m_.gdp_q_dim;
      uint16_t* v_rec = k_rec + m_.gdp_k_dim;
      TS_RETURN_IF_ERROR(blocks::nemochonk_gdp_recurrence(
          s, q_rec, ld_conv, k_rec, ld_conv, v_rec, ld_conv, a_ptr, ld_ab, b_ptr, ld_ab, g.a_log,
          g.dt_bias, a.fixed.data, a.fixed.stride, base_off + m_.gdp_state.s_state_off,
          att_.as<uint16_t>(), ld_att_, a.step, a.seqs, m_.gdp_n_v_heads, m_.gdp_qk_head_dim, m_.gdp_v_head_dim,
          m_.gdp_num_householder, a.save_steps, a.save_step_stride, a.save_max_steps));

      TS_RETURN_IF_ERROR(blocks::nemochonk_gdp_mamba2_gate_norm(s, att_.as<uint16_t>(), ld_att_, z_ptr, ld_gdp_qkvg_,
                                                                g.o_norm, att_.as<uint16_t>(), ld_att_, T,
                                                                m_.gdp_n_v_heads, m_.gdp_v_head_dim, eps));
      return run_lin(g.wo, att_.as<uint16_t>(), ld_att_, out_u, DType::kBF16, ld_);
    };

    auto run_mqa = [&](const MqaWeights& mq, int kv_idx, uint16_t* out_u) -> Status {
      const int q_dim = m_.attention.out_width();
      const int kv_dim = m_.attention.kv_heads * m_.attention.head_dim;
      if (dsa_enabled_ && mq.dsa.present) {
        uint16_t* k_cache_layer = dsa_k_cache_.as<uint16_t>() + static_cast<size_t>(kv_idx) * dsa_layer_k_elems_;
        TS_RETURN_IF_ERROR(run_qkv_and_dsa_k(s, mq.qkv, mq.dsa, h_.as<uint16_t>(), ld_, T, qkv_.as<uint16_t>(),
                                             ld_qkv_, k_cache_layer, a.step, a.seqs));

        if (a.step.kv_len > m_.dsa_topk && a.step.kv_len <= dsa_max_ctx_) {
          blocks::KvView kv_view = a.kv;
          kv_view.heads = m_.attention.kv_heads;
          kv_view.head_dim = m_.attention.head_dim;
          const float* ps = attention_->pair_scales(kv_idx);
          TS_RETURN_IF_ERROR(blocks::nemochonk_dsa_store_kv(s, qkv_.as<uint16_t>(), ld_qkv_, q_dim, q_dim + kv_dim,
                                                            kv_view, kv_idx, a.step, a.seqs, ps));
          TS_RETURN_IF_ERROR(blocks::nemochonk_layernorm(s, h_.as<uint16_t>(), ld_, mq.dsa.q_input_norm_w,
                                                         mq.dsa.q_input_norm_b, dsa_q_in_.as<uint16_t>(), ld_, T,
                                                         m_.width, m_.dsa_norm_eps));
          TS_RETURN_IF_ERROR(run_lin(mq.dsa.wq_b, dsa_q_in_.as<uint16_t>(), ld_, dsa_q_.data(), DType::kBF16, ld_dsa_q_));
          TS_RETURN_IF_ERROR(
              run_lin(mq.dsa.weights_proj, h_.as<uint16_t>(), ld_, dsa_w_.data(), DType::kBF16, ld_dsa_w_));

          const int score_stride = std::max(1, std::min(dsa_max_ctx_, a.step.kv_len));
          const int score_chunk =
              std::max(1, std::min(T, static_cast<int>(dsa_scores_scratch_elems_ / static_cast<size_t>(score_stride))));
          for (int t0 = 0; t0 < T; t0 += score_chunk) {
            const int chunk = std::min(score_chunk, T - t0);
            TS_RETURN_IF_ERROR(blocks::nemochonk_dsa_score_topk(
                s, dsa_q_.as<uint16_t>(), ld_dsa_q_, dsa_w_.as<uint16_t>(), ld_dsa_w_, k_cache_layer, dsa_max_ctx_,
                dsa_scores_scratch_.as<uint32_t>(), dsa_topk_pos_.as<int32_t>(), dsa_topk_cnt_.as<int32_t>(), a.step,
                a.seqs, t0, chunk, m_.dsa_n_heads, m_.dsa_head_dim, m_.dsa_topk, score_stride));
          }
#if defined(TWOSTROKE_HAVE_CUDA)
          if (T >= 512 && mq.wo.format == blocks::MatrixFormat::kNVFP4) {
            blocks::nvfp4_prefetch_detile(s, mq.wo, T);
          }
#endif
          TS_RETURN_IF_ERROR(blocks::nemochonk_dsa_sparse_attn(
              s, qkv_.as<uint16_t>(), ld_qkv_, kv_view, kv_idx, dsa_topk_pos_.as<int32_t>(),
              dsa_topk_cnt_.as<int32_t>(), att_.as<uint16_t>(), ld_att_, a.step, a.seqs, m_.attention.heads,
              m_.dsa_topk, m_.attention.score_scale, 0, ps));
          return run_lin(mq.wo, att_.as<uint16_t>(), ld_att_, out_u, DType::kBF16, ld_);
        }
      } else {
        TS_RETURN_IF_ERROR(run_lin(mq.qkv, h_.as<uint16_t>(), ld_, qkv_.data(), DType::kBF16, ld_qkv_));
      }

      lm::AttentionArgs at;
      at.step = a.step;
      at.seqs = a.seqs;
      at.kv = a.kv;
      at.kv_layer = kv_idx;
      at.q_gain = nullptr;
      at.k_gain = nullptr;
      at.qkv = qkv_.as<uint16_t>();
      at.qkv_ld = ld_qkv_;
      at.k_off = q_dim;
      at.v_off = q_dim + kv_dim;
      at.out = att_.as<uint16_t>();
      at.out_ld = ld_att_;
#if defined(TWOSTROKE_HAVE_CUDA)
      if (T >= 512 && mq.wo.format == blocks::MatrixFormat::kNVFP4) {
        blocks::nvfp4_prefetch_detile(s, mq.wo, T);
      }
#endif
      TS_RETURN_IF_ERROR(attention_->run(s, at).with_context("nemochonk attn"));
      return run_lin(mq.wo, att_.as<uint16_t>(), ld_att_, out_u, DType::kBF16, ld_);
    };

    auto copy_expert_to_slot = [&](const MoeWeights& moe, int32_t expert_id, int32_t slot) -> Status {
      const size_t e = static_cast<size_t>(expert_id);
      const size_t sl = static_cast<size_t>(slot);
      TS_RETURN_IF_ERROR(dev_->copy_to_device_async(host_moe_vram_, vram_w1_off_ + sl * w1_exp_bytes_,
                                                    moe.w1_u8 + e * w1_exp_bytes_, w1_exp_bytes_, s));
      TS_RETURN_IF_ERROR(dev_->copy_to_device_async(host_moe_vram_, vram_w1_sc_off_ + sl * w1_sc_exp_bytes_,
                                                    moe.w1_scale_u8 + e * w1_sc_exp_bytes_, w1_sc_exp_bytes_, s));
      TS_RETURN_IF_ERROR(dev_->copy_to_device_async(host_moe_vram_, vram_w2_off_ + sl * w2_exp_bytes_,
                                                    moe.w2_u8 + e * w2_exp_bytes_, w2_exp_bytes_, s));
      TS_RETURN_IF_ERROR(dev_->copy_to_device_async(host_moe_vram_, vram_w2_sc_off_ + sl * w2_sc_exp_bytes_,
                                                    moe.w2_scale_u8 + e * w2_sc_exp_bytes_, w2_sc_exp_bytes_, s));
      return Status::ok();
    };

    auto run_routed_moe = [&](const MoeWeights& moe, const uint16_t* in_h, uint16_t* out_u) -> Status {
      const uint16_t* lat_in = moe_lat_in_.as<uint16_t>();
      int lat_in_ld = ld_lat_;
      if (moe.gate_down_stacked) {
        TS_RETURN_IF_ERROR(run_lin(moe.gate, in_h, ld_, router_logits_.data(), DType::kBF16, ld_router_));
        TS_RETURN_IF_ERROR(blocks::nemochonk_moe_topk(s, router_logits_.as<uint16_t>(), ld_router_, moe.router_biases,
                                                      topk_ids_.as<int32_t>(), topk_weights_.as<float>(), T,
                                                      m_.num_experts, m_.top_k, m_.routed_scale));
        lat_in = router_logits_.as<uint16_t>() + m_.num_experts;
        lat_in_ld = ld_router_;
      } else {
        // routed_down writes moe_lat_in_ and gate writes router_logits_ (disjoint from in_h and each other),
        // so hoisting routed_down ahead of nemochonk_moe_topk enables paired dual-format GEMV.
        TS_RETURN_IF_ERROR(run_fp8_bf16_paired_or_lin(s, moe.routed_down, moe.gate, in_h, ld_, T,
                                                      moe_lat_in_.as<uint16_t>(), ld_lat_,
                                                      router_logits_.as<uint16_t>(), ld_router_));
        TS_RETURN_IF_ERROR(blocks::nemochonk_moe_topk(s, router_logits_.as<uint16_t>(), ld_router_, moe.router_biases,
                                                      topk_ids_.as<int32_t>(), topk_weights_.as<float>(), T,
                                                      m_.num_experts, m_.top_k, m_.routed_scale));
      }

      const uint16_t* routed_norm = m_.expert_latent_rms_norm ? moe.routed_norm : nullptr;
#if defined(TWOSTROKE_HAVE_CUDA)
      if (T >= 512 && moe.routed_up.format == blocks::MatrixFormat::kNVFP4) {
        blocks::nvfp4_prefetch_detile(s, moe.routed_up, T);
      }
#endif
      if (!moe.host_offloaded) {
        TS_RETURN_IF_ERROR(blocks::nemochonk_mxfp4_moe_w1_act(
            s, lat_in, lat_in_ld, moe.w1_u8, moe.w1_scale_u8, topk_ids_.as<int32_t>(), moe_mid_.as<uint16_t>(), T,
            m_.top_k, m_.expert_hidden, m_.expert_latent, m_.sq_relu_clamp));
#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA) || defined(TWOSTROKE_HAVE_METAL)
        if (moe.w2_colmajor) {
          TS_RETURN_IF_ERROR(blocks::nemochonk_mxfp4_moe_w2_reduce_colmajor(
              s, moe_mid_.as<uint16_t>(), moe.w2_u8, moe.w2_scale_u8, topk_ids_.as<int32_t>(),
              topk_weights_.as<float>(), moe_lat_out_.as<uint16_t>(), ld_lat_, T, m_.top_k, m_.expert_latent,
              m_.expert_hidden, routed_norm, eps));
        } else
#endif
        {
          TS_RETURN_IF_ERROR(blocks::nemochonk_mxfp4_moe_w2_reduce(
              s, moe_mid_.as<uint16_t>(), moe.w2_u8, moe.w2_scale_u8, topk_ids_.as<int32_t>(),
              topk_weights_.as<float>(), moe_lat_out_.as<uint16_t>(), ld_lat_, T, m_.top_k, m_.expert_latent,
              m_.expert_hidden, routed_norm, eps));
        }
      } else {
        const int K = m_.top_k;
        const size_t total_idx_bytes = static_cast<size_t>(T) * static_cast<size_t>(K) * sizeof(int32_t);
        TS_RETURN_IF_ERROR(dev_->copy_to_host_async(host_topk_in_.data(), topk_ids_, 0, total_idx_bytes, s));
        TS_RETURN_IF_ERROR(s.synchronize());

        const int32_t* h_in = host_topk_in_.as<int32_t>();
        int32_t* h_remap = host_topk_remap_.as<int32_t>();
        const uint8_t* vram_base = host_moe_vram_.as<uint8_t>();

        for (int t0 = 0; t0 < T;) {
          chunk_unique_.clear();
          int t1 = t0;
          while (t1 < T) {
            int new_cnt = 0;
            for (int k = 0; k < K; ++k) {
              const int32_t e = h_in[static_cast<size_t>(t1) * K + k];
              if (e < 0 || e >= m_.num_experts) {
                return internal_error("nemochonk host-moe: invalid expert id %d", e);
              }
              if (exp_to_local_[static_cast<size_t>(e)] < 0) {
                bool dup = false;
                for (int j = 0; j < k; ++j) {
                  if (h_in[static_cast<size_t>(t1) * K + j] == e) {
                    dup = true;
                    break;
                  }
                }
                if (!dup) ++new_cnt;
              }
            }
            if (t1 > t0 && static_cast<int>(chunk_unique_.size()) + new_cnt > host_moe_slots_) break;
            for (int k = 0; k < K; ++k) {
              const int32_t e = h_in[static_cast<size_t>(t1) * K + k];
              if (exp_to_local_[static_cast<size_t>(e)] < 0) {
                exp_to_local_[static_cast<size_t>(e)] = static_cast<int32_t>(chunk_unique_.size());
                chunk_unique_.push_back(e);
              }
            }
            ++t1;
          }

          const int t_chunk = t1 - t0;
          const int U = static_cast<int>(chunk_unique_.size());

          if (!host_moe_cache_enabled_) {
            // Uncached PCIe streaming: stage U unique active experts into slots 0..U-1.
            for (int u = 0; u < U; ++u) {
              const int32_t e = chunk_unique_[static_cast<size_t>(u)];
              exp_to_local_[static_cast<size_t>(e)] = u;
              TS_RETURN_IF_ERROR(copy_expert_to_slot(moe, e, u));
            }
            uncached_transfers_ += static_cast<uint64_t>(U);
          } else {
            // VRAM LRU hot-expert cache shared across all offloaded layers.
            ++lru_chunk_gen_;
            const int key_base = moe.host_layer_id * m_.num_experts;
            // First pass: pin and refresh all cache hits needed by this chunk.
            for (int u = 0; u < U; ++u) {
              const int32_t e = chunk_unique_[static_cast<size_t>(u)];
              const int32_t slot = lru_key_to_slot_[static_cast<size_t>(key_base + e)];
              if (slot >= 0) {
                lru_slots_[static_cast<size_t>(slot)].pinned_gen = lru_chunk_gen_;
                lru_slots_[static_cast<size_t>(slot)].last_used = ++lru_clock_;
                exp_to_local_[static_cast<size_t>(e)] = slot;
                ++cache_hits_;
              }
            }
            // Second pass: allocate or evict LRU unpinned slots for cache misses and DMA them.
            for (int u = 0; u < U; ++u) {
              const int32_t e = chunk_unique_[static_cast<size_t>(u)];
              const int key = key_base + e;
              if (lru_key_to_slot_[static_cast<size_t>(key)] >= 0) continue;

              int32_t victim = -1;
              if (lru_next_free_ < host_moe_slots_) {
                victim = lru_next_free_++;
              } else {
                uint64_t best_lu = UINT64_MAX;
                for (int si = 0; si < host_moe_slots_; ++si) {
                  const CacheSlot& cs = lru_slots_[static_cast<size_t>(si)];
                  if (cs.pinned_gen == lru_chunk_gen_) continue;
                  if (cs.last_used < best_lu) {
                    best_lu = cs.last_used;
                    victim = si;
                  }
                }
              }
              if (victim < 0) return internal_error("nemochonk host-moe: no unpinned LRU slot available");
              CacheSlot& vs = lru_slots_[static_cast<size_t>(victim)];
              if (vs.key >= 0) lru_key_to_slot_[static_cast<size_t>(vs.key)] = -1;
              vs.key = key;
              vs.pinned_gen = lru_chunk_gen_;
              vs.last_used = ++lru_clock_;
              lru_key_to_slot_[static_cast<size_t>(key)] = victim;
              exp_to_local_[static_cast<size_t>(e)] = victim;
              ++cache_misses_;
              TS_RETURN_IF_ERROR(copy_expert_to_slot(moe, e, victim));
            }
          }

          for (int t = t0; t < t1; ++t) {
            for (int k = 0; k < K; ++k) {
              const size_t idx = static_cast<size_t>(t) * K + k;
              h_remap[idx] = exp_to_local_[static_cast<size_t>(h_in[idx])];
            }
          }
          const size_t chunk_off_elems = static_cast<size_t>(t0) * static_cast<size_t>(K);
          const size_t chunk_idx_bytes = static_cast<size_t>(t_chunk) * static_cast<size_t>(K) * sizeof(int32_t);
          TS_RETURN_IF_ERROR(dev_->copy_to_device_async(topk_ids_remap_, chunk_off_elems * sizeof(int32_t),
                                                        h_remap + chunk_off_elems, chunk_idx_bytes, s));

          TS_RETURN_IF_ERROR(blocks::nemochonk_mxfp4_moe_w1_act(
              s, lat_in + static_cast<size_t>(t0) * static_cast<size_t>(lat_in_ld), lat_in_ld, vram_base + vram_w1_off_,
              vram_base + vram_w1_sc_off_, topk_ids_remap_.as<int32_t>() + chunk_off_elems, moe_mid_.as<uint16_t>(),
              t_chunk, K, m_.expert_hidden, m_.expert_latent, m_.sq_relu_clamp));
          TS_RETURN_IF_ERROR(blocks::nemochonk_mxfp4_moe_w2_reduce(
              s, moe_mid_.as<uint16_t>(), vram_base + vram_w2_off_, vram_base + vram_w2_sc_off_,
              topk_ids_remap_.as<int32_t>() + chunk_off_elems, topk_weights_.as<float>() + chunk_off_elems,
              moe_lat_out_.as<uint16_t>() + static_cast<size_t>(t0) * ld_lat_, ld_lat_, t_chunk, K, m_.expert_latent,
              m_.expert_hidden, routed_norm, eps));

          for (int32_t e : chunk_unique_) exp_to_local_[static_cast<size_t>(e)] = -1;
          t0 = t1;
        }
      }

      return run_lin(moe.routed_up, moe_lat_out_.as<uint16_t>(), ld_lat_, out_u, DType::kBF16, ld_);
    };

    // 1. Token embeddings (with optional multimodal vision override) -> 3-stream wide residual init.
    if (m_.host_embedding) {
      // Speculative verify passes GPU-written draft token IDs; only use host_input_ids on non-verify steps.
      const int32_t* host_ids = (a.save_steps == nullptr && a.save_max_steps == 0) ? a.host_input_ids : nullptr;
      TS_RETURN_IF_ERROR(run_host_embed(s, a.step, a.seqs, a.embed_table, a.embed_rows, a.embed_ld, host_ids,
                                        a.host_row_seq, a.host_row_ntok, a.host_row_tok0, x_)
                             .with_context("nemochonk host embed"));
    } else {
      blocks::EmbedArgs e;
      e.table = m_.embedding;
      e.table_rows = m_.embed_rows;
      e.width = m_.width;
      e.table_q8_0 = m_.embedding_q8_0;
      e.step = a.step;
      e.seqs = a.seqs;
      e.embed_table = a.embed_table;
      e.embed_rows = a.embed_rows;
      e.embed_ld = a.embed_ld;
      e.x = x_.data();
      e.x_type = DType::kBF16;
      e.ldx = ld_;
      TS_RETURN_IF_ERROR(blocks::embed(s, e).with_context("nemochonk embed"));
    }
    TS_RETURN_IF_ERROR(blocks::nemochonk_wide_init(s, x_.as<uint16_t>(), ld_, R_.as<uint16_t>(), T, m_.num_residuals,
                                                   m_.width));

    // 2. Walk the 44 physical layers in pattern order, fusing each wide_write with the next wide_read_rmsnorm.
    auto layer_entry_read = [](const NemoLayer& ly) -> std::pair<const uint16_t*, const uint16_t*> {
      switch (ly.kind) {
        case NemoLayerKind::kGdpOnly:
          return {ly.attn_conn.read_logit, ly.gdp.attn_norm};
        case NemoLayerKind::kDenseFfn:
          return {ly.ffn_conn.read_logit, ly.dense_ffn_norm};
        case NemoLayerKind::kAttnOnly:
        case NemoLayerKind::kAttnMoe:
          return {ly.attn_conn.read_logit, ly.mqa.attn_norm};
        case NemoLayerKind::kGdpMoe:
          return {ly.attn_conn.read_logit, ly.gdp.attn_norm};
      }
      return {nullptr, nullptr};
    };

#if defined(TWOSTROKE_HAVE_CUDA)
    auto layer_first_nvfp4 = [](const NemoLayer& ly) -> const blocks::MatrixDesc* {
      switch (ly.kind) {
        case NemoLayerKind::kGdpOnly:
        case NemoLayerKind::kGdpMoe:
          return &ly.gdp.qkvg;
        case NemoLayerKind::kDenseFfn:
          return &ly.dense_w1;
        case NemoLayerKind::kAttnOnly:
        case NemoLayerKind::kAttnMoe:
          return &ly.mqa.qkv;
      }
      return nullptr;
    };
#endif

    if (m_.layers.empty()) {
      TS_RETURN_IF_ERROR(blocks::nemochonk_wide_read_rmsnorm(
          s, R_.as<uint16_t>(), m_.final_read_logit, m_.final_norm, x_.as<uint16_t>(), ld_, T, m_.num_residuals,
          m_.width, eps));
    } else {
#if defined(TWOSTROKE_HAVE_CUDA)
      if (T >= 512) {
        if (const blocks::MatrixDesc* w0 = layer_first_nvfp4(m_.layers[0]);
            w0 && w0->format == blocks::MatrixFormat::kNVFP4) {
          blocks::nvfp4_prefetch_detile(s, *w0, T);
        }
      }
#endif
      const auto first_read = layer_entry_read(m_.layers[0]);
      TS_RETURN_IF_ERROR(blocks::nemochonk_wide_read_rmsnorm(
          s, R_.as<uint16_t>(), first_read.first, first_read.second, h_.as<uint16_t>(), ld_, T, m_.num_residuals,
          m_.width, eps));

      bool h_sc_ready = false;
      for (size_t li = 0; li < m_.layers.size(); ++li) {
        const char* po_env = std::getenv("TWOSTROKE_POWERBAND_PREFILL_ONLY");
        const bool pb_prefill_only = (po_env && po_env[0] == '1');
        if (powerband_ngram_.active() && static_cast<int>(li) == powerband_ngram_.inject_layer() &&
            (!pb_prefill_only || !a.step.decode) &&
            a.host_input_ids && a.host_row_seq && a.host_row_ntok && a.host_row_tok0 && a.step.rows > 0) {
          const size_t h_elems = static_cast<size_t>(T) * static_cast<size_t>(ld_);
          const size_t h_bytes = h_elems * sizeof(uint16_t);
          if (powerband_h_host_.size() < h_elems) powerband_h_host_.resize(h_elems);
          TS_RETURN_IF_ERROR(dev_->copy_to_host_async(powerband_h_host_.data(), h_, 0, h_bytes, s));
          TS_RETURN_IF_ERROR(s.synchronize());
          powerband_ngram_.apply_host_bf16(powerband_h_host_.data(), ld_, T, a.host_input_ids, a.host_row_seq,
                                           a.host_row_ntok, a.host_row_tok0, a.step.rows);
          TS_RETURN_IF_ERROR(dev_->copy_to_device_async(h_, 0, powerband_h_host_.data(), h_bytes, s));
        }
        const NemoLayer& ly = m_.layers[li];
        const bool is_last = (li + 1 == m_.layers.size());
        const auto next_read = is_last ? std::pair<const uint16_t*, const uint16_t*>{m_.final_read_logit, m_.final_norm}
                                       : layer_entry_read(m_.layers[li + 1]);
        uint16_t* next_out = is_last ? x_.as<uint16_t>() : h_.as<uint16_t>();
        const bool next_is_moe =
            !is_last && (m_.layers[li + 1].kind == NemoLayerKind::kAttnMoe ||
                         m_.layers[li + 1].kind == NemoLayerKind::kGdpMoe);
        const uint16_t* next_sc_logit = next_is_moe ? m_.layers[li + 1].moe.shortcut_moe_read_logit : nullptr;
        const uint16_t* next_sc_norm = next_is_moe ? m_.layers[li + 1].moe.shortcut_moe_pre_norm : nullptr;
        uint16_t* next_sc_out = next_is_moe ? h_sc_.as<uint16_t>() : nullptr;
        const int next_sc_ld = next_is_moe ? ld_ : 0;
        auto prefetch_next_layer = [&]() {
#if defined(TWOSTROKE_HAVE_CUDA)
          if (T >= 512 && !is_last) {
            if (const blocks::MatrixDesc* nw = layer_first_nvfp4(m_.layers[li + 1]);
                nw && nw->format == blocks::MatrixFormat::kNVFP4) {
              blocks::nvfp4_prefetch_detile(s, *nw, T);
            }
          }
#endif
        };

        switch (ly.kind) {
          case NemoLayerKind::kGdpOnly: {
            TS_RETURN_IF_ERROR(run_gdp(ly.gdp, ly.sub_index, u_mixer_.as<uint16_t>()));
            prefetch_next_layer();
            TS_RETURN_IF_ERROR(blocks::nemochonk_wide_write_read_rmsnorm(
                s, R_.as<uint16_t>(), u_mixer_.as<uint16_t>(), ld_, nullptr, 0, ly.attn_conn.write_logit,
                ly.attn_conn.ret_logit, m_.max_forget, next_read.first, next_read.second, next_out, ld_, T,
                m_.num_residuals, m_.width, eps, next_sc_logit, next_sc_norm, next_sc_out, next_sc_ld));
            break;
          }
          case NemoLayerKind::kDenseFfn: {
            const bool fuse_act = (ly.dense_w1.format == blocks::MatrixFormat::kFP8 ||
                                   ly.dense_w1.format == blocks::MatrixFormat::kNVFP4);
            const blocks::MatrixDesc* next_w =
                (ly.dense_w2.format == blocks::MatrixFormat::kNVFP4) ? &ly.dense_w2 : nullptr;
            TS_RETURN_IF_ERROR(run_lin(ly.dense_w1, h_.as<uint16_t>(), ld_, ffn_mid_, DType::kBF16, m_.ffn_dim,
                                       fuse_act ? m_.sq_relu_clamp : 0.0f, next_w));
            if (!fuse_act) {
              TS_RETURN_IF_ERROR(blocks::nemochonk_clamped_sq_relu(
                  s, ffn_mid_, static_cast<int64_t>(T) * static_cast<int64_t>(m_.ffn_dim),
                  m_.sq_relu_clamp));
            }
            TS_RETURN_IF_ERROR(run_w2_sparse_or_lin(s, ly.dense_w2, ly.dense_w2_col, ffn_mid_,
                                                    m_.ffn_dim, T, u_shared_.as<uint16_t>(), ld_));
            prefetch_next_layer();
            TS_RETURN_IF_ERROR(blocks::nemochonk_wide_write_read_rmsnorm(
                s, R_.as<uint16_t>(), u_shared_.as<uint16_t>(), ld_, nullptr, 0, ly.ffn_conn.write_logit,
                ly.ffn_conn.ret_logit, m_.max_forget, next_read.first, next_read.second, next_out, ld_, T,
                m_.num_residuals, m_.width, eps, next_sc_logit, next_sc_norm, next_sc_out, next_sc_ld));
            break;
          }
          case NemoLayerKind::kAttnOnly: {
            TS_RETURN_IF_ERROR(run_mqa(ly.mqa, ly.sub_index, u_mixer_.as<uint16_t>()));
            prefetch_next_layer();
            TS_RETURN_IF_ERROR(blocks::nemochonk_wide_write_read_rmsnorm(
                s, R_.as<uint16_t>(), u_mixer_.as<uint16_t>(), ld_, nullptr, 0, ly.attn_conn.write_logit,
                ly.attn_conn.ret_logit, m_.max_forget, next_read.first, next_read.second, next_out, ld_, T,
                m_.num_residuals, m_.width, eps, next_sc_logit, next_sc_norm, next_sc_out, next_sc_ld));
            break;
          }
          case NemoLayerKind::kAttnMoe:
          case NemoLayerKind::kGdpMoe: {
            // 1a. Mixer branch from pre-mixer R (h_ already holds entry read+RMSNorm).
            if (ly.kind == NemoLayerKind::kAttnMoe) {
              TS_RETURN_IF_ERROR(run_mqa(ly.mqa, ly.sub_index, u_mixer_.as<uint16_t>()));
            } else {
              TS_RETURN_IF_ERROR(run_gdp(ly.gdp, ly.sub_index, u_mixer_.as<uint16_t>()));
            }

            // 1b. Shortcut Routed MoE branch from the SAME pre-mixer R (precomputed into h_sc_ by prior layer exit).
            if (!h_sc_ready) {
              TS_RETURN_IF_ERROR(blocks::nemochonk_wide_read_rmsnorm(
                  s, R_.as<uint16_t>(), ly.moe.shortcut_moe_read_logit, ly.moe.shortcut_moe_pre_norm,
                  h_sc_.as<uint16_t>(), ld_, T, m_.num_residuals, m_.width, eps));
            }
            TS_RETURN_IF_ERROR(run_routed_moe(ly.moe, h_sc_.as<uint16_t>(), u_routed_.as<uint16_t>()));

            // 2 & 3. Mixer write: R_mid = Write_attn(R, u_mixer), fused with shared-expert read when active.
            const uint16_t* u_shared_ptr = nullptr;
            if (m_.num_shared_experts > 0) {
#if defined(TWOSTROKE_HAVE_CUDA)
              if (T >= 512 && ly.moe.shared_w1.format == blocks::MatrixFormat::kNVFP4) {
                blocks::nvfp4_prefetch_detile(s, ly.moe.shared_w1, T);
              }
#endif
              TS_RETURN_IF_ERROR(blocks::nemochonk_wide_write_read_rmsnorm(
                  s, R_.as<uint16_t>(), u_mixer_.as<uint16_t>(), ld_, nullptr, 0, ly.attn_conn.write_logit,
                  ly.attn_conn.ret_logit, m_.max_forget, ly.ffn_conn.read_logit, ly.moe.ffn_norm, h_.as<uint16_t>(),
                  ld_, T, m_.num_residuals, m_.width, eps));
              const bool fuse_act = (ly.moe.shared_w1.format == blocks::MatrixFormat::kFP8 ||
                                     ly.moe.shared_w1.format == blocks::MatrixFormat::kNVFP4);
              const blocks::MatrixDesc* next_w =
                  (ly.moe.shared_w2.format == blocks::MatrixFormat::kNVFP4) ? &ly.moe.shared_w2 : nullptr;
              TS_RETURN_IF_ERROR(run_lin(ly.moe.shared_w1, h_.as<uint16_t>(), ld_, ffn_mid_, DType::kBF16,
                                         m_.shared_h, fuse_act ? m_.sq_relu_clamp : 0.0f, next_w));
              if (!fuse_act) {
                TS_RETURN_IF_ERROR(blocks::nemochonk_clamped_sq_relu(
                    s, ffn_mid_, static_cast<int64_t>(T) * static_cast<int64_t>(m_.shared_h),
                    m_.sq_relu_clamp));
              }
              TS_RETURN_IF_ERROR(run_w2_sparse_or_lin(s, ly.moe.shared_w2, ly.moe.shared_w2_col,
                                                      ffn_mid_, m_.shared_h, T, u_shared_.as<uint16_t>(),
                                                      ld_));
              u_shared_ptr = u_shared_.as<uint16_t>();
            } else {
              TS_RETURN_IF_ERROR(blocks::nemochonk_wide_write(
                  s, R_.as<uint16_t>(), u_mixer_.as<uint16_t>(), ld_, nullptr, 0, ly.attn_conn.write_logit,
                  ly.attn_conn.ret_logit, m_.max_forget, T, m_.num_residuals, m_.width));
            }

            // 4. Combined FFN write fused with next layer's entry read (or final readout into x_).
            prefetch_next_layer();
            TS_RETURN_IF_ERROR(blocks::nemochonk_wide_write_read_rmsnorm(
                s, R_.as<uint16_t>(), u_routed_.as<uint16_t>(), ld_, u_shared_ptr, u_shared_ptr ? ld_ : 0,
                ly.ffn_conn.write_logit, ly.ffn_conn.ret_logit, m_.max_forget, next_read.first, next_read.second,
                next_out, ld_, T, m_.num_residuals, m_.width, eps, next_sc_logit, next_sc_norm, next_sc_out,
                next_sc_ld));
            break;
          }
        }
        h_sc_ready = next_is_moe;
      }
    }

    if (m_.host_moe_layers > 0) {
      ++host_moe_steps_;
      if (host_moe_cache_enabled_ && (host_moe_steps_ % 64) == 0 && (cache_hits_ + cache_misses_) > 0) {
        const uint64_t total = cache_hits_ + cache_misses_;
        const double hit_pct = 100.0 * static_cast<double>(cache_hits_) / static_cast<double>(total);
        const double dma_gib = static_cast<double>(cache_misses_) * static_cast<double>(expert_total_bytes_) /
                               (1024.0 * 1024.0 * 1024.0);
        TS_LOG_INFO("nemochonk host-moe cache [step %llu]: hits=%llu misses=%llu (%.2f%% hit rate, %.2f GiB DMA)",
                    static_cast<unsigned long long>(host_moe_steps_), static_cast<unsigned long long>(cache_hits_),
                    static_cast<unsigned long long>(cache_misses_), hit_pct, dma_gib);
      }
    }

    if (!a.logits) return Status::ok();
    if (T == 1 && a.step.rows == 1) {
      lm::ForwardArgs direct = a;
      direct.step.row_logit = nullptr;
      return head(s, direct);
    }
    return head(s, a);
  }

  Status head(backend::Stream& s, const lm::ForwardArgs& a) override {
    using kernels::dense::DType;
    const int B = a.step.rows;
    if (!x_.valid() || !a.logits || B < 1 || B > limits_.max_rows)
      return invalid_argument("nemochonk: head of %d rows", B);

    const uint16_t* head_in = x_.as<uint16_t>();
    if (a.step.row_logit) {
      TS_RETURN_IF_ERROR(blocks::qwen4_gather_bf16_rows(s, x_.as<uint16_t>(), a.step.row_logit, head_h_.as<uint16_t>(),
                                                        B, ld_, limits_.max_tokens));
      head_in = head_h_.as<uint16_t>();
    }

    if (m_.head_q8_0) {
#if defined(TWOSTROKE_HAVE_METAL) || defined(TWOSTROKE_HAVE_CUDA)
      if (m_.head_q8_0_codes && m_.head_q8_0_scales) {
        return blocks::nemochonk_q8_0_split_linear_f32(s, head_in, ld_, m_.head_q8_0_codes, m_.head_q8_0_scales,
                                                       a.logits, ld_logits_, B, m_.head_rows, m_.width)
            .with_context("nemochonk lm_head q8_0 split");
      }
#endif
      return blocks::nemochonk_q8_0_linear_f32(s, head_in, ld_, m_.head_q8_0_data, a.logits, ld_logits_, B,
                                               m_.head_rows, m_.width)
          .with_context("nemochonk lm_head q8_0");
    }
    blocks::LinearArgs la;
    la.w = m_.head;
    la.w.n = m_.head_rows;
    la.x = head_in;
    la.ldx = ld_;
    la.tokens = B;
    la.y = a.logits;
    la.y_type = DType::kF32;
    la.ldy = ld_logits_;
    la.residual = nullptr;
    return blocks::linear(s, la).with_context("nemochonk lm_head");
  }

  Status mtp_sync_kv(backend::Stream& s, const lm::ForwardArgs& a, int previous_seq) override {
    using kernels::dense::DType;
    if (!m_.mtp.present || !x_.valid()) return Status::ok();
    const int T = a.step.tokens;
    if (T < 1 || T > limits_.max_tokens) return invalid_argument("nemochonk mtp_sync_kv: invalid tokens=%d", T);

    const uint16_t* hidden = x_.as<uint16_t>();
    if (previous_seq >= 0) {
      if (T != 1 || previous_seq >= limits_.max_seqs)
        return invalid_argument("nemochonk mtp_sync_kv: invalid previous_seq=%d for T=%d", previous_seq, T);
      hidden = last_hidden_.as<uint16_t>() + static_cast<size_t>(previous_seq) * static_cast<size_t>(ld_);
    }

    const float eps = static_cast<float>(m_.rms_eps);
    // Keep x_ intact for deferred prompt scoring; write token embeddings to mtp_sync_e_.
    if (m_.host_embedding) {
      // Pass nullptr for host_ids so mtp_sync_kv synchronizes before reusing host_embed_stage_.
      TS_RETURN_IF_ERROR(run_host_embed(s, a.step, a.seqs, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr,
                                        moe_mid_, mtp_sync_e_off_)
                             .with_context("nemochonk mtp_sync_kv host embed"));
    } else {
      blocks::EmbedArgs e;
      e.table = m_.embedding;
      e.table_rows = m_.embed_rows;
      e.width = m_.width;
      e.table_q8_0 = m_.embedding_q8_0;
      e.step = a.step;
      e.seqs = a.seqs;
      e.x = mtp_sync_e_;
      e.x_type = DType::kBF16;
      e.ldx = ld_;
      TS_RETURN_IF_ERROR(blocks::embed(s, e).with_context("nemochonk mtp_sync_kv embed"));
    }

#if defined(TWOSTROKE_HAVE_CUDA)
    if (T >= 512 && m_.mtp.linear.format == blocks::MatrixFormat::kNVFP4) {
      blocks::nvfp4_prefetch_detile(s, m_.mtp.linear, T);
    }
#endif
    TS_RETURN_IF_ERROR(blocks::nemochonk_mtp_fuse_norm_concat(
        s, mtp_sync_e_, ld_, hidden, ld_, m_.mtp.norm_e, m_.mtp.norm_h, mtp_concat_, T,
        m_.width, eps));

    blocks::LinearArgs fl;
    fl.w = m_.mtp.linear;
    fl.x = mtp_concat_;
    fl.ldx = 2 * m_.width;
    fl.tokens = T;
    fl.y = u_mixer_.data();
    fl.y_type = DType::kBF16;
    fl.ldy = ld_;
    fl.residual = nullptr;
    TS_RETURN_IF_ERROR(blocks::linear(s, fl).with_context("nemochonk mtp_sync_kv mtp_linear"));

    const int q_dim = m_.attention.out_width();
    const int kv_dim = m_.attention.kv_heads * m_.attention.head_dim;
    blocks::MatrixDesc qkv_w = m_.mtp.mqa.qkv;
    int k_off = q_dim;
    int v_off = q_dim + kv_dim;
    if (try_slice_rows(m_.mtp.mqa.qkv, q_dim, 2 * kv_dim, &qkv_w)) {
      k_off = 0;
      v_off = kv_dim;
    }

#if defined(TWOSTROKE_HAVE_CUDA)
    if (T >= 512 && qkv_w.format == blocks::MatrixFormat::kNVFP4) {
      blocks::nvfp4_prefetch_detile(s, qkv_w, T);
    }
#endif
    blocks::NormArgs na;
    na.x = u_mixer_.data();
    na.x_type = DType::kBF16;
    na.ldx = ld_;
    na.gain = m_.mtp.mqa.attn_norm;
    na.width = m_.width;
    na.eps = eps;
    na.gain_bias = 0.0f;
    na.step = a.step;
    na.seqs = a.seqs;
    na.h = h_.as<uint16_t>();
    na.ldh = ld_;
    TS_RETURN_IF_ERROR(blocks::rmsnorm(s, na).with_context("nemochonk mtp_sync_kv attn_norm"));

    if (dsa_enabled_ && m_.mtp.mqa.dsa.present) {
      uint16_t* k_cache_layer =
          dsa_k_cache_.as<uint16_t>() + static_cast<size_t>(m_.mtp.kv_layer_idx) * dsa_layer_k_elems_;
      TS_RETURN_IF_ERROR(run_qkv_and_dsa_k(s, qkv_w, m_.mtp.mqa.dsa, h_.as<uint16_t>(), ld_, T, qkv_.as<uint16_t>(),
                                           ld_qkv_, k_cache_layer, a.step, a.seqs)
                             .with_context("nemochonk mtp_sync_kv qkv+dsa_k"));
    } else {
      blocks::LinearArgs ql;
      ql.w = qkv_w;
      ql.x = h_.as<uint16_t>();
      ql.ldx = ld_;
      ql.tokens = T;
      ql.y = qkv_.data();
      ql.y_type = DType::kBF16;
      ql.ldy = ld_qkv_;
      ql.residual = nullptr;
      TS_RETURN_IF_ERROR(blocks::linear(s, ql).with_context("nemochonk mtp_sync_kv qkv"));
    }

    blocks::KvView kv_view = a.kv;
    kv_view.heads = m_.attention.kv_heads;
    kv_view.head_dim = m_.attention.head_dim;
    return blocks::nemochonk_dsa_store_kv(s, qkv_.as<uint16_t>(), ld_qkv_, k_off, v_off, kv_view, m_.mtp.kv_layer_idx,
                                          a.step, a.seqs, attention_->pair_scales(m_.mtp.kv_layer_idx))
        .with_context("nemochonk mtp_sync_kv store");
  }

  Status mtp_draft(backend::Stream& s, const lm::MtpDraftArgs& a) override {
    using kernels::dense::DType;
    if (!m_.mtp.present) return unimplemented("nemochonk: MTP not loaded");
    const int B = a.step.rows;
    if (B < 1 || B > limits_.max_rows || !a.logits)
      return invalid_argument("nemochonk mtp_draft: invalid rows=%d", B);

    const float eps = static_cast<float>(m_.rms_eps);
    auto run_lin_b = [&](const blocks::MatrixDesc& w, const uint16_t* in, int ldin, void* out, DType out_t,
                         int ldout, float sq_relu_clamp = 0.0f,
                         const blocks::MatrixDesc* next_w = nullptr) -> Status {
      if (w.format == blocks::MatrixFormat::kNVFP4 && next_w != nullptr &&
          next_w->format == blocks::MatrixFormat::kNVFP4) {
        blocks::Nvfp4Args v;
        v.w = w;
        v.x = in;
        v.ldx = ldin;
        v.tokens = B;
        v.y = out;
        v.y_type = out_t;
        v.ldy = ldout;
        v.residual = nullptr;
        v.sq_relu_clamp = sq_relu_clamp;
        v.next_w = next_w;
        const bool decode = (B <= blocks::nvfp4_auto_gemv_max(blocks::device_arch(s)));
        return decode ? blocks::nvfp4_gemv(s, v) : blocks::nvfp4_gemm(s, v);
      }
      blocks::LinearArgs la;
      la.w = w;
      la.x = in;
      la.ldx = ldin;
      la.tokens = B;
      la.y = out;
      la.y_type = out_t;
      la.ldy = ldout;
      la.residual = nullptr;
      la.sq_relu_clamp = sq_relu_clamp;
      return blocks::linear(s, la);
    };

    // 1. Embed draft input token(s).
    if (m_.host_embedding) {
      TS_RETURN_IF_ERROR(run_host_embed(s, a.step, a.seqs, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr, mtp_e_)
                             .with_context("nemochonk mtp host embed"));
    } else {
      blocks::EmbedArgs e;
      e.table = m_.embedding;
      e.table_rows = m_.embed_rows;
      e.width = m_.width;
      e.table_q8_0 = m_.embedding_q8_0;
      e.step = a.step;
      e.seqs = a.seqs;
      e.x = mtp_e_.data();
      e.x_type = DType::kBF16;
      e.ldx = ld_;
      TS_RETURN_IF_ERROR(blocks::embed(s, e).with_context("nemochonk mtp embed"));
    }

    // 2. Gather previous hidden state: backbone h_out on draft 0, else previous MTP r_out in mtp_h_.
    if (a.use_last_hidden) {
      TS_RETURN_IF_ERROR(blocks::qwen4_gather_bf16_rows(s, last_hidden_.as<uint16_t>(), a.step.row_seq,
                                                        mtp_h_.as<uint16_t>(), B, ld_, limits_.max_seqs));
    }

    // 3. Fuse [RMSNorm(e, mtp_norm_e), RMSNorm(h, mtp_norm_h)] -> mtp_linear -> r0 in mtp_h_.
    TS_RETURN_IF_ERROR(blocks::nemochonk_mtp_fuse_norm_concat(
        s, mtp_e_.as<uint16_t>(), ld_, mtp_h_.as<uint16_t>(), ld_, m_.mtp.norm_e, m_.mtp.norm_h,
        mtp_concat_, B, m_.width, eps));
    TS_RETURN_IF_ERROR(run_lin_b(m_.mtp.linear, mtp_concat_, 2 * m_.width, mtp_h_.data(), DType::kBF16,
                                 ld_));

    // 4a. MTP NoPE MQA attention from pre-mixer r0 (mtp_h_).
    blocks::NormArgs na;
    na.x = mtp_h_.data();
    na.x_type = DType::kBF16;
    na.ldx = ld_;
    na.gain = m_.mtp.mqa.attn_norm;
    na.width = m_.width;
    na.eps = eps;
    na.gain_bias = 0.0f;
    na.step = a.step;
    na.seqs = a.seqs;
    na.h = h_.as<uint16_t>();
    na.ldh = ld_;
    const bool fused_mtp_dual_norm = m_.mtp.is_moe;
    if (fused_mtp_dual_norm) {
      TS_RETURN_IF_ERROR(blocks::nemochonk_dual_rmsnorm_bf16(
                             s, mtp_h_.as<uint16_t>(), m_.mtp.mqa.attn_norm, h_.as<uint16_t>(),
                             m_.mtp.moe.shortcut_moe_pre_norm, h_sc_.as<uint16_t>(), B, ld_, m_.width, eps)
                             .with_context("nemochonk mtp dual_rmsnorm"));
    } else {
      TS_RETURN_IF_ERROR(blocks::rmsnorm(s, na).with_context("nemochonk mtp attn_norm"));
    }

    const int q_dim = m_.attention.out_width();
    const int kv_dim = m_.attention.kv_heads * m_.attention.head_dim;

    bool mtp_used_dsa = false;
    if (dsa_enabled_ && m_.mtp.mqa.dsa.present) {
      const DsaWeights& dsa = m_.mtp.mqa.dsa;
      uint16_t* k_cache_layer =
          dsa_k_cache_.as<uint16_t>() + static_cast<size_t>(m_.mtp.kv_layer_idx) * dsa_layer_k_elems_;
      TS_RETURN_IF_ERROR(run_qkv_and_dsa_k(s, m_.mtp.mqa.qkv, dsa, h_.as<uint16_t>(), ld_, B, qkv_.as<uint16_t>(),
                                           ld_qkv_, k_cache_layer, a.step, a.seqs));

      if (a.step.kv_len > m_.dsa_topk && a.step.kv_len <= dsa_max_ctx_) {
        blocks::KvView kv_view = a.kv;
        kv_view.heads = m_.attention.kv_heads;
        kv_view.head_dim = m_.attention.head_dim;
        const float* ps = attention_->pair_scales(m_.mtp.kv_layer_idx);
        TS_RETURN_IF_ERROR(blocks::nemochonk_dsa_store_kv(s, qkv_.as<uint16_t>(), ld_qkv_, q_dim, q_dim + kv_dim,
                                                          kv_view, m_.mtp.kv_layer_idx, a.step, a.seqs, ps));
        TS_RETURN_IF_ERROR(blocks::nemochonk_layernorm(s, h_.as<uint16_t>(), ld_, dsa.q_input_norm_w,
                                                       dsa.q_input_norm_b, dsa_q_in_.as<uint16_t>(), ld_, B, m_.width,
                                                       m_.dsa_norm_eps));
        TS_RETURN_IF_ERROR(run_lin_b(dsa.wq_b, dsa_q_in_.as<uint16_t>(), ld_, dsa_q_.data(), DType::kBF16, ld_dsa_q_));
        TS_RETURN_IF_ERROR(
            run_lin_b(dsa.weights_proj, h_.as<uint16_t>(), ld_, dsa_w_.data(), DType::kBF16, ld_dsa_w_));

        const int score_stride = std::max(1, std::min(dsa_max_ctx_, a.step.kv_len));
        const int score_chunk =
            std::max(1, std::min(B, static_cast<int>(dsa_scores_scratch_elems_ / static_cast<size_t>(score_stride))));
        for (int t0 = 0; t0 < B; t0 += score_chunk) {
          const int chunk = std::min(score_chunk, B - t0);
          TS_RETURN_IF_ERROR(blocks::nemochonk_dsa_score_topk(
              s, dsa_q_.as<uint16_t>(), ld_dsa_q_, dsa_w_.as<uint16_t>(), ld_dsa_w_, k_cache_layer, dsa_max_ctx_,
              dsa_scores_scratch_.as<uint32_t>(), dsa_topk_pos_.as<int32_t>(), dsa_topk_cnt_.as<int32_t>(), a.step,
              a.seqs, t0, chunk, m_.dsa_n_heads, m_.dsa_head_dim, m_.dsa_topk, score_stride));
        }
        TS_RETURN_IF_ERROR(blocks::nemochonk_dsa_sparse_attn(
            s, qkv_.as<uint16_t>(), ld_qkv_, kv_view, m_.mtp.kv_layer_idx, dsa_topk_pos_.as<int32_t>(),
            dsa_topk_cnt_.as<int32_t>(), att_.as<uint16_t>(), ld_att_, a.step, a.seqs, m_.attention.heads, m_.dsa_topk,
            m_.attention.score_scale, 0, ps));
        mtp_used_dsa = true;
      }
    } else {
      TS_RETURN_IF_ERROR(run_lin_b(m_.mtp.mqa.qkv, h_.as<uint16_t>(), ld_, qkv_.data(), DType::kBF16, ld_qkv_));
    }
    if (!mtp_used_dsa) {
      lm::AttentionArgs at;
      at.step = a.step;
      at.seqs = a.seqs;
      at.kv = a.kv;
      at.kv_layer = m_.mtp.kv_layer_idx;
      at.q_gain = nullptr;
      at.k_gain = nullptr;
      at.qkv = qkv_.as<uint16_t>();
      at.qkv_ld = ld_qkv_;
      at.k_off = q_dim;
      at.v_off = q_dim + kv_dim;
      at.out = att_.as<uint16_t>();
      at.out_ld = ld_att_;
      TS_RETURN_IF_ERROR(attention_->run(s, at).with_context("nemochonk mtp attn"));
    }
    TS_RETURN_IF_ERROR(run_lin_b(m_.mtp.mqa.wo, att_.as<uint16_t>(), ld_att_, u_mixer_.data(), DType::kBF16, ld_));

    // 4b. Single-stream Shortcut Latent MoE (routed from SAME pre-mixer r0 in mtp_h_).
    if (m_.mtp.is_moe) {
      const MoeWeights& moe = m_.mtp.moe;
      const uint16_t* moe_in_h = h_.as<uint16_t>();
      if (fused_mtp_dual_norm) {
        moe_in_h = h_sc_.as<uint16_t>();
      } else {
        na.x = mtp_h_.data();
        na.gain = moe.shortcut_moe_pre_norm;
        na.h = h_.as<uint16_t>();
        TS_RETURN_IF_ERROR(blocks::rmsnorm(s, na).with_context("nemochonk mtp shortcut_moe_pre_norm"));
      }
      const uint16_t* lat_in = moe_lat_in_.as<uint16_t>();
      int lat_in_ld = ld_lat_;
      if (moe.gate_down_stacked) {
        TS_RETURN_IF_ERROR(run_lin_b(moe.gate, moe_in_h, ld_, router_logits_.data(), DType::kBF16, ld_router_));
        TS_RETURN_IF_ERROR(blocks::nemochonk_moe_topk(s, router_logits_.as<uint16_t>(), ld_router_, moe.router_biases,
                                                      topk_ids_.as<int32_t>(), topk_weights_.as<float>(), B,
                                                      m_.num_experts, m_.top_k, m_.routed_scale));
        lat_in = router_logits_.as<uint16_t>() + m_.num_experts;
        lat_in_ld = ld_router_;
      } else {
        TS_RETURN_IF_ERROR(run_fp8_bf16_paired_or_lin(s, moe.routed_down, moe.gate, moe_in_h, ld_, B,
                                                      moe_lat_in_.as<uint16_t>(), ld_lat_,
                                                      router_logits_.as<uint16_t>(), ld_router_));
        TS_RETURN_IF_ERROR(blocks::nemochonk_moe_topk(s, router_logits_.as<uint16_t>(), ld_router_, moe.router_biases,
                                                      topk_ids_.as<int32_t>(), topk_weights_.as<float>(), B,
                                                      m_.num_experts, m_.top_k, m_.routed_scale));
      }
      const uint16_t* routed_norm = m_.expert_latent_rms_norm ? moe.routed_norm : nullptr;
      TS_RETURN_IF_ERROR(blocks::nemochonk_mxfp4_moe_w1_act(
          s, lat_in, lat_in_ld, moe.w1_u8, moe.w1_scale_u8, topk_ids_.as<int32_t>(), moe_mid_.as<uint16_t>(), B,
          m_.top_k, m_.expert_hidden, m_.expert_latent, m_.sq_relu_clamp));
#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA) || defined(TWOSTROKE_HAVE_METAL)
      if (moe.w2_colmajor) {
        TS_RETURN_IF_ERROR(blocks::nemochonk_mxfp4_moe_w2_reduce_colmajor(
            s, moe_mid_.as<uint16_t>(), moe.w2_u8, moe.w2_scale_u8, topk_ids_.as<int32_t>(), topk_weights_.as<float>(),
            moe_lat_out_.as<uint16_t>(), ld_lat_, B, m_.top_k, m_.expert_latent, m_.expert_hidden, routed_norm, eps));
      } else
#endif
      {
        TS_RETURN_IF_ERROR(blocks::nemochonk_mxfp4_moe_w2_reduce(
            s, moe_mid_.as<uint16_t>(), moe.w2_u8, moe.w2_scale_u8, topk_ids_.as<int32_t>(), topk_weights_.as<float>(),
            moe_lat_out_.as<uint16_t>(), ld_lat_, B, m_.top_k, m_.expert_latent, m_.expert_hidden, routed_norm, eps));
      }
      TS_RETURN_IF_ERROR(run_lin_b(moe.routed_up, moe_lat_out_.as<uint16_t>(), ld_lat_, u_routed_.data(), DType::kBF16,
                                   ld_));
    }

    // 4c-5. Single-stream residual updates + shared expert + final MTP RMSNorm.
    if (m_.mtp.is_moe && m_.num_shared_experts > 0) {
      const MoeWeights& moe = m_.mtp.moe;
      TS_RETURN_IF_ERROR(blocks::nemochonk_add_rmsnorm_bf16(s, mtp_h_.as<uint16_t>(), u_mixer_.as<uint16_t>(), nullptr,
                                                            moe.ffn_norm, h_.as<uint16_t>(), B, ld_, m_.width, eps)
                             .with_context("nemochonk mtp add_ffn_norm"));
      const bool fuse_act = (moe.shared_w1.format == blocks::MatrixFormat::kFP8 ||
                             moe.shared_w1.format == blocks::MatrixFormat::kNVFP4);
      const blocks::MatrixDesc* next_w =
          (moe.shared_w2.format == blocks::MatrixFormat::kNVFP4) ? &moe.shared_w2 : nullptr;
      TS_RETURN_IF_ERROR(run_lin_b(moe.shared_w1, h_.as<uint16_t>(), ld_, ffn_mid_, DType::kBF16, m_.shared_h,
                                   fuse_act ? m_.sq_relu_clamp : 0.0f, next_w));
      if (!fuse_act) {
        TS_RETURN_IF_ERROR(blocks::nemochonk_clamped_sq_relu(
            s, ffn_mid_, static_cast<int64_t>(B) * static_cast<int64_t>(m_.shared_h),
            m_.sq_relu_clamp));
      }
      TS_RETURN_IF_ERROR(run_w2_sparse_or_lin(s, moe.shared_w2, moe.shared_w2_col, ffn_mid_, m_.shared_h,
                                              B, u_shared_.as<uint16_t>(), ld_));
      TS_RETURN_IF_ERROR(blocks::nemochonk_add_rmsnorm_bf16(s, mtp_h_.as<uint16_t>(), u_routed_.as<uint16_t>(),
                                                            u_shared_.as<uint16_t>(), m_.mtp.norm, h_.as<uint16_t>(), B,
                                                            ld_, m_.width, eps)
                             .with_context("nemochonk mtp add_final_norm"));
    } else if (m_.mtp.is_moe) {
      TS_RETURN_IF_ERROR(
          blocks::nemochonk_add_bf16(s, mtp_h_.as<uint16_t>(), ld_, u_mixer_.as<uint16_t>(), ld_, B, m_.width));
      TS_RETURN_IF_ERROR(blocks::nemochonk_add_rmsnorm_bf16(s, mtp_h_.as<uint16_t>(), u_routed_.as<uint16_t>(), nullptr,
                                                            m_.mtp.norm, h_.as<uint16_t>(), B, ld_, m_.width, eps)
                             .with_context("nemochonk mtp add_final_norm"));
    } else {
      TS_RETURN_IF_ERROR(blocks::nemochonk_add_rmsnorm_bf16(s, mtp_h_.as<uint16_t>(), u_mixer_.as<uint16_t>(), nullptr,
                                                            m_.mtp.norm, h_.as<uint16_t>(), B, ld_, m_.width, eps)
                             .with_context("nemochonk mtp add_final_norm"));
    }

    const int v_draft = (draft_vocab_ > 0 && draft_vocab_ < m_.sample_rows) ? draft_vocab_ : m_.sample_rows;
    if (m_.head_q8_0) {
#if defined(TWOSTROKE_HAVE_METAL) || defined(TWOSTROKE_HAVE_CUDA)
      if (m_.head_q8_0_codes && m_.head_q8_0_scales) {
        TS_RETURN_IF_ERROR(blocks::nemochonk_q8_0_split_linear_f32(s, h_.as<uint16_t>(), ld_, m_.head_q8_0_codes,
                                                                   m_.head_q8_0_scales, a.logits, ld_logits_, B,
                                                                   v_draft, m_.width)
                               .with_context("nemochonk mtp lm_head q8_0 split"));
      } else
#endif
      {
        TS_RETURN_IF_ERROR(blocks::nemochonk_q8_0_linear_f32(s, h_.as<uint16_t>(), ld_, m_.head_q8_0_data, a.logits,
                                                             ld_logits_, B, v_draft, m_.width)
                               .with_context("nemochonk mtp lm_head q8_0"));
      }
    } else {
      blocks::LinearArgs la;
      la.w = m_.head;
      la.w.n = v_draft;
      la.x = h_.as<uint16_t>();
      la.ldx = ld_;
      la.tokens = B;
      la.y = a.logits;
      la.y_type = DType::kF32;
      la.ldy = ld_logits_;
      la.residual = nullptr;
      TS_RETURN_IF_ERROR(blocks::linear(s, la).with_context("nemochonk mtp lm_head"));
    }
    if (a.out_id) {
      TS_RETURN_IF_ERROR(blocks::argmax_f32_rows(s, a.logits, B, ld_logits_, v_draft, a.out_id));
    }
    return Status::ok();
  }

 private:
  Status run_w2_sparse_or_lin(backend::Stream& s, const blocks::MatrixDesc& w, const uint8_t* w_col,
                              const uint16_t* in, int ldin, int tokens, uint16_t* out, int ldout) {
#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA) || defined(TWOSTROKE_HAVE_METAL)
    if (w_col != nullptr && tokens >= 1 && tokens <= 4 && w.format == blocks::MatrixFormat::kFP8 &&
        w.scales != nullptr) {
      bool launched = false;
      TS_RETURN_IF_ERROR(blocks::try_fp8_colmajor_sparse_gemv(
          s, in, ldin, w_col, static_cast<const float*>(w.scales), out, ldout, tokens, w.n, w.k, launched));
      if (launched) return Status::ok();
    }
#else
    (void)w_col;
#endif
    blocks::LinearArgs la;
    la.w = w;
    la.x = in;
    la.ldx = ldin;
    la.tokens = tokens;
    la.y = out;
    la.y_type = kernels::dense::DType::kBF16;
    la.ldy = ldout;
    la.residual = nullptr;
#if defined(TWOSTROKE_HAVE_HIP)
    la.fp8_prefill_scratch = fp8_prefill_scratch_.valid() ? &fp8_prefill_scratch_ : nullptr;
#endif
    return blocks::linear(s, la);
  }

  static bool try_slice_rows(const blocks::MatrixDesc& src, int row_begin, int row_count, blocks::MatrixDesc* out) {
    if (!out || !src.data || row_begin < 0 || row_count <= 0 || row_begin + row_count > src.n || src.k <= 0) {
      return false;
    }
    blocks::MatrixDesc dst = src;
    dst.n = row_count;
    dst.num_segments = 0;

    auto slice_segments = [&]() -> bool {
      if (src.num_segments < 1 || src.num_segments > blocks::kMaxScaleSegments) return false;
      if (src.segments[0].row_step != 1) return false;
      int covered = 0;
      const int row_end = row_begin + row_count;
      for (int i = 0; i < src.num_segments; ++i) {
        const blocks::ScaleSegment& seg = src.segments[i];
        if (seg.row_step != 1) return false;
        const int b = std::max(seg.row_begin, row_begin);
        const int e = std::min(seg.row_end, row_end);
        if (b >= e) continue;
        const int nb = b - row_begin;
        const int ne = e - row_begin;
        if ((nb % 16) != 0 || (ne % 16) != 0 || nb != covered) return false;
        if (dst.num_segments >= blocks::kMaxScaleSegments) return false;
        dst.segments[dst.num_segments++] = {nb, ne, 1, seg.scale};
        covered = ne;
      }
      return covered == row_count && dst.num_segments > 0;
    };

    switch (src.format) {
      case blocks::MatrixFormat::kBF16: {
        if (src.ld != 0 && src.ld != src.k) return false;
        const size_t data_off = static_cast<size_t>(row_begin) * static_cast<size_t>(src.k) * 2u;
        if ((data_off & 255u) != 0u) return false;
        dst.data = static_cast<const uint8_t*>(src.data) + data_off;
        dst.scales = nullptr;
        break;
      }
      case blocks::MatrixFormat::kFP8: {
        if (src.ld != 0 && src.ld != src.k) return false;
        const size_t data_off = static_cast<size_t>(row_begin) * static_cast<size_t>(src.k);
        if ((data_off & 255u) != 0u) return false;
        dst.data = static_cast<const uint8_t*>(src.data) + data_off;
        if (src.scales) {
          const size_t scales_off = static_cast<size_t>(row_begin) * sizeof(float);
          if ((scales_off & 255u) != 0u) return false;
          dst.scales = static_cast<const uint8_t*>(src.scales) + scales_off;
        } else {
          if (!slice_segments()) return false;
        }
        break;
      }
      case blocks::MatrixFormat::kNVFP4: {
        if ((row_begin % 16) != 0 || (row_count % 16) != 0 || (src.k % 64) != 0 || !src.scales) return false;
        const size_t data_off = (static_cast<size_t>(row_begin) * static_cast<size_t>(src.k)) / 2u;
        const size_t scales_off = (static_cast<size_t>(row_begin) * static_cast<size_t>(src.k)) / 16u;
        if ((data_off & 255u) != 0u || (scales_off & 255u) != 0u) return false;
        dst.data = static_cast<const uint8_t*>(src.data) + data_off;
        dst.scales = static_cast<const uint8_t*>(src.scales) + scales_off;
        if (!slice_segments()) return false;
        break;
      }
      default:
        return false;
    }
    *out = dst;
    return true;
  }

  Status run_fp8_bf16_paired_or_lin(backend::Stream& s, const blocks::MatrixDesc& w_fp8,
                                    const blocks::MatrixDesc& w_bf16, const uint16_t* in, int ldin, int tokens,
                                    uint16_t* y_fp8, int ld_fp8, uint16_t* y_bf16, int ld_bf16) {
    auto run_one = [&](const blocks::MatrixDesc& w, uint16_t* y, int ldy) -> Status {
      blocks::LinearArgs la;
      la.w = w;
      la.x = in;
      la.ldx = ldin;
      la.tokens = tokens;
      la.y = y;
      la.y_type = kernels::dense::DType::kBF16;
      la.ldy = ldy;
      la.residual = nullptr;
#if defined(TWOSTROKE_HAVE_HIP)
      la.fp8_prefill_scratch = fp8_prefill_scratch_.valid() ? &fp8_prefill_scratch_ : nullptr;
#endif
      return blocks::linear(s, la);
    };
#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA) || defined(TWOSTROKE_HAVE_METAL)
    if (tokens >= 1 && tokens <= 8 && w_fp8.format == blocks::MatrixFormat::kFP8 &&
        w_bf16.format == blocks::MatrixFormat::kBF16) {
      blocks::Fp8Args fa;
      fa.w = w_fp8;
      fa.x = in;
      fa.ldx = ldin;
      fa.tokens = tokens;
      fa.y = y_fp8;
      fa.y_type = kernels::dense::DType::kBF16;
      fa.ldy = ld_fp8;
      fa.residual = nullptr;
      bool launched = false;
      TS_RETURN_IF_ERROR(blocks::try_fp8_bf16_paired_gemv(s, fa, w_bf16, y_bf16, ld_bf16, launched));
      if (launched) return Status::ok();
    }
    if (tokens >= 1 && tokens <= 8 && w_fp8.format == blocks::MatrixFormat::kNVFP4 &&
        w_bf16.format == blocks::MatrixFormat::kBF16) {
      blocks::Nvfp4Args na;
      na.w = w_fp8;
      na.x = in;
      na.ldx = ldin;
      na.tokens = tokens;
      na.y = y_fp8;
      na.y_type = kernels::dense::DType::kBF16;
      na.ldy = ld_fp8;
      na.residual = nullptr;
      bool launched = false;
      TS_RETURN_IF_ERROR(blocks::try_nvfp4_bf16_paired_gemv(s, na, w_bf16, y_bf16, ld_bf16, launched));
      if (launched) return Status::ok();
    }
#endif
    TS_RETURN_IF_ERROR(run_one(w_fp8, y_fp8, ld_fp8));
    return run_one(w_bf16, y_bf16, ld_bf16);
  }

  Status run_qkv_and_dsa_k(backend::Stream& s, const blocks::MatrixDesc& qkv_w, const DsaWeights& dsa,
                           const uint16_t* in, int ldin, int tokens, uint16_t* qkv_out, int ld_qkv,
                           uint16_t* k_cache_layer, const blocks::StepView& step, const blocks::SeqView& seqs) {
    bool paired_launched = false;
#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA) || defined(TWOSTROKE_HAVE_METAL)
    if (tokens >= 1 && tokens <= 8 && dsa.wk.format == blocks::MatrixFormat::kBF16) {
      if (qkv_w.format == blocks::MatrixFormat::kFP8) {
        blocks::Fp8Args fa;
        fa.w = qkv_w;
        fa.x = in;
        fa.ldx = ldin;
        fa.tokens = tokens;
        fa.y = qkv_out;
        fa.y_type = kernels::dense::DType::kBF16;
        fa.ldy = ld_qkv;
        fa.residual = nullptr;
        TS_RETURN_IF_ERROR(blocks::try_fp8_bf16_paired_gemv(s, fa, dsa.wk, dsa_k_tmp_.as<uint16_t>(), ld_dsa_k_,
                                                            paired_launched));
      } else if (qkv_w.format == blocks::MatrixFormat::kNVFP4) {
        blocks::Nvfp4Args na;
        na.w = qkv_w;
        na.x = in;
        na.ldx = ldin;
        na.tokens = tokens;
        na.y = qkv_out;
        na.y_type = kernels::dense::DType::kBF16;
        na.ldy = ld_qkv;
        na.residual = nullptr;
        TS_RETURN_IF_ERROR(blocks::try_nvfp4_bf16_paired_gemv(s, na, dsa.wk, dsa_k_tmp_.as<uint16_t>(), ld_dsa_k_,
                                                              paired_launched));
      }
    }
#endif
    if (paired_launched) {
      return blocks::nemochonk_dsa_layernorm_store_k(s, dsa_k_tmp_.as<uint16_t>(), ld_dsa_k_, dsa.k_norm_w,
                                                     dsa.k_norm_b, m_.dsa_norm_eps, k_cache_layer, dsa_max_ctx_, step,
                                                     seqs, m_.dsa_head_dim);
    }

    blocks::LinearArgs ql;
    ql.w = qkv_w;
    ql.x = in;
    ql.ldx = ldin;
    ql.tokens = tokens;
    ql.y = qkv_out;
    ql.y_type = kernels::dense::DType::kBF16;
    ql.ldy = ld_qkv;
    ql.residual = nullptr;
#if defined(TWOSTROKE_HAVE_HIP)
    ql.fp8_prefill_scratch = fp8_prefill_scratch_.valid() ? &fp8_prefill_scratch_ : nullptr;
#endif
    TS_RETURN_IF_ERROR(blocks::linear(s, ql));

#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA)
    if (tokens >= 1 && tokens <= 8 && step.tokens == tokens && m_.dsa_head_dim == 128 &&
        dsa.wk.format == blocks::MatrixFormat::kBF16 && dsa.wk.n == 128 && dsa.wk.k == m_.width &&
        (m_.width & 63) == 0 && (ldin & 7) == 0 && (ld_dsa_k_ & 3) == 0 && dsa_wk_done_cnt_.valid() &&
        ((reinterpret_cast<uintptr_t>(dsa.wk.data) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(in) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dsa_k_tmp_.data()) & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(k_cache_layer) & 7u) == 0u)) {
      return blocks::nemochonk_dsa_wk_layernorm_store_k(
          s, static_cast<const uint16_t*>(dsa.wk.data), m_.width, in, ldin, dsa.k_norm_w, dsa.k_norm_b, m_.dsa_norm_eps,
          k_cache_layer, dsa_max_ctx_, dsa_k_tmp_.as<uint16_t>(), ld_dsa_k_, dsa_wk_done_cnt_.as<uint32_t>(), step,
          seqs, m_.dsa_head_dim);
    }
#endif

    blocks::LinearArgs kl;
    kl.w = dsa.wk;
    kl.x = in;
    kl.ldx = ldin;
    kl.tokens = tokens;
    kl.y = dsa_k_tmp_.data();
    kl.y_type = kernels::dense::DType::kBF16;
    kl.ldy = ld_dsa_k_;
    kl.residual = nullptr;
    TS_RETURN_IF_ERROR(blocks::linear(s, kl));
    return blocks::nemochonk_dsa_layernorm_store_k(s, dsa_k_tmp_.as<uint16_t>(), ld_dsa_k_, dsa.k_norm_w, dsa.k_norm_b,
                                                   m_.dsa_norm_eps, k_cache_layer, dsa_max_ctx_, step, seqs,
                                                   m_.dsa_head_dim);
  }

  struct CacheSlot {
    int32_t key = -1;
    uint64_t last_used = 0;
    uint64_t pinned_gen = 0;
  };

  NemoChonkModelData m_;
  backend::Buffer plan_image_;
  UploadedImage extra_image_;
  backend::Buffer host_moe_image_;
  std::unique_ptr<lm::Attention> attention_;
  std::unique_ptr<blocks::PixtralVisionEncoder> vision_;
  backend::Device* dev_ = nullptr;
  lm::Limits limits_;

  int ld_ = 0, ld_qkv_ = 0, ld_att_ = 0;
  int ld_gdp_qkvg_ = 0, ld_gdp_ab_ = 0;
  int ld_ffn_ = 0, ld_router_ = 0, ld_lat_ = 0, ld_logits_ = 0;
  int ld_dsa_q_ = 0, ld_dsa_k_ = 0, ld_dsa_w_ = 0;
  int draft_vocab_ = 0;

  backend::Buffer x_, R_, h_, h_sc_, u_mixer_, u_routed_, u_shared_;
#if defined(TWOSTROKE_HAVE_HIP)
  backend::Buffer fp8_prefill_scratch_;
#endif
  backend::Buffer qkv_, att_;
  backend::Buffer gdp_ab_;
  backend::Buffer router_logits_, topk_ids_, topk_weights_, moe_lat_in_, moe_lat_out_, moe_mid_;
  backend::Buffer head_h_;
  backend::Buffer last_hidden_, mtp_h_, mtp_e_;
  // Non-owning views aliased into moe_mid_ (disjoint lifetimes; freed once by moe_mid_).
  uint16_t* gdp_qkvg_ = nullptr;
  uint16_t* ffn_mid_ = nullptr;
  uint16_t* mtp_concat_ = nullptr;
  uint16_t* mtp_sync_e_ = nullptr;
  size_t mtp_sync_e_off_ = 0;

  // DSA (>2K sparse attention indexing) state and scratch buffers.
  bool dsa_enabled_ = false;
  int dsa_max_ctx_ = 0;
  int dsa_score_chunk_ = 0;
  size_t dsa_scores_scratch_elems_ = 0;
  size_t dsa_layer_k_elems_ = 0;
  backend::Buffer dsa_k_cache_, dsa_q_in_, dsa_q_, dsa_k_tmp_, dsa_w_;
  backend::Buffer dsa_scores_scratch_, dsa_topk_pos_, dsa_topk_cnt_;
#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA)
  backend::Buffer dsa_wk_done_cnt_;
#endif

  // Host-RAM MoE expert tier + optional VRAM LRU hot-expert cache state.
  Status run_host_embed(backend::Stream& s, const blocks::StepView& step, const blocks::SeqView& seqs,
                        const uint16_t* embed_table, int embed_rows, int embed_ld, const int32_t* host_ids,
                        const int32_t* host_row_seq, const int32_t* host_row_ntok, const int32_t* host_row_tok0,
                        backend::Buffer& dst_buf, size_t dst_off = 0) {
    const int T = step.tokens;
    if (T <= 0) return Status::ok();

    const int width = m_.width;
    const int nblk = width >> 5;
    const uint8_t* table_u8 = m_.host_embedding_data.data();
    const uint16_t* table_bf16 = reinterpret_cast<const uint16_t*>(table_u8);
    const size_t copy_bytes = static_cast<size_t>(T) * static_cast<size_t>(ld_) * sizeof(uint16_t);

    auto write_token_embed = [&](uint16_t* dst_row, int id) {
      if (m_.embedding_q8_0) {
        const uint8_t* row_ptr = table_u8 + static_cast<size_t>(id) * static_cast<size_t>(nblk) * 34u;
        for (int blk = 0; blk < nblk; ++blk) {
          const uint8_t* bptr = row_ptr + static_cast<size_t>(blk) * 34u;
          const uint16_t dh = static_cast<uint16_t>(bptr[0]) | (static_cast<uint16_t>(bptr[1]) << 8);
          const float scale = fp16_to_f32(dh);
          uint16_t* d = dst_row + static_cast<size_t>(blk) * 32u;
          for (int off = 0; off < 32; ++off) {
            const int8_t q = static_cast<int8_t>(bptr[2 + off]);
            d[off] = f32_to_bf16(scale * static_cast<float>(q));
          }
        }
      } else {
        const uint16_t* src_row = table_bf16 + static_cast<size_t>(id) * static_cast<size_t>(width);
        std::memcpy(dst_row, src_row, static_cast<size_t>(width) * sizeof(uint16_t));
      }
    };

    // Only skip s.synchronize() on decode steps, where the engine has already synced the stream after
    // sampling the previous token; chunked prefill and mtp_sync_kv synchronize before reusing host_embed_stage_.
    const bool use_host_ids =
        (step.decode && host_ids != nullptr && embed_table == nullptr &&
         (step.tok_row == nullptr || host_row_seq != nullptr));
    // On Apple Metal unified memory, after s.synchronize() completes in the !use_host_ids branch,
    // write directly to the shared destination buffer to avoid both staging allocation and blit overhead.
    const bool direct_shared_write =
        !use_host_ids && dev_->info().arch.rfind("apple", 0) == 0 && dst_buf.valid() &&
        dst_buf.size() >= dst_off + copy_bytes;
    uint16_t* out = direct_shared_write
                        ? reinterpret_cast<uint16_t*>(dst_buf.as<uint8_t>() + dst_off)
                        : (host_embed_stage_buf_.valid() ? host_embed_stage_buf_.as<uint16_t>()
                                                         : host_embed_stage_.data());

    if (use_host_ids) {
      // Fast async path: host_ids and host row metadata are already current on CPU, so skip s.synchronize().
      bool synced_for_err = false;
      auto handle_token = [&](int t, int seq) -> Status {
        uint16_t* dst_row = out + static_cast<size_t>(t) * static_cast<size_t>(ld_);
        const int id = host_ids[t];
        if (id < 0 || id >= m_.embed_rows) {
          if (seqs.error) {
            if (!synced_for_err) {
              TS_RETURN_IF_ERROR(s.synchronize());
              synced_for_err = true;
            }
            seqs.error[seq] |= 1u;
          }
          std::memset(dst_row, 0, static_cast<size_t>(width) * sizeof(uint16_t));
        } else {
          write_token_embed(dst_row, id);
        }
        return Status::ok();
      };

      if (host_row_seq != nullptr) {
        for (int r = 0; r < step.rows; ++r) {
          const int seq = host_row_seq[r];
          if (seq < 0 || seq >= seqs.max_seqs) continue;
          const int ntok = host_row_ntok ? host_row_ntok[r] : 1;
          const int tok0 = host_row_tok0 ? host_row_tok0[r] : r;
          for (int k = 0; k < ntok; ++k) {
            const int t = tok0 + k;
            if (t < 0 || t >= T) continue;
            TS_RETURN_IF_ERROR(handle_token(t, seq));
          }
        }
      } else {
        for (int t = 0; t < T; ++t) {
          TS_RETURN_IF_ERROR(handle_token(t, 0));
        }
      }
    } else {
      // Synchronize stream so any prior GPU writes to step.input_ids (e.g. MTP draft argmax) or embed_table are visible.
      TS_RETURN_IF_ERROR(s.synchronize());

      const bool has_tok_row = (step.tok_row != nullptr && step.row_seq != nullptr);
      const bool has_embed_row = (step.embed_row != nullptr && embed_table != nullptr && embed_rows > 0);

      for (int t = 0; t < T; ++t) {
        int seq = 0;
        if (has_tok_row) {
          const int row = step.tok_row[t];
          if (row < 0) continue;
          seq = step.row_seq[row];
          if (seq < 0 || seq >= seqs.max_seqs) continue;
        }
        uint16_t* dst_row = out + static_cast<size_t>(t) * static_cast<size_t>(ld_);
        bool used_img = false;
        if (has_embed_row) {
          const int er = step.embed_row[t];
          if (er >= 0 && er < embed_rows) {
            used_img = true;
            const uint16_t* src_row = embed_table + static_cast<size_t>(er) * static_cast<size_t>(embed_ld);
            std::memcpy(dst_row, src_row, static_cast<size_t>(width) * sizeof(uint16_t));
          }
        }
        if (!used_img) {
          const int id = step.input_ids[t];
          if (id < 0 || id >= m_.embed_rows) {
            if (seqs.error) seqs.error[seq] |= 1u;
            std::memset(dst_row, 0, static_cast<size_t>(width) * sizeof(uint16_t));
          } else {
            write_token_embed(dst_row, id);
          }
        }
      }
    }

    if (direct_shared_write) return Status::ok();
    return dev_->copy_to_device_async(dst_buf, dst_off, out, copy_bytes, s);
  }

  backend::Buffer host_embed_stage_buf_;
  std::vector<uint16_t> host_embed_stage_;
  PowerbandNgram powerband_ngram_;
  std::vector<uint16_t> powerband_h_host_;

  bool host_moe_cache_enabled_ = false;
  int host_moe_slots_ = 0;
  size_t w1_exp_bytes_ = 0, w1_sc_exp_bytes_ = 0, w2_exp_bytes_ = 0, w2_sc_exp_bytes_ = 0;
  size_t expert_total_bytes_ = 0;
  size_t vram_w1_off_ = 0, vram_w1_sc_off_ = 0, vram_w2_off_ = 0, vram_w2_sc_off_ = 0;
  backend::Buffer host_moe_vram_;
  backend::Buffer topk_ids_remap_;
  backend::Buffer host_topk_in_;
  backend::Buffer host_topk_remap_;
  std::vector<int32_t> exp_to_local_;
  std::vector<int32_t> chunk_unique_;
  std::vector<int32_t> lru_key_to_slot_;
  std::vector<CacheSlot> lru_slots_;
  int32_t lru_next_free_ = 0;
  uint64_t lru_clock_ = 0;
  uint64_t lru_chunk_gen_ = 0;
  uint64_t cache_hits_ = 0;
  uint64_t cache_misses_ = 0;
  uint64_t uncached_transfers_ = 0;
  uint64_t host_moe_steps_ = 0;
};

// ---- Recipe Description ----

Result<Description> describe_nemochonk_moe(const weights::HfModel& m, const CreateOptions& options) {
  if (m.family != kId) return invalid_argument("nemochonk_moe recipe given '%s'", m.family.c_str());
  const weights::Qwen3Config& c = m.config;
  const weights::NemoChonkConfig& n = m.nemochonk;
  if (!n.present) return invalid_argument("nemochonk_moe: missing NemoChonkConfig metadata");

  TS_ASSIGN_OR_RETURN(const PatternSummary ps, parse_layer_pattern(n.hybrid_layer_pattern));

  ModelSpec s;
  s.family = kId;
  s.name = m.profile ? m.profile->name : "nemochonk-nano-95b";
  s.tested = m.tested;
  s.width = static_cast<int>(c.hidden_size);
  s.ffn = static_cast<int>(c.intermediate_size);
  s.heads = static_cast<int>(c.num_attention_heads);
  const int raw_kv_heads = static_cast<int>(c.num_key_value_heads);
  // Replicate MQA (1 KV head, 16 Q heads) to 2 identical KV heads (GQA 16/2 = 8) so we hit the
  // compiled d256xq8 attention kernels across CUDA, ROCm, and Metal with identical outputs.
  s.kv_heads = (raw_kv_heads == 1 && s.heads > 8) ? 2 : raw_kv_heads;
  s.head_dim = static_cast<int>(c.head_dim);
  s.embed_rows = static_cast<int>(c.vocab_size);
  s.sample_rows = options.tokenizer_ids > 0 ? std::min(options.tokenizer_ids, s.embed_rows) : s.embed_rows;
  s.max_context = static_cast<int>(c.max_position_embeddings);
  s.tied_head = m.tied_head;
  s.rms_eps = c.rms_norm_eps;
  s.rope_theta = 0.0;
  s.rope_dims = 0;  // NoPE MQA
  s.score_scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(s.head_dim)));
  s.kv_auto_limit = kKvAutoLimit;

  s.schedule.reserve(static_cast<size_t>(ps.n_gdp + ps.n_kv));
  for (const ParsedLayer& pl : ps.layers) {
    if (pl.kind == NemoLayerKind::kGdpOnly || pl.kind == NemoLayerKind::kGdpMoe) {
      s.schedule.push_back(LayerKind::kGdnSwiglu);
    } else if (pl.kind == NemoLayerKind::kAttnMoe || pl.kind == NemoLayerKind::kAttnOnly) {
      s.schedule.push_back(LayerKind::kAttnSwiglu);
    }
  }

  const bool use_mtp = options.spec_enabled && n.has_mtp;
  const int total_kv_layers = ps.n_kv + (use_mtp ? 1 : 0);
  TS_ASSIGN_OR_RETURN(s.state.kv, lm::kv_layout(options.kv_type, total_kv_layers, s.kv_heads, s.head_dim));
  const GdpStateLayout gl = compute_gdp_state_layout(n);
  s.state.fixed.bytes_per_seq = static_cast<size_t>(ps.n_gdp) * gl.layer_stride;

  ServeSpec sv;
  sv.chat_format = "nemochonk";
  sv.reply = engine::nemochonk_reply_format();
  sv.profile = &engine::kQwen3;
  for (int64_t id : m.generation.eos_token_ids) sv.stop_ids.push_back(static_cast<engine::TokenId>(id));
  if (sv.stop_ids.empty()) {
    sv.stop_ids.push_back(c.eos_token_id >= 0 ? static_cast<engine::TokenId>(c.eos_token_id) : 2);
  }
  sv.reply.end_of_turn = sv.stop_ids;
  sv.thinking.temperature = m.generation.has_temperature ? static_cast<float>(m.generation.temperature) : 1.0f;
  sv.thinking.top_p = m.generation.has_top_p ? static_cast<float>(m.generation.top_p) : 1.0f;
  sv.thinking.min_p = m.generation.min_p.has_value() ? static_cast<float>(*m.generation.min_p) : 0.005f;
  sv.plain = sv.thinking;
  return Description{std::move(s), std::move(sv)};
}

}  // namespace

Family nemochonk_moe_family(Qwen3BlockOptions o) {
  Family f;
  f.id = kId;
  f.describe = describe_nemochonk_moe;

  f.create = [o](backend::Device& device, const OpenModel& om, const CreateOptions& options) -> Result<lm::LmModel> {
    if (!o.attention) return unimplemented("nemochonk_moe: no attention kernels");
    TS_ASSIGN_OR_RETURN(Description desc, describe_nemochonk_moe(om.model, options));
    const ModelSpec& s = desc.spec;
    TS_ASSIGN_OR_RETURN(std::unique_ptr<lm::Attention> attention, o.attention());
    const std::vector<int32_t> ban =
        desc.serve.reply.think_open >= 0 ? std::vector<int32_t>{desc.serve.reply.think_open} : std::vector<int32_t>{};
    TS_ASSIGN_OR_RETURN(std::unique_ptr<lm::BlockSampler> sampler, lm::BlockSampler::create(s.sample_rows, ban));

    const weights::NemoChonkConfig& nc = om.model.nemochonk;
    const TensorList& tl = om.folder.tensors();
    const TensorPlan& plan = om.model.plan;
    TS_ASSIGN_OR_RETURN(const PatternSummary ps, parse_layer_pattern(nc.hybrid_layer_pattern));

    NemoChonkModelData md;
    md.width = s.width;
    md.ffn_dim = s.ffn;
    md.num_residuals = static_cast<int>(nc.num_residuals);
    md.max_forget = static_cast<float>(nc.max_forget);
    md.rms_eps = s.rms_eps;
    md.embed_rows = s.embed_rows;
    md.sample_rows = s.sample_rows;
    md.head_rows = o.all_logits ? s.embed_rows : ((s.sample_rows + 15) / 16 * 16);
    if (md.head_rows > s.embed_rows) md.head_rows = s.embed_rows;

    md.num_experts = static_cast<int>(nc.num_experts);
    md.top_k = static_cast<int>(nc.num_experts_per_tok);
    md.routed_scale = static_cast<float>(nc.routed_scale);
    md.expert_hidden = static_cast<int>(nc.expert_hidden_dim);
    md.expert_latent = static_cast<int>(nc.expert_latent_dim);
    md.expert_latent_rms_norm = nc.expert_latent_rms_norm;
    md.num_shared_experts = static_cast<int>(nc.num_shared_experts);
    md.shared_h = md.expert_hidden * md.num_shared_experts;
    md.sq_relu_clamp = static_cast<float>(nc.squared_relu_tanh_clamp_scale);
    const std::optional<int> env_host_layers = get_env_optional_nonneg_int("TS_NEMOCHONK_HOST_MOE_LAYERS");
    const std::optional<int> env_host_cache_mb = get_env_optional_nonneg_int("TS_NEMOCHONK_HOST_MOE_CACHE_MB");
    md.host_moe_layers = env_host_layers.has_value() ? std::min(*env_host_layers, ps.n_moe) : 0;
    md.host_moe_cache_mb = env_host_cache_mb.value_or(0);

    const int gdp_n_qk_heads = static_cast<int>(nc.gdp_n_qk_heads);
    md.gdp_n_v_heads = static_cast<int>(nc.gdp_n_v_heads);
    md.gdp_qk_head_dim = static_cast<int>(nc.gdp_qk_head_dim);
    md.gdp_v_head_dim = static_cast<int>(nc.gdp_v_head_dim);
    md.gdp_conv_kernel = static_cast<int>(nc.gdp_conv_kernel_size);
    md.gdp_num_householder = static_cast<int>(nc.gdp_num_householder);
    md.gdp_q_dim = gdp_n_qk_heads * md.gdp_qk_head_dim;
    md.gdp_k_dim = gdp_n_qk_heads * md.gdp_num_householder * md.gdp_qk_head_dim;
    md.gdp_v_dim = md.gdp_n_v_heads * md.gdp_num_householder * md.gdp_v_head_dim;
    md.gdp_o_dim = md.gdp_n_v_heads * md.gdp_v_head_dim;
    md.gdp_beta_dim = md.gdp_n_v_heads * md.gdp_num_householder;
    md.n_gdp_layers = ps.n_gdp;
    md.gdp_state = compute_gdp_state_layout(nc);

    md.mtp_depth = static_cast<int>(nc.mtp_depth > 0 ? nc.mtp_depth : 3);
    md.dsa_topk = static_cast<int>(nc.dsa_topk > 0 ? nc.dsa_topk : 2048);
    md.dsa_n_heads = static_cast<int>(nc.dsa_n_heads > 0 ? nc.dsa_n_heads : 4);
    md.dsa_head_dim = static_cast<int>(nc.dsa_head_dim > 0 ? nc.dsa_head_dim : 128);
    md.dsa_norm_eps = static_cast<float>(nc.dsa_norm_eps > 0.0 ? nc.dsa_norm_eps : 1e-6);
    md.total_kv_layers = s.state.kv.layers;
    md.image_token_id = static_cast<int>(nc.vision_image_token_id);
    md.state = s.state;

    md.attention.heads = s.heads;
    md.attention.kv_heads = s.kv_heads;
    md.attention.head_dim = s.head_dim;
    md.attention.norm_eps = s.rms_eps;
    md.attention.norm_gain_bias = 0.0f;
    md.attention.rope_theta = s.rope_theta;
    md.attention.rope_dims = s.rope_dims;
    md.attention.score_scale = s.score_scale;

    const int q_dim = s.heads * s.head_dim;
    const int raw_kv_dim = static_cast<int>(om.model.config.num_key_value_heads) * s.head_dim;
    const bool dup_mqa_kv = (om.model.config.num_key_value_heads == 1 && s.kv_heads == 2);

    // 1. Upload tok_embeddings, norm.weight, output.weight via lm::upload_plan().
    // Keep tok_embeddings on GPU by default even on unified-memory Apple Silicon so MetalGraph and
    // zero-sync speculative decoding (mtp_draft / mtp_sync_kv) stay enabled; opt in to host-RAM
    // tok_embeddings via TS_NEMOCHONK_HOST_EMBED=1 if needed.
    const weights::PlanItem* orig_emb_item = plan.find(TensorRole::kEmbedding, -1, TensorPart::kValues);
    const weights::PlanItem* orig_norm_item = plan.find(TensorRole::kFinalNorm, -1, TensorPart::kValues);
    if (!orig_emb_item || !orig_emb_item->src || !orig_norm_item || !orig_norm_item->src)
      return internal_error("nemochonk: plan missing tok_embeddings or norm.weight");

    const std::optional<int> env_host_embed = get_env_optional_nonneg_int("TS_NEMOCHONK_HOST_EMBED");
    const backend::DeviceInfo& embed_dinfo = device.info();
    bool want_host_embed = env_host_embed.has_value() ? (*env_host_embed != 0) : false;
    if (want_host_embed && om.model.tied_head) want_host_embed = false;
    if (want_host_embed && !embed_dinfo.integrated) {
      if (env_host_embed.has_value()) {
        TS_LOG_WARN("%s: TS_NEMOCHONK_HOST_EMBED=1 ignored on non-unified-memory device '%s'", s.name.c_str(),
                    embed_dinfo.name.c_str());
      }
      want_host_embed = false;
    }

    weights::TensorPlan filtered_plan;
    const weights::TensorPlan* active_plan = &plan;
#if defined(TWOSTROKE_HAVE_METAL) || defined(TWOSTROKE_HAVE_CUDA)
    const weights::PlanItem* orig_head_item = plan.find(TensorRole::kHead, -1, TensorPart::kValues);
    bool want_split_q8_head =
        (!om.model.tied_head && orig_head_item && orig_head_item->src && orig_head_item->src->data &&
         orig_head_item->src->dtype == StDType::kU8 && orig_head_item->src->shape.size() == 3 &&
         orig_head_item->src->shape[2] == 34 && (s.width & 31) == 0);
    if (const char* env_sq8 = std::getenv("TS_NEMOCHONK_HEAD_Q8_SPLIT"); env_sq8 && *env_sq8) {
      if (env_sq8[0] == '0' && env_sq8[1] == '\0') want_split_q8_head = false;
    }
    if (want_host_embed || want_split_q8_head) {
      for (const weights::PlanItem& item : plan.items) {
        if (want_host_embed && item.role == TensorRole::kEmbedding) continue;
        if (want_split_q8_head && item.role == TensorRole::kHead && item.part == TensorPart::kValues) continue;
        TS_RETURN_IF_ERROR(filtered_plan.add(item.src, item.role, item.layer, item.part));
      }
      if (!filtered_plan.items.empty()) {
        active_plan = &filtered_plan;
      } else {
        want_host_embed = false;
        want_split_q8_head = false;
      }
    }
#else
    if (want_host_embed) {
      for (const weights::PlanItem& item : plan.items) {
        if (item.role == TensorRole::kEmbedding) continue;
        TS_RETURN_IF_ERROR(filtered_plan.add(item.src, item.role, item.layer, item.part));
      }
      if (!filtered_plan.items.empty()) {
        active_plan = &filtered_plan;
      } else {
        want_host_embed = false;
      }
    }
#endif

    backend::Buffer plan_image;
    lm::UploadStats plan_stats;
    {
      TS_ASSIGN_OR_RETURN(std::unique_ptr<backend::Stream> stream, device.create_stream());
      TS_RETURN_IF_ERROR(
          lm::upload_plan(*active_plan, device, *stream, &plan_image, o.upload, &plan_stats).with_context(s.name + " plan"));
    }
    const uint8_t* plan_base = plan_image.as<uint8_t>();

    // Automatic pinned host-RAM LRU expert tiering when TS_NEMOCHONK_HOST_MOE_LAYERS is not set.
    if (!env_host_layers.has_value() && ps.n_moe > 0) {
      const backend::DeviceInfo& dinfo = device.info();
      size_t free_vram = dinfo.free_memory;
      size_t total_vram = dinfo.total_memory;
      (void)device.memory_usage(&free_vram, &total_vram);

      // Estimate remaining GPU weight bytes if all MoE layers stay in VRAM.
      size_t vision_bytes = 0;
      size_t non_plan_text_bytes = 0;
      for (const StTensor* t : plan.skipped) {
        if (!t) continue;
        const std::string& nm = t->name;
        if (nm.compare(0, 15, "vision_encoder.") == 0 || nm.compare(0, 13, "patch_merger.") == 0 ||
            nm.compare(0, 24, "vision_language_adapter.") == 0 || nm == "pre_mm_projector_norm.weight") {
          if (nc.has_vision) vision_bytes += static_cast<size_t>(t->nbytes);
          continue;
        }
        if (nm.size() >= 14 && nm.compare(nm.size() - 14, 14, ".qscale_weight") == 0) continue;
        if (!options.spec_enabled && nm.compare(0, 4, "mtp_") == 0) continue;
        non_plan_text_bytes += static_cast<size_t>(t->nbytes);
      }

      const size_t expert_layer_bytes =
          static_cast<size_t>(md.num_experts) *
          (static_cast<size_t>(md.expert_hidden) * static_cast<size_t>(md.expert_latent / 2 + md.expert_latent / 32) +
           static_cast<size_t>(md.expert_latent) * static_cast<size_t>(md.expert_hidden / 2 + md.expert_hidden / 32));
      const size_t kv_scratch_headroom =
          std::min<size_t>(size_t{4} << 30, total_vram > 0 ? (total_vram / 6) : (size_t{4} << 30));
      const size_t reserved_headroom = kv_scratch_headroom + vision_bytes;
      const size_t vram_budget = (free_vram > reserved_headroom) ? (free_vram - reserved_headroom) : 0;

      if (!dinfo.integrated && free_vram > 0 && expert_layer_bytes > 0 && non_plan_text_bytes > vram_budget) {
        const size_t want_cache_bytes =
            env_host_cache_mb.has_value() ? (static_cast<size_t>(*env_host_cache_mb) << 20) : (size_t{2048} << 20);
        const size_t deficit = (non_plan_text_bytes + want_cache_bytes) - vram_budget;
        const int auto_layers = std::max(
            1, std::min(ps.n_moe, static_cast<int>((deficit + expert_layer_bytes - 1) / expert_layer_bytes)));
        md.host_moe_layers = auto_layers;
        const size_t offloaded_bytes = static_cast<size_t>(auto_layers) * expert_layer_bytes;
        const size_t gpu_after = (non_plan_text_bytes > offloaded_bytes) ? (non_plan_text_bytes - offloaded_bytes) : 0;
        const size_t rem_for_cache = (vram_budget > gpu_after) ? (vram_budget - gpu_after) : 0;
        if (!env_host_cache_mb.has_value()) {
          md.host_moe_cache_mb =
              (rem_for_cache >= (size_t{256} << 20)) ? std::min(2048, static_cast<int>(rem_for_cache >> 20)) : 0;
        }
        TS_LOG_INFO(
            "%s: auto host-moe tiering: VRAM free=%.2f GiB, budget=%.2f GiB, layers=%.2f GiB -> offloading %d/%d MoE "
            "layers (%.2f GiB host RAM) + %d MiB VRAM LRU cache",
            s.name.c_str(), static_cast<double>(free_vram) / (1024.0 * 1024.0 * 1024.0),
            static_cast<double>(vram_budget) / (1024.0 * 1024.0 * 1024.0),
            static_cast<double>(non_plan_text_bytes) / (1024.0 * 1024.0 * 1024.0), md.host_moe_layers, ps.n_moe,
            static_cast<double>(offloaded_bytes) / (1024.0 * 1024.0 * 1024.0), md.host_moe_cache_mb);
      }
    }

    NemoChonkImageBuilder ib(tl);
    NemoChonkImageBuilder host_ib(tl);

    const weights::PlanItem* emb_item = want_host_embed ? orig_emb_item
                                                        : active_plan->find(TensorRole::kEmbedding, -1, TensorPart::kValues);
    const weights::PlanItem* norm_item = active_plan->find(TensorRole::kFinalNorm, -1, TensorPart::kValues);
    if (!emb_item || !emb_item->src || !norm_item || !norm_item->src)
      return internal_error("nemochonk: plan missing tok_embeddings or norm.weight");

    bool emb_in_extra = false, norm_in_extra = false, head_in_extra = false;
    if (want_host_embed) {
      md.host_embedding = true;
      const StTensor* esrc = emb_item->src;
      if (esrc->dtype == StDType::kU8 && esrc->shape.size() == 3 && esrc->shape[2] == 34) {
        md.embedding_q8_0 = true;
        md.host_embedding_data.resize(static_cast<size_t>(esrc->nbytes));
        std::memcpy(md.host_embedding_data.data(), esrc->data, static_cast<size_t>(esrc->nbytes));
      } else if (esrc->dtype == StDType::kBF16) {
        md.host_embedding_data.resize(static_cast<size_t>(esrc->nbytes));
        std::memcpy(md.host_embedding_data.data(), esrc->data, static_cast<size_t>(esrc->nbytes));
      } else if (esrc->dtype == StDType::kF32) {
        const size_t cnt = static_cast<size_t>(esrc->nbytes) / sizeof(float);
        md.host_embedding_data.resize(cnt * sizeof(uint16_t));
        uint16_t* dst16 = reinterpret_cast<uint16_t*>(md.host_embedding_data.data());
        for (size_t i = 0; i < cnt; ++i) {
          float f = 0.0f;
          std::memcpy(&f, esrc->data + i * sizeof(float), sizeof(float));
          dst16[i] = f32_to_bf16(f);
        }
      } else {
        return unimplemented("nemochonk: unsupported host tok_embeddings dtype");
      }
      release_mmap_pages(esrc->data, static_cast<size_t>(esrc->nbytes));
      TS_LOG_INFO("%s: host-RAM tok_embeddings enabled (%.2f GiB %s kept off GPU VRAM)", s.name.c_str(),
                  static_cast<double>(md.host_embedding_data.size()) / (1024.0 * 1024.0 * 1024.0),
                  md.embedding_q8_0 ? "Q8_0" : "BF16");
    } else if (emb_item->src->dtype == StDType::kU8 && emb_item->src->shape.size() == 3 && emb_item->src->shape[2] == 34) {
      md.embedding_q8_0 = true;
      md.embedding = reinterpret_cast<const uint16_t*>(plan_base + emb_item->offset);
    } else if (emb_item->src->dtype == StDType::kBF16) {
      md.embedding = reinterpret_cast<const uint16_t*>(plan_base + emb_item->offset);
    } else {
      TS_ASSIGN_OR_RETURN(md.embedding, ib.add_bf16_vec("tok_embeddings.weight"));
      emb_in_extra = true;
    }
    if (norm_item->src->dtype == StDType::kBF16) {
      md.final_norm = reinterpret_cast<const uint16_t*>(plan_base + norm_item->offset);
    } else {
      TS_ASSIGN_OR_RETURN(md.final_norm, ib.add_bf16_vec("norm.weight"));
      norm_in_extra = true;
    }
    if (om.model.tied_head) {
      if (md.embedding_q8_0) {
        md.head_q8_0 = true;
        md.head_q8_0_data = reinterpret_cast<const uint8_t*>(md.embedding);
      } else {
        md.head.format = blocks::MatrixFormat::kBF16;
        md.head.n = s.embed_rows;
        md.head.k = s.width;
        md.head.data = md.embedding;
        head_in_extra = emb_in_extra;
      }
    } else {
#if defined(TWOSTROKE_HAVE_METAL) || defined(TWOSTROKE_HAVE_CUDA)
      if (want_split_q8_head) {
        const StTensor* hsrc = orig_head_item->src;
        const size_t n_rows = static_cast<size_t>(hsrc->shape[0]);
        const size_t n_blocks = static_cast<size_t>(hsrc->shape[1]);
        const size_t k_dim = n_blocks * 32u;
        const size_t codes_bytes = n_rows * k_dim;
        const size_t scales_off = up256(codes_bytes);
        const size_t scales_bytes = n_rows * n_blocks * sizeof(uint16_t);
        TS_ASSIGN_OR_RETURN(md.head_q8_0_split_buf, device.alloc(scales_off + scales_bytes));
        TS_ASSIGN_OR_RETURN(std::unique_ptr<backend::Stream> hstream, device.create_stream());
        uint8_t* dst_base = md.head_q8_0_split_buf.as<uint8_t>();
        uint8_t* dst_codes = dst_base;
        uint8_t* dst_scales = dst_base + scales_off;
        constexpr size_t kChunkRows = 4096u;
        std::vector<int8_t> stage_codes(std::min(n_rows, kChunkRows) * k_dim);
        std::vector<uint16_t> stage_scales(std::min(n_rows, kChunkRows) * n_blocks);
        const size_t src_row_bytes = n_blocks * 34u;
        for (size_t r0 = 0; r0 < n_rows; r0 += kChunkRows) {
          const size_t nr = std::min(kChunkRows, n_rows - r0);
          for (size_t r = 0; r < nr; ++r) {
            const uint8_t* srow = hsrc->data + (r0 + r) * src_row_bytes;
            int8_t* dc = stage_codes.data() + r * k_dim;
            uint16_t* ds = stage_scales.data() + r * n_blocks;
            for (size_t b = 0; b < n_blocks; ++b) {
              const uint8_t* blk = srow + b * 34u;
              std::memcpy(ds + b, blk, sizeof(uint16_t));
              std::memcpy(dc + b * 32u, blk + 2u, 32u);
            }
          }
          TS_RETURN_IF_ERROR(
              device.copy_to_device_async(md.head_q8_0_split_buf, r0 * k_dim, stage_codes.data(), nr * k_dim, *hstream));
          TS_RETURN_IF_ERROR(device.copy_to_device_async(
              md.head_q8_0_split_buf, scales_off + r0 * n_blocks * sizeof(uint16_t), stage_scales.data(),
              nr * n_blocks * sizeof(uint16_t), *hstream));
          TS_RETURN_IF_ERROR(hstream->synchronize());
        }
        release_mmap_pages(hsrc->data, static_cast<size_t>(hsrc->nbytes));
        md.head_q8_0 = true;
        md.head_q8_0_codes = reinterpret_cast<const int8_t*>(dst_codes);
        md.head_q8_0_scales = reinterpret_cast<const uint16_t*>(dst_scales);
        TS_LOG_INFO("%s: 16B-aligned split Q8_0 lm_head enabled (%.2f GiB, zero extra VRAM)", s.name.c_str(),
                    static_cast<double>(scales_off + scales_bytes) / (1024.0 * 1024.0 * 1024.0));
      } else
#endif
      {
      const weights::PlanItem* head_item = active_plan->find(TensorRole::kHead, -1, TensorPart::kValues);
      if (!head_item || !head_item->src) return internal_error("nemochonk: plan missing output.weight");
      if (head_item->src->dtype == StDType::kU8 && head_item->src->shape.size() == 3 && head_item->src->shape[2] == 34) {
        md.head_q8_0 = true;
        md.head_q8_0_data = plan_base + head_item->offset;
      } else if (head_item->src->dtype == StDType::kBF16) {
        md.head.format = blocks::MatrixFormat::kBF16;
        md.head.n = s.embed_rows;
        md.head.k = s.width;
        md.head.data = plan_base + head_item->offset;
      } else if (head_item->src->dtype == StDType::kF8E4M3) {
        const weights::PlanItem* head_sc = active_plan->find(TensorRole::kHead, -1, TensorPart::kScales);
        if (head_sc && head_sc->src && head_sc->src->dtype == StDType::kF32 && !head_sc->src->shape.empty()) {
          md.head.format = blocks::MatrixFormat::kFP8;
          md.head.n = s.embed_rows;
          md.head.k = s.width;
          md.head.data = plan_base + head_item->offset;
          md.head.scales = plan_base + head_sc->offset;
        } else {
          TS_ASSIGN_OR_RETURN(md.head, ib.add_linear("output", s.embed_rows, s.width));
          head_in_extra = true;
        }
      } else {
        TS_ASSIGN_OR_RETURN(md.head, ib.add_linear("output", s.embed_rows, s.width));
        head_in_extra = true;
      }
      }
    }

    // 2. Plan all remaining weights (wide residual, 44 physical layers, optional MTP).
#if defined(TWOSTROKE_HAVE_HIP)
    bool colmajor_sparse = (md.host_moe_layers == 0);
#elif defined(TWOSTROKE_HAVE_CUDA)
    bool colmajor_sparse =
        (md.host_moe_layers == 0) && (device.info().arch.find("121") != std::string::npos);
#else
    bool colmajor_sparse = false;
#endif
    if (const char* env_cm = std::getenv("TS_NEMOCHONK_COLMAJOR_SPARSE"); env_cm && *env_cm) {
      if (env_cm[0] == '0' && env_cm[1] == '\0') {
        colmajor_sparse = false;
      } else if (env_cm[0] == '1' && env_cm[1] == '\0') {
        colmajor_sparse = true;
      }
    }
#if !defined(TWOSTROKE_HAVE_HIP) && !defined(TWOSTROKE_HAVE_CUDA) && !defined(TWOSTROKE_HAVE_METAL)
    colmajor_sparse = false;
#endif
    size_t colmajor_w2_bytes = 0;

#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA) || defined(TWOSTROKE_HAVE_METAL)
    bool mxfp4_w2_colmajor = (md.host_moe_layers == 0);
    if (const char* env_w2cm = std::getenv("TS_NEMOCHONK_W2_COLMAJOR"); env_w2cm && *env_w2cm) {
      if (env_w2cm[0] == '0' && env_w2cm[1] == '\0') {
        mxfp4_w2_colmajor = false;
      } else if (env_w2cm[0] == '1' && env_w2cm[1] == '\0') {
        mxfp4_w2_colmajor = true;
      }
    }
    if ((md.expert_latent % 32) != 0 || (md.expert_hidden % 32) != 0) {
      mxfp4_w2_colmajor = false;
    }
#else
    const bool mxfp4_w2_colmajor = false;
#endif

    TS_ASSIGN_OR_RETURN(md.final_read_logit, ib.add_bf16_vec("wide_residual_readout.read_logit"));

    auto load_gdp = [&](const std::string& p, GdpWeights* g) -> Status {
      TS_ASSIGN_OR_RETURN(g->attn_norm, ib.add_bf16_vec(p + "attention_norm.weight"));
      const std::string wq_base = p + "attention.wq";
      const std::string wk_base = p + "attention.wk";
      const std::string wv_base = p + "attention.wv";
      const std::string wg_base = p + "attention.wo_gate";
      const std::string wa_base = p + "attention.w_decay";
      const std::string wb_base = p + "attention.w_beta";
      if (ib.can_stack_linears({wq_base, wk_base, wv_base, wg_base, wa_base, wb_base})) {
        TS_ASSIGN_OR_RETURN(
            g->qkvg, ib.add_stacked_linears({{wq_base, md.gdp_q_dim},
                                             {wk_base, md.gdp_k_dim},
                                             {wv_base, md.gdp_v_dim},
                                             {wg_base, md.gdp_o_dim},
                                             {wa_base, md.gdp_n_v_heads},
                                             {wb_base, md.gdp_beta_dim}},
                                            md.width));
        g->ab_stacked_in_qkvg = true;
      } else {
        TS_ASSIGN_OR_RETURN(g->qkvg, ib.add_stacked_linears({{wq_base, md.gdp_q_dim},
                                                             {wk_base, md.gdp_k_dim},
                                                             {wv_base, md.gdp_v_dim},
                                                             {wg_base, md.gdp_o_dim}},
                                                            md.width));
        TS_ASSIGN_OR_RETURN(g->ab,
                            ib.add_stacked_linears({{wa_base, md.gdp_n_v_heads}, {wb_base, md.gdp_beta_dim}}, md.width));
        g->ab_stacked_in_qkvg = false;
      }
      TS_ASSIGN_OR_RETURN(g->wo, ib.add_linear(p + "attention.wo", md.width, md.gdp_o_dim));
      TS_ASSIGN_OR_RETURN(g->qkv_conv1d,
                          ib.add_stacked_bf16_vecs({p + "attention.q_conv1d.weight", p + "attention.k_conv1d.weight",
                                                    p + "attention.v_conv1d.weight"}));
      TS_ASSIGN_OR_RETURN(g->a_log, ib.add_bf16_vec(p + "attention.decay.A_log"));
      TS_ASSIGN_OR_RETURN(g->dt_bias, ib.add_bf16_vec(p + "attention.decay.dt_bias"));
      TS_ASSIGN_OR_RETURN(g->o_norm, ib.add_bf16_vec(p + "attention.o_norm.weight"));
      return Status::ok();
    };

    auto load_mqa = [&](const std::string& p, MqaWeights* mq) -> Status {
      TS_ASSIGN_OR_RETURN(mq->attn_norm, ib.add_bf16_vec(p + "attention_norm.weight"));
      std::vector<std::pair<std::string, int>> qkv_parts;
      qkv_parts.push_back({p + "attention.wq", q_dim});
      qkv_parts.push_back({p + "attention.wk", raw_kv_dim});
      if (dup_mqa_kv) qkv_parts.push_back({p + "attention.wk", raw_kv_dim});
      qkv_parts.push_back({p + "attention.wv", raw_kv_dim});
      if (dup_mqa_kv) qkv_parts.push_back({p + "attention.wv", raw_kv_dim});
      TS_ASSIGN_OR_RETURN(mq->qkv, ib.add_stacked_linears(qkv_parts, md.width));
      TS_ASSIGN_OR_RETURN(mq->wo, ib.add_linear(p + "attention.wo", md.width, q_dim));
      if (tl.find(p + "attention.indexer.wq_b.weight")) {
        TS_ASSIGN_OR_RETURN(mq->dsa.q_input_norm_w, ib.add_bf16_vec(p + "attention.indexer.q_input_norm.weight"));
        TS_ASSIGN_OR_RETURN(mq->dsa.q_input_norm_b, ib.add_bf16_vec(p + "attention.indexer.q_input_norm.bias"));
        TS_ASSIGN_OR_RETURN(mq->dsa.k_norm_w, ib.add_bf16_vec(p + "attention.indexer.k_norm.weight"));
        TS_ASSIGN_OR_RETURN(mq->dsa.k_norm_b, ib.add_bf16_vec(p + "attention.indexer.k_norm.bias"));
        TS_ASSIGN_OR_RETURN(mq->dsa.wq_b,
                            ib.add_linear(p + "attention.indexer.wq_b", md.dsa_n_heads * md.dsa_head_dim, md.width));
        TS_ASSIGN_OR_RETURN(mq->dsa.wk, ib.add_linear(p + "attention.indexer.wk", md.dsa_head_dim, md.width));
        TS_ASSIGN_OR_RETURN(mq->dsa.weights_proj,
                            ib.add_linear(p + "attention.indexer.weights_proj", md.dsa_n_heads, md.width));
        mq->dsa.present = true;
        md.has_dsa = true;
      }
      return Status::ok();
    };

    auto load_moe = [&](const std::string& p, bool wide_residual, bool offload_to_host, int host_layer_id,
                        MoeWeights* moe) -> Status {
      TS_ASSIGN_OR_RETURN(moe->ffn_norm, ib.add_bf16_vec(p + "ffn_norm.weight"));
      TS_ASSIGN_OR_RETURN(moe->shortcut_moe_pre_norm, ib.add_bf16_vec(p + "shortcut_moe_pre_norm.weight"));
      if (wide_residual) {
        TS_ASSIGN_OR_RETURN(moe->shortcut_moe_read_logit, ib.add_bf16_vec(p + "shortcut_moe_reader.read_logit"));
      }
      if (ib.can_stack_linears({p + "gate", p + "routed_expert_down_proj"})) {
        TS_ASSIGN_OR_RETURN(
            moe->gate,
            ib.add_stacked_linears({{p + "gate", md.num_experts}, {p + "routed_expert_down_proj", md.expert_latent}},
                                   md.width));
        moe->gate_down_stacked = true;
      } else {
        TS_ASSIGN_OR_RETURN(moe->gate, ib.add_linear(p + "gate", md.num_experts, md.width));
        TS_ASSIGN_OR_RETURN(moe->routed_down,
                            ib.add_linear(p + "routed_expert_down_proj", md.expert_latent, md.width));
        moe->gate_down_stacked = false;
      }
      TS_ASSIGN_OR_RETURN(moe->router_biases, ib.add_f32_vec(p + "router_biases"));
      if (md.expert_latent_rms_norm) {
        TS_ASSIGN_OR_RETURN(moe->routed_norm, ib.add_bf16_vec(p + "routed_expert_norm.weight"));
      }
      TS_ASSIGN_OR_RETURN(moe->routed_up, ib.add_linear(p + "routed_expert_up_proj", md.width, md.expert_latent));
      if (md.num_shared_experts > 0) {
        TS_ASSIGN_OR_RETURN(moe->shared_w1, ib.add_linear(p + "shared_experts.w1", md.shared_h, md.width));
        TS_ASSIGN_OR_RETURN(moe->shared_w2, ib.add_linear(p + "shared_experts.w2", md.width, md.shared_h));
        if (colmajor_sparse) {
          TS_ASSIGN_OR_RETURN(moe->shared_w2_col,
                              ib.add_colmajor_fp8_sidecar(p + "shared_experts.w2", moe->shared_w2, &colmajor_w2_bytes));
          if (moe->shared_w2_col) md.has_colmajor_w2 = true;
        }
      }
      moe->host_offloaded = offload_to_host;
      moe->host_layer_id = offload_to_host ? host_layer_id : -1;
      NemoChonkImageBuilder& exp_ib = offload_to_host ? host_ib : ib;
      TS_RETURN_IF_ERROR(exp_ib.add_mxfp4_experts(p, md.num_experts, md.expert_hidden, md.expert_latent, "w1",
                                                  &moe->w1_u8, &moe->w1_scale_u8));
      TS_RETURN_IF_ERROR(exp_ib.add_mxfp4_experts(p, md.num_experts, md.expert_latent, md.expert_hidden, "w2",
                                                  &moe->w2_u8, &moe->w2_scale_u8));
      return Status::ok();
    };

    md.layers.reserve(ps.layers.size());
    int moe_ordinal = 0;
    int host_layer_counter = 0;
    for (const ParsedLayer& pl : ps.layers) {
      NemoLayer ly;
      ly.kind = pl.kind;
      ly.sub_index = pl.sub_index;
      const std::string p = "layers." + std::to_string(pl.layer_idx) + ".";

      switch (pl.kind) {
        case NemoLayerKind::kGdpOnly:
          TS_RETURN_IF_ERROR(ib.add_wide_conn(p + "attention_connection", &ly.attn_conn));
          TS_RETURN_IF_ERROR(load_gdp(p, &ly.gdp));
          break;
        case NemoLayerKind::kDenseFfn: {
          TS_RETURN_IF_ERROR(ib.add_wide_conn(p + "ffn_connection", &ly.ffn_conn));
          TS_ASSIGN_OR_RETURN(ly.dense_ffn_norm, ib.add_bf16_vec(p + "ffn_norm.weight"));
          TS_ASSIGN_OR_RETURN(ly.dense_w1, ib.add_linear(p + "ffn.ffn.w1", md.ffn_dim, md.width));
          TS_ASSIGN_OR_RETURN(ly.dense_w2, ib.add_linear(p + "ffn.ffn.w2", md.width, md.ffn_dim));
          if (colmajor_sparse) {
            TS_ASSIGN_OR_RETURN(ly.dense_w2_col,
                                ib.add_colmajor_fp8_sidecar(p + "ffn.ffn.w2", ly.dense_w2, &colmajor_w2_bytes));
            if (ly.dense_w2_col) md.has_colmajor_w2 = true;
          }
          break;
        }
        case NemoLayerKind::kAttnOnly:
          TS_RETURN_IF_ERROR(ib.add_wide_conn(p + "attention_connection", &ly.attn_conn));
          TS_RETURN_IF_ERROR(load_mqa(p, &ly.mqa));
          break;
        case NemoLayerKind::kAttnMoe: {
          const bool offload = (md.host_moe_layers > 0) && (moe_ordinal >= ps.n_moe - md.host_moe_layers);
          const int h_id = offload ? host_layer_counter++ : -1;
          ++moe_ordinal;
          TS_RETURN_IF_ERROR(ib.add_wide_conn(p + "attention_connection", &ly.attn_conn));
          TS_RETURN_IF_ERROR(load_mqa(p, &ly.mqa));
          TS_RETURN_IF_ERROR(ib.add_wide_conn(p + "ffn_connection", &ly.ffn_conn));
          TS_RETURN_IF_ERROR(load_moe(p, true, offload, h_id, &ly.moe));
          break;
        }
        case NemoLayerKind::kGdpMoe: {
          const bool offload = (md.host_moe_layers > 0) && (moe_ordinal >= ps.n_moe - md.host_moe_layers);
          const int h_id = offload ? host_layer_counter++ : -1;
          ++moe_ordinal;
          TS_RETURN_IF_ERROR(ib.add_wide_conn(p + "attention_connection", &ly.attn_conn));
          TS_RETURN_IF_ERROR(load_gdp(p, &ly.gdp));
          TS_RETURN_IF_ERROR(ib.add_wide_conn(p + "ffn_connection", &ly.ffn_conn));
          TS_RETURN_IF_ERROR(load_moe(p, true, offload, h_id, &ly.moe));
          break;
        }
      }
      md.layers.push_back(ly);
    }

    const bool use_mtp = options.spec_enabled && nc.has_mtp;
    if (use_mtp) {
      md.mtp.present = true;
      md.mtp.kv_layer_idx = ps.n_kv;
      md.mtp.is_moe = nc.mtp_is_moe;
      TS_ASSIGN_OR_RETURN(md.mtp.norm_e, ib.add_bf16_vec("mtp_norm_e.weight"));
      TS_ASSIGN_OR_RETURN(md.mtp.norm_h, ib.add_bf16_vec("mtp_norm_h.weight"));
      TS_ASSIGN_OR_RETURN(md.mtp.linear, ib.add_linear("mtp_linear", md.width, 2 * md.width));
      TS_ASSIGN_OR_RETURN(md.mtp.norm, ib.add_bf16_vec("mtp_norm.weight"));
      TS_RETURN_IF_ERROR(load_mqa("mtp_layers.0.", &md.mtp.mqa));
      if (md.mtp.is_moe) {
        TS_RETURN_IF_ERROR(load_moe("mtp_layers.0.", false, false, -1, &md.mtp.moe));
      }
    }

    const std::string colmajor_log =
        (colmajor_w2_bytes > 0
             ? (", " + std::to_string(colmajor_w2_bytes / (size_t{1} << 20)) + " MiB colmajor W2")
             : std::string()) +
        ((mxfp4_w2_colmajor && ps.n_moe > md.host_moe_layers) ? ", colmajor MXFP4 W2" : "");
    md.gpu_weight_bytes = plan_stats.bytes + ib.total_bytes();
    TS_LOG_INFO("%s: uploading %.2f GiB GPU weights (plan %.2f GiB + layers %.2f GiB, %.2f GiB host-pinned MoE, "
                "%d GDP / %d MQA / %d dense, %.1f MiB GDP state/seq%s%s)",
                s.name.c_str(), static_cast<double>(plan_stats.bytes + ib.total_bytes()) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(plan_stats.bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(ib.total_bytes()) / (1024.0 * 1024.0 * 1024.0),
                host_ib.empty() ? 0.0 : static_cast<double>(host_ib.total_bytes()) / (1024.0 * 1024.0 * 1024.0),
                ps.n_gdp, ps.n_kv, ps.n_dense,
                static_cast<double>(s.state.fixed.bytes_per_seq) / (1024.0 * 1024.0),
                colmajor_log.c_str(),
                use_mtp ? ", MTP depth=3" : "");

    UploadedImage extra_image;
    backend::Buffer host_moe_image;
    std::unique_ptr<blocks::PixtralVisionEncoder> vision;
    {
      TS_ASSIGN_OR_RETURN(std::unique_ptr<backend::Stream> stream, device.create_stream());
      TS_ASSIGN_OR_RETURN(extra_image, ib.upload(device, *stream));
      if (!host_ib.empty()) {
        TS_ASSIGN_OR_RETURN(host_moe_image, host_ib.upload_host_pinned(device));
      }

      if (nc.has_vision && options.vision_enabled) {
        const backend::DeviceInfo& vis_dinfo = device.info();
        const char* env_vis = std::getenv("TS_NEMOCHONK_VISION");
        const bool force_vision = (env_vis && env_vis[0] == '1' && env_vis[1] == '\0');
        const bool skip_tight_vision =
            (vis_dinfo.arch.rfind("apple", 0) == 0 && vis_dinfo.integrated &&
             vis_dinfo.total_memory < (size_t{64} << 30) && !force_vision);
        if (skip_tight_vision) {
          TS_LOG_INFO("%s: skipping eager Pixtral vision encoder on tight-VRAM unified GPU "
                      "(saves ~0.80 GiB; set TS_NEMOCHONK_VISION=1 to enable)",
                      s.name.c_str());
        } else {
          blocks::PixtralVisionConfig vcfg;
          vcfg.hidden_size = static_cast<int>(nc.vision_hidden_size);
          vcfg.intermediate_size = static_cast<int>(nc.vision_intermediate_size);
          vcfg.num_layers = static_cast<int>(nc.vision_num_layers);
          vcfg.num_heads = static_cast<int>(nc.vision_num_heads);
          vcfg.patch_size = static_cast<int>(nc.vision_patch_size);
          vcfg.max_image_size = static_cast<int>(nc.vision_image_size);
          vcfg.spatial_merge_size = static_cast<int>(nc.vision_spatial_merge_size);
          vcfg.rope_theta = static_cast<float>(nc.vision_rope_theta);
          vcfg.norm_eps = static_cast<float>(s.rms_eps);
          vcfg.out_dim = s.width;
          auto vr = blocks::PixtralVisionEncoder::create(device, *stream, tl, vcfg);
          if (vr.is_ok()) {
            vision = std::move(*vr);
            TS_LOG_INFO("%s: loaded Pixtral vision encoder (%d ViT layers, patch=%d, merge=%d)", s.name.c_str(),
                        vcfg.num_layers, vcfg.patch_size, vcfg.spatial_merge_size);
          } else {
            TS_LOG_WARN("%s: vision encoder skipped (%s); serving text only", s.name.c_str(),
                        vr.status().message().c_str());
          }
        }
      }
    }

    // 3. Rebase all device pointers in extra_image (and host-pinned pointers in host_moe_image).
    const UploadedImage& extra_base = extra_image;
    const uint8_t* host_base = host_moe_image.as<uint8_t>();
    if (emb_in_extra) md.embedding = rebase_ptr(extra_base, md.embedding);
    if (norm_in_extra) md.final_norm = rebase_ptr(extra_base, md.final_norm);
    if (head_in_extra) rebase_matrix(extra_base, md.head);
    md.final_read_logit = rebase_ptr(extra_base, md.final_read_logit);

    for (NemoLayer& ly : md.layers) {
      switch (ly.kind) {
        case NemoLayerKind::kGdpOnly:
          rebase_wide_conn(extra_base, ly.attn_conn);
          rebase_gdp(extra_base, ly.gdp);
          break;
        case NemoLayerKind::kDenseFfn:
          rebase_wide_conn(extra_base, ly.ffn_conn);
          ly.dense_ffn_norm = rebase_ptr(extra_base, ly.dense_ffn_norm);
          rebase_matrix(extra_base, ly.dense_w1);
          rebase_matrix(extra_base, ly.dense_w2);
          ly.dense_w2_col = rebase_ptr(extra_base, ly.dense_w2_col);
          break;
        case NemoLayerKind::kAttnOnly:
          rebase_wide_conn(extra_base, ly.attn_conn);
          rebase_mqa(extra_base, ly.mqa);
          break;
        case NemoLayerKind::kAttnMoe:
          rebase_wide_conn(extra_base, ly.attn_conn);
          rebase_mqa(extra_base, ly.mqa);
          rebase_wide_conn(extra_base, ly.ffn_conn);
          rebase_moe(extra_base, host_base, ly.moe);
          break;
        case NemoLayerKind::kGdpMoe:
          rebase_wide_conn(extra_base, ly.attn_conn);
          rebase_gdp(extra_base, ly.gdp);
          rebase_wide_conn(extra_base, ly.ffn_conn);
          rebase_moe(extra_base, host_base, ly.moe);
          break;
      }
    }

    if (md.mtp.present) {
      md.mtp.norm_e = rebase_ptr(extra_base, md.mtp.norm_e);
      md.mtp.norm_h = rebase_ptr(extra_base, md.mtp.norm_h);
      rebase_matrix(extra_base, md.mtp.linear);
      md.mtp.norm = rebase_ptr(extra_base, md.mtp.norm);
      rebase_mqa(extra_base, md.mtp.mqa);
      if (md.mtp.is_moe) rebase_moe(extra_base, host_base, md.mtp.moe);
    }

#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA) || defined(TWOSTROKE_HAVE_METAL)
    if (mxfp4_w2_colmajor) {
      TS_ASSIGN_OR_RETURN(std::unique_ptr<backend::Stream> repack_stream, device.create_stream());
      auto repack_moe = [&](MoeWeights& moe) -> Status {
        if (moe.host_offloaded || !moe.w2_u8 || !moe.w2_scale_u8) return Status::ok();
        TS_RETURN_IF_ERROR(blocks::nemochonk_mxfp4_repack_w2_colmajor(
            *repack_stream, const_cast<uint8_t*>(moe.w2_u8), const_cast<uint8_t*>(moe.w2_scale_u8),
            md.num_experts, md.expert_latent, md.expert_hidden));
        moe.w2_colmajor = true;
        return Status::ok();
      };
      for (NemoLayer& ly : md.layers) {
        if (ly.kind == NemoLayerKind::kAttnMoe || ly.kind == NemoLayerKind::kGdpMoe) {
          TS_RETURN_IF_ERROR(repack_moe(ly.moe));
        }
      }
      if (md.mtp.present && md.mtp.is_moe) {
        TS_RETURN_IF_ERROR(repack_moe(md.mtp.moe));
      }
    }
#endif

    PowerbandNgram powerband_ngram;
    TS_RETURN_IF_ERROR(powerband_ngram.load(tl, s.width, options.ngram_offload, options.powerband.ngram));

    lm::LmModel m;
    m.id = s.name;
    m.max_context = s.max_context;
    m.prefill_chunk = s.prefill_chunk;
    m.max_prefill_chunk = attention->max_prefill_tokens();
    m.kv_auto_limit = s.kv_auto_limit;
    m.forward = std::make_unique<NemoChonkMoeForward>(std::move(md), std::move(plan_image), std::move(extra_image),
                                                      std::move(host_moe_image), std::move(attention),
                                                      std::move(vision), std::move(powerband_ngram));
    m.sampler = std::move(sampler);
    m.ops = std::make_unique<lm::BlockOps>();
    return m;
  };
  return f;
}

}  // namespace family
}  // namespace ts
