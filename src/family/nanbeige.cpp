// Nanbeige4.3-3B looped-Transformer family recipe and ForwardModel.
// Supports Q6_g128 (imatrix) / Q8G / BF16 layer projections, Q8G / BF16 lm_head, host-mmap BF16 embed_tokens
// (0 VRAM), 22 physical layers x num_loops (2 -> 44 effective layers & 44 KV cache layers) with model.norm
// after every loop, turbo4 / 8 GB unified-memory sizing, and optional bundled DFlash2 block drafter (--spec).
#include "family/nanbeige.h"

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "blocks/dspark_ops.h"
#include "blocks/gdn.h"
#include "blocks/linear.h"
#include "blocks/mlp.h"
#include "blocks/norm.h"
#include "core/log.h"
#include "kernels/dense/dense.h"
#include "lm/attention.h"
#include "lm/block_ops.h"
#include "lm/block_sampler.h"
#include "lm/kv_type.h"
#include "lm/step_blocks.h"
#include "spec_decode/dflash2.h"
#include "weights/model_source.h"
#include "weights/sw2.h"

namespace ts {
namespace family {

namespace {

using weights::StDType;
using weights::StTensor;
using weights::TensorList;

constexpr const char* kId = "nanbeige";
constexpr int kDefaultNumLoops = 2;
constexpr int kDflash2BlockSize = 8;
constexpr int32_t kDflash2MaskTokenId = 166143;
constexpr int kDflash2NumCaptures = 5;
constexpr std::array<int, kDflash2NumCaptures> kDflash2TargetLayers = {1, 10, 22, 32, 40};
constexpr size_t kKvAutoLimit = size_t{4} << 30;
constexpr size_t kSmallDeviceBytes = size_t{10} << 30;  // 8 GB unified-memory Macs (e.g. MacBook Neo)
constexpr size_t kSmallDeviceKvLimit = size_t{2} << 30;

inline int up64(int n) { return (n + 63) / 64 * 64; }
inline size_t up256(size_t n) { return (n + 255) / 256 * 256; }

void madvise_range(const uint8_t* ptr, size_t nbytes, int advice) {
  if (!ptr || nbytes == 0) return;
  const long ps = ::sysconf(_SC_PAGESIZE);
  if (ps <= 0) return;
  const uintptr_t pmask = static_cast<uintptr_t>(ps) - 1;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  const uintptr_t aligned = addr & ~pmask;
  const size_t len = static_cast<size_t>((addr + nbytes) - aligned);
  (void)::madvise(reinterpret_cast<void*>(aligned), len, advice);
}

inline uint16_t f32_to_bf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
  const uint32_t r = 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>((u + r) >> 16);
}

template <typename T>
const T* rebase_ptr(const uint8_t* base, const T* p) {
  if (!p) return nullptr;
  return reinterpret_cast<const T*>(base + reinterpret_cast<uintptr_t>(p));
}

int resolve_num_loops(const weights::HfModel& m) {
  if (m.loop.present && m.loop.loop_count >= 1) {
    return static_cast<int>(m.loop.loop_count);
  }
  return kDefaultNumLoops;
}

// ---- Unified Dense Matrix (Q6_g128 / Q8G via kernels::dense::gemv, BF16 via blocks::linear) ----

struct DenseMatrix {
  bool use_dense = false;  // true for kQ6 and kQ8; false for kBF16 (blocks::linear / blocks::swiglu)
  blocks::MatrixDesc mat;
  kernels::dense::DenseWeights dw;

  int n() const { return dw.n; }
  int k() const { return dw.k; }
  bool valid() const { return dw.data != nullptr; }

  void rebase(const uint8_t* base) {
    dw.data = rebase_ptr(base, dw.data);
    dw.scales = rebase_ptr(base, dw.scales);
    if (!use_dense) {
      mat.data = rebase_ptr(base, mat.data);
      mat.scales = rebase_ptr(base, mat.scales);
    }
  }
};

Status run_linear(backend::Stream& s, const DenseMatrix& w, const uint16_t* x, int ldx, int tokens, void* y,
                  kernels::dense::DType y_type, int ldy, const void* residual = nullptr, int ld_residual = 0) {
  if (w.use_dense) {
    kernels::dense::GemvArgs ga;
    ga.w = w.dw;
    ga.x = x;
    ga.x_type = kernels::dense::DType::kBF16;
    ga.ldx = ldx;
    ga.batch = tokens;
    ga.y = y;
    ga.y_type = y_type;
    ga.ldy = ldy;
    ga.ep.residual = residual;
    ga.ep.ld_aux = ld_residual;
    return kernels::dense::gemv(s, ga);
  }
  blocks::LinearArgs la;
  la.w = w.mat;
  la.x = x;
  la.ldx = ldx;
  la.tokens = tokens;
  la.y = y;
  la.y_type = y_type;
  la.ldy = ldy;
  la.residual = residual;
  la.ld_residual = ld_residual;
  return blocks::linear(s, la);
}

Status run_swiglu(backend::Stream& s, const DenseMatrix& gate, const DenseMatrix& up, const uint16_t* h, int ldh,
                  int tokens, uint16_t* y, int ldy) {
  if (gate.use_dense && up.use_dense) {
    const bool same_q8 =
        gate.dw.type == kernels::dense::WeightType::kQ8 && up.dw.type == kernels::dense::WeightType::kQ8;
    const bool same_q6 =
        gate.dw.type == kernels::dense::WeightType::kQ6 && up.dw.type == kernels::dense::WeightType::kQ6;
    if ((tokens == 1 && (same_q8 || same_q6)) || (tokens >= 2 && tokens <= 8 && same_q6)) {
      kernels::dense::GemvArgs ga;
      ga.w = gate.dw;
      ga.w_up = up.dw;
      ga.x = h;
      ga.x_type = kernels::dense::DType::kBF16;
      ga.ldx = ldh;
      ga.batch = tokens;
      ga.y = y;
      ga.y_type = kernels::dense::DType::kBF16;
      ga.ldy = ldy;
      ga.ep.glu = kernels::dense::GluKind::kSilu;
      return kernels::dense::gemv(s, ga);
    }
    // Split SwiGLU into up GEMV -> y, then gate GEMV with SiLU + mul=y -> y.
    // Works for both Q6_g128 (all batch sizes) and Q8G (batched / AMX prefill).
    kernels::dense::GemvArgs ga_up;
    ga_up.w = up.dw;
    ga_up.x = h;
    ga_up.x_type = kernels::dense::DType::kBF16;
    ga_up.ldx = ldh;
    ga_up.batch = tokens;
    ga_up.y = y;
    ga_up.y_type = kernels::dense::DType::kBF16;
    ga_up.ldy = ldy;
    TS_RETURN_IF_ERROR(kernels::dense::gemv(s, ga_up));

    kernels::dense::GemvArgs ga_gate;
    ga_gate.w = gate.dw;
    ga_gate.x = h;
    ga_gate.x_type = kernels::dense::DType::kBF16;
    ga_gate.ldx = ldh;
    ga_gate.batch = tokens;
    ga_gate.y = y;
    ga_gate.y_type = kernels::dense::DType::kBF16;
    ga_gate.ldy = ldy;
    ga_gate.ep.act = kernels::dense::Activation::kSilu;
    ga_gate.ep.mul = y;
    ga_gate.ep.ld_aux = ldy;
    return kernels::dense::gemv(s, ga_gate);
  }
  blocks::SwigluArgs sa;
  sa.gate = gate.mat;
  sa.up = up.mat;
  sa.h = h;
  sa.ldh = ldh;
  sa.tokens = tokens;
  sa.y = y;
  sa.ldy = ldy;
  return blocks::swiglu(s, sa);
}

// ---- Host/Disk mmap Embedding Table (0 GPU VRAM) ----

class HostEmbedTable {
 public:
  Status init(const weights::ModelSource& src, const std::string& name, int rows, int width) {
    if (rows <= 0 || width <= 0) return invalid_argument("nanbeige: invalid embedding dims [%d,%d]", rows, width);
    const TensorList& tl = src.tensors();
    const StTensor* w = tl.find(name);
    if (!w || !w->data || w->shape.size() != 2) return not_found("nanbeige: missing embedding '%s'", name.c_str());
    if (w->shape[0] != rows || w->shape[1] != width) {
      return invalid_argument("nanbeige: embedding '%s' shape [%lld,%lld] != [%d,%d]", name.c_str(),
                              static_cast<long long>(w->shape[0]), static_cast<long long>(w->shape[1]), rows, width);
    }
    rows_ = rows;
    width_ = width;
    dtype_ = w->dtype;
    data_ = w->data;
    madvise_range(data_, w->nbytes, MADV_RANDOM);
    if (dtype_ == StDType::kBF16) {
      const size_t need = static_cast<size_t>(rows) * static_cast<size_t>(width) * 2;
      if (w->nbytes < need) {
        return invalid_argument("nanbeige: BF16 embedding '%s' truncated (%llu < %zu)", name.c_str(),
                                static_cast<unsigned long long>(w->nbytes), need);
      }
    } else if (dtype_ == StDType::kI8) {
      const size_t need = static_cast<size_t>(rows) * static_cast<size_t>(width);
      if (w->nbytes < need) {
        return invalid_argument("nanbeige: Q8 embedding '%s' truncated (%llu < %zu)", name.c_str(),
                                static_cast<unsigned long long>(w->nbytes), need);
      }
      const StTensor* sc = tl.find(name + "_q8_scale");
      if (!sc || !sc->data || sc->dtype != StDType::kF32 || sc->shape.size() != 2 || sc->shape[0] != rows ||
          sc->shape[1] <= 0) {
        return invalid_argument("nanbeige: Q8 embedding '%s' missing valid _q8_scale", name.c_str());
      }
      groups_ = static_cast<int>(sc->shape[1]);
      if (width_ % groups_ != 0) {
        return invalid_argument("nanbeige: Q8 embedding '%s' width %d not divisible by %d groups", name.c_str(), width_,
                                groups_);
      }
      const size_t need_sc = static_cast<size_t>(rows) * static_cast<size_t>(groups_) * sizeof(float);
      if (sc->nbytes < need_sc) {
        return invalid_argument("nanbeige: Q8 embedding '%s' scale truncated (%llu < %zu)", name.c_str(),
                                static_cast<unsigned long long>(sc->nbytes), need_sc);
      }
      scales_ = reinterpret_cast<const float*>(sc->data);
      madvise_range(sc->data, sc->nbytes, MADV_RANDOM);
      group_size_ = width_ / groups_;
    } else {
      return unimplemented("nanbeige: unsupported embedding dtype for '%s'", name.c_str());
    }
    return Status::ok();
  }

  void lookup_bf16(const int32_t* ids, int count, uint16_t* dst, int ld_dst) const {
    for (int t = 0; t < count; ++t) {
      uint16_t* out = dst + static_cast<size_t>(t) * static_cast<size_t>(ld_dst);
      const int32_t id = ids[t];
      if (id < 0 || id >= rows_) {
        std::memset(out, 0, static_cast<size_t>(width_) * sizeof(uint16_t));
        continue;
      }
      if (dtype_ == StDType::kBF16) {
        std::memcpy(out, data_ + static_cast<size_t>(id) * static_cast<size_t>(width_) * 2,
                    static_cast<size_t>(width_) * 2);
      } else {
        const int8_t* qrow =
            reinterpret_cast<const int8_t*>(data_) + static_cast<size_t>(id) * static_cast<size_t>(width_);
        const float* srow = scales_ + static_cast<size_t>(id) * static_cast<size_t>(groups_);
        for (int g = 0; g < groups_; ++g) {
          const float sc = srow[g];
          const int base = g * group_size_;
          for (int c = 0; c < group_size_; ++c) {
            out[base + c] = f32_to_bf16(static_cast<float>(qrow[base + c]) * sc);
          }
        }
      }
    }
  }

 private:
  const uint8_t* data_ = nullptr;
  const float* scales_ = nullptr;
  StDType dtype_ = StDType::kBF16;
  int rows_ = 0;
  int width_ = 0;
  int groups_ = 0;
  int group_size_ = 128;
};

// ---- Layer & Model Data ----

struct NanbeigeLayer {
  const uint16_t* input_norm = nullptr;      // [width] BF16
  const uint16_t* post_attn_norm = nullptr;  // [width] BF16

  DenseMatrix qkv_proj;  // optional stacked Q6_g128 or Q8G [q_dim + 2*kv_dim, width]
  DenseMatrix q_proj;    // [q_dim, width]
  DenseMatrix k_proj;    // [kv_dim, width]
  DenseMatrix v_proj;    // [kv_dim, width]
  DenseMatrix o_proj;    // [width, q_dim]

  DenseMatrix gate_proj;  // [ffn, width]
  DenseMatrix up_proj;    // [ffn, width]
  DenseMatrix down_proj;  // [width, ffn]
};

struct NanbeigeModelData {
  int width = 0;
  int ffn = 0;
  int heads = 0;
  int kv_heads = 0;
  int head_dim = 0;
  int n_phys_layers = 0;
  int num_loops = kDefaultNumLoops;
  bool skip_loop_final_norm = false;

  int embed_rows = 0;
  int sample_rows = 0;
  int head_rows = 0;
  double rms_eps = 1e-5;

  blocks::StateLayout state;
  lm::AttentionSpec attention;

  std::unique_ptr<weights::ModelSource> mmap_source;  // kept alive for host-mmap embed_tokens
  HostEmbedTable embed;
  const uint16_t* final_norm = nullptr;  // [width] BF16
  DenseMatrix lm_head;                   // [head_rows, width]
  std::vector<NanbeigeLayer> layers;

  std::unique_ptr<spec::DFlash2Drafter> dflash2;
};

// ---- Weight Image Builder (Q6_g128 / Q8G / BF16) ----

class NanbeigeImageBuilder {
 public:
  explicit NanbeigeImageBuilder(const TensorList& tl) : tl_(tl) {}

  Result<const uint16_t*> add_bf16_vec(const std::string& name, int expected_len) {
    const StTensor* t = tl_.find(name);
    if (!t || !t->data) return not_found("nanbeige: missing tensor '%s'", name.c_str());
    const int64_t n = t->shape.empty() ? 0 : t->shape[0];
    if (n != expected_len) {
      return invalid_argument("nanbeige: '%s' len %lld != %d", name.c_str(), static_cast<long long>(n), expected_len);
    }
    if (t->dtype != StDType::kBF16 && t->dtype != StDType::kF32) {
      return unimplemented("nanbeige: unsupported vector dtype for '%s'", name.c_str());
    }
    UploadEntry e;
    e.src = t;
    e.convert_f32_to_bf16 = (t->dtype == StDType::kF32);
    e.nbytes = static_cast<size_t>(expected_len) * 2;
    e.offset = up256(total_bytes_);
    total_bytes_ = e.offset + e.nbytes;
    entries_.push_back(e);
    return reinterpret_cast<const uint16_t*>(e.offset);
  }

  Result<DenseMatrix> add_dense(const std::string& base, int n, int k, int slice_rows = 0) {
    if (n <= 0 || k <= 0) return invalid_argument("nanbeige: invalid dims [%d,%d] for '%s'", n, k, base.c_str());
    const int use_n = (slice_rows > 0 && slice_rows < n) ? slice_rows : n;
    if (use_n <= 0) return invalid_argument("nanbeige: invalid row count %d for '%s'", use_n, base.c_str());

    // 1. Check Q6_g128 (<base>.weight_q6 + <base>.weight_q6_scale).
    if (const StTensor* w6 = tl_.find(base + ".weight_q6"); w6 && w6->data) {
      TS_RETURN_IF_ERROR(kernels::dense::check_q6_shape(use_n, k, kernels::dense::kQ6Group));
      const int groups = k / kernels::dense::kQ6Group;
      const int row_bytes = groups * kernels::dense::kQ6BytesPerGroup;
      if (w6->dtype != StDType::kU8 || w6->shape.size() != 2 || w6->shape[0] < use_n || w6->shape[1] != row_bytes) {
        return invalid_argument("nanbeige: Q6 '%s.weight_q6' shape/dtype incompatible with [%d,%d]", base.c_str(),
                                use_n, row_bytes);
      }
      const size_t need_w = static_cast<size_t>(use_n) * static_cast<size_t>(row_bytes);
      if (w6->nbytes < need_w) {
        return invalid_argument("nanbeige: Q6 '%s.weight_q6' truncated (%llu < %zu)", base.c_str(),
                                static_cast<unsigned long long>(w6->nbytes), need_w);
      }
      const StTensor* sc = tl_.find(base + ".weight_q6_scale");
      if (!sc || !sc->data || sc->dtype != StDType::kF32 || sc->shape.size() != 2 || sc->shape[0] < use_n ||
          sc->shape[1] != groups) {
        return invalid_argument("nanbeige: Q6 '%s' missing valid .weight_q6_scale", base.c_str());
      }
      const size_t need_sc = static_cast<size_t>(use_n) * static_cast<size_t>(groups) * sizeof(float);
      if (sc->nbytes < need_sc) {
        return invalid_argument("nanbeige: Q6 '%s.weight_q6_scale' truncated (%llu < %zu)", base.c_str(),
                                static_cast<unsigned long long>(sc->nbytes), need_sc);
      }

      DenseMatrix dm;
      dm.use_dense = true;
      dm.dw.type = kernels::dense::WeightType::kQ6;
      dm.dw.n = use_n;
      dm.dw.k = k;
      dm.dw.group = kernels::dense::kQ6Group;

      const size_t off_w = append_raw(w6, need_w);
      const size_t off_sc = append_raw(sc, need_sc);
      dm.dw.data = reinterpret_cast<const void*>(off_w);
      dm.dw.scales = reinterpret_cast<const float*>(off_sc);
      return dm;
    }

    // 2. Fall back to <base>.weight (Q8G or BF16 / F32->BF16).
    const StTensor* w = tl_.find(base + ".weight");
    if (!w || !w->data) return not_found("nanbeige: missing weight '%s.weight' (or .weight_q6)", base.c_str());
    if (w->shape.size() != 2) return invalid_argument("nanbeige: '%s.weight' must be rank-2", base.c_str());

    if (w->dtype == StDType::kI8) {
      if (w->shape[0] < use_n || w->shape[1] != k) {
        return invalid_argument("nanbeige: Q8 '%s' shape [%lld,%lld] incompatible with [%d,%d]", base.c_str(),
                                static_cast<long long>(w->shape[0]), static_cast<long long>(w->shape[1]), use_n, k);
      }
      const size_t need_w = static_cast<size_t>(use_n) * static_cast<size_t>(k);
      if (w->nbytes < need_w) {
        return invalid_argument("nanbeige: Q8 '%s' truncated (%llu < %zu)", base.c_str(),
                                static_cast<unsigned long long>(w->nbytes), need_w);
      }
      const StTensor* sc = tl_.find(base + ".weight_q8_scale");
      if (!sc || !sc->data || sc->dtype != StDType::kF32 || sc->shape.size() != 2 || sc->shape[0] < use_n ||
          sc->shape[1] <= 0) {
        return invalid_argument("nanbeige: Q8 '%s' missing valid .weight_q8_scale", base.c_str());
      }
      const int groups = static_cast<int>(sc->shape[1]);
      if (k % groups != 0) {
        return invalid_argument("nanbeige: Q8 '%s' k=%d not divisible by %d groups", base.c_str(), k, groups);
      }
      const size_t need_sc = static_cast<size_t>(use_n) * static_cast<size_t>(groups) * sizeof(float);
      if (sc->nbytes < need_sc) {
        return invalid_argument("nanbeige: Q8 '%s' scale truncated (%llu < %zu)", base.c_str(),
                                static_cast<unsigned long long>(sc->nbytes), need_sc);
      }
      const int group_size = k / groups;
      TS_RETURN_IF_ERROR(kernels::dense::check_q8_shape(use_n, k, group_size));

      DenseMatrix dm;
      dm.use_dense = true;
      dm.dw.type = kernels::dense::WeightType::kQ8;
      dm.dw.n = use_n;
      dm.dw.k = k;
      dm.dw.group = group_size;

      const size_t off_w = append_raw(w, need_w);
      const size_t off_sc = append_raw(sc, need_sc);
      dm.dw.data = reinterpret_cast<const void*>(off_w);
      dm.dw.scales = reinterpret_cast<const float*>(off_sc);
      return dm;
    }

    if (w->dtype == StDType::kBF16 || w->dtype == StDType::kF32) {
      if (w->shape[0] < use_n || w->shape[1] != k) {
        return invalid_argument("nanbeige: BF16 '%s' shape [%lld,%lld] incompatible with [%d,%d]", base.c_str(),
                                static_cast<long long>(w->shape[0]), static_cast<long long>(w->shape[1]), use_n, k);
      }
      const size_t src_elem = (w->dtype == StDType::kF32) ? 4u : 2u;
      const size_t need_src = static_cast<size_t>(use_n) * static_cast<size_t>(k) * src_elem;
      if (w->nbytes < need_src) {
        return invalid_argument("nanbeige: BF16 '%s' truncated (%llu < %zu)", base.c_str(),
                                static_cast<unsigned long long>(w->nbytes), need_src);
      }

      UploadEntry ew;
      ew.src = w;
      ew.convert_f32_to_bf16 = (w->dtype == StDType::kF32);
      ew.nbytes = static_cast<size_t>(use_n) * static_cast<size_t>(k) * 2;
      ew.offset = up256(total_bytes_);
      total_bytes_ = ew.offset + ew.nbytes;
      entries_.push_back(ew);

      DenseMatrix dm;
      dm.use_dense = false;
      dm.mat.n = use_n;
      dm.mat.k = k;
      dm.mat.format = blocks::MatrixFormat::kBF16;
      dm.mat.data = reinterpret_cast<const void*>(ew.offset);
      dm.dw.type = kernels::dense::WeightType::kBF16;
      dm.dw.n = use_n;
      dm.dw.k = k;
      dm.dw.group = 0;
      dm.dw.data = reinterpret_cast<const void*>(ew.offset);
      return dm;
    }

    return unimplemented("nanbeige: unsupported weight dtype for '%s'", base.c_str());
  }

  // Stacks Q, K, V into one contiguous Q6_g128 or Q8G DenseMatrix when all three share the same quantized format.
  // Returns an invalid DenseMatrix (valid() == false) otherwise so the caller falls back to separate projections.
  Result<DenseMatrix> try_add_stacked_qkv(const std::string& q_base, int q_dim, const std::string& k_base, int kv_dim,
                                          const std::string& v_base, int k) {
    auto try_stack = [&](kernels::dense::WeightType wt, StDType w_dt, const char* w_suf, const char* sc_suf,
                         int row_bytes, int fixed_groups) -> Result<DenseMatrix> {
      const StTensor* qw = tl_.find(q_base + w_suf);
      const StTensor* kw = tl_.find(k_base + w_suf);
      const StTensor* vw = tl_.find(v_base + w_suf);
      if (!qw || !kw || !vw || !qw->data || !kw->data || !vw->data) return DenseMatrix{};
      if (qw->dtype != w_dt || kw->dtype != w_dt || vw->dtype != w_dt) return DenseMatrix{};

      const StTensor* qsc = tl_.find(q_base + sc_suf);
      const StTensor* ksc = tl_.find(k_base + sc_suf);
      const StTensor* vsc = tl_.find(v_base + sc_suf);
      if (!qsc || !ksc || !vsc || !qsc->data || !ksc->data || !vsc->data) return DenseMatrix{};
      if (qsc->dtype != StDType::kF32 || ksc->dtype != StDType::kF32 || vsc->dtype != StDType::kF32)
        return DenseMatrix{};
      if (qsc->shape.size() != 2 || ksc->shape.size() != 2 || vsc->shape.size() != 2) return DenseMatrix{};
      const int groups = fixed_groups > 0 ? fixed_groups : static_cast<int>(qsc->shape[1]);
      if (groups <= 0 || k % groups != 0 || qsc->shape[1] != groups || ksc->shape[1] != groups ||
          vsc->shape[1] != groups) {
        return DenseMatrix{};
      }
      if (wt == kernels::dense::WeightType::kQ8) {
        TS_RETURN_IF_ERROR(kernels::dense::check_q8_shape(q_dim + 2 * kv_dim, k, k / groups));
      }

      auto check_part = [&](const StTensor* w, const StTensor* sc, int rows, const std::string& nm) -> Status {
        if (w->shape.size() != 2 || w->shape[0] < rows || w->shape[1] != row_bytes)
          return invalid_argument("nanbeige: '%s' shape incompatible with [%d,%d]", nm.c_str(), rows, row_bytes);
        if (w->nbytes < static_cast<size_t>(rows) * static_cast<size_t>(row_bytes))
          return invalid_argument("nanbeige: '%s' truncated", nm.c_str());
        if (sc->shape[0] < rows || sc->nbytes < static_cast<size_t>(rows) * static_cast<size_t>(groups) * sizeof(float))
          return invalid_argument("nanbeige: '%s' scale truncated", nm.c_str());
        return Status::ok();
      };
      TS_RETURN_IF_ERROR(check_part(qw, qsc, q_dim, q_base));
      TS_RETURN_IF_ERROR(check_part(kw, ksc, kv_dim, k_base));
      TS_RETURN_IF_ERROR(check_part(vw, vsc, kv_dim, v_base));

      const size_t qw_b = static_cast<size_t>(q_dim) * static_cast<size_t>(row_bytes);
      const size_t kvw_b = static_cast<size_t>(kv_dim) * static_cast<size_t>(row_bytes);
      const size_t qsc_b = static_cast<size_t>(q_dim) * static_cast<size_t>(groups) * sizeof(float);
      const size_t kvsc_b = static_cast<size_t>(kv_dim) * static_cast<size_t>(groups) * sizeof(float);

      const size_t data_base = up256(total_bytes_);
      entries_.push_back({qw, data_base, qw_b, false});
      entries_.push_back({kw, data_base + qw_b, kvw_b, false});
      entries_.push_back({vw, data_base + qw_b + kvw_b, kvw_b, false});
      total_bytes_ = data_base + qw_b + 2 * kvw_b;

      const size_t sc_base = up256(total_bytes_);
      entries_.push_back({qsc, sc_base, qsc_b, false});
      entries_.push_back({ksc, sc_base + qsc_b, kvsc_b, false});
      entries_.push_back({vsc, sc_base + qsc_b + kvsc_b, kvsc_b, false});
      total_bytes_ = sc_base + qsc_b + 2 * kvsc_b;

      DenseMatrix dm;
      dm.use_dense = true;
      dm.dw.type = wt;
      dm.dw.n = q_dim + 2 * kv_dim;
      dm.dw.k = k;
      dm.dw.group = k / groups;
      dm.dw.data = reinterpret_cast<const void*>(data_base);
      dm.dw.scales = reinterpret_cast<const float*>(sc_base);
      return dm;
    };

    if ((k % kernels::dense::kQ6Group) == 0) {
      const int g6 = k / kernels::dense::kQ6Group;
      TS_ASSIGN_OR_RETURN(
          DenseMatrix q6,
          try_stack(kernels::dense::WeightType::kQ6, StDType::kU8, ".weight_q6", ".weight_q6_scale",
                    g6 * kernels::dense::kQ6BytesPerGroup, g6));
      if (q6.valid()) return q6;
    }
    return try_stack(kernels::dense::WeightType::kQ8, StDType::kI8, ".weight", ".weight_q8_scale", k, 0);
  }

  size_t total_bytes() const { return total_bytes_; }

  Result<backend::Buffer> upload(backend::Device& dev, backend::Stream& s) {
    TS_ASSIGN_OR_RETURN(backend::Buffer img, dev.alloc(std::max<size_t>(total_bytes_, 256)));
    // On unified memory (Apple Metal), img.data() is directly CPU-writable: copy directly and evict
    // clean file-backed mmap pages immediately per tensor to avoid holding 2x model size on 8 GB Macs.
    if (dev.info().integrated && img.data() != nullptr) {
      uint8_t* dst_base = img.as<uint8_t>();
      for (const UploadEntry& e : entries_) {
        if (!e.convert_f32_to_bf16) {
          std::memcpy(dst_base + e.offset, e.src->data, e.nbytes);
        } else {
          const size_t cnt = e.nbytes / 2;
          uint16_t* dst16 = reinterpret_cast<uint16_t*>(dst_base + e.offset);
          for (size_t i = 0; i < cnt; ++i) {
            float f = 0.0f;
            std::memcpy(&f, e.src->data + i * 4, 4);
            dst16[i] = f32_to_bf16(f);
          }
        }
        madvise_range(e.src->data, e.src->nbytes, MADV_DONTNEED);
      }
      return img;
    }

    constexpr size_t kPinChunk = size_t{64} << 20;
    TS_ASSIGN_OR_RETURN(backend::Buffer pin, dev.alloc(kPinChunk, backend::MemoryKind::kHostPinned));
    auto upload_pinned = [&](size_t dst_off, const uint8_t* src, size_t nbytes) -> Status {
      for (size_t off = 0; off < nbytes; off += kPinChunk) {
        const size_t chunk = std::min(kPinChunk, nbytes - off);
        std::memcpy(pin.data(), src + off, chunk);
        TS_RETURN_IF_ERROR(dev.copy_to_device_async(img, dst_off + off, pin.data(), chunk, s));
        TS_RETURN_IF_ERROR(s.synchronize());
      }
      return Status::ok();
    };

    std::vector<uint8_t> tmp;
    for (const UploadEntry& e : entries_) {
      if (!e.convert_f32_to_bf16) {
        TS_RETURN_IF_ERROR(upload_pinned(e.offset, e.src->data, e.nbytes));
        madvise_range(e.src->data, e.src->nbytes, MADV_DONTNEED);
        continue;
      }
      const size_t cnt = e.nbytes / 2;
      tmp.resize(e.nbytes);
      uint16_t* dst16 = reinterpret_cast<uint16_t*>(tmp.data());
      for (size_t i = 0; i < cnt; ++i) {
        float f = 0.0f;
        std::memcpy(&f, e.src->data + i * 4, 4);
        dst16[i] = f32_to_bf16(f);
      }
      TS_RETURN_IF_ERROR(upload_pinned(e.offset, tmp.data(), e.nbytes));
      madvise_range(e.src->data, e.src->nbytes, MADV_DONTNEED);
    }
    return img;
  }

 private:
  struct UploadEntry {
    const StTensor* src = nullptr;
    size_t offset = 0;
    size_t nbytes = 0;
    bool convert_f32_to_bf16 = false;
  };

  size_t append_raw(const StTensor* src, size_t nbytes) {
    const size_t off = up256(total_bytes_);
    entries_.push_back({src, off, nbytes, false});
    total_bytes_ = off + nbytes;
    return off;
  }

  const TensorList& tl_;
  std::vector<UploadEntry> entries_;
  size_t total_bytes_ = 256;  // Reserve offset 0 so rebased pointers are never nullptr.
};

// ---- Nanbeige ForwardModel ----

class NanbeigeForward final : public lm::ForwardModel {
 public:
  NanbeigeForward(NanbeigeModelData data, backend::Buffer image, std::unique_ptr<lm::Attention> attention)
      : d_(std::move(data)), image_(std::move(image)), attention_(std::move(attention)) {}

  lm::ModelShape shape() const override { return {d_.embed_rows, d_.sample_rows, up64(d_.head_rows)}; }
  blocks::StateLayout state() const override { return d_.state; }
  bool has_block_draft() const override { return d_.dflash2 != nullptr; }
  int max_draft() const override { return d_.dflash2 ? d_.dflash2->max_draft() : 0; }
  bool needs_host_verify_ids() const override { return true; }
  bool supports_graphs() const override { return false; }

  Status allocate(backend::Device& device, backend::Stream& stream, const lm::Limits& limits) override {
    device_ = &device;
    limits_ = limits;
    TS_RETURN_IF_ERROR(attention_->allocate(device, stream, d_.attention, d_.state.kv, limits));

    const int T = limits.max_tokens;
    const int R = limits.max_rows;
    const int W = d_.width;
    const int q_dim = d_.heads * d_.head_dim;
    const int kv_dim = d_.kv_heads * d_.head_dim;
    const int qkv_width = q_dim + 2 * kv_dim;

    ld_x_ = up64(W);
    ld_qkv_ = up64(qkv_width);
    ld_att_ = up64(q_dim);
    ld_mlp_ = up64(d_.ffn);

    TS_ASSIGN_OR_RETURN(x_, device.alloc(static_cast<size_t>(T) * ld_x_ * 2));
    TS_ASSIGN_OR_RETURN(h_, device.alloc(static_cast<size_t>(T) * ld_x_ * 2));
    TS_ASSIGN_OR_RETURN(qkv_, device.alloc(static_cast<size_t>(T) * ld_qkv_ * 2));
    TS_ASSIGN_OR_RETURN(att_, device.alloc(static_cast<size_t>(T) * ld_att_ * 2));
    TS_ASSIGN_OR_RETURN(mlp_act_, device.alloc(static_cast<size_t>(T) * ld_mlp_ * 2));
    TS_ASSIGN_OR_RETURN(h_head_, device.alloc(static_cast<size_t>(std::max(R, T)) * ld_x_ * 2));

    // Pinned host staging buffer for host-mmap embedding lookups.
    TS_ASSIGN_OR_RETURN(
        h_embed_stage_,
        device.alloc(static_cast<size_t>(T) * ld_x_ * sizeof(uint16_t), backend::MemoryKind::kHostPinned));

    if (d_.dflash2) {
      const int block_sz = d_.dflash2->config().block_size;
      TS_ASSIGN_OR_RETURN(df_hs_cat_,
                          device.alloc(static_cast<size_t>(T) * kDflash2NumCaptures * static_cast<size_t>(W) * 2));
      TS_ASSIGN_OR_RETURN(df_tok_idx_buf_, device.alloc(static_cast<size_t>(T) * sizeof(int32_t)));
      TS_ASSIGN_OR_RETURN(df_dst_pos_buf_, device.alloc(static_cast<size_t>(T) * sizeof(int32_t)));
      TS_ASSIGN_OR_RETURN(h_df_tok_idx_,
                          device.alloc(static_cast<size_t>(T) * sizeof(int32_t), backend::MemoryKind::kHostPinned));
      TS_ASSIGN_OR_RETURN(h_df_dst_pos_,
                          device.alloc(static_cast<size_t>(T) * sizeof(int32_t), backend::MemoryKind::kHostPinned));
      TS_ASSIGN_OR_RETURN(df_i32_xfer_,
                          device.alloc(static_cast<size_t>(std::max(64, R * (block_sz + 2))) * 4));
      h_blk_emb_.resize(static_cast<size_t>(block_sz) * static_cast<size_t>(W));
    }
    return Status::ok();
  }

  Status prepare_step(backend::Stream& s, const lm::ForwardArgs& a) override {
    const int T = a.step.tokens;
    if (T <= 0) return Status::ok();
    if (T > limits_.max_tokens) {
      return invalid_argument("nanbeige: step tokens %d exceeds max_tokens %d", T, limits_.max_tokens);
    }
    if (!a.host_input_ids) return invalid_argument("nanbeige: prepare_step requires host_input_ids");

#if defined(TWOSTROKE_HAVE_METAL)
    if (device_->info().integrated && s.idle()) {
      d_.embed.lookup_bf16(a.host_input_ids, T, x_.as<uint16_t>(), ld_x_);
    } else
#endif
    {
      d_.embed.lookup_bf16(a.host_input_ids, T, h_embed_stage_.as<uint16_t>(), ld_x_);
      TS_RETURN_IF_ERROR(device_->copy_to_device_async(x_, 0, h_embed_stage_.data(),
                                                       static_cast<size_t>(T) * ld_x_ * sizeof(uint16_t), s));
    }
    embed_ready_ = true;

    // Cache host step metadata for DFlash2 context KV capture (if enabled).
    if (d_.dflash2 && a.capture_drafter && a.host_row_seq && a.host_row_npast) {
      cached_rows_ = a.step.rows;
      cached_row_seq_.assign(a.host_row_seq, a.host_row_seq + a.step.rows);
      cached_row_npast_.assign(a.host_row_npast, a.host_row_npast + a.step.rows);
      cached_row_ntok_.resize(static_cast<size_t>(a.step.rows));
      cached_row_tok0_.resize(static_cast<size_t>(a.step.rows));
      for (int r = 0; r < a.step.rows; ++r) {
        cached_row_ntok_[static_cast<size_t>(r)] = (a.host_row_ntok && !a.step.decode) ? a.host_row_ntok[r] : 1;
        cached_row_tok0_[static_cast<size_t>(r)] = (a.host_row_tok0 && !a.step.decode) ? a.host_row_tok0[r] : r;
      }
    } else {
      cached_rows_ = 0;
    }
    return Status::ok();
  }

  Status forward(backend::Stream& s, const lm::ForwardArgs& a) override {
    const int T = a.step.tokens;
    if (T <= 0) return Status::ok();
    if (!embed_ready_) {
      TS_RETURN_IF_ERROR(prepare_step(s, a));
    }
    embed_ready_ = false;

    const int W = d_.width;
    const int q_dim = d_.heads * d_.head_dim;
    const int kv_dim = d_.kv_heads * d_.head_dim;
    const bool do_capture = (d_.dflash2 != nullptr) && a.capture_drafter && cached_rows_ > 0;
    int capture_idx = 0;

    uint16_t* x = x_.as<uint16_t>();
    uint16_t* h = h_.as<uint16_t>();
    uint16_t* qkv = qkv_.as<uint16_t>();
    uint16_t* att = att_.as<uint16_t>();
    uint16_t* mlp_act = mlp_act_.as<uint16_t>();

    blocks::NormArgs na;
    na.x = x;
    na.x_type = kernels::dense::DType::kBF16;
    na.ldx = ld_x_;
    na.width = W;
    na.eps = static_cast<float>(d_.rms_eps);
    na.gain_bias = 0.0f;
    na.step = a.step;
    na.seqs = a.seqs;
    na.h = h;
    na.ldh = ld_x_;
    na.logit_rows = false;

    for (int loop_idx = 0; loop_idx < d_.num_loops; ++loop_idx) {
      for (int phys = 0; phys < d_.n_phys_layers; ++phys) {
        const NanbeigeLayer& ly = d_.layers[static_cast<size_t>(phys)];
        const int eff_layer = loop_idx * d_.n_phys_layers + phys;

        // 1. Input RMSNorm: x -> h
        na.gain = ly.input_norm;
        TS_RETURN_IF_ERROR(blocks::rmsnorm(s, na));

        // 2. Q, K, V projections into qkv [T][ld_qkv_]
        if (ly.qkv_proj.valid()) {
          TS_RETURN_IF_ERROR(run_linear(s, ly.qkv_proj, h, ld_x_, T, qkv, kernels::dense::DType::kBF16, ld_qkv_));
        } else {
          TS_RETURN_IF_ERROR(run_linear(s, ly.q_proj, h, ld_x_, T, qkv, kernels::dense::DType::kBF16, ld_qkv_));
          TS_RETURN_IF_ERROR(
              run_linear(s, ly.k_proj, h, ld_x_, T, qkv + q_dim, kernels::dense::DType::kBF16, ld_qkv_));
          TS_RETURN_IF_ERROR(
              run_linear(s, ly.v_proj, h, ld_x_, T, qkv + q_dim + kv_dim, kernels::dense::DType::kBF16, ld_qkv_));
        }

        // 3. GQA Attention (48:8 = 6:1, no QK-norm, independent KV layer = loop_idx * 22 + phys)
        lm::AttentionArgs aa;
        aa.step = a.step;
        aa.seqs = a.seqs;
        aa.kv = a.kv;
        aa.kv_layer = eff_layer;
        aa.q_gain = nullptr;
        aa.k_gain = nullptr;
        aa.qkv = qkv;
        aa.qkv_ld = ld_qkv_;
        aa.out = att;
        aa.out_ld = ld_att_;
        TS_RETURN_IF_ERROR(attention_->run(s, aa));

        // 4. O projection + residual add into x
        TS_RETURN_IF_ERROR(
            run_linear(s, ly.o_proj, att, ld_att_, T, x, kernels::dense::DType::kBF16, ld_x_, x, ld_x_));

        // 5. Post-attention RMSNorm: x -> h
        na.gain = ly.post_attn_norm;
        TS_RETURN_IF_ERROR(blocks::rmsnorm(s, na));

        // 6. SwiGLU MLP + residual add into x
        TS_RETURN_IF_ERROR(run_swiglu(s, ly.gate_proj, ly.up_proj, h, ld_x_, T, mlp_act, ld_mlp_));
        TS_RETURN_IF_ERROR(
            run_linear(s, ly.down_proj, mlp_act, ld_mlp_, T, x, kernels::dense::DType::kBF16, ld_x_, x, ld_x_));

        // 7. Optional DFlash2 post-layer hidden state capture at effective layers {1, 10, 22, 32, 40}.
        if (do_capture && capture_idx < kDflash2NumCaptures &&
            eff_layer == kDflash2TargetLayers[static_cast<size_t>(capture_idx)]) {
          TS_RETURN_IF_ERROR(blocks::dspark_capture_layer(s, x, ld_x_, df_hs_cat_.as<uint16_t>(),
                                                          kDflash2NumCaptures * W, capture_idx, T, W));
          ++capture_idx;
        }
      }

      // Inter-loop final norm: when skip_loop_final_norm is false (Nanbeige4.3-3B default),
      // apply model.norm after Loop 0 before entering physical layer 0 of Loop 1.
      // After the last loop, head() applies model.norm once on the logit rows before lm_head.
      if (!d_.skip_loop_final_norm && (loop_idx + 1 < d_.num_loops)) {
        na.gain = d_.final_norm;
        TS_RETURN_IF_ERROR(blocks::rmsnorm(s, na));
        TS_RETURN_IF_ERROR(blocks::dspark_capture_layer(s, h, ld_x_, x, ld_x_, 0, T, W));
      }
    }

    // Feed captured target hidden states into DFlash2 context KV cache.
    if (do_capture && capture_idx == kDflash2NumCaptures) {
      const int ld_cat = kDflash2NumCaptures * W;
      const int max_ctx = d_.dflash2->max_ctx();
      const int df_max_seqs = std::min(limits_.max_seqs, d_.dflash2->config().max_seqs);
      df_spans_.clear();
      df_h_tok_idx_.clear();
      df_h_dst_pos_.clear();
      df_h_tok_idx_.reserve(static_cast<size_t>(T));
      df_h_dst_pos_.reserve(static_cast<size_t>(T));

      for (int r = 0; r < cached_rows_; ++r) {
        const int seq = cached_row_seq_[static_cast<size_t>(r)];
        if (seq < 0 || seq >= df_max_seqs) continue;
        const int npast = cached_row_npast_[static_cast<size_t>(r)];
        const int ntok = cached_row_ntok_[static_cast<size_t>(r)];
        const int tok0 = cached_row_tok0_[static_cast<size_t>(r)];
        const int off = static_cast<int>(df_h_tok_idx_.size());
        for (int j = 0; j < ntok; ++j) {
          const int pos = npast + j;
          const int t = tok0 + j;
          if (pos < 0 || pos >= max_ctx || t < 0 || t >= T) continue;
          df_h_tok_idx_.push_back(t);
          df_h_dst_pos_.push_back(pos);
        }
        const int cnt = static_cast<int>(df_h_tok_idx_.size()) - off;
        if (cnt > 0) df_spans_.push_back({seq, off, cnt});
      }

      if (!df_spans_.empty()) {
        std::memcpy(h_df_tok_idx_.data(), df_h_tok_idx_.data(), df_h_tok_idx_.size() * sizeof(int32_t));
        std::memcpy(h_df_dst_pos_.data(), df_h_dst_pos_.data(), df_h_dst_pos_.size() * sizeof(int32_t));
        TS_RETURN_IF_ERROR(device_->copy_to_device_async(df_tok_idx_buf_, 0, h_df_tok_idx_.data(),
                                                         df_h_tok_idx_.size() * sizeof(int32_t), s));
        TS_RETURN_IF_ERROR(device_->copy_to_device_async(df_dst_pos_buf_, 0, h_df_dst_pos_.data(),
                                                         df_h_dst_pos_.size() * sizeof(int32_t), s));
        for (const SeqSpan& sp : df_spans_) {
          TS_RETURN_IF_ERROR(d_.dflash2->consume_captures(
              s, df_hs_cat_.as<uint16_t>(), ld_cat, sp.seq, df_tok_idx_buf_.as<int32_t>() + sp.offset,
              df_dst_pos_buf_.as<int32_t>() + sp.offset, sp.count));
        }
      }
    }

    if (a.logits) {
      TS_RETURN_IF_ERROR(head(s, a));
    }
    return Status::ok();
  }

  Status head(backend::Stream& s, const lm::ForwardArgs& a) override {
    if (!a.logits) return Status::ok();
    const int R = a.step.rows;
    if (R <= 0) return Status::ok();

    blocks::NormArgs na;
    na.x = x_.as<uint16_t>();
    na.x_type = kernels::dense::DType::kBF16;
    na.ldx = ld_x_;
    na.gain = d_.final_norm;
    na.width = d_.width;
    na.eps = static_cast<float>(d_.rms_eps);
    na.gain_bias = 0.0f;
    na.step = a.step;
    na.seqs = a.seqs;
    na.h = h_head_.as<uint16_t>();
    na.ldh = ld_x_;
    na.logit_rows = true;
    TS_RETURN_IF_ERROR(blocks::rmsnorm(s, na));

    return run_linear(s, d_.lm_head, h_head_.as<uint16_t>(), ld_x_, R, a.logits, kernels::dense::DType::kF32,
                      up64(d_.head_rows));
  }

  Status draft_block(backend::Stream& s, const lm::BlockDraftArgs& bda) override {
    if (!d_.dflash2) return unimplemented("nanbeige: DFlash2 drafter not loaded (pass --spec)");
    const int B_rows = bda.step.rows;
    const int block_sz = d_.dflash2->config().block_size;
    const int32_t mask_id = d_.dflash2->config().mask_token_id;
    const int K_draft = std::min(bda.k, d_.dflash2->max_draft());
    if (B_rows <= 0 || K_draft <= 0) return Status::ok();

    std::vector<int32_t> h_meta;
    const int32_t* h_anchors = bda.host_anchor_ids;
    const int32_t* h_seqs = bda.host_row_seq;
    const int32_t* h_npast = bda.host_row_npast;
    if (!h_anchors || !h_seqs || !h_npast) {
      // Fallback for callers that did not populate host-side metadata mirrors.
      TS_RETURN_IF_ERROR(s.synchronize());
      int32_t* xfer = df_i32_xfer_.as<int32_t>();
      TS_RETURN_IF_ERROR(blocks::transpose_i32(s, bda.anchor_ids, xfer, 1, B_rows));
      TS_RETURN_IF_ERROR(blocks::transpose_i32(s, bda.step.row_seq, xfer + B_rows, 1, B_rows));
      TS_RETURN_IF_ERROR(blocks::transpose_i32(s, bda.step.row_npast, xfer + 2 * B_rows, 1, B_rows));
      TS_RETURN_IF_ERROR(s.synchronize());

      h_meta.assign(static_cast<size_t>(3 * B_rows), 0);
      TS_RETURN_IF_ERROR(device_->copy_to_host(h_meta.data(), df_i32_xfer_, 0, h_meta.size() * 4));
      h_anchors = h_meta.data();
      h_seqs = h_meta.data() + B_rows;
      h_npast = h_meta.data() + 2 * B_rows;
    }

    const int W = d_.width;
    const int total_out = K_draft * B_rows;
    std::vector<int32_t> h_out_buf;
    int32_t* out_dst = bda.host_out_ids;
    if (!out_dst) {
      h_out_buf.assign(static_cast<size_t>(total_out), 0);
      out_dst = h_out_buf.data();
    } else {
      std::memset(out_dst, 0, static_cast<size_t>(total_out) * sizeof(int32_t));
    }
    std::vector<int32_t> blk_ids(static_cast<size_t>(block_sz), mask_id);
    std::vector<int32_t> drafts;

    const int df_max_seqs = std::min(limits_.max_seqs, d_.dflash2->config().max_seqs);
    for (int b = 0; b < B_rows; ++b) {
      const int seq = h_seqs[b];
      if (seq < 0 || seq >= df_max_seqs) continue;
      const int anchor_pos = std::max(0, h_npast[b]);
      const int32_t anchor_id = h_anchors[b];

      blk_ids[0] = anchor_id;
      for (int i = 1; i < block_sz; ++i) blk_ids[static_cast<size_t>(i)] = mask_id;

      d_.embed.lookup_bf16(blk_ids.data(), block_sz, h_blk_emb_.data(), W);

      drafts.clear();
      TS_RETURN_IF_ERROR(
          d_.dflash2->draft_greedy(s, seq, anchor_pos, anchor_id, h_blk_emb_.data(), d_.lm_head.dw, &drafts));
      const int n_copy = std::min(K_draft, static_cast<int>(drafts.size()));
      for (int j = 0; j < n_copy; ++j) {
        out_dst[static_cast<size_t>(j) * static_cast<size_t>(B_rows) + static_cast<size_t>(b)] =
            drafts[static_cast<size_t>(j)];
      }
    }

    if (bda.host_out_ids) return Status::ok();
    TS_RETURN_IF_ERROR(device_->copy_to_device(df_i32_xfer_, 0, out_dst, static_cast<size_t>(total_out) * 4));
    return blocks::transpose_i32(s, df_i32_xfer_.as<int32_t>(), bda.out_ids, 1, total_out);
  }

  Status argmax_logits(backend::Stream& s, const float* logits, int rows, int ld, int32_t* out_ids) override {
    return blocks::argmax_f32_rows(s, logits, rows, ld, d_.sample_rows, out_ids);
  }

  Status transpose_ids(backend::Stream& s, const int32_t* src, int32_t* dst, int rows, int cols) override {
    return blocks::transpose_i32(s, src, dst, rows, cols);
  }

 private:
  NanbeigeModelData d_;
  backend::Buffer image_;
  std::unique_ptr<lm::Attention> attention_;
  backend::Device* device_ = nullptr;
  lm::Limits limits_;

  int ld_x_ = 0, ld_qkv_ = 0, ld_att_ = 0, ld_mlp_ = 0;
  backend::Buffer x_, h_, qkv_, att_, mlp_act_, h_head_;
  backend::Buffer h_embed_stage_;
  bool embed_ready_ = false;

  // DFlash2 runtime scratch & cached host step metadata.
  struct SeqSpan {
    int seq;
    int offset;
    int count;
  };
  backend::Buffer df_hs_cat_, df_tok_idx_buf_, df_dst_pos_buf_, h_df_tok_idx_, h_df_dst_pos_, df_i32_xfer_;
  std::vector<uint16_t> h_blk_emb_;
  int cached_rows_ = 0;
  std::vector<int32_t> cached_row_seq_, cached_row_npast_, cached_row_ntok_, cached_row_tok0_;
  std::vector<SeqSpan> df_spans_;
  std::vector<int32_t> df_h_tok_idx_, df_h_dst_pos_;
};

// ---- Describe & Family Factory ----

Result<Description> describe_nanbeige(const weights::HfModel& m, const CreateOptions& options) {
  if (m.family != kId) return invalid_argument("nanbeige: got family '%s'", m.family.c_str());
  const weights::Qwen3Config& c = m.config;
  const int n_phys = static_cast<int>(c.num_hidden_layers);
  const int num_loops = resolve_num_loops(m);
  const int n_eff = n_phys * num_loops;

  ModelSpec s;
  s.family = kId;
  s.name = m.profile ? m.profile->name : "nanbeige4.3-3b";
  s.tested = m.tested;
  s.schedule.assign(static_cast<size_t>(n_eff), LayerKind::kAttnSwiglu);
  s.width = static_cast<int>(c.hidden_size);
  s.ffn = static_cast<int>(c.intermediate_size);
  s.heads = static_cast<int>(c.num_attention_heads);
  s.kv_heads = static_cast<int>(c.num_key_value_heads);
  s.head_dim = static_cast<int>(c.head_dim);
  s.rope_dims = static_cast<int>(c.head_dim);
  s.embed_rows = static_cast<int>(c.vocab_size);
  s.sample_rows =
      (options.tokenizer_ids > 0 && options.tokenizer_ids < c.vocab_size) ? options.tokenizer_ids : s.embed_rows;
  s.max_context = static_cast<int>(c.max_position_embeddings);
  s.tied_head = m.tied_head;
  s.rms_eps = c.rms_norm_eps;
  s.rope_theta = c.rope_theta;
  s.score_scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(s.head_dim)));
  s.prefill_chunk = 2048;
  s.kv_auto_limit = kKvAutoLimit;

  TS_ASSIGN_OR_RETURN(s.state.kv, lm::kv_layout(options.kv_type, n_eff, s.kv_heads, s.head_dim));
  s.state.fixed.bytes_per_seq = 0;

  ServeSpec sv;
  sv.thinking.temperature = m.generation.has_temperature ? static_cast<float>(m.generation.temperature) : 0.6f;
  sv.thinking.top_p = m.generation.has_top_p ? static_cast<float>(m.generation.top_p) : 0.95f;
  sv.thinking.top_k = m.generation.has_top_k ? static_cast<int>(m.generation.top_k) : 20;
  sv.plain = sv.thinking;
  sv.chat_format = "nanbeige";
  sv.profile = &engine::kQwen3;
  for (int64_t id : m.generation.eos_token_ids) sv.stop_ids.push_back(static_cast<engine::TokenId>(id));
  if (sv.stop_ids.empty()) {
    if (c.eos_token_id >= 0) sv.stop_ids.push_back(static_cast<engine::TokenId>(c.eos_token_id));
    else sv.stop_ids.push_back(166101);
    if (std::find(sv.stop_ids.begin(), sv.stop_ids.end(), 166102) == sv.stop_ids.end()) {
      sv.stop_ids.push_back(166102);
    }
  }
  sv.reply.kind = engine::ReplyFormat::Kind::kInlineThink;
  sv.reply.think_open = 166103;
  sv.reply.think_close = 166104;
  sv.reply.forced_close = {166104};
  sv.reply.framing_tokens = 3;
  sv.reply.tool_open = 166105;
  sv.reply.tool_close = 166106;
  sv.reply.end_of_turn = sv.stop_ids;
  sv.reply.stop_on_all_ends = true;
  return Description{std::move(s), std::move(sv)};
}

}  // namespace

Family nanbeige_family(Qwen3BlockOptions o) {
  Family f;
  f.id = kId;
  f.describe = describe_nanbeige;

  f.create = [o](backend::Device& device, const OpenModel& om, const CreateOptions& options) -> Result<lm::LmModel> {
    if (!o.attention) return unimplemented("nanbeige: no attention kernels");
    TS_ASSIGN_OR_RETURN(Description desc, describe_nanbeige(om.model, options));
    const ModelSpec& s = desc.spec;
    TS_ASSIGN_OR_RETURN(std::unique_ptr<lm::Attention> attention, o.attention());
    const std::vector<int32_t> ban =
        desc.serve.reply.think_open >= 0 ? std::vector<int32_t>{desc.serve.reply.think_open} : std::vector<int32_t>{};
    TS_ASSIGN_OR_RETURN(std::unique_ptr<lm::BlockSampler> sampler, lm::BlockSampler::create(s.sample_rows, ban));

    const int n_phys = static_cast<int>(om.model.config.num_hidden_layers);
    const int num_loops = resolve_num_loops(om.model);
    const int n_eff = n_phys * num_loops;
    const int W = s.width;
    const int q_dim = s.heads * s.head_dim;
    const int kv_dim = s.kv_heads * s.head_dim;

    // Keep our own read-only ModelSource open for host-mmap embed_tokens (0 GPU VRAM).
    TS_ASSIGN_OR_RETURN(std::unique_ptr<weights::ModelSource> mmap_src, weights::open_model_source(om.folder.dir()));
    const TensorList& tl = mmap_src->tensors();

    NanbeigeModelData md;
    md.width = W;
    md.ffn = s.ffn;
    md.heads = s.heads;
    md.kv_heads = s.kv_heads;
    md.head_dim = s.head_dim;
    md.n_phys_layers = n_phys;
    md.num_loops = num_loops;
    md.skip_loop_final_norm = false;
    md.embed_rows = s.embed_rows;
    md.sample_rows = s.sample_rows;
    md.head_rows = o.all_logits ? s.embed_rows : ((s.sample_rows + 15) / 16 * 16);
    if (md.head_rows > s.embed_rows) md.head_rows = s.embed_rows;
    md.rms_eps = s.rms_eps;
    md.state = s.state;

    md.attention.heads = s.heads;
    md.attention.kv_heads = s.kv_heads;
    md.attention.head_dim = s.head_dim;
    md.attention.rope_dims = s.rope_dims;
    md.attention.rope_half = true;
    md.attention.norm_eps = s.rms_eps;
    md.attention.norm_gain_bias = 0.0f;
    md.attention.rope_theta = s.rope_theta;
    md.attention.score_scale = s.score_scale;

    // 1. Host-mmap embedding table (0 GPU VRAM).
    TS_RETURN_IF_ERROR(md.embed.init(*mmap_src, "model.embed_tokens.weight", s.embed_rows, W));

    // 2. Build GPU weight image (22 physical layers + model.norm + lm_head).
    NanbeigeImageBuilder ib(tl);
    TS_ASSIGN_OR_RETURN(md.final_norm, ib.add_bf16_vec("model.norm.weight", W));
    const std::string head_base = om.model.tied_head ? "model.embed_tokens" : "lm_head";
    TS_ASSIGN_OR_RETURN(md.lm_head, ib.add_dense(head_base, s.embed_rows, W, md.head_rows));

    md.layers.resize(static_cast<size_t>(n_phys));
    for (int l = 0; l < n_phys; ++l) {
      NanbeigeLayer& ly = md.layers[static_cast<size_t>(l)];
      const std::string lp = "model.layers." + std::to_string(l) + ".";
      TS_ASSIGN_OR_RETURN(ly.input_norm, ib.add_bf16_vec(lp + "input_layernorm.weight", W));
      TS_ASSIGN_OR_RETURN(ly.post_attn_norm, ib.add_bf16_vec(lp + "post_attention_layernorm.weight", W));

      TS_ASSIGN_OR_RETURN(ly.qkv_proj,
                          ib.try_add_stacked_qkv(lp + "self_attn.q_proj", q_dim, lp + "self_attn.k_proj", kv_dim,
                                                 lp + "self_attn.v_proj", W));
      if (!ly.qkv_proj.valid()) {
        TS_ASSIGN_OR_RETURN(ly.q_proj, ib.add_dense(lp + "self_attn.q_proj", q_dim, W));
        TS_ASSIGN_OR_RETURN(ly.k_proj, ib.add_dense(lp + "self_attn.k_proj", kv_dim, W));
        TS_ASSIGN_OR_RETURN(ly.v_proj, ib.add_dense(lp + "self_attn.v_proj", kv_dim, W));
      }
      TS_ASSIGN_OR_RETURN(ly.o_proj, ib.add_dense(lp + "self_attn.o_proj", W, q_dim));
      TS_ASSIGN_OR_RETURN(ly.gate_proj, ib.add_dense(lp + "mlp.gate_proj", s.ffn, W));
      TS_ASSIGN_OR_RETURN(ly.up_proj, ib.add_dense(lp + "mlp.up_proj", s.ffn, W));
      TS_ASSIGN_OR_RETURN(ly.down_proj, ib.add_dense(lp + "mlp.down_proj", W, s.ffn));
    }

    size_t free_b = 0, total_b = 0;
    TS_RETURN_IF_ERROR(device.memory_usage(&free_b, &total_b));
    if (ib.total_bytes() > free_b) {
      return resource_exhausted("%s: weights require %.2f GiB, %.2f GiB free", s.name.c_str(),
                                static_cast<double>(ib.total_bytes()) / (1024.0 * 1024.0 * 1024.0),
                                static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0));
    }

    const bool small_device = (total_b > 0 && total_b <= kSmallDeviceBytes);

    // 3. Upload GPU weight image + optional bundled DFlash2 drafter (--spec).
    backend::Buffer image;
    {
      TS_ASSIGN_OR_RETURN(std::unique_ptr<backend::Stream> stream, device.create_stream());
      TS_ASSIGN_OR_RETURN(image, ib.upload(device, *stream));

      if (options.spec_enabled && spec::DFlash2Drafter::has_tensors(tl)) {
        spec::DFlash2Config dcfg;
        dcfg.hidden = W;
        dcfg.ffn = s.ffn;
        dcfg.n_heads = s.heads;
        dcfg.n_kv_heads = s.kv_heads;
        dcfg.head_dim = s.head_dim;
        dcfg.vocab = s.embed_rows;
        dcfg.block_size = kDflash2BlockSize;
        dcfg.mask_token_id = kDflash2MaskTokenId;
        dcfg.rms_eps = static_cast<float>(s.rms_eps);
        dcfg.rope_theta = static_cast<float>(s.rope_theta);
        dcfg.target_layer_ids = kDflash2TargetLayers;
        dcfg.max_ctx = 16384;
        dcfg.max_seqs = small_device ? 1 : 16;
        TS_ASSIGN_OR_RETURN(md.dflash2, spec::DFlash2Drafter::create(device, *stream, tl, dcfg));
        // Pre-allocate primary sequence context KV before KvPool measures free VRAM.
        TS_RETURN_IF_ERROR(md.dflash2->ensure_seq(0));
      }
    }

    // Drop clean file-backed mmap pages now that GPU weights are uploaded, preventing UBC swap on 8 GB Macs.
    mmap_src->drop_page_cache();

    const uint8_t* base = image.as<uint8_t>();
    md.final_norm = rebase_ptr(base, md.final_norm);
    md.lm_head.rebase(base);
    for (auto& ly : md.layers) {
      ly.input_norm = rebase_ptr(base, ly.input_norm);
      ly.post_attn_norm = rebase_ptr(base, ly.post_attn_norm);
      ly.qkv_proj.rebase(base);
      ly.q_proj.rebase(base);
      ly.k_proj.rebase(base);
      ly.v_proj.rebase(base);
      ly.o_proj.rebase(base);
      ly.gate_proj.rebase(base);
      ly.up_proj.rebase(base);
      ly.down_proj.rebase(base);
    }

    TS_LOG_INFO("%s: %.2f GiB GPU weights (%d physical x %d loops = %d effective/KV layers, host-mmap embed%s)",
                s.name.c_str(), static_cast<double>(ib.total_bytes()) / (1024.0 * 1024.0 * 1024.0), n_phys, num_loops,
                n_eff, md.dflash2 ? ", DFlash2 drafter active" : "");

    if (small_device && options.kv_type == lm::KvType::kFp16) {
      TS_LOG_WARN("%s: 8 GB class device (%.1f GiB) with fp16 KV across %d layers; pass --kv-dtype=turbo4 for ~30K-36K tokens",
                  s.name.c_str(), static_cast<double>(total_b) / (1024.0 * 1024.0 * 1024.0), n_eff);
    }

    md.mmap_source = std::move(mmap_src);

    const int max_pf_chunk = attention->max_prefill_tokens();
    auto fwd = std::make_unique<NanbeigeForward>(std::move(md), std::move(image), std::move(attention));

    lm::LmModel lm;
    lm.id = s.name;
    lm.max_context = s.max_context;
    lm.prefill_chunk = small_device ? 1024 : s.prefill_chunk;
    lm.max_prefill_chunk = max_pf_chunk;
    lm.kv_auto_limit = small_device ? kSmallDeviceKvLimit : s.kv_auto_limit;
    lm.forward = std::move(fwd);
    lm.sampler = std::move(sampler);
    lm.ops = std::make_unique<lm::BlockOps>();
    return lm;
  };
  return f;
}

}  // namespace family
}  // namespace ts
