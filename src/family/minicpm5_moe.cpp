// MiniCPM5 MoE family recipe and ForwardModel (MiniCPM5-15B-A2.5B).
// Supports BF16 and R2-1 mixed premix (NVFP4 routed experts, Q8G group-128 dense/embed/head, BF16/FP32 norms & routers),
// automatic GPU-resident vs NVMe-backed bounded VRAM LRU expert cache, and optional bundled 5-layer DSpark block drafter.
#include "family/minicpm5_moe.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "blocks/dspark_ops.h"
#include "blocks/gdn.h"
#include "blocks/linear.h"
#include "blocks/mlp.h"
#include "blocks/moe_ops.h"
#include "blocks/norm.h"
#include "blocks/nvfp4_format.h"
#include "blocks/qwen4_ops.h"
#include "core/log.h"
#include "kernels/dense/dense.h"
#include "lm/attention.h"
#include "lm/block_ops.h"
#include "lm/block_sampler.h"
#include "lm/kv_type.h"
#include "lm/step_blocks.h"
#include "weights/model_source.h"
#include "weights/sw2.h"

namespace ts {
namespace family {

namespace {

using weights::StDType;
using weights::StTensor;
using weights::TensorList;

constexpr const char* kId = "minicpm5_moe";
constexpr int kDsparkBlockSize = 7;
constexpr int kDsparkMaskTokenId = 5;
constexpr int kDsparkNumCaptures = 5;
constexpr std::array<int, kDsparkNumCaptures> kDsparkTargetLayers = {1, 7, 13, 19, 25};
constexpr size_t kKvAutoLimit = size_t{4} << 30;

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

inline float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

inline uint16_t f32_to_bf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
  const uint32_t r = 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>((u + r) >> 16);
}

inline float e4m3_to_f32_slow(uint8_t b) {
  const uint32_t sign = (b >> 7) & 1u;
  const uint32_t e = (b >> 3) & 0xfu;
  const uint32_t m = b & 0x7u;
  const float v = (e == 0) ? std::ldexp(static_cast<float>(m), -9)
                           : std::ldexp(static_cast<float>(8u + m), static_cast<int>(e) - 10);
  return sign ? -v : v;
}

inline const float* e4m3_lut() {
  static const struct Table {
    float v[256];
    Table() {
      for (int i = 0; i < 256; ++i) v[i] = e4m3_to_f32_slow(static_cast<uint8_t>(i));
    }
  } kTable;
  return kTable.v;
}

inline float e4m3_to_f32(uint8_t b) { return e4m3_lut()[b]; }

inline uint8_t f32_to_e4m3_pos(float v) {
  if (!(v > 0.0f)) return 0;
  if (v >= 448.0f) return 0x7eu;
  uint32_t u = 0;
  std::memcpy(&u, &v, 4);
  const int exp = static_cast<int>((u >> 23) & 0xffu) - 127;
  const uint32_t mant = u & 0x7fffffu;
  if (exp < -6) {
    // Subnormal E4M3: value = m * 2^-9, m in [0..7].
    const int q = static_cast<int>(std::lrintf(v * 512.0f));
    return static_cast<uint8_t>(std::max(0, std::min(7, q)));
  }
  int e4 = exp + 7;
  // Round 23-bit mantissa to 3 bits (nearest-even).
  const uint32_t round_bit = 1u << 19;
  uint32_t m3 = (mant + round_bit - 1u + ((mant >> 20) & 1u)) >> 20;
  if (m3 >= 8u) {
    m3 = 0;
    ++e4;
  }
  if (e4 > 15 || (e4 == 15 && m3 >= 7u)) return 0x7eu;
  return static_cast<uint8_t>((static_cast<uint32_t>(e4) << 3) | m3);
}

inline float read_scalar_f32(const StTensor* t) {
  if (!t || !t->data) return 1.0f;
  if (t->dtype == StDType::kF32) {
    float f = 1.0f;
    std::memcpy(&f, t->data, 4);
    return f;
  }
  if (t->dtype == StDType::kBF16) {
    uint16_t b = 0;
    std::memcpy(&b, t->data, 2);
    return bf16_to_f32(b);
  }
  return 1.0f;
}

template <typename T>
const T* rebase_ptr(const uint8_t* base, const T* p) {
  if (!p) return nullptr;
  return reinterpret_cast<const T*>(base + reinterpret_cast<uintptr_t>(p));
}

// ---- Unified Dense Matrix (BF16 / NVFP4 via blocks::linear, Q8G via kernels::dense::gemv) ----

struct DenseMatrix {
  bool is_q8 = false;
  blocks::MatrixDesc mat;
  kernels::dense::DenseWeights q8;

  int n() const { return is_q8 ? q8.n : mat.n; }
  int k() const { return is_q8 ? q8.k : mat.k; }
  bool valid() const { return is_q8 ? (q8.data != nullptr) : (mat.data != nullptr); }

  void rebase(const uint8_t* base) {
    if (is_q8) {
      q8.data = rebase_ptr(base, q8.data);
      q8.scales = rebase_ptr(base, q8.scales);
    } else {
      mat.data = rebase_ptr(base, mat.data);
      mat.scales = rebase_ptr(base, mat.scales);
    }
  }
};

Status run_linear(backend::Stream& s, const DenseMatrix& w, const uint16_t* x, int ldx, int tokens, void* y,
                  kernels::dense::DType y_type, int ldy, const void* residual = nullptr, int ld_residual = 0) {
  if (w.is_q8) {
    kernels::dense::GemvArgs ga;
    ga.w = w.q8;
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
  if (gate.is_q8 && up.is_q8) {
    if (tokens == 1) {
      kernels::dense::GemvArgs ga;
      ga.w = gate.q8;
      ga.w_up = up.q8;
      ga.x = h;
      ga.x_type = kernels::dense::DType::kBF16;
      ga.ldx = ldh;
      ga.batch = 1;
      ga.y = y;
      ga.y_type = kernels::dense::DType::kBF16;
      ga.ldy = ldy;
      ga.ep.glu = kernels::dense::GluKind::kSilu;
      return kernels::dense::gemv(s, ga);
    }
    // Split Q8G SwiGLU into two non-GLU calls for tokens >= 2 so Metal dispatches its fast Q8G kernels
    // (dense_q8_2r_batched_k for T=2..7, dense_q8_bf16_gemm_k AMX GEMM for T>=8).
    kernels::dense::GemvArgs ga_up;
    ga_up.w = up.q8;
    ga_up.x = h;
    ga_up.x_type = kernels::dense::DType::kBF16;
    ga_up.ldx = ldh;
    ga_up.batch = tokens;
    ga_up.y = y;
    ga_up.y_type = kernels::dense::DType::kBF16;
    ga_up.ldy = ldy;
    TS_RETURN_IF_ERROR(kernels::dense::gemv(s, ga_up));

    kernels::dense::GemvArgs ga_gate;
    ga_gate.w = gate.q8;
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

// ---- Host/Disk mmap Embedding Table (0 VRAM) ----

class HostEmbedTable {
 public:
  Status init(const weights::ModelSource& src, const std::string& name, int rows, int width) {
    if (rows <= 0 || width <= 0) return invalid_argument("minicpm5: invalid embedding dims [%d,%d]", rows, width);
    const TensorList& tl = src.tensors();
    const StTensor* w = tl.find(name);
    if (!w || !w->data || w->shape.size() != 2) return not_found("minicpm5: missing embedding '%s'", name.c_str());
    const int64_t want_cols = (w->dtype == StDType::kU8) ? (width / 2) : width;
    if ((w->dtype == StDType::kU8 && (width % 2) != 0) || w->shape[0] != rows || w->shape[1] != want_cols) {
      return invalid_argument("minicpm5: embedding '%s' shape [%lld,%lld] != [%d,%lld]", name.c_str(),
                              static_cast<long long>(w->shape[0]), static_cast<long long>(w->shape[1]), rows,
                              static_cast<long long>(want_cols));
    }
    rows_ = rows;
    width_ = width;
    dtype_ = w->dtype;
    data_ = w->data;
    madvise_range(data_, w->nbytes, MADV_RANDOM);
    if (dtype_ == StDType::kI8) {
      const size_t need_w = static_cast<size_t>(rows) * static_cast<size_t>(width);
      if (w->nbytes < need_w) {
        return invalid_argument("minicpm5: Q8 embedding '%s' truncated (%llu < %zu)", name.c_str(),
                                static_cast<unsigned long long>(w->nbytes), need_w);
      }
      const StTensor* sc = tl.find(name + "_q8_scale");
      if (!sc || !sc->data || sc->dtype != StDType::kF32 || sc->shape.size() != 2 || sc->shape[0] != rows ||
          sc->shape[1] <= 0) {
        return invalid_argument("minicpm5: Q8 embedding '%s' missing valid _q8_scale", name.c_str());
      }
      groups_ = static_cast<int>(sc->shape[1]);
      if (width_ % groups_ != 0) {
        return invalid_argument("minicpm5: Q8 embedding '%s' width %d not divisible by %d groups", name.c_str(), width_,
                                groups_);
      }
      const size_t need_sc = static_cast<size_t>(rows) * static_cast<size_t>(groups_) * sizeof(float);
      if (sc->nbytes < need_sc) {
        return invalid_argument("minicpm5: Q8 embedding '%s' scale truncated (%llu < %zu)", name.c_str(),
                                static_cast<unsigned long long>(sc->nbytes), need_sc);
      }
      scales_ = reinterpret_cast<const float*>(sc->data);
      madvise_range(sc->data, sc->nbytes, MADV_RANDOM);
      group_size_ = width_ / groups_;
    } else if (dtype_ == StDType::kU8) {
      const size_t need_w = static_cast<size_t>(rows) * static_cast<size_t>(width / 2);
      if (w->nbytes < need_w) {
        return invalid_argument("minicpm5: Q4 embedding '%s' truncated (%llu < %zu)", name.c_str(),
                                static_cast<unsigned long long>(w->nbytes), need_w);
      }
      const StTensor* sc = tl.find(name + "_q4_scale");
      if (!sc || !sc->data || sc->dtype != StDType::kF32 || sc->shape.size() != 2 || sc->shape[0] != rows ||
          sc->shape[1] <= 0) {
        return invalid_argument("minicpm5: Q4 embedding '%s' missing valid _q4_scale", name.c_str());
      }
      groups_ = static_cast<int>(sc->shape[1]);
      if (width_ % groups_ != 0 || ((width_ / groups_) % 2) != 0) {
        return invalid_argument("minicpm5: Q4 embedding '%s' width %d / %d groups must be an even group size",
                                name.c_str(), width_, groups_);
      }
      const size_t need_sc = static_cast<size_t>(rows) * static_cast<size_t>(groups_) * sizeof(float);
      if (sc->nbytes < need_sc) {
        return invalid_argument("minicpm5: Q4 embedding '%s' scale truncated (%llu < %zu)", name.c_str(),
                                static_cast<unsigned long long>(sc->nbytes), need_sc);
      }
      scales_ = reinterpret_cast<const float*>(sc->data);
      madvise_range(sc->data, sc->nbytes, MADV_RANDOM);
      group_size_ = width_ / groups_;
    } else if (dtype_ == StDType::kBF16) {
      const size_t need_w = static_cast<size_t>(rows) * static_cast<size_t>(width) * 2;
      if (w->nbytes < need_w) {
        return invalid_argument("minicpm5: BF16 embedding '%s' truncated (%llu < %zu)", name.c_str(),
                                static_cast<unsigned long long>(w->nbytes), need_w);
      }
    } else {
      return unimplemented("minicpm5: unsupported embedding dtype for '%s'", name.c_str());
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
      } else if (dtype_ == StDType::kU8) {
        const uint8_t* qrow = data_ + static_cast<size_t>(id) * static_cast<size_t>(width_ / 2);
        const float* srow = scales_ + static_cast<size_t>(id) * static_cast<size_t>(groups_);
        const int half_gs = group_size_ / 2;
        for (int g = 0; g < groups_; ++g) {
          const float sc = srow[g];
          const int base = g * group_size_;
          const int bbase = g * half_gs;
          for (int j = 0; j < half_gs; ++j) {
            const uint8_t b = qrow[bbase + j];
            const int q0 = static_cast<int>(b & 0xfu) - 8;
            const int q1 = static_cast<int>((b >> 4) & 0xfu) - 8;
            out[base + 2 * j + 0] = f32_to_bf16(static_cast<float>(q0) * sc);
            out[base + 2 * j + 1] = f32_to_bf16(static_cast<float>(q1) * sc);
          }
        }
      } else {
        const int8_t* qrow = reinterpret_cast<const int8_t*>(data_) + static_cast<size_t>(id) * static_cast<size_t>(width_);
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

// ---- Draft Head Shortlist & Matrix Row Slicing (mirrors Qwen4 MTP 64K shortlist) ----

constexpr int kDefaultDraftHeadRows = 65536;

int resolve_draft_head_rows(int head_rows) {
  int requested = kDefaultDraftHeadRows;
  if (const char* env = std::getenv("TS_DRAFT_HEAD_ROWS"); env && env[0] != '\0') {
    char* end = nullptr;
    const long v = std::strtol(env, &end, 10);
    if (end && end != env && *end == '\0') {
      if (v <= 0) return head_rows;
      requested = (v > head_rows) ? head_rows : static_cast<int>(v);
    }
  }
  if (requested <= 0 || requested >= head_rows) return head_rows;
  if (head_rows < 1024) return head_rows;
  if (requested < 1024) requested = 1024;
  return (requested / 256) * 256;
}

DenseMatrix slice_dense_rows(const DenseMatrix& w, int rows) {
  DenseMatrix s = w;
  if (s.is_q8) {
    if (rows < s.q8.n) s.q8.n = rows;
  } else if (rows < s.mat.n) {
    s.mat.n = rows;
    if (s.mat.num_segments > 0) {
      if (s.mat.segments[0].row_step == 2) {
        for (int i = 0; i < s.mat.num_segments; ++i) {
          if (s.mat.segments[i].row_end > rows) s.mat.segments[i].row_end = rows;
        }
      } else {
        int kept = 0;
        for (int i = 0; i < s.mat.num_segments; ++i) {
          if (s.mat.segments[i].row_begin >= rows) break;
          s.mat.segments[kept] = s.mat.segments[i];
          if (s.mat.segments[kept].row_end > rows) s.mat.segments[kept].row_end = rows;
          ++kept;
        }
        s.mat.num_segments = kept;
      }
    }
  }
  return s;
}

// ---- Routed Expert Source References & Packing Helper ----

struct ExpertTensorRef {
  const StTensor* gate_w = nullptr;
  const StTensor* gate_sc = nullptr;
  float gate_gs = 1.0f;

  const StTensor* up_w = nullptr;
  const StTensor* up_sc = nullptr;
  float up_gs = 1.0f;

  const StTensor* down_w = nullptr;
  const StTensor* down_sc = nullptr;
  float down_gs = 1.0f;
};

void load_tensor_bytes(void* dst, const uint8_t* src_ptr, size_t nbytes, int fd, const uint8_t* mmap_base) {
  if (fd >= 0 && mmap_base != nullptr && src_ptr >= mmap_base) {
    uint8_t* out = static_cast<uint8_t*>(dst);
    off_t off = static_cast<off_t>(src_ptr - mmap_base);
    size_t rem = nbytes;
    while (rem > 0) {
      const ssize_t n = ::pread(fd, out, rem, off);
      if (n <= 0) {
        std::memcpy(out, src_ptr + (nbytes - rem), rem);
        return;
      }
      out += n;
      off += n;
      rem -= static_cast<size_t>(n);
    }
    return;
  }
  std::memcpy(dst, src_ptr, nbytes);
}

inline bool is_routed_4bit(blocks::MoeExpertFormat fmt) {
  return fmt == blocks::MoeExpertFormat::kNVFP4 || fmt == blocks::MoeExpertFormat::kNF4_G64;
}

inline int routed_scale_group(blocks::MoeExpertFormat fmt) {
  return (fmt == blocks::MoeExpertFormat::kNF4_G64) ? 64 : 16;
}

inline const char* routed_format_name(blocks::MoeExpertFormat fmt) {
  switch (fmt) {
    case blocks::MoeExpertFormat::kNVFP4: return "NVFP4";
    case blocks::MoeExpertFormat::kNF4_G64: return "NF4_g64";
    case blocks::MoeExpertFormat::kFP8Block128: return "FP8_b128";
    default: return "BF16";
  }
}

// Packs one expert's (gate_proj, up_proj, down_proj) into row-major NVFP4, NF4_g64, or BF16 slot buffers
// matching MoeExpertsDesc (blocks/moe_ops.h). When fd >= 0 and all tensors lie within a single
// contiguous <= 2.5 MiB file span (true for alphabetically sorted .2sw files), reads the entire
// expert in ONE contiguous pread() syscall instead of 6 scattered IOs.
void pack_single_expert(const ExpertTensorRef& ref, blocks::MoeExpertFormat fmt, int moe_ffn, int width,
                        uint8_t* gu_codes_dst, uint8_t* gu_scales_dst, float* gu_gs_dst, uint8_t* dn_codes_dst,
                        uint8_t* dn_scales_dst, float* dn_gs_dst, int fd = -1, const uint8_t* mmap_base = nullptr) {
  const bool is_4bit = is_routed_4bit(fmt);
  const int group = routed_scale_group(fmt);
  const uint8_t* span_base = nullptr;
  thread_local std::vector<uint8_t> tl_span;
  if (fd >= 0 && mmap_base != nullptr && ref.gate_w->data >= mmap_base && ref.up_w->data >= mmap_base &&
      ref.down_w->data >= mmap_base) {
    const uint8_t* lo = std::min({ref.gate_w->data, ref.up_w->data, ref.down_w->data});
    const uint8_t* hi = std::max({ref.gate_w->data + ref.gate_w->nbytes, ref.up_w->data + ref.up_w->nbytes,
                                  ref.down_w->data + ref.down_w->nbytes});
    if (is_4bit && ref.gate_sc && ref.up_sc && ref.down_sc) {
      lo = std::min({lo, ref.gate_sc->data, ref.up_sc->data, ref.down_sc->data});
      hi = std::max({hi, ref.gate_sc->data + ref.gate_sc->nbytes, ref.up_sc->data + ref.up_sc->nbytes,
                     ref.down_sc->data + ref.down_sc->nbytes});
    }
    const size_t span_bytes = static_cast<size_t>(hi - lo);
    if (span_bytes > 0 && span_bytes <= (size_t{5} << 19)) {  // <= 2.5 MiB contiguous expert span
      if (tl_span.size() < span_bytes) tl_span.resize(span_bytes);
      load_tensor_bytes(tl_span.data(), lo, span_bytes, fd, mmap_base);
      span_base = lo;
    }
  }
  auto read_t = [&](void* dst, const uint8_t* src_ptr, size_t nbytes) {
    if (span_base != nullptr) {
      std::memcpy(dst, tl_span.data() + static_cast<size_t>(src_ptr - span_base), nbytes);
    } else {
      load_tensor_bytes(dst, src_ptr, nbytes, fd, mmap_base);
    }
  };

  if (!is_4bit) {
    const size_t half_gu = static_cast<size_t>(moe_ffn) * static_cast<size_t>(width) * 2;
    read_t(gu_codes_dst, ref.gate_w->data, half_gu);
    read_t(gu_codes_dst + half_gu, ref.up_w->data, half_gu);
    const size_t dn_bytes = static_cast<size_t>(width) * static_cast<size_t>(moe_ffn) * 2;
    read_t(dn_codes_dst, ref.down_w->data, dn_bytes);
    return;
  }

  // Combine gate and up global scales into a single expert-level global scale S_gu = max(S_g, S_u).
  const float s_gu = std::max(ref.gate_gs, ref.up_gs);
  *gu_gs_dst = s_gu;
  *dn_gs_dst = ref.down_gs;

  // Row-major gate_up codes [2 * moe_ffn, width / 2].
  const size_t half_gu_codes = static_cast<size_t>(moe_ffn) * static_cast<size_t>(width / 2);
  read_t(gu_codes_dst, ref.gate_w->data, half_gu_codes);
  read_t(gu_codes_dst + half_gu_codes, ref.up_w->data, half_gu_codes);

  // Row-major gate_up scales [2 * moe_ffn, width / group], rescaling the smaller-S half via a 256-byte LUT.
  const size_t half_sc_bytes = static_cast<size_t>(moe_ffn) * static_cast<size_t>(width / group);
  read_t(gu_scales_dst, ref.gate_sc->data, half_sc_bytes);
  if (s_gu > 0.0f && std::fabs(ref.gate_gs - s_gu) > 1e-7f * s_gu) {
    const float ratio = ref.gate_gs / s_gu;
    uint8_t remap[256];
    for (int v = 0; v < 256; ++v) remap[v] = f32_to_e4m3_pos(e4m3_to_f32(static_cast<uint8_t>(v)) * ratio);
    for (size_t i = 0; i < half_sc_bytes; ++i) gu_scales_dst[i] = remap[gu_scales_dst[i]];
  }

  uint8_t* u_sc_dst = gu_scales_dst + half_sc_bytes;
  read_t(u_sc_dst, ref.up_sc->data, half_sc_bytes);
  if (s_gu > 0.0f && std::fabs(ref.up_gs - s_gu) > 1e-7f * s_gu) {
    const float ratio = ref.up_gs / s_gu;
    uint8_t remap[256];
    for (int v = 0; v < 256; ++v) remap[v] = f32_to_e4m3_pos(e4m3_to_f32(static_cast<uint8_t>(v)) * ratio);
    for (size_t i = 0; i < half_sc_bytes; ++i) u_sc_dst[i] = remap[u_sc_dst[i]];
  }

  // Row-major down_proj [width, moe_ffn / 2] and scales [width, moe_ffn / group].
  const size_t dn_code_bytes = static_cast<size_t>(width) * static_cast<size_t>(moe_ffn / 2);
  const size_t dn_scale_bytes = static_cast<size_t>(width) * static_cast<size_t>(moe_ffn / group);
  read_t(dn_codes_dst, ref.down_w->data, dn_code_bytes);
  read_t(dn_scales_dst, ref.down_sc->data, dn_scale_bytes);
}

// ---- Bounded VRAM LRU Cache for NVMe-Offloaded Routed Experts ----

class NvmeExpertLruCache {
 public:
  Status init(backend::Device& dev, int num_moe_layers, int num_experts, int moe_ffn, int width,
              blocks::MoeExpertFormat fmt, int num_slots, std::vector<ExpertTensorRef> refs,
              const std::string& sw2_path = {}, const uint8_t* sw2_mmap_base = nullptr) {
    dev_ = &dev;
    num_moe_layers_ = num_moe_layers;
    num_experts_ = num_experts;
    moe_ffn_ = moe_ffn;
    width_ = width;
    fmt_ = fmt;
    const bool is_4bit = is_routed_4bit(fmt_);
    const int group = routed_scale_group(fmt_);
    num_slots_ = num_slots;
    refs_ = std::move(refs);
    mmap_base_ = sw2_mmap_base;

    if (!sw2_path.empty() && sw2_mmap_base != nullptr) {
      fd_ = ::open(sw2_path.c_str(), O_RDONLY);
#ifdef F_NOCACHE
      if (fd_ >= 0) {
        const long pages = ::sysconf(_SC_PHYS_PAGES);
        const long psize = ::sysconf(_SC_PAGESIZE);
        const uint64_t phys_b = (pages > 0 && psize > 0) ? (static_cast<uint64_t>(pages) * static_cast<uint64_t>(psize)) : 0;
        if (phys_b > 0 && phys_b <= (uint64_t{16} << 30)) {
          ::fcntl(fd_, F_NOCACHE, 1);
          TS_LOG_INFO("minicpm5 NVMe LRU: using pread() + F_NOCACHE (%.1f GiB RAM)",
                      static_cast<double>(phys_b) / (1024.0 * 1024.0 * 1024.0));
        }
      }
#endif
    }

    if (fd_ < 0) {
      // Fallback: advise kernel for random access on all routed expert mmap ranges.
      for (const auto& r : refs_) {
        if (r.gate_w && r.gate_w->data) madvise_range(r.gate_w->data, r.gate_w->nbytes, MADV_RANDOM);
        if (r.gate_sc && r.gate_sc->data) madvise_range(r.gate_sc->data, r.gate_sc->nbytes, MADV_RANDOM);
        if (r.up_w && r.up_w->data) madvise_range(r.up_w->data, r.up_w->nbytes, MADV_RANDOM);
        if (r.up_sc && r.up_sc->data) madvise_range(r.up_sc->data, r.up_sc->nbytes, MADV_RANDOM);
        if (r.down_w && r.down_w->data) madvise_range(r.down_w->data, r.down_w->nbytes, MADV_RANDOM);
        if (r.down_sc && r.down_sc->data) madvise_range(r.down_sc->data, r.down_sc->nbytes, MADV_RANDOM);
      }
    }

    if (is_4bit) {
      gu_code_bytes_ = static_cast<size_t>(2 * moe_ffn_) * static_cast<size_t>(width_ / 2);
      gu_scale_bytes_ = static_cast<size_t>(2 * moe_ffn_) * static_cast<size_t>(width_ / group);
      dn_code_bytes_ = static_cast<size_t>(width_) * static_cast<size_t>(moe_ffn_ / 2);
      dn_scale_bytes_ = static_cast<size_t>(width_) * static_cast<size_t>(moe_ffn_ / group);
    } else {
      gu_code_bytes_ = static_cast<size_t>(2 * moe_ffn_) * static_cast<size_t>(width_) * 2;
      gu_scale_bytes_ = 0;
      dn_code_bytes_ = static_cast<size_t>(width_) * static_cast<size_t>(moe_ffn_) * 2;
      dn_scale_bytes_ = 0;
    }

    TS_ASSIGN_OR_RETURN(gu_data_, dev.alloc(static_cast<size_t>(num_slots_) * gu_code_bytes_));
    TS_ASSIGN_OR_RETURN(dn_data_, dev.alloc(static_cast<size_t>(num_slots_) * dn_code_bytes_));
    if (is_4bit) {
      TS_ASSIGN_OR_RETURN(gu_scales_, dev.alloc(static_cast<size_t>(num_slots_) * gu_scale_bytes_));
      TS_ASSIGN_OR_RETURN(gu_gscales_, dev.alloc(static_cast<size_t>(num_slots_) * sizeof(float)));
      TS_ASSIGN_OR_RETURN(dn_scales_, dev.alloc(static_cast<size_t>(num_slots_) * dn_scale_bytes_));
      TS_ASSIGN_OR_RETURN(dn_gscales_, dev.alloc(static_cast<size_t>(num_slots_) * sizeof(float)));
    }

    gu_desc_.format = fmt_;
    gu_desc_.num_experts = num_slots_;
    gu_desc_.n = 2 * moe_ffn_;
    gu_desc_.k = width_;
    gu_desc_.data = gu_data_.data();
    gu_desc_.scales = is_4bit ? gu_scales_.data() : nullptr;
    gu_desc_.global_scales = is_4bit ? gu_gscales_.as<float>() : nullptr;
    gu_desc_.max_active_experts = num_experts_;

    dn_desc_.format = fmt_;
    dn_desc_.num_experts = num_slots_;
    dn_desc_.n = width_;
    dn_desc_.k = moe_ffn_;
    dn_desc_.data = dn_data_.data();
    dn_desc_.scales = is_4bit ? dn_scales_.data() : nullptr;
    dn_desc_.global_scales = is_4bit ? dn_gscales_.as<float>() : nullptr;
    dn_desc_.max_active_experts = num_experts_;

    key_to_slot_.assign(static_cast<size_t>(num_moe_layers_) * static_cast<size_t>(num_experts_), -1);
    key_freq_.assign(static_cast<size_t>(num_moe_layers_) * static_cast<size_t>(num_experts_), 0);
    slot_to_key_.assign(static_cast<size_t>(num_slots_), -1);
    slot_gen_.assign(static_cast<size_t>(num_slots_), 0);
    slot_pf_gen_.assign(static_cast<size_t>(num_slots_), 0);
    slot_hot_.assign(static_cast<size_t>(num_slots_), 0);
    slot_prev_.resize(static_cast<size_t>(num_slots_), -1);
    slot_next_.resize(static_cast<size_t>(num_slots_), -1);
    for (int s = 0; s < num_slots_; ++s) {
      slot_prev_[static_cast<size_t>(s)] = (s > 0) ? (s - 1) : -1;
      slot_next_[static_cast<size_t>(s)] = (s + 1 < num_slots_) ? (s + 1) : -1;
    }
    lru_head_ = (num_slots_ > 0) ? 0 : -1;
    lru_tail_ = (num_slots_ > 0) ? (num_slots_ - 1) : -1;

#if defined(TWOSTROKE_HAVE_METAL)
    direct_uma_ = dev.info().integrated;
#else
    direct_uma_ = false;
#endif
    if (!direct_uma_) {
      stage_gu_codes_.resize(gu_code_bytes_);
      stage_dn_codes_.resize(dn_code_bytes_);
      if (is_4bit) {
        stage_gu_scales_.resize(gu_scale_bytes_);
        stage_dn_scales_.resize(dn_scale_bytes_);
      }
    }
    return Status::ok();
  }

  ~NvmeExpertLruCache() {
    if (fd_ >= 0) ::close(fd_);
    if (hits_ + misses_ > 0) {
      const double rate = 100.0 * static_cast<double>(hits_) / static_cast<double>(hits_ + misses_);
      if (les_prefetched_ > 0) {
        const double pf_acc = 100.0 * static_cast<double>(les_pf_used_) / static_cast<double>(les_prefetched_);
        TS_LOG_INFO("minicpm5 NVMe LRU cache final stats: %llu hits, %llu misses (%.1f%% hit rate, %d slots; LES prefetched=%llu, used=%llu [%.1f%%])",
                    static_cast<unsigned long long>(hits_), static_cast<unsigned long long>(misses_), rate, num_slots_,
                    static_cast<unsigned long long>(les_prefetched_), static_cast<unsigned long long>(les_pf_used_), pf_acc);
      } else {
        TS_LOG_INFO("minicpm5 NVMe LRU cache final stats: %llu hits, %llu misses (%.1f%% hit rate, %d slots)",
                    static_cast<unsigned long long>(hits_), static_cast<unsigned long long>(misses_), rate, num_slots_);
      }
    }
  }

  struct MissItem {
    int key;
    int slot;
  };
  struct LayerPlan {
    std::vector<MissItem> misses;
    bool split_active = false;
    int max_h = 0;
    int max_m = 0;
  };

  bool direct_uma() const { return direct_uma_; }

  // Cross-layer LES 1.0 / 2.0 prefetch planner: pins resident predicted experts and allocates tail victim
  // slots for top-ranked predicted misses (outer loop by rank k so highest-confidence experts go first).
  // When pin_prev_layer is true, the previous plan_layer()'s generation stays pinned so in-flight GPU
  // MoE compute on layer L never races with CPU pread() of layer L+1's predicted misses.
  Status plan_prefetch(int moe_layer_idx, const int32_t* pred_ids, int T, int top_k, int les_topk, int max_pf,
                       bool pin_prev_layer, LayerPlan* plan) {
    plan->misses.clear();
    plan->split_active = false;
    plan->max_h = 0;
    plan->max_m = 0;

    const int use_k = std::max(0, std::min(les_topk, top_k));
    if (use_k <= 0 || max_pf <= 0) {
      pinned_active_gen_ = 0;
      return Status::ok();
    }

    pinned_active_gen_ = pin_prev_layer ? current_gen_ : 0;
    ++current_gen_;
    last_pf_gen_ = current_gen_;
    const int layer_base = moe_layer_idx * num_experts_;

    // Pass 1: pin already-resident predicted experts without altering hot/freq state.
    for (int k = 0; k < use_k; ++k) {
      for (int t = 0; t < T; ++t) {
        const int e = pred_ids[t * top_k + k];
        if (e < 0 || e >= num_experts_) continue;
        const int slot = key_to_slot_[static_cast<size_t>(layer_base + e)];
        if (slot >= 0) slot_gen_[static_cast<size_t>(slot)] = current_gen_;
      }
    }

    // Pass 2: assign tail victim slots for unique highest-confidence predicted misses up to max_pf.
    for (int k = 0; k < use_k && static_cast<int>(plan->misses.size()) < max_pf; ++k) {
      for (int t = 0; t < T && static_cast<int>(plan->misses.size()) < max_pf; ++t) {
        const int e = pred_ids[t * top_k + k];
        if (e < 0 || e >= num_experts_) continue;
        const int key = layer_base + e;
        if (key_to_slot_[static_cast<size_t>(key)] >= 0) continue;
        const int slot = pick_victim();
        if (slot < 0) return internal_error("minicpm5 LRU prefetch: no evictable slot (slots=%d)", num_slots_);
        const size_t sl = static_cast<size_t>(slot);
        const int old_key = slot_to_key_[sl];
        if (old_key >= 0) key_to_slot_[static_cast<size_t>(old_key)] = -1;

        key_to_slot_[static_cast<size_t>(key)] = slot;
        slot_to_key_[sl] = key;
        slot_gen_[sl] = current_gen_;
        slot_hot_[sl] = 0;
        slot_pf_gen_[sl] = current_gen_;
        move_to_tail(slot);
        plan->misses.push_back({key, slot});
        ++les_prefetched_;
      }
    }
    return Status::ok();
  }

  // Pass 1 + Pass 2: pin resident hits, pick disjoint victim slots for misses, remap ids_inout,
  // and optionally partition hits vs misses (T <= 8 on UMA) so GPU can execute shared + hit experts
  // concurrently while CPU loads missed experts from NVMe in load_planned_misses().
  Status plan_layer(int moe_layer_idx, int32_t* ids_inout, const float* weights_in, int T, int top_k,
                    int32_t* hit_ids_out, float* hit_w_out, int32_t* miss_ids_out, float* miss_w_out,
                    LayerPlan* plan) {
    plan->misses.clear();
    plan->split_active = false;
    plan->max_h = 0;
    plan->max_m = 0;

    pinned_active_gen_ = 0;
    ++current_gen_;
    if ((current_gen_ & 8191u) == 0u) {
      for (uint16_t& f : key_freq_) f >>= 1;
    }
    const int layer_base = moe_layer_idx * num_experts_;
    const int total_sel = T * top_k;
    const bool is_prefill = (T > 16);

    static const bool split_enabled = []() {
      const char* v = std::getenv("TS_MINICPM5_SPLIT");
      return !(v && v[0] == '0');
    }();
    bool was_hit_stack[128];
    const bool track_split =
        split_enabled && direct_uma_ && (T >= 1 && T <= 8) && (total_sel <= 128) && weights_in && hit_ids_out && miss_ids_out;

    // Pass 1: pin all currently resident experts so they cannot be evicted during this layer's misses.
    for (int i = 0; i < total_sel; ++i) {
      const int e = ids_inout[i];
      if (e < 0 || e >= num_experts_) {
        if (track_split) was_hit_stack[i] = false;
        continue;
      }
      const int key = layer_base + e;
      if (key_freq_[static_cast<size_t>(key)] < 65535u) ++key_freq_[static_cast<size_t>(key)];
      const int slot = key_to_slot_[static_cast<size_t>(key)];
      if (track_split) was_hit_stack[i] = (slot >= 0);
      if (slot >= 0) {
        const size_t sl = static_cast<size_t>(slot);
        if (slot_gen_[sl] != current_gen_) {
          if (last_pf_gen_ > 0 && slot_pf_gen_[sl] == last_pf_gen_) {
            ++les_pf_used_;
            slot_pf_gen_[sl] = 0;
          }
          slot_gen_[sl] = current_gen_;
          slot_hot_[sl] = static_cast<uint8_t>(std::min<int>(7, slot_hot_[sl] + 2));
          if (!is_prefill) move_to_mru(slot);
        }
      }
    }

    // Pass 2: assign frequency-aware victim slots for all unique misses and remap ids_inout.
    for (int i = 0; i < total_sel; ++i) {
      const int e = ids_inout[i];
      if (e < 0 || e >= num_experts_) {
        ids_inout[i] = 0;
        continue;
      }
      const int key = layer_base + e;
      int slot = key_to_slot_[static_cast<size_t>(key)];
      if (slot >= 0) {
        ++hits_;
        ids_inout[i] = slot;
        continue;
      }
      ++misses_;
      slot = pick_victim();
      if (slot < 0) return internal_error("minicpm5 LRU cache: no evictable slot (slots=%d)", num_slots_);
      const size_t sl = static_cast<size_t>(slot);
      const int old_key = slot_to_key_[sl];
      if (old_key >= 0) key_to_slot_[static_cast<size_t>(old_key)] = -1;

      key_to_slot_[static_cast<size_t>(key)] = slot;
      slot_to_key_[sl] = key;
      slot_gen_[sl] = current_gen_;
      slot_hot_[sl] = 0;
      if (!is_prefill) {
        move_to_mru(slot);
      } else {
        move_to_tail(slot);
      }
      ids_inout[i] = slot;
      plan->misses.push_back({key, slot});
    }

    // Pass 3: partition hits vs misses for overlapped GPU/NVMe execution when both sets are non-empty.
    if (track_split && !plan->misses.empty()) {
      int nh[8] = {};
      int nm[8] = {};
      int max_h = 0, max_m = 0;
      int fallback_hit_slot = -1;
      for (int t = 0; t < T; ++t) {
        for (int k = 0; k < top_k; ++k) {
          const int idx = t * top_k + k;
          if (was_hit_stack[idx]) {
            ++nh[t];
            if (fallback_hit_slot < 0) fallback_hit_slot = ids_inout[idx];
          } else {
            ++nm[t];
          }
        }
        max_h = std::max(max_h, nh[t]);
        max_m = std::max(max_m, nm[t]);
      }
      if (fallback_hit_slot >= 0 && max_h > 0 && max_m > 0 && (max_h + max_m) <= top_k + 8) {
        plan->split_active = true;
        plan->max_h = max_h;
        plan->max_m = max_m;
        for (int t = 0; t < T; ++t) {
          int hi = 0, mi = 0;
          for (int k = 0; k < top_k; ++k) {
            const int idx = t * top_k + k;
            if (was_hit_stack[idx]) {
              hit_ids_out[t * max_h + hi] = ids_inout[idx];
              hit_w_out[t * max_h + hi] = weights_in[idx];
              ++hi;
            } else {
              miss_ids_out[t * max_m + mi] = ids_inout[idx];
              miss_w_out[t * max_m + mi] = weights_in[idx];
              ++mi;
            }
          }
          for (; hi < max_h; ++hi) {
            hit_ids_out[t * max_h + hi] = fallback_hit_slot;
            hit_w_out[t * max_h + hi] = 0.0f;
          }
          for (; mi < max_m; ++mi) {
            miss_ids_out[t * max_m + mi] = fallback_hit_slot;
            miss_w_out[t * max_m + mi] = 0.0f;
          }
        }
      }
    }

    ++calls_;
    if (calls_ % 5400 == 0 && (hits_ + misses_) > 0) {
      const double rate = 100.0 * static_cast<double>(hits_) / static_cast<double>(hits_ + misses_);
      TS_LOG_INFO("minicpm5 NVMe LRU cache: %.1f%% hit rate (%llu hits / %llu misses)", rate,
                  static_cast<unsigned long long>(hits_), static_cast<unsigned long long>(misses_));
    }
    return Status::ok();
  }

  // Loads all planned misses from NVMe into their disjoint victim slots (safe to run concurrently
  // with GPU compute on shared + cached hit slots).
  Status load_planned_misses(const LayerPlan& plan) {
    const auto& misses = plan.misses;
    if (misses.empty()) return Status::ok();
    if (fd_ < 0) {
      for (const MissItem& m : misses) {
        const ExpertTensorRef& r = refs_[static_cast<size_t>(m.key)];
        if (r.gate_w && r.gate_w->data) madvise_range(r.gate_w->data, r.gate_w->nbytes, MADV_WILLNEED);
        if (r.gate_sc && r.gate_sc->data) madvise_range(r.gate_sc->data, r.gate_sc->nbytes, MADV_WILLNEED);
        if (r.up_w && r.up_w->data) madvise_range(r.up_w->data, r.up_w->nbytes, MADV_WILLNEED);
        if (r.up_sc && r.up_sc->data) madvise_range(r.up_sc->data, r.up_sc->nbytes, MADV_WILLNEED);
        if (r.down_w && r.down_w->data) madvise_range(r.down_w->data, r.down_w->nbytes, MADV_WILLNEED);
        if (r.down_sc && r.down_sc->data) madvise_range(r.down_sc->data, r.down_sc->nbytes, MADV_WILLNEED);
      }
    }

    const bool is_4bit = is_routed_4bit(fmt_);
    if (direct_uma_) {
      auto pack_direct = [&](size_t idx) {
        const MissItem& m = misses[idx];
        const size_t sl = static_cast<size_t>(m.slot);
        float dummy_gu = 1.0f;
        float dummy_dn = 1.0f;
        pack_single_expert(
            refs_[static_cast<size_t>(m.key)], fmt_, moe_ffn_, width_,
            gu_data_.as<uint8_t>() + sl * gu_code_bytes_,
            is_4bit ? (gu_scales_.as<uint8_t>() + sl * gu_scale_bytes_) : nullptr,
            is_4bit ? (gu_gscales_.as<float>() + sl) : &dummy_gu,
            dn_data_.as<uint8_t>() + sl * dn_code_bytes_,
            is_4bit ? (dn_scales_.as<uint8_t>() + sl * dn_scale_bytes_) : nullptr,
            is_4bit ? (dn_gscales_.as<float>() + sl) : &dummy_dn, fd_, mmap_base_);
      };

#ifdef __APPLE__
      if (misses.size() >= 2) {
        struct PackDirectCtx {
          decltype(pack_direct)* fn;
          static void run(void* raw, size_t idx) { (*static_cast<PackDirectCtx*>(raw)->fn)(idx); }
        };
        PackDirectCtx ctx{&pack_direct};
        dispatch_apply_f(misses.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &ctx,
                         &PackDirectCtx::run);
      } else
#endif
      {
        for (size_t i = 0; i < misses.size(); ++i) {
          pack_direct(i);
        }
      }
    } else {
      for (const MissItem& m : misses) {
        float gu_gs = 1.0f;
        float dn_gs = 1.0f;
        pack_single_expert(refs_[static_cast<size_t>(m.key)], fmt_, moe_ffn_, width_, stage_gu_codes_.data(),
                           is_4bit ? stage_gu_scales_.data() : nullptr, &gu_gs, stage_dn_codes_.data(),
                           is_4bit ? stage_dn_scales_.data() : nullptr, &dn_gs);

        const size_t sl = static_cast<size_t>(m.slot);
        TS_RETURN_IF_ERROR(
            dev_->copy_to_device(gu_data_, sl * gu_code_bytes_, stage_gu_codes_.data(), gu_code_bytes_));
        TS_RETURN_IF_ERROR(
            dev_->copy_to_device(dn_data_, sl * dn_code_bytes_, stage_dn_codes_.data(), dn_code_bytes_));
        if (is_4bit) {
          TS_RETURN_IF_ERROR(
              dev_->copy_to_device(gu_scales_, sl * gu_scale_bytes_, stage_gu_scales_.data(), gu_scale_bytes_));
          TS_RETURN_IF_ERROR(dev_->copy_to_device(gu_gscales_, sl * sizeof(float), &gu_gs, sizeof(float)));
          TS_RETURN_IF_ERROR(
              dev_->copy_to_device(dn_scales_, sl * dn_scale_bytes_, stage_dn_scales_.data(), dn_scale_bytes_));
          TS_RETURN_IF_ERROR(dev_->copy_to_device(dn_gscales_, sl * sizeof(float), &dn_gs, sizeof(float)));
        }
      }
    }
    return Status::ok();
  }

  const blocks::MoeExpertsDesc& gate_up_desc() const { return gu_desc_; }
  const blocks::MoeExpertsDesc& down_desc() const { return dn_desc_; }
  int num_slots() const { return num_slots_; }

  size_t total_bytes() const {
    return static_cast<size_t>(num_slots_) *
           (gu_code_bytes_ + gu_scale_bytes_ + dn_code_bytes_ + dn_scale_bytes_ + (is_routed_4bit(fmt_) ? 8u : 0u));
  }

 private:
  void move_to_mru(int slot) {
    if (slot == lru_head_) return;
    const size_t sl = static_cast<size_t>(slot);
    const int prev = slot_prev_[sl];
    const int next = slot_next_[sl];
    if (prev >= 0) slot_next_[static_cast<size_t>(prev)] = next;
    if (next >= 0) {
      slot_prev_[static_cast<size_t>(next)] = prev;
    } else {
      lru_tail_ = prev;
    }
    slot_prev_[sl] = -1;
    slot_next_[sl] = lru_head_;
    if (lru_head_ >= 0) slot_prev_[static_cast<size_t>(lru_head_)] = slot;
    lru_head_ = slot;
    if (lru_tail_ < 0) lru_tail_ = slot;
  }

  void move_to_tail(int slot) {
    if (slot == lru_tail_) return;
    const size_t sl = static_cast<size_t>(slot);
    const int prev = slot_prev_[sl];
    const int next = slot_next_[sl];
    if (prev >= 0) {
      slot_next_[static_cast<size_t>(prev)] = next;
    } else {
      lru_head_ = next;
    }
    if (next >= 0) slot_prev_[static_cast<size_t>(next)] = prev;
    slot_prev_[sl] = lru_tail_;
    slot_next_[sl] = -1;
    if (lru_tail_ >= 0) slot_next_[static_cast<size_t>(lru_tail_)] = slot;
    lru_tail_ = slot;
    if (lru_head_ < 0) lru_head_ = slot;
  }

  int pick_victim() {
    constexpr int kMaxScan = 64;
    int scanned = 0;
    int best_slot = -1;
    uint32_t best_score = UINT32_MAX;
    for (int cur = lru_tail_; cur >= 0; cur = slot_prev_[static_cast<size_t>(cur)]) {
      const size_t sl = static_cast<size_t>(cur);
      if (slot_gen_[sl] == current_gen_ || (pinned_active_gen_ != 0 && slot_gen_[sl] == pinned_active_gen_)) continue;
      const int k = slot_to_key_[sl];
      if (k < 0) return cur;  // free slot
      const uint32_t freq = static_cast<uint32_t>(key_freq_[static_cast<size_t>(k)]);
      const uint32_t score = (static_cast<uint32_t>(slot_hot_[sl]) << 16) | freq;
      if (score == 0) return cur;
      if (score < best_score) {
        best_score = score;
        best_slot = cur;
      }
      if (slot_hot_[sl] > 0) --slot_hot_[sl];
      if (++scanned >= kMaxScan) break;
    }
    return best_slot;
  }

  backend::Device* dev_ = nullptr;
  int fd_ = -1;
  const uint8_t* mmap_base_ = nullptr;
  int num_moe_layers_ = 0;
  int num_experts_ = 0;
  int moe_ffn_ = 0;
  int width_ = 0;
  blocks::MoeExpertFormat fmt_ = blocks::MoeExpertFormat::kNVFP4;
  bool direct_uma_ = false;
  int num_slots_ = 0;

  size_t gu_code_bytes_ = 0;
  size_t gu_scale_bytes_ = 0;
  size_t dn_code_bytes_ = 0;
  size_t dn_scale_bytes_ = 0;

  std::vector<ExpertTensorRef> refs_;
  backend::Buffer gu_data_, gu_scales_, gu_gscales_;
  backend::Buffer dn_data_, dn_scales_, dn_gscales_;
  blocks::MoeExpertsDesc gu_desc_, dn_desc_;

  std::vector<int> key_to_slot_;
  std::vector<uint16_t> key_freq_;
  std::vector<int> slot_to_key_;
  std::vector<uint64_t> slot_gen_;
  std::vector<uint64_t> slot_pf_gen_;
  std::vector<uint8_t> slot_hot_;
  std::vector<int> slot_prev_;
  std::vector<int> slot_next_;
  int lru_head_ = -1;
  int lru_tail_ = -1;
  uint64_t current_gen_ = 0;
  uint64_t pinned_active_gen_ = 0;
  uint64_t last_pf_gen_ = 0;
  uint64_t hits_ = 0;
  uint64_t misses_ = 0;
  uint64_t les_prefetched_ = 0;
  uint64_t les_pf_used_ = 0;
  uint64_t calls_ = 0;

  std::vector<uint8_t> stage_gu_codes_, stage_gu_scales_;
  std::vector<uint8_t> stage_dn_codes_, stage_dn_scales_;
};

// ---- Model Layer & DSpark Structs ----

struct Minicpm5Layer {
  bool is_moe = false;
  int moe_index = -1;

  const uint16_t* input_norm = nullptr;      // [width] BF16
  const uint16_t* post_attn_norm = nullptr;  // [width] BF16

  DenseMatrix qkv_proj;  // optional fused Q8G [q_rows + 2*kv_dim, width]
  DenseMatrix q_proj;    // [2*q_dim, width] (gated) or [q_dim, width] (ungated)
  DenseMatrix k_proj;    // [kv_dim, width]
  DenseMatrix v_proj;    // [kv_dim, width]
  DenseMatrix o_proj;    // [width, q_dim]

  // Dense MLP (L0)
  DenseMatrix dense_gate;
  DenseMatrix dense_up;
  DenseMatrix dense_down;

  // MoE (L1..27)
  DenseMatrix router;                  // [num_experts, width] BF16
  const float* router_bias = nullptr;  // [num_experts] F32
  DenseMatrix shared_gate;             // [shared_ffn, width]
  DenseMatrix shared_up;               // [shared_ffn, width]
  DenseMatrix shared_down;             // [width, shared_ffn]

  // Optional LES 2.0 trained prefetch predictor [num_experts, 2*width] BF16 (concatenated [W_pred, W_prev]),
  // populated only when use_lru_cache == true and blk.L.ffn_gate_inp_pred.weight is packed in .2sw.
  const uint16_t* les_pred_w = nullptr;
  bool les_pred_has_prev = false;

  // Full-GPU routed experts (populated only when !use_lru_cache)
  blocks::MoeExpertsDesc gpu_gate_up;
  blocks::MoeExpertsDesc gpu_down;
};

struct DsparkLayer {
  const uint16_t* input_norm = nullptr;
  const uint16_t* post_attn_norm = nullptr;
  const float* q_norm = nullptr;
  const float* k_norm = nullptr;

  DenseMatrix q_proj, k_proj, v_proj, o_proj;
  DenseMatrix gate_proj, up_proj, down_proj;
};

struct DsparkWeights {
  bool present = false;
  int n_layers = 5;
  int n_heads = 0;
  int n_kv_heads = 0;
  int head_dim = 128;
  int ffn = 0;
  int markov_dim = 256;
  double rope_theta = 5e6;
  double rms_eps = 1e-6;

  DenseMatrix fc;                         // [width, 5 * width]
  const float* hidden_norm = nullptr;     // [width] F32
  const uint16_t* final_norm = nullptr;   // [width] BF16
  std::vector<DsparkLayer> layers;
  DenseMatrix markov_w2;                  // [vocab, markov_dim]
  // GPU-resident markov_w1 table (~18 MB NVFP4, loaded only when --spec is enabled) for zero-sync Markov drafting.
  const void* markov_w1_data = nullptr;
  const void* markov_w1_scales = nullptr;
  float markov_w1_gscale = 1.0f;
  int markov_w1_dtype = 0;  // 0=BF16, 1=Q8, 2=NVFP4
  int markov_w1_rows = 0;
  int markov_w1_q8_group = 128;
};

struct Minicpm5ModelData {
  int width = 0;
  int ffn = 0;
  int heads = 0;
  int kv_heads = 0;
  int head_dim = 0;
  int attn_groups = 1;  // 2 when heads/kv_heads == 16 (2x 16:2 passes)
  int sub_heads = 0;    // heads / attn_groups
  bool use_gated_attention = true;

  int num_experts = 160;
  int top_k = 16;
  int moe_ffn = 512;
  int shared_ffn = 512;
  float routed_scaling_factor = 3.66f;
  blocks::MoeExpertFormat routed_fmt = blocks::MoeExpertFormat::kBF16;

  int embed_rows = 0;
  int sample_rows = 0;
  int head_rows = 0;
  double rms_eps = 1e-6;
  blocks::StateLayout state;
  lm::AttentionSpec attention;

  std::unique_ptr<weights::ModelSource> mmap_source;  // kept alive for host embed, LRU cache, and markov_w1
  HostEmbedTable embed;
  const uint16_t* final_norm = nullptr;  // [width] BF16
  DenseMatrix lm_head;                   // [head_rows, width]
  std::vector<Minicpm5Layer> layers;

  // Optional GPU-resident routed experts buffer OR NVMe LRU cache.
  bool use_lru_cache = false;
  backend::Buffer gpu_routed_buf;
  std::unique_ptr<NvmeExpertLruCache> lru_cache;
  bool has_les_predictor = false;
  backend::Buffer les_pred_buf;

  DsparkWeights dspark;
};

// ---- Weight Image Builder for Pinned Non-Routed Weights ----

class Minicpm5ImageBuilder {
 public:
  explicit Minicpm5ImageBuilder(const TensorList& tl) : tl_(tl) {}

  Result<const uint16_t*> add_bf16_vec(const std::string& name, int expected_len) {
    const StTensor* t = tl_.find(name);
    if (!t || !t->data) return not_found("minicpm5: missing tensor '%s'", name.c_str());
    const int64_t n = t->shape.empty() ? 0 : t->shape[0];
    if (n != expected_len)
      return invalid_argument("minicpm5: '%s' len %lld != %d", name.c_str(), static_cast<long long>(n), expected_len);
    UploadEntry e;
    e.src = t;
    e.convert_f32_to_bf16 = (t->dtype == StDType::kF32);
    if (t->dtype != StDType::kBF16 && t->dtype != StDType::kF32)
      return unimplemented("minicpm5: unsupported vector dtype for '%s'", name.c_str());
    e.nbytes = static_cast<size_t>(expected_len) * 2;
    e.offset = up256(total_bytes_);
    total_bytes_ = e.offset + e.nbytes;
    entries_.push_back(e);
    return reinterpret_cast<const uint16_t*>(e.offset);
  }

  const void* add_raw_tensor(const StTensor* t, size_t nbytes) {
    UploadEntry e;
    e.src = t;
    e.nbytes = nbytes;
    e.offset = up256(total_bytes_);
    total_bytes_ = e.offset + e.nbytes;
    entries_.push_back(e);
    return reinterpret_cast<const void*>(e.offset);
  }

  Result<const float*> add_f32_vec(const std::string& name, int expected_len) {
    const StTensor* t = tl_.find(name);
    if (!t || !t->data) return not_found("minicpm5: missing tensor '%s'", name.c_str());
    const int64_t n = t->shape.empty() ? 0 : t->shape[0];
    if (n != expected_len)
      return invalid_argument("minicpm5: '%s' len %lld != %d", name.c_str(), static_cast<long long>(n), expected_len);
    UploadEntry e;
    e.src = t;
    e.convert_bf16_to_f32 = (t->dtype == StDType::kBF16);
    if (t->dtype != StDType::kF32 && t->dtype != StDType::kBF16)
      return unimplemented("minicpm5: unsupported f32 vector dtype for '%s'", name.c_str());
    e.nbytes = static_cast<size_t>(expected_len) * 4;
    e.offset = up256(total_bytes_);
    total_bytes_ = e.offset + e.nbytes;
    entries_.push_back(e);
    return reinterpret_cast<const float*>(e.offset);
  }

  // Adds a 2D matrix (BF16, F32->BF16, Q8G, or NVFP4).
  // Optional transforms:
  //   - deinterleave_q_perm: for gated q_proj [2*H*D, K], de-interleaves [H, 2, D] into [Q, Gate] and permutes H heads.
  //   - permute_o_cols: for o_proj [width, H*D], permutes the H column head-blocks of size D.
  Result<DenseMatrix> add_dense(const std::string& base, int n, int k, bool deinterleave_q = false,
                                const std::vector<int>* head_perm = nullptr, bool permute_o_cols = false,
                                int head_dim = 128, int slice_rows = 0) {
    const StTensor* w = tl_.find(base + ".weight");
    if (!w || !w->data) return not_found("minicpm5: missing weight '%s.weight'", base.c_str());
    if (w->shape.size() != 2 || n <= 0 || k <= 0)
      return invalid_argument("minicpm5: weight '%s.weight' must be rank-2 with positive dims", base.c_str());

    const int use_n = (slice_rows > 0 && slice_rows < n) ? slice_rows : n;
    if (use_n <= 0) return invalid_argument("minicpm5: invalid row count %d for '%s'", use_n, base.c_str());
    DenseMatrix dm;

    if (w->dtype == StDType::kI8) {
      if (w->shape[0] < use_n || w->shape[1] != k)
        return invalid_argument("minicpm5: Q8 '%s' shape [%lld,%lld] incompatible with [%d,%d]", base.c_str(),
                                static_cast<long long>(w->shape[0]), static_cast<long long>(w->shape[1]), use_n, k);
      const size_t need_w = static_cast<size_t>(use_n) * static_cast<size_t>(k);
      if (w->nbytes < need_w)
        return invalid_argument("minicpm5: Q8 '%s' truncated (%llu < %zu)", base.c_str(),
                                static_cast<unsigned long long>(w->nbytes), need_w);
      const StTensor* sc = tl_.find(base + ".weight_q8_scale");
      if (!sc || !sc->data || sc->dtype != StDType::kF32 || sc->shape.size() != 2 || sc->shape[0] < use_n ||
          sc->shape[1] <= 0)
        return invalid_argument("minicpm5: Q8 '%s' missing valid .weight_q8_scale", base.c_str());
      const int groups = static_cast<int>(sc->shape[1]);
      if (k % groups != 0)
        return invalid_argument("minicpm5: Q8 '%s' k=%d not divisible by %d groups", base.c_str(), k, groups);
      const size_t need_sc = static_cast<size_t>(use_n) * static_cast<size_t>(groups) * sizeof(float);
      if (sc->nbytes < need_sc)
        return invalid_argument("minicpm5: Q8 '%s' scale truncated (%llu < %zu)", base.c_str(),
                                static_cast<unsigned long long>(sc->nbytes), need_sc);
      const int group_size = k / groups;
      if (permute_o_cols && head_dim % group_size != 0)
        return invalid_argument("minicpm5: o_proj head_dim %d not divisible by Q8 group %d", head_dim, group_size);

      dm.is_q8 = true;
      dm.q8.type = kernels::dense::WeightType::kQ8;
      dm.q8.n = use_n;
      dm.q8.k = k;
      dm.q8.group = group_size;

      UploadEntry ew;
      ew.src = w;
      ew.nbytes = need_w;
      ew.offset = up256(total_bytes_);
      ew.rows = use_n;
      ew.cols = k;
      ew.elem_bytes = 1;
      ew.deinterleave_q = deinterleave_q;
      ew.permute_o_cols = permute_o_cols;
      ew.head_dim = head_dim;
      if (head_perm) ew.head_perm = *head_perm;
      total_bytes_ = ew.offset + ew.nbytes;
      entries_.push_back(std::move(ew));

      UploadEntry es;
      es.src = sc;
      es.nbytes = need_sc;
      es.offset = up256(total_bytes_);
      es.rows = use_n;
      es.cols = groups;
      es.elem_bytes = sizeof(float);
      es.deinterleave_q = deinterleave_q;
      es.permute_o_cols = permute_o_cols;
      es.head_dim = permute_o_cols ? (head_dim / group_size) : head_dim;
      if (head_perm) es.head_perm = *head_perm;
      total_bytes_ = es.offset + es.nbytes;
      entries_.push_back(std::move(es));

      dm.q8.data = reinterpret_cast<const void*>(entries_[entries_.size() - 2].offset);
      dm.q8.scales = reinterpret_cast<const float*>(entries_[entries_.size() - 1].offset);
      return dm;
    }

    if (w->dtype == StDType::kU8) {
      if (deinterleave_q || permute_o_cols || (head_perm && !head_perm->empty())) {
        return unimplemented("minicpm5: NVFP4 weight '%s' does not support Q deinterleave or head permutation",
                             base.c_str());
      }
      const StTensor* sc = tl_.find(base + ".weight_scale");
      const StTensor* gs = tl_.find(base + ".weight_scale_2");
      if (!sc || !sc->data || !gs || !gs->data)
        return invalid_argument("minicpm5: NVFP4 '%s' missing scale tensors", base.c_str());
      TS_RETURN_IF_ERROR(blocks::nvfp4::check_shape(use_n, k, base.c_str()));
      if (w->shape[0] < use_n || w->shape[1] != k / 2)
        return invalid_argument("minicpm5: NVFP4 '%s' shape [%lld,%lld] incompatible with [%d,%d]", base.c_str(),
                                static_cast<long long>(w->shape[0]), static_cast<long long>(w->shape[1]), use_n, k / 2);
      if (sc->dtype != StDType::kF8E4M3 || sc->shape.size() != 2 || sc->shape[0] < use_n || sc->shape[1] != k / 16)
        return invalid_argument("minicpm5: NVFP4 '%s' invalid .weight_scale shape or dtype", base.c_str());
      const size_t need_c = blocks::nvfp4::code_bytes(use_n, k);
      const size_t need_s = blocks::nvfp4::scale_bytes(use_n, k);
      if (w->nbytes < need_c || sc->nbytes < need_s)
        return invalid_argument("minicpm5: NVFP4 '%s' truncated tensor data", base.c_str());

      dm.is_q8 = false;
      dm.mat.n = use_n;
      dm.mat.k = k;
      dm.mat.format = blocks::MatrixFormat::kNVFP4;

      UploadEntry ec;
      ec.src = w;
      ec.nbytes = need_c;
      ec.offset = up256(total_bytes_);
      ec.rows = use_n;
      ec.cols = k / 2;
      ec.elem_bytes = 1;
      ec.pack_nvfp4_codes = true;
      total_bytes_ = ec.offset + ec.nbytes;
      entries_.push_back(std::move(ec));

      UploadEntry es;
      es.src = sc;
      es.nbytes = need_s;
      es.offset = up256(total_bytes_);
      es.rows = use_n;
      es.cols = k / 16;
      es.elem_bytes = 1;
      es.pack_nvfp4_scales = true;
      total_bytes_ = es.offset + es.nbytes;
      entries_.push_back(std::move(es));

      dm.mat.data = reinterpret_cast<const void*>(entries_[entries_.size() - 2].offset);
      dm.mat.scales = reinterpret_cast<const void*>(entries_[entries_.size() - 1].offset);
      dm.mat.num_segments = 1;
      dm.mat.segments[0] = {0, use_n, 1, read_scalar_f32(gs)};
      return dm;
    }

    if (w->dtype == StDType::kBF16 || w->dtype == StDType::kF32) {
      if (w->shape[0] < use_n || w->shape[1] != k)
        return invalid_argument("minicpm5: dense '%s' shape [%lld,%lld] incompatible with [%d,%d]", base.c_str(),
                                static_cast<long long>(w->shape[0]), static_cast<long long>(w->shape[1]), use_n, k);
      const size_t src_elem = (w->dtype == StDType::kF32) ? 4u : 2u;
      const size_t need_src = static_cast<size_t>(use_n) * static_cast<size_t>(k) * src_elem;
      if (w->nbytes < need_src)
        return invalid_argument("minicpm5: dense '%s' truncated (%llu < %zu)", base.c_str(),
                                static_cast<unsigned long long>(w->nbytes), need_src);
      dm.is_q8 = false;
      dm.mat.n = use_n;
      dm.mat.k = k;
      dm.mat.format = blocks::MatrixFormat::kBF16;

      UploadEntry ew;
      ew.src = w;
      ew.convert_f32_to_bf16 = (w->dtype == StDType::kF32);
      ew.nbytes = static_cast<size_t>(use_n) * static_cast<size_t>(k) * 2;
      ew.offset = up256(total_bytes_);
      ew.rows = use_n;
      ew.cols = k;
      ew.elem_bytes = 2;
      ew.deinterleave_q = deinterleave_q;
      ew.permute_o_cols = permute_o_cols;
      ew.head_dim = head_dim;
      if (head_perm) ew.head_perm = *head_perm;
      total_bytes_ = ew.offset + ew.nbytes;
      entries_.push_back(std::move(ew));

      dm.mat.data = reinterpret_cast<const void*>(entries_.back().offset);
      return dm;
    }

    return unimplemented("minicpm5: unsupported dtype for '%s'", base.c_str());
  }

  // Attempts to stack Q, K, V projections into one contiguous Q8G DenseMatrix when all three are Q8G
  // with matching group size. Returns an invalid DenseMatrix (is_q8 == false) if non-Q8G so the caller
  // can fall back to separate add_dense() calls.
  Result<DenseMatrix> try_add_stacked_q8_qkv(const std::string& q_base, int q_rows, const std::string& k_base,
                                             int kv_dim, const std::string& v_base, int k, bool deinterleave_q,
                                             const std::vector<int>* head_perm, int head_dim) {
    const StTensor* qw = tl_.find(q_base + ".weight");
    const StTensor* kw = tl_.find(k_base + ".weight");
    const StTensor* vw = tl_.find(v_base + ".weight");
    if (!qw || !kw || !vw || !qw->data || !kw->data || !vw->data) return DenseMatrix{};
    if (qw->dtype != StDType::kI8 || kw->dtype != StDType::kI8 || vw->dtype != StDType::kI8) return DenseMatrix{};

    const StTensor* qsc = tl_.find(q_base + ".weight_q8_scale");
    const StTensor* ksc = tl_.find(k_base + ".weight_q8_scale");
    const StTensor* vsc = tl_.find(v_base + ".weight_q8_scale");
    if (!qsc || !ksc || !vsc || !qsc->data || !ksc->data || !vsc->data) return DenseMatrix{};
    if (qsc->dtype != StDType::kF32 || ksc->dtype != StDType::kF32 || vsc->dtype != StDType::kF32) return DenseMatrix{};
    if (qsc->shape.size() != 2 || ksc->shape.size() != 2 || vsc->shape.size() != 2) return DenseMatrix{};
    const int groups = static_cast<int>(qsc->shape[1]);
    if (groups <= 0 || k % groups != 0 || ksc->shape[1] != groups || vsc->shape[1] != groups) return DenseMatrix{};

    auto check_part = [&](const StTensor* w, const StTensor* sc, int rows, const std::string& name) -> Status {
      if (w->shape.size() != 2 || w->shape[0] < rows || w->shape[1] != k)
        return invalid_argument("minicpm5: Q8 '%s' shape incompatible with [%d,%d]", name.c_str(), rows, k);
      const size_t need_w = static_cast<size_t>(rows) * static_cast<size_t>(k);
      if (w->nbytes < need_w) return invalid_argument("minicpm5: Q8 '%s' truncated", name.c_str());
      const size_t need_sc = static_cast<size_t>(rows) * static_cast<size_t>(groups) * sizeof(float);
      if (sc->shape[0] < rows || sc->nbytes < need_sc)
        return invalid_argument("minicpm5: Q8 '%s' scale truncated", name.c_str());
      return Status::ok();
    };
    TS_RETURN_IF_ERROR(check_part(qw, qsc, q_rows, q_base));
    TS_RETURN_IF_ERROR(check_part(kw, ksc, kv_dim, k_base));
    TS_RETURN_IF_ERROR(check_part(vw, vsc, kv_dim, v_base));

    const int group_size = k / groups;
    const int total_rows = q_rows + 2 * kv_dim;
    const size_t q_w_bytes = static_cast<size_t>(q_rows) * static_cast<size_t>(k);
    const size_t kv_w_bytes = static_cast<size_t>(kv_dim) * static_cast<size_t>(k);
    const size_t q_sc_bytes = static_cast<size_t>(q_rows) * static_cast<size_t>(groups) * sizeof(float);
    const size_t kv_sc_bytes = static_cast<size_t>(kv_dim) * static_cast<size_t>(groups) * sizeof(float);

    const size_t data_base = up256(total_bytes_);
    UploadEntry ew_q;
    ew_q.src = qw;
    ew_q.nbytes = q_w_bytes;
    ew_q.offset = data_base;
    ew_q.rows = q_rows;
    ew_q.cols = k;
    ew_q.elem_bytes = 1;
    ew_q.deinterleave_q = deinterleave_q;
    ew_q.head_dim = head_dim;
    if (head_perm) ew_q.head_perm = *head_perm;
    entries_.push_back(std::move(ew_q));

    UploadEntry ew_k;
    ew_k.src = kw;
    ew_k.nbytes = kv_w_bytes;
    ew_k.offset = data_base + q_w_bytes;
    ew_k.rows = kv_dim;
    ew_k.cols = k;
    ew_k.elem_bytes = 1;
    entries_.push_back(std::move(ew_k));

    UploadEntry ew_v;
    ew_v.src = vw;
    ew_v.nbytes = kv_w_bytes;
    ew_v.offset = data_base + q_w_bytes + kv_w_bytes;
    ew_v.rows = kv_dim;
    ew_v.cols = k;
    ew_v.elem_bytes = 1;
    entries_.push_back(std::move(ew_v));
    total_bytes_ = data_base + q_w_bytes + 2 * kv_w_bytes;

    const size_t sc_base = up256(total_bytes_);
    UploadEntry es_q;
    es_q.src = qsc;
    es_q.nbytes = q_sc_bytes;
    es_q.offset = sc_base;
    es_q.rows = q_rows;
    es_q.cols = groups;
    es_q.elem_bytes = sizeof(float);
    es_q.deinterleave_q = deinterleave_q;
    es_q.head_dim = head_dim;
    if (head_perm) es_q.head_perm = *head_perm;
    entries_.push_back(std::move(es_q));

    UploadEntry es_k;
    es_k.src = ksc;
    es_k.nbytes = kv_sc_bytes;
    es_k.offset = sc_base + q_sc_bytes;
    es_k.rows = kv_dim;
    es_k.cols = groups;
    es_k.elem_bytes = sizeof(float);
    entries_.push_back(std::move(es_k));

    UploadEntry es_v;
    es_v.src = vsc;
    es_v.nbytes = kv_sc_bytes;
    es_v.offset = sc_base + q_sc_bytes + kv_sc_bytes;
    es_v.rows = kv_dim;
    es_v.cols = groups;
    es_v.elem_bytes = sizeof(float);
    entries_.push_back(std::move(es_v));
    total_bytes_ = sc_base + q_sc_bytes + 2 * kv_sc_bytes;

    DenseMatrix dm;
    dm.is_q8 = true;
    dm.q8.type = kernels::dense::WeightType::kQ8;
    dm.q8.n = total_rows;
    dm.q8.k = k;
    dm.q8.group = group_size;
    dm.q8.data = reinterpret_cast<const void*>(data_base);
    dm.q8.scales = reinterpret_cast<const float*>(sc_base);
    return dm;
  }

  size_t total_bytes() const { return total_bytes_; }

  Result<backend::Buffer> upload(backend::Device& dev, backend::Stream& s) {
    TS_ASSIGN_OR_RETURN(backend::Buffer img, dev.alloc(std::max<size_t>(total_bytes_, 256)));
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

    std::vector<uint8_t> stage, tmp;
    for (const UploadEntry& e : entries_) {
      const bool has_perm = !e.head_perm.empty();
      if (!e.convert_f32_to_bf16 && !e.convert_bf16_to_f32 && !e.pack_nvfp4_codes && !e.pack_nvfp4_scales &&
          !e.deinterleave_q && !e.permute_o_cols && !has_perm) {
        TS_RETURN_IF_ERROR(upload_pinned(e.offset, e.src->data, e.nbytes));
        continue;
      }

      const uint8_t* src_ptr = e.src->data;
      if (e.convert_f32_to_bf16) {
        const size_t cnt = e.nbytes / 2;
        tmp.resize(e.nbytes);
        uint16_t* dst16 = reinterpret_cast<uint16_t*>(tmp.data());
        for (size_t i = 0; i < cnt; ++i) {
          float f = 0.0f;
          std::memcpy(&f, e.src->data + i * 4, 4);
          dst16[i] = f32_to_bf16(f);
        }
        src_ptr = tmp.data();
      } else if (e.convert_bf16_to_f32) {
        const size_t cnt = e.nbytes / 4;
        tmp.resize(e.nbytes);
        float* dst32 = reinterpret_cast<float*>(tmp.data());
        for (size_t i = 0; i < cnt; ++i) {
          uint16_t b = 0;
          std::memcpy(&b, e.src->data + i * 2, 2);
          dst32[i] = bf16_to_f32(b);
        }
        src_ptr = tmp.data();
      }

      stage.resize(e.nbytes);
      if (e.deinterleave_q) {
        // Source rows are [H, 2, head_dim]; dest is [Q(H in head_perm order), Gate(H in head_perm order)].
        const size_t rb = static_cast<size_t>(e.cols) * e.elem_bytes;
        const size_t chunk = static_cast<size_t>(e.head_dim) * rb;
        const int H = e.rows / (2 * e.head_dim);
        const size_t half = static_cast<size_t>(H) * chunk;
        for (int dh = 0; dh < H; ++dh) {
          const int sh = has_perm ? e.head_perm[static_cast<size_t>(dh)] : dh;
          std::memcpy(stage.data() + static_cast<size_t>(dh) * chunk,
                      src_ptr + static_cast<size_t>(2 * sh) * chunk, chunk);
          std::memcpy(stage.data() + half + static_cast<size_t>(dh) * chunk,
                      src_ptr + static_cast<size_t>(2 * sh + 1) * chunk, chunk);
        }
      } else if (has_perm && !e.permute_o_cols) {
        // Non-gated q_proj row head permutation: [H, head_dim] -> permuted H.
        const size_t rb = static_cast<size_t>(e.cols) * e.elem_bytes;
        const size_t chunk = static_cast<size_t>(e.head_dim) * rb;
        const int H = e.rows / e.head_dim;
        for (int dh = 0; dh < H; ++dh) {
          const int sh = e.head_perm[static_cast<size_t>(dh)];
          std::memcpy(stage.data() + static_cast<size_t>(dh) * chunk,
                      src_ptr + static_cast<size_t>(sh) * chunk, chunk);
        }
      } else if (e.permute_o_cols && has_perm) {
        // Permute H input head-blocks of size e.head_dim along columns for every row.
        const size_t rb = static_cast<size_t>(e.cols) * e.elem_bytes;
        const size_t blk_bytes = static_cast<size_t>(e.head_dim) * e.elem_bytes;
        const int H = static_cast<int>(e.head_perm.size());
        for (int r = 0; r < e.rows; ++r) {
          const uint8_t* sr = src_ptr + static_cast<size_t>(r) * rb;
          uint8_t* dr = stage.data() + static_cast<size_t>(r) * rb;
          for (int dh = 0; dh < H; ++dh) {
            const int sh = e.head_perm[static_cast<size_t>(dh)];
            std::memcpy(dr + static_cast<size_t>(dh) * blk_bytes, sr + static_cast<size_t>(sh) * blk_bytes, blk_bytes);
          }
        }
      } else if (e.pack_nvfp4_codes) {
        blocks::nvfp4::pack_codes(src_ptr, e.cols * 2, 0, e.rows, stage.data());
      } else if (e.pack_nvfp4_scales) {
        blocks::nvfp4::pack_scales(src_ptr, e.cols * 16, 0, e.rows, stage.data());
      } else {
        std::memcpy(stage.data(), src_ptr, e.nbytes);
      }
      TS_RETURN_IF_ERROR(upload_pinned(e.offset, stage.data(), e.nbytes));
    }
    return img;
  }

 private:
  struct UploadEntry {
    const StTensor* src = nullptr;
    size_t offset = 0;
    size_t nbytes = 0;
    int rows = 0;
    int cols = 0;
    size_t elem_bytes = 1;
    bool convert_f32_to_bf16 = false;
    bool convert_bf16_to_f32 = false;
    bool pack_nvfp4_codes = false;
    bool pack_nvfp4_scales = false;
    bool deinterleave_q = false;
    bool permute_o_cols = false;
    int head_dim = 128;
    std::vector<int> head_perm;
  };

  const TensorList& tl_;
  std::vector<UploadEntry> entries_;
  size_t total_bytes_ = 256;  // Reserve offset 0 so valid rebased pointers are never nullptr.
};

// ---- MiniCPM5 ForwardModel ----

class Minicpm5MoeForward final : public lm::ForwardModel {
 public:
  Minicpm5MoeForward(Minicpm5ModelData data, backend::Buffer image, std::unique_ptr<lm::Attention> attention)
      : d_(std::move(data)), image_(std::move(image)), attention_(std::move(attention)) {}

  lm::ModelShape shape() const override { return {d_.embed_rows, d_.sample_rows, up64(d_.head_rows)}; }
  blocks::StateLayout state() const override { return d_.state; }
  bool has_block_draft() const override { return d_.dspark.present; }
  int max_draft() const override { return d_.dspark.present ? (kDsparkBlockSize - 1) : 0; }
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
    const int qkv_width = (d_.use_gated_attention ? 2 * q_dim : q_dim) + 2 * kv_dim;
    const int max_mlp = std::max({d_.ffn, d_.shared_ffn, d_.dspark.present ? d_.dspark.ffn : 0});

    ld_x_ = up64(W);
    ld_qkv_ = up64(qkv_width);
    ld_att_ = up64(q_dim);
    ld_mlp_ = up64(max_mlp);

    TS_ASSIGN_OR_RETURN(x_, device.alloc(static_cast<size_t>(T) * ld_x_ * 2));
    TS_ASSIGN_OR_RETURN(h_, device.alloc(static_cast<size_t>(T) * ld_x_ * 2));
    TS_ASSIGN_OR_RETURN(qkv_, device.alloc(static_cast<size_t>(T) * ld_qkv_ * 2));
    TS_ASSIGN_OR_RETURN(att_, device.alloc(static_cast<size_t>(T) * ld_att_ * 2));
    TS_ASSIGN_OR_RETURN(mlp_act_, device.alloc(static_cast<size_t>(T) * ld_mlp_ * 2));
    TS_ASSIGN_OR_RETURN(shared_out_, device.alloc(static_cast<size_t>(T) * ld_x_ * 2));

    // MoE router + active expert scratch (stride must equal num_experts for moe_topk_sigmoid_bias).
    ld_router_ = d_.num_experts;
    TS_ASSIGN_OR_RETURN(router_logits_, device.alloc(static_cast<size_t>(T) * ld_router_ * 2));
    TS_ASSIGN_OR_RETURN(topk_ids_, device.alloc(static_cast<size_t>(T) * d_.top_k * sizeof(int32_t)));
    TS_ASSIGN_OR_RETURN(topk_weights_, device.alloc(static_cast<size_t>(T) * d_.top_k * sizeof(float)));
    TS_ASSIGN_OR_RETURN(topk_ids_hit_, device.alloc(static_cast<size_t>(8) * d_.top_k * sizeof(int32_t)));
    TS_ASSIGN_OR_RETURN(topk_weights_hit_, device.alloc(static_cast<size_t>(8) * d_.top_k * sizeof(float)));
    TS_ASSIGN_OR_RETURN(topk_ids_miss_, device.alloc(static_cast<size_t>(8) * d_.top_k * sizeof(int32_t)));
    TS_ASSIGN_OR_RETURN(topk_weights_miss_, device.alloc(static_cast<size_t>(8) * d_.top_k * sizeof(float)));
    TS_ASSIGN_OR_RETURN(prefetch_ids_, device.alloc(static_cast<size_t>(8) * d_.top_k * sizeof(int32_t)));
    TS_ASSIGN_OR_RETURN(prefetch_weights_, device.alloc(static_cast<size_t>(8) * d_.top_k * sizeof(float)));
    if (d_.use_lru_cache && d_.has_les_predictor) {
      TS_ASSIGN_OR_RETURN(les_prev_state_, device.alloc(d_.layers.size() * static_cast<size_t>(ld_x_) * sizeof(uint16_t)));
      TS_ASSIGN_OR_RETURN(les_in_, device.alloc(static_cast<size_t>(8) * static_cast<size_t>(2 * W) * sizeof(uint16_t)));
      std::vector<uint8_t> zeros(les_prev_state_.size(), 0);
      TS_RETURN_IF_ERROR(device.copy_to_device(les_prev_state_, 0, zeros.data(), zeros.size()));
    }
    TS_ASSIGN_OR_RETURN(moe_act_, device.alloc(static_cast<size_t>(T) * d_.top_k * d_.moe_ffn * 2));

    const int scratch_experts = d_.use_lru_cache ? d_.lru_cache->num_slots() : d_.num_experts;
    TS_ASSIGN_OR_RETURN(moe_offsets_, device.alloc(static_cast<size_t>(scratch_experts + 1) * sizeof(int32_t)));
    TS_ASSIGN_OR_RETURN(moe_tks_, device.alloc(static_cast<size_t>(T) * d_.top_k * sizeof(int32_t)));
    TS_ASSIGN_OR_RETURN(moe_accum_, device.alloc(static_cast<size_t>(T) * W * sizeof(float)));
    TS_ASSIGN_OR_RETURN(moe_active_experts_, device.alloc(static_cast<size_t>(scratch_experts) * sizeof(int32_t)));
    moe_scratch_.expert_offsets = moe_offsets_.as<int32_t>();
    moe_scratch_.expert_tks = moe_tks_.as<int32_t>();
    moe_scratch_.down_accum = moe_accum_.as<float>();
    moe_scratch_.active_experts = moe_active_experts_.as<int32_t>();

    // Final norm for head rows.
    TS_ASSIGN_OR_RETURN(h_head_, device.alloc(static_cast<size_t>(std::max(R, T)) * ld_x_ * 2));

    // Pinned host staging buffer for CPU-dequantized token embeddings (zero per-step staging alloc).
    TS_ASSIGN_OR_RETURN(
        h_embed_stage_,
        device.alloc(static_cast<size_t>(T) * ld_x_ * sizeof(uint16_t), backend::MemoryKind::kHostPinned));
    h_topk_ids_.resize(static_cast<size_t>(T) * d_.top_k);
    if (const char* pe = std::getenv("TS_MINICPM5_PROFILE"); pe && pe[0] == '1') {
      prof_enabled_ = true;
    }

    // Optional DSpark drafter buffers.
    if (d_.dspark.present) {
      draft_head_rows_ = resolve_draft_head_rows(d_.head_rows);
      TS_LOG_INFO("minicpm5: dspark draft head %d/%d rows (GPU zero-sync Markov)", draft_head_rows_, d_.head_rows);
      dspark_max_ctx_ = std::min(limits.max_context, d_.use_lru_cache ? 4096 : 16384);
      const int dw = d_.width;
      const int d_kv = d_.dspark.n_kv_heads * d_.dspark.head_dim;
      const int d_q = d_.dspark.n_heads * d_.dspark.head_dim;

      TS_ASSIGN_OR_RETURN(ds_hs_cat_, device.alloc(static_cast<size_t>(T) * kDsparkNumCaptures * dw * 2));
      TS_ASSIGN_OR_RETURN(ds_proj_, device.alloc(static_cast<size_t>(T) * ld_x_ * 2));
      TS_ASSIGN_OR_RETURN(ds_kv_tmp_, device.alloc(static_cast<size_t>(T) * up64(d_kv) * 2));
      TS_ASSIGN_OR_RETURN(ds_v_tmp_, device.alloc(static_cast<size_t>(T) * up64(d_kv) * 2));
      TS_ASSIGN_OR_RETURN(ds_tok_idx_buf_, device.alloc(static_cast<size_t>(T) * sizeof(int32_t)));
      TS_ASSIGN_OR_RETURN(ds_dst_pos_buf_, device.alloc(static_cast<size_t>(T) * sizeof(int32_t)));

      // Block drafting (B = 7) device scratch.
      TS_ASSIGN_OR_RETURN(ds_blk_h_, device.alloc(static_cast<size_t>(kDsparkBlockSize) * ld_x_ * 2));
      TS_ASSIGN_OR_RETURN(ds_blk_norm_, device.alloc(static_cast<size_t>(kDsparkBlockSize) * ld_x_ * 2));
      TS_ASSIGN_OR_RETURN(ds_blk_q_, device.alloc(static_cast<size_t>(kDsparkBlockSize) * up64(d_q) * 2));
      TS_ASSIGN_OR_RETURN(ds_blk_k_, device.alloc(static_cast<size_t>(kDsparkBlockSize) * up64(d_kv) * 2));
      TS_ASSIGN_OR_RETURN(ds_blk_v_, device.alloc(static_cast<size_t>(kDsparkBlockSize) * up64(d_kv) * 2));
      TS_ASSIGN_OR_RETURN(ds_blk_att_, device.alloc(static_cast<size_t>(kDsparkBlockSize) * up64(d_q) * 2));
      TS_ASSIGN_OR_RETURN(ds_blk_logits_, device.alloc(static_cast<size_t>(kDsparkBlockSize) * up64(d_.head_rows) * 4));
      TS_ASSIGN_OR_RETURN(ds_markov_emb_, device.alloc(static_cast<size_t>(up64(d_.dspark.markov_dim)) * 2));
      TS_ASSIGN_OR_RETURN(ds_i32_xfer_, device.alloc(static_cast<size_t>(std::max(64, R * (kDsparkBlockSize + 1))) * 4));
      TS_ASSIGN_OR_RETURN(ds_blk_step_buf_, device.alloc(256));

      // Per-sequence GPU context KV cache (lazily allocated per active seq to keep VRAM bounded)
      // plus per-sequence fed token history [max_seqs][dspark_max_ctx_] for exact DSpark alignment.
      ds_ctx_k_gpu_.resize(static_cast<size_t>(limits.max_seqs));
      ds_ctx_v_gpu_.resize(static_cast<size_t>(limits.max_seqs));
      ds_fed_toks_.resize(static_cast<size_t>(limits.max_seqs));
      for (int sq = 0; sq < limits.max_seqs; ++sq) {
        ds_fed_toks_[static_cast<size_t>(sq)].resize(static_cast<size_t>(dspark_max_ctx_), 0);
      }

      // Initialize a reusable static 7-token StepView/SeqView on device for blocks::rmsnorm inside draft_block().
      std::vector<int32_t> meta(64, 0);
      // Layout inside ds_blk_step_buf_:
      //   [0..7): tok_row = 0..6
      //   [8..15): row_seq = 0..6
      //   [16..23): cap = 1000000
      //   [24..31): error = 0
      for (int i = 0; i < kDsparkBlockSize; ++i) {
        meta[static_cast<size_t>(i)] = i;
        meta[static_cast<size_t>(8 + i)] = i;
        meta[static_cast<size_t>(16 + i)] = 1000000;
        meta[static_cast<size_t>(24 + i)] = 0;
      }
      TS_RETURN_IF_ERROR(device.copy_to_device(ds_blk_step_buf_, 0, meta.data(), 256));
    }
    return Status::ok();
  }

  Status prepare_step(backend::Stream& s, const lm::ForwardArgs& a) override {
    const int T = a.step.tokens;
    if (T <= 0) return Status::ok();
    if (T > limits_.max_tokens) {
      return invalid_argument("minicpm5: step tokens %d exceeds max_tokens %d", T, limits_.max_tokens);
    }
    if (!a.host_input_ids) return invalid_argument("minicpm5: prepare_step requires host_input_ids");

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

    // Track active single-sequence ID for LES 2.0 previous-token ffn_norm state.
    if (d_.use_lru_cache && d_.has_les_predictor) {
      les_cur_seq_ = (a.step.rows == 1 && a.host_row_seq) ? a.host_row_seq[0] : -1;
      if (les_cur_seq_ < 0 || les_cur_seq_ != les_prev_seq_) {
        if (d_.lru_cache->direct_uma() && s.idle()) {
          std::memset(les_prev_state_.data(), 0, les_prev_state_.size());
        } else {
          std::vector<uint8_t> zeros(les_prev_state_.size(), 0);
          TS_RETURN_IF_ERROR(device_->copy_to_device_async(les_prev_state_, 0, zeros.data(), zeros.size(), s));
        }
        les_prev_seq_ = les_cur_seq_;
      }
    }

    // Cache host step metadata and fed token IDs for DSpark context KV capture (if enabled).
    if (d_.dspark.present && a.capture_drafter && a.host_row_seq && a.host_row_npast) {
      cached_rows_ = a.step.rows;
      cached_row_seq_.assign(a.host_row_seq, a.host_row_seq + a.step.rows);
      cached_row_npast_.assign(a.host_row_npast, a.host_row_npast + a.step.rows);
      cached_row_ntok_.resize(static_cast<size_t>(a.step.rows));
      cached_row_tok0_.resize(static_cast<size_t>(a.step.rows));
      for (int r = 0; r < a.step.rows; ++r) {
        const int ntok = (a.host_row_ntok && !a.step.decode) ? a.host_row_ntok[r] : 1;
        const int tok0 = (a.host_row_tok0 && !a.step.decode) ? a.host_row_tok0[r] : r;
        cached_row_ntok_[static_cast<size_t>(r)] = ntok;
        cached_row_tok0_[static_cast<size_t>(r)] = tok0;
        const int seq = a.host_row_seq[r];
        const int npast = a.host_row_npast[r];
        if (seq >= 0 && seq < limits_.max_seqs) {
          for (int j = 0; j < ntok; ++j) {
            const int pos = npast + j;
            if (pos >= 0 && pos < dspark_max_ctx_ && tok0 + j < T) {
              ds_fed_toks_[static_cast<size_t>(seq)][static_cast<size_t>(pos)] = a.host_input_ids[tok0 + j];
            }
          }
        }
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
    const int sub_q_dim = d_.sub_heads * d_.head_dim;
    const int q_proj_rows = d_.use_gated_attention ? (2 * q_dim) : q_dim;
    const bool do_capture = d_.dspark.present && a.capture_drafter && cached_rows_ > 0;
    int capture_idx = 0;

    uint16_t* x = x_.as<uint16_t>();
    uint16_t* h = h_.as<uint16_t>();
    uint16_t* qkv = qkv_.as<uint16_t>();
    uint16_t* att = att_.as<uint16_t>();
    uint16_t* mlp_act = mlp_act_.as<uint16_t>();
    uint16_t* shared_out = shared_out_.as<uint16_t>();

    const bool prof = prof_enabled_;
    static const bool timing = []() {
      const char* v = std::getenv("TS_MINICPM5_TIMING");
      return v && v[0] == '1';
    }();
    static const bool les_enabled = []() {
      const char* v = std::getenv("TS_MINICPM5_LES");
      return !(v && v[0] == '0');
    }();
    static const bool les_force_v1 = []() {
      const char* v = std::getenv("TS_MINICPM5_LES_V1");
      return v && v[0] == '1';
    }();
    static const int les_topk_env = []() {
      const char* v = std::getenv("TS_MINICPM5_LES_TOPK");
      return (v && v[0]) ? std::atoi(v) : 0;
    }();
    static const int les_max_pf = []() {
      const char* v = std::getenv("TS_MINICPM5_LES_MAX");
      return (v && v[0]) ? std::atoi(v) : 4;
    }();
    using Clock = std::chrono::steady_clock;
    const auto t_fwd_start = timing ? Clock::now() : Clock::time_point{};
    double t_sync_wait = 0, t_lru_cpu = 0;
    double t_qkv = 0, t_attn = 0, t_o = 0, t_sh = 0, t_rtr = 0, t_lru = 0, t_mgu = 0, t_mdn = 0, t_cap = 0, t_hd = 0;
    auto mark = [&](double* acc, std::chrono::steady_clock::time_point* prev) -> Status {
      if (!prof) return Status::ok();
      TS_RETURN_IF_ERROR(s.synchronize());
      const auto now = std::chrono::steady_clock::now();
      *acc += std::chrono::duration<double, std::milli>(now - *prev).count();
      *prev = now;
      return Status::ok();
    };
    auto t0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (prof) TS_RETURN_IF_ERROR(s.synchronize());
    if (prof) t0 = std::chrono::steady_clock::now();

    const bool do_les_step =
        les_enabled && d_.use_lru_cache && d_.lru_cache->direct_uma() && (T >= 1 && T <= 8);
    const bool use_les2 = d_.has_les_predictor && !les_force_v1;
    const int les_topk = (les_topk_env > 0) ? les_topk_env : (use_les2 ? 12 : 10);
    const int eff_max_pf = (T > 1) ? std::min(les_max_pf * 2, 8) : les_max_pf;
    NvmeExpertLruCache::LayerPlan pending_pf_plan;
    bool have_pending_pf = false;

    auto enqueue_next_les_pred = [&](size_t next_li) -> Status {
      const Minicpm5Layer& nly = d_.layers[next_li];
      if (use_les2 && nly.les_pred_w && (W & 7) == 0 && (ld_x_ & 7) == 0) {
        if (nly.les_pred_has_prev) {
          // Pack [h_cur[t], prev_state[next_li]] -> les_in_[t][0..2W) and run fused [160, 2W] BF16 GEMV.
          TS_RETURN_IF_ERROR(blocks::dspark_capture_layer(s, h, ld_x_, les_in_.as<uint16_t>(), 2 * W, 0, T, W));
          const uint16_t* prev_row = les_prev_state_.as<uint16_t>() + next_li * static_cast<size_t>(ld_x_);
          for (int t = 0; t < T; ++t) {
            TS_RETURN_IF_ERROR(blocks::dspark_capture_layer(
                s, prev_row, ld_x_, les_in_.as<uint16_t>() + static_cast<size_t>(t) * static_cast<size_t>(2 * W),
                2 * W, 1, 1, W));
          }
          TS_RETURN_IF_ERROR(blocks::qwen4_router_sgate_bf16(s, nly.les_pred_w, les_in_.as<uint16_t>(), 2 * W,
                                                             router_logits_.as<uint16_t>(), ld_router_, T,
                                                             d_.num_experts, 2 * W));
        } else {
          TS_RETURN_IF_ERROR(blocks::qwen4_router_sgate_bf16(s, nly.les_pred_w, h, ld_x_,
                                                             router_logits_.as<uint16_t>(), ld_router_, T,
                                                             d_.num_experts, W));
        }
      } else if (!nly.router.is_q8 && nly.router.mat.format == blocks::MatrixFormat::kBF16 && (W & 7) == 0 &&
                 (ld_x_ & 7) == 0) {
        TS_RETURN_IF_ERROR(blocks::qwen4_router_sgate_bf16(
            s, reinterpret_cast<const uint16_t*>(nly.router.mat.data), h, ld_x_, router_logits_.as<uint16_t>(),
            ld_router_, T, d_.num_experts, W));
      } else {
        TS_RETURN_IF_ERROR(run_linear(s, nly.router, h, ld_x_, T, router_logits_.as<uint16_t>(),
                                      kernels::dense::DType::kBF16, ld_router_));
      }
      return blocks::moe_topk_sigmoid_bias(s, router_logits_.as<uint16_t>(), nly.router_bias, T, d_.num_experts,
                                           d_.top_k, d_.routed_scaling_factor, prefetch_ids_.as<int32_t>(),
                                           prefetch_weights_.as<float>());
    };

    for (size_t li = 0; li < d_.layers.size(); ++li) {
      const Minicpm5Layer& ly = d_.layers[li];

      // 1. Input RMSNorm: x -> h
      blocks::NormArgs na;
      na.x = x;
      na.x_type = kernels::dense::DType::kBF16;
      na.ldx = ld_x_;
      na.gain = ly.input_norm;
      na.width = W;
      na.eps = static_cast<float>(d_.rms_eps);
      na.step = a.step;
      na.seqs = a.seqs;
      na.h = h;
      na.ldh = ld_x_;
      TS_RETURN_IF_ERROR(blocks::rmsnorm(s, na));

      // 2. Q (or Q+Gate), K, V projections into qkv buffer [T][ld_qkv_].
      if (ly.qkv_proj.is_q8) {
        TS_RETURN_IF_ERROR(
            run_linear(s, ly.qkv_proj, h, ld_x_, T, qkv, kernels::dense::DType::kBF16, ld_qkv_));
      } else {
        TS_RETURN_IF_ERROR(
            run_linear(s, ly.q_proj, h, ld_x_, T, qkv, kernels::dense::DType::kBF16, ld_qkv_));
        TS_RETURN_IF_ERROR(
            run_linear(s, ly.k_proj, h, ld_x_, T, qkv + q_proj_rows, kernels::dense::DType::kBF16, ld_qkv_));
        TS_RETURN_IF_ERROR(
            run_linear(s, ly.v_proj, h, ld_x_, T, qkv + q_proj_rows + kv_dim, kernels::dense::DType::kBF16, ld_qkv_));
      }
      TS_RETURN_IF_ERROR(mark(&t_qkv, &t0));

      // 3. GQA Attention (split into attn_groups passes of <= 8 Q heads per KV head; no QK-norm).
      for (int g = 0; g < d_.attn_groups; ++g) {
        lm::AttentionArgs aa;
        aa.step = a.step;
        aa.seqs = a.seqs;
        aa.kv = a.kv;
        aa.kv_layer = static_cast<int>(li);
        aa.q_gain = nullptr;
        aa.k_gain = nullptr;
        aa.qkv = qkv + g * sub_q_dim;
        aa.qkv_ld = ld_qkv_;
        aa.k_off = q_proj_rows - g * sub_q_dim;
        aa.v_off = q_proj_rows + kv_dim - g * sub_q_dim;
        aa.out = att + g * sub_q_dim;
        aa.out_ld = ld_att_;
        TS_RETURN_IF_ERROR(attention_->run(s, aa));
      }

      // 4. Optional sigmoid output gate (apply_silu_gate computes y *= sigmoid(gate)).
      if (d_.use_gated_attention) {
        TS_RETURN_IF_ERROR(blocks::apply_silu_gate(s, att, ld_att_, qkv + q_dim, ld_qkv_, T, q_dim));
      }
      TS_RETURN_IF_ERROR(mark(&t_attn, &t0));

      // 5. O projection + residual add into x.
      TS_RETURN_IF_ERROR(
          run_linear(s, ly.o_proj, att, ld_att_, T, x, kernels::dense::DType::kBF16, ld_x_, x, ld_x_));

      // 6. Post-attention RMSNorm: x -> h
      na.gain = ly.post_attn_norm;
      TS_RETURN_IF_ERROR(blocks::rmsnorm(s, na));
      TS_RETURN_IF_ERROR(mark(&t_o, &t0));

      // Save this layer's ffn_norm (last token row) for the NEXT token's LES 2.0 _prev term.
      // Safe here because layer li-1 already read les_prev_state_[li] in an earlier op.
      if (d_.use_lru_cache && d_.has_les_predictor && ly.is_moe && les_cur_seq_ >= 0) {
        TS_RETURN_IF_ERROR(blocks::dspark_capture_layer(
            s, h + static_cast<size_t>(T - 1) * static_cast<size_t>(ld_x_), ld_x_,
            les_prev_state_.as<uint16_t>() + li * static_cast<size_t>(ld_x_), ld_x_, 0, 1, W));
      }

      const bool pred_next = do_les_step && (li + 1 < d_.layers.size()) && d_.layers[li + 1].is_moe;

      // 7. Dense MLP (L0) or Sparse MoE + Ungated Shared Expert (L1..27).
      if (!ly.is_moe) {
        if (pred_next) {
          TS_RETURN_IF_ERROR(enqueue_next_les_pred(li + 1));
          const auto ts0 = timing ? Clock::now() : Clock::time_point{};
          TS_RETURN_IF_ERROR(s.synchronize());
          if (timing) t_sync_wait += std::chrono::duration<double, std::milli>(Clock::now() - ts0).count();
          TS_RETURN_IF_ERROR(d_.lru_cache->plan_prefetch(d_.layers[li + 1].moe_index, prefetch_ids_.as<int32_t>(), T,
                                                         d_.top_k, les_topk, eff_max_pf, /*pin_prev_layer=*/false,
                                                         &pending_pf_plan));
          have_pending_pf = !pending_pf_plan.misses.empty();
        }
        TS_RETURN_IF_ERROR(run_swiglu(s, ly.dense_gate, ly.dense_up, h, ld_x_, T, mlp_act, ld_mlp_));
        TS_RETURN_IF_ERROR(
            run_linear(s, ly.dense_down, mlp_act, ld_mlp_, T, x, kernels::dense::DType::kBF16, ld_x_, x, ld_x_));
        TS_RETURN_IF_ERROR(mark(&t_sh, &t0));
      } else if (d_.use_lru_cache) {
        // Compute layer li's true router + (if LES active) layer li+1's lookahead predictor + layer li's shared MLP
        // in ONE command buffer, flushed so CPU loads layer li's pending prefetches concurrently with
        // GPU MoE(li-1) + Attn(li) + TrueRouter(li) + PredRouter(li+1) + Shared(li) (ZERO extra syncs!).
        if (T <= 8 && !ly.router.is_q8 && ly.router.mat.format == blocks::MatrixFormat::kBF16 && (W & 7) == 0 &&
            (ld_x_ & 7) == 0) {
          TS_RETURN_IF_ERROR(blocks::qwen4_router_sgate_bf16(
              s, reinterpret_cast<const uint16_t*>(ly.router.mat.data), h, ld_x_, router_logits_.as<uint16_t>(),
              ld_router_, T, d_.num_experts, W));
        } else {
          TS_RETURN_IF_ERROR(run_linear(s, ly.router, h, ld_x_, T, router_logits_.as<uint16_t>(),
                                        kernels::dense::DType::kBF16, ld_router_));
        }
        TS_RETURN_IF_ERROR(blocks::moe_topk_sigmoid_bias(
            s, router_logits_.as<uint16_t>(), ly.router_bias, T, d_.num_experts, d_.top_k, d_.routed_scaling_factor,
            topk_ids_.as<int32_t>(), topk_weights_.as<float>()));
        if (pred_next) {
          TS_RETURN_IF_ERROR(enqueue_next_les_pred(li + 1));
        }
        TS_RETURN_IF_ERROR(mark(&t_rtr, &t0));

        if (do_les_step) {
          TS_RETURN_IF_ERROR(run_swiglu(s, ly.shared_gate, ly.shared_up, h, ld_x_, T, mlp_act, ld_mlp_));
          TS_RETURN_IF_ERROR(run_linear(s, ly.shared_down, mlp_act, ld_mlp_, T, shared_out,
                                        kernels::dense::DType::kBF16, ld_x_, x, ld_x_));
          if (have_pending_pf) {
            s.flush();
            const auto tpf0 = timing ? Clock::now() : Clock::time_point{};
            TS_RETURN_IF_ERROR(d_.lru_cache->load_planned_misses(pending_pf_plan));
            if (timing) t_lru_cpu += std::chrono::duration<double, std::milli>(Clock::now() - tpf0).count();
            have_pending_pf = false;
          }
        }

        const int total_sel = T * d_.top_k;
        const auto ts0 = timing ? Clock::now() : Clock::time_point{};
        TS_RETURN_IF_ERROR(s.synchronize());
        const auto ts1 = timing ? Clock::now() : Clock::time_point{};

        const bool direct_uma = d_.lru_cache->direct_uma();
        int32_t* ids_ptr = direct_uma ? topk_ids_.as<int32_t>() : h_topk_ids_.data();
        const float* w_ptr = direct_uma ? topk_weights_.as<float>() : nullptr;
        if (!direct_uma) {
          TS_RETURN_IF_ERROR(
              device_->copy_to_host(h_topk_ids_.data(), topk_ids_, 0, static_cast<size_t>(total_sel) * 4));
        }

        NvmeExpertLruCache::LayerPlan plan;
        TS_RETURN_IF_ERROR(d_.lru_cache->plan_layer(
            ly.moe_index, ids_ptr, w_ptr, T, d_.top_k, topk_ids_hit_.as<int32_t>(), topk_weights_hit_.as<float>(),
            topk_ids_miss_.as<int32_t>(), topk_weights_miss_.as<float>(), &plan));
        if (!direct_uma) {
          TS_RETURN_IF_ERROR(
              device_->copy_to_device(topk_ids_, 0, h_topk_ids_.data(), static_cast<size_t>(total_sel) * 4));
        }

        const blocks::MoeExpertsDesc& gu_desc = d_.lru_cache->gate_up_desc();
        const blocks::MoeExpertsDesc& dn_desc = d_.lru_cache->down_desc();

        if (!do_les_step) {
          TS_RETURN_IF_ERROR(run_swiglu(s, ly.shared_gate, ly.shared_up, h, ld_x_, T, mlp_act, ld_mlp_));
          TS_RETURN_IF_ERROR(run_linear(s, ly.shared_down, mlp_act, ld_mlp_, T, shared_out,
                                        kernels::dense::DType::kBF16, ld_x_, x, ld_x_));
        }
        if (plan.split_active) {
          TS_RETURN_IF_ERROR(blocks::moe_gate_up_silu(s, h, ld_x_, gu_desc, topk_ids_hit_.as<int32_t>(),
                                                      moe_act_.as<uint16_t>(), T, plan.max_h, &moe_scratch_));
          TS_RETURN_IF_ERROR(blocks::moe_down_combine(
              s, moe_act_.as<uint16_t>(), dn_desc, topk_ids_hit_.as<int32_t>(), topk_weights_hit_.as<float>(),
              shared_out, ld_x_, /*shared_gate_logit=*/nullptr, 0, x, ld_x_, T, plan.max_h, &moe_scratch_));
        }
        if (!plan.misses.empty()) {
          s.flush();
          TS_RETURN_IF_ERROR(d_.lru_cache->load_planned_misses(plan));
        }
        if (timing) {
          const auto ts2 = Clock::now();
          t_sync_wait += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
          t_lru_cpu += std::chrono::duration<double, std::milli>(ts2 - ts1).count();
        }
        TS_RETURN_IF_ERROR(mark(&t_lru, &t0));

        if (plan.split_active) {
          // Accumulate only the missed experts directly onto x (which already holds shared + hit experts).
          TS_RETURN_IF_ERROR(blocks::moe_gate_up_silu(s, h, ld_x_, gu_desc, topk_ids_miss_.as<int32_t>(),
                                                      moe_act_.as<uint16_t>(), T, plan.max_m, &moe_scratch_));
          TS_RETURN_IF_ERROR(mark(&t_mgu, &t0));
          TS_RETURN_IF_ERROR(blocks::moe_down_combine(
              s, moe_act_.as<uint16_t>(), dn_desc, topk_ids_miss_.as<int32_t>(), topk_weights_miss_.as<float>(), x,
              ld_x_, /*shared_gate_logit=*/nullptr, 0, x, ld_x_, T, plan.max_m, &moe_scratch_));
          TS_RETURN_IF_ERROR(mark(&t_mdn, &t0));
        } else {
          TS_RETURN_IF_ERROR(blocks::moe_gate_up_silu(s, h, ld_x_, gu_desc, topk_ids_.as<int32_t>(),
                                                      moe_act_.as<uint16_t>(), T, d_.top_k, &moe_scratch_));
          TS_RETURN_IF_ERROR(mark(&t_mgu, &t0));
          TS_RETURN_IF_ERROR(blocks::moe_down_combine(
              s, moe_act_.as<uint16_t>(), dn_desc, topk_ids_.as<int32_t>(), topk_weights_.as<float>(), shared_out,
              ld_x_, /*shared_gate_logit=*/nullptr, 0, x, ld_x_, T, d_.top_k, &moe_scratch_));
          TS_RETURN_IF_ERROR(mark(&t_mdn, &t0));
        }

        // Plan layer li+1's prefetches while keeping layer li's active slots pinned against eviction!
        if (pred_next) {
          TS_RETURN_IF_ERROR(d_.lru_cache->plan_prefetch(d_.layers[li + 1].moe_index, prefetch_ids_.as<int32_t>(), T,
                                                         d_.top_k, les_topk, eff_max_pf, /*pin_prev_layer=*/true,
                                                         &pending_pf_plan));
          have_pending_pf = !pending_pf_plan.misses.empty();
        }
      } else {
        // GPU-resident MoE path (no host syncs).
        TS_RETURN_IF_ERROR(run_swiglu(s, ly.shared_gate, ly.shared_up, h, ld_x_, T, mlp_act, ld_mlp_));
        TS_RETURN_IF_ERROR(
            run_linear(s, ly.shared_down, mlp_act, ld_mlp_, T, shared_out, kernels::dense::DType::kBF16, ld_x_, x, ld_x_));
        TS_RETURN_IF_ERROR(mark(&t_sh, &t0));

        if (T <= 8 && !ly.router.is_q8 && ly.router.mat.format == blocks::MatrixFormat::kBF16 && (W & 7) == 0 &&
            (ld_x_ & 7) == 0) {
          TS_RETURN_IF_ERROR(blocks::qwen4_router_sgate_bf16(
              s, reinterpret_cast<const uint16_t*>(ly.router.mat.data), h, ld_x_, router_logits_.as<uint16_t>(),
              ld_router_, T, d_.num_experts, W));
        } else {
          TS_RETURN_IF_ERROR(run_linear(s, ly.router, h, ld_x_, T, router_logits_.as<uint16_t>(),
                                        kernels::dense::DType::kBF16, ld_router_));
        }
        TS_RETURN_IF_ERROR(blocks::moe_topk_sigmoid_bias(
            s, router_logits_.as<uint16_t>(), ly.router_bias, T, d_.num_experts, d_.top_k, d_.routed_scaling_factor,
            topk_ids_.as<int32_t>(), topk_weights_.as<float>()));
        TS_RETURN_IF_ERROR(mark(&t_rtr, &t0));

        TS_RETURN_IF_ERROR(blocks::moe_gate_up_silu(s, h, ld_x_, ly.gpu_gate_up, topk_ids_.as<int32_t>(),
                                                    moe_act_.as<uint16_t>(), T, d_.top_k, &moe_scratch_));
        TS_RETURN_IF_ERROR(mark(&t_mgu, &t0));

        TS_RETURN_IF_ERROR(blocks::moe_down_combine(
            s, moe_act_.as<uint16_t>(), ly.gpu_down, topk_ids_.as<int32_t>(), topk_weights_.as<float>(), shared_out,
            ld_x_, /*shared_gate_logit=*/nullptr, 0, x, ld_x_, T, d_.top_k, &moe_scratch_));
        TS_RETURN_IF_ERROR(mark(&t_mdn, &t0));
      }

      // 8. Optional DSpark post-layer hidden state capture at layers {1, 7, 13, 19, 25}.
      if (do_capture && capture_idx < kDsparkNumCaptures &&
          static_cast<int>(li) == kDsparkTargetLayers[static_cast<size_t>(capture_idx)]) {
        TS_RETURN_IF_ERROR(capture_dspark_layer(s, T, capture_idx));
        ++capture_idx;
      }
    }

    // Update DSpark context KV cache if captured.
    if (do_capture && capture_idx == kDsparkNumCaptures) {
      TS_RETURN_IF_ERROR(update_dspark_context_kv(s, T));
    }
    TS_RETURN_IF_ERROR(mark(&t_cap, &t0));

    if (a.logits) {
      TS_RETURN_IF_ERROR(head(s, a));
      TS_RETURN_IF_ERROR(mark(&t_hd, &t0));
    }
    if (timing) {
      const double wall = std::chrono::duration<double, std::milli>(Clock::now() - t_fwd_start).count();
      if (T > 1 || (++prof_step_ % 32 == 0)) {
        TS_LOG_INFO("minicpm5_timing T=%d wall=%.2fms | gpu_sync=%.2fms lru_io=%.2fms tail_submit=%.2fms",
                    T, wall, t_sync_wait, t_lru_cpu, wall - t_sync_wait - t_lru_cpu);
      }
    }
    if (prof) {
      const double tot = t_qkv + t_attn + t_o + t_sh + t_rtr + t_lru + t_mgu + t_mdn + t_cap + t_hd;
      if (T > 1 || (++prof_step_ % 32 == 0)) {
        TS_LOG_INFO("minicpm5_prof T=%d tot=%.2fms | qkv=%.2f attn=%.2f o=%.2f sh=%.2f rtr=%.2f lru=%.2f mgu=%.2f mdn=%.2f cap=%.2f hd=%.2f",
                    T, tot, t_qkv, t_attn, t_o, t_sh, t_rtr, t_lru, t_mgu, t_mdn, t_cap, t_hd);
      }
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
    if (!d_.dspark.present) return unimplemented("minicpm5: DSpark drafter not loaded (pass --spec)");
    const int B_rows = bda.step.rows;
    const int K_draft = std::min(bda.k, kDsparkBlockSize - 1);
    if (B_rows <= 0 || K_draft <= 0) return Status::ok();

    std::vector<int32_t> h_meta;
    const int32_t* h_anchors = bda.host_anchor_ids;
    const int32_t* h_seqs = bda.host_row_seq;
    const int32_t* h_npast = bda.host_row_npast;
    if (!h_anchors || !h_seqs || !h_npast) {
      // Fallback for callers that did not populate host-side metadata mirrors.
      TS_RETURN_IF_ERROR(s.synchronize());
      int32_t* xfer = ds_i32_xfer_.as<int32_t>();
      TS_RETURN_IF_ERROR(blocks::transpose_i32(s, bda.anchor_ids, xfer, 1, B_rows));
      TS_RETURN_IF_ERROR(blocks::transpose_i32(s, bda.step.row_seq, xfer + B_rows, 1, B_rows));
      TS_RETURN_IF_ERROR(blocks::transpose_i32(s, bda.step.row_npast, xfer + 2 * B_rows, 1, B_rows));
      TS_RETURN_IF_ERROR(s.synchronize());

      h_meta.assign(static_cast<size_t>(3 * B_rows), 0);
      TS_RETURN_IF_ERROR(device_->copy_to_host(h_meta.data(), ds_i32_xfer_, 0, h_meta.size() * 4));
      h_anchors = h_meta.data();
      h_seqs = h_meta.data() + B_rows;
      h_npast = h_meta.data() + 2 * B_rows;
    }

    const int total_out = K_draft * B_rows;
    std::vector<int32_t> h_out_buf;
    int32_t* out_dst = bda.host_out_ids;
    if (!out_dst) {
      h_out_buf.assign(static_cast<size_t>(total_out), 0);
      out_dst = h_out_buf.data();
    } else {
      std::memset(out_dst, 0, static_cast<size_t>(total_out) * sizeof(int32_t));
    }

    for (int b = 0; b < B_rows; ++b) {
      const int seq = h_seqs[b];
      if (seq < 0 || seq >= limits_.max_seqs) continue;
      const int ctx_len = std::max(0, std::min(h_npast[b], dspark_max_ctx_));
      const int32_t anchor = h_anchors[b];
      std::array<int32_t, kDsparkBlockSize> drafted{};
      TS_RETURN_IF_ERROR(run_dspark_block_one(s, seq, ctx_len, anchor, K_draft, drafted.data()));
      for (int j = 0; j < K_draft; ++j) {
        out_dst[static_cast<size_t>(j) * static_cast<size_t>(B_rows) + static_cast<size_t>(b)] =
            drafted[static_cast<size_t>(j)];
      }
    }

    if (bda.host_out_ids) return Status::ok();
    // Write [K_draft][B_rows] drafted IDs back to bda.out_ids.
    TS_RETURN_IF_ERROR(device_->copy_to_device(ds_i32_xfer_, 0, out_dst, static_cast<size_t>(total_out) * 4));
    return blocks::transpose_i32(s, ds_i32_xfer_.as<int32_t>(), bda.out_ids, 1, total_out);
  }

  Status argmax_logits(backend::Stream& s, const float* logits, int rows, int ld, int32_t* out_ids) override {
    return blocks::argmax_f32_rows(s, logits, rows, ld, d_.sample_rows, out_ids);
  }

  Status transpose_ids(backend::Stream& s, const int32_t* src, int32_t* dst, int rows, int cols) override {
    return blocks::transpose_i32(s, src, dst, rows, cols);
  }

 private:
  Status capture_dspark_layer(backend::Stream& s, int T, int capture_idx) {
    // Copy x[t][0..W) into ds_hs_cat_[t][capture_idx*W .. (capture_idx+1)*W) in one kernel launch.
    const int W = d_.width;
    return blocks::dspark_capture_layer(s, x_.as<uint16_t>(), ld_x_, ds_hs_cat_.as<uint16_t>(),
                                        kDsparkNumCaptures * W, capture_idx, T, W);
  }

  Status ensure_dspark_seq_kv(int seq) {
    if (seq < 0 || seq >= limits_.max_seqs) return invalid_argument("dspark: invalid seq %d", seq);
    if (ds_ctx_k_gpu_[static_cast<size_t>(seq)].data()) return Status::ok();
    const size_t kv_dim = static_cast<size_t>(d_.dspark.n_kv_heads) * static_cast<size_t>(d_.dspark.head_dim);
    const size_t bytes =
        static_cast<size_t>(d_.dspark.n_layers) * static_cast<size_t>(dspark_max_ctx_) * kv_dim * 2;
    TS_ASSIGN_OR_RETURN(ds_ctx_k_gpu_[static_cast<size_t>(seq)], device_->alloc(bytes));
    TS_ASSIGN_OR_RETURN(ds_ctx_v_gpu_[static_cast<size_t>(seq)], device_->alloc(bytes));
    return Status::ok();
  }

  Status update_dspark_context_kv(backend::Stream& s, int T) {
    const DsparkWeights& ds = d_.dspark;
    const int W = d_.width;
    const int kv_dim = ds.n_kv_heads * ds.head_dim;
    const int ld_kv = up64(kv_dim);

    // 1. proj = hidden_norm(fc(ds_hs_cat_)) [T, W] entirely on GPU.
    TS_RETURN_IF_ERROR(run_linear(s, ds.fc, ds_hs_cat_.as<uint16_t>(), kDsparkNumCaptures * W, T, ds_proj_.as<uint16_t>(),
                                  kernels::dense::DType::kBF16, ld_x_));
    TS_RETURN_IF_ERROR(blocks::dspark_rmsnorm_inplace(s, ds_proj_.as<uint16_t>(), ld_x_, ds.hidden_norm, T, W,
                                                      static_cast<float>(ds.rms_eps)));

    // 2. Pack (tok_idx, dst_pos) spans per sequence and upload once (0 mid-loop syncs).
    struct SeqSpan {
      int seq;
      int offset;
      int count;
    };
    std::vector<SeqSpan> spans;
    std::vector<int32_t> h_tok_idx;
    std::vector<int32_t> h_dst_pos;
    h_tok_idx.reserve(static_cast<size_t>(T));
    h_dst_pos.reserve(static_cast<size_t>(T));

    for (int r = 0; r < cached_rows_; ++r) {
      const int seq = cached_row_seq_[static_cast<size_t>(r)];
      if (seq < 0 || seq >= limits_.max_seqs) continue;
      const int npast = cached_row_npast_[static_cast<size_t>(r)];
      const int ntok = cached_row_ntok_[static_cast<size_t>(r)];
      const int tok0 = cached_row_tok0_[static_cast<size_t>(r)];
      const int off = static_cast<int>(h_tok_idx.size());
      for (int j = 0; j < ntok; ++j) {
        const int pos = npast + j;
        const int t = tok0 + j;
        if (pos < 0 || pos >= dspark_max_ctx_ || t < 0 || t >= T) continue;
        h_tok_idx.push_back(t);
        h_dst_pos.push_back(pos);
      }
      const int cnt = static_cast<int>(h_tok_idx.size()) - off;
      if (cnt > 0) {
        TS_RETURN_IF_ERROR(ensure_dspark_seq_kv(seq));
        spans.push_back({seq, off, cnt});
      }
    }
    if (spans.empty()) return Status::ok();

    TS_RETURN_IF_ERROR(
        device_->copy_to_device(ds_tok_idx_buf_, 0, h_tok_idx.data(), h_tok_idx.size() * sizeof(int32_t)));
    TS_RETURN_IF_ERROR(
        device_->copy_to_device(ds_dst_pos_buf_, 0, h_dst_pos.data(), h_dst_pos.size() * sizeof(int32_t)));

    // 3. For each of the 5 DSpark layers, project K/V on GPU and scatter k_norm + NeoX RoPE into ds_ctx_k/v_gpu_.
    const size_t layer_stride = static_cast<size_t>(dspark_max_ctx_) * static_cast<size_t>(kv_dim);
    for (int l = 0; l < ds.n_layers; ++l) {
      const DsparkLayer& dl = ds.layers[static_cast<size_t>(l)];
      TS_RETURN_IF_ERROR(run_linear(s, dl.k_proj, ds_proj_.as<uint16_t>(), ld_x_, T, ds_kv_tmp_.as<uint16_t>(),
                                    kernels::dense::DType::kBF16, ld_kv));
      TS_RETURN_IF_ERROR(run_linear(s, dl.v_proj, ds_proj_.as<uint16_t>(), ld_x_, T, ds_v_tmp_.as<uint16_t>(),
                                    kernels::dense::DType::kBF16, ld_kv));
      for (const SeqSpan& sp : spans) {
        uint16_t* k_ctx_l =
            ds_ctx_k_gpu_[static_cast<size_t>(sp.seq)].as<uint16_t>() + static_cast<size_t>(l) * layer_stride;
        uint16_t* v_ctx_l =
            ds_ctx_v_gpu_[static_cast<size_t>(sp.seq)].as<uint16_t>() + static_cast<size_t>(l) * layer_stride;
        TS_RETURN_IF_ERROR(blocks::dspark_scatter_ctx_kv(
            s, ds_kv_tmp_.as<uint16_t>(), ds_v_tmp_.as<uint16_t>(), ld_kv, dl.k_norm, k_ctx_l, v_ctx_l,
            ds_tok_idx_buf_.as<int32_t>() + sp.offset, ds_dst_pos_buf_.as<int32_t>() + sp.offset, sp.count,
            ds.n_kv_heads, ds.head_dim, static_cast<float>(ds.rms_eps), static_cast<float>(ds.rope_theta)));
      }
    }
    return Status::ok();
  }

  Status run_dspark_block_one(backend::Stream& s, int seq, int ctx_len, int32_t anchor_tok, int k_draft,
                              int32_t* out_toks) {
    const DsparkWeights& ds = d_.dspark;
    const int B = kDsparkBlockSize;
    const int W = d_.width;
    const int q_dim = ds.n_heads * ds.head_dim;
    const int kv_dim = ds.n_kv_heads * ds.head_dim;
    const int ld_q = up64(q_dim);
    const int ld_kv = up64(kv_dim);
    TS_RETURN_IF_ERROR(ensure_dspark_seq_kv(seq));
    const int eff_ctx = std::min(ctx_len, dspark_max_ctx_);

    // 1. Embed [last_fed_tok (at pos ctx_len-1), MASK x 6] -> ds_blk_h_[7][ld_x_].
    int32_t blk_ids[kDsparkBlockSize];
    blk_ids[0] = (eff_ctx > 0) ? ds_fed_toks_[static_cast<size_t>(seq)][static_cast<size_t>(eff_ctx - 1)] : anchor_tok;
    for (int i = 1; i < B; ++i) blk_ids[i] = kDsparkMaskTokenId;
    std::vector<uint16_t> h_blk(static_cast<size_t>(B) * ld_x_, 0);
    d_.embed.lookup_bf16(blk_ids, B, h_blk.data(), ld_x_);
    TS_RETURN_IF_ERROR(device_->copy_to_device(ds_blk_h_, 0, h_blk.data(), h_blk.size() * 2));

    // Static 7-token StepView / SeqView for GPU blocks::rmsnorm.
    blocks::StepView bstep{};
    bstep.rows = B;
    bstep.tokens = B;
    bstep.tok_row = ds_blk_step_buf_.as<int32_t>();
    bstep.row_seq = ds_blk_step_buf_.as<int32_t>() + 8;
    blocks::SeqView bseqs{};
    bseqs.max_seqs = B;
    bseqs.cap = ds_blk_step_buf_.as<int32_t>() + 16;
    bseqs.error = ds_blk_step_buf_.as<uint32_t>() + 24;

    const size_t layer_stride = static_cast<size_t>(dspark_max_ctx_) * static_cast<size_t>(kv_dim);

    // 2. Run all 5 DSpark transformer layers 100% on Metal GPU (zero mid-loop syncs).
    for (int l = 0; l < ds.n_layers; ++l) {
      const DsparkLayer& dl = ds.layers[static_cast<size_t>(l)];

      blocks::NormArgs na;
      na.x = ds_blk_h_.as<uint16_t>();
      na.x_type = kernels::dense::DType::kBF16;
      na.ldx = ld_x_;
      na.gain = dl.input_norm;
      na.width = W;
      na.eps = static_cast<float>(ds.rms_eps);
      na.step = bstep;
      na.seqs = bseqs;
      na.h = ds_blk_norm_.as<uint16_t>();
      na.ldh = ld_x_;
      TS_RETURN_IF_ERROR(blocks::rmsnorm(s, na));

      TS_RETURN_IF_ERROR(run_linear(s, dl.q_proj, ds_blk_norm_.as<uint16_t>(), ld_x_, B, ds_blk_q_.as<uint16_t>(),
                                    kernels::dense::DType::kBF16, ld_q));
      TS_RETURN_IF_ERROR(run_linear(s, dl.k_proj, ds_blk_norm_.as<uint16_t>(), ld_x_, B, ds_blk_k_.as<uint16_t>(),
                                    kernels::dense::DType::kBF16, ld_kv));
      TS_RETURN_IF_ERROR(run_linear(s, dl.v_proj, ds_blk_norm_.as<uint16_t>(), ld_x_, B, ds_blk_v_.as<uint16_t>(),
                                    kernels::dense::DType::kBF16, ld_kv));

      TS_RETURN_IF_ERROR(blocks::dspark_blk_qk_norm_rope(
          s, ds_blk_q_.as<uint16_t>(), ld_q, ds_blk_k_.as<uint16_t>(), ld_kv, dl.q_norm, dl.k_norm, B, eff_ctx,
          ds.n_heads, ds.n_kv_heads, ds.head_dim, static_cast<float>(ds.rms_eps), static_cast<float>(ds.rope_theta)));

      const uint16_t* k_ctx_l =
          ds_ctx_k_gpu_[static_cast<size_t>(seq)].as<uint16_t>() + static_cast<size_t>(l) * layer_stride;
      const uint16_t* v_ctx_l =
          ds_ctx_v_gpu_[static_cast<size_t>(seq)].as<uint16_t>() + static_cast<size_t>(l) * layer_stride;
      TS_RETURN_IF_ERROR(blocks::dspark_blk_gqa_sdpa(s, ds_blk_q_.as<uint16_t>(), ld_q, ds_blk_k_.as<uint16_t>(),
                                                     ds_blk_v_.as<uint16_t>(), ld_kv, k_ctx_l, v_ctx_l,
                                                     ds_blk_att_.as<uint16_t>(), ld_q, B, eff_ctx, ds.n_heads,
                                                     ds.n_kv_heads, ds.head_dim));

      TS_RETURN_IF_ERROR(run_linear(s, dl.o_proj, ds_blk_att_.as<uint16_t>(), ld_q, B, ds_blk_h_.as<uint16_t>(),
                                    kernels::dense::DType::kBF16, ld_x_, ds_blk_h_.as<uint16_t>(), ld_x_));

      // Post-attention norm + SwiGLU MLP + residual.
      na.gain = dl.post_attn_norm;
      TS_RETURN_IF_ERROR(blocks::rmsnorm(s, na));
      TS_RETURN_IF_ERROR(run_swiglu(s, dl.gate_proj, dl.up_proj, ds_blk_norm_.as<uint16_t>(), ld_x_, B,
                                    mlp_act_.as<uint16_t>(), ld_mlp_));
      TS_RETURN_IF_ERROR(run_linear(s, dl.down_proj, mlp_act_.as<uint16_t>(), ld_mlp_, B, ds_blk_h_.as<uint16_t>(),
                                    kernels::dense::DType::kBF16, ld_x_, ds_blk_h_.as<uint16_t>(), ld_x_));
    }

    // 3. Final norm + shortlisted lm_head on ONLY rows [1..k_draft] (skip unused row 0, 64K shortlist).
    blocks::NormArgs na;
    na.x = ds_blk_h_.as<uint16_t>();
    na.x_type = kernels::dense::DType::kBF16;
    na.ldx = ld_x_;
    na.gain = ds.final_norm;
    na.width = W;
    na.eps = static_cast<float>(ds.rms_eps);
    na.step = bstep;
    na.seqs = bseqs;
    na.h = ds_blk_norm_.as<uint16_t>();
    na.ldh = ld_x_;
    TS_RETURN_IF_ERROR(blocks::rmsnorm(s, na));

    const int draft_rows = std::min(d_.sample_rows, draft_head_rows_);
    const int ld_draft = up64(draft_rows);
    const DenseMatrix lm_head_draft = slice_dense_rows(d_.lm_head, draft_rows);
    const DenseMatrix markov_w2_draft = slice_dense_rows(ds.markov_w2, draft_rows);
    TS_RETURN_IF_ERROR(run_linear(s, lm_head_draft, ds_blk_norm_.as<uint16_t>() + ld_x_, ld_x_, k_draft,
                                  ds_blk_logits_.as<float>(), kernels::dense::DType::kF32, ld_draft));

    // 4. Zero-sync GPU sequential Markov head on base_logits[0..k_draft-1]: prev_tok starts at anchor_tok.
    TS_RETURN_IF_ERROR(device_->copy_to_device(ds_i32_xfer_, 0, &anchor_tok, sizeof(int32_t)));
    for (int j = 0; j < k_draft; ++j) {
      float* lg_j = ds_blk_logits_.as<float>() + static_cast<size_t>(j) * static_cast<size_t>(ld_draft);
      const int32_t* prev_ptr = ds_i32_xfer_.as<int32_t>() + j;
      int32_t* next_ptr = ds_i32_xfer_.as<int32_t>() + (j + 1);
      TS_RETURN_IF_ERROR(blocks::dspark_markov_w1_lookup(s, ds.markov_w1_data, ds.markov_w1_scales, ds.markov_w1_gscale,
                                                         ds.markov_w1_dtype, ds.markov_w1_rows, ds.markov_dim,
                                                         ds.markov_w1_q8_group, prev_ptr,
                                                         ds_markov_emb_.as<uint16_t>()));
      TS_RETURN_IF_ERROR(run_linear(s, markov_w2_draft, ds_markov_emb_.as<uint16_t>(), up64(ds.markov_dim), 1, lg_j,
                                    kernels::dense::DType::kF32, ld_draft, lg_j, ld_draft));
      TS_RETURN_IF_ERROR(blocks::argmax_f32(s, lg_j, draft_rows, next_ptr));
    }
    TS_RETURN_IF_ERROR(s.synchronize());
    TS_RETURN_IF_ERROR(device_->copy_to_host(out_toks, ds_i32_xfer_, sizeof(int32_t),
                                             static_cast<size_t>(k_draft) * sizeof(int32_t)));
    return Status::ok();
  }

  Minicpm5ModelData d_;
  backend::Buffer image_;
  std::unique_ptr<lm::Attention> attention_;
  backend::Device* device_ = nullptr;
  lm::Limits limits_;

  int ld_x_ = 0, ld_qkv_ = 0, ld_att_ = 0, ld_mlp_ = 0, ld_router_ = 0;
  backend::Buffer x_, h_, qkv_, att_, mlp_act_, shared_out_, h_head_;
  backend::Buffer router_logits_, topk_ids_, topk_weights_, moe_act_;
  backend::Buffer topk_ids_hit_, topk_weights_hit_, topk_ids_miss_, topk_weights_miss_;
  backend::Buffer prefetch_ids_, prefetch_weights_;
  backend::Buffer les_prev_state_, les_in_;
  int les_prev_seq_ = -1;
  int les_cur_seq_ = -1;
  backend::Buffer moe_offsets_, moe_tks_, moe_accum_, moe_active_experts_;
  blocks::MoeScratch moe_scratch_;

  bool embed_ready_ = false;
  bool prof_enabled_ = false;
  int prof_step_ = 0;
  backend::Buffer h_embed_stage_;
  std::vector<int32_t> h_topk_ids_;

  // DSpark runtime buffers & lazily-allocated GPU context KV cache.
  int dspark_max_ctx_ = 0;
  int draft_head_rows_ = 0;
  backend::Buffer ds_hs_cat_, ds_proj_, ds_kv_tmp_, ds_v_tmp_, ds_tok_idx_buf_, ds_dst_pos_buf_;
  backend::Buffer ds_blk_h_, ds_blk_norm_, ds_blk_q_, ds_blk_k_, ds_blk_v_, ds_blk_att_, ds_blk_logits_;
  backend::Buffer ds_markov_emb_, ds_i32_xfer_, ds_blk_step_buf_;
  std::vector<backend::Buffer> ds_ctx_k_gpu_, ds_ctx_v_gpu_;
  std::vector<std::vector<int32_t>> ds_fed_toks_;

  int cached_rows_ = 0;
  std::vector<int32_t> cached_row_seq_, cached_row_npast_, cached_row_ntok_, cached_row_tok0_;
};

// ---- Describe & Family Factory ----

Result<Description> describe_minicpm5_moe(const weights::HfModel& m, const CreateOptions& options) {
  if (m.family != kId) return invalid_argument("minicpm5_moe: got family '%s'", m.family.c_str());
  const weights::Qwen3Config& c = m.config;

  ModelSpec s;
  s.family = kId;
  s.name = m.profile ? m.profile->name : "minicpm5-moe";
  s.tested = m.tested;
  s.schedule.assign(static_cast<size_t>(c.num_hidden_layers), LayerKind::kAttnSwiglu);
  s.width = static_cast<int>(c.hidden_size);
  s.ffn = static_cast<int>(c.intermediate_size);
  s.heads = static_cast<int>(c.num_attention_heads);
  s.kv_heads = static_cast<int>(c.num_key_value_heads);
  s.head_dim = static_cast<int>(c.head_dim);
  s.rope_dims = static_cast<int>(c.head_dim);
  s.embed_rows = static_cast<int>(c.vocab_size);
  s.sample_rows = (options.tokenizer_ids > 0 && options.tokenizer_ids < c.vocab_size) ? options.tokenizer_ids : s.embed_rows;
  s.max_context = static_cast<int>(c.max_position_embeddings);
  s.rms_eps = c.rms_norm_eps;
  s.rope_theta = c.rope_theta;
  s.score_scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(s.head_dim)));
  s.prefill_chunk = 2048;
  s.kv_auto_limit = kKvAutoLimit;

  TS_ASSIGN_OR_RETURN(s.state.kv, lm::kv_layout(options.kv_type, s.layers(), s.kv_heads, s.head_dim));
  s.state.fixed.bytes_per_seq = 0;

  ServeSpec sv;
  sv.thinking.temperature = m.generation.has_temperature ? static_cast<float>(m.generation.temperature) : 0.7f;
  sv.thinking.top_p = m.generation.has_top_p ? static_cast<float>(m.generation.top_p) : 0.8f;
  sv.thinking.top_k = m.generation.has_top_k ? static_cast<int>(m.generation.top_k) : 20;
  sv.plain = sv.thinking;
  sv.chat_format = "minicpm5";
  sv.profile = &engine::kQwen3;
  for (int64_t id : m.generation.eos_token_ids) sv.stop_ids.push_back(static_cast<engine::TokenId>(id));
  if (sv.stop_ids.empty()) {
    sv.stop_ids.push_back(1);
    sv.stop_ids.push_back(130073);
  }
  sv.reply.kind = engine::ReplyFormat::Kind::kInlineThink;
  sv.reply.think_open = 8;
  sv.reply.think_close = 9;
  sv.reply.end_of_turn = {1, 130073};
  sv.reply.stop_on_all_ends = true;
  return Description{std::move(s), std::move(sv)};
}

}  // namespace

Family minicpm5_moe_family(Qwen3BlockOptions o) {
  Family f;
  f.id = kId;
  f.describe = describe_minicpm5_moe;

  f.create = [o](backend::Device& device, const OpenModel& om, const CreateOptions& options) -> Result<lm::LmModel> {
    if (!o.attention) return unimplemented("minicpm5_moe: no attention kernels");
    TS_ASSIGN_OR_RETURN(Description desc, describe_minicpm5_moe(om.model, options));
    const ModelSpec& s = desc.spec;
    TS_ASSIGN_OR_RETURN(std::unique_ptr<lm::Attention> attention, o.attention());
    const std::vector<int32_t> ban =
        desc.serve.reply.think_open >= 0 ? std::vector<int32_t>{desc.serve.reply.think_open} : std::vector<int32_t>{};
    TS_ASSIGN_OR_RETURN(std::unique_ptr<lm::BlockSampler> sampler, lm::BlockSampler::create(s.sample_rows, ban));

    const weights::MiniCpm5MoeConfig& mc5 = om.model.minicpm5_moe;
    const int n_layers = s.layers();
    const int W = s.width;
    const int q_dim = s.heads * s.head_dim;
    const int kv_dim = s.kv_heads * s.head_dim;

    // Keep our own read-only ModelSource open for host-mmap embedding, NVMe expert LRU cache, and DSpark markov_w1.
    TS_ASSIGN_OR_RETURN(std::unique_ptr<weights::ModelSource> mmap_src, weights::open_model_source(om.folder.dir()));
    const TensorList& tl = mmap_src->tensors();

    Minicpm5ModelData md;
    md.width = W;
    md.ffn = s.ffn;
    md.heads = s.heads;
    md.kv_heads = s.kv_heads;
    md.head_dim = s.head_dim;
    md.use_gated_attention = mc5.use_gated_attention;
    md.num_experts = mc5.n_routed_experts > 0 ? mc5.n_routed_experts : 160;
    md.top_k = mc5.num_experts_per_tok > 0 ? mc5.num_experts_per_tok : 16;
    md.moe_ffn = mc5.moe_intermediate_size > 0 ? mc5.moe_intermediate_size : 512;
    md.shared_ffn = md.moe_ffn * (mc5.n_shared_experts > 0 ? mc5.n_shared_experts : 1);
    md.routed_scaling_factor = static_cast<float>(mc5.routed_scaling_factor);
    md.embed_rows = s.embed_rows;
    md.sample_rows = s.sample_rows;
    md.head_rows = o.all_logits ? s.embed_rows : ((s.sample_rows + 15) / 16 * 16);
    if (md.head_rows > s.embed_rows) md.head_rows = s.embed_rows;
    md.rms_eps = s.rms_eps;
    md.state = s.state;

    // Split GQA ratio > max_q_per_group (e.g. 32:2 = 16 -> 2 passes of 16:2 = 8 on HIP/CUDA;
    // single-pass 16:1 on Metal) via load-time head permutation when needed.
#if defined(TWOSTROKE_HAVE_METAL)
    const int max_q_per_group = std::max(blocks::kMaxQueriesPerGroup, 16);
#else
    const int max_q_per_group = blocks::kMaxQueriesPerGroup;
#endif
    const int gqa_ratio = s.heads / s.kv_heads;
    std::vector<int> head_perm;
    if (gqa_ratio > max_q_per_group) {
      if (gqa_ratio % max_q_per_group != 0) {
        return unimplemented("minicpm5_moe: GQA ratio %d not a multiple of %d", gqa_ratio, max_q_per_group);
      }
      md.attn_groups = gqa_ratio / max_q_per_group;
      md.sub_heads = s.heads / md.attn_groups;
      head_perm.resize(static_cast<size_t>(s.heads));
      for (int g = 0; g < md.attn_groups; ++g) {
        for (int kv = 0; kv < s.kv_heads; ++kv) {
          for (int r = 0; r < max_q_per_group; ++r) {
            const int dst_h = g * md.sub_heads + kv * max_q_per_group + r;
            const int src_h = kv * gqa_ratio + g * max_q_per_group + r;
            head_perm[static_cast<size_t>(dst_h)] = src_h;
          }
        }
      }
    } else {
      md.attn_groups = 1;
      md.sub_heads = s.heads;
    }

    md.attention.heads = md.sub_heads;
    md.attention.kv_heads = s.kv_heads;
    md.attention.head_dim = s.head_dim;
    md.attention.rope_dims = s.rope_dims;
    md.attention.norm_eps = s.rms_eps;
    md.attention.norm_gain_bias = 0.0f;
    md.attention.rope_theta = s.rope_theta;
    md.attention.score_scale = s.score_scale;

    // 1. Host-mmap embedding (0 VRAM).
    TS_RETURN_IF_ERROR(md.embed.init(*mmap_src, "model.embed_tokens.weight", s.embed_rows, W));

    // 2. Build pinned non-routed GPU weight image (attention, L0 MLP, shared experts, routers, norms, lm_head).
    Minicpm5ImageBuilder ib(tl);
    TS_ASSIGN_OR_RETURN(md.final_norm, ib.add_bf16_vec("model.norm.weight", W));
    TS_ASSIGN_OR_RETURN(md.lm_head, ib.add_dense("lm_head", s.embed_rows, W, false, nullptr, false, s.head_dim,
                                                 md.head_rows));

    md.layers.resize(static_cast<size_t>(n_layers));
    std::vector<ExpertTensorRef> expert_refs;
    int num_moe_layers = 0;
    bool detected_routed_fmt = false;

    const std::vector<int>* perm_ptr = head_perm.empty() ? nullptr : &head_perm;
    for (int l = 0; l < n_layers; ++l) {
      Minicpm5Layer& ly = md.layers[static_cast<size_t>(l)];
      const std::string lp = "model.layers." + std::to_string(l) + ".";
      TS_ASSIGN_OR_RETURN(ly.input_norm, ib.add_bf16_vec(lp + "input_layernorm.weight", W));
      TS_ASSIGN_OR_RETURN(ly.post_attn_norm, ib.add_bf16_vec(lp + "post_attention_layernorm.weight", W));

      // Detect q_proj vs q_gate_proj name.
      const std::string q_base =
          tl.find(lp + "self_attn.q_proj.weight") ? (lp + "self_attn.q_proj") : (lp + "self_attn.q_gate_proj");
      const StTensor* qw = tl.find(q_base + ".weight");
      if (!qw) return not_found("minicpm5: missing '%s.weight'", q_base.c_str());
      const bool layer_gated = (qw->shape.size() == 2 && qw->shape[0] == 2 * q_dim);
      if (l == 0) md.use_gated_attention = layer_gated;
      const int q_rows = md.use_gated_attention ? (2 * q_dim) : q_dim;

      TS_ASSIGN_OR_RETURN(ly.qkv_proj,
                          ib.try_add_stacked_q8_qkv(q_base, q_rows, lp + "self_attn.k_proj", kv_dim,
                                                    lp + "self_attn.v_proj", W, md.use_gated_attention, perm_ptr,
                                                    s.head_dim));
      if (!ly.qkv_proj.is_q8) {
        TS_ASSIGN_OR_RETURN(ly.q_proj, ib.add_dense(q_base, q_rows, W, md.use_gated_attention, perm_ptr, false,
                                                    s.head_dim));
        TS_ASSIGN_OR_RETURN(ly.k_proj, ib.add_dense(lp + "self_attn.k_proj", kv_dim, W));
        TS_ASSIGN_OR_RETURN(ly.v_proj, ib.add_dense(lp + "self_attn.v_proj", kv_dim, W));
      }
      TS_ASSIGN_OR_RETURN(ly.o_proj, ib.add_dense(lp + "self_attn.o_proj", W, q_dim, false, perm_ptr,
                                                  perm_ptr != nullptr, s.head_dim));

      ly.is_moe = (l >= mc5.first_k_dense_replace) && (tl.find(lp + "mlp.gate.weight") != nullptr);
      if (!ly.is_moe) {
        TS_ASSIGN_OR_RETURN(ly.dense_gate, ib.add_dense(lp + "mlp.gate_proj", s.ffn, W));
        TS_ASSIGN_OR_RETURN(ly.dense_up, ib.add_dense(lp + "mlp.up_proj", s.ffn, W));
        TS_ASSIGN_OR_RETURN(ly.dense_down, ib.add_dense(lp + "mlp.down_proj", W, s.ffn));
      } else {
        ly.moe_index = num_moe_layers++;
        TS_ASSIGN_OR_RETURN(ly.router, ib.add_dense(lp + "mlp.gate", md.num_experts, W));
        TS_ASSIGN_OR_RETURN(ly.router_bias, ib.add_f32_vec(lp + "mlp.gate.e_score_correction_bias", md.num_experts));
        TS_ASSIGN_OR_RETURN(ly.shared_gate, ib.add_dense(lp + "mlp.shared_experts.gate_proj", md.shared_ffn, W));
        TS_ASSIGN_OR_RETURN(ly.shared_up, ib.add_dense(lp + "mlp.shared_experts.up_proj", md.shared_ffn, W));
        TS_ASSIGN_OR_RETURN(ly.shared_down, ib.add_dense(lp + "mlp.shared_experts.down_proj", W, md.shared_ffn));

        if (W % 16 != 0 || md.moe_ffn % 16 != 0) {
          return invalid_argument("minicpm5: MoE width %d and moe_ffn %d must be multiples of 16", W, md.moe_ffn);
        }
        for (int e = 0; e < md.num_experts; ++e) {
          const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
          ExpertTensorRef ref;
          ref.gate_w = tl.find(ep + "gate_proj.weight");
          ref.up_w = tl.find(ep + "up_proj.weight");
          ref.down_w = tl.find(ep + "down_proj.weight");
          if (!ref.gate_w || !ref.up_w || !ref.down_w || !ref.gate_w->data || !ref.up_w->data || !ref.down_w->data)
            return not_found("minicpm5: missing routed expert tensors at layer %d expert %d", l, e);
          if (!detected_routed_fmt) {
            if (ref.gate_w->dtype == StDType::kBF16) {
              md.routed_fmt = blocks::MoeExpertFormat::kBF16;
            } else if (ref.gate_w->dtype == StDType::kU8) {
              const StTensor* gsc0 = tl.find(ep + "gate_proj.weight_scale");
              if (gsc0 && gsc0->shape == std::vector<int64_t>{md.moe_ffn, W / 64}) {
                if (W % 64 != 0 || md.moe_ffn % 64 != 0)
                  return invalid_argument("minicpm5: NF4_g64 requires width %d and moe_ffn %d divisible by 64", W,
                                          md.moe_ffn);
                md.routed_fmt = blocks::MoeExpertFormat::kNF4_G64;
              } else {
                md.routed_fmt = blocks::MoeExpertFormat::kNVFP4;
              }
            } else {
              return unimplemented("minicpm5: unsupported routed expert dtype at layer %d expert %d", l, e);
            }
            detected_routed_fmt = true;
          }
          const bool routed_4bit = is_routed_4bit(md.routed_fmt);
          const int routed_group = routed_scale_group(md.routed_fmt);
          const StDType want_dt = routed_4bit ? StDType::kU8 : StDType::kBF16;
          if (ref.gate_w->dtype != want_dt || ref.up_w->dtype != want_dt || ref.down_w->dtype != want_dt)
            return invalid_argument("minicpm5: inconsistent routed expert dtype at layer %d expert %d", l, e);
          if (routed_4bit) {
            const size_t need_gu_w = static_cast<size_t>(md.moe_ffn) * static_cast<size_t>(W / 2);
            const size_t need_dn_w = static_cast<size_t>(W) * static_cast<size_t>(md.moe_ffn / 2);
            const size_t need_gu_sc = static_cast<size_t>(md.moe_ffn) * static_cast<size_t>(W / routed_group);
            const size_t need_dn_sc = static_cast<size_t>(W) * static_cast<size_t>(md.moe_ffn / routed_group);
            if (ref.gate_w->shape != std::vector<int64_t>{md.moe_ffn, W / 2} ||
                ref.up_w->shape != std::vector<int64_t>{md.moe_ffn, W / 2} ||
                ref.down_w->shape != std::vector<int64_t>{W, md.moe_ffn / 2} ||
                ref.gate_w->nbytes < need_gu_w || ref.up_w->nbytes < need_gu_w || ref.down_w->nbytes < need_dn_w)
              return invalid_argument("minicpm5: invalid %s expert weight shape/size at layer %d expert %d",
                                      routed_format_name(md.routed_fmt), l, e);
            ref.gate_sc = tl.find(ep + "gate_proj.weight_scale");
            ref.up_sc = tl.find(ep + "up_proj.weight_scale");
            ref.down_sc = tl.find(ep + "down_proj.weight_scale");
            const StTensor* ggs = tl.find(ep + "gate_proj.weight_scale_2");
            const StTensor* ugs = tl.find(ep + "up_proj.weight_scale_2");
            const StTensor* dgs = tl.find(ep + "down_proj.weight_scale_2");
            if (!ref.gate_sc || !ref.up_sc || !ref.down_sc || !ref.gate_sc->data || !ref.up_sc->data ||
                !ref.down_sc->data || !ggs || !ugs || !dgs || !ggs->data || !ugs->data || !dgs->data)
              return invalid_argument("minicpm5: missing %s scale tensors at layer %d expert %d",
                                      routed_format_name(md.routed_fmt), l, e);
            if (ref.gate_sc->dtype != StDType::kF8E4M3 || ref.up_sc->dtype != StDType::kF8E4M3 ||
                ref.down_sc->dtype != StDType::kF8E4M3 ||
                ref.gate_sc->shape != std::vector<int64_t>{md.moe_ffn, W / routed_group} ||
                ref.up_sc->shape != std::vector<int64_t>{md.moe_ffn, W / routed_group} ||
                ref.down_sc->shape != std::vector<int64_t>{W, md.moe_ffn / routed_group} ||
                ref.gate_sc->nbytes < need_gu_sc || ref.up_sc->nbytes < need_gu_sc ||
                ref.down_sc->nbytes < need_dn_sc)
              return invalid_argument("minicpm5: invalid %s expert scale shape/size at layer %d expert %d",
                                      routed_format_name(md.routed_fmt), l, e);
            ref.gate_gs = read_scalar_f32(ggs);
            ref.up_gs = read_scalar_f32(ugs);
            ref.down_gs = read_scalar_f32(dgs);
          } else {
            const size_t need_gu_w = static_cast<size_t>(md.moe_ffn) * static_cast<size_t>(W) * 2;
            const size_t need_dn_w = static_cast<size_t>(W) * static_cast<size_t>(md.moe_ffn) * 2;
            if (ref.gate_w->shape != std::vector<int64_t>{md.moe_ffn, W} ||
                ref.up_w->shape != std::vector<int64_t>{md.moe_ffn, W} ||
                ref.down_w->shape != std::vector<int64_t>{W, md.moe_ffn} ||
                ref.gate_w->nbytes < need_gu_w || ref.up_w->nbytes < need_gu_w || ref.down_w->nbytes < need_dn_w)
              return invalid_argument("minicpm5: invalid BF16 expert weight shape/size at layer %d expert %d", l, e);
          }
          expert_refs.push_back(ref);
        }
      }
    }

    // 3. Optional bundled DSpark drafter (ONLY loaded when --spec is enabled -> 0 VRAM when off).
    if (options.spec_enabled && mc5.has_dspark) {
      DsparkWeights& ds = md.dspark;
      ds.present = true;
      ds.n_layers = 5;
      ds.rms_eps = s.rms_eps;
      ds.rope_theta = s.rope_theta;

      const StTensor* qn0 = tl.find("dspark.layers.0.self_attn.q_norm.weight");
      const StTensor* qp0 = tl.find("dspark.layers.0.self_attn.q_proj.weight");
      const StTensor* kp0 = tl.find("dspark.layers.0.self_attn.k_proj.weight");
      const StTensor* gp0 = tl.find("dspark.layers.0.mlp.gate_proj.weight");
      if (!qn0 || !qp0 || !kp0 || !gp0 || qn0->shape.empty() || qp0->shape.empty() || kp0->shape.empty() ||
          gp0->shape.empty()) {
        return invalid_argument("minicpm5: incomplete dspark.* tensors in package");
      }
      ds.head_dim = static_cast<int>(qn0->shape[0]);
      if (ds.head_dim <= 0 || qp0->shape[0] <= 0 || kp0->shape[0] <= 0 || gp0->shape[0] <= 0 ||
          qp0->shape[0] % ds.head_dim != 0 || kp0->shape[0] % ds.head_dim != 0) {
        return invalid_argument("minicpm5: invalid dspark.* tensor shapes");
      }
      ds.n_heads = static_cast<int>(qp0->shape[0]) / ds.head_dim;
      ds.n_kv_heads = static_cast<int>(kp0->shape[0]) / ds.head_dim;
      if (ds.n_heads <= 0 || ds.n_kv_heads <= 0 || ds.n_heads % ds.n_kv_heads != 0) {
        return invalid_argument("minicpm5: invalid dspark head counts (%d / %d)", ds.n_heads, ds.n_kv_heads);
      }
      ds.ffn = static_cast<int>(gp0->shape[0]);

      TS_ASSIGN_OR_RETURN(ds.fc, ib.add_dense("dspark.fc", W, kDsparkNumCaptures * W));
      TS_ASSIGN_OR_RETURN(ds.hidden_norm, ib.add_f32_vec("dspark.hidden_norm.weight", W));
      TS_ASSIGN_OR_RETURN(ds.final_norm, ib.add_bf16_vec("dspark.norm.weight", W));

      ds.layers.resize(static_cast<size_t>(ds.n_layers));
      for (int l = 0; l < ds.n_layers; ++l) {
        DsparkLayer& dl = ds.layers[static_cast<size_t>(l)];
        const std::string dlp = "dspark.layers." + std::to_string(l) + ".";
        TS_ASSIGN_OR_RETURN(dl.input_norm, ib.add_bf16_vec(dlp + "input_layernorm.weight", W));
        TS_ASSIGN_OR_RETURN(dl.post_attn_norm, ib.add_bf16_vec(dlp + "post_attention_layernorm.weight", W));
        TS_ASSIGN_OR_RETURN(dl.q_norm, ib.add_f32_vec(dlp + "self_attn.q_norm.weight", ds.head_dim));
        TS_ASSIGN_OR_RETURN(dl.k_norm, ib.add_f32_vec(dlp + "self_attn.k_norm.weight", ds.head_dim));

        TS_ASSIGN_OR_RETURN(dl.q_proj, ib.add_dense(dlp + "self_attn.q_proj", ds.n_heads * ds.head_dim, W));
        TS_ASSIGN_OR_RETURN(dl.k_proj, ib.add_dense(dlp + "self_attn.k_proj", ds.n_kv_heads * ds.head_dim, W));
        TS_ASSIGN_OR_RETURN(dl.v_proj, ib.add_dense(dlp + "self_attn.v_proj", ds.n_kv_heads * ds.head_dim, W));
        TS_ASSIGN_OR_RETURN(dl.o_proj, ib.add_dense(dlp + "self_attn.o_proj", W, ds.n_heads * ds.head_dim));
        TS_ASSIGN_OR_RETURN(dl.gate_proj, ib.add_dense(dlp + "mlp.gate_proj", ds.ffn, W));
        TS_ASSIGN_OR_RETURN(dl.up_proj, ib.add_dense(dlp + "mlp.up_proj", ds.ffn, W));
        TS_ASSIGN_OR_RETURN(dl.down_proj, ib.add_dense(dlp + "mlp.down_proj", W, ds.ffn));
      }

      // Load markov_w1 onto GPU (~18 MB NVFP4) for zero-sync Markov drafting.
      {
        const std::string mbase = "dspark.markov_head.markov_w1";
        const StTensor* mw = tl.find(mbase + ".weight");
        if (!mw || !mw->data || mw->shape.size() != 2 || mw->shape[0] <= 0 || mw->shape[1] <= 0)
          return not_found("dspark: missing '%s.weight'", mbase.c_str());
        ds.markov_w1_rows = static_cast<int>(mw->shape[0]);
        if (mw->dtype == StDType::kU8) {
          ds.markov_dim = static_cast<int>(mw->shape[1]) * 2;
          if (ds.markov_dim % 16 != 0)
            return invalid_argument("dspark: NVFP4 markov_w1 dim %d not divisible by 16", ds.markov_dim);
          const StTensor* sc = tl.find(mbase + ".weight_scale");
          const StTensor* gs = tl.find(mbase + ".weight_scale_2");
          if (!sc || !sc->data || !gs || !gs->data || sc->dtype != StDType::kF8E4M3 || sc->shape.size() != 2 ||
              sc->shape[0] != ds.markov_w1_rows || sc->shape[1] != ds.markov_dim / 16)
            return invalid_argument("dspark: NVFP4 markov_w1 missing valid scale tensors");
          const size_t need_w = static_cast<size_t>(ds.markov_w1_rows) * static_cast<size_t>(ds.markov_dim / 2);
          const size_t need_sc = static_cast<size_t>(ds.markov_w1_rows) * static_cast<size_t>(ds.markov_dim / 16);
          if (mw->nbytes < need_w || sc->nbytes < need_sc)
            return invalid_argument("dspark: NVFP4 markov_w1 truncated");
          ds.markov_w1_dtype = 2;
          ds.markov_w1_data = ib.add_raw_tensor(mw, need_w);
          ds.markov_w1_scales = ib.add_raw_tensor(sc, need_sc);
          ds.markov_w1_gscale = read_scalar_f32(gs);
        } else if (mw->dtype == StDType::kI8) {
          ds.markov_dim = static_cast<int>(mw->shape[1]);
          const StTensor* sc = tl.find(mbase + ".weight_q8_scale");
          if (!sc || !sc->data || sc->dtype != StDType::kF32 || sc->shape.size() != 2 ||
              sc->shape[0] != ds.markov_w1_rows || sc->shape[1] <= 0)
            return invalid_argument("dspark: Q8 markov_w1 missing valid _q8_scale");
          const int groups = static_cast<int>(sc->shape[1]);
          if (ds.markov_dim % groups != 0)
            return invalid_argument("dspark: Q8 markov_w1 dim %d not divisible by %d", ds.markov_dim, groups);
          const size_t need_w = static_cast<size_t>(ds.markov_w1_rows) * static_cast<size_t>(ds.markov_dim);
          const size_t need_sc = static_cast<size_t>(ds.markov_w1_rows) * static_cast<size_t>(groups) * sizeof(float);
          if (mw->nbytes < need_w || sc->nbytes < need_sc) return invalid_argument("dspark: Q8 markov_w1 truncated");
          ds.markov_w1_dtype = 1;
          ds.markov_w1_q8_group = ds.markov_dim / groups;
          ds.markov_w1_data = ib.add_raw_tensor(mw, need_w);
          ds.markov_w1_scales = ib.add_raw_tensor(sc, need_sc);
        } else if (mw->dtype == StDType::kBF16) {
          ds.markov_dim = static_cast<int>(mw->shape[1]);
          const size_t need_w = static_cast<size_t>(ds.markov_w1_rows) * static_cast<size_t>(ds.markov_dim) * 2;
          if (mw->nbytes < need_w) return invalid_argument("dspark: BF16 markov_w1 truncated");
          ds.markov_w1_dtype = 0;
          ds.markov_w1_data = ib.add_raw_tensor(mw, need_w);
          ds.markov_w1_scales = nullptr;
        } else {
          return unimplemented("dspark: unsupported markov_w1 dtype");
        }
      }
      TS_ASSIGN_OR_RETURN(ds.markov_w2, ib.add_dense("dspark.markov_head.markov_w2", s.embed_rows, ds.markov_dim,
                                                     false, nullptr, false, 128, md.head_rows));
    }

    // 4. Upload pinned non-routed GPU image.
    TS_LOG_INFO("%s: uploading %.2f GiB pinned GPU weights%s", s.name.c_str(),
                static_cast<double>(ib.total_bytes()) / (1024.0 * 1024.0 * 1024.0),
                md.dspark.present ? " (including DSpark drafter)" : "");
    backend::Buffer image;
    {
      TS_ASSIGN_OR_RETURN(std::unique_ptr<backend::Stream> stream, device.create_stream());
      TS_ASSIGN_OR_RETURN(image, ib.upload(device, *stream));
    }
    const uint8_t* base = image.as<uint8_t>();

    // Rebase pinned pointers.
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
      if (!ly.is_moe) {
        ly.dense_gate.rebase(base);
        ly.dense_up.rebase(base);
        ly.dense_down.rebase(base);
      } else {
        ly.router.rebase(base);
        ly.router_bias = rebase_ptr(base, ly.router_bias);
        ly.shared_gate.rebase(base);
        ly.shared_up.rebase(base);
        ly.shared_down.rebase(base);
      }
    }
    if (md.dspark.present) {
      md.dspark.fc.rebase(base);
      md.dspark.hidden_norm = rebase_ptr(base, md.dspark.hidden_norm);
      md.dspark.final_norm = rebase_ptr(base, md.dspark.final_norm);
      md.dspark.markov_w2.rebase(base);
      md.dspark.markov_w1_data = rebase_ptr(base, md.dspark.markov_w1_data);
      md.dspark.markov_w1_scales = rebase_ptr(base, md.dspark.markov_w1_scales);
      for (auto& dl : md.dspark.layers) {
        dl.input_norm = rebase_ptr(base, dl.input_norm);
        dl.post_attn_norm = rebase_ptr(base, dl.post_attn_norm);
        dl.q_norm = rebase_ptr(base, dl.q_norm);
        dl.k_norm = rebase_ptr(base, dl.k_norm);
        dl.q_proj.rebase(base);
        dl.k_proj.rebase(base);
        dl.v_proj.rebase(base);
        dl.o_proj.rebase(base);
        dl.gate_proj.rebase(base);
        dl.up_proj.rebase(base);
        dl.down_proj.rebase(base);
      }
    }

    // 5. Decide GPU-resident vs NVMe-backed bounded VRAM LRU cache for routed experts.
    size_t free_b = 0, total_b = 0;
    TS_RETURN_IF_ERROR(device.memory_usage(&free_b, &total_b));

    const bool routed_4bit = is_routed_4bit(md.routed_fmt);
    const int routed_group = routed_scale_group(md.routed_fmt);
    const size_t gu_code_b =
        routed_4bit ? (static_cast<size_t>(2 * md.moe_ffn) * static_cast<size_t>(W / 2))
                    : (static_cast<size_t>(2 * md.moe_ffn) * static_cast<size_t>(W) * 2);
    const size_t gu_scale_b =
        routed_4bit ? (static_cast<size_t>(2 * md.moe_ffn) * static_cast<size_t>(W / routed_group)) : 0;
    const size_t dn_code_b =
        routed_4bit ? (static_cast<size_t>(W) * static_cast<size_t>(md.moe_ffn / 2))
                    : (static_cast<size_t>(W) * static_cast<size_t>(md.moe_ffn) * 2);
    const size_t dn_scale_b =
        routed_4bit ? (static_cast<size_t>(W) * static_cast<size_t>(md.moe_ffn / routed_group)) : 0;
    const size_t per_expert_b = gu_code_b + gu_scale_b + dn_code_b + dn_scale_b + (routed_4bit ? 8u : 0u);
    const size_t routed_bytes = static_cast<size_t>(num_moe_layers) * static_cast<size_t>(md.num_experts) * per_expert_b;
    const size_t kGpuHeadroom = size_t{2} << 30;

    if (num_moe_layers > 0 && free_b >= routed_bytes + kGpuHeadroom) {
      // Full GPU resident mode: pack all 27 layers of 3D stacked experts directly into GPU VRAM.
      md.use_lru_cache = false;
      TS_LOG_INFO("%s: routed experts mode: GPU resident [%s] (%.2f GiB, %.2f GiB free)", s.name.c_str(),
                  routed_format_name(md.routed_fmt),
                  static_cast<double>(routed_bytes) / (1024.0 * 1024.0 * 1024.0),
                  static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0));

      const size_t E = static_cast<size_t>(md.num_experts);
      const size_t layer_gu_c = up256(E * gu_code_b);
      const size_t layer_gu_s = up256(E * gu_scale_b);
      const size_t layer_gu_g = up256(routed_4bit ? E * sizeof(float) : 0);
      const size_t layer_dn_c = up256(E * dn_code_b);
      const size_t layer_dn_s = up256(E * dn_scale_b);
      const size_t layer_dn_g = up256(routed_4bit ? E * sizeof(float) : 0);
      const size_t layer_stride = layer_gu_c + layer_gu_s + layer_gu_g + layer_dn_c + layer_dn_s + layer_dn_g;

      TS_ASSIGN_OR_RETURN(md.gpu_routed_buf, device.alloc(static_cast<size_t>(num_moe_layers) * layer_stride));
      TS_ASSIGN_OR_RETURN(std::unique_ptr<backend::Stream> stream, device.create_stream());

      std::vector<uint8_t> h_gu_c(E * gu_code_b), h_gu_s(E * gu_scale_b);
      std::vector<uint8_t> h_dn_c(E * dn_code_b), h_dn_s(E * dn_scale_b);
      std::vector<float> h_gu_g(E, 1.0f), h_dn_g(E, 1.0f);

      uint8_t* rbase = md.gpu_routed_buf.as<uint8_t>();
      for (int l = 0; l < n_layers; ++l) {
        Minicpm5Layer& ly = md.layers[static_cast<size_t>(l)];
        if (!ly.is_moe) continue;
        const int ml = ly.moe_index;
        for (int e = 0; e < md.num_experts; ++e) {
          const size_t idx = static_cast<size_t>(ml * md.num_experts + e);
          pack_single_expert(expert_refs[idx], md.routed_fmt, md.moe_ffn, W,
                             h_gu_c.data() + static_cast<size_t>(e) * gu_code_b,
                             routed_4bit ? (h_gu_s.data() + static_cast<size_t>(e) * gu_scale_b) : nullptr,
                             &h_gu_g[static_cast<size_t>(e)],
                             h_dn_c.data() + static_cast<size_t>(e) * dn_code_b,
                             routed_4bit ? (h_dn_s.data() + static_cast<size_t>(e) * dn_scale_b) : nullptr,
                             &h_dn_g[static_cast<size_t>(e)]);
        }

        size_t off = static_cast<size_t>(ml) * layer_stride;
        const size_t off_gu_c = off; off += layer_gu_c;
        const size_t off_gu_s = off; off += layer_gu_s;
        const size_t off_gu_g = off; off += layer_gu_g;
        const size_t off_dn_c = off; off += layer_dn_c;
        const size_t off_dn_s = off; off += layer_dn_s;
        const size_t off_dn_g = off;

        TS_RETURN_IF_ERROR(device.copy_to_device_async(md.gpu_routed_buf, off_gu_c, h_gu_c.data(), h_gu_c.size(), *stream));
        TS_RETURN_IF_ERROR(device.copy_to_device_async(md.gpu_routed_buf, off_dn_c, h_dn_c.data(), h_dn_c.size(), *stream));
        if (routed_4bit) {
          TS_RETURN_IF_ERROR(device.copy_to_device_async(md.gpu_routed_buf, off_gu_s, h_gu_s.data(), h_gu_s.size(), *stream));
          TS_RETURN_IF_ERROR(device.copy_to_device_async(md.gpu_routed_buf, off_gu_g, h_gu_g.data(), E * 4, *stream));
          TS_RETURN_IF_ERROR(device.copy_to_device_async(md.gpu_routed_buf, off_dn_s, h_dn_s.data(), h_dn_s.size(), *stream));
          TS_RETURN_IF_ERROR(device.copy_to_device_async(md.gpu_routed_buf, off_dn_g, h_dn_g.data(), E * 4, *stream));
        }
        TS_RETURN_IF_ERROR(stream->synchronize());

        ly.gpu_gate_up.format = md.routed_fmt;
        ly.gpu_gate_up.num_experts = md.num_experts;
        ly.gpu_gate_up.n = 2 * md.moe_ffn;
        ly.gpu_gate_up.k = W;
        ly.gpu_gate_up.data = rbase + off_gu_c;
        ly.gpu_gate_up.scales = routed_4bit ? (rbase + off_gu_s) : nullptr;
        ly.gpu_gate_up.global_scales = routed_4bit ? reinterpret_cast<const float*>(rbase + off_gu_g) : nullptr;

        ly.gpu_down.format = md.routed_fmt;
        ly.gpu_down.num_experts = md.num_experts;
        ly.gpu_down.n = W;
        ly.gpu_down.k = md.moe_ffn;
        ly.gpu_down.data = rbase + off_dn_c;
        ly.gpu_down.scales = routed_4bit ? (rbase + off_dn_s) : nullptr;
        ly.gpu_down.global_scales = routed_4bit ? reinterpret_cast<const float*>(rbase + off_dn_g) : nullptr;
      }
    } else if (num_moe_layers > 0) {
      // NVMe Disk-Offload + Bounded VRAM LRU Expert Cache mode.
      md.use_lru_cache = true;

      // Optional LES 2.0 trained expert prefetch predictor (packed in .2sw as blk.L.ffn_gate_inp_pred.weight
      // + blk.L.ffn_gate_inp_pred_prev.weight, ~33.75 MiB BF16). Loaded ONLY in LRU mode (0 VRAM on GPU-resident).
      {
        bool all_pred = true;
        bool all_prev = true;
        for (int l = 0; l < n_layers; ++l) {
          if (!md.layers[static_cast<size_t>(l)].is_moe) continue;
          const std::string p_name = "blk." + std::to_string(l) + ".ffn_gate_inp_pred.weight";
          const std::string q_name = "blk." + std::to_string(l) + ".ffn_gate_inp_pred_prev.weight";
          const StTensor* pt = tl.find(p_name);
          const StTensor* qt = tl.find(q_name);
          const bool ok_p = pt && pt->data && (pt->dtype == StDType::kBF16 || pt->dtype == StDType::kF32) &&
                            pt->shape == std::vector<int64_t>{md.num_experts, W};
          const bool ok_q = qt && qt->data && (qt->dtype == StDType::kBF16 || qt->dtype == StDType::kF32) &&
                            qt->shape == std::vector<int64_t>{md.num_experts, W};
          if (!ok_p) all_pred = false;
          if (!ok_q) all_prev = false;
        }
        if (all_pred) {
          const int cols = all_prev ? (2 * W) : W;
          const size_t per_layer_elems = static_cast<size_t>(md.num_experts) * static_cast<size_t>(cols);
          const size_t total_pred_bytes = static_cast<size_t>(num_moe_layers) * per_layer_elems * sizeof(uint16_t);
          std::vector<uint16_t> h_pred(static_cast<size_t>(num_moe_layers) * per_layer_elems, 0);
          auto copy_rows_bf16 = [](const StTensor* t, uint16_t* dst, int rows, int w, int dst_stride) {
            for (int r = 0; r < rows; ++r) {
              uint16_t* out = dst + static_cast<size_t>(r) * static_cast<size_t>(dst_stride);
              if (t->dtype == StDType::kBF16) {
                std::memcpy(out, reinterpret_cast<const uint16_t*>(t->data) + static_cast<size_t>(r) * w,
                            static_cast<size_t>(w) * sizeof(uint16_t));
              } else {
                const float* src = reinterpret_cast<const float*>(t->data) + static_cast<size_t>(r) * w;
                for (int c = 0; c < w; ++c) out[c] = f32_to_bf16(src[c]);
              }
            }
          };
          for (int l = 0; l < n_layers; ++l) {
            Minicpm5Layer& ly = md.layers[static_cast<size_t>(l)];
            if (!ly.is_moe) continue;
            uint16_t* ldst = h_pred.data() + static_cast<size_t>(ly.moe_index) * per_layer_elems;
            const StTensor* pt = tl.find("blk." + std::to_string(l) + ".ffn_gate_inp_pred.weight");
            copy_rows_bf16(pt, ldst, md.num_experts, W, cols);
            if (all_prev) {
              const StTensor* qt = tl.find("blk." + std::to_string(l) + ".ffn_gate_inp_pred_prev.weight");
              copy_rows_bf16(qt, ldst + W, md.num_experts, W, cols);
            }
          }
          TS_ASSIGN_OR_RETURN(md.les_pred_buf, device.alloc(total_pred_bytes));
          TS_RETURN_IF_ERROR(device.copy_to_device(md.les_pred_buf, 0, h_pred.data(), total_pred_bytes));
          for (int l = 0; l < n_layers; ++l) {
            Minicpm5Layer& ly = md.layers[static_cast<size_t>(l)];
            if (!ly.is_moe) continue;
            ly.les_pred_w = md.les_pred_buf.as<uint16_t>() + static_cast<size_t>(ly.moe_index) * per_layer_elems;
            ly.les_pred_has_prev = all_prev;
          }
          md.has_les_predictor = true;
          if (free_b > total_pred_bytes) free_b -= total_pred_bytes;
          TS_LOG_INFO("%s: loaded LES 2.0 trained expert predictor (%.1f MiB, %d layers, %s)",
                      s.name.c_str(), static_cast<double>(total_pred_bytes) / (1024.0 * 1024.0), num_moe_layers,
                      all_prev ? "cur+prev" : "cur-only");
        }
      }

      // Drop clean .2sw file-backed pages from OS buffer cache now that pinned dense + DSpark + LES 2.0 weights
      // are uploaded to GPU, preventing UBC bloat from triggering swap on 8 GB unified-memory Macs.
      mmap_src->drop_page_cache();
      // Leave room for kv_pool's auto margin (384 MiB on <= 6 GiB devices, else min(2 GiB, total_b / 5))
      // plus Forward/StepCore scratch (~650 MiB at prefill_chunk=2048) + KV pool (~270 MiB -> ~34K turbo4 tokens).
      const size_t kv_margin =
          (total_b >= (size_t{1} << 30))
              ? ((total_b <= (size_t{6} << 30)) ? (size_t{384} << 20) : std::min(size_t{2} << 30, total_b / 5))
              : 0;
      size_t extra_kv_mb = 0;
      if (const char* env_kv = std::getenv("TS_MINICPM5_EXTRA_KV_MB"); env_kv && env_kv[0] != '\0') {
        const long v = std::strtol(env_kv, nullptr, 10);
        if (v > 0 && v <= 2048) extra_kv_mb = static_cast<size_t>(v);
      }
      const size_t reserve = kv_margin + ((size_t{920} + extra_kv_mb) << 20) + (md.dspark.present ? (size_t{96} << 20) : 0);
      const size_t avail = (free_b > reserve) ? (free_b - reserve) : (size_t{320} << 20);
      const size_t cache_budget = avail;
      const int max_total_experts = std::min(num_moe_layers * md.num_experts, 4096);
      int num_slots = static_cast<int>(cache_budget / per_expert_b);
      num_slots = std::max(num_slots, md.num_experts);  // guarantee a full layer's active experts always fit
      num_slots = std::min(num_slots, max_total_experts);

      md.lru_cache = std::make_unique<NvmeExpertLruCache>();
      TS_RETURN_IF_ERROR(md.lru_cache->init(device, num_moe_layers, md.num_experts, md.moe_ffn, W, md.routed_fmt,
                                            num_slots, std::move(expert_refs), mmap_src->dir(),
                                            mmap_src->file_mmap_base()));
      TS_LOG_INFO("%s: routed experts mode: NVMe LRU cache [%s]: %d slots (%.2f GiB, %.2f GiB free before cache)",
                  s.name.c_str(), routed_format_name(md.routed_fmt), num_slots,
                  static_cast<double>(md.lru_cache->total_bytes()) / (1024.0 * 1024.0 * 1024.0),
                  static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0));
    }

    md.mmap_source = std::move(mmap_src);

    const int max_pf_chunk = attention->max_prefill_tokens();
    auto fwd = std::make_unique<Minicpm5MoeForward>(std::move(md), std::move(image), std::move(attention));

    lm::LmModel lm;
    lm.id = s.name;
    lm.max_context = s.max_context;
    lm.prefill_chunk = s.prefill_chunk;
    lm.max_prefill_chunk = max_pf_chunk;
    lm.kv_auto_limit = s.kv_auto_limit;
    lm.forward = std::move(fwd);
    lm.sampler = std::move(sampler);
    lm.ops = std::make_unique<lm::BlockOps>();
    return lm;
  };
  return f;
}

}  // namespace family
}  // namespace ts
