// DFlash2 block-diffusion speculative drafter implementation.
#include "spec_decode/dflash2.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "blocks/dspark_ops.h"
#include "blocks/linear.h"
#include "blocks/matrix.h"
#include "blocks/mlp.h"
#include "blocks/nvfp4_format.h"
#include "core/log.h"

namespace ts {
namespace spec {
namespace {

using kernels::dense::DenseWeights;
using kernels::dense::DType;
using kernels::dense::GemvArgs;
using kernels::dense::WeightType;
using weights::StDType;
using weights::StTensor;
using weights::TensorList;

constexpr int kCapChunk = 128;

// Draft LM-head shortlist mode (target verify always scores full vocab -> 100% lossless):
//   -1 (default): Nanbeige 3-band shortlist [0..65536) U [152320..152832) U [166080..166144) = 66,112 rows (2.51x smaller).
//    0:           full vocab (all rows).
//   >0:           single prefix [0..N) rounded to 256.
int resolve_draft_head_mode() {
  static const int mode = []() {
    if (const char* env = std::getenv("TS_DRAFT_HEAD_ROWS"); env && env[0] != '\0') {
      char* end = nullptr;
      const long v = std::strtol(env, &end, 10);
      if (end && end != env && *end == '\0') return static_cast<int>(v);
    }
    return -1;
  }();
  return mode;
}

DenseWeights slice_q8_rows(const DenseWeights& w, int row_start, int count) {
  DenseWeights s = w;
  s.n = count;
  const int groups = kernels::dense::groups_per_row(w.k, w.group);
  s.data = static_cast<const uint8_t*>(w.data) + static_cast<size_t>(row_start) * static_cast<size_t>(w.k);
  s.scales = w.scales + static_cast<size_t>(row_start) * static_cast<size_t>(groups);
  return s;
}

inline size_t up256(size_t n) { return (n + 255u) & ~size_t{255u}; }
inline int up64(int n) { return (n + 63) & ~63; }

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

inline float fp16_to_f32(uint16_t h) { return kernels::dense::half_bits_to_float(h); }

Result<float> read_scalar_f32(const StTensor* t, const char* name) {
  if (!t || !t->data) return invalid_argument("dflash2: missing scalar tensor '%s'", name);
  if (t->dtype == StDType::kF32 && t->nbytes >= 4) {
    float f = 1.0f;
    std::memcpy(&f, t->data, 4);
    return f;
  }
  if (t->dtype == StDType::kBF16 && t->nbytes >= 2) {
    uint16_t b = 0;
    std::memcpy(&b, t->data, 2);
    return bf16_to_f32(b);
  }
  if (t->dtype == StDType::kF16 && t->nbytes >= 2) {
    uint16_t h = 0;
    std::memcpy(&h, t->data, 2);
    return fp16_to_f32(h);
  }
  return invalid_argument("dflash2: scalar tensor '%s' has unsupported dtype or truncated bytes (%llu)", name,
                          static_cast<unsigned long long>(t->nbytes));
}

void madvise_range(const uint8_t* ptr, size_t nbytes, int advice) {
#if defined(__unix__) || defined(__APPLE__)
  if (!ptr || nbytes == 0) return;
  const long ps = ::sysconf(_SC_PAGESIZE);
  if (ps <= 0) return;
  const uintptr_t mask = static_cast<uintptr_t>(ps) - 1;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
#if defined(__linux__)
  // On Linux, MADV_DONTNEED zeroes anonymous heap pages (corrupting malloc metadata
  // in host tests or non-mmap callers). Use non-destructive MADV_COLD instead, and
  // only advise strictly interior full pages so adjacent allocations are untouched.
  if (advice == MADV_DONTNEED) {
#ifdef MADV_COLD
    advice = MADV_COLD;
#else
    return;
#endif
  }
  const uintptr_t start = (addr + mask) & ~mask;
  const uintptr_t end = (addr + nbytes) & ~mask;
  if (end <= start) return;
  (void)::madvise(reinterpret_cast<void*>(start), static_cast<size_t>(end - start), advice);
#else
  const uintptr_t aligned = addr & ~mask;
  const size_t len = static_cast<size_t>((addr + nbytes) - aligned);
  (void)::madvise(reinterpret_cast<void*>(aligned), len, advice);
#endif
#else
  (void)ptr;
  (void)nbytes;
  (void)advice;
#endif
}

void madvise_random(const uint8_t* ptr, size_t nbytes) { madvise_range(ptr, nbytes, MADV_RANDOM); }

template <typename T>
const T* rebase_ptr(const uint8_t* base, const T* offset_as_ptr) {
  if (!offset_as_ptr) return nullptr;
  return reinterpret_cast<const T*>(base + reinterpret_cast<uintptr_t>(offset_as_ptr));
}

struct DenseMatrix {
  bool is_q8 = false;
  blocks::MatrixDesc mat;
  DenseWeights q8;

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
                  DType y_type, int ldy, const void* residual = nullptr, int ld_res = 0) {
  if (w.is_q8) {
    GemvArgs ga;
    ga.w = w.q8;
    ga.x = x;
    ga.x_type = DType::kBF16;
    ga.ldx = ldx;
    ga.batch = tokens;
    ga.y = y;
    ga.y_type = y_type;
    ga.ldy = ldy;
    ga.ep.residual = residual;
    ga.ep.ld_aux = ld_res;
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
  la.ld_residual = ld_res;
  return blocks::linear(s, la);
}

Status run_swiglu(backend::Stream& s, const DenseMatrix& gate, const DenseMatrix& up, const uint16_t* h, int ldh,
                  int tokens, uint16_t* y, int ldy) {
  if (gate.is_q8 && up.is_q8) {
    GemvArgs ga_up;
    ga_up.w = up.q8;
    ga_up.x = h;
    ga_up.x_type = DType::kBF16;
    ga_up.ldx = ldh;
    ga_up.batch = tokens;
    ga_up.y = y;
    ga_up.y_type = DType::kBF16;
    ga_up.ldy = ldy;
    TS_RETURN_IF_ERROR(kernels::dense::gemv(s, ga_up));

    GemvArgs ga_gate;
    ga_gate.w = gate.q8;
    ga_gate.x = h;
    ga_gate.x_type = DType::kBF16;
    ga_gate.ldx = ldh;
    ga_gate.batch = tokens;
    ga_gate.y = y;
    ga_gate.y_type = DType::kBF16;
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

Status run_lm_head(backend::Stream& s, const DenseWeights& lm_head, const uint16_t* x, int ldx, int tokens,
                   float* logits, int ld_logits) {
  if (lm_head.type == WeightType::kNvfp4) {
    blocks::LinearArgs la;
    la.w.n = lm_head.n;
    la.w.k = lm_head.k;
    la.w.format = blocks::MatrixFormat::kNVFP4;
    la.w.data = lm_head.data;
    la.w.scales = lm_head.nvfp4_scales;
    if (lm_head.nvfp4_num_segments > 0) {
      const int nseg = std::min(lm_head.nvfp4_num_segments, 3);
      la.w.num_segments = nseg;
      int start = 0;
      for (int i = 0; i < nseg; ++i) {
        la.w.segments[i] = {start, lm_head.nvfp4_seg_end[i], 1, lm_head.nvfp4_seg_scale[i]};
        start = lm_head.nvfp4_seg_end[i];
      }
    } else {
      la.w.num_segments = 1;
      la.w.segments[0] = {0, lm_head.n, 1, lm_head.nvfp4_gscale};
    }
    la.x = x;
    la.ldx = ldx;
    la.tokens = tokens;
    la.y = logits;
    la.y_type = DType::kF32;
    la.ldy = ld_logits;
    return blocks::linear(s, la);
  }
  GemvArgs ga;
  ga.w = lm_head;
  ga.x = x;
  ga.x_type = DType::kBF16;
  ga.ldx = ldx;
  ga.batch = tokens;
  ga.y = logits;
  ga.y_type = DType::kF32;
  ga.ldy = ld_logits;
  return kernels::dense::gemv(s, ga);
}

// Host-mmap codebook reader (0 GiB GPU VRAM). Supports BF16, Q8G, and F32.
struct HostCodebook {
  StDType dtype = StDType::kBF16;
  int rows = 0;
  int cols = 0;
  int groups = 0;
  int group_size = 0;
  const uint8_t* data = nullptr;
  const float* scales = nullptr;

  Status init(const TensorList& tl, const std::string& name, int expect_rows, int expect_cols) {
    const StTensor* t = tl.find(name);
    if (!t || !t->data) return not_found("dflash2: missing codebook '%s'", name.c_str());
    if (t->shape.size() != 2 || t->shape[0] != expect_rows || t->shape[1] != expect_cols) {
      return invalid_argument("dflash2: codebook '%s' shape mismatch (expected [%d,%d])", name.c_str(), expect_rows,
                              expect_cols);
    }
    rows = expect_rows;
    cols = expect_cols;
    dtype = t->dtype;
    data = t->data;
    if (dtype == StDType::kBF16) {
      const size_t need = static_cast<size_t>(rows) * static_cast<size_t>(cols) * 2u;
      if (t->nbytes < need) return invalid_argument("dflash2: BF16 codebook '%s' truncated", name.c_str());
      madvise_random(data, need);
      return Status::ok();
    }
    if (dtype == StDType::kF32) {
      const size_t need = static_cast<size_t>(rows) * static_cast<size_t>(cols) * 4u;
      if (t->nbytes < need) return invalid_argument("dflash2: F32 codebook '%s' truncated", name.c_str());
      madvise_random(data, need);
      return Status::ok();
    }
    if (dtype == StDType::kI8) {
      const size_t need_w = static_cast<size_t>(rows) * static_cast<size_t>(cols);
      if (t->nbytes < need_w) return invalid_argument("dflash2: Q8 codebook '%s' truncated", name.c_str());
      const StTensor* sc = tl.find(name + "_q8_scale");
      if (!sc || !sc->data || sc->dtype != StDType::kF32 || sc->shape.size() != 2 || sc->shape[0] != rows ||
          sc->shape[1] <= 0) {
        return invalid_argument("dflash2: Q8 codebook '%s' missing valid _q8_scale", name.c_str());
      }
      groups = static_cast<int>(sc->shape[1]);
      if ((cols % groups) != 0) {
        return invalid_argument("dflash2: Q8 codebook '%s' cols=%d not divisible by %d groups", name.c_str(), cols,
                                groups);
      }
      group_size = cols / groups;
      const size_t need_sc = static_cast<size_t>(rows) * static_cast<size_t>(groups) * sizeof(float);
      if (sc->nbytes < need_sc) return invalid_argument("dflash2: Q8 codebook '%s' scale truncated", name.c_str());
      scales = reinterpret_cast<const float*>(sc->data);
      madvise_random(data, need_w);
      madvise_random(sc->data, need_sc);
      return Status::ok();
    }
    return unimplemented("dflash2: unsupported codebook dtype for '%s'", name.c_str());
  }

  void mul_row_f32(int32_t row, const float* rhs, float* out) const {
    if (row < 0 || row >= rows) {
      std::memset(out, 0, static_cast<size_t>(cols) * sizeof(float));
      return;
    }
    if (dtype == StDType::kBF16) {
      const uint16_t* src = reinterpret_cast<const uint16_t*>(data) + static_cast<size_t>(row) * static_cast<size_t>(cols);
      for (int c = 0; c < cols; ++c) out[c] = bf16_to_f32(src[c]) * rhs[c];
    } else if (dtype == StDType::kI8) {
      const int8_t* src = reinterpret_cast<const int8_t*>(data) + static_cast<size_t>(row) * static_cast<size_t>(cols);
      const float* sc = scales + static_cast<size_t>(row) * static_cast<size_t>(groups);
      for (int g = 0; g < groups; ++g) {
        const float s = sc[g];
        const int base = g * group_size;
        for (int j = 0; j < group_size; ++j) {
          out[base + j] = static_cast<float>(src[base + j]) * s * rhs[base + j];
        }
      }
    } else {
      const float* src = reinterpret_cast<const float*>(data) + static_cast<size_t>(row) * static_cast<size_t>(cols);
      for (int c = 0; c < cols; ++c) out[c] = src[c] * rhs[c];
    }
  }

  float dot_row_f32(int32_t row, const float* vec) const {
    if (row < 0 || row >= rows) return 0.0f;
    float acc = 0.0f;
    if (dtype == StDType::kBF16) {
      const uint16_t* src = reinterpret_cast<const uint16_t*>(data) + static_cast<size_t>(row) * static_cast<size_t>(cols);
      for (int c = 0; c < cols; ++c) acc += bf16_to_f32(src[c]) * vec[c];
    } else if (dtype == StDType::kI8) {
      const int8_t* src = reinterpret_cast<const int8_t*>(data) + static_cast<size_t>(row) * static_cast<size_t>(cols);
      const float* sc = scales + static_cast<size_t>(row) * static_cast<size_t>(groups);
      for (int g = 0; g < groups; ++g) {
        const float s = sc[g];
        const int base = g * group_size;
        float gsum = 0.0f;
        for (int j = 0; j < group_size; ++j) gsum += static_cast<float>(src[base + j]) * vec[base + j];
        acc += gsum * s;
      }
    } else {
      const float* src = reinterpret_cast<const float*>(data) + static_cast<size_t>(row) * static_cast<size_t>(cols);
      for (int c = 0; c < cols; ++c) acc += src[c] * vec[c];
    }
    return acc;
  }
};

// Packs all DFlash2 device weights into one contiguous 256-byte-aligned device buffer.
class WeightPacker {
 public:
  explicit WeightPacker(const TensorList& tl) : tl_(tl) {}

  Result<const float*> add_norm_f32(const std::string& name, int width) {
    const StTensor* t = tl_.find(name);
    if (!t || !t->data) return not_found("dflash2: missing norm '%s'", name.c_str());
    if (t->numel() != width) {
      return invalid_argument("dflash2: norm '%s' numel=%lld != %d", name.c_str(), static_cast<long long>(t->numel()),
                              width);
    }
    if (t->dtype != StDType::kBF16 && t->dtype != StDType::kF32 && t->dtype != StDType::kF16) {
      return invalid_argument("dflash2: unsupported norm dtype for '%s'", name.c_str());
    }
    UploadEntry e;
    e.src = t;
    e.kind = UploadKind::kNormF32;
    e.nbytes = static_cast<size_t>(width) * sizeof(float);
    e.offset = up256(total_bytes_);
    total_bytes_ = e.offset + e.nbytes;
    entries_.push_back(e);
    return reinterpret_cast<const float*>(e.offset);
  }

  Result<const uint16_t*> add_bf16_raw(const std::string& name, int64_t expect_numel) {
    const StTensor* t = tl_.find(name);
    if (!t || !t->data) return not_found("dflash2: missing tensor '%s'", name.c_str());
    if (t->numel() != expect_numel) {
      return invalid_argument("dflash2: tensor '%s' numel=%lld != %lld", name.c_str(),
                              static_cast<long long>(t->numel()), static_cast<long long>(expect_numel));
    }
    if (t->dtype != StDType::kBF16 && t->dtype != StDType::kF32) {
      return invalid_argument("dflash2: tensor '%s' must be BF16 or F32", name.c_str());
    }
    UploadEntry e;
    e.src = t;
    e.kind = (t->dtype == StDType::kF32) ? UploadKind::kF32ToBf16 : UploadKind::kCopy;
    e.nbytes = static_cast<size_t>(expect_numel) * sizeof(uint16_t);
    e.offset = up256(total_bytes_);
    total_bytes_ = e.offset + e.nbytes;
    entries_.push_back(e);
    return reinterpret_cast<const uint16_t*>(e.offset);
  }

  Result<DenseMatrix> add_linear(const std::string& base, int n, int k) {
    const StTensor* w = tl_.find(base + ".weight");
    if (!w || !w->data) return not_found("dflash2: missing weight '%s.weight'", base.c_str());
    if (w->shape.size() != 2 || n <= 0 || k <= 0) {
      return invalid_argument("dflash2: weight '%s.weight' must be rank-2 with positive dims", base.c_str());
    }
    DenseMatrix dm;

    if (w->dtype == StDType::kI8) {
      if (w->shape[0] != n || w->shape[1] != k) {
        return invalid_argument("dflash2: Q8 '%s' shape [%lld,%lld] != [%d,%d]", base.c_str(),
                                static_cast<long long>(w->shape[0]), static_cast<long long>(w->shape[1]), n, k);
      }
      const size_t need_w = static_cast<size_t>(n) * static_cast<size_t>(k);
      if (w->nbytes < need_w) return invalid_argument("dflash2: Q8 '%s' truncated", base.c_str());
      const StTensor* sc = tl_.find(base + ".weight_q8_scale");
      if (!sc || !sc->data || sc->dtype != StDType::kF32 || sc->shape.size() != 2 || sc->shape[0] != n ||
          sc->shape[1] <= 0) {
        return invalid_argument("dflash2: Q8 '%s' missing valid .weight_q8_scale", base.c_str());
      }
      const int groups = static_cast<int>(sc->shape[1]);
      if ((k % groups) != 0) {
        return invalid_argument("dflash2: Q8 '%s' k=%d not divisible by %d groups", base.c_str(), k, groups);
      }
      TS_RETURN_IF_ERROR(kernels::dense::check_q8_shape(n, k, k / groups));
      const size_t need_sc = static_cast<size_t>(n) * static_cast<size_t>(groups) * sizeof(float);
      if (sc->nbytes < need_sc) return invalid_argument("dflash2: Q8 '%s' scale truncated", base.c_str());

      UploadEntry ew;
      ew.src = w;
      ew.kind = UploadKind::kCopy;
      ew.nbytes = need_w;
      ew.offset = up256(total_bytes_);
      total_bytes_ = ew.offset + ew.nbytes;
      entries_.push_back(ew);

      UploadEntry es;
      es.src = sc;
      es.kind = UploadKind::kCopy;
      es.nbytes = need_sc;
      es.offset = up256(total_bytes_);
      total_bytes_ = es.offset + es.nbytes;
      entries_.push_back(es);

      dm.is_q8 = true;
      dm.q8.type = WeightType::kQ8;
      dm.q8.n = n;
      dm.q8.k = k;
      dm.q8.group = k / groups;
      dm.q8.data = reinterpret_cast<const void*>(ew.offset);
      dm.q8.scales = reinterpret_cast<const float*>(es.offset);
      return dm;
    }

    if (w->dtype == StDType::kU8) {
      const StTensor* sc = tl_.find(base + ".weight_scale");
      const StTensor* gs = tl_.find(base + ".weight_scale_2");
      if (!sc || !sc->data || !gs || !gs->data) {
        return invalid_argument("dflash2: NVFP4 '%s' missing scale tensors", base.c_str());
      }
      TS_RETURN_IF_ERROR(blocks::nvfp4::check_shape(n, k, base.c_str()));
      if (w->shape[0] != n || w->shape[1] != k / 2) {
        return invalid_argument("dflash2: NVFP4 '%s' shape [%lld,%lld] != [%d,%d]", base.c_str(),
                                static_cast<long long>(w->shape[0]), static_cast<long long>(w->shape[1]), n, k / 2);
      }
      if (sc->dtype != StDType::kF8E4M3 || sc->shape.size() != 2 || sc->shape[0] != n || sc->shape[1] != k / 16) {
        return invalid_argument("dflash2: NVFP4 '%s' invalid .weight_scale", base.c_str());
      }
      const size_t need_c = blocks::nvfp4::code_bytes(n, k);
      const size_t need_s = blocks::nvfp4::scale_bytes(n, k);
      if (w->nbytes < need_c || sc->nbytes < need_s) {
        return invalid_argument("dflash2: NVFP4 '%s' truncated tensor data", base.c_str());
      }
      TS_ASSIGN_OR_RETURN(const float gscale, read_scalar_f32(gs, (base + ".weight_scale_2").c_str()));
      TS_RETURN_IF_ERROR(blocks::nvfp4::check_s(gscale, base.c_str()));

      UploadEntry ec;
      ec.src = w;
      ec.kind = UploadKind::kPackNvfp4Codes;
      ec.nbytes = need_c;
      ec.offset = up256(total_bytes_);
      ec.rows = n;
      ec.cols = k;
      total_bytes_ = ec.offset + ec.nbytes;
      entries_.push_back(ec);

      UploadEntry es;
      es.src = sc;
      es.kind = UploadKind::kPackNvfp4Scales;
      es.nbytes = need_s;
      es.offset = up256(total_bytes_);
      es.rows = n;
      es.cols = k;
      total_bytes_ = es.offset + es.nbytes;
      entries_.push_back(es);

      dm.is_q8 = false;
      dm.mat.n = n;
      dm.mat.k = k;
      dm.mat.format = blocks::MatrixFormat::kNVFP4;
      dm.mat.data = reinterpret_cast<const void*>(ec.offset);
      dm.mat.scales = reinterpret_cast<const void*>(es.offset);
      dm.mat.num_segments = 1;
      dm.mat.segments[0] = {0, n, 1, gscale};
      return dm;
    }

    if (w->dtype == StDType::kBF16 || w->dtype == StDType::kF32) {
      if (w->shape[0] != n || w->shape[1] != k) {
        return invalid_argument("dflash2: dense '%s' shape [%lld,%lld] != [%d,%d]", base.c_str(),
                                static_cast<long long>(w->shape[0]), static_cast<long long>(w->shape[1]), n, k);
      }
      const size_t src_elem = (w->dtype == StDType::kF32) ? 4u : 2u;
      const size_t need_src = static_cast<size_t>(n) * static_cast<size_t>(k) * src_elem;
      if (w->nbytes < need_src) return invalid_argument("dflash2: dense '%s' truncated", base.c_str());

      UploadEntry ew;
      ew.src = w;
      ew.kind = (w->dtype == StDType::kF32) ? UploadKind::kF32ToBf16 : UploadKind::kCopy;
      ew.nbytes = static_cast<size_t>(n) * static_cast<size_t>(k) * sizeof(uint16_t);
      ew.offset = up256(total_bytes_);
      total_bytes_ = ew.offset + ew.nbytes;
      entries_.push_back(ew);

      dm.is_q8 = false;
      dm.mat.n = n;
      dm.mat.k = k;
      dm.mat.format = blocks::MatrixFormat::kBF16;
      dm.mat.data = reinterpret_cast<const void*>(ew.offset);
      return dm;
    }

    return unimplemented("dflash2: unsupported weight dtype for '%s'", base.c_str());
  }

  // Pack NVFP4 q_proj, k_proj, v_proj contiguously so qkv_proj runs as 1 dispatch (0 extra VRAM)
  // while k_proj and v_proj remain directly addressable slices for consume_captures().
  Result<bool> try_add_stacked_nvfp4_qkv(const std::string& q_base, int q_dim, const std::string& k_base, int kv_dim,
                                         const std::string& v_base, int k, DenseMatrix* out_qkv, DenseMatrix* out_q,
                                         DenseMatrix* out_k, DenseMatrix* out_v) {
    const std::string bases[3] = {q_base, k_base, v_base};
    const int dims[3] = {q_dim, kv_dim, kv_dim};
    const StTensor* wt[3] = {};
    const StTensor* sc[3] = {};
    float gsc[3] = {};
    for (int i = 0; i < 3; ++i) {
      wt[i] = tl_.find(bases[i] + ".weight");
      sc[i] = tl_.find(bases[i] + ".weight_scale");
      const StTensor* gs = tl_.find(bases[i] + ".weight_scale_2");
      if (!wt[i] || !wt[i]->data || wt[i]->dtype != StDType::kU8 || !sc[i] || !sc[i]->data || !gs || !gs->data) {
        return false;
      }
      if ((dims[i] & 15) != 0 || (k & 63) != 0) return false;
      if (wt[i]->shape.size() != 2 || wt[i]->shape[0] != dims[i] || wt[i]->shape[1] != k / 2) return false;
      if (sc[i]->dtype != StDType::kF8E4M3 || sc[i]->shape.size() != 2 || sc[i]->shape[0] != dims[i] ||
          sc[i]->shape[1] != k / 16) {
        return false;
      }
      const size_t need_c = blocks::nvfp4::code_bytes(dims[i], k);
      const size_t need_s = blocks::nvfp4::scale_bytes(dims[i], k);
      if (wt[i]->nbytes < need_c || sc[i]->nbytes < need_s) return false;
      TS_ASSIGN_OR_RETURN(gsc[i], read_scalar_f32(gs, (bases[i] + ".weight_scale_2").c_str()));
      TS_RETURN_IF_ERROR(blocks::nvfp4::check_s(gsc[i], bases[i].c_str()));
    }

    const size_t codes_base = up256(total_bytes_);
    size_t c_off = codes_base;
    size_t c_offs[3] = {};
    for (int i = 0; i < 3; ++i) {
      c_offs[i] = c_off;
      const size_t nb = blocks::nvfp4::code_bytes(dims[i], k);
      UploadEntry ec;
      ec.src = wt[i];
      ec.kind = UploadKind::kPackNvfp4Codes;
      ec.nbytes = nb;
      ec.offset = c_off;
      ec.rows = dims[i];
      ec.cols = k;
      entries_.push_back(ec);
      c_off += nb;
    }
    total_bytes_ = c_off;

    const size_t scales_base = up256(total_bytes_);
    size_t s_off = scales_base;
    size_t s_offs[3] = {};
    for (int i = 0; i < 3; ++i) {
      s_offs[i] = s_off;
      const size_t nb = blocks::nvfp4::scale_bytes(dims[i], k);
      UploadEntry es;
      es.src = sc[i];
      es.kind = UploadKind::kPackNvfp4Scales;
      es.nbytes = nb;
      es.offset = s_off;
      es.rows = dims[i];
      es.cols = k;
      entries_.push_back(es);
      s_off += nb;
    }
    total_bytes_ = s_off;

    auto make_slice = [&](int idx) -> DenseMatrix {
      DenseMatrix dm;
      dm.is_q8 = false;
      dm.mat.n = dims[idx];
      dm.mat.k = k;
      dm.mat.format = blocks::MatrixFormat::kNVFP4;
      dm.mat.data = reinterpret_cast<const void*>(c_offs[idx]);
      dm.mat.scales = reinterpret_cast<const void*>(s_offs[idx]);
      dm.mat.num_segments = 1;
      dm.mat.segments[0] = {0, dims[idx], 1, gsc[idx]};
      return dm;
    };
    *out_q = make_slice(0);
    *out_k = make_slice(1);
    *out_v = make_slice(2);

    DenseMatrix qkv;
    qkv.is_q8 = false;
    qkv.mat.n = q_dim + 2 * kv_dim;
    qkv.mat.k = k;
    qkv.mat.format = blocks::MatrixFormat::kNVFP4;
    qkv.mat.data = reinterpret_cast<const void*>(codes_base);
    qkv.mat.scales = reinterpret_cast<const void*>(scales_base);
    qkv.mat.num_segments = 3;
    qkv.mat.segments[0] = {0, q_dim, 1, gsc[0]};
    qkv.mat.segments[1] = {q_dim, q_dim + kv_dim, 1, gsc[1]};
    qkv.mat.segments[2] = {q_dim + kv_dim, q_dim + 2 * kv_dim, 1, gsc[2]};
    *out_qkv = qkv;
    return true;
  }

  Result<backend::Buffer> upload(backend::Device& dev) const {
    TS_ASSIGN_OR_RETURN(backend::Buffer img, dev.alloc(up256(total_bytes_)));
    const bool direct_cpu = dev.info().integrated && img.data() != nullptr;
    std::vector<uint8_t> stage;
    for (const UploadEntry& e : entries_) {
      uint8_t* direct_dst = direct_cpu ? (img.as<uint8_t>() + e.offset) : nullptr;
      if (e.kind == UploadKind::kCopy) {
        if (direct_dst) {
          std::memcpy(direct_dst, e.src->data, e.nbytes);
        } else {
          TS_RETURN_IF_ERROR(dev.copy_to_device(img, e.offset, e.src->data, e.nbytes));
        }
        madvise_range(e.src->data, e.src->nbytes, MADV_DONTNEED);
        continue;
      }
      uint8_t* out = direct_dst;
      if (!out) {
        stage.resize(e.nbytes);
        out = stage.data();
      }
      if (e.kind == UploadKind::kNormF32) {
        float* dst = reinterpret_cast<float*>(out);
        const size_t cnt = e.nbytes / sizeof(float);
        if (e.src->dtype == StDType::kF32) {
          std::memcpy(dst, e.src->data, e.nbytes);
        } else if (e.src->dtype == StDType::kBF16) {
          for (size_t i = 0; i < cnt; ++i) {
            uint16_t b = 0;
            std::memcpy(&b, e.src->data + i * 2u, 2u);
            dst[i] = bf16_to_f32(b);
          }
        } else {
          for (size_t i = 0; i < cnt; ++i) {
            uint16_t h = 0;
            std::memcpy(&h, e.src->data + i * 2u, 2u);
            dst[i] = fp16_to_f32(h);
          }
        }
      } else if (e.kind == UploadKind::kF32ToBf16) {
        uint16_t* dst = reinterpret_cast<uint16_t*>(out);
        const size_t cnt = e.nbytes / sizeof(uint16_t);
        for (size_t i = 0; i < cnt; ++i) {
          float f = 0.0f;
          std::memcpy(&f, e.src->data + i * 4u, 4u);
          dst[i] = f32_to_bf16(f);
        }
      } else if (e.kind == UploadKind::kPackNvfp4Codes) {
        blocks::nvfp4::pack_codes(e.src->data, e.cols, 0, e.rows, out);
      } else if (e.kind == UploadKind::kPackNvfp4Scales) {
        blocks::nvfp4::pack_scales(e.src->data, e.cols, 0, e.rows, out);
      }
      if (!direct_dst) {
        TS_RETURN_IF_ERROR(dev.copy_to_device(img, e.offset, stage.data(), e.nbytes));
      }
      madvise_range(e.src->data, e.src->nbytes, MADV_DONTNEED);
    }
    return img;
  }

 private:
  enum class UploadKind : uint8_t {
    kCopy,
    kNormF32,
    kF32ToBf16,
    kPackNvfp4Codes,
    kPackNvfp4Scales,
  };

  struct UploadEntry {
    const StTensor* src = nullptr;
    UploadKind kind = UploadKind::kCopy;
    size_t offset = 0;
    size_t nbytes = 0;
    int rows = 0;
    int cols = 0;
  };

  const TensorList& tl_;
  std::vector<UploadEntry> entries_;
  size_t total_bytes_ = 256;  // Reserve offset 0 so valid rebased pointers are never nullptr.
};

struct LayerWeights {
  const float* input_norm = nullptr;
  const float* post_attn_norm = nullptr;
  const float* q_norm = nullptr;
  const float* k_norm = nullptr;
  DenseMatrix qkv_proj;
  DenseMatrix q_proj;
  DenseMatrix k_proj;
  DenseMatrix v_proj;
  DenseMatrix o_proj;
  DenseMatrix gate_proj;
  DenseMatrix up_proj;
  DenseMatrix down_proj;
  const uint16_t* attn_base_kernel = nullptr;
  DenseMatrix attn_kernel_proj;
  const uint16_t* mlp_base_kernel = nullptr;
  DenseMatrix mlp_kernel_proj;

  void rebase(const uint8_t* base) {
    input_norm = rebase_ptr(base, input_norm);
    post_attn_norm = rebase_ptr(base, post_attn_norm);
    q_norm = rebase_ptr(base, q_norm);
    k_norm = rebase_ptr(base, k_norm);
    qkv_proj.rebase(base);
    q_proj.rebase(base);
    k_proj.rebase(base);
    v_proj.rebase(base);
    o_proj.rebase(base);
    gate_proj.rebase(base);
    up_proj.rebase(base);
    down_proj.rebase(base);
    attn_base_kernel = rebase_ptr(base, attn_base_kernel);
    attn_kernel_proj.rebase(base);
    mlp_base_kernel = rebase_ptr(base, mlp_base_kernel);
    mlp_kernel_proj.rebase(base);
  }
};

}  // namespace

struct DFlash2Drafter::Impl {
  backend::Device* dev = nullptr;
  backend::Buffer weight_image;

  // Device weights (rebased into weight_image).
  DenseMatrix fc;
  const float* hidden_norm = nullptr;
  const float* final_norm = nullptr;
  std::vector<LayerWeights> layers;
  DenseMatrix hidden_proj;

  // Host-mmap codebooks (0 GiB GPU VRAM).
  HostCodebook pred_cb;
  HostCodebook succ_cb;

  // Strides.
  int ld_cap_compact = 0;
  int ld_h = 0;
  int ld_q = 0;
  int ld_kv = 0;
  int ld_qkv = 0;
  int ld_ffn = 0;
  int ld_conv_proj = 0;
  int ld_sel = 0;
  int ld_logits = 0;

  // Consume scratch (fixed chunk size kCapChunk).
  backend::Buffer cap_gather;
  backend::Buffer ctx_proj;
  backend::Buffer ctx_k_tmp;
  backend::Buffer ctx_v_tmp;
  backend::Buffer iota_dev;

  // Block-diffusion scratch (batch = block_size).
  backend::Buffer blk_h;
  backend::Buffer blk_norm;
  backend::Buffer blk_conv_proj;
  backend::Buffer blk_conv_out;
  backend::Buffer blk_qkv;
  backend::Buffer blk_att;
  backend::Buffer blk_mlp_mid;
  backend::Buffer blk_logits;
  backend::Buffer blk_h_sel;
  backend::Buffer topk_ids;
  backend::Buffer topk_vals;

  // Lazily-allocated per-sequence GPU context KV caches: [n_layers, max_ctx, n_kv_heads * head_dim] BF16.
  std::vector<backend::Buffer> k_ctx;
  std::vector<backend::Buffer> v_ctx;

  // Reusable host readback buffers for CandidateSelector.
  std::vector<int32_t> h_cand_ids;
  std::vector<float> h_unary_vals;
  std::vector<float> h_sel;
  std::vector<float> h_pvec;
  std::vector<uint16_t> h_blk_pad;

  size_t scratch_bytes() const {
    return cap_gather.size() + ctx_proj.size() + ctx_k_tmp.size() + ctx_v_tmp.size() + iota_dev.size() +
           blk_h.size() + blk_norm.size() + blk_conv_proj.size() + blk_conv_out.size() + blk_qkv.size() +
           blk_att.size() + blk_mlp_mid.size() + blk_logits.size() +
           blk_h_sel.size() + topk_ids.size() + topk_vals.size();
  }
};

DFlash2Drafter::DFlash2Drafter(DFlash2Config cfg, std::unique_ptr<Impl> impl)
    : cfg_(cfg), impl_(std::move(impl)) {}

DFlash2Drafter::~DFlash2Drafter() = default;

bool DFlash2Drafter::has_tensors(const TensorList& tl) {
  return tl.find("dflash2.fc.weight") != nullptr &&
         tl.find("dflash2.hidden_norm.weight") != nullptr &&
         tl.find("dflash2.norm.weight") != nullptr &&
         tl.find("dflash2.layers.0.self_attn.q_proj.weight") != nullptr &&
         tl.find("dflash2.candidate_selector.hidden_projection.weight") != nullptr &&
         tl.find("dflash2.candidate_selector.predecessor_codebook") != nullptr &&
         tl.find("dflash2.candidate_selector.successor_codebook") != nullptr;
}

Result<std::unique_ptr<DFlash2Drafter>> DFlash2Drafter::create(backend::Device& dev, backend::Stream& stream,
                                                               const TensorList& tl, const DFlash2Config& cfg) {
  (void)stream;
  if (cfg.hidden <= 0 || cfg.ffn <= 0 || cfg.n_layers <= 0 || cfg.n_heads <= 0 || cfg.n_kv_heads <= 0 ||
      cfg.head_dim <= 0 || cfg.vocab <= 0 || cfg.block_size < 2 || cfg.max_ctx <= 0 || cfg.max_seqs <= 0) {
    return invalid_argument("dflash2: invalid configuration dimensions");
  }
  if (cfg.conv_group_size <= 0 || (cfg.hidden % cfg.conv_group_size) != 0 || cfg.conv_taps <= 0) {
    return invalid_argument("dflash2: invalid conv config (hidden=%d group_size=%d taps=%d)", cfg.hidden,
                            cfg.conv_group_size, cfg.conv_taps);
  }
  if (cfg.selector_rank <= 0 || cfg.selector_top_k <= 0 || cfg.selector_top_k > 32) {
    return invalid_argument("dflash2: invalid selector config (rank=%d top_k=%d)", cfg.selector_rank,
                            cfg.selector_top_k);
  }

  auto impl = std::make_unique<Impl>();
  impl->dev = &dev;

  const int num_captures = static_cast<int>(cfg.target_layer_ids.size());
  const int cap_width = num_captures * cfg.hidden;
  const int q_dim = cfg.n_heads * cfg.head_dim;
  const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
  const int conv_groups = cfg.hidden / cfg.conv_group_size;
  const int conv_proj_dim = 2 * cfg.conv_taps * conv_groups;
  const int64_t base_kernel_numel = static_cast<int64_t>(2) * cfg.conv_taps * cfg.hidden;

  // 1. Plan and pack device weights into one contiguous buffer.
  WeightPacker packer(tl);
  TS_ASSIGN_OR_RETURN(impl->fc, packer.add_linear("dflash2.fc", cfg.hidden, cap_width));
  TS_ASSIGN_OR_RETURN(impl->hidden_norm, packer.add_norm_f32("dflash2.hidden_norm.weight", cfg.hidden));
  TS_ASSIGN_OR_RETURN(impl->final_norm, packer.add_norm_f32("dflash2.norm.weight", cfg.hidden));

  impl->layers.resize(static_cast<size_t>(cfg.n_layers));
  for (int l = 0; l < cfg.n_layers; ++l) {
    const std::string pfx = "dflash2.layers." + std::to_string(l);
    LayerWeights& lw = impl->layers[static_cast<size_t>(l)];
    TS_ASSIGN_OR_RETURN(lw.input_norm, packer.add_norm_f32(pfx + ".input_layernorm.weight", cfg.hidden));
    TS_ASSIGN_OR_RETURN(lw.post_attn_norm, packer.add_norm_f32(pfx + ".post_attention_layernorm.weight", cfg.hidden));
    TS_ASSIGN_OR_RETURN(lw.q_norm, packer.add_norm_f32(pfx + ".self_attn.q_norm.weight", cfg.head_dim));
    TS_ASSIGN_OR_RETURN(lw.k_norm, packer.add_norm_f32(pfx + ".self_attn.k_norm.weight", cfg.head_dim));
    TS_ASSIGN_OR_RETURN(const bool stacked_qkv,
                        packer.try_add_stacked_nvfp4_qkv(pfx + ".self_attn.q_proj", q_dim, pfx + ".self_attn.k_proj",
                                                         kv_dim, pfx + ".self_attn.v_proj", cfg.hidden, &lw.qkv_proj,
                                                         &lw.q_proj, &lw.k_proj, &lw.v_proj));
    if (!stacked_qkv) {
      TS_ASSIGN_OR_RETURN(lw.q_proj, packer.add_linear(pfx + ".self_attn.q_proj", q_dim, cfg.hidden));
      TS_ASSIGN_OR_RETURN(lw.k_proj, packer.add_linear(pfx + ".self_attn.k_proj", kv_dim, cfg.hidden));
      TS_ASSIGN_OR_RETURN(lw.v_proj, packer.add_linear(pfx + ".self_attn.v_proj", kv_dim, cfg.hidden));
    }
    TS_ASSIGN_OR_RETURN(lw.o_proj, packer.add_linear(pfx + ".self_attn.o_proj", cfg.hidden, q_dim));
    TS_ASSIGN_OR_RETURN(lw.gate_proj, packer.add_linear(pfx + ".mlp.gate_proj", cfg.ffn, cfg.hidden));
    TS_ASSIGN_OR_RETURN(lw.up_proj, packer.add_linear(pfx + ".mlp.up_proj", cfg.ffn, cfg.hidden));
    TS_ASSIGN_OR_RETURN(lw.down_proj, packer.add_linear(pfx + ".mlp.down_proj", cfg.hidden, cfg.ffn));
    TS_ASSIGN_OR_RETURN(lw.attn_base_kernel,
                        packer.add_bf16_raw(pfx + ".attention_conv.base_kernel", base_kernel_numel));
    TS_ASSIGN_OR_RETURN(lw.attn_kernel_proj,
                        packer.add_linear(pfx + ".attention_conv.kernel_projection", conv_proj_dim, cfg.hidden));
    TS_ASSIGN_OR_RETURN(lw.mlp_base_kernel, packer.add_bf16_raw(pfx + ".mlp_conv.base_kernel", base_kernel_numel));
    TS_ASSIGN_OR_RETURN(lw.mlp_kernel_proj,
                        packer.add_linear(pfx + ".mlp_conv.kernel_projection", conv_proj_dim, cfg.hidden));
  }
  TS_ASSIGN_OR_RETURN(impl->hidden_proj,
                      packer.add_linear("dflash2.candidate_selector.hidden_projection", cfg.selector_rank, cfg.hidden));

  // 2. Bind host-mmap CandidateSelector codebooks (0 GiB GPU VRAM).
  TS_RETURN_IF_ERROR(impl->pred_cb.init(tl, "dflash2.candidate_selector.predecessor_codebook", cfg.vocab,
                                        cfg.selector_rank));
  TS_RETURN_IF_ERROR(impl->succ_cb.init(tl, "dflash2.candidate_selector.successor_codebook", cfg.vocab,
                                        cfg.selector_rank));

  // 3. Upload packed device weights and rebase pointers.
  TS_ASSIGN_OR_RETURN(impl->weight_image, packer.upload(dev));
  const uint8_t* base = impl->weight_image.as<uint8_t>();
  impl->fc.rebase(base);
  impl->hidden_norm = rebase_ptr(base, impl->hidden_norm);
  impl->final_norm = rebase_ptr(base, impl->final_norm);
  for (LayerWeights& lw : impl->layers) lw.rebase(base);
  impl->hidden_proj.rebase(base);

  // 4. Allocate compact runtime scratch buffers.
  const int B = cfg.block_size;
  const int prop_count = B - 1;
  impl->ld_cap_compact = up64(cap_width);
  impl->ld_h = up64(cfg.hidden);
  impl->ld_q = up64(q_dim);
  impl->ld_kv = up64(kv_dim);
  impl->ld_qkv = up64(q_dim + 2 * kv_dim);
  impl->ld_ffn = up64(cfg.ffn);
  impl->ld_conv_proj = up64(conv_proj_dim);
  impl->ld_sel = up64(cfg.selector_rank);
  impl->ld_logits = up64(cfg.vocab);

  TS_ASSIGN_OR_RETURN(impl->cap_gather, dev.alloc(static_cast<size_t>(kCapChunk) * impl->ld_cap_compact * 2u));
  TS_ASSIGN_OR_RETURN(impl->ctx_proj, dev.alloc(static_cast<size_t>(kCapChunk) * impl->ld_h * 2u));
  TS_ASSIGN_OR_RETURN(impl->ctx_k_tmp, dev.alloc(static_cast<size_t>(kCapChunk) * impl->ld_kv * 2u));
  TS_ASSIGN_OR_RETURN(impl->ctx_v_tmp, dev.alloc(static_cast<size_t>(kCapChunk) * impl->ld_kv * 2u));
  TS_ASSIGN_OR_RETURN(impl->iota_dev, dev.alloc(static_cast<size_t>(kCapChunk) * sizeof(int32_t)));
  {
    std::vector<int32_t> iota(static_cast<size_t>(kCapChunk));
    for (int i = 0; i < kCapChunk; ++i) iota[static_cast<size_t>(i)] = i;
    TS_RETURN_IF_ERROR(dev.copy_to_device(impl->iota_dev, 0, iota.data(), iota.size() * sizeof(int32_t)));
  }

  TS_ASSIGN_OR_RETURN(impl->blk_h, dev.alloc(static_cast<size_t>(B) * impl->ld_h * 2u));
  TS_ASSIGN_OR_RETURN(impl->blk_norm, dev.alloc(static_cast<size_t>(B) * impl->ld_h * 2u));
  TS_ASSIGN_OR_RETURN(impl->blk_conv_proj, dev.alloc(static_cast<size_t>(B) * impl->ld_conv_proj * 2u));
  TS_ASSIGN_OR_RETURN(impl->blk_conv_out, dev.alloc(static_cast<size_t>(B) * impl->ld_h * 2u));
  TS_ASSIGN_OR_RETURN(impl->blk_qkv, dev.alloc(static_cast<size_t>(B) * impl->ld_qkv * 2u));
  TS_ASSIGN_OR_RETURN(impl->blk_att, dev.alloc(static_cast<size_t>(B) * impl->ld_q * 2u));
  TS_ASSIGN_OR_RETURN(impl->blk_mlp_mid, dev.alloc(static_cast<size_t>(B) * impl->ld_ffn * 2u));
  TS_ASSIGN_OR_RETURN(impl->blk_logits, dev.alloc(static_cast<size_t>(B) * impl->ld_logits * sizeof(float)));
  TS_ASSIGN_OR_RETURN(impl->blk_h_sel, dev.alloc(static_cast<size_t>(prop_count) * impl->ld_sel * sizeof(float)));
  TS_ASSIGN_OR_RETURN(impl->topk_ids,
                      dev.alloc(static_cast<size_t>(prop_count) * cfg.selector_top_k * sizeof(int32_t)));
  TS_ASSIGN_OR_RETURN(impl->topk_vals,
                      dev.alloc(static_cast<size_t>(prop_count) * cfg.selector_top_k * sizeof(float)));

  impl->k_ctx.resize(static_cast<size_t>(cfg.max_seqs));
  impl->v_ctx.resize(static_cast<size_t>(cfg.max_seqs));
  impl->h_cand_ids.resize(static_cast<size_t>(prop_count) * cfg.selector_top_k);
  impl->h_unary_vals.resize(static_cast<size_t>(prop_count) * cfg.selector_top_k);
  impl->h_sel.resize(static_cast<size_t>(prop_count) * impl->ld_sel);
  impl->h_pvec.resize(static_cast<size_t>(cfg.selector_rank));

  TS_LOG_INFO("dflash2: loaded %.1f MiB weights + %.1f MiB scratch on GPU (codebooks host-mmap, 0 GiB VRAM)",
              impl->weight_image.size() / (1024.0 * 1024.0), impl->scratch_bytes() / (1024.0 * 1024.0));
  return std::unique_ptr<DFlash2Drafter>(new DFlash2Drafter(cfg, std::move(impl)));
}

Status DFlash2Drafter::ensure_seq(int seq) {
  if (seq < 0 || seq >= cfg_.max_seqs) return invalid_argument("dflash2: invalid seq %d (max_seqs=%d)", seq, cfg_.max_seqs);
  const size_t idx = static_cast<size_t>(seq);
  if (impl_->k_ctx[idx].valid() && impl_->v_ctx[idx].valid()) return Status::ok();
  const size_t kv_dim = static_cast<size_t>(cfg_.n_kv_heads) * static_cast<size_t>(cfg_.head_dim);
  const size_t bytes =
      static_cast<size_t>(cfg_.n_layers) * static_cast<size_t>(cfg_.max_ctx) * kv_dim * sizeof(uint16_t);
  TS_ASSIGN_OR_RETURN(backend::Buffer k_buf, impl_->dev->alloc(bytes));
  TS_ASSIGN_OR_RETURN(backend::Buffer v_buf, impl_->dev->alloc(bytes));
  impl_->k_ctx[idx] = std::move(k_buf);
  impl_->v_ctx[idx] = std::move(v_buf);
  return Status::ok();
}

Status DFlash2Drafter::consume_captures(backend::Stream& stream, const uint16_t* captured_h, int ld_cap, int seq,
                                        const int32_t* dev_tok_indices, const int32_t* dev_dst_positions, int count) {
  if (count <= 0) return Status::ok();
  if (!captured_h || !dev_tok_indices || !dev_dst_positions) {
    return invalid_argument("dflash2::consume_captures: null pointer");
  }
  const int cap_width = static_cast<int>(cfg_.target_layer_ids.size()) * cfg_.hidden;
  if (ld_cap < cap_width) {
    return invalid_argument("dflash2::consume_captures: ld_cap %d < %d", ld_cap, cap_width);
  }
  TS_RETURN_IF_ERROR(ensure_seq(seq));

  const size_t kv_dim = static_cast<size_t>(cfg_.n_kv_heads) * static_cast<size_t>(cfg_.head_dim);
  const size_t layer_stride = static_cast<size_t>(cfg_.max_ctx) * kv_dim;
  uint16_t* k_ctx_base = impl_->k_ctx[static_cast<size_t>(seq)].as<uint16_t>();
  uint16_t* v_ctx_base = impl_->v_ctx[static_cast<size_t>(seq)].as<uint16_t>();

  for (int off = 0; off < count; off += kCapChunk) {
    const int n = std::min(kCapChunk, count - off);
    TS_RETURN_IF_ERROR(blocks::dspark_gather_rows(stream, captured_h, ld_cap, dev_tok_indices + off,
                                                  impl_->cap_gather.as<uint16_t>(), impl_->ld_cap_compact, n,
                                                  cap_width));
    TS_RETURN_IF_ERROR(run_linear(stream, impl_->fc, impl_->cap_gather.as<uint16_t>(), impl_->ld_cap_compact, n,
                                  impl_->ctx_proj.as<uint16_t>(), DType::kBF16, impl_->ld_h));
    TS_RETURN_IF_ERROR(blocks::dspark_rmsnorm_inplace(stream, impl_->ctx_proj.as<uint16_t>(), impl_->ld_h,
                                                      impl_->hidden_norm, n, cfg_.hidden, cfg_.rms_eps));

    for (int l = 0; l < cfg_.n_layers; ++l) {
      const LayerWeights& lw = impl_->layers[static_cast<size_t>(l)];
      TS_RETURN_IF_ERROR(run_linear(stream, lw.k_proj, impl_->ctx_proj.as<uint16_t>(), impl_->ld_h, n,
                                    impl_->ctx_k_tmp.as<uint16_t>(), DType::kBF16, impl_->ld_kv));
      TS_RETURN_IF_ERROR(run_linear(stream, lw.v_proj, impl_->ctx_proj.as<uint16_t>(), impl_->ld_h, n,
                                    impl_->ctx_v_tmp.as<uint16_t>(), DType::kBF16, impl_->ld_kv));
      uint16_t* k_ctx_l = k_ctx_base + static_cast<size_t>(l) * layer_stride;
      uint16_t* v_ctx_l = v_ctx_base + static_cast<size_t>(l) * layer_stride;
      TS_RETURN_IF_ERROR(blocks::dspark_scatter_ctx_kv(
          stream, impl_->ctx_k_tmp.as<uint16_t>(), impl_->ctx_v_tmp.as<uint16_t>(), impl_->ld_kv, lw.k_norm, k_ctx_l,
          v_ctx_l, impl_->iota_dev.as<int32_t>(), dev_dst_positions + off, n, cfg_.n_kv_heads, cfg_.head_dim,
          cfg_.rms_eps, cfg_.rope_theta, cfg_.max_ctx));
    }
  }
  return Status::ok();
}

Status DFlash2Drafter::draft_greedy(backend::Stream& stream, int seq, int anchor_pos, int32_t anchor_id,
                                    const uint16_t* blk_embeds_bf16, const DenseWeights& lm_head,
                                    std::vector<int32_t>* out_drafts) {
  if (!blk_embeds_bf16 || !out_drafts) return invalid_argument("dflash2::draft_greedy: null pointer");
  if (!lm_head.data || lm_head.n <= 0 || lm_head.k != cfg_.hidden) {
    return invalid_argument("dflash2::draft_greedy: invalid lm_head [%d,%d] (expected k=%d)", lm_head.n, lm_head.k,
                            cfg_.hidden);
  }
  TS_RETURN_IF_ERROR(ensure_seq(seq));

  const int B = cfg_.block_size;
  const int prop_count = B - 1;
  const int rope_pos = std::max(0, anchor_pos);
  const int ctx_len = std::max(0, std::min(anchor_pos, cfg_.max_ctx));
  const size_t kv_dim = static_cast<size_t>(cfg_.n_kv_heads) * static_cast<size_t>(cfg_.head_dim);
  const size_t layer_stride = static_cast<size_t>(cfg_.max_ctx) * kv_dim;
  const uint16_t* k_ctx_base = impl_->k_ctx[static_cast<size_t>(seq)].as<uint16_t>();
  const uint16_t* v_ctx_base = impl_->v_ctx[static_cast<size_t>(seq)].as<uint16_t>();

  // 1. Copy [block_size, hidden] BF16 embeddings into working buffer blk_h.
  if (impl_->ld_h == cfg_.hidden) {
    const size_t bytes = static_cast<size_t>(B) * static_cast<size_t>(cfg_.hidden) * sizeof(uint16_t);
    TS_RETURN_IF_ERROR(impl_->dev->copy_to_device_async(impl_->blk_h, 0, blk_embeds_bf16, bytes, stream));
  } else {
    impl_->h_blk_pad.assign(static_cast<size_t>(B) * static_cast<size_t>(impl_->ld_h), 0);
    for (int t = 0; t < B; ++t) {
      std::memcpy(impl_->h_blk_pad.data() + static_cast<size_t>(t) * static_cast<size_t>(impl_->ld_h),
                  blk_embeds_bf16 + static_cast<size_t>(t) * static_cast<size_t>(cfg_.hidden),
                  static_cast<size_t>(cfg_.hidden) * sizeof(uint16_t));
    }
    TS_RETURN_IF_ERROR(impl_->dev->copy_to_device_async(impl_->blk_h, 0, impl_->h_blk_pad.data(),
                                                        impl_->h_blk_pad.size() * sizeof(uint16_t), stream));
  }

  uint16_t* h = impl_->blk_h.as<uint16_t>();
  uint16_t* norm_buf = impl_->blk_norm.as<uint16_t>();
  uint16_t* conv_proj = impl_->blk_conv_proj.as<uint16_t>();
  uint16_t* conv_out = impl_->blk_conv_out.as<uint16_t>();
  const int q_dim = cfg_.n_heads * cfg_.head_dim;
  const int kv_dim_i = cfg_.n_kv_heads * cfg_.head_dim;
  uint16_t* q_buf = impl_->blk_qkv.as<uint16_t>();
  uint16_t* k_buf = q_buf + q_dim;
  uint16_t* v_buf = q_buf + q_dim + kv_dim_i;
  uint16_t* att_buf = impl_->blk_att.as<uint16_t>();
  uint16_t* mid_buf = impl_->blk_mlp_mid.as<uint16_t>();

  // 2. Run 5 DFlash2 block-diffusion layers (zero mid-pass host syncs).
  for (int l = 0; l < cfg_.n_layers; ++l) {
    const LayerWeights& lw = impl_->layers[static_cast<size_t>(l)];

    // Pre-attention norm + attention_conv prepare (side=0).
    TS_RETURN_IF_ERROR(blocks::dspark_rmsnorm(stream, h, impl_->ld_h, norm_buf, impl_->ld_h, lw.input_norm, B,
                                              cfg_.hidden, cfg_.rms_eps));
    TS_RETURN_IF_ERROR(run_linear(stream, lw.attn_kernel_proj, norm_buf, impl_->ld_h, B, conv_proj, DType::kBF16,
                                  impl_->ld_conv_proj));
    TS_RETURN_IF_ERROR(blocks::dspark_grouped_conv(stream, norm_buf, impl_->ld_h, conv_proj, impl_->ld_conv_proj,
                                                   lw.attn_base_kernel, nullptr, 0, conv_out, impl_->ld_h, B,
                                                   cfg_.hidden, cfg_.conv_group_size, cfg_.conv_taps, /*side=*/0));

    // QKV projections (fused 1-dispatch NVFP4 when stacked) + QK norm + NeoX RoPE + bidirectional GQA SDPA.
    if (lw.qkv_proj.mat.data != nullptr) {
      TS_RETURN_IF_ERROR(run_linear(stream, lw.qkv_proj, conv_out, impl_->ld_h, B, q_buf, DType::kBF16, impl_->ld_qkv));
    } else {
      TS_RETURN_IF_ERROR(run_linear(stream, lw.q_proj, conv_out, impl_->ld_h, B, q_buf, DType::kBF16, impl_->ld_qkv));
      TS_RETURN_IF_ERROR(run_linear(stream, lw.k_proj, conv_out, impl_->ld_h, B, k_buf, DType::kBF16, impl_->ld_qkv));
      TS_RETURN_IF_ERROR(run_linear(stream, lw.v_proj, conv_out, impl_->ld_h, B, v_buf, DType::kBF16, impl_->ld_qkv));
    }
    TS_RETURN_IF_ERROR(blocks::dspark_blk_qk_norm_rope(stream, q_buf, impl_->ld_qkv, k_buf, impl_->ld_qkv, lw.q_norm,
                                                       lw.k_norm, B, rope_pos, cfg_.n_heads, cfg_.n_kv_heads,
                                                       cfg_.head_dim, cfg_.rms_eps, cfg_.rope_theta));

    const uint16_t* k_ctx_l = k_ctx_base + static_cast<size_t>(l) * layer_stride;
    const uint16_t* v_ctx_l = v_ctx_base + static_cast<size_t>(l) * layer_stride;
    TS_RETURN_IF_ERROR(blocks::dspark_blk_gqa_sdpa(stream, q_buf, impl_->ld_qkv, k_buf, v_buf, impl_->ld_qkv, k_ctx_l,
                                                   v_ctx_l, att_buf, impl_->ld_q, B, ctx_len, cfg_.n_heads,
                                                   cfg_.n_kv_heads, cfg_.head_dim));

    // Output projection + attention_conv finish (side=1) + residual add into h.
    TS_RETURN_IF_ERROR(run_linear(stream, lw.o_proj, att_buf, impl_->ld_q, B, conv_out, DType::kBF16, impl_->ld_h));
    TS_RETURN_IF_ERROR(blocks::dspark_grouped_conv(stream, conv_out, impl_->ld_h, conv_proj, impl_->ld_conv_proj,
                                                   lw.attn_base_kernel, h, impl_->ld_h, h, impl_->ld_h, B, cfg_.hidden,
                                                   cfg_.conv_group_size, cfg_.conv_taps, /*side=*/1));

    // Post-attention norm + mlp_conv prepare (side=0).
    TS_RETURN_IF_ERROR(blocks::dspark_rmsnorm(stream, h, impl_->ld_h, norm_buf, impl_->ld_h, lw.post_attn_norm, B,
                                              cfg_.hidden, cfg_.rms_eps));
    TS_RETURN_IF_ERROR(run_linear(stream, lw.mlp_kernel_proj, norm_buf, impl_->ld_h, B, conv_proj, DType::kBF16,
                                  impl_->ld_conv_proj));
    TS_RETURN_IF_ERROR(blocks::dspark_grouped_conv(stream, norm_buf, impl_->ld_h, conv_proj, impl_->ld_conv_proj,
                                                   lw.mlp_base_kernel, nullptr, 0, conv_out, impl_->ld_h, B,
                                                   cfg_.hidden, cfg_.conv_group_size, cfg_.conv_taps, /*side=*/0));

    // Fused SwiGLU MLP + down projection + mlp_conv finish (side=1) + residual add into h.
    TS_RETURN_IF_ERROR(run_swiglu(stream, lw.gate_proj, lw.up_proj, conv_out, impl_->ld_h, B, mid_buf, impl_->ld_ffn));
    TS_RETURN_IF_ERROR(run_linear(stream, lw.down_proj, mid_buf, impl_->ld_ffn, B, conv_out, DType::kBF16, impl_->ld_h));
    TS_RETURN_IF_ERROR(blocks::dspark_grouped_conv(stream, conv_out, impl_->ld_h, conv_proj, impl_->ld_conv_proj,
                                                   lw.mlp_base_kernel, h, impl_->ld_h, h, impl_->ld_h, B, cfg_.hidden,
                                                   cfg_.conv_group_size, cfg_.conv_taps, /*side=*/1));
  }

  // 3. Final norm -> proposal rows [1..block_size-1].
  TS_RETURN_IF_ERROR(blocks::dspark_rmsnorm(stream, h, impl_->ld_h, norm_buf, impl_->ld_h, impl_->final_norm, B,
                                            cfg_.hidden, cfg_.rms_eps));
  const uint16_t* prop_h = norm_buf + static_cast<size_t>(impl_->ld_h);

  // 4. Target LM head GEMV on only the prop_count (=7) proposal rows (dense_q8_bf16_gemm8x16_k128_k handles B=2..8).
  //    Default 3-band shortlist for Nanbeige ([0..65536) U [152320..152832) U [166080..166144) = 66,112 rows) cuts draft
  //    lm_head DRAM reads 2.51x while keeping ~99-100% coverage; target verify always scores full vocab -> 100% lossless.
  constexpr int kBand0Count = 65536;
  constexpr int kBand1Start = 152320;
  constexpr int kBand1Count = 512;
  constexpr int kBand2Start = 166080;
  constexpr int kBand2Count = 64;
  constexpr int kThreeBandCols = kBand0Count + kBand1Count + kBand2Count;  // 66112

  const int full_vocab = std::min(cfg_.vocab, lm_head.n);
  const int draft_mode = resolve_draft_head_mode();
  const bool use_3band =
      (draft_mode < 0 && lm_head.type == WeightType::kQ8 && full_vocab >= kBand2Start + kBand2Count);
  int vocab_cols = full_vocab;
  if (use_3band) {
    vocab_cols = kThreeBandCols;
  } else if (draft_mode > 0 && draft_mode < full_vocab && full_vocab >= 1024) {
    vocab_cols = (std::max(1024, std::min(draft_mode, full_vocab)) / 256) * 256;
  }
  const int ld_logits = up64(vocab_cols);
  if (ld_logits > impl_->ld_logits) {
    TS_ASSIGN_OR_RETURN(impl_->blk_logits,
                        impl_->dev->alloc(static_cast<size_t>(B) * static_cast<size_t>(ld_logits) * sizeof(float)));
    impl_->ld_logits = ld_logits;
  }
  float* logits_ptr = impl_->blk_logits.as<float>();
  if (use_3band) {
    TS_RETURN_IF_ERROR(run_lm_head(stream, slice_q8_rows(lm_head, 0, kBand0Count), prop_h, impl_->ld_h, prop_count,
                                   logits_ptr, ld_logits));
    TS_RETURN_IF_ERROR(run_lm_head(stream, slice_q8_rows(lm_head, kBand1Start, kBand1Count), prop_h, impl_->ld_h,
                                   prop_count, logits_ptr + kBand0Count, ld_logits));
    TS_RETURN_IF_ERROR(run_lm_head(stream, slice_q8_rows(lm_head, kBand2Start, kBand2Count), prop_h, impl_->ld_h,
                                   prop_count, logits_ptr + kBand0Count + kBand1Count, ld_logits));
  } else {
    DenseWeights lm_head_draft = lm_head;
    lm_head_draft.n = vocab_cols;
    TS_RETURN_IF_ERROR(run_lm_head(stream, lm_head_draft, prop_h, impl_->ld_h, prop_count, logits_ptr, ld_logits));
  }
  TS_RETURN_IF_ERROR(blocks::dspark_topk_f32_rows(stream, logits_ptr, prop_count, ld_logits, vocab_cols,
                                                  cfg_.selector_top_k, impl_->topk_ids.as<int32_t>(),
                                                  impl_->topk_vals.as<float>()));
  TS_RETURN_IF_ERROR(run_linear(stream, impl_->hidden_proj, prop_h, impl_->ld_h, prop_count,
                                impl_->blk_h_sel.as<float>(), DType::kF32, impl_->ld_sel));

  // 5. Single stream sync + tiny host readback (top-K ids/vals + h_sel) + CPU CandidateSelector walk.
  TS_RETURN_IF_ERROR(stream.synchronize());
  const size_t topk_cnt = static_cast<size_t>(prop_count) * static_cast<size_t>(cfg_.selector_top_k);
  TS_RETURN_IF_ERROR(impl_->dev->copy_to_host(impl_->h_cand_ids.data(), impl_->topk_ids, 0, topk_cnt * sizeof(int32_t)));
  TS_RETURN_IF_ERROR(impl_->dev->copy_to_host(impl_->h_unary_vals.data(), impl_->topk_vals, 0, topk_cnt * sizeof(float)));
  TS_RETURN_IF_ERROR(impl_->dev->copy_to_host(impl_->h_sel.data(), impl_->blk_h_sel, 0,
                                              impl_->h_sel.size() * sizeof(float)));
  if (use_3band) {
    for (size_t i = 0; i < topk_cnt; ++i) {
      int32_t id = impl_->h_cand_ids[i];
      if (id >= kBand0Count + kBand1Count) {
        impl_->h_cand_ids[i] = kBand2Start + (id - (kBand0Count + kBand1Count));
      } else if (id >= kBand0Count) {
        impl_->h_cand_ids[i] = kBand1Start + (id - kBand0Count);
      }
    }
  }

  out_drafts->clear();
  out_drafts->reserve(static_cast<size_t>(prop_count));
  int32_t prev_tok = anchor_id;
  for (int t = 0; t < prop_count; ++t) {
    const float* h_sel_t = impl_->h_sel.data() + static_cast<size_t>(t) * static_cast<size_t>(impl_->ld_sel);
    impl_->pred_cb.mul_row_f32(prev_tok, h_sel_t, impl_->h_pvec.data());

    const int32_t* cands = impl_->h_cand_ids.data() + static_cast<size_t>(t) * static_cast<size_t>(cfg_.selector_top_k);
    const float* unary = impl_->h_unary_vals.data() + static_cast<size_t>(t) * static_cast<size_t>(cfg_.selector_top_k);
    int best_c = 0;
    float best_score = -std::numeric_limits<float>::infinity();
    for (int c = 0; c < cfg_.selector_top_k; ++c) {
      const float score = unary[c] + impl_->succ_cb.dot_row_f32(cands[c], impl_->h_pvec.data());
      if (c == 0 || score > best_score) {
        best_score = score;
        best_c = c;
      }
    }
    const int32_t tok = cands[best_c];
    out_drafts->push_back(tok);
    prev_tok = tok;
  }
  return Status::ok();
}

}  // namespace spec
}  // namespace ts
