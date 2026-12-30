// Qwen4 MoE hybrid family recipe and ForwardModel (Qwen4-35B-A3B).
// Supports BF16, FP8 (block-128 / per-row), and NVFP4 premix with configurable PLE n-gram table offload (gpu/ram/disk).
#include "family/qwen4_moe.h"

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "blocks/embed.h"
#include "blocks/fp8.h"
#include "blocks/fused_linear.h"
#include "blocks/gdn.h"
#include "blocks/kv_codecs_split.h"
#include "blocks/linear.h"
#include "blocks/mlp.h"
#include "blocks/norm.h"
#include "blocks/nvfp4_format.h"
#include "blocks/moe_ops.h"
#include "blocks/octane_ops.h"
#include "blocks/qwen4_ops.h"
#include "blocks/qwen_vision.h"
#include "core/log.h"
#include "family/qsa_policy.h"
#include "lm/attention.h"
#include "lm/block_ops.h"
#include "lm/block_sampler.h"
#include "lm/step_blocks.h"
#include "weights/sw2.h"

namespace ts {
namespace family {

namespace {

using weights::StDType;
using weights::StTensor;
using weights::TensorList;

constexpr const char* kId = "qwen4_moe";
constexpr int kQwen4TokenizerIds = 248077;
constexpr int kDefaultDraftHeadRows = 65536;
constexpr size_t kKvAutoLimit = size_t{8} << 30;

inline int up64(int n) { return (n + 63) / 64 * 64; }
inline size_t up256(size_t n) { return (n + 255) / 256 * 256; }

bool resolve_qsa_enabled() {
  if (const char* env = std::getenv("TS_QWEN4_QSA"); env && env[0] != '\0') {
    return std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0 && std::strcmp(env, "off") != 0;
  }
  return true;
}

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

size_t host_ram_bytes() {
  const long pages = ::sysconf(_SC_PHYS_PAGES);
  const long psize = ::sysconf(_SC_PAGESIZE);
  if (pages <= 0 || psize <= 0) return 0;
  return static_cast<size_t>(pages) * static_cast<size_t>(psize);
}

#if defined(__linux__) && defined(MADV_POPULATE_READ)
size_t host_mem_available_bytes() {
  std::FILE* f = std::fopen("/proc/meminfo", "r");
  if (!f) return 0;
  char line[256];
  size_t avail_bytes = 0;
  while (std::fgets(line, sizeof(line), f)) {
    unsigned long long kb = 0;
    if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
      avail_bytes = static_cast<size_t>(kb) * 1024u;
      break;
    }
  }
  std::fclose(f);
  return avail_bytes;
}
#endif

void madvise_range(const uint8_t* ptr, size_t nbytes, int& advice) {
  if (!ptr || nbytes == 0) return;
  const long ps = ::sysconf(_SC_PAGESIZE);
  if (ps <= 0) return;
  const uintptr_t pmask = static_cast<uintptr_t>(ps) - 1;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  const uintptr_t aligned = addr & ~pmask;
  const size_t len = static_cast<size_t>((addr + nbytes) - aligned);
#if defined(__linux__) && defined(MADV_POPULATE_READ)
  if (advice == MADV_POPULATE_READ) {
    // A single WILLNEED may read only the device read-ahead limit. Queue
    // smaller requests, then finish populating each window before advancing.
    const size_t chunk = std::max<size_t>(128u << 10, ps);
    const size_t window = std::max<size_t>(8u << 20, chunk);
    for (size_t off = 0; off < len; off += window) {
      const size_t count = std::min(window, len - off);
      if (count > chunk) {
        for (size_t i = 0; i < count; i += chunk) {
          (void)::madvise(reinterpret_cast<void*>(aligned + off + i), std::min(chunk, count - i), MADV_WILLNEED);
        }
      }
      if (::madvise(reinterpret_cast<void*>(aligned + off), count, advice) != 0) break;
      if (off + count == len) return;
    }
    TS_LOG_WARN("qwen4: PLE MADV_POPULATE_READ failed, falling back to MADV_WILLNEED");
    advice = MADV_WILLNEED;
  }
#endif
  (void)::madvise(reinterpret_cast<void*>(aligned), len, advice);
}

const char* ngram_offload_name(NgramOffload m) {
  switch (m) {
    case NgramOffload::kGpu: return "gpu";
    case NgramOffload::kRam: return "ram";
    case NgramOffload::kDisk: return "disk";
    default: return "auto";
  }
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

// ---- Exact Qwen4 PLE N-gram Hash + Host-Resident Sharded Lookup ----

constexpr uint64_t kSplitMixGamma = 0x9E3779B97F4A7C15ULL;
constexpr uint64_t kSplitMixM1 = 0xBF58476D1CE4E5B9ULL;
constexpr uint64_t kSplitMixM2 = 0x94D049BB133111EBULL;
constexpr uint64_t kPrime1 = 10007ULL;

uint64_t splitmix64(uint64_t v) {
  v = v + kSplitMixGamma;
  v = (v ^ (v >> 30)) * kSplitMixM1;
  v = (v ^ (v >> 27)) * kSplitMixM2;
  return v ^ (v >> 31);
}

bool is_prime_i64(int64_t v) {
  if (v < 2) return false;
  if (v % 2 == 0) return v == 2;
  for (int64_t d = 3; d * d <= v; d += 2) {
    if (v % d == 0) return false;
  }
  return true;
}

int64_t find_nth_prime_after(int64_t start, int64_t count) {
  int64_t p = start;
  for (int64_t i = 0; i < count; ++i) {
    ++p;
    while (!is_prime_i64(p)) ++p;
  }
  return p;
}

struct NgramShardView {
  const uint8_t* data = nullptr;
  const uint8_t* scales = nullptr;  // optional per-row or scalar scale (I8 or F8_E4M3)
  StDType dtype = StDType::kBF16;
  StDType scale_dtype = StDType::kF32;
  bool scale_per_row = false;
  int scale_blocks = 1;  // >1: block-wise NF4 (e.g. 4 blocks of 32 elems per 128-dim row)
  int64_t rows = 0;
  int64_t cols = 0;  // head_dim_per_ngram (128)
};

class Qwen4NgramTable {
 public:
  Status init(const std::string& source_path, const std::string& ple_prefix, const weights::Qwen3Config& cfg,
              const weights::Qwen4MoeConfig& q4, int ple_layer_index) {
    TS_ASSIGN_OR_RETURN(source_, weights::open_model_source(source_path));
    const TensorList& tl = source_->tensors();

    ngram_size_ = static_cast<int>(q4.ngram_size);
    context_len_ = ngram_size_ - 1;
    heads_per_ngram_ = static_cast<int>(q4.heads_per_ngram);
    ngram_heads_ = (ngram_size_ - 1) * heads_per_ngram_;
    head_dim_ = static_cast<int>(q4.ple_embed_dim / ngram_heads_);
    eos_token_id_ = cfg.eos_token_id >= 0 ? cfg.eos_token_id : 248044;

    // Load or compute multipliers, head_vocab_sizes, head_offsets.
    const std::string emb_pre = ple_prefix + "ple_embedding.";
    if (const StTensor* tm = tl.find(emb_pre + "layer_multipliers"); tm && tm->dtype == StDType::kI64 && tm->data) {
      multipliers_.resize(static_cast<size_t>(ngram_size_));
      std::memcpy(multipliers_.data(), tm->data, multipliers_.size() * sizeof(int64_t));
    } else {
      const uint64_t max_long = (1ULL << 63) - 1ULL;
      const uint64_t mult_max = max_long / static_cast<uint64_t>(std::max<int64_t>(cfg.vocab_size, 1));
      const uint64_t half_bound = std::max<uint64_t>(1, mult_max / 2);
      const uint64_t base_seed = static_cast<uint64_t>(q4.seed) + kPrime1 * static_cast<uint64_t>(ple_layer_index);
      multipliers_.resize(static_cast<size_t>(ngram_size_));
      for (int i = 0; i < ngram_size_; ++i) {
        const uint64_t v = base_seed + kSplitMixGamma * static_cast<uint64_t>(i + 1);
        multipliers_[static_cast<size_t>(i)] = static_cast<int64_t>(2ULL * (splitmix64(v) % half_bound) + 1ULL);
      }
    }

    if (const StTensor* tv = tl.find(emb_pre + "ngram_heads_vocab_sizes"); tv && tv->dtype == StDType::kI64 && tv->data) {
      head_vocab_sizes_.resize(static_cast<size_t>(ngram_heads_));
      std::memcpy(head_vocab_sizes_.data(), tv->data, head_vocab_sizes_.size() * sizeof(int64_t));
    } else {
      head_vocab_sizes_.resize(static_cast<size_t>(ngram_heads_));
      for (int h = 0; h < ngram_heads_; ++h) {
        const int64_t gh = static_cast<int64_t>(ple_layer_index) * ngram_heads_ + h;
        head_vocab_sizes_[static_cast<size_t>(h)] = find_nth_prime_after(q4.ngram_vocab_size_base - 1, gh + 1);
      }
    }

    if (const StTensor* to = tl.find(emb_pre + "ngram_heads_offsets"); to && to->dtype == StDType::kI64 && to->data) {
      head_offsets_.resize(static_cast<size_t>(ngram_heads_));
      std::memcpy(head_offsets_.data(), to->data, head_offsets_.size() * sizeof(int64_t));
    } else {
      head_offsets_.resize(static_cast<size_t>(ngram_heads_));
      int64_t off = 0;
      for (int h = 0; h < ngram_heads_; ++h) {
        head_offsets_[static_cast<size_t>(h)] = off;
        off += head_vocab_sizes_[static_cast<size_t>(h)];
      }
    }

    auto bind_shard = [&](const std::string& base) -> Result<NgramShardView> {
      const StTensor* w = tl.find(base + ".weight");
      if (!w || w->shape.size() != 2 || !w->data) return not_found("missing ngram shard '%s.weight'", base.c_str());
      NgramShardView sv;
      sv.data = w->data;
      sv.dtype = w->dtype;
      sv.rows = w->shape[0];
      sv.cols = w->shape[1];
      if (w->dtype == StDType::kI8 || w->dtype == StDType::kF8E4M3 || w->dtype == StDType::kU8) {
        const StTensor* sc = tl.find(base + ".weight_scale");
        if (!sc) sc = tl.find(base + ".weight_scale_inv");
        if (!sc || !sc->data) return invalid_argument("missing scale for quantized ngram shard '%s'", base.c_str());
        sv.scales = sc->data;
        sv.scale_dtype = sc->dtype;
        sv.scale_per_row = (!sc->shape.empty() && sc->shape[0] == sv.rows);
        sv.scale_blocks = (sv.scale_per_row && sc->shape.size() == 2 && sc->shape[1] > 1) ? static_cast<int>(sc->shape[1]) : 1;
      }
      return sv;
    };

    // Detect unsharded vs sharded n-gram embedding table.
    if (tl.find(emb_pre + "ngram_embedding.weight") != nullptr) {
      TS_ASSIGN_OR_RETURN(NgramShardView sv, bind_shard(emb_pre + "ngram_embedding"));
      shards_.push_back(sv);
      shard_rows_ = sv.rows;
    } else {
      const int parts = static_cast<int>(q4.split_ngram_parts > 0 ? q4.split_ngram_parts : 128);
      shards_.reserve(static_cast<size_t>(parts));
      for (int p = 0; p < parts; ++p) {
        TS_ASSIGN_OR_RETURN(NgramShardView sv, bind_shard(emb_pre + "ngram_embedding.shard_" + std::to_string(p)));
        if (p == 0) shard_rows_ = sv.rows;
        shards_.push_back(sv);
      }
    }
    total_rows_ = 0;
    table_dtype_ = shards_.empty() ? StDType::kBF16 : shards_[0].dtype;
    table_cols_ = shards_.empty() ? 0 : static_cast<int>(shards_[0].cols);
    scale_blocks_ = shards_.empty() ? 1 : std::max(1, shards_[0].scale_blocks);
    for (const auto& sv : shards_) total_rows_ += sv.rows;
    return Status::ok();
  }

  int64_t total_rows() const { return total_rows_; }
  int ngram_heads() const { return ngram_heads_; }
  int head_dim() const { return head_dim_; }
  int scale_blocks() const { return scale_blocks_; }
  int table_dtype_code() const {
    if (table_dtype_ == StDType::kI8) return 1;
    if (table_dtype_ == StDType::kF8E4M3) return 2;
    if (table_dtype_ == StDType::kU8) {
      if (table_cols_ == (head_dim_ * 3) / 4) return 4;  // packed symmetric INT6 (4 x 6-bit/3 bytes, bias +32)
      if (scale_blocks_ > 1) return 5;                   // block-wise NF4 (2 nibbles/byte, kNf4Lut)
      return 3;                                          // packed symmetric INT4 (2 nibbles/byte, bias +8)
    }
    return 0;  // BF16
  }
  size_t row_bytes() const {
    if (table_dtype_ == StDType::kBF16) return static_cast<size_t>(head_dim_) * 2;
    if (table_dtype_ == StDType::kU8)
      return table_cols_ > 0 ? static_cast<size_t>(table_cols_) : static_cast<size_t>(head_dim_) / 2;
    return static_cast<size_t>(head_dim_);
  }
  size_t table_bytes() const {
    const size_t data_b = static_cast<size_t>(total_rows_) * row_bytes();
    size_t scale_b = 0;
    if (table_dtype_ != StDType::kBF16 && !shards_.empty()) {
      const size_t sc_elem = (shards_[0].scale_dtype == StDType::kF32) ? 4u : 2u;
      scale_b = static_cast<size_t>(total_rows_) * static_cast<size_t>(scale_blocks_) * sc_elem;
    }
    return data_b + scale_b;
  }

  void advise_host(NgramOffload mode) {
    int advice = (mode == NgramOffload::kDisk) ? MADV_RANDOM : MADV_WILLNEED;
#if defined(__linux__) && defined(MADV_POPULATE_READ)
    // The weight upload has synchronized. Fault in RAM-backed shards when host MemAvailable has >= 8 GiB headroom.
    constexpr size_t kPlePopulateHeadroom = size_t{8} << 30;
    const size_t ple_bytes = table_bytes();
    const size_t mem_avail = (mode == NgramOffload::kRam) ? host_mem_available_bytes() : 0;
    if (mode == NgramOffload::kRam && mem_avail >= ple_bytes && (mem_avail - ple_bytes) >= kPlePopulateHeadroom) {
      advice = MADV_POPULATE_READ;
    }
#endif
    for (const auto& sv : shards_) {
      const size_t elem_b = (sv.dtype == StDType::kBF16) ? 2 : 1;
      madvise_range(sv.data, static_cast<size_t>(sv.rows) * static_cast<size_t>(sv.cols) * elem_b, advice);
      if (sv.scales) {
        const size_t sc_elem = (sv.scale_dtype == StDType::kF32) ? 4 : 2;
        const size_t sc_cnt = sv.scale_per_row ? static_cast<size_t>(sv.rows) * static_cast<size_t>(sv.scale_blocks) : 1;
        madvise_range(sv.scales, sc_cnt * sc_elem, advice);
      }
    }
  }

  Status upload_to_gpu(backend::Device& dev, backend::Stream& s) {
    const size_t rb = row_bytes();
    const size_t data_bytes = static_cast<size_t>(total_rows_) * rb;
    TS_ASSIGN_OR_RETURN(gpu_table_, dev.alloc(std::max<size_t>(data_bytes, 256)));
    const size_t nblk = static_cast<size_t>(std::max(1, scale_blocks_));
    if (table_dtype_ != StDType::kBF16) {
      const size_t scale_bytes = static_cast<size_t>(total_rows_) * nblk * sizeof(float);
      TS_ASSIGN_OR_RETURN(gpu_scales_, dev.alloc(std::max<size_t>(scale_bytes, 256)));
    }
    constexpr size_t kPinChunk = size_t{64} << 20;
    TS_ASSIGN_OR_RETURN(backend::Buffer pin, dev.alloc(kPinChunk, backend::MemoryKind::kHostPinned));
    auto upload_pinned = [&](backend::Buffer& dst, size_t dst_off, const uint8_t* src, size_t nbytes) -> Status {
      for (size_t off = 0; off < nbytes; off += kPinChunk) {
        const size_t chunk = std::min(kPinChunk, nbytes - off);
        std::memcpy(pin.data(), src + off, chunk);
        TS_RETURN_IF_ERROR(dev.copy_to_device_async(dst, dst_off + off, pin.data(), chunk, s));
        TS_RETURN_IF_ERROR(s.synchronize());
      }
      return Status::ok();
    };

    size_t row_off = 0;
    std::vector<float> scale_f32;
    for (const auto& sv : shards_) {
      const size_t nb = static_cast<size_t>(sv.rows) * rb;
      TS_RETURN_IF_ERROR(upload_pinned(gpu_table_, row_off * rb, sv.data, nb));
      if (table_dtype_ != StDType::kBF16) {
        const size_t sv_nblk = static_cast<size_t>(std::max(1, sv.scale_blocks));
        scale_f32.resize(static_cast<size_t>(sv.rows) * nblk);
        for (int64_t r = 0; r < sv.rows; ++r) {
          for (size_t b = 0; b < nblk; ++b) {
            const size_t idx = sv.scale_per_row ? (static_cast<size_t>(r) * sv_nblk + (b < sv_nblk ? b : 0)) : 0;
            float val = 1.0f;
            if (sv.scale_dtype == StDType::kF32) {
              std::memcpy(&val, sv.scales + idx * 4u, 4);
            } else {
              uint16_t raw = 0;
              std::memcpy(&raw, sv.scales + idx * 2u, 2);
              val = bf16_to_f32(raw);
            }
            scale_f32[static_cast<size_t>(r) * nblk + b] = val;
          }
        }
        TS_RETURN_IF_ERROR(upload_pinned(gpu_scales_, row_off * nblk * sizeof(float),
                                         reinterpret_cast<const uint8_t*>(scale_f32.data()),
                                         scale_f32.size() * sizeof(float)));
      }
      row_off += static_cast<size_t>(sv.rows);
    }
    TS_RETURN_IF_ERROR(s.synchronize());
    gpu_resident_ = true;
    // Release host mmap once resident on GPU.
    shards_.clear();
    source_.reset();
    return Status::ok();
  }

  bool is_gpu_resident() const { return gpu_resident_; }
  const void* gpu_table_data() const { return gpu_table_.data(); }
  const float* gpu_scales_data() const { return gpu_scales_.valid() ? gpu_scales_.as<float>() : nullptr; }
  int ngram_size() const { return ngram_size_; }
  int context_len() const { return context_len_; }
  int heads_per_ngram() const { return heads_per_ngram_; }
  int64_t eos_token_id() const { return eos_token_id_; }
  const std::vector<int64_t>& multipliers() const { return multipliers_; }
  const std::vector<int64_t>& head_vocab_sizes() const { return head_vocab_sizes_; }
  const std::vector<int64_t>& head_offsets() const { return head_offsets_; }
  const std::vector<int64_t>& seq_ctx(int seq) const { return prev_ctx_[static_cast<size_t>(seq)]; }

  void allocate_seqs(int max_seqs) {
    prev_ctx_.assign(static_cast<size_t>(max_seqs), std::vector<int64_t>(static_cast<size_t>(context_len_), eos_token_id_));
  }

  void sync_seq_history(int seq, const std::vector<int32_t>& fed) {
    if (seq < 0 || seq >= static_cast<int>(prev_ctx_.size())) return;
    auto& ctx = prev_ctx_[static_cast<size_t>(seq)];
    const size_t n = fed.size();
    for (int i = 0; i < context_len_; ++i) {
      const int idx = static_cast<int>(n) - context_len_ + i;
      ctx[static_cast<size_t>(i)] = (idx >= 0) ? static_cast<int64_t>(fed[static_cast<size_t>(idx)]) : eos_token_id_;
    }
  }

  void compute_row_ids(int rows, const int32_t* row_seq, const int32_t* row_npast, const int32_t* row_ntok,
                       const int32_t* row_tok0, const int32_t* input_ids, int total_tokens, int64_t* out_row_ids) {
    std::fill_n(out_row_ids, static_cast<size_t>(total_tokens) * static_cast<size_t>(ngram_heads_), int64_t{-1});

    for (int r = 0; r < rows; ++r) {
      const int seq = row_seq[r];
      const int ntok = row_ntok[r];
      if (seq < 0 || seq >= static_cast<int>(prev_ctx_.size()) || ntok <= 0) continue;
      const int tok0 = row_tok0[r];
      auto& ctx = prev_ctx_[static_cast<size_t>(seq)];
      if (row_npast[r] == 0) std::fill(ctx.begin(), ctx.end(), eos_token_id_);

      history_buf_.resize(static_cast<size_t>(context_len_ + ntok));
      for (int i = 0; i < context_len_; ++i) history_buf_[static_cast<size_t>(i)] = ctx[static_cast<size_t>(i)];
      for (int t = 0; t < ntok; ++t) history_buf_[static_cast<size_t>(context_len_ + t)] = input_ids[tok0 + t];

      // Update cached context with last context_len_ tokens of history.
      for (int i = 0; i < context_len_; ++i) {
        ctx[static_cast<size_t>(i)] = history_buf_[static_cast<size_t>(ntok + i)];
      }

      // Compute EOS-masked segment_start for each position in history (matching _shift_right_ignore_eos).
      const int H = static_cast<int>(history_buf_.size());
      seg_start_buf_.resize(static_cast<size_t>(H));
      int last_eos = -1;
      for (int pos = 0; pos < H; ++pos) {
        seg_start_buf_[static_cast<size_t>(pos)] = last_eos + 1;
        if (history_buf_[static_cast<size_t>(pos)] == eos_token_id_) last_eos = pos;
      }

      for (int t = 0; t < ntok; ++t) {
        const int pos = context_len_ + t;
        const int pos_in_seg = pos - seg_start_buf_[static_cast<size_t>(pos)];
        int64_t shifted[8];
        for (int sh = 0; sh < ngram_size_; ++sh) {
          if (sh == 0) shifted[sh] = history_buf_[static_cast<size_t>(pos)];
          else if (pos_in_seg >= sh && pos - sh >= 0) shifted[sh] = history_buf_[static_cast<size_t>(pos - sh)];
          else shifted[sh] = eos_token_id_;
        }

        int64_t* dst_ids = out_row_ids + static_cast<size_t>(tok0 + t) * static_cast<size_t>(ngram_heads_);
        for (int ngram = 2; ngram <= ngram_size_; ++ngram) {
          const int start_h = (ngram - 2) * heads_per_ngram_;
          uint64_t mixed = static_cast<uint64_t>(shifted[0] * multipliers_[0]);
          for (int p = 1; p < ngram; ++p) {
            mixed ^= static_cast<uint64_t>(shifted[p] * multipliers_[static_cast<size_t>(p)]);
          }
          for (int k = 0; k < heads_per_ngram_; ++k) {
            const int h = start_h + k;
            const int64_t vsize = head_vocab_sizes_[static_cast<size_t>(h)];
            dst_ids[h] = static_cast<int64_t>(mixed % static_cast<uint64_t>(vsize)) + head_offsets_[static_cast<size_t>(h)];
          }
        }
      }
    }
  }

  void lookup_step(int rows, const int32_t* row_seq, const int32_t* row_npast, const int32_t* row_ntok,
                   const int32_t* row_tok0, const int32_t* input_ids, int total_tokens, uint16_t* out_bf16) {
    row_id_buf_.resize(static_cast<size_t>(total_tokens) * static_cast<size_t>(ngram_heads_));
    compute_row_ids(rows, row_seq, row_npast, row_ntok, row_tok0, input_ids, total_tokens, row_id_buf_.data());
    const size_t n = row_id_buf_.size();
    const size_t rb = row_bytes();
    if (n <= 256) {
      for (size_t i = 0; i < n; ++i) {
        const int64_t idx = row_id_buf_[i];
        if (idx < 0) continue;
        const size_t shard_idx = static_cast<size_t>(idx / shard_rows_);
        const int64_t local_row = idx % shard_rows_;
        if (shard_idx < shards_.size()) {
          const NgramShardView& sv = shards_[shard_idx];
          if (local_row >= 0 && local_row < sv.rows) {
            const uint8_t* p = sv.data + static_cast<size_t>(local_row) * rb;
            __builtin_prefetch(p, 0, 0);
            if (rb > 64) __builtin_prefetch(p + 64, 0, 0);
            if (sv.scales && sv.scale_per_row) {
              const size_t sc_elem = (sv.scale_dtype == StDType::kF32) ? 4 : 2;
              __builtin_prefetch(sv.scales + static_cast<size_t>(local_row) * sc_elem, 0, 0);
            }
          }
        }
      }
    }
    for (size_t i = 0; i < n; ++i) {
      const int64_t idx = row_id_buf_[i];
      uint16_t* dst = out_bf16 + i * static_cast<size_t>(head_dim_);
      if (idx < 0) std::memset(dst, 0, static_cast<size_t>(head_dim_) * sizeof(uint16_t));
      else lookup_row(idx, dst);
    }
  }

  int embed_dim() const { return ngram_heads_ * head_dim_; }

 private:
  void lookup_row(int64_t global_row, uint16_t* dst) const {
    const size_t shard_idx = static_cast<size_t>(global_row / shard_rows_);
    const int64_t local_row = global_row % shard_rows_;
    if (shard_idx >= shards_.size()) {
      std::memset(dst, 0, static_cast<size_t>(head_dim_) * sizeof(uint16_t));
      return;
    }
    const NgramShardView& sv = shards_[shard_idx];
    if (local_row < 0 || local_row >= sv.rows) {
      std::memset(dst, 0, static_cast<size_t>(head_dim_) * sizeof(uint16_t));
      return;
    }
    if (sv.dtype == StDType::kBF16) {
      std::memcpy(dst, sv.data + static_cast<size_t>(local_row) * static_cast<size_t>(head_dim_) * 2,
                  static_cast<size_t>(head_dim_) * 2);
      return;
    }
    auto read_scale = [&](int64_t r) -> float {
      const size_t idx = sv.scale_per_row ? static_cast<size_t>(r) : 0;
      if (sv.scale_dtype == StDType::kF32) {
        float f = 1.0f;
        std::memcpy(&f, sv.scales + idx * 4, 4);
        return f;
      }
      uint16_t b = 0;
      std::memcpy(&b, sv.scales + idx * 2, 2);
      return bf16_to_f32(b);
    };
    const float sc = read_scale(local_row);
    const uint8_t* src = sv.data + static_cast<size_t>(local_row) * static_cast<size_t>(head_dim_);
    if (sv.dtype == StDType::kI8) {
      const int8_t* q = reinterpret_cast<const int8_t*>(src);
      for (int i = 0; i < head_dim_; ++i) dst[i] = f32_to_bf16(static_cast<float>(q[i]) * sc);
    } else if (sv.dtype == StDType::kF8E4M3) {
      for (int i = 0; i < head_dim_; ++i) dst[i] = f32_to_bf16(e4m3_to_f32(src[i]) * sc);
    } else if (sv.dtype == StDType::kU8 && sv.cols == (head_dim_ * 3) / 4) {
      // Packed symmetric INT6 (4 x 6-bit values per 3 bytes, bias +32, block-wise scale)
      const uint8_t* qsrc = sv.data + static_cast<size_t>(local_row) * static_cast<size_t>(sv.cols);
      const int nblk = std::max(1, sv.scale_blocks);
      const int blk_elems = head_dim_ / nblk;
      const size_t sc_base = static_cast<size_t>(local_row) * static_cast<size_t>(nblk);
      for (int b = 0; b < nblk; ++b) {
        float bsc = sc;
        if (nblk > 1) {
          if (sv.scale_dtype == StDType::kF32) {
            std::memcpy(&bsc, sv.scales + (sc_base + static_cast<size_t>(b)) * 4u, 4);
          } else {
            uint16_t raw = 0;
            std::memcpy(&raw, sv.scales + (sc_base + static_cast<size_t>(b)) * 2u, 2);
            bsc = bf16_to_f32(raw);
          }
        }
        const int i0 = b * blk_elems;
        for (int j = 0; j < blk_elems; j += 4) {
          const int idx = i0 + j;
          const uint8_t* p3 = qsrc + (idx >> 2) * 3;
          const uint32_t u = uint32_t(p3[0]) | (uint32_t(p3[1]) << 8) | (uint32_t(p3[2]) << 16);
          dst[idx + 0] = f32_to_bf16(static_cast<float>(static_cast<int>(u & 0x3fu) - 32) * bsc);
          dst[idx + 1] = f32_to_bf16(static_cast<float>(static_cast<int>((u >> 6) & 0x3fu) - 32) * bsc);
          dst[idx + 2] = f32_to_bf16(static_cast<float>(static_cast<int>((u >> 12) & 0x3fu) - 32) * bsc);
          dst[idx + 3] = f32_to_bf16(static_cast<float>(static_cast<int>((u >> 18) & 0x3fu) - 32) * bsc);
        }
      }
    } else if (sv.dtype == StDType::kU8) {
      const uint8_t* qsrc = sv.data + static_cast<size_t>(local_row) * static_cast<size_t>(head_dim_ / 2);
      if (sv.scale_blocks > 1) {
        static constexpr float kNf4Lut[16] = {
            -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
            -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
            0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
            0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f};
        const int blk_elems = head_dim_ / sv.scale_blocks;
        const size_t sc_base = static_cast<size_t>(local_row) * static_cast<size_t>(sv.scale_blocks);
        for (int b = 0; b < sv.scale_blocks; ++b) {
          float bsc = 1.0f;
          if (sv.scale_dtype == StDType::kF32) {
            std::memcpy(&bsc, sv.scales + (sc_base + static_cast<size_t>(b)) * 4u, 4);
          } else {
            uint16_t raw = 0;
            std::memcpy(&raw, sv.scales + (sc_base + static_cast<size_t>(b)) * 2u, 2);
            bsc = bf16_to_f32(raw);
          }
          const int i0 = b * blk_elems;
          for (int j = 0; j < blk_elems; j += 2) {
            const int idx = i0 + j;
            const uint8_t byte = qsrc[idx >> 1];
            dst[idx] = f32_to_bf16(kNf4Lut[byte & 0xf] * bsc);
            dst[idx + 1] = f32_to_bf16(kNf4Lut[(byte >> 4) & 0xf] * bsc);
          }
        }
      } else {
        for (int i = 0; i < head_dim_; i += 2) {
          const uint8_t b = qsrc[i >> 1];
          dst[i] = f32_to_bf16(static_cast<float>(static_cast<int>(b & 0xf) - 8) * sc);
          dst[i + 1] = f32_to_bf16(static_cast<float>(static_cast<int>((b >> 4) & 0xf) - 8) * sc);
        }
      }
    } else {
      std::memset(dst, 0, static_cast<size_t>(head_dim_) * sizeof(uint16_t));
    }
  }

  std::unique_ptr<weights::ModelSource> source_;
  std::vector<NgramShardView> shards_;
  int64_t shard_rows_ = 1;
  int64_t total_rows_ = 0;
  StDType table_dtype_ = StDType::kBF16;
  int table_cols_ = 0;
  int scale_blocks_ = 1;
  bool gpu_resident_ = false;
  backend::Buffer gpu_table_, gpu_scales_;
  std::vector<int64_t> row_id_buf_;
  std::vector<int64_t> history_buf_;
  std::vector<int> seg_start_buf_;
  int ngram_size_ = 3, context_len_ = 2, heads_per_ngram_ = 8, ngram_heads_ = 16, head_dim_ = 128;
  int64_t eos_token_id_ = 248044;
  std::vector<int64_t> multipliers_, head_vocab_sizes_, head_offsets_;
  std::vector<std::vector<int64_t>> prev_ctx_;
};

// ---- Qwen4 Model Structs ----

struct HcWeights {
  const uint16_t* hc_norm = nullptr;  // [hc_count * width] BF16
  blocks::MatrixDesc down;            // [hc_lowrank, hc_count * width]
  blocks::MatrixDesc up;              // [hc_count * width, hc_lowrank]
  blocks::MatrixDesc inject;          // [hc_count, hc_count * width] (optional for final mixer)
  blocks::MatrixDesc down_inject;     // optional stacked [hc_lowrank + hc_count, hc_count * width]
};

struct PleWeights {
  bool present = false;
  blocks::MatrixDesc key_proj;        // [hc_count * width, ple_embed_dim]
  blocks::MatrixDesc value_proj;      // [width, ple_embed_dim]
  const uint16_t* norm_key = nullptr;   // [hc_count * width] BF16
  const uint16_t* norm_query = nullptr; // [hc_count * width] BF16
  const uint16_t* norm_conv = nullptr;  // [hc_count * width] BF16
  const uint16_t* conv1d = nullptr;     // [hc_count * width, kernel_size] BF16
  size_t state_offset = 0;              // in fixed_data per sequence
};

struct Qwen4Layer {
  bool is_linear = false;
  int sub_index = 0;

  PleWeights ple;
  HcWeights attn_hc;
  HcWeights mlp_hc;

  // GDN (linear_attention)
  blocks::MatrixDesc in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj;
  blocks::MatrixDesc in_proj_qkvz, in_proj_ab;  // optional stacked projections
  const uint16_t* conv_weight = nullptr;
  const uint16_t* a_log_bf16 = nullptr;
  const float* a_log_f32 = nullptr;
  const uint16_t* dt_bias_bf16 = nullptr;
  const float* dt_bias_f32 = nullptr;
  const uint16_t* gdn_norm_bf16 = nullptr;
  const float* gdn_norm_f32 = nullptr;

  // Full Attention
  blocks::MatrixDesc q, k, v, o;
  blocks::MatrixDesc qkv;  // optional stacked [q; k; v]
  const uint16_t* q_norm = nullptr;
  const uint16_t* k_norm = nullptr;

  // Optional QSA (Block-4 Sparse Attention) Indexer
  bool has_indexer = false;
  int indexer_layer_idx = -1;
  blocks::MatrixDesc indexer_qk;             // [(indexer_n_heads + indexer_kv_heads) * indexer_head_dim, width]
  const uint16_t* indexer_q_norm = nullptr;  // [indexer_head_dim] BF16
  const uint16_t* indexer_k_norm = nullptr;  // [indexer_head_dim] BF16

  // Sparse MoE + Shared Expert
  blocks::MatrixDesc router;          // [num_experts, width]
  blocks::MoeExpertsDesc gate_up;   // [num_experts, 2*moe_ffn, width]
  blocks::MoeExpertsDesc down;      // [num_experts, width, moe_ffn]
  blocks::MatrixDesc shared_gate;     // [shared_ffn, width]
  blocks::MatrixDesc shared_up;       // [shared_ffn, width]
  blocks::MatrixDesc shared_down;     // [width, shared_ffn]
  blocks::MatrixDesc shared_exp_gate; // [1, width]
  blocks::MatrixDesc router_sgate;    // optional stacked [router; shared_exp_gate]
};

struct MtpWeights {
  bool present = false;
  const uint16_t* pre_fc_norm_embed = nullptr;   // [width] BF16
  const uint16_t* pre_fc_norm_hidden = nullptr;  // [hc_count * width] BF16
  blocks::MatrixDesc fc_embedding;               // [width, width]
  blocks::MatrixDesc fc_hidden;                  // [width, width]
  Qwen4Layer layer;                              // 1 full-attention + Sparse MoE layer
  HcWeights final_mixer;                         // mtp.hyper_connection_mixer
};

#if defined(TWOSTROKE_HAVE_HIP)
struct PackedHead7 {
  backend::Buffer tiles, packets, overflow;
};

// One 512-byte FP8 tile per wave. Keep seven bits per code in naturally aligned
// planes. Restore bit 6 from a mask, predicting it set unless a correction says otherwise.
struct alignas(16) HeadTile7 {
  uint32_t first[32][2];
  uint32_t third[32];
  uint16_t last[32];
};
struct alignas(16) HeadPacket7 {
  uint32_t active, multi, lo, hi;
};
static_assert(sizeof(HeadTile7) == 448 && sizeof(HeadPacket7) == 16);

// Store the seven-bit body and return the bit-6 corrections for this lane.
uint32_t pack_lane7(const uint8_t* src, HeadTile7& tile, unsigned lane) {
  constexpr uint32_t bit6 = 0x40404040u;
  auto squeeze = [](uint32_t x) { return (x & 0x0f0fu) | ((x >> 12) & 0xf0f0u); };
  uint32_t w[4];
  std::memcpy(w, src + 16 * lane, sizeof(w));
  const uint32_t a = w[0], b = w[1], c = w[2], d = w[3];
  tile.first[lane][0] = (a & ~bit6) | ((d << 6) & bit6);
  tile.first[lane][1] = (b & ~bit6) | ((d << 5) & bit6);
  tile.third[lane] = (c & ~bit6) | ((d << 4) & bit6);
  tile.last[lane] = uint16_t(squeeze(((d >> 3) & 0x07070707u) | ((d >> 4) & 0x08080808u)));
  const uint32_t m = squeeze(((a & bit6) >> 6) | ((b & bit6) >> 5) |
                             ((c & bit6) >> 4) | ((d & bit6) >> 3)) ^ 0xffffu;
  return m;
}

HeadPacket7 pack_tile7(const uint8_t* src, HeadTile7& tile, std::vector<uint16_t>& overflow) {
  uint32_t active = 0, multi = 0, shift = 0;
  uint64_t payload = 0;
  uint16_t masks[32];
  for (unsigned lane = 0; lane < 32; ++lane) {
    const uint32_t m = pack_lane7(src, tile, lane);
    masks[lane] = uint16_t(m);
    if (!m) continue;
    active |= 1u << lane;
    const bool many = (m & (m - 1)) != 0;
    if (many) multi |= 1u << lane;
    const unsigned len = many ? 16 : 4;
    if (shift + len <= 64) payload |= uint64_t(many ? m : uint32_t(__builtin_ctz(m))) << shift;
    shift += len;
  }
  if (shift <= 64) return {active, multi, uint32_t(payload), uint32_t(payload >> 32)};
  const uint32_t index = uint32_t(overflow.size() / 32);
  overflow.insert(overflow.end(), masks, masks + 32);
  return {0, ~0u, index, 0};
}

Status pack_head7(backend::Device& dev, backend::Stream& stream, const StTensor& w, PackedHead7& dst) {
  constexpr size_t rows = 248080, width = 2048, count = rows * width / 512;
  if ((dev.info().arch != "gfx1151" && dev.info().arch != "gfx1201") || !w.data || w.dtype != StDType::kF8E4M3 ||
      w.shape.size() != 2 ||
      w.shape[0] < static_cast<int64_t>(rows) || w.shape[1] != width ||
      w.nbytes % width != 0 || w.nbytes / width != static_cast<uint64_t>(w.shape[0]))
    return invalid_argument("qwen4: invalid packed FP8 head input");

  PackedHead7 packed;
  TS_ASSIGN_OR_RETURN(packed.tiles, dev.alloc(count * sizeof(HeadTile7)));
  TS_ASSIGN_OR_RETURN(packed.packets, dev.alloc(count * sizeof(HeadPacket7)));
  constexpr size_t chunk = 32768;
  constexpr size_t pin_bytes = chunk * (sizeof(HeadTile7) + sizeof(HeadPacket7));
  TS_ASSIGN_OR_RETURN(backend::Buffer pin, dev.alloc(pin_bytes, backend::MemoryKind::kHostPinned));
  auto upload = [&](backend::Buffer& buf, size_t offset, const void* src, size_t size) -> Status {
    TS_RETURN_IF_ERROR(dev.copy_to_device_async(buf, offset, src, size, stream));
    return stream.synchronize();
  };
  auto* tiles = pin.as<uint8_t>();
  auto* packets = tiles + chunk * sizeof(HeadTile7);
  std::vector<uint16_t> overflow;
  overflow.reserve(2 * count);
  for (size_t base = 0; base < count; base += chunk) {
    const size_t n = std::min(chunk, count - base);
    for (size_t i = 0; i < n; ++i) {
      HeadTile7 tile;
      const auto packet = pack_tile7(w.data + (base + i) * 512, tile, overflow);
      std::memcpy(tiles + i * sizeof(tile), &tile, sizeof(tile));
      std::memcpy(packets + i * sizeof(packet), &packet, sizeof(packet));
    }
    TS_RETURN_IF_ERROR(upload(packed.tiles, base * sizeof(HeadTile7), tiles, n * sizeof(HeadTile7)));
    TS_RETURN_IF_ERROR(upload(packed.packets, base * sizeof(HeadPacket7), packets, n * sizeof(HeadPacket7)));
  }
  // Keep a valid pointer even if every tile fit inline.
  if (overflow.empty()) overflow.resize(32);
  const size_t bytes = overflow.size() * sizeof(uint16_t);
  TS_ASSIGN_OR_RETURN(packed.overflow, dev.alloc(bytes));
  for (size_t off = 0; off < bytes; off += pin_bytes) {
    const size_t n = std::min(pin_bytes, bytes - off);
    std::memcpy(tiles, reinterpret_cast<const uint8_t*>(overflow.data()) + off, n);
    TS_RETURN_IF_ERROR(upload(packed.overflow, off, tiles, n));
  }
  dst = std::move(packed);
  return Status::ok();
}
#endif

struct Qwen4ModelData {
#if defined(TWOSTROKE_HAVE_HIP)
  PackedHead7 packed_head;
#endif
  int width = 0, hc_count = 4, hc_lowrank = 256;
  int num_experts = 256, top_k = 8, moe_ffn = 512, shared_ffn = 512;
  bool norm_topk_prob = true;
  int ple_embed_dim = 2048, ple_conv_kernel = 4, ple_conv_dilation = 3;
  int indexer_n_heads = 4, indexer_kv_heads = 1, indexer_head_dim = 128;
  int indexer_budget = 2048, indexer_compress_ratio = 4, num_qsa_layers = 0;
  int embed_rows = 0, sample_rows = 0, head_rows = 0;
  double rms_eps = 1e-6;
  lm::AttentionSpec attention;
  blocks::GdnShape gdn;
  blocks::StateLayout state;

  const uint16_t* embedding = nullptr;
  bool embedding_q8_0 = false;
  HcWeights final_mixer;
  blocks::MatrixDesc head;
  std::vector<Qwen4Layer> layers;
  MtpWeights mtp;
  std::unique_ptr<Qwen4NgramTable> ngram_table;
  int ple_layer_idx = -1;
};

// ---- Device Image Builder (Uploads Only GPU Weights, Leaves N-gram Shards Host-Resident) ----

struct UploadEntry {
  const StTensor* src = nullptr;
  size_t offset = 0;
  size_t nbytes = 0;
  bool pack_nvfp4_codes = false;
  bool pack_nvfp4_scales = false;
  bool split_q8_0_codes = false;
  bool split_q8_0_scales = false;
  bool deinterleave_q = false;
  bool convert_f32_to_bf16 = false;
  bool expand_bf16_scales = false;
  int heads = 0, head_dim = 0;
};

class Qwen4ImageBuilder {
 public:
  explicit Qwen4ImageBuilder(const TensorList& tl) : tl_(tl) {}

  size_t add_raw(const StTensor* t, bool convert_f32_to_bf16 = false) {
    UploadEntry e;
    e.src = t;
    e.convert_f32_to_bf16 = convert_f32_to_bf16 && (t->dtype == StDType::kF32);
    e.nbytes = e.convert_f32_to_bf16 ? (t->nbytes / 2) : t->nbytes;
    e.offset = up256(total_bytes_);
    total_bytes_ = e.offset + e.nbytes;
    entries_.push_back(e);
    return e.offset;
  }

  Result<blocks::MatrixDesc> add_linear(const std::string& base, int n, int k, bool deinterleave_q = false,
                                        int heads = 0, int head_dim = 0) {
    const StTensor* w = tl_.find(base + ".weight");
    const StTensor* packed = tl_.find(base + ".weight_packed");
    if (packed) w = packed;
    if (!w || !w->data) return not_found("qwen4: missing weight '%s.weight'", base.c_str());

    blocks::MatrixDesc d;
    d.n = n;
    d.k = k;

    if (w->dtype == StDType::kU8 && w->shape.size() == 3 && w->shape[2] == 34) {
      if (w->shape[0] != n || w->shape[1] * 32 != k)
        return invalid_argument("qwen4: Q8_0 '%s' shape mismatch", base.c_str());
      d.format = blocks::MatrixFormat::kQ8_0;

      UploadEntry ec;
      ec.src = w;
      ec.nbytes = static_cast<size_t>(n) * static_cast<size_t>(k);
      ec.offset = up256(total_bytes_);
      ec.split_q8_0_codes = true;
      ec.deinterleave_q = deinterleave_q;
      ec.heads = heads;
      ec.head_dim = head_dim;
      total_bytes_ = ec.offset + ec.nbytes;
      entries_.push_back(ec);

      UploadEntry es;
      es.src = w;
      es.nbytes = static_cast<size_t>(n) * static_cast<size_t>(k / 32) * 2;
      es.offset = up256(total_bytes_);
      es.split_q8_0_scales = true;
      es.deinterleave_q = deinterleave_q;
      es.heads = heads;
      es.head_dim = head_dim;
      total_bytes_ = es.offset + es.nbytes;
      entries_.push_back(es);

      d.data = reinterpret_cast<const void*>(ec.offset);
      d.scales = reinterpret_cast<const void*>(es.offset);
      return d;
    }

    if (w->dtype == StDType::kU8) {
      const StTensor* sc = tl_.find(base + ".weight_scale");
      const StTensor* gs = packed ? tl_.find(base + ".weight_global_scale") : tl_.find(base + ".weight_scale_2");
      if (!sc || !gs) return invalid_argument("qwen4: NVFP4 '%s' missing scale tensors", base.c_str());
      TS_RETURN_IF_ERROR(blocks::nvfp4::check_shape(n, k, base.c_str()));
      d.format = blocks::MatrixFormat::kNVFP4;

      UploadEntry ec;
      ec.src = w; ec.nbytes = w->nbytes; ec.offset = up256(total_bytes_);
      ec.pack_nvfp4_codes = true; ec.deinterleave_q = deinterleave_q; ec.heads = heads; ec.head_dim = head_dim;
      total_bytes_ = ec.offset + ec.nbytes;
      entries_.push_back(ec);

      UploadEntry es;
      es.src = sc; es.nbytes = sc->nbytes; es.offset = up256(total_bytes_);
      es.pack_nvfp4_scales = true; es.deinterleave_q = deinterleave_q; es.heads = heads; es.head_dim = head_dim;
      total_bytes_ = es.offset + es.nbytes;
      entries_.push_back(es);

      d.data = reinterpret_cast<const void*>(ec.offset);
      d.scales = reinterpret_cast<const void*>(es.offset);
      float gsf = read_scalar_f32(gs);
      if (packed) gsf = 1.0f / gsf;
      d.num_segments = 1;
      d.segments[0] = {0, n, 1, gsf};
      return d;
    }

    if (w->dtype == StDType::kF8E4M3) {
      const StTensor* sc = tl_.find(base + ".weight_scale");
      if (!sc) sc = tl_.find(base + ".weight_scale_inv");
      if (!sc) return invalid_argument("qwen4: FP8 '%s' missing weight_scale", base.c_str());
      // Support scalar or per-row FP8 natively; for block-128 2D linears, dequantize to BF16 on load for exactness.
      const auto scale = qwen4_fp8_scale(*sc, n, k);
      if (scale == Qwen4Fp8Scale::kInvalid) return invalid_argument("qwen4: invalid FP8 scales for '%s'", base.c_str());
      if (scale != Qwen4Fp8Scale::kBlock128) {
        d.format = blocks::MatrixFormat::kFP8;
        UploadEntry ew;
        ew.src = w; ew.nbytes = w->nbytes; ew.offset = up256(total_bytes_);
        ew.deinterleave_q = deinterleave_q; ew.heads = heads; ew.head_dim = head_dim;
        total_bytes_ = ew.offset + ew.nbytes;
        entries_.push_back(ew);
        d.data = reinterpret_cast<const void*>(ew.offset);
        if (scale == Qwen4Fp8Scale::kRow) {
          UploadEntry es;
          es.src = sc; es.nbytes = static_cast<size_t>(n) * sizeof(float); es.offset = up256(total_bytes_);
          es.expand_bf16_scales = sc->dtype == StDType::kBF16;
          es.deinterleave_q = deinterleave_q; es.heads = heads; es.head_dim = head_dim;
          total_bytes_ = es.offset + es.nbytes;
          entries_.push_back(es);
          d.scales = reinterpret_cast<const void*>(es.offset);
          d.num_segments = 0;
        } else {
          d.num_segments = 1;
          d.segments[0] = {0, n, 1, read_scalar_f32(sc)};
        }
        return d;
      }
      // Block-128 2D FP8 -> dequantize to BF16 during upload (small non-expert projections).
      d.format = blocks::MatrixFormat::kBF16;
      size_t off = up256(total_bytes_);
      size_t nb = static_cast<size_t>(n) * static_cast<size_t>(k) * 2;
      total_bytes_ = off + nb;
      fp8_dequant_entries_.push_back({w, sc, off, n, k, deinterleave_q, heads, head_dim});
      d.data = reinterpret_cast<const void*>(off);
      return d;
    }

    if (w->dtype == StDType::kBF16 || w->dtype == StDType::kF32) {
      d.format = blocks::MatrixFormat::kBF16;
      UploadEntry ew;
      ew.src = w;
      ew.convert_f32_to_bf16 = (w->dtype == StDType::kF32);
      ew.nbytes = ew.convert_f32_to_bf16 ? (w->nbytes / 2) : w->nbytes;
      ew.offset = up256(total_bytes_);
      ew.deinterleave_q = deinterleave_q; ew.heads = heads; ew.head_dim = head_dim;
      total_bytes_ = ew.offset + ew.nbytes;
      entries_.push_back(ew);
      d.data = reinterpret_cast<const void*>(ew.offset);
      return d;
    }
    return unimplemented("qwen4: unsupported dtype for '%s'", base.c_str());
  }

  struct LinearSpec {
    std::string base;
    int n = 0;
    bool deinterleave_q = false;
    int heads = 0;
    int head_dim = 0;
  };

  // Lays out a group of same-input-width linears contiguously so they can run as a single stacked MatrixDesc
  // (zero extra VRAM). Falls back to independent add_linear() calls when formats differ or sub-offsets are unaligned.
  Status add_stacked_linears(const std::vector<LinearSpec>& specs, int k, std::vector<blocks::MatrixDesc*> indiv,
                             blocks::MatrixDesc* stacked) {
    *stacked = {};
    const size_t cnt = specs.size();
    if (cnt < 2 || cnt != indiv.size()) return invalid_argument("qwen4: bad stacked linear count");

    enum class Kind { kBF16, kNVFP4, kFP8Row, kFP8Seg, kQ8_0, kOther };
    struct Resolved {
      const StTensor* w = nullptr;
      const StTensor* sc = nullptr;
      const StTensor* gs = nullptr;
      bool packed = false;
      bool fp8_block = false;
      Kind kind = Kind::kOther;
      size_t code_bytes = 0;
      size_t scale_bytes = 0;
    };

    std::vector<Resolved> res(cnt);
    bool can_stack = (cnt <= static_cast<size_t>(blocks::kMaxScaleSegments));
    for (size_t i = 0; i < cnt; ++i) {
      const auto& sp = specs[i];
      const StTensor* w = tl_.find(sp.base + ".weight");
      const StTensor* packed = tl_.find(sp.base + ".weight_packed");
      if (packed) w = packed;
      if (!w || !w->data) return not_found("qwen4: missing weight '%s.weight'", sp.base.c_str());
      res[i].w = w;
      res[i].packed = (packed != nullptr);
      if (w->dtype == StDType::kU8 && w->shape.size() == 3 && w->shape[2] == 34) {
        if (w->shape[0] != sp.n || w->shape[1] * 32 != k)
          return invalid_argument("qwen4: Q8_0 '%s' shape mismatch", sp.base.c_str());
        res[i].kind = Kind::kQ8_0;
        res[i].code_bytes = static_cast<size_t>(sp.n) * static_cast<size_t>(k);
        res[i].scale_bytes = static_cast<size_t>(sp.n) * static_cast<size_t>(k / 32) * 2;
      } else if (w->dtype == StDType::kU8) {
        res[i].sc = tl_.find(sp.base + ".weight_scale");
        res[i].gs = packed ? tl_.find(sp.base + ".weight_global_scale") : tl_.find(sp.base + ".weight_scale_2");
        if (!res[i].sc || !res[i].gs)
          return invalid_argument("qwen4: NVFP4 '%s' missing scale tensors", sp.base.c_str());
        TS_RETURN_IF_ERROR(blocks::nvfp4::check_shape(sp.n, k, sp.base.c_str()));
        res[i].kind = Kind::kNVFP4;
        res[i].code_bytes = w->nbytes;
        res[i].scale_bytes = res[i].sc->nbytes;
      } else if (w->dtype == StDType::kF8E4M3) {
        res[i].sc = tl_.find(sp.base + ".weight_scale");
        if (!res[i].sc) res[i].sc = tl_.find(sp.base + ".weight_scale_inv");
        if (!res[i].sc) return invalid_argument("qwen4: FP8 '%s' missing weight_scale", sp.base.c_str());
        const auto scale = qwen4_fp8_scale(*res[i].sc, sp.n, k);
        if (scale == Qwen4Fp8Scale::kInvalid)
          return invalid_argument("qwen4: invalid FP8 scales for '%s'", sp.base.c_str());
        res[i].fp8_block = scale == Qwen4Fp8Scale::kBlock128;
        if (res[i].fp8_block) {
          res[i].kind = Kind::kBF16;
          res[i].code_bytes = static_cast<size_t>(sp.n) * static_cast<size_t>(k) * 2;
        } else if (scale == Qwen4Fp8Scale::kRow) {
          res[i].kind = Kind::kFP8Row;
          res[i].code_bytes = w->nbytes;
          res[i].scale_bytes = static_cast<size_t>(sp.n) * sizeof(float);
        } else {
          res[i].kind = Kind::kFP8Seg;
          res[i].code_bytes = w->nbytes;
          if (sp.n % 16 != 0) can_stack = false;
        }
      } else if (w->dtype == StDType::kBF16 || w->dtype == StDType::kF32) {
        res[i].kind = Kind::kBF16;
        res[i].code_bytes = (w->dtype == StDType::kF32) ? (w->nbytes / 2) : w->nbytes;
      } else {
        return unimplemented("qwen4: unsupported dtype for '%s'", sp.base.c_str());
      }
      if (i > 0 && res[i].kind != res[0].kind) can_stack = false;
      // Keep every individual sub-offset 256-byte aligned so fallback paths remain valid with zero extra VRAM.
      if (i + 1 < cnt) {
        if ((res[i].code_bytes % 256) != 0) can_stack = false;
        if (res[i].scale_bytes > 0 && (res[i].scale_bytes % 256) != 0) can_stack = false;
      }
    }

    if (!can_stack) {
      for (size_t i = 0; i < cnt; ++i) {
        TS_ASSIGN_OR_RETURN(*indiv[i],
                            add_linear(specs[i].base, specs[i].n, k, specs[i].deinterleave_q, specs[i].heads,
                                       specs[i].head_dim));
      }
      return Status::ok();
    }

    const Kind kind = res[0].kind;
    const size_t data_base = up256(total_bytes_);
    total_bytes_ = data_base;
    std::vector<size_t> code_offs(cnt, 0);
    for (size_t i = 0; i < cnt; ++i) {
      const auto& sp = specs[i];
      const auto& r = res[i];
      code_offs[i] = total_bytes_;
      total_bytes_ += r.code_bytes;
      if (r.fp8_block) {
        fp8_dequant_entries_.push_back({r.w, r.sc, code_offs[i], sp.n, k, sp.deinterleave_q, sp.heads, sp.head_dim});
      } else {
        UploadEntry ew;
        ew.src = r.w;
        ew.nbytes = r.code_bytes;
        ew.offset = code_offs[i];
        ew.pack_nvfp4_codes = (kind == Kind::kNVFP4);
        ew.split_q8_0_codes = (kind == Kind::kQ8_0);
        ew.convert_f32_to_bf16 = (kind == Kind::kBF16 && r.w->dtype == StDType::kF32);
        ew.deinterleave_q = sp.deinterleave_q;
        ew.heads = sp.heads;
        ew.head_dim = sp.head_dim;
        entries_.push_back(ew);
      }
    }

    size_t scale_base = 0;
    std::vector<size_t> scale_offs(cnt, 0);
    if (kind == Kind::kNVFP4 || kind == Kind::kFP8Row || kind == Kind::kQ8_0) {
      scale_base = up256(total_bytes_);
      total_bytes_ = scale_base;
      for (size_t i = 0; i < cnt; ++i) {
        const auto& sp = specs[i];
        const auto& r = res[i];
        scale_offs[i] = total_bytes_;
        total_bytes_ += r.scale_bytes;
        UploadEntry es;
        es.src = (kind == Kind::kQ8_0) ? r.w : r.sc;
        es.nbytes = r.scale_bytes;
        es.offset = scale_offs[i];
        es.pack_nvfp4_scales = (kind == Kind::kNVFP4);
        es.split_q8_0_scales = (kind == Kind::kQ8_0);
        es.expand_bf16_scales = kind == Kind::kFP8Row && r.sc->dtype == StDType::kBF16;
        es.deinterleave_q = sp.deinterleave_q;
        es.heads = sp.heads;
        es.head_dim = sp.head_dim;
        entries_.push_back(es);
      }
    }

    blocks::MatrixDesc st;
    st.k = k;
    st.format = (kind == Kind::kNVFP4) ? blocks::MatrixFormat::kNVFP4
                                       : ((kind == Kind::kBF16) ? blocks::MatrixFormat::kBF16
                                                                : ((kind == Kind::kQ8_0) ? blocks::MatrixFormat::kQ8_0
                                                                                         : blocks::MatrixFormat::kFP8));
    st.data = reinterpret_cast<const void*>(data_base);
    if (scale_base != 0) st.scales = reinterpret_cast<const void*>(scale_base);

    int row_cursor = 0;
    for (size_t i = 0; i < cnt; ++i) {
      blocks::MatrixDesc d;
      d.n = specs[i].n;
      d.k = k;
      d.format = st.format;
      d.data = reinterpret_cast<const void*>(code_offs[i]);
      if (scale_base != 0) d.scales = reinterpret_cast<const void*>(scale_offs[i]);
      if (kind == Kind::kNVFP4 || kind == Kind::kFP8Seg) {
        float gsf = read_scalar_f32(kind == Kind::kNVFP4 ? res[i].gs : res[i].sc);
        if (kind == Kind::kNVFP4 && res[i].packed) gsf = 1.0f / gsf;
        d.num_segments = 1;
        d.segments[0] = {0, specs[i].n, 1, gsf};
        st.segments[i] = {row_cursor, row_cursor + specs[i].n, 1, gsf};
        st.num_segments = static_cast<int>(cnt);
      }
      *indiv[i] = d;
      row_cursor += specs[i].n;
    }
    st.n = row_cursor;
    *stacked = st;
    return Status::ok();
  }

  Result<blocks::MoeExpertsDesc> add_experts(const std::string& name, int E, int n, int k) {
    if (const StTensor* oct = tl_.find(name + ".octane")) {
      const StTensor* meta = tl_.find(name + ".octane_meta");
      if (!meta || !oct->data || !meta->data)
        return invalid_argument("qwen4: Octane experts '%s' missing .octane_meta", name.c_str());
      blocks::MoeExpertsDesc d;
      d.num_experts = E;
      d.n = n;
      d.k = k;
      d.format = blocks::MoeExpertFormat::kOctane;
      d.data = reinterpret_cast<const void*>(add_raw(oct, false));
      d.scales = reinterpret_cast<const void*>(add_raw(meta, false));
      return d;
    }
    const StTensor* w = tl_.find(name);
    if (!w || !w->data) return not_found("qwen4: missing expert tensor '%s'", name.c_str());
    blocks::MoeExpertsDesc d;
    d.num_experts = E;
    d.n = n;
    d.k = k;
    if (w->dtype == StDType::kBF16 || w->dtype == StDType::kF32) {
      d.format = blocks::MoeExpertFormat::kBF16;
      d.data = reinterpret_cast<const void*>(add_raw(w, true));
      return d;
    }
    if (w->dtype == StDType::kU8) {
      const StTensor* sc = tl_.find(name + "_scale");
      const StTensor* gs = tl_.find(name + "_scale_2");
      if (!sc || !gs) return invalid_argument("qwen4: NVFP4 experts '%s' missing _scale/_scale_2", name.c_str());
      d.format = blocks::MoeExpertFormat::kNVFP4;
      d.data = reinterpret_cast<const void*>(add_raw(w, false));
      d.scales = reinterpret_cast<const void*>(add_raw(sc, false));
      d.global_scales = reinterpret_cast<const float*>(add_raw(gs, false));
      return d;
    }
    if (w->dtype == StDType::kF8E4M3) {
      const StTensor* sc = tl_.find(name + "_scale_inv");
      if (!sc) sc = tl_.find(name + "_scale");
      if (!sc) return invalid_argument("qwen4: FP8 experts '%s' missing _scale_inv", name.c_str());
      d.format = blocks::MoeExpertFormat::kFP8Block128;
      d.data = reinterpret_cast<const void*>(add_raw(w, false));
      d.scales = reinterpret_cast<const void*>(add_raw(sc, false));
      return d;
    }
    return unimplemented("qwen4: unsupported expert dtype for '%s'", name.c_str());
  }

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
    std::vector<uint8_t> stage;
    for (const UploadEntry& e : entries_) {
      if (!e.pack_nvfp4_codes && !e.pack_nvfp4_scales && !e.split_q8_0_codes && !e.split_q8_0_scales &&
          !e.deinterleave_q && !e.convert_f32_to_bf16 && !e.expand_bf16_scales) {
        TS_RETURN_IF_ERROR(upload_pinned(e.offset, e.src->data, e.nbytes));
        continue;
      }
      stage.resize(e.nbytes);
      if (e.split_q8_0_codes || e.split_q8_0_scales) {
        const size_t rows = static_cast<size_t>(e.src->shape[0]);
        const size_t nblk = static_cast<size_t>(e.src->shape[1]);
        const size_t hd = static_cast<size_t>(e.head_dim);
        const size_t half_rows = static_cast<size_t>(e.heads) * hd;
        for (size_t r = 0; r < rows; ++r) {
          size_t src_r = r;
          if (e.deinterleave_q && hd > 0 && r < 2 * half_rows) {
            if (r < half_rows) {
              src_r = (2 * (r / hd)) * hd + (r % hd);
            } else {
              const size_t r2 = r - half_rows;
              src_r = (2 * (r2 / hd) + 1) * hd + (r2 % hd);
            }
          }
          const uint8_t* src_row = e.src->data + src_r * (nblk * 34);
          if (e.split_q8_0_codes) {
            uint8_t* dst_row = stage.data() + r * (nblk * 32);
            for (size_t b = 0; b < nblk; ++b) {
              std::memcpy(dst_row + b * 32, src_row + b * 34 + 2, 32);
            }
          } else {
            uint8_t* dst_row = stage.data() + r * (nblk * 2);
            for (size_t b = 0; b < nblk; ++b) {
              std::memcpy(dst_row + b * 2, src_row + b * 34, 2);
            }
          }
        }
        TS_RETURN_IF_ERROR(upload_pinned(e.offset, stage.data(), e.nbytes));
        continue;
      }
      const uint8_t* src_ptr = e.src->data;
      std::vector<uint8_t> tmp;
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
      } else if (e.expand_bf16_scales) {
        tmp.resize(e.nbytes);
        qwen4_expand_bf16_scales(src_ptr, tmp.data(), e.nbytes / sizeof(float));
        src_ptr = tmp.data();
      }
      if (e.deinterleave_q) {
        const size_t rows = static_cast<size_t>(e.src->shape[0]);
        const size_t rb = e.nbytes / rows;
        const size_t chunk = static_cast<size_t>(e.head_dim) * rb;
        const size_t half = static_cast<size_t>(e.heads) * chunk;
        std::vector<uint8_t> deint(e.nbytes);
        for (int h = 0; h < e.heads; ++h) {
          std::memcpy(deint.data() + static_cast<size_t>(h) * chunk, src_ptr + static_cast<size_t>(2 * h) * chunk, chunk);
          std::memcpy(deint.data() + half + static_cast<size_t>(h) * chunk,
                      src_ptr + static_cast<size_t>(2 * h + 1) * chunk, chunk);
        }
        if (e.pack_nvfp4_codes) {
          blocks::nvfp4::pack_codes(deint.data(), static_cast<int>(rb * 2), 0, static_cast<int>(rows), stage.data());
        } else if (e.pack_nvfp4_scales) {
          blocks::nvfp4::pack_scales(deint.data(), static_cast<int>(rb * 16), 0, static_cast<int>(rows), stage.data());
        } else {
          stage = std::move(deint);
        }
      } else if (e.pack_nvfp4_codes) {
        const size_t rows = static_cast<size_t>(e.src->shape[0]);
        const size_t rb = e.nbytes / rows;
        blocks::nvfp4::pack_codes(src_ptr, static_cast<int>(rb * 2), 0, static_cast<int>(rows), stage.data());
      } else if (e.pack_nvfp4_scales) {
        const size_t rows = static_cast<size_t>(e.src->shape[0]);
        const size_t rb = e.nbytes / rows;
        blocks::nvfp4::pack_scales(src_ptr, static_cast<int>(rb * 16), 0, static_cast<int>(rows), stage.data());
      } else {
        std::memcpy(stage.data(), src_ptr, e.nbytes);
      }
      TS_RETURN_IF_ERROR(upload_pinned(e.offset, stage.data(), e.nbytes));
    }

    // Dequantize any block-128 2D FP8 non-expert projections to BF16.
    for (const auto& fe : fp8_dequant_entries_) {
      const size_t nb = static_cast<size_t>(fe.n) * static_cast<size_t>(fe.k) * 2;
      stage.resize(nb);
      uint16_t* dst16 = reinterpret_cast<uint16_t*>(stage.data());
      const int kb = (fe.k + 127) / 128;
      for (int r = 0; r < fe.n; ++r) {
        const uint8_t* src_r = fe.w->data + static_cast<size_t>(r) * static_cast<size_t>(fe.k);
        const int rb_idx = r / 128;
        for (int c = 0; c < fe.k; ++c) {
          float sc = 1.0f;
          std::memcpy(&sc, fe.sc->data + (static_cast<size_t>(rb_idx) * kb + (c / 128)) * 4, 4);
          dst16[static_cast<size_t>(r) * fe.k + c] = f32_to_bf16(e4m3_to_f32(src_r[c]) * sc);
        }
      }
      if (fe.deinterleave_q) {
        std::vector<uint8_t> deint(nb);
        const size_t rb = static_cast<size_t>(fe.k) * 2;
        const size_t chunk = static_cast<size_t>(fe.head_dim) * rb;
        const size_t half = static_cast<size_t>(fe.heads) * chunk;
        for (int h = 0; h < fe.heads; ++h) {
          std::memcpy(deint.data() + static_cast<size_t>(h) * chunk, stage.data() + static_cast<size_t>(2 * h) * chunk, chunk);
          std::memcpy(deint.data() + half + static_cast<size_t>(h) * chunk,
                      stage.data() + static_cast<size_t>(2 * h + 1) * chunk, chunk);
        }
        stage = std::move(deint);
      }
      TS_RETURN_IF_ERROR(upload_pinned(fe.offset, stage.data(), nb));
    }
    TS_RETURN_IF_ERROR(s.synchronize());
    return img;
  }

  size_t total_bytes() const { return total_bytes_; }

 private:
  struct Fp8DequantEntry {
    const StTensor* w = nullptr;
    const StTensor* sc = nullptr;
    size_t offset = 0;
    int n = 0, k = 0;
    bool deinterleave_q = false;
    int heads = 0, head_dim = 0;
  };
  const TensorList& tl_;
  std::vector<UploadEntry> entries_;
  std::vector<Fp8DequantEntry> fp8_dequant_entries_;
  size_t total_bytes_ = 256;  // start at 256 so offset 0 never collides with nullptr during pointer rebasing
};

template <typename T>
const T* rebase_ptr(const uint8_t* base, const T* offset_as_ptr) {
  if (!offset_as_ptr) return nullptr;
  return reinterpret_cast<const T*>(base + reinterpret_cast<uintptr_t>(offset_as_ptr));
}

void rebase_matrix(const uint8_t* base, blocks::MatrixDesc& m) {
  if (m.data) m.data = base + reinterpret_cast<uintptr_t>(m.data);
  if (m.scales) m.scales = base + reinterpret_cast<uintptr_t>(m.scales);
}

void rebase_hc(const uint8_t* base, HcWeights& hc) {
  hc.hc_norm = rebase_ptr(base, hc.hc_norm);
  rebase_matrix(base, hc.down);
  rebase_matrix(base, hc.up);
  rebase_matrix(base, hc.inject);
  rebase_matrix(base, hc.down_inject);
}

void rebase_experts(const uint8_t* base, blocks::MoeExpertsDesc& e) {
  if (e.data) e.data = base + reinterpret_cast<uintptr_t>(e.data);
  if (e.scales) e.scales = base + reinterpret_cast<uintptr_t>(e.scales);
  if (e.global_scales) e.global_scales = reinterpret_cast<const float*>(base + reinterpret_cast<uintptr_t>(e.global_scales));
}

// ---- Qwen4MoeForward (ForwardModel) ----

class Qwen4MoeForward final : public lm::ForwardModel {
 public:
  Qwen4MoeForward(Qwen4ModelData model, backend::Buffer image, std::unique_ptr<lm::Attention> attention,
                  std::unique_ptr<blocks::QwenVisionEncoder> vision = nullptr)
      : m_(std::move(model)), image_(std::move(image)), attention_(std::move(attention)), vision_(std::move(vision)) {
    ld_ = up64(m_.width);
    hc_dim_ = m_.hc_count * m_.width;
    ld_hc_ = up64(hc_dim_);
    ld_lowrank_ = up64(m_.hc_lowrank + m_.hc_count);
    ld_inj_ = up64(m_.hc_count);
    const int q_dim = m_.attention.out_width();
    const int kv_dim = m_.attention.kv_heads * m_.attention.head_dim;
    ld_qkv_ = up64(2 * q_dim + 2 * kv_dim);
    ld_qsa_qk_ = up64((m_.indexer_n_heads + m_.indexer_kv_heads) * m_.indexer_head_dim);
    ld_att_ = up64(std::max(q_dim, m_.gdn.v_dim()));
    ld_gdn_qkv_ = up64(m_.gdn.qkv_dim() + m_.gdn.v_dim());
    ld_gdn_v_ = up64(m_.gdn.v_dim());
    ld_gdn_ab_ = up64(2 * m_.gdn.v_heads);
    ld_router_ = up64(m_.num_experts + 1);
    ld_shared_ffn_ = up64(m_.shared_ffn);
    ld_sgate_ = up64(1);
    ld_logits_ = up64(m_.head_rows);
    draft_head_rows_ = resolve_draft_head_rows(m_.head_rows);
    if (m_.mtp.present) {
      TS_LOG_INFO("qwen4: mtp draft head %d/%d rows (%s, segments=%d)", draft_head_rows_, m_.head_rows,
                  blocks::matrix_format_name(m_.head.format), m_.head.num_segments);
    }
  }

  lm::ModelShape shape() const override { return {m_.embed_rows, m_.sample_rows, ld_logits_}; }
  blocks::StateLayout state() const override { return m_.state; }
  bool supports_graphs() const override { return true; }
  bool has_mtp() const override { return m_.mtp.present; }
  int draft_vocab() const override { return draft_head_rows_; }
  int mtp_pos_offset() const override { return 1; }
  bool supports_images() const override { return vision_ != nullptr; }
  int embed_width() const override { return m_.width; }
  int image_token_id() const override { return 248056; }
  Status encode_images(const std::vector<vision::Image>& images, std::vector<uint16_t>* rows,
                       std::vector<std::pair<int, int>>* grids) override {
    if (!vision_) return unimplemented("qwen4: vision encoder not loaded");
    rows->clear();
    grids->clear();
    for (const vision::Image& img : images) {
      int mh = 0, mw = 0;
      TS_RETURN_IF_ERROR(vision_->encode(img, rows, &mh, &mw));
      grids->push_back({mh, mw});
    }
    return Status::ok();
  }
  bool needs_host_verify_ids() const override {
    return m_.ngram_table != nullptr && !m_.ngram_table->is_gpu_resident();
  }
  Status sync_seq_history(backend::Stream& s, int seq, const std::vector<int32_t>& fed) override {
    if (!m_.ngram_table) return Status::ok();
    m_.ngram_table->sync_seq_history(seq, fed);
    if (m_.ngram_table->is_gpu_resident() && dev_ && dev_ple_ctx_.valid() && seq >= 0 && seq < limits_.max_seqs) {
      const int clen = m_.ngram_table->context_len();
      const auto& ctx = m_.ngram_table->seq_ctx(seq);
      const size_t row_bytes = static_cast<size_t>(clen) * sizeof(int64_t);
      const size_t off = static_cast<size_t>(seq) * row_bytes;
      std::memcpy(host_ple_ctx_.as<uint8_t>() + off, ctx.data(), row_bytes);
      return dev_->copy_to_device_async(dev_ple_ctx_, off, host_ple_ctx_.as<uint8_t>() + off, row_bytes, s);
    }
    return Status::ok();
  }
  Status commit_verify_hidden(backend::Stream& s, int seq, int tok_idx) override {
    if (!m_.mtp.present || !last_hyper_.valid() || !dev_) return Status::ok();
    if (seq < 0 || seq >= limits_.max_seqs || tok_idx < 0 || tok_idx >= limits_.max_tokens)
      return invalid_argument("qwen4 commit_verify_hidden: seq %d tok_idx %d out of range", seq, tok_idx);
    const size_t row_bytes = static_cast<size_t>(hc_dim_) * 2;
    return dev_->copy_device_async(last_hyper_, static_cast<size_t>(seq) * row_bytes, hyper_,
                                   static_cast<size_t>(tok_idx) * row_bytes, row_bytes, s);
  }
  bool uses_gdn_replay() const override {
    if (m_.gdn.head_dim != 128 || !blocks::gdn_supports_commit_replay()) return false;
    for (const auto& l : m_.layers)
      if (l.is_linear) return true;
    return false;
  }
  Status commit_fixed_states(backend::Stream& s, void* fixed_data, size_t fixed_stride, const void* save_steps,
                             size_t save_step_stride, int save_max_steps, const int* seqs, const int* m_steps,
                             int batch) override {
    int num_gdn = 0;
    for (const auto& l : m_.layers)
      if (l.is_linear) ++num_gdn;
    blocks::GdnCommitArgs a;
    a.shape = m_.gdn;
    a.fixed_data = fixed_data;
    a.fixed_stride = fixed_stride;
    a.save_steps = save_steps;
    a.save_step_stride = save_step_stride;
    a.save_max_steps = save_max_steps;
    a.num_gdn_layers = num_gdn;
    a.batch = batch;
    for (int i = 0; i < batch && i < 8; ++i) {
      a.seqs[i] = seqs[i];
      a.m_steps[i] = m_steps[i];
    }
    TS_RETURN_IF_ERROR(blocks::gdn_commit_replay(s, a));
    if (m_.ple_layer_idx >= 0) {
      const auto& ple = m_.layers[static_cast<size_t>(m_.ple_layer_idx)].ple;
      const size_t ple_bytes =
          static_cast<size_t>((m_.ple_conv_kernel - 1) * m_.ple_conv_dilation) * static_cast<size_t>(hc_dim_) * 2;
      for (int i = 0; i < batch; ++i) {
        if (seqs[i] < 0 || m_steps[i] <= 0) continue;
        TS_RETURN_IF_ERROR(blocks::qwen4_restore_ple_state(s, fixed_data, fixed_stride, save_steps, save_step_stride,
                                                           ple.state_offset, ple_bytes, save_max_steps, seqs[i], i,
                                                           m_steps[i]));
      }
    }
    return Status::ok();
  }

  Status prepare_step(backend::Stream& s, const lm::ForwardArgs& a) override {
    if (!m_.ngram_table) return Status::ok();
    if (m_.ngram_table->is_gpu_resident()) return Status::ok();
    const int T = a.step.tokens;
    if (!a.host_row_seq || !a.host_row_npast || !a.host_row_ntok || !a.host_row_tok0 || !a.host_input_ids)
      return internal_error("qwen4: PLE lookup requires host step metadata");
    // On unified memory (Apple Silicon Metal / integrated APU), write directly into the shared/pinned
    // ple_emb_ buffer whenever the stream is idle or on synchronous decode steps to skip the H2D copy.
    if (zero_copy_ple_ && (a.step.decode || (T <= 16 && s.idle()))) {
      m_.ngram_table->lookup_step(a.step.rows, a.host_row_seq, a.host_row_npast, a.host_row_ntok, a.host_row_tok0,
                                  a.host_input_ids, T, ple_emb_.as<uint16_t>());
      return Status::ok();
    }
    backend::Buffer& stage = host_ple_emb_[host_ple_slot_];
    host_ple_slot_ ^= 1;
    m_.ngram_table->lookup_step(a.step.rows, a.host_row_seq, a.host_row_npast, a.host_row_ntok, a.host_row_tok0,
                                a.host_input_ids, T, stage.as<uint16_t>());
    return dev_->copy_to_device_async(ple_emb_, 0, stage.data(),
                                      static_cast<size_t>(T) * m_.ple_embed_dim * 2, s);
  }

  Status allocate(backend::Device& dev, backend::Stream& s, const lm::Limits& l) override {
    dev_ = &dev;
    limits_ = l;
    const size_t T = static_cast<size_t>(l.max_tokens);
    TS_ASSIGN_OR_RETURN(x_, dev.alloc(T * ld_ * 2));
    TS_ASSIGN_OR_RETURN(hyper_, dev.alloc(T * hc_dim_ * 2));
    TS_ASSIGN_OR_RETURN(hc_norm_, dev.alloc(T * hc_dim_ * 2));
    TS_ASSIGN_OR_RETURN(hc_down_, dev.alloc(T * ld_lowrank_ * 2));
    TS_ASSIGN_OR_RETURN(hc_up_, dev.alloc(T * hc_dim_ * 2));
    TS_ASSIGN_OR_RETURN(hc_inj_, dev.alloc(T * ld_inj_ * 2));
    TS_ASSIGN_OR_RETURN(h_, dev.alloc(T * ld_ * 2));
    TS_ASSIGN_OR_RETURN(sub_out_, dev.alloc(T * ld_ * 2));
    TS_ASSIGN_OR_RETURN(qkv_, dev.alloc(T * ld_qkv_ * 2));
    TS_ASSIGN_OR_RETURN(att_, dev.alloc(T * ld_att_ * 2));
    TS_ASSIGN_OR_RETURN(gdn_qkv_, dev.alloc(T * ld_gdn_qkv_ * 2));
    TS_ASSIGN_OR_RETURN(gdn_z_, dev.alloc(T * ld_gdn_v_ * 2));
    TS_ASSIGN_OR_RETURN(gdn_a_, dev.alloc(T * ld_gdn_ab_ * 2));
    TS_ASSIGN_OR_RETURN(gdn_b_, dev.alloc(T * ld_gdn_ab_ * 2));
    TS_ASSIGN_OR_RETURN(router_logits_, dev.alloc(T * ld_router_ * 2));
    TS_ASSIGN_OR_RETURN(topk_ids_, dev.alloc(T * m_.top_k * sizeof(int32_t)));
    TS_ASSIGN_OR_RETURN(topk_weights_, dev.alloc(T * m_.top_k * sizeof(float)));
    TS_ASSIGN_OR_RETURN(moe_act_, dev.alloc(T * m_.top_k * m_.moe_ffn * 2));
    TS_ASSIGN_OR_RETURN(moe_expert_offsets_, dev.alloc(static_cast<size_t>(m_.num_experts + 1) * sizeof(int32_t)));
    TS_ASSIGN_OR_RETURN(moe_expert_tks_, dev.alloc(T * m_.top_k * sizeof(int32_t)));
    size_t accum_rows = T;
#if defined(TWOSTROKE_HAVE_METAL)
    fuse_shared_gate_router_t3_ = m_.num_experts == 256 && m_.width == 2048 && m_.shared_ffn == 512;
    if (m_.width == 2048 && m_.moe_ffn == 512 && m_.top_k == 8 && T > 16) {
      moe_scratch_.ordered_tokens = std::min(l.max_tokens, 128);
      accum_rows = std::max(T, static_cast<size_t>(moe_scratch_.ordered_tokens) * m_.top_k);
    }
#endif
#if defined(TWOSTROKE_HAVE_HIP)
    const bool is_gfx1151 = dev.info().arch == "gfx1151";
    const bool is_gfx1201 = dev.info().arch == "gfx1201";
    prefetch_attn_ = is_gfx1151 && m_.width == 2048 && m_.attention.heads == 16 &&
                     m_.attention.kv_heads == 2 && m_.attention.head_dim == 256;
    packed_hc_ = (is_gfx1151 || is_gfx1201) && m_.width == 2048 && m_.hc_count == 4 && m_.hc_lowrank == 256;
    fuse_router_down_ = (is_gfx1201 || is_gfx1151) && m_.width == 2048 && m_.shared_ffn == 512 &&
                        m_.num_experts == 256 && m_.top_k == 8;
    fuse_shared_gate_router_ = (is_gfx1151 || is_gfx1201) && m_.width == 2048 && m_.shared_ffn == 512 &&
                               m_.num_experts == 256;
    fuse_shared_gate_router_t3_ = fuse_shared_gate_router_;
    fuse_shared_gate_router_t4_ = fuse_shared_gate_router_;
    fuse_gdn_proj_ = (is_gfx1201 || is_gfx1151) && m_.width == 2048 && m_.gdn.v_heads == 32 &&
                     m_.gdn.qkv_dim() == 8192 && m_.gdn.v_dim() == 4096;
    if (((T >= 4 && is_gfx1201) || (T >= 3 && is_gfx1151)) && m_.width == 2048 && m_.moe_ffn == 512 &&
        m_.top_k == 8 && m_.num_experts == 256) {
      moe_scratch_.ordered_tokens = T >= 4 ? 4 : 3;
      accum_rows = std::max(accum_rows, static_cast<size_t>(moe_scratch_.ordered_tokens) * m_.top_k);
    }
    if (is_gfx1201 && m_.hc_count == 4 && m_.width == 2048) {
      TS_ASSIGN_OR_RETURN(hc_norm_fp8_, dev.alloc(T * static_cast<size_t>(hc_dim_)));
      TS_ASSIGN_OR_RETURN(hc_norm_sc_, dev.alloc(T * sizeof(float)));
    }
#elif defined(TWOSTROKE_HAVE_CUDA)
    const bool is_sm120 = dev.info().arch == "sm_120";
    const bool can_pack = is_sm120 && m_.width == 2048 && m_.hc_count == 4 && m_.hc_lowrank == 256;
    packed_hc_ = can_pack;
    packed_hc_t3_ = can_pack;
    if (is_sm120 && m_.width == 2048 && m_.gdn.v_heads == 32 &&
        m_.gdn.qkv_dim() == 8192 && m_.gdn.v_dim() == 4096) {
      fuse_gdn_proj_ = 3;
    }
    const bool can_share = is_sm120 && m_.width == 2048 && m_.shared_ffn == 512 && m_.num_experts == 256;
    fuse_shared_gate_router_ = can_share;
    fuse_shared_gate_router_t3_ = can_share;
    fuse_router_down_ = can_share && m_.top_k == 8;
#endif
    TS_ASSIGN_OR_RETURN(moe_down_accum_, dev.alloc(accum_rows * m_.width * sizeof(float)));
    moe_scratch_.expert_offsets = moe_expert_offsets_.as<int32_t>();
    moe_scratch_.expert_tks = moe_expert_tks_.as<int32_t>();
    moe_scratch_.down_accum = moe_down_accum_.as<float>();
    TS_ASSIGN_OR_RETURN(shared_mlp_, dev.alloc(T * ld_shared_ffn_ * 2));
    TS_ASSIGN_OR_RETURN(shared_out_, dev.alloc(T * ld_ * 2));
    TS_ASSIGN_OR_RETURN(shared_gate_, dev.alloc(T * ld_sgate_ * 2));
#if defined(TWOSTROKE_HAVE_HIP)
    if (m_.packed_head.tiles.valid()) {
      TS_ASSIGN_OR_RETURN(head_planes_, dev.alloc(5120));
    }
#endif
    TS_ASSIGN_OR_RETURN(head_h_, dev.alloc(static_cast<size_t>(l.max_rows) * ld_ * 2));

    if (m_.ngram_table) {
      m_.ngram_table->allocate_seqs(l.max_seqs);
      zero_copy_ple_ = !m_.ngram_table->is_gpu_resident() && dev.info().integrated;
      const backend::MemoryKind ple_kind =
          zero_copy_ple_ ? backend::MemoryKind::kHostPinned : backend::MemoryKind::kDevice;
      TS_ASSIGN_OR_RETURN(ple_emb_, dev.alloc(T * m_.ple_embed_dim * 2, ple_kind));
      TS_ASSIGN_OR_RETURN(ple_key_, dev.alloc(T * hc_dim_ * 2));
      TS_ASSIGN_OR_RETURN(ple_qnorm_, dev.alloc(T * hc_dim_ * 2));
      TS_ASSIGN_OR_RETURN(ple_gv_, dev.alloc(T * hc_dim_ * 2));
      TS_ASSIGN_OR_RETURN(ple_gv_norm_, dev.alloc(T * hc_dim_ * 2));
      if (m_.ngram_table->is_gpu_resident()) {
        const size_t id_bytes = T * static_cast<size_t>(m_.ngram_table->ngram_heads()) * sizeof(int64_t);
        TS_ASSIGN_OR_RETURN(dev_ple_row_ids_, dev.alloc(id_bytes));
        const size_t ctx_elems = static_cast<size_t>(l.max_seqs) * static_cast<size_t>(m_.ngram_table->context_len());
        const size_t ctx_bytes = std::max<size_t>(ctx_elems * sizeof(int64_t), 16);
        TS_ASSIGN_OR_RETURN(host_ple_ctx_, dev.alloc(ctx_bytes, backend::MemoryKind::kHostPinned));
        TS_ASSIGN_OR_RETURN(dev_ple_ctx_, dev.alloc(ctx_bytes));
        int64_t* hctx = host_ple_ctx_.as<int64_t>();
        for (size_t i = 0; i < ctx_elems; ++i) hctx[i] = m_.ngram_table->eos_token_id();
        TS_RETURN_IF_ERROR(dev.copy_to_device_async(dev_ple_ctx_, 0, hctx, ctx_bytes, s));

        const auto& mults = m_.ngram_table->multipliers();
        const auto& vsizes = m_.ngram_table->head_vocab_sizes();
        const auto& hoffs = m_.ngram_table->head_offsets();
        ple_meta_vsize_off_ = mults.size();
        ple_meta_hoff_off_ = mults.size() + vsizes.size();
        const size_t meta_elems = mults.size() + vsizes.size() + hoffs.size();
        const size_t meta_bytes = meta_elems * sizeof(int64_t);
        TS_ASSIGN_OR_RETURN(backend::Buffer hmeta, dev.alloc(meta_bytes, backend::MemoryKind::kHostPinned));
        TS_ASSIGN_OR_RETURN(dev_ple_meta_, dev.alloc(meta_bytes));
        int64_t* hm = hmeta.as<int64_t>();
        std::memcpy(hm, mults.data(), mults.size() * sizeof(int64_t));
        std::memcpy(hm + ple_meta_vsize_off_, vsizes.data(), vsizes.size() * sizeof(int64_t));
        std::memcpy(hm + ple_meta_hoff_off_, hoffs.data(), hoffs.size() * sizeof(int64_t));
        TS_RETURN_IF_ERROR(dev.copy_to_device_async(dev_ple_meta_, 0, hm, meta_bytes, s));
        TS_RETURN_IF_ERROR(s.synchronize());
      } else {
        TS_ASSIGN_OR_RETURN(host_ple_emb_[0], dev.alloc(T * m_.ple_embed_dim * 2, backend::MemoryKind::kHostPinned));
        TS_ASSIGN_OR_RETURN(host_ple_emb_[1], dev.alloc(T * m_.ple_embed_dim * 2, backend::MemoryKind::kHostPinned));
        host_ple_slot_ = 0;
      }
    }
    if (m_.mtp.present) {
      const size_t S = static_cast<size_t>(l.max_seqs);
      const size_t R = static_cast<size_t>(l.max_rows);
      TS_ASSIGN_OR_RETURN(last_hyper_, dev.alloc(S * hc_dim_ * 2));
      TS_ASSIGN_OR_RETURN(mtp_hyper_, dev.alloc(R * hc_dim_ * 2));
      TS_ASSIGN_OR_RETURN(mtp_e_, dev.alloc(R * ld_ * 2));
      TS_ASSIGN_OR_RETURN(mtp_norm_e_, dev.alloc(R * ld_ * 2));
      TS_ASSIGN_OR_RETURN(mtp_e_proj_, dev.alloc(R * ld_ * 2));
    }
    qsa_enabled_ = false;
    is_hip_ = (dev.info().arch.rfind("gfx", 0) == 0);
    if (resolve_qsa_enabled() && m_.num_qsa_layers > 0 && m_.attention.head_dim == 256 &&
        m_.attention.rope_dims == 64 && l.max_context > m_.indexer_budget) {
      qsa_max_blocks_ = (l.max_context + m_.indexer_compress_ratio - 1) / m_.indexer_compress_ratio;
      qsa_layer_k_elems_ =
          static_cast<size_t>(l.max_seqs) * static_cast<size_t>(qsa_max_blocks_) * static_cast<size_t>(m_.indexer_head_dim);
      qsa_continuous_ = qsa_continuous_enabled(std::getenv("TS_QWEN4_QSA_CONTINUOUS"));
      qsa_layer_ring_elems_ = static_cast<size_t>(l.max_seqs) * (qsa_continuous_ ? kQsaContinuousRing : 4) *
                              static_cast<size_t>(m_.indexer_head_dim);
      const size_t qk_bytes = T * static_cast<size_t>(ld_qsa_qk_) * 2u;
      const size_t ring_bytes = static_cast<size_t>(m_.num_qsa_layers) * qsa_layer_ring_elems_ * sizeof(float);
      const size_t tile_scratch_ints = ((T + 7u) / 8u) * 129u;
      const size_t tile_scratch_bytes = tile_scratch_ints * sizeof(int32_t);
      const char* qsa_env = std::getenv("TS_QWEN4_QSA");
      const bool qsa_forced = (qsa_env && (std::strcmp(qsa_env, "1") == 0 || std::strcmp(qsa_env, "true") == 0));
      size_t free_mem = dev.info().free_memory;
      (void)dev.memory_usage(&free_mem, nullptr);
      // Where full 1M QSA cache (~10 GiB) would leave tight memory headroom
      // (<12 GiB on unified memory, <6 GiB on discrete VRAM such as 32 GB GPUs),
      // cap QSA blocks to <= 64K tokens (~640 MiB) so KV cache and scratch never OOM/swap.
      if (!qsa_forced) {
        const size_t full_cache_bytes = static_cast<size_t>(m_.num_qsa_layers) * qsa_layer_k_elems_ * 2u;
        const size_t full_total = qk_bytes + full_cache_bytes + ring_bytes + tile_scratch_bytes;
        const size_t cap_headroom = dev.info().integrated ? (size_t{12} << 30) : (size_t{6} << 30);
        if (free_mem < full_total + cap_headroom) {
          const int cap_blocks = 65536 / m_.indexer_compress_ratio;
          if (qsa_max_blocks_ > cap_blocks) {
            qsa_max_blocks_ = cap_blocks;
            qsa_layer_k_elems_ = static_cast<size_t>(l.max_seqs) * static_cast<size_t>(qsa_max_blocks_) *
                                 static_cast<size_t>(m_.indexer_head_dim);
          }
        }
      }
      const size_t cache_bytes = static_cast<size_t>(m_.num_qsa_layers) * qsa_layer_k_elems_ * 2u;
      const size_t qsa_total_bytes = qk_bytes + cache_bytes + ring_bytes + tile_scratch_bytes;
      const bool qsa_fits_headroom =
          qsa_forced || !dev.info().integrated || (free_mem >= qsa_total_bytes + (size_t{16} << 30));
      if (!qsa_fits_headroom) {
        TS_LOG_INFO("qwen4: QSA cache skipped on unified memory (%.1f MiB needed, %.1f MiB free); using dense prefill",
                    static_cast<double>(qsa_total_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(free_mem) / (1024.0 * 1024.0));
      } else {
      auto r_qk = dev.alloc(qk_bytes);
      auto r_kc = dev.alloc(cache_bytes);
      auto r_kr = dev.alloc(ring_bytes);
      auto r_ts = dev.alloc(tile_scratch_bytes);
      if (r_qk.is_ok() && r_kc.is_ok() && r_kr.is_ok() && r_ts.is_ok()) {
        qsa_qk_ = std::move(*r_qk);
        qsa_k_cache_ = std::move(*r_kc);
        qsa_k_ring_ = std::move(*r_kr);
        qsa_tile_scratch_ = std::move(*r_ts);
        qsa_tile_scratch_ints_ = static_cast<int>(tile_scratch_ints);
        qsa_valid_pos_.assign(static_cast<size_t>(l.max_seqs), 0);
        qsa_enabled_ = true;
        if (qsa_continuous_) TS_LOG_INFO("qwen4: continuous QSA indexing enabled for decode and verify");
        TS_LOG_INFO("qwen4: QSA block-%d sparse prefill indexer active (%d layers, budget=%d, max_blocks=%d, %.1f MiB)",
                    m_.indexer_compress_ratio, m_.num_qsa_layers, m_.indexer_budget, qsa_max_blocks_,
                    static_cast<double>(qsa_total_bytes) / (1024.0 * 1024.0));
      } else {
        TS_LOG_WARN("qwen4: QSA cache allocation skipped (%.1f MiB); falling back to dense prefill",
                    static_cast<double>(qk_bytes + cache_bytes + ring_bytes) / (1024.0 * 1024.0));
      }
      }
    }
    return attention_->allocate(dev, s, m_.attention, m_.state.kv, l).with_context("qwen4 attention");
  }

  Status forward(backend::Stream& s, const lm::ForwardArgs& a) override {
    using kernels::dense::DType;
    const int T = a.step.tokens;
    auto run_lin = [&](const blocks::MatrixDesc& w, const uint16_t* in, int ldin, void* out, DType out_t,
                       int ldout, [[maybe_unused]] backend::Buffer* scratch = nullptr) -> Status {
      blocks::LinearArgs la;
      la.w = w; la.x = in; la.ldx = ldin; la.tokens = T;
      la.y = out; la.y_type = out_t; la.ldy = ldout; la.residual = nullptr;
#if defined(TWOSTROKE_HAVE_HIP)
      // After each HC mix, hc_up_ is dead until the next projection overwrites it on this stream.
      if (T == 4096 && w.format == blocks::MatrixFormat::kFP8) la.fp8_prefill_scratch = scratch;
#endif
      return blocks::linear(s, la);
    };

    // 1. Embed -> expand to hc_count streams.
    blocks::EmbedArgs e;
    e.table = m_.embedding; e.table_rows = m_.embed_rows; e.width = m_.width;
    e.table_q8_0 = m_.embedding_q8_0; e.step = a.step; e.seqs = a.seqs;
    e.embed_table = a.embed_table; e.embed_rows = a.embed_rows; e.embed_ld = a.embed_ld;
    e.x = x_.data(); e.x_type = DType::kBF16; e.ldx = ld_;
    TS_RETURN_IF_ERROR(blocks::embed(s, e).with_context("qwen4 embed"));
    TS_RETURN_IF_ERROR(blocks::qwen4_hc_expand(s, x_.as<uint16_t>(), ld_, hyper_.as<uint16_t>(), T, m_.hc_count, m_.width));

    // On-device PLE n-gram hash + gather when GPU-resident (fully capturable in a single GPU graph).
    if (m_.ngram_table && m_.ngram_table->is_gpu_resident()) {
      const int64_t* meta = dev_ple_meta_.as<int64_t>();
      TS_RETURN_IF_ERROR(blocks::qwen4_ngram_hash(
          s, a.step, dev_ple_ctx_.as<int64_t>(), meta, meta + ple_meta_vsize_off_, meta + ple_meta_hoff_off_,
          m_.ngram_table->eos_token_id(), m_.ngram_table->ngram_size(), m_.ngram_table->heads_per_ngram(),
          limits_.max_seqs, dev_ple_row_ids_.as<int64_t>()));
      TS_RETURN_IF_ERROR(blocks::qwen4_ngram_gather(
          s, m_.ngram_table->gpu_table_data(), m_.ngram_table->gpu_scales_data(), m_.ngram_table->table_dtype_code(),
          m_.ngram_table->total_rows(), dev_ple_row_ids_.as<int64_t>(), ple_emb_.as<uint16_t>(), T,
          m_.ngram_table->ngram_heads(), m_.ngram_table->head_dim(), m_.ngram_table->scale_blocks()));
    }

    const char* arch = dev_->info().arch.c_str();
    const uint16_t* active_inj = hc_inj_.as<uint16_t>();
    int active_ld_inj = ld_inj_;
    bool hc_norm_fp8_ready = false;
#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA)
    const void* prefetched_hc = nullptr;
#endif
    auto run_hc_mix = [&](const HcWeights& hc, uint16_t* mixed_out, int ld_mixed, bool do_inject,
                          bool skip_norm) -> Status {
      if (!skip_norm) {
        hc_norm_fp8_ready = false;
        TS_RETURN_IF_ERROR(blocks::qwen4_grouped_rmsnorm(s, hyper_.as<uint16_t>(), hc.hc_norm, hc_norm_.as<uint16_t>(), T,
                                                         m_.hc_count, m_.width, static_cast<float>(m_.rms_eps), 1.0f));
      }
      [[maybe_unused]] const bool use_prequant_fp8 = hc_norm_fp8_ready;
      hc_norm_fp8_ready = false;
      const bool use_fused_up_mix =
          (T <= 8 && m_.hc_lowrank <= 512 && blocks::can_fuse(blocks::FusionOp::kHcSiluUpMix, hc.up, arch));
      // Stack hc.down + hc.inject on decode (T <= 8 with fused up+mix, T == 1 otherwise) and on gfx1201 prefill (T >= 32, FP8).
      const bool use_down_inject_prefill =
#if defined(TWOSTROKE_HAVE_HIP)
          (T >= 32 && hc.down_inject.format == blocks::MatrixFormat::kFP8 && dev_->info().arch == "gfx1201");
#else
          false;
#endif
      const bool use_down_inject =
          do_inject && (hc.down_inject.data != nullptr) &&
          ((use_fused_up_mix ? (T <= 8) : (T == 1)) || use_down_inject_prefill);
      const int ld_down_use = use_down_inject ? ld_lowrank_ : m_.hc_lowrank;
      bool joined = false;
#if defined(TWOSTROKE_HAVE_HIP)
      if (packed_hc_ && do_inject && hc.up.format == blocks::MatrixFormat::kFP8 && use_fused_up_mix &&
          (T == 3 || T == 4)) {
        blocks::Fp8Args down;
        down.w = use_down_inject ? hc.down_inject : hc.down;
        down.x = hc_norm_.as<uint16_t>();
        down.ldx = hc_dim_;
        down.tokens = T;
        down.y = hc_down_.data();
        down.ldy = ld_down_use;
        TS_RETURN_IF_ERROR(blocks::try_fp8_verify_hc_join(s, down, hc.inject, hc_inj_.as<uint16_t>(), ld_inj_, joined));
      }
#endif
      if (use_down_inject) {
        active_inj = hc_down_.as<uint16_t>() + m_.hc_lowrank;
        active_ld_inj = ld_down_use;
#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA)
        if (blocks::can_fuse_pair(blocks::FusionOp::kHcPackedMix, hc.down_inject, hc.up, arch) &&
            m_.hc_lowrank <= 512 && ((T == 1 && packed_hc_) || (T == 3 && packed_hc_t3_))) {
          blocks::Fp8Args down;
          down.w = hc.down_inject;
          down.x = hc_norm_.as<uint16_t>();
          down.ldx = hc_dim_;
          down.tokens = T;
          down.y = hc_down_.data();
          down.ldy = ld_down_use;
          bool launched = false;
          TS_RETURN_IF_ERROR(blocks::fused_hc_packed_mix(s, down, hc.up, mixed_out, ld_mixed, launched,
                                                         prefetched_hc));
          if (launched) return Status::ok();
        }
#endif
        if (!joined) {
#if defined(TWOSTROKE_HAVE_HIP)
          if (use_prequant_fp8 && hc.down_inject.format == blocks::MatrixFormat::kFP8) {
            blocks::Fp8Args fa;
            fa.w = hc.down_inject;
            fa.x = hc_norm_.as<uint16_t>();
            fa.ldx = hc_dim_;
            fa.tokens = T;
            fa.y = hc_down_.data();
            fa.y_type = DType::kBF16;
            fa.ldy = ld_down_use;
            fa.x_fp8 = hc_norm_fp8_.as<uint8_t>();
            fa.x_sc = hc_norm_sc_.as<float>();
            TS_RETURN_IF_ERROR(blocks::fp8_gemm(s, fa));
          } else
#endif
          {
            TS_RETURN_IF_ERROR(
                run_lin(hc.down_inject, hc_norm_.as<uint16_t>(), hc_dim_, hc_down_.data(), DType::kBF16, ld_down_use));
          }
        }
      } else {
#if defined(TWOSTROKE_HAVE_HIP)
        if (!use_prequant_fp8 && packed_hc_ && do_inject && T == 4096) {
          TS_RETURN_IF_ERROR(blocks::try_fp8_hc_down_inject_4096(
              s, hc.down, hc.inject, hc_norm_.as<uint16_t>(), hc_down_.as<uint16_t>(),
              hc_inj_.as<uint16_t>(), ld_inj_, joined));
        }
#endif
        if (!joined) {
#if defined(TWOSTROKE_HAVE_HIP)
          if (use_prequant_fp8 && hc.down.format == blocks::MatrixFormat::kFP8) {
            blocks::Fp8Args fa;
            fa.w = hc.down;
            fa.x = hc_norm_.as<uint16_t>();
            fa.ldx = hc_dim_;
            fa.tokens = T;
            fa.y = hc_down_.data();
            fa.y_type = DType::kBF16;
            fa.ldy = ld_down_use;
            fa.x_fp8 = hc_norm_fp8_.as<uint8_t>();
            fa.x_sc = hc_norm_sc_.as<float>();
            TS_RETURN_IF_ERROR(blocks::fp8_gemm(s, fa));
          } else
#endif
          {
            TS_RETURN_IF_ERROR(
                run_lin(hc.down, hc_norm_.as<uint16_t>(), hc_dim_, hc_down_.data(), DType::kBF16, ld_down_use));
          }
          if (do_inject) {
#if defined(TWOSTROKE_HAVE_HIP)
            if (use_prequant_fp8 && hc.inject.format == blocks::MatrixFormat::kFP8) {
              blocks::Fp8Args fa;
              fa.w = hc.inject;
              fa.x = hc_norm_.as<uint16_t>();
              fa.ldx = hc_dim_;
              fa.tokens = T;
              fa.y = hc_inj_.data();
              fa.y_type = DType::kBF16;
              fa.ldy = ld_inj_;
              fa.x_fp8 = hc_norm_fp8_.as<uint8_t>();
              fa.x_sc = hc_norm_sc_.as<float>();
              TS_RETURN_IF_ERROR(blocks::fp8_gemm(s, fa));
            } else
#endif
            {
              TS_RETURN_IF_ERROR(
                  run_lin(hc.inject, hc_norm_.as<uint16_t>(), hc_dim_, hc_inj_.data(), DType::kBF16, ld_inj_));
            }
          }
        }
        if (do_inject) {
          active_inj = hc_inj_.as<uint16_t>();
          active_ld_inj = ld_inj_;
        }
      }
      if (use_fused_up_mix) {
        bool launched = false;
        TS_RETURN_IF_ERROR(blocks::fused_hc_silu_up_mix(s, hc_norm_.as<uint16_t>(), hc_down_.as<uint16_t>(), ld_down_use,
                                                        hc.up, mixed_out, ld_mixed, T, m_.hc_count, m_.width,
                                                        m_.hc_lowrank, launched));
        if (launched) return Status::ok();
      }
#if defined(TWOSTROKE_HAVE_HIP)
      if (T >= 32 && m_.hc_count == 4 && m_.width == 2048 && m_.hc_lowrank == 256 &&
          blocks::can_fuse(blocks::FusionOp::kHcUpMixPrefill, hc.up, arch) &&
          hc.up.n == 8192 && hc.up.k == 256 && ld_mixed >= 2048 && dev_->info().arch == "gfx1201") {
        bool launched = false;
        if (hc.up.format == blocks::MatrixFormat::kFP8 && use_prequant_fp8 &&
            hc_norm_fp8_.valid() && hc_norm_sc_.valid()) {
          TS_RETURN_IF_ERROR(blocks::fused_hc_up_mix_prefill(
              s, hc.up, hc_down_.as<uint16_t>(), ld_down_use, nullptr, mixed_out, ld_mixed, T, launched,
              nullptr, nullptr, hc_norm_fp8_.as<uint8_t>(), hc_norm_sc_.as<float>()));
        } else if (hc.up.format == blocks::MatrixFormat::kFP8 && T >= 64 &&
                   hc_norm_fp8_.valid() && hc_norm_sc_.valid()) {
          TS_RETURN_IF_ERROR(blocks::qwen4_silu_scale_fp8_quant_gfx12(
              s, hc_down_.as<uint16_t>(), ld_down_use, T, m_.hc_lowrank, 1.0f / static_cast<float>(m_.hc_count),
              hc_norm_fp8_.as<uint8_t>(), hc_norm_sc_.as<float>()));
          TS_RETURN_IF_ERROR(blocks::fused_hc_up_mix_prefill(
              s, hc.up, hc_down_.as<uint16_t>(), ld_down_use, hc_norm_.as<uint16_t>(), mixed_out, ld_mixed, T,
              launched, hc_norm_fp8_.as<uint8_t>(), hc_norm_sc_.as<float>()));
        } else {
          TS_RETURN_IF_ERROR(blocks::fused_hc_up_mix_prefill(
              s, hc.up, hc_down_.as<uint16_t>(), ld_down_use, hc_norm_.as<uint16_t>(), mixed_out, ld_mixed, T,
              launched));
        }
        if (launched) return Status::ok();
      }
#endif
#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA)
      if (ld_down_use != m_.hc_lowrank) {
        TS_RETURN_IF_ERROR(blocks::qwen4_silu_scale_strided(s, hc_down_.as<uint16_t>(), T, m_.hc_lowrank, ld_down_use,
                                                            1.0f / static_cast<float>(m_.hc_count)));
      } else
#endif
      {
        TS_RETURN_IF_ERROR(blocks::qwen4_silu_scale_inplace(s, hc_down_.as<uint16_t>(), T * m_.hc_lowrank,
                                                            1.0f / static_cast<float>(m_.hc_count)));
      }
#if defined(TWOSTROKE_HAVE_HIP)
      if (packed_hc_ && T == 4096 && hc.up.format == blocks::MatrixFormat::kFP8 && hc.up.n == 8192 &&
          hc.up.k == 256 && ld_mixed >= 2048) {
        return blocks::fp8_hc_up_mix_4096(s, hc.up, hc_down_.as<uint16_t>(), hc_norm_.as<uint16_t>(),
                                          mixed_out, ld_mixed);
      }
#endif
      TS_RETURN_IF_ERROR(run_lin(hc.up, hc_down_.as<uint16_t>(), ld_down_use, hc_up_.data(), DType::kBF16, hc_dim_));
      return blocks::qwen4_hc_mix_streams(s, hc_norm_.as<uint16_t>(), hc_up_.as<uint16_t>(), mixed_out, ld_mixed, T,
                                          m_.hc_count, m_.width);
    };

    bool hc_norm_ready = false;
    auto run_hc_inject = [&](const uint16_t* next_norm, const HcWeights* next) -> Status {
      hc_norm_fp8_ready = false;
#if defined(TWOSTROKE_HAVE_HIP)
      prefetched_hc = nullptr;
#else
      (void)next;
#endif
      if (next_norm) {
        hc_norm_ready = true;
#if defined(TWOSTROKE_HAVE_HIP)
        if (T >= 32 && hc_norm_fp8_.valid() && hc_norm_sc_.valid()) {
          // Skip BF16 hc_norm_ write when the next run_hc_mix is guaranteed to consume hc_norm_fp8_ + hc_norm_sc_
          // for both down/inject (try_launch_fp8_wmma_gfx12) and up+mix (fp8_hc_up_mix_gfx12<true>).
          const bool next_fp8_ready =
              next && next->hc_norm == next_norm && m_.hc_count == 4 && m_.width == 2048 && m_.hc_lowrank == 256 &&
              ld_ >= 2048 && (ld_ & 7) == 0 && dev_->info().arch == "gfx1201" &&
              next->down.format == blocks::MatrixFormat::kFP8 &&
              (next->down_inject.data == nullptr || next->down_inject.format == blocks::MatrixFormat::kFP8) &&
              (next->inject.data == nullptr || next->inject.format == blocks::MatrixFormat::kFP8) &&
              next->up.format == blocks::MatrixFormat::kFP8 && next->up.n == 8192 && next->up.k == 256 &&
              ((reinterpret_cast<uintptr_t>(hyper_.data()) | reinterpret_cast<uintptr_t>(sub_out_.data()) |
                reinterpret_cast<uintptr_t>(next_norm) | reinterpret_cast<uintptr_t>(hc_norm_fp8_.data())) &
               15u) == 0u;
          return blocks::qwen4_hc_inject_rmsnorm(
              s, hyper_.as<uint16_t>(), sub_out_.as<uint16_t>(), ld_, active_inj, active_ld_inj, next_norm,
              next_fp8_ready ? nullptr : hc_norm_.as<uint16_t>(), T, m_.hc_count, m_.width,
              static_cast<float>(m_.rms_eps), 1.0f, nullptr, prefetched_hc, hc_norm_fp8_.as<uint8_t>(),
              hc_norm_sc_.as<float>(), &hc_norm_fp8_ready);
        }
        if (packed_hc_ && T == 1 && next && next->hc_norm == next_norm && next->down_inject.data != nullptr &&
            next->up.format == blocks::MatrixFormat::kFP8 && next->up.n == 8192 && next->up.k == 256 &&
            next->up.data && !(reinterpret_cast<uintptr_t>(next->up.data) & 15u)) {
          return blocks::qwen4_hc_inject_rmsnorm(s, hyper_.as<uint16_t>(), sub_out_.as<uint16_t>(), ld_, active_inj,
                                                 active_ld_inj, next_norm, hc_norm_.as<uint16_t>(), T, m_.hc_count,
                                                 m_.width, static_cast<float>(m_.rms_eps), 1.0f,
                                                 &next->down_inject, prefetched_hc);
        }
#endif
        return blocks::qwen4_hc_inject_rmsnorm(s, hyper_.as<uint16_t>(), sub_out_.as<uint16_t>(), ld_, active_inj,
                                               active_ld_inj, next_norm, hc_norm_.as<uint16_t>(), T, m_.hc_count,
                                               m_.width, static_cast<float>(m_.rms_eps), 1.0f);
      }
      hc_norm_ready = false;
      return blocks::qwen4_hc_inject(s, hyper_.as<uint16_t>(), sub_out_.as<uint16_t>(), ld_, active_inj, active_ld_inj,
                                     T, m_.hc_count, m_.width);
    };

    // Determine QSA sparse-prefill eligibility for this step once before walking layers.
    bool qsa_step_active = false;
    bool qsa_step_update = false;
    int qsa_step_valid_blocks = -1;
    if (qsa_enabled_ && qsa_continuous_) {
      if (a.save_steps && !qsa_can_rollback(a.save_max_steps))
        return invalid_argument("qwen4: verify step exceeds QSA rollback capacity");
      // Every target step writes its own positions. Only a normal single-row prefill may select sparse tiles.
      qsa_step_active = true;
      qsa_step_update = true;
    } else if (qsa_enabled_ && !a.step.decode && !a.save_steps && a.host_row_seq) {
      if (a.step.rows == 1 && a.host_row_npast && a.host_row_ntok) {
        const int seq = a.host_row_seq[0];
        const int npast = a.host_row_npast[0];
        const int ntok = a.host_row_ntok[0];
        const int qsa_min_pos =
#if defined(TWOSTROKE_HAVE_METAL)
            8192;
#else
            0;
#endif
        if (seq >= 0 && seq < static_cast<int>(qsa_valid_pos_.size()) && npast >= 0 && ntok > 0 &&
            (npast + ntok) <= qsa_max_blocks_ * m_.indexer_compress_ratio &&
            (npast + ntok) > qsa_min_pos) {
          const size_t su = static_cast<size_t>(seq);
          if (npast < qsa_valid_pos_[su]) qsa_valid_pos_[su] = 0;
          if (npast == 0 || npast == qsa_valid_pos_[su]) {
            qsa_valid_pos_[su] = npast + ntok;
            qsa_step_active = true;
            qsa_step_update = true;
            qsa_step_valid_blocks = -1;
          } else if (npast > qsa_valid_pos_[su] && (npast + ntok - qsa_valid_pos_[su]) < m_.indexer_budget / 2) {
            qsa_step_active = true;
            qsa_step_update = false;
            qsa_step_valid_blocks = qsa_valid_pos_[su] / m_.indexer_compress_ratio;
          }
        }
      } else {
        for (int r = 0; r < a.step.rows; ++r) {
          const int seq = a.host_row_seq[r];
          if (seq >= 0 && seq < static_cast<int>(qsa_valid_pos_.size())) qsa_valid_pos_[static_cast<size_t>(seq)] = 0;
        }
      }
    }

    // A deferred scoring head still needs the mixer even when logits is null.
    const bool state_only = a.prefill_state_only && !a.logits && !a.save_steps && !a.step.decode;
    const bool trim_final = a.logits && a.step.row_logit && a.step.rows > 0 && a.step.rows < T;
    // Bound in-flight HSA AQL queue depth during long HIP prefills to avoid silent queue stalls on USB4/RDNA4.
    auto finish_layer = [&](size_t l) -> Status {
      if (is_hip_ && !a.step.decode && !a.save_steps && ((l + 1) % 20 == 0))
        return s.synchronize();
      return Status::ok();
    };

    // 2. Walk layers.
    for (size_t l = 0; l < m_.layers.size(); ++l) {
      const Qwen4Layer& ly = m_.layers[l];

      // Optional PLE block (layer 1 in Qwen4-35B-A3B).
      if (ly.ple.present && m_.ngram_table) {
        hc_norm_ready = false;
        hc_norm_fp8_ready = false;
        TS_RETURN_IF_ERROR(run_lin(ly.ple.key_proj, ple_emb_.as<uint16_t>(), m_.ple_embed_dim, ple_key_.data(),
                                   DType::kBF16, hc_dim_));
        TS_RETURN_IF_ERROR(blocks::qwen4_grouped_rmsnorm(s, ple_key_.as<uint16_t>(), ly.ple.norm_key,
                                                         ple_key_.as<uint16_t>(), T, m_.hc_count, m_.width,
                                                         static_cast<float>(m_.rms_eps), 1.0f));
        TS_RETURN_IF_ERROR(run_lin(ly.ple.value_proj, ple_emb_.as<uint16_t>(), m_.ple_embed_dim, h_.data(),
                                   DType::kBF16, ld_));
        TS_RETURN_IF_ERROR(blocks::qwen4_grouped_rmsnorm(s, hyper_.as<uint16_t>(), ly.ple.norm_query,
                                                         ple_qnorm_.as<uint16_t>(), T, m_.hc_count, m_.width,
                                                         static_cast<float>(m_.rms_eps), 1.0f));
        TS_RETURN_IF_ERROR(blocks::qwen4_ple_gate(s, ple_key_.as<uint16_t>(), ple_qnorm_.as<uint16_t>(),
                                                  h_.as<uint16_t>(), ld_, ple_gv_.as<uint16_t>(), T, m_.hc_count,
                                                  m_.width));
        TS_RETURN_IF_ERROR(blocks::qwen4_grouped_rmsnorm(s, ple_gv_.as<uint16_t>(), ly.ple.norm_conv,
                                                         ple_gv_norm_.as<uint16_t>(), T, m_.hc_count, m_.width,
                                                         static_cast<float>(m_.rms_eps), 1.0f));
        TS_RETURN_IF_ERROR(blocks::qwen4_ple_dilated_conv_add(
            s, ple_gv_norm_.as<uint16_t>(), ple_gv_.as<uint16_t>(), ly.ple.conv1d, a.fixed.data,
            m_.state.fixed.bytes_per_seq, ly.ple.state_offset, hyper_.as<uint16_t>(), a.step, a.seqs, hc_dim_,
            m_.ple_conv_kernel, m_.ple_conv_dilation, a.save_steps, a.save_step_stride, a.save_max_steps));
      }

      // 2a. Attention Hyper-Connection + GDN or Full Attention + Inject.
      // MTP consumes hyper_ after the last MLP. Otherwise the final KV or GDN update is sufficient.
      const bool last_state = state_only && !m_.mtp.present && l + 1 == m_.layers.size();
      TS_RETURN_IF_ERROR(run_hc_mix(ly.attn_hc, h_.as<uint16_t>(), ld_, !last_state, hc_norm_ready));
      bool attn_hc_fused = false;
      bool mlp_hc_fused = false;
#if defined(TWOSTROKE_HAVE_HIP)
      auto try_fused_out_hc = [&](const blocks::MatrixDesc& out_w) -> Status {
        if ((T == 1 || T == 4) && (dev_->info().arch == "gfx1201" || dev_->info().arch == "gfx1151") &&
            blocks::can_fuse(blocks::FusionOp::kOutHcInjectRmsnorm, out_w, arch) &&
            out_w.n == 2048 && out_w.k == 4096 &&
            ly.mlp_hc.hc_norm != nullptr && active_inj != nullptr && active_ld_inj >= 4 &&
            m_.hc_count == 4 && m_.width == 2048) {
          blocks::Fp8Args out_fa;
          out_fa.w = out_w;
          out_fa.x = att_.as<uint16_t>();
          out_fa.ldx = ld_att_;
          out_fa.tokens = T;
          out_fa.y = sub_out_.data();
          out_fa.y_type = DType::kBF16;
          out_fa.ldy = ld_;
          if (T == 1 && packed_hc_ && ly.mlp_hc.down_inject.data != nullptr &&
              blocks::can_fuse_pair(blocks::FusionOp::kOutHcInjectMix, out_w, ly.mlp_hc.down_inject, arch) &&
              blocks::can_fuse_pair(blocks::FusionOp::kOutHcInjectMix, out_w, ly.mlp_hc.up, arch) &&
              ly.mlp_hc.up.n == 8192 && ly.mlp_hc.up.k == 256) {
            blocks::Fp8Args mlp_down;
            mlp_down.w = ly.mlp_hc.down_inject;
            mlp_down.x = hc_norm_.as<uint16_t>();
            mlp_down.ldx = hc_dim_;
            mlp_down.tokens = 1;
            mlp_down.y = hc_down_.data();
            mlp_down.y_type = DType::kBF16;
            mlp_down.ldy = ld_lowrank_;
            TS_RETURN_IF_ERROR(blocks::fused_out_hc_inject_mix(
                s, out_fa, hyper_.as<uint16_t>(), active_inj, ly.mlp_hc.hc_norm,
                hc_norm_.as<uint16_t>(), static_cast<float>(m_.rms_eps), 1.0f,
                mlp_down, ly.mlp_hc.up, h_.as<uint16_t>(), ld_, mlp_hc_fused));
            if (mlp_hc_fused) attn_hc_fused = true;
          }
          if (!mlp_hc_fused) {
            TS_RETURN_IF_ERROR(blocks::fused_out_hc_inject_rmsnorm(
                s, out_fa, hyper_.as<uint16_t>(), active_inj, ly.mlp_hc.hc_norm,
                hc_norm_.as<uint16_t>(), static_cast<float>(m_.rms_eps), 1.0f, attn_hc_fused, active_ld_inj));
          }
        }
        return Status::ok();
      };
#endif
      if (ly.is_linear) {
        uint16_t* gdn_z_ptr = gdn_z_.as<uint16_t>();
        int gdn_z_ld = ld_gdn_v_;
        bool projected = false;
        if (ly.in_proj_qkvz.data) {
#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA)
          const bool fuse = (T == 1 && (fuse_gdn_proj_ & 1)) || (T == 3 && (fuse_gdn_proj_ & 2));
          if (fuse && ly.in_proj_ab.data &&
              blocks::can_fuse(blocks::FusionOp::kGdnProj, ly.in_proj_qkvz, arch)) {
            blocks::Fp8Args qkvz;
            qkvz.w = ly.in_proj_qkvz;
            qkvz.x = h_.as<uint16_t>();
            qkvz.ldx = ld_;
            qkvz.tokens = T;
            qkvz.y = gdn_qkv_.data();
            qkvz.ldy = ld_gdn_qkv_;
            TS_RETURN_IF_ERROR(blocks::fused_gdn_proj(s, qkvz, ly.in_proj_ab, gdn_a_.as<uint16_t>(),
                                                      ld_gdn_ab_, projected));
          }
#endif
#if defined(TWOSTROKE_HAVE_HIP)
          if (!projected && T == 4 && (dev_->info().arch == "gfx1201" || dev_->info().arch == "gfx1151") &&
              ly.in_proj_ab.data &&
              blocks::can_fuse(blocks::FusionOp::kBf16PairedGemv, ly.in_proj_qkvz, arch)) {
            blocks::Fp8Args qkvz;
            qkvz.w = ly.in_proj_qkvz;
            qkvz.x = h_.as<uint16_t>();
            qkvz.ldx = ld_;
            qkvz.tokens = T;
            qkvz.y = gdn_qkv_.data();
            qkvz.y_type = DType::kBF16;
            qkvz.ldy = ld_gdn_qkv_;
            TS_RETURN_IF_ERROR(blocks::fused_bf16_paired_gemv(s, qkvz, ly.in_proj_ab, gdn_a_.as<uint16_t>(),
                                                              ld_gdn_ab_, projected));
          }
#endif
          if (!projected) {
            TS_RETURN_IF_ERROR(
                run_lin(ly.in_proj_qkvz, h_.as<uint16_t>(), ld_, gdn_qkv_.data(), DType::kBF16, ld_gdn_qkv_, &hc_up_));
          }
          gdn_z_ptr = gdn_qkv_.as<uint16_t>() + m_.gdn.qkv_dim();
          gdn_z_ld = ld_gdn_qkv_;
        } else {
          TS_RETURN_IF_ERROR(
              run_lin(ly.in_proj_qkv, h_.as<uint16_t>(), ld_, gdn_qkv_.data(), DType::kBF16, ld_gdn_qkv_));
          TS_RETURN_IF_ERROR(run_lin(ly.in_proj_z, h_.as<uint16_t>(), ld_, gdn_z_.data(), DType::kBF16, ld_gdn_v_));
        }
        uint16_t* gdn_b_ptr = gdn_b_.as<uint16_t>();
        if (ly.in_proj_ab.data) {
          if (!projected) {
            TS_RETURN_IF_ERROR(
                run_lin(ly.in_proj_ab, h_.as<uint16_t>(), ld_, gdn_a_.data(), DType::kBF16, ld_gdn_ab_));
          }
          gdn_b_ptr = gdn_a_.as<uint16_t>() + m_.gdn.v_heads;
        } else {
          TS_RETURN_IF_ERROR(run_lin(ly.in_proj_a, h_.as<uint16_t>(), ld_, gdn_a_.data(), DType::kBF16, ld_gdn_ab_));
          TS_RETURN_IF_ERROR(run_lin(ly.in_proj_b, h_.as<uint16_t>(), ld_, gdn_b_.data(), DType::kBF16, ld_gdn_ab_));
        }

        blocks::GdnArgs ga;
        ga.shape = m_.gdn;
        ga.step = a.step;
        ga.seqs = a.seqs;
        ga.fixed_data = a.fixed.data;
        ga.fixed_stride = m_.state.fixed.bytes_per_seq;
        ga.layer_state_offset = static_cast<size_t>(ly.sub_index) * m_.gdn.layer_state_bytes();
        ga.save_steps = a.save_steps;
        ga.save_step_stride = a.save_step_stride;
        ga.save_max_steps = a.save_max_steps;
        ga.conv_weight = ly.conv_weight;
        ga.a_log_bf16 = ly.a_log_bf16; ga.a_log = ly.a_log_f32;
        ga.dt_bias = ly.dt_bias_bf16; ga.dt_bias_f32 = ly.dt_bias_f32;
        ga.norm_weight = ly.gdn_norm_bf16; ga.norm_weight_f32 = ly.gdn_norm_f32;
        ga.qkv = gdn_qkv_.as<uint16_t>(); ga.qkv_ld = ld_gdn_qkv_;
        ga.z = gdn_z_ptr; ga.z_ld = gdn_z_ld;
        ga.a = gdn_a_.as<uint16_t>(); ga.a_ld = ld_gdn_ab_;
        ga.b = gdn_b_ptr; ga.b_ld = ld_gdn_ab_;
        ga.out = att_.as<uint16_t>(); ga.out_ld = ld_att_;
        bool out_projected = false;
#if defined(TWOSTROKE_HAVE_HIP)
        if (T == 1 && a.step.decode)
          TS_RETURN_IF_ERROR(blocks::try_gdn_prefetch(s, ga, ly.out_proj, sub_out_.as<uint16_t>(), ld_, out_projected));
#endif
        if (!out_projected) {
          TS_RETURN_IF_ERROR(blocks::gdn_forward(s, ga).with_context("qwen4 gdn"));
          if (last_state) return finish_layer(l);
#if defined(TWOSTROKE_HAVE_HIP)
          TS_RETURN_IF_ERROR(try_fused_out_hc(ly.out_proj));
#endif
          if (!attn_hc_fused) {
            TS_RETURN_IF_ERROR(run_lin(ly.out_proj, att_.as<uint16_t>(), ld_att_, sub_out_.data(), DType::kBF16, ld_, &hc_up_));
          }
        }
      } else {
        uint16_t* qkv = qkv_.as<uint16_t>();
        const int q_out = ly.q.n;
        const int q_dim = m_.attention.out_width();
        if (ly.qkv.data && !last_state) {
          TS_RETURN_IF_ERROR(run_lin(ly.qkv, h_.as<uint16_t>(), ld_, qkv, DType::kBF16, ld_qkv_, &hc_up_));
        } else {
          if (!last_state) TS_RETURN_IF_ERROR(run_lin(ly.q, h_.as<uint16_t>(), ld_, qkv, DType::kBF16, ld_qkv_));
          TS_RETURN_IF_ERROR(run_lin(ly.k, h_.as<uint16_t>(), ld_, qkv + q_out, DType::kBF16, ld_qkv_));
          TS_RETURN_IF_ERROR(run_lin(ly.v, h_.as<uint16_t>(), ld_, qkv + q_out + ly.k.n, DType::kBF16, ld_qkv_));
        }

        lm::AttentionArgs at;
        at.step = a.step; at.seqs = a.seqs; at.kv = a.kv; at.kv_layer = ly.sub_index;
        at.q_gain = ly.q_norm; at.k_gain = ly.k_norm;
        at.qkv = qkv; at.qkv_ld = ld_qkv_; at.k_off = q_out; at.v_off = q_out + ly.k.n;
        at.out = att_.as<uint16_t>(); at.out_ld = ld_att_;
        if (qsa_step_active && ly.has_indexer && ly.indexer_layer_idx >= 0) {
          TS_RETURN_IF_ERROR(run_lin(ly.indexer_qk, h_.as<uint16_t>(), ld_, qsa_qk_.data(), DType::kBF16, ld_qsa_qk_));
          at.qsa.qk = qsa_qk_.as<uint16_t>();
          at.qsa.qk_ld = ld_qsa_qk_;
          at.qsa.q_gain = ly.indexer_q_norm;
          at.qsa.k_gain = ly.indexer_k_norm;
          at.qsa.k_cache = qsa_k_cache_.as<uint16_t>() + static_cast<size_t>(ly.indexer_layer_idx) * qsa_layer_k_elems_;
          at.qsa.k_ring = qsa_k_ring_.as<float>() + static_cast<size_t>(ly.indexer_layer_idx) * qsa_layer_ring_elems_;
          at.qsa.max_blocks = qsa_max_blocks_;
          at.qsa.n_heads = m_.indexer_n_heads;
          at.qsa.head_dim = m_.indexer_head_dim;
          at.qsa.compress_ratio = m_.indexer_compress_ratio;
          at.qsa.budget = m_.indexer_budget;
          at.qsa.valid_blocks = qsa_step_valid_blocks;
          at.qsa.update_cache = qsa_step_update;
          if (qsa_continuous_) {
            at.qsa.ring_size = kQsaContinuousRing;
            at.qsa.budget = qsa_selection_budget(m_.indexer_budget, limits_.max_context, a.step.rows,
                                                 a.save_steps != nullptr);
          }
          at.qsa.tile_scratch = qsa_tile_scratch_.as<int32_t>();
          at.qsa.tile_scratch_ints = qsa_tile_scratch_ints_;
        }
        at.kv_write_only = last_state;
#if defined(TWOSTROKE_HAVE_HIP)
        blocks::AttnPrefetch prefetch{ly.o.data};
        if (prefetch_attn_ && T == 1 && a.step.decode && a.step.rows == 1 && !a.save_steps &&
            a.kv.codec == blocks::kKvTurboQuant && ly.o.format == blocks::MatrixFormat::kFP8 &&
            ly.o.n == 2048 && ly.o.k == 4096 && ly.o.data && ly.o.scales && ld_att_ >= 4096 &&
            !(ld_att_ & 7) && ld_ >= 2048 && !(reinterpret_cast<uintptr_t>(at.out) & 15u)) {
          TS_RETURN_IF_ERROR(blocks::check_matrix(ly.o, "attention output projection"));
          at.prefetch = &prefetch;
        }
#endif
        TS_RETURN_IF_ERROR(attention_->run(s, at).with_context("qwen4 attn"));
        if (last_state) return finish_layer(l);
        // Sigmoid output gate (apply_silu_gate applies y *= sigmoid(gate)).
        TS_RETURN_IF_ERROR(blocks::apply_silu_gate(s, att_.as<uint16_t>(), ld_att_, qkv + q_dim, ld_qkv_, T, q_dim));
#if defined(TWOSTROKE_HAVE_HIP)
        if (prefetch.launched) {
          blocks::Fp8Args proj;
          proj.w = ly.o;
          proj.x = at.out;
          proj.ldx = ld_att_;
          proj.tokens = 1;
          proj.y = sub_out_.data();
          proj.ldy = ld_;
          proj.output_prefetched = true;
          TS_RETURN_IF_ERROR(blocks::fp8_gemv(s, proj));
        } else
#endif
        {
#if defined(TWOSTROKE_HAVE_HIP)
          TS_RETURN_IF_ERROR(try_fused_out_hc(ly.o));
#endif
          if (!attn_hc_fused) {
            TS_RETURN_IF_ERROR(run_lin(ly.o, att_.as<uint16_t>(), ld_att_, sub_out_.data(), DType::kBF16, ld_, &hc_up_));
          }
        }
      }
      if (attn_hc_fused) {
        hc_norm_ready = true;
        hc_norm_fp8_ready = false;
#if defined(TWOSTROKE_HAVE_HIP)
        prefetched_hc = nullptr;
#endif
      } else {
        TS_RETURN_IF_ERROR(run_hc_inject(ly.mlp_hc.hc_norm, &ly.mlp_hc));
      }

      // 2b. MLP Hyper-Connection + Sparse MoE + Shared Expert + Inject.
      if (mlp_hc_fused) {
        active_inj = hc_down_.as<uint16_t>() + m_.hc_lowrank;
        active_ld_inj = ld_lowrank_;
      } else {
        TS_RETURN_IF_ERROR(run_hc_mix(ly.mlp_hc, h_.as<uint16_t>(), ld_, true, hc_norm_ready));
      }

      // Shared expert MLP + shared expert gate + router.
      blocks::SwigluArgs sg;
      sg.gate = ly.shared_gate; sg.up = ly.shared_up;
      sg.h = h_.as<uint16_t>(); sg.ldh = ld_; sg.tokens = T;
      sg.y = shared_mlp_.as<uint16_t>(); sg.ldy = ld_shared_ffn_;
      const bool shared_step = (T == 1 && fuse_shared_gate_router_) || (T == 3 && fuse_shared_gate_router_t3_) ||
                               (T == 4 && fuse_shared_gate_router_t4_);
      const bool joint = shared_step && !(ld_ & 7) && ld_router_ >= 257 &&
#if defined(TWOSTROKE_HAVE_METAL)
                         sg.gate.scales && sg.up.scales && sg.ldh >= 2048 && !(sg.ldh & 15) && sg.ldy >= 512 &&
                         !((reinterpret_cast<uintptr_t>(sg.h) | reinterpret_cast<uintptr_t>(sg.gate.data) |
                            reinterpret_cast<uintptr_t>(sg.up.data) | reinterpret_cast<uintptr_t>(ly.router_sgate.data)) & 15u) &&
#endif
                         blocks::can_fuse_pair(blocks::FusionOp::kSharedGateRouter, sg.gate, sg.up, arch) &&
                         sg.gate.n == 512 && sg.gate.k == 2048 &&
                         sg.up.n == 512 && sg.up.k == 2048 && ly.router_sgate.data &&
                         ly.router_sgate.format == blocks::MatrixFormat::kBF16 && ly.router_sgate.n == 257 &&
                         ly.router_sgate.k == 2048;
      const bool fuse = fuse_router_down_ && blocks::fp8_router_down_tokens(T, arch) &&
                        blocks::can_fuse(blocks::FusionOp::kRouterDown, ly.shared_down, arch) &&
                        ly.shared_down.n == 2048 && ly.shared_down.k == 512;
      bool sh_rtr_down_fused = false;
#if defined(TWOSTROKE_HAVE_HIP)
      if ((T == 1 || T == 4) && (dev_->info().arch == "gfx1201" || dev_->info().arch == "gfx1151") && joint && fuse &&
          blocks::can_fuse_pair(blocks::FusionOp::kSharedGateRouterDown, sg.gate, ly.shared_down, arch) &&
          ly.gate_up.format != blocks::MoeExpertFormat::kNVFP4) {
        blocks::Fp8Args glu;
        glu.w = sg.gate;
        glu.w_up = sg.up;
        glu.glu = true;
        glu.x = sg.h;
        glu.ldx = sg.ldh;
        glu.tokens = sg.tokens;
        glu.y = sg.y;
        glu.ldy = sg.ldy;
        blocks::Fp8Args down;
        down.w = ly.shared_down;
        down.tokens = T;
        down.x = shared_mlp_.as<uint16_t>();
        down.ldx = ld_shared_ffn_;
        down.y = shared_out_.data();
        down.ldy = ld_;
        TS_RETURN_IF_ERROR(blocks::fused_shared_gate_router_down(
            s, glu, static_cast<const uint16_t*>(ly.router_sgate.data),
            router_logits_.as<uint16_t>(), ld_router_, down,
            topk_ids_.as<int32_t>(), topk_weights_.as<float>(),
            m_.norm_topk_prob, sh_rtr_down_fused));
      }
#endif
      if (!sh_rtr_down_fused) {
#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA) || defined(TWOSTROKE_HAVE_METAL)
        if (joint) {
          blocks::Fp8Args glu;
          glu.w = sg.gate;
          glu.w_up = sg.up;
          glu.glu = true;
          glu.x = sg.h;
          glu.ldx = sg.ldh;
          glu.tokens = sg.tokens;
          glu.y = sg.y;
          glu.ldy = sg.ldy;
          TS_RETURN_IF_ERROR(blocks::fp8_shared_gate_router(s, glu, static_cast<const uint16_t*>(ly.router_sgate.data),
                                                           router_logits_.as<uint16_t>(), ld_router_));
        } else
#endif
        {
          TS_RETURN_IF_ERROR(blocks::swiglu(s, sg).with_context("qwen4 shared swiglu"));
        }
      }
      if (!fuse) {
        TS_RETURN_IF_ERROR(run_lin(ly.shared_down, shared_mlp_.as<uint16_t>(), ld_shared_ffn_, shared_out_.data(),
                                   DType::kBF16, ld_, &hc_up_));
      }

      const uint16_t* sgate_ptr = shared_gate_.as<uint16_t>();
      int sgate_ld = ld_sgate_;
      if (ly.router_sgate.data) {
        if (!joint) {
          const bool router_prefill_gfx12 =
#if defined(TWOSTROKE_HAVE_HIP)
              (T >= 64 && ly.router_sgate.n == 257 && ly.router_sgate.k == 2048 &&
               dev_->info().arch.rfind("gfx12", 0) == 0);
#else
              false;
#endif
          if ((T <= 8 || router_prefill_gfx12) && ly.router_sgate.format == blocks::MatrixFormat::kBF16 &&
              (ly.router_sgate.k & 7) == 0 && (ld_ & 7) == 0) {
            TS_RETURN_IF_ERROR(blocks::qwen4_router_sgate_bf16(
                s, static_cast<const uint16_t*>(ly.router_sgate.data), h_.as<uint16_t>(), ld_,
                router_logits_.as<uint16_t>(), ld_router_, T, ly.router_sgate.n, ly.router_sgate.k));
          } else {
            TS_RETURN_IF_ERROR(
                run_lin(ly.router_sgate, h_.as<uint16_t>(), ld_, router_logits_.data(), DType::kBF16, ld_router_));
          }
        }
        sgate_ptr = router_logits_.as<uint16_t>() + m_.num_experts;
        sgate_ld = ld_router_;
      } else {
        TS_RETURN_IF_ERROR(
            run_lin(ly.shared_exp_gate, h_.as<uint16_t>(), ld_, shared_gate_.data(), DType::kBF16, ld_sgate_));
        TS_RETURN_IF_ERROR(run_lin(ly.router, h_.as<uint16_t>(), ld_, router_logits_.data(), DType::kBF16, ld_router_));
      }

      // Sparse MoE top-k + gate_up_silu + down_combine.
      bool gate_done = false;
#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA)
      float* clear_accum = nullptr;
#endif
      if (!sh_rtr_down_fused) {
#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA)
        if (fuse) {
#if defined(TWOSTROKE_HAVE_CUDA)
          if (dev_->info().arch == "sm_120" && T == 3 && ly.gate_up.format == blocks::MoeExpertFormat::kNVFP4 &&
              ly.down.format == blocks::MoeExpertFormat::kNVFP4 && ly.down.k == 512 && ly.down.n == 2048 &&
              ly.down.num_experts == 256 && moe_down_accum_.size() >= 3 * 2048 * sizeof(float) &&
              !(reinterpret_cast<uintptr_t>(moe_scratch_.down_accum) & 15u))
            clear_accum = moe_scratch_.down_accum;
#endif
          blocks::Fp8Args down;
          down.w = ly.shared_down;
          down.tokens = T;
          down.x = shared_mlp_.as<uint16_t>();
          down.ldx = ld_shared_ffn_;
          down.y = shared_out_.data();
          down.ldy = ld_;
#if defined(TWOSTROKE_HAVE_HIP)
          if (down.w.format == blocks::MatrixFormat::kFP8 &&
              T == 4 && m_.moe_ffn == 512 && a.save_steps && a.save_max_steps == 3 && !a.step.decode && a.step.rows == 1) {
            TS_RETURN_IF_ERROR(blocks::try_moe_verify_router_gate(
                s, down, router_logits_.as<uint16_t>(), ld_router_, topk_ids_.as<int32_t>(), topk_weights_.as<float>(),
                m_.norm_topk_prob, h_.as<uint16_t>(), ld_, ly.gate_up, moe_act_.as<uint16_t>(), moe_scratch_, gate_done));
          }
          // HC injection has consumed sub_out_. The next writer is moe_down_combine on this stream.
          if (down.w.format == blocks::MatrixFormat::kFP8 &&
              T == 1 && ld_ >= 2048 && !(ld_ & 7) && sub_out_.size() >= 2048 * sizeof(uint16_t)) {
            TS_RETURN_IF_ERROR(blocks::try_moe_router_gate(
                s, down, router_logits_.as<uint16_t>(), ld_router_, topk_ids_.as<int32_t>(), topk_weights_.as<float>(),
                m_.norm_topk_prob, h_.as<uint16_t>(), ly.gate_up, moe_act_.as<uint16_t>(), sub_out_.as<uint16_t>(),
                gate_done));
          }
#endif
          if (!gate_done) {
            TS_RETURN_IF_ERROR(blocks::fp8_router_down(s, down, router_logits_.as<uint16_t>(), ld_router_,
                                                       topk_ids_.as<int32_t>(), topk_weights_.as<float>(),
                                                       m_.norm_topk_prob, clear_accum));
          }
        } else
#endif
        {
          TS_RETURN_IF_ERROR(blocks::moe_topk(s, router_logits_.as<uint16_t>(), ld_router_, topk_ids_.as<int32_t>(),
                                                    topk_weights_.as<float>(), T, m_.num_experts, m_.top_k,
                                                    m_.norm_topk_prob));
        }
      }
      const uint16_t* next_norm = nullptr;
      if (l + 1 < m_.layers.size()) {
        if (!m_.layers[l + 1].ple.present) next_norm = m_.layers[l + 1].attn_hc.hc_norm;
      } else if (!trim_final && !state_only) {
        next_norm = m_.final_mixer.hc_norm;
      }
#if defined(TWOSTROKE_HAVE_CUDA)
      bool deferred_finalize = false;
#endif
      bool octane_hc_fused = false;
      if (!gate_done && ly.gate_up.format == blocks::MoeExpertFormat::kOctane &&
          ly.down.format == blocks::MoeExpertFormat::kOctane) {
#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA)
        blocks::OctaneHcInjectArgs hc_inj{};
        const blocks::OctaneHcInjectArgs* hc_inj_ptr = nullptr;
        const bool t1_hc_fuse =
#if defined(TWOSTROKE_HAVE_HIP)
            (T == 1 && dev_->info().arch.rfind("gfx12", 0) == 0 && m_.top_k <= 32 &&
             ly.gate_up.k == 2048 && ly.gate_up.n <= 2048 && (ly.gate_up.n & (ly.gate_up.n - 1)) == 0 &&
             ly.down.k <= 2048 && (ly.down.k & (ly.down.k - 1)) == 0);
#elif defined(TWOSTROKE_HAVE_CUDA)
            (T == 1 && m_.top_k <= 32 &&
             ly.gate_up.k == 2048 && ly.gate_up.n <= 2048 && (ly.gate_up.n & (ly.gate_up.n - 1)) == 0 &&
             ly.down.k <= 2048 && (ly.down.k & (ly.down.k - 1)) == 0);
#else
            false;
#endif
        if (((T >= 2 && T <= 8) || t1_hc_fuse) && next_norm != nullptr && m_.hc_count == 4 && m_.width == 2048 &&
            ly.down.n == 2048 &&
            active_inj != nullptr && active_ld_inj >= 4 && hyper_.valid() && hc_norm_.valid() &&
            ((reinterpret_cast<uintptr_t>(hyper_.data()) | reinterpret_cast<uintptr_t>(next_norm) |
              reinterpret_cast<uintptr_t>(hc_norm_.data())) & 15u) == 0u &&
            (!shared_out_.valid() ||
             ((reinterpret_cast<uintptr_t>(shared_out_.data()) & 15u) == 0u && (ld_ & 7) == 0))) {
          hc_inj.hyper = hyper_.as<uint16_t>();
          hc_inj.inject_logits = active_inj;
          hc_inj.ld_inj = active_ld_inj;
          hc_inj.next_gain = next_norm;
          hc_inj.hc_norm_out = hc_norm_.as<uint16_t>();
          hc_inj.eps = static_cast<float>(m_.rms_eps);
          hc_inj.gain_bias = 1.0f;
          hc_inj_ptr = &hc_inj;
          octane_hc_fused = true;
        }
        TS_RETURN_IF_ERROR(blocks::octane_moe_ffn(
            s, h_.as<uint16_t>(), ld_, ly.gate_up, ly.down, topk_ids_.as<int32_t>(), topk_weights_.as<float>(),
            shared_out_.as<uint16_t>(), ld_, sgate_ptr, sgate_ld, sub_out_.as<uint16_t>(), ld_, T, m_.top_k,
            hc_inj_ptr));
#else
        TS_RETURN_IF_ERROR(blocks::octane_moe_ffn(
            s, h_.as<uint16_t>(), ld_, ly.gate_up, ly.down, topk_ids_.as<int32_t>(), topk_weights_.as<float>(),
            shared_out_.as<uint16_t>(), ld_, sgate_ptr, sgate_ld, sub_out_.as<uint16_t>(), ld_, T, m_.top_k));
#endif
      } else {
        if (!gate_done) {
          TS_RETURN_IF_ERROR(blocks::moe_gate_up_silu(s, h_.as<uint16_t>(), ld_, ly.gate_up, topk_ids_.as<int32_t>(),
                                                    moe_act_.as<uint16_t>(), T, m_.top_k, &moe_scratch_));
        }
#if defined(TWOSTROKE_HAVE_CUDA)
        const bool request_finalize =
            dev_->info().arch == "sm_120" && T == 3 && next_norm && m_.hc_count == 4 && m_.width == 2048 &&
            active_inj && active_ld_inj >= 4 && hyper_.valid() && hc_norm_.valid() && sub_out_.valid() &&
            shared_out_.valid() && moe_scratch_.down_accum && sgate_ptr && sgate_ld > 0 &&
            !((reinterpret_cast<uintptr_t>(active_inj) | reinterpret_cast<uintptr_t>(sgate_ptr)) & 1u) &&
            hyper_.size() >= 3 * 4 * 2048 * sizeof(uint16_t) && hc_norm_.size() >= 3 * 4 * 2048 * sizeof(uint16_t) &&
            shared_out_.size() >= 3 * static_cast<size_t>(ld_) * sizeof(uint16_t) &&
            moe_down_accum_.size() >= 3 * 2048 * sizeof(float) &&
            !((reinterpret_cast<uintptr_t>(next_norm) | reinterpret_cast<uintptr_t>(hyper_.data()) |
               reinterpret_cast<uintptr_t>(hc_norm_.data())) & 15u);
#endif
        TS_RETURN_IF_ERROR(blocks::moe_down_combine(
            s, moe_act_.as<uint16_t>(), ly.down, topk_ids_.as<int32_t>(), topk_weights_.as<float>(),
            shared_out_.as<uint16_t>(), ld_, sgate_ptr, sgate_ld, sub_out_.as<uint16_t>(), ld_, T, m_.top_k,
#if defined(TWOSTROKE_HAVE_CUDA)
            &moe_scratch_, request_finalize ? &deferred_finalize : nullptr, clear_accum));
#else
            &moe_scratch_));
#endif
      }
#if defined(TWOSTROKE_HAVE_CUDA)
      if (deferred_finalize) {
        TS_RETURN_IF_ERROR(blocks::qwen4_moe_finalize_hc(
            s, hyper_.as<uint16_t>(), shared_out_.as<uint16_t>(), ld_, active_inj, active_ld_inj, next_norm,
            hc_norm_.as<uint16_t>(), static_cast<float>(m_.rms_eps), moe_scratch_.down_accum, sgate_ptr, sgate_ld));
        hc_norm_ready = true;
      } else
#endif
      if (octane_hc_fused) {
        hc_norm_ready = true;
        hc_norm_fp8_ready = false;
#if defined(TWOSTROKE_HAVE_HIP)
        prefetched_hc = nullptr;
#endif
      } else {
        const HcWeights* next = nullptr;
        if (next_norm) {
          if (l + 1 < m_.layers.size()) {
            if (!(state_only && !m_.mtp.present && l + 2 == m_.layers.size())) next = &m_.layers[l + 1].attn_hc;
          } else {
            next = &m_.final_mixer;
          }
        }
        TS_RETURN_IF_ERROR(run_hc_inject(next_norm, next));
      }
      TS_RETURN_IF_ERROR(finish_layer(l));
    }
    if (state_only) return Status::ok();

    // 3. Final hyper_connection_mixer -> lm_head.
    // Prompt tail trimming: when logits are requested for a strict subset of rows (e.g. final prefill chunk),
    // gather only those rows of hyper_ before running final_mixer instead of mixing all T tokens.
    if (trim_final) {
      const int B = a.step.rows;
      if (B > limits_.max_rows) return invalid_argument("qwen4: head of %d rows", B);
#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA)
      TS_RETURN_IF_ERROR(blocks::qwen4_gather_grouped_rmsnorm(
          s, hyper_.as<uint16_t>(), a.step.row_logit, limits_.max_tokens, m_.final_mixer.hc_norm,
          hc_norm_.as<uint16_t>(), B, m_.hc_count, m_.width, static_cast<float>(m_.rms_eps), 1.0f));
#else
      TS_RETURN_IF_ERROR(blocks::qwen4_gather_bf16_rows(s, hyper_.as<uint16_t>(), a.step.row_logit,
                                                        hc_up_.as<uint16_t>(), B, hc_dim_, limits_.max_tokens));
      TS_RETURN_IF_ERROR(blocks::qwen4_grouped_rmsnorm(s, hc_up_.as<uint16_t>(), m_.final_mixer.hc_norm,
                                                       hc_norm_.as<uint16_t>(), B, m_.hc_count, m_.width,
                                                       static_cast<float>(m_.rms_eps), 1.0f));
#endif
      blocks::LinearArgs ld_args;
      ld_args.w = m_.final_mixer.down;
      ld_args.x = hc_norm_.as<uint16_t>();
      ld_args.ldx = hc_dim_;
      ld_args.tokens = B;
      ld_args.y = hc_down_.data();
      ld_args.y_type = DType::kBF16;
      ld_args.ldy = m_.hc_lowrank;
      ld_args.residual = nullptr;
      TS_RETURN_IF_ERROR(blocks::linear(s, ld_args));
      bool final_up_mix_fused = false;
      if (B <= 8 && m_.hc_lowrank <= 512 &&
          blocks::can_fuse(blocks::FusionOp::kHcSiluUpMix, m_.final_mixer.up, arch)) {
        TS_RETURN_IF_ERROR(blocks::fused_hc_silu_up_mix(s, hc_norm_.as<uint16_t>(), hc_down_.as<uint16_t>(),
                                                        m_.hc_lowrank, m_.final_mixer.up, head_h_.as<uint16_t>(),
                                                        ld_, B, m_.hc_count, m_.width, m_.hc_lowrank,
                                                        final_up_mix_fused));
      }
      if (!final_up_mix_fused) {
        TS_RETURN_IF_ERROR(blocks::qwen4_silu_scale_inplace(s, hc_down_.as<uint16_t>(), B * m_.hc_lowrank,
                                                            1.0f / static_cast<float>(m_.hc_count)));
        blocks::LinearArgs lu_args;
        lu_args.w = m_.final_mixer.up;
        lu_args.x = hc_down_.as<uint16_t>();
        lu_args.ldx = m_.hc_lowrank;
        lu_args.tokens = B;
        lu_args.y = hc_up_.data();
        lu_args.y_type = DType::kBF16;
        lu_args.ldy = hc_dim_;
        lu_args.residual = nullptr;
        TS_RETURN_IF_ERROR(blocks::linear(s, lu_args));
        TS_RETURN_IF_ERROR(blocks::qwen4_hc_mix_streams(s, hc_norm_.as<uint16_t>(), hc_up_.as<uint16_t>(),
                                                        head_h_.as<uint16_t>(), ld_, B, m_.hc_count, m_.width));
      }
      blocks::LinearArgs la;
      la.w = m_.head;
      la.w.n = m_.head_rows;
      if (la.w.num_segments == 1) la.w.segments[0].row_end = m_.head_rows;
      la.x = head_h_.as<uint16_t>();
      la.ldx = ld_;
      la.tokens = B;
      la.y = a.logits;
      la.y_type = DType::kF32;
      la.ldy = ld_logits_;
      la.residual = nullptr;
      TS_RETURN_IF_ERROR(blocks::linear(s, la).with_context("qwen4 lm_head"));
      return Status::ok();
    }

    TS_RETURN_IF_ERROR(run_hc_mix(m_.final_mixer, x_.as<uint16_t>(), ld_, false, hc_norm_ready));
    if (!a.logits) return Status::ok();
    // A single-token forward already has its only row in x_. Standalone head()
    // calls during verification can still select a row from a longer forward.
    if (T == 1 && a.step.rows == 1) {
      auto direct = a;
      direct.step.row_logit = nullptr;
      return head(s, direct);
    }
    return head(s, a);
  }

  Status head(backend::Stream& s, const lm::ForwardArgs& a) override {
    using kernels::dense::DType;
    const int B = a.step.rows;
    if (!x_.valid() || !a.logits || B < 1 || B > limits_.max_rows)
      return invalid_argument("qwen4: head of %d rows", B);

    // Gather requested logit rows from x_ into head_h_ on device (graph-capture safe,
    // handles prefill, decode, single-stream verify, and position-major batched verify).
    const uint16_t* head_in = x_.as<uint16_t>();
    if (a.step.row_logit) {
      TS_RETURN_IF_ERROR(blocks::qwen4_gather_bf16_rows(s, x_.as<uint16_t>(), a.step.row_logit, head_h_.as<uint16_t>(),
                                                        B, ld_, limits_.max_tokens));
      head_in = head_h_.as<uint16_t>();
    }

    blocks::LinearArgs la;
    la.w = m_.head;
    la.w.n = m_.head_rows;
    if (la.w.num_segments == 1) la.w.segments[0].row_end = m_.head_rows;
    la.x = head_in;
#if defined(TWOSTROKE_HAVE_HIP)
    if (B == 1 && head_planes_.valid() && !(reinterpret_cast<uintptr_t>(head_in) & 15u)) {
      const auto& packed = m_.packed_head;
      return blocks::fp8_head7(s, head_in, head_planes_.data(), packed.tiles.data(), packed.packets.data(),
                               packed.overflow.as<uint16_t>(), static_cast<const float*>(la.w.scales), a.logits, true);
    }
#endif
    la.ldx = ld_;
    la.tokens = B;
    la.y = a.logits;
    la.y_type = DType::kF32;
    la.ldy = ld_logits_;
    la.residual = nullptr;
    return blocks::linear(s, la).with_context("qwen4 lm_head");
  }

  Status argmax_logits(backend::Stream& s, const float* logits, int rows, int ld, int32_t* out_ids) override {
    return blocks::argmax_f32_rows(s, logits, rows, ld, m_.sample_rows, out_ids);
  }

  Status transpose_ids(backend::Stream& s, const int32_t* src, int32_t* dst, int rows, int cols) override {
    return blocks::transpose_i32(s, src, dst, rows, cols);
  }

  Status mtp_sync_kv(backend::Stream& s, const lm::ForwardArgs& a, int previous_seq) override {
    using kernels::dense::DType;
    if (!m_.mtp.present || !hyper_.valid()) return Status::ok();
    const int T = a.step.tokens;
    if (T < 1 || T > limits_.max_tokens) return invalid_argument("qwen4 mtp_sync_kv: invalid tokens=%d", T);
    const uint16_t* hidden = hyper_.as<uint16_t>();
    if (previous_seq >= 0) {
      if (T != 1 || previous_seq >= limits_.max_seqs)
        return invalid_argument("qwen4 mtp_sync_kv: invalid previous sequence %d for %d tokens", previous_seq, T);
      hidden = last_hyper_.as<uint16_t>() + static_cast<size_t>(previous_seq) * hc_dim_;
    }

    auto run_lin_n = [&](const blocks::MatrixDesc& w, const uint16_t* in, int ldin, void* out, DType out_t, int ldout,
                         int n_tok) -> Status {
      blocks::LinearArgs la;
      la.w = w; la.x = in; la.ldx = ldin; la.tokens = n_tok;
      la.y = out; la.y_type = out_t; la.ldy = ldout; la.residual = nullptr;
      return blocks::linear(s, la);
    };

    // 1. Keep x_ intact for deferred prompt scoring. Reuse sub_out_ once normalization has read it.
    blocks::EmbedArgs e;
    e.table = m_.embedding; e.table_rows = m_.embed_rows; e.width = m_.width;
    e.table_q8_0 = m_.embedding_q8_0; e.step = a.step; e.seqs = a.seqs;
    e.x = sub_out_.data(); e.x_type = DType::kBF16; e.ldx = ld_;
    TS_RETURN_IF_ERROR(blocks::embed(s, e).with_context("qwen4 mtp_sync_kv embed"));

    blocks::NormArgs ne;
    ne.x = sub_out_.data(); ne.x_type = DType::kBF16; ne.ldx = ld_;
    ne.gain = m_.mtp.pre_fc_norm_embed; ne.width = m_.width;
    ne.eps = static_cast<float>(m_.rms_eps); ne.gain_bias = 1.0f;
    ne.step = a.step; ne.seqs = a.seqs;
    ne.h = h_.as<uint16_t>(); ne.ldh = ld_;
    TS_RETURN_IF_ERROR(blocks::rmsnorm(s, ne).with_context("qwen4 mtp_sync_kv pre_fc_norm_embed"));
    TS_RETURN_IF_ERROR(run_lin_n(m_.mtp.fc_embedding, h_.as<uint16_t>(), ld_, sub_out_.data(), DType::kBF16, ld_, T));

    // 2. Fuse target hidden states -> pre_fc_norm_hidden -> fc_hidden + broadcast(sub_out_) into hc_up_.
    TS_RETURN_IF_ERROR(blocks::qwen4_grouped_rmsnorm(s, hidden, m_.mtp.pre_fc_norm_hidden,
                                                     hc_norm_.as<uint16_t>(), T, m_.hc_count, m_.width,
                                                     static_cast<float>(m_.rms_eps), 1.0f));
    TS_RETURN_IF_ERROR(run_lin_n(m_.mtp.fc_hidden, hc_norm_.as<uint16_t>(), m_.width, hc_up_.data(), DType::kBF16,
                                 m_.width, T * m_.hc_count));
    // 3. MTP attention mixer and KV projection for future drafts.
    const char* arch = dev_->info().arch.c_str();
    const Qwen4Layer& ly = m_.mtp.layer;
    const HcWeights& hc = ly.attn_hc;
#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA)
    TS_RETURN_IF_ERROR(blocks::qwen4_hc_add_broadcast_rmsnorm(
        s, hc_up_.as<uint16_t>(), sub_out_.as<uint16_t>(), ld_, hc.hc_norm, hc_norm_.as<uint16_t>(), T, m_.hc_count,
        m_.width, static_cast<float>(m_.rms_eps), 1.0f));
#else
    TS_RETURN_IF_ERROR(blocks::qwen4_hc_add_broadcast(s, hc_up_.as<uint16_t>(), sub_out_.as<uint16_t>(), ld_, T,
                                                      m_.hc_count, m_.width));
    TS_RETURN_IF_ERROR(blocks::qwen4_grouped_rmsnorm(s, hc_up_.as<uint16_t>(), hc.hc_norm, hc_norm_.as<uint16_t>(), T,
                                                     m_.hc_count, m_.width, static_cast<float>(m_.rms_eps), 1.0f));
#endif
    TS_RETURN_IF_ERROR(run_lin_n(hc.down, hc_norm_.as<uint16_t>(), hc_dim_, hc_down_.data(), DType::kBF16,
                                 m_.hc_lowrank, T));
    bool up_mix_fused = false;
    if (T <= 8 && m_.hc_lowrank <= 512 &&
        blocks::can_fuse(blocks::FusionOp::kHcSiluUpMix, hc.up, arch)) {
      TS_RETURN_IF_ERROR(blocks::fused_hc_silu_up_mix(s, hc_norm_.as<uint16_t>(), hc_down_.as<uint16_t>(),
                                                      m_.hc_lowrank, hc.up, h_.as<uint16_t>(), ld_, T, m_.hc_count,
                                                      m_.width, m_.hc_lowrank, up_mix_fused));
    }
    if (!up_mix_fused) {
      TS_RETURN_IF_ERROR(blocks::qwen4_silu_scale_inplace(s, hc_down_.as<uint16_t>(), T * m_.hc_lowrank,
                                                          1.0f / static_cast<float>(m_.hc_count)));
      TS_RETURN_IF_ERROR(run_lin_n(hc.up, hc_down_.as<uint16_t>(), m_.hc_lowrank, hc_up_.data(), DType::kBF16, hc_dim_,
                                   T));
      TS_RETURN_IF_ERROR(blocks::qwen4_hc_mix_streams(s, hc_norm_.as<uint16_t>(), hc_up_.as<uint16_t>(),
                                                      h_.as<uint16_t>(), ld_, T, m_.hc_count, m_.width));
    }

    uint16_t* qkv = qkv_.as<uint16_t>();
    const int q_out = ly.q.n;
    // The individual descriptors alias the stacked weights. Leave the query and gate columns untouched.
    TS_RETURN_IF_ERROR(run_lin_n(ly.k, h_.as<uint16_t>(), ld_, qkv + q_out, DType::kBF16, ld_qkv_, T));
    TS_RETURN_IF_ERROR(run_lin_n(ly.v, h_.as<uint16_t>(), ld_, qkv + q_out + ly.k.n, DType::kBF16, ld_qkv_, T));

    lm::AttentionArgs at;
    at.step = a.step; at.seqs = a.seqs; at.kv = a.kv; at.kv_layer = ly.sub_index;
    at.q_gain = ly.q_norm; at.k_gain = ly.k_norm;
    at.qkv = qkv; at.qkv_ld = ld_qkv_; at.k_off = q_out; at.v_off = q_out + ly.k.n;
    at.out = att_.as<uint16_t>(); at.out_ld = ld_att_;
    // Only future drafts consume this KV. No downstream layer reads att_ during cache sync.
    at.kv_write_only = true;
    return attention_->run(s, at).with_context("qwen4 mtp_sync_kv attn");
  }

  Status mtp_draft(backend::Stream& s, const lm::MtpDraftArgs& a) override {
    using kernels::dense::DType;
    if (!m_.mtp.present || !mtp_hyper_.valid()) return unimplemented("qwen4: no MTP head");
    const int B = a.step.rows;
    if (B < 1 || B > limits_.max_rows || a.step.tokens != B)
      return invalid_argument("qwen4 mtp_draft: expects 1..%d rows (got %d, %d)", limits_.max_rows, B, a.step.tokens);

    auto run_lin_n = [&](const blocks::MatrixDesc& w, const uint16_t* in, int ldin, void* out, DType out_t, int ldout,
                         int n_tok) -> Status {
      blocks::LinearArgs la;
      la.w = w; la.x = in; la.ldx = ldin; la.tokens = n_tok;
      la.y = out; la.y_type = out_t; la.ldy = ldout; la.residual = nullptr;
      return blocks::linear(s, la);
    };

    // 1. Embed candidate/committed token(s) -> pre_fc_norm_embed -> fc_embedding.
    blocks::EmbedArgs e;
    e.table = m_.embedding; e.table_rows = m_.embed_rows; e.width = m_.width;
    e.table_q8_0 = m_.embedding_q8_0; e.step = a.step; e.seqs = a.seqs;
    e.x = mtp_e_.data(); e.x_type = DType::kBF16; e.ldx = ld_;
    TS_RETURN_IF_ERROR(blocks::embed(s, e).with_context("qwen4 mtp embed"));

    blocks::NormArgs ne;
    ne.x = mtp_e_.data(); ne.x_type = DType::kBF16; ne.ldx = ld_;
    ne.gain = m_.mtp.pre_fc_norm_embed; ne.width = m_.width;
    ne.eps = static_cast<float>(m_.rms_eps); ne.gain_bias = 1.0f;
    ne.step = a.step; ne.seqs = a.seqs;
    ne.h = mtp_norm_e_.as<uint16_t>(); ne.ldh = ld_;
    TS_RETURN_IF_ERROR(blocks::rmsnorm(s, ne).with_context("qwen4 mtp pre_fc_norm_embed"));
    TS_RETURN_IF_ERROR(run_lin_n(m_.mtp.fc_embedding, mtp_norm_e_.as<uint16_t>(), ld_, mtp_e_proj_.data(), DType::kBF16,
                                 ld_, B));

    // 2. Gather 4-stream prev hidden (from last_hyper_[row_seq[b]] on draft 0, else previous mtp_hyper_)
    //    -> grouped RMSNorm -> fc_hidden per stream -> broadcast-add mtp_e_proj_ (+ attn hc_norm).
    if (a.use_last_hidden) {
#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA)
      TS_RETURN_IF_ERROR(blocks::qwen4_gather_grouped_rmsnorm(
          s, last_hyper_.as<uint16_t>(), a.step.row_seq, limits_.max_seqs, m_.mtp.pre_fc_norm_hidden,
          hc_norm_.as<uint16_t>(), B, m_.hc_count, m_.width, static_cast<float>(m_.rms_eps), 1.0f));
#else
      TS_RETURN_IF_ERROR(blocks::qwen4_gather_bf16_rows(s, last_hyper_.as<uint16_t>(), a.step.row_seq,
                                                        mtp_hyper_.as<uint16_t>(), B, hc_dim_, limits_.max_seqs));
      TS_RETURN_IF_ERROR(blocks::qwen4_grouped_rmsnorm(s, mtp_hyper_.as<uint16_t>(), m_.mtp.pre_fc_norm_hidden,
                                                       hc_norm_.as<uint16_t>(), B, m_.hc_count, m_.width,
                                                       static_cast<float>(m_.rms_eps), 1.0f));
#endif
    } else {
      TS_RETURN_IF_ERROR(blocks::qwen4_grouped_rmsnorm(s, mtp_hyper_.as<uint16_t>(), m_.mtp.pre_fc_norm_hidden,
                                                       hc_norm_.as<uint16_t>(), B, m_.hc_count, m_.width,
                                                       static_cast<float>(m_.rms_eps), 1.0f));
    }
    TS_RETURN_IF_ERROR(run_lin_n(m_.mtp.fc_hidden, hc_norm_.as<uint16_t>(), m_.width, mtp_hyper_.data(), DType::kBF16,
                                 m_.width, B * m_.hc_count));

    const char* arch = dev_->info().arch.c_str();
    const Qwen4Layer& ly = m_.mtp.layer;
    const uint16_t* active_inj = hc_inj_.as<uint16_t>();
    int active_ld_inj = ld_inj_;
#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA)
    const void* prefetched_hc = nullptr;
#endif
    bool mtp_norm_ready = false;
#if defined(TWOSTROKE_HAVE_HIP)
    if (packed_hc_ && B == 1 && ly.attn_hc.down_inject.data != nullptr &&
        ly.attn_hc.up.format == blocks::MatrixFormat::kFP8 && ly.attn_hc.up.n == 8192 && ly.attn_hc.up.k == 256 &&
        ly.attn_hc.up.data && !(reinterpret_cast<uintptr_t>(ly.attn_hc.up.data) & 15u)) {
      TS_RETURN_IF_ERROR(blocks::qwen4_hc_add_broadcast_rmsnorm(
          s, mtp_hyper_.as<uint16_t>(), mtp_e_proj_.as<uint16_t>(), ld_, ly.attn_hc.hc_norm, hc_norm_.as<uint16_t>(), B,
          m_.hc_count, m_.width, static_cast<float>(m_.rms_eps), 1.0f, &ly.attn_hc.down_inject, prefetched_hc));
    } else {
      TS_RETURN_IF_ERROR(blocks::qwen4_hc_add_broadcast_rmsnorm(
          s, mtp_hyper_.as<uint16_t>(), mtp_e_proj_.as<uint16_t>(), ld_, ly.attn_hc.hc_norm, hc_norm_.as<uint16_t>(), B,
          m_.hc_count, m_.width, static_cast<float>(m_.rms_eps), 1.0f));
    }
    mtp_norm_ready = true;
#elif defined(TWOSTROKE_HAVE_CUDA)
    TS_RETURN_IF_ERROR(blocks::qwen4_hc_add_broadcast_rmsnorm(
        s, mtp_hyper_.as<uint16_t>(), mtp_e_proj_.as<uint16_t>(), ld_, ly.attn_hc.hc_norm, hc_norm_.as<uint16_t>(), B,
        m_.hc_count, m_.width, static_cast<float>(m_.rms_eps), 1.0f));
    mtp_norm_ready = true;
#else
    TS_RETURN_IF_ERROR(blocks::qwen4_hc_add_broadcast(s, mtp_hyper_.as<uint16_t>(), mtp_e_proj_.as<uint16_t>(), ld_, B,
                                                      m_.hc_count, m_.width));
#endif
    auto run_hc_mtp = [&](const HcWeights& hc, uint16_t* mixed_out, int ld_mixed, bool do_inject,
                          bool skip_norm) -> Status {
      if (!skip_norm) {
        TS_RETURN_IF_ERROR(blocks::qwen4_grouped_rmsnorm(s, mtp_hyper_.as<uint16_t>(), hc.hc_norm,
                                                         hc_norm_.as<uint16_t>(), B, m_.hc_count, m_.width,
                                                         static_cast<float>(m_.rms_eps), 1.0f));
      }
      const bool use_fused_up_mix =
          (B <= 8 && m_.hc_lowrank <= 512 && blocks::can_fuse(blocks::FusionOp::kHcSiluUpMix, hc.up, arch));
      const bool use_down_inject =
          do_inject && (hc.down_inject.data != nullptr) && (use_fused_up_mix ? (B <= 4) : (B == 1));
      const int ld_down_use = use_down_inject ? ld_lowrank_ : m_.hc_lowrank;
      if (use_down_inject) {
        active_inj = hc_down_.as<uint16_t>() + m_.hc_lowrank;
        active_ld_inj = ld_down_use;
#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA)
        if (blocks::can_fuse_pair(blocks::FusionOp::kHcPackedMix, hc.down_inject, hc.up, arch) &&
            m_.hc_lowrank <= 512 && ((B == 1 && packed_hc_) || (B == 3 && packed_hc_t3_))) {
          blocks::Fp8Args down;
          down.w = hc.down_inject;
          down.x = hc_norm_.as<uint16_t>();
          down.ldx = hc_dim_;
          down.tokens = B;
          down.y = hc_down_.data();
          down.ldy = ld_down_use;
          bool launched = false;
          TS_RETURN_IF_ERROR(blocks::fused_hc_packed_mix(s, down, hc.up, mixed_out, ld_mixed, launched,
                                                         prefetched_hc));
          if (launched) return Status::ok();
        }
#endif
        TS_RETURN_IF_ERROR(run_lin_n(hc.down_inject, hc_norm_.as<uint16_t>(), hc_dim_, hc_down_.data(), DType::kBF16,
                                     ld_down_use, B));
      } else {
        TS_RETURN_IF_ERROR(run_lin_n(hc.down, hc_norm_.as<uint16_t>(), hc_dim_, hc_down_.data(), DType::kBF16,
                                     ld_down_use, B));
        if (do_inject) {
          TS_RETURN_IF_ERROR(run_lin_n(hc.inject, hc_norm_.as<uint16_t>(), hc_dim_, hc_inj_.data(), DType::kBF16,
                                       ld_inj_, B));
          active_inj = hc_inj_.as<uint16_t>();
          active_ld_inj = ld_inj_;
        }
      }
      if (use_fused_up_mix) {
        bool launched = false;
        TS_RETURN_IF_ERROR(blocks::fused_hc_silu_up_mix(s, hc_norm_.as<uint16_t>(), hc_down_.as<uint16_t>(), ld_down_use,
                                                        hc.up, mixed_out, ld_mixed, B, m_.hc_count, m_.width,
                                                        m_.hc_lowrank, launched));
        if (launched) return Status::ok();
      }
      TS_RETURN_IF_ERROR(blocks::qwen4_silu_scale_inplace(s, hc_down_.as<uint16_t>(), B * m_.hc_lowrank,
                                                          1.0f / static_cast<float>(m_.hc_count)));
      TS_RETURN_IF_ERROR(run_lin_n(hc.up, hc_down_.as<uint16_t>(), m_.hc_lowrank, hc_up_.data(), DType::kBF16, hc_dim_,
                                   B));
      return blocks::qwen4_hc_mix_streams(s, hc_norm_.as<uint16_t>(), hc_up_.as<uint16_t>(), mixed_out, ld_mixed, B,
                                          m_.hc_count, m_.width);
    };

    auto run_hc_inject_mtp = [&](const uint16_t* next_norm, const HcWeights* next = nullptr) -> Status {
#if defined(TWOSTROKE_HAVE_HIP)
      prefetched_hc = nullptr;
#else
      (void)next;
#endif
      if (next_norm) {
        mtp_norm_ready = true;
#if defined(TWOSTROKE_HAVE_HIP)
        if (packed_hc_ && B == 1 && next && next->hc_norm == next_norm &&
            next->up.format == blocks::MatrixFormat::kFP8 && next->up.n == 8192 && next->up.k == 256 &&
            next->up.data && !(reinterpret_cast<uintptr_t>(next->up.data) & 15u)) {
          return blocks::qwen4_hc_inject_rmsnorm(s, mtp_hyper_.as<uint16_t>(), sub_out_.as<uint16_t>(), ld_, active_inj,
                                                 active_ld_inj, next_norm, hc_norm_.as<uint16_t>(), B, m_.hc_count,
                                                 m_.width, static_cast<float>(m_.rms_eps), 1.0f,
                                                 &next->down_inject, prefetched_hc);
        }
#endif
        return blocks::qwen4_hc_inject_rmsnorm(s, mtp_hyper_.as<uint16_t>(), sub_out_.as<uint16_t>(), ld_, active_inj,
                                               active_ld_inj, next_norm, hc_norm_.as<uint16_t>(), B, m_.hc_count,
                                               m_.width, static_cast<float>(m_.rms_eps), 1.0f);
      }
      mtp_norm_ready = false;
      return blocks::qwen4_hc_inject(s, mtp_hyper_.as<uint16_t>(), sub_out_.as<uint16_t>(), ld_, active_inj,
                                     active_ld_inj, B, m_.hc_count, m_.width);
    };

    // 3. Run 1-layer MTP block (Full Attention on extra KV layer + Sparse MoE + Shared Expert).
    TS_RETURN_IF_ERROR(run_hc_mtp(ly.attn_hc, h_.as<uint16_t>(), ld_, true, mtp_norm_ready));
    uint16_t* qkv = qkv_.as<uint16_t>();
    const int q_out = ly.q.n;
    const int q_dim = m_.attention.out_width();
    if (ly.qkv.data) {
      TS_RETURN_IF_ERROR(run_lin_n(ly.qkv, h_.as<uint16_t>(), ld_, qkv, DType::kBF16, ld_qkv_, B));
    } else {
      TS_RETURN_IF_ERROR(run_lin_n(ly.q, h_.as<uint16_t>(), ld_, qkv, DType::kBF16, ld_qkv_, B));
      TS_RETURN_IF_ERROR(run_lin_n(ly.k, h_.as<uint16_t>(), ld_, qkv + q_out, DType::kBF16, ld_qkv_, B));
      TS_RETURN_IF_ERROR(run_lin_n(ly.v, h_.as<uint16_t>(), ld_, qkv + q_out + ly.k.n, DType::kBF16, ld_qkv_, B));
    }

    lm::AttentionArgs at;
    at.step = a.step; at.seqs = a.seqs; at.kv = a.kv; at.kv_layer = ly.sub_index;
    at.q_gain = ly.q_norm; at.k_gain = ly.k_norm;
    at.qkv = qkv; at.qkv_ld = ld_qkv_; at.k_off = q_out; at.v_off = q_out + ly.k.n;
    at.out = att_.as<uint16_t>(); at.out_ld = ld_att_;
    TS_RETURN_IF_ERROR(attention_->run(s, at).with_context("qwen4 mtp attn"));
    TS_RETURN_IF_ERROR(blocks::apply_silu_gate(s, att_.as<uint16_t>(), ld_att_, qkv + q_dim, ld_qkv_, B, q_dim));
    bool mtp_attn_hc_fused = false;
#if defined(TWOSTROKE_HAVE_HIP)
    if ((B == 1 || B == 4) && (dev_->info().arch == "gfx1201" || dev_->info().arch == "gfx1151") &&
        blocks::can_fuse(blocks::FusionOp::kOutHcInjectRmsnorm, ly.o, arch) &&
        ly.o.n == 2048 && ly.o.k == 4096 &&
        ly.mlp_hc.hc_norm != nullptr && active_inj != nullptr && active_ld_inj >= 4 &&
        m_.hc_count == 4 && m_.width == 2048) {
      blocks::Fp8Args out_fa;
      out_fa.w = ly.o;
      out_fa.x = att_.as<uint16_t>();
      out_fa.ldx = ld_att_;
      out_fa.tokens = B;
      out_fa.y = sub_out_.data();
      out_fa.y_type = DType::kBF16;
      out_fa.ldy = ld_;
      TS_RETURN_IF_ERROR(blocks::fused_out_hc_inject_rmsnorm(
          s, out_fa, mtp_hyper_.as<uint16_t>(), active_inj, ly.mlp_hc.hc_norm,
          hc_norm_.as<uint16_t>(), static_cast<float>(m_.rms_eps), 1.0f, mtp_attn_hc_fused, active_ld_inj));
    }
#endif
    if (mtp_attn_hc_fused) {
      mtp_norm_ready = true;
#if defined(TWOSTROKE_HAVE_HIP)
      prefetched_hc = nullptr;
#endif
    } else {
      TS_RETURN_IF_ERROR(run_lin_n(ly.o, att_.as<uint16_t>(), ld_att_, sub_out_.data(), DType::kBF16, ld_, B));
      TS_RETURN_IF_ERROR(run_hc_inject_mtp(ly.mlp_hc.hc_norm, &ly.mlp_hc));
    }

    TS_RETURN_IF_ERROR(run_hc_mtp(ly.mlp_hc, h_.as<uint16_t>(), ld_, true, mtp_norm_ready));
    blocks::SwigluArgs sg;
    sg.gate = ly.shared_gate; sg.up = ly.shared_up;
    sg.h = h_.as<uint16_t>(); sg.ldh = ld_; sg.tokens = B;
    sg.y = shared_mlp_.as<uint16_t>(); sg.ldy = ld_shared_ffn_;
    const bool mtp_shared_step = (B == 1 && fuse_shared_gate_router_) || (B == 3 && fuse_shared_gate_router_t3_) ||
                                 (B == 4 && fuse_shared_gate_router_t4_);
    const bool mtp_joint = mtp_shared_step && !(ld_ & 7) && ld_router_ >= 257 &&
#if defined(TWOSTROKE_HAVE_METAL)
                           sg.gate.scales && sg.up.scales && sg.ldh >= 2048 && !(sg.ldh & 15) && sg.ldy >= 512 &&
                           !((reinterpret_cast<uintptr_t>(sg.h) | reinterpret_cast<uintptr_t>(sg.gate.data) |
                              reinterpret_cast<uintptr_t>(sg.up.data) | reinterpret_cast<uintptr_t>(ly.router_sgate.data)) & 15u) &&
#endif
                           blocks::can_fuse_pair(blocks::FusionOp::kSharedGateRouter, sg.gate, sg.up, arch) &&
                           sg.gate.n == 512 && sg.gate.k == 2048 &&
                           sg.up.n == 512 && sg.up.k == 2048 && ly.router_sgate.data &&
                           ly.router_sgate.format == blocks::MatrixFormat::kBF16 && ly.router_sgate.n == 257 &&
                           ly.router_sgate.k == 2048;
    const bool mtp_fuse_rd = fuse_router_down_ && blocks::fp8_router_down_tokens(B, arch) &&
                             blocks::can_fuse(blocks::FusionOp::kRouterDown, ly.shared_down, arch) &&
                             ly.shared_down.n == 2048 && ly.shared_down.k == 512;
    bool mtp_sh_rtr_down_fused = false;
#if defined(TWOSTROKE_HAVE_HIP)
    if ((B == 1 || B == 4) && (dev_->info().arch == "gfx1201" || dev_->info().arch == "gfx1151") && mtp_joint &&
        mtp_fuse_rd &&
        blocks::can_fuse_pair(blocks::FusionOp::kSharedGateRouterDown, sg.gate, ly.shared_down, arch) &&
        ly.gate_up.format != blocks::MoeExpertFormat::kNVFP4) {
      blocks::Fp8Args glu;
      glu.w = sg.gate;
      glu.w_up = sg.up;
      glu.glu = true;
      glu.x = sg.h;
      glu.ldx = sg.ldh;
      glu.tokens = sg.tokens;
      glu.y = sg.y;
      glu.ldy = sg.ldy;
      blocks::Fp8Args down;
      down.w = ly.shared_down;
      down.tokens = B;
      down.x = shared_mlp_.as<uint16_t>();
      down.ldx = ld_shared_ffn_;
      down.y = shared_out_.data();
      down.ldy = ld_;
      TS_RETURN_IF_ERROR(blocks::fused_shared_gate_router_down(
          s, glu, static_cast<const uint16_t*>(ly.router_sgate.data),
          router_logits_.as<uint16_t>(), ld_router_, down,
          topk_ids_.as<int32_t>(), topk_weights_.as<float>(),
          m_.norm_topk_prob, mtp_sh_rtr_down_fused));
    }
#endif
    if (!mtp_sh_rtr_down_fused) {
#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA) || defined(TWOSTROKE_HAVE_METAL)
      if (mtp_joint) {
        blocks::Fp8Args glu;
        glu.w = sg.gate;
        glu.w_up = sg.up;
        glu.glu = true;
        glu.x = sg.h;
        glu.ldx = sg.ldh;
        glu.tokens = sg.tokens;
        glu.y = sg.y;
        glu.ldy = sg.ldy;
        TS_RETURN_IF_ERROR(blocks::fp8_shared_gate_router(s, glu, static_cast<const uint16_t*>(ly.router_sgate.data),
                                                         router_logits_.as<uint16_t>(), ld_router_));
      } else
#endif
      {
        TS_RETURN_IF_ERROR(blocks::swiglu(s, sg).with_context("qwen4 mtp shared swiglu"));
      }
    }
    if (!mtp_fuse_rd) {
      TS_RETURN_IF_ERROR(run_lin_n(ly.shared_down, shared_mlp_.as<uint16_t>(), ld_shared_ffn_, shared_out_.data(),
                                   DType::kBF16, ld_, B));
    }
    const uint16_t* sgate_ptr = shared_gate_.as<uint16_t>();
    int sgate_ld = ld_sgate_;
    if (ly.router_sgate.data && B <= 8) {
      if (!mtp_joint) {
        if (ly.router_sgate.format == blocks::MatrixFormat::kBF16 && (ly.router_sgate.k & 7) == 0 && (ld_ & 7) == 0) {
          TS_RETURN_IF_ERROR(blocks::qwen4_router_sgate_bf16(
              s, static_cast<const uint16_t*>(ly.router_sgate.data), h_.as<uint16_t>(), ld_,
              router_logits_.as<uint16_t>(), ld_router_, B, ly.router_sgate.n, ly.router_sgate.k));
        } else {
          TS_RETURN_IF_ERROR(
              run_lin_n(ly.router_sgate, h_.as<uint16_t>(), ld_, router_logits_.data(), DType::kBF16, ld_router_, B));
        }
      }
      sgate_ptr = router_logits_.as<uint16_t>() + m_.num_experts;
      sgate_ld = ld_router_;
    } else {
      TS_RETURN_IF_ERROR(run_lin_n(ly.shared_exp_gate, h_.as<uint16_t>(), ld_, shared_gate_.data(), DType::kBF16,
                                   ld_sgate_, B));
      TS_RETURN_IF_ERROR(run_lin_n(ly.router, h_.as<uint16_t>(), ld_, router_logits_.data(), DType::kBF16, ld_router_, B));
    }
    if (!mtp_sh_rtr_down_fused) {
#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA)
      if (mtp_fuse_rd) {
        blocks::Fp8Args down;
        down.w = ly.shared_down;
        down.tokens = B;
        down.x = shared_mlp_.as<uint16_t>();
        down.ldx = ld_shared_ffn_;
        down.y = shared_out_.data();
        down.ldy = ld_;
        TS_RETURN_IF_ERROR(blocks::fp8_router_down(s, down, router_logits_.as<uint16_t>(), ld_router_,
                                                   topk_ids_.as<int32_t>(), topk_weights_.as<float>(),
                                                   m_.norm_topk_prob, nullptr));
      } else
#endif
      {
        TS_RETURN_IF_ERROR(blocks::moe_topk(s, router_logits_.as<uint16_t>(), ld_router_, topk_ids_.as<int32_t>(),
                                                  topk_weights_.as<float>(), B, m_.num_experts, m_.top_k,
                                                  m_.norm_topk_prob));
      }
    }
    bool mtp_octane_hc_fused = false;
    if (ly.gate_up.format == blocks::MoeExpertFormat::kOctane &&
        ly.down.format == blocks::MoeExpertFormat::kOctane) {
#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA)
      blocks::OctaneHcInjectArgs hc_inj{};
      const blocks::OctaneHcInjectArgs* hc_inj_ptr = nullptr;
      const uint16_t* final_norm = m_.mtp.final_mixer.hc_norm;
      const bool mtp_t1_hc_fuse =
#if defined(TWOSTROKE_HAVE_HIP)
          (B == 1 && dev_->info().arch.rfind("gfx12", 0) == 0 && m_.top_k <= 32 &&
           ly.gate_up.k == 2048 && ly.gate_up.n <= 2048 && (ly.gate_up.n & (ly.gate_up.n - 1)) == 0 &&
           ly.down.k <= 2048 && (ly.down.k & (ly.down.k - 1)) == 0);
#elif defined(TWOSTROKE_HAVE_CUDA)
          (B == 1 && m_.top_k <= 32 &&
           ly.gate_up.k == 2048 && ly.gate_up.n <= 2048 && (ly.gate_up.n & (ly.gate_up.n - 1)) == 0 &&
           ly.down.k <= 2048 && (ly.down.k & (ly.down.k - 1)) == 0);
#else
          false;
#endif
      if (((B >= 2 && B <= 6) || mtp_t1_hc_fuse) && final_norm != nullptr && m_.hc_count == 4 && m_.width == 2048 &&
          ly.down.n == 2048 &&
          active_inj != nullptr && active_ld_inj >= 4 && mtp_hyper_.valid() && hc_norm_.valid() &&
          ((reinterpret_cast<uintptr_t>(mtp_hyper_.data()) | reinterpret_cast<uintptr_t>(final_norm) |
            reinterpret_cast<uintptr_t>(hc_norm_.data())) & 15u) == 0u &&
          (!shared_out_.valid() ||
           ((reinterpret_cast<uintptr_t>(shared_out_.data()) & 15u) == 0u && (ld_ & 7) == 0))) {
        hc_inj.hyper = mtp_hyper_.as<uint16_t>();
        hc_inj.inject_logits = active_inj;
        hc_inj.ld_inj = active_ld_inj;
        hc_inj.next_gain = final_norm;
        hc_inj.hc_norm_out = hc_norm_.as<uint16_t>();
        hc_inj.eps = static_cast<float>(m_.rms_eps);
        hc_inj.gain_bias = 1.0f;
        hc_inj_ptr = &hc_inj;
        mtp_octane_hc_fused = true;
      }
      TS_RETURN_IF_ERROR(blocks::octane_moe_ffn(
          s, h_.as<uint16_t>(), ld_, ly.gate_up, ly.down, topk_ids_.as<int32_t>(), topk_weights_.as<float>(),
          shared_out_.as<uint16_t>(), ld_, sgate_ptr, sgate_ld, sub_out_.as<uint16_t>(), ld_, B, m_.top_k,
          hc_inj_ptr));
#else
      TS_RETURN_IF_ERROR(blocks::octane_moe_ffn(
          s, h_.as<uint16_t>(), ld_, ly.gate_up, ly.down, topk_ids_.as<int32_t>(), topk_weights_.as<float>(),
          shared_out_.as<uint16_t>(), ld_, sgate_ptr, sgate_ld, sub_out_.as<uint16_t>(), ld_, B, m_.top_k));
#endif
    } else {
      TS_RETURN_IF_ERROR(blocks::moe_gate_up_silu(s, h_.as<uint16_t>(), ld_, ly.gate_up, topk_ids_.as<int32_t>(),
                                                        moe_act_.as<uint16_t>(), B, m_.top_k, &moe_scratch_));
      TS_RETURN_IF_ERROR(blocks::moe_down_combine(
          s, moe_act_.as<uint16_t>(), ly.down, topk_ids_.as<int32_t>(), topk_weights_.as<float>(),
          shared_out_.as<uint16_t>(), ld_, sgate_ptr, sgate_ld, sub_out_.as<uint16_t>(), ld_, B, m_.top_k,
          &moe_scratch_));
    }
    if (mtp_octane_hc_fused) {
      mtp_norm_ready = true;
#if defined(TWOSTROKE_HAVE_HIP)
      prefetched_hc = nullptr;
#endif
    } else {
      TS_RETURN_IF_ERROR(run_hc_inject_mtp(m_.mtp.final_mixer.hc_norm));
    }

    // 4. Final MTP hyper_connection_mixer -> shared lm_head -> optional argmax.
    // Slice m_.head to the first draft_head_rows_ contiguous BPE rows (highest-frequency tokens)
    // in both greedy and stochastic modes; StepCore reads draft_vocab() == draft_head_rows_ and
    // samples/couples over [0, draft_vocab) cleanly.
    TS_RETURN_IF_ERROR(run_hc_mtp(m_.mtp.final_mixer, mtp_e_.as<uint16_t>(), ld_, false, mtp_norm_ready));
    const int draft_rows =
        (draft_head_rows_ > 0 && draft_head_rows_ < m_.head_rows) ? draft_head_rows_ : m_.head_rows;
    blocks::LinearArgs la;
    la.w = m_.head;
    la.w.n = draft_rows;
    if (la.w.num_segments > 0) {
      if (la.w.segments[0].row_step == 2) {
        for (int i = 0; i < la.w.num_segments; ++i) {
          if (la.w.segments[i].row_end > draft_rows) la.w.segments[i].row_end = draft_rows;
        }
      } else {
        int kept = 0;
        for (int i = 0; i < la.w.num_segments; ++i) {
          if (la.w.segments[i].row_begin >= draft_rows) break;
          la.w.segments[kept] = la.w.segments[i];
          if (la.w.segments[kept].row_end > draft_rows) la.w.segments[kept].row_end = draft_rows;
          ++kept;
        }
        la.w.num_segments = kept;
      }
    }
    la.x = mtp_e_.as<uint16_t>();
    la.ldx = ld_;
    la.tokens = B;
    la.y = a.logits;
    la.y_type = DType::kF32;
    la.ldy = ld_logits_;
    la.residual = nullptr;
#if defined(TWOSTROKE_HAVE_HIP)
    if (B == 1 && draft_rows == m_.head_rows && head_planes_.valid() &&
        !(reinterpret_cast<uintptr_t>(mtp_e_.data()) & 15u)) {
      const auto& packed = m_.packed_head;
      TS_RETURN_IF_ERROR(blocks::fp8_head7(s, mtp_e_.as<uint16_t>(), head_planes_.data(), packed.tiles.data(),
                                           packed.packets.data(), packed.overflow.as<uint16_t>(),
                                           static_cast<const float*>(la.w.scales), a.logits, true));
    } else
#endif
    {
      TS_RETURN_IF_ERROR(blocks::linear(s, la).with_context("qwen4 mtp lm_head"));
    }
    if (a.out_id) {
      const int argmax_rows = std::min(m_.sample_rows, draft_rows);
      TS_RETURN_IF_ERROR(blocks::argmax_f32_rows(s, a.logits, B, ld_logits_, argmax_rows, a.out_id));
    }
    return Status::ok();
  }

 private:
  Qwen4ModelData m_;
  backend::Buffer image_;
  std::unique_ptr<lm::Attention> attention_;
  std::unique_ptr<blocks::QwenVisionEncoder> vision_;
  backend::Device* dev_ = nullptr;
#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA)
  int fuse_gdn_proj_ = 0;  // Bit 0 for one token, bit 1 for three tokens.
  bool packed_hc_ = false;
  bool packed_hc_t3_ = false;
#endif
  bool fuse_router_down_ = false;
  bool fuse_shared_gate_router_ = false;
  bool fuse_shared_gate_router_t3_ = false;
  bool fuse_shared_gate_router_t4_ = false;
  lm::Limits limits_;
  int ld_ = 0, hc_dim_ = 0, ld_hc_ = 0, ld_lowrank_ = 0, ld_inj_ = 0;
  int ld_qkv_ = 0, ld_qsa_qk_ = 0, ld_att_ = 0, ld_gdn_qkv_ = 0, ld_gdn_v_ = 0, ld_gdn_ab_ = 0;
  int ld_router_ = 0, ld_shared_ffn_ = 0, ld_sgate_ = 0, ld_logits_ = 0, draft_head_rows_ = 0;
  backend::Buffer x_, hyper_, hc_norm_, hc_down_, hc_up_, hc_inj_, h_, sub_out_;
  backend::Buffer qkv_, att_, gdn_qkv_, gdn_z_, gdn_a_, gdn_b_;
  backend::Buffer qsa_qk_, qsa_k_cache_, qsa_k_ring_, qsa_tile_scratch_;
  bool qsa_enabled_ = false;
  bool qsa_continuous_ = false;
  bool is_hip_ = false;
  int qsa_max_blocks_ = 0;
  int qsa_tile_scratch_ints_ = 0;
  size_t qsa_layer_k_elems_ = 0, qsa_layer_ring_elems_ = 0;
  std::vector<int> qsa_valid_pos_;
#if defined(TWOSTROKE_HAVE_HIP)
  backend::Buffer hc_norm_fp8_, hc_norm_sc_;
  backend::Buffer head_planes_;
  bool prefetch_attn_ = false;
#endif
  backend::Buffer router_logits_, topk_ids_, topk_weights_, moe_act_, shared_mlp_, shared_out_, shared_gate_, head_h_;
  backend::Buffer moe_expert_offsets_, moe_expert_tks_, moe_down_accum_;
  blocks::MoeScratch moe_scratch_;
  backend::Buffer ple_emb_, ple_key_, ple_qnorm_, ple_gv_, ple_gv_norm_, host_ple_emb_[2], dev_ple_row_ids_;
  backend::Buffer host_ple_ctx_, dev_ple_ctx_, dev_ple_meta_;
  bool zero_copy_ple_ = false;
  int host_ple_slot_ = 0;
  size_t ple_meta_vsize_off_ = 0, ple_meta_hoff_off_ = 0;
  backend::Buffer last_hyper_, mtp_hyper_, mtp_e_, mtp_norm_e_, mtp_e_proj_;
};

Result<Description> describe_qwen4_moe(const weights::HfModel& m, const CreateOptions& options) {
  if (m.family != kId) return invalid_argument("qwen4_moe recipe given '%s'", m.family.c_str());
  const weights::Qwen3Config& c = m.config;
  const weights::Qwen35Hybrid& h = m.hybrid;
  const weights::Qwen4MoeConfig& q4 = m.qwen4_moe;

  ModelSpec s;
  s.name = m.profile ? m.profile->name : "qwen4-moe";
  s.width = static_cast<int>(c.hidden_size);
  s.ffn = static_cast<int>(q4.moe_intermediate_size);
  s.heads = static_cast<int>(c.num_attention_heads);
  s.kv_heads = static_cast<int>(c.num_key_value_heads);
  s.head_dim = static_cast<int>(c.head_dim);
  s.embed_rows = static_cast<int>(c.vocab_size);
  s.sample_rows = options.tokenizer_ids > 0 ? options.tokenizer_ids
                                            : (c.vocab_size == 248320 ? kQwen4TokenizerIds : s.embed_rows);
  if (s.sample_rows > s.embed_rows) s.sample_rows = s.embed_rows;
  s.max_context = static_cast<int>(c.max_position_embeddings);
  s.tied_head = m.tied_head;
  s.rms_eps = c.rms_norm_eps;
  s.rope_theta = c.rope_theta;
  s.rope_dims = static_cast<int>(std::llround(static_cast<double>(s.head_dim) * h.partial_rotary_factor));
  s.score_scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(s.head_dim)));
  s.kv_auto_limit = kKvAutoLimit;

  int n_gdn = 0, n_kv = 0;
  s.schedule.reserve(h.layer_is_linear.size());
  for (bool lin : h.layer_is_linear) {
    s.schedule.push_back(lin ? LayerKind::kGdnSwiglu : LayerKind::kAttnSwiglu);
    if (lin) ++n_gdn;
    else ++n_kv;
  }

  blocks::GdnShape gs;
  gs.k_heads = static_cast<int>(h.linear_num_key_heads);
  gs.v_heads = static_cast<int>(h.linear_num_value_heads);
  gs.head_dim = static_cast<int>(h.linear_key_head_dim);
  gs.conv_kernel = static_cast<int>(h.linear_conv_kernel_dim);
  gs.rms_eps = static_cast<float>(c.rms_norm_eps);
  gs.gate_sigmoid = q4.output_gate_sigmoid;

  const size_t ple_state_bytes =
      q4.ple_layer_ids.empty()
          ? 0
          : up256(static_cast<size_t>((q4.ple_conv_kernel_size - 1) * q4.ngram_size) *
                  static_cast<size_t>(q4.hc_count * c.hidden_size) * 2);

  // Keep the KV layout in sync with the optional drafter loaded below.
  const int total_kv_layers = n_kv + (options.spec_enabled && h.has_mtp ? 1 : 0);
  TS_ASSIGN_OR_RETURN(s.state.kv, lm::kv_layout(options.kv_type, total_kv_layers, s.kv_heads, s.head_dim));
  s.state.fixed.bytes_per_seq = static_cast<size_t>(n_gdn) * gs.layer_state_bytes() + ple_state_bytes;

  ServeSpec sv;
  sv.thinking.temperature = m.generation.has_temperature ? static_cast<float>(m.generation.temperature) : 1.0f;
  sv.thinking.top_p = m.generation.has_top_p ? static_cast<float>(m.generation.top_p) : 0.95f;
  sv.thinking.top_k = m.generation.has_top_k ? static_cast<int>(m.generation.top_k) : 20;
  sv.plain = sv.thinking;
  sv.plain.temperature = 0.7f;
  sv.plain.top_p = 0.8f;
  sv.chat_format = "qwen4";
  sv.profile = &engine::kQwen3;
  for (int64_t id : m.generation.eos_token_ids) sv.stop_ids.push_back(static_cast<engine::TokenId>(id));
  if (sv.stop_ids.empty() && c.eos_token_id >= 0) sv.stop_ids.push_back(static_cast<engine::TokenId>(c.eos_token_id));
  sv.reply.kind = engine::ReplyFormat::Kind::kInlineThink;
  if (s.sample_rows > 248069) {
    sv.reply.think_open = 248068;
    sv.reply.think_close = 248069;
    sv.reply.tool_open = 248058;
    sv.reply.tool_close = 248059;
    sv.reply.forced_close = {198, 248069, 271};
  } else {
    sv.reply.think_open = s.sample_rows - 4;
    sv.reply.think_close = s.sample_rows - 3;
    sv.reply.tool_open = s.sample_rows - 2;
    sv.reply.tool_close = s.sample_rows - 1;
    sv.reply.forced_close = {s.sample_rows - 3};
  }
  sv.reply.end_of_turn = sv.stop_ids;
  sv.reply.stop_on_all_ends = true;
  return Description{std::move(s), std::move(sv)};
}

}  // namespace

Family qwen4_moe_family(Qwen3BlockOptions o) {
  Family f;
  f.id = kId;
  f.describe = describe_qwen4_moe;

  f.create = [o](backend::Device& device, const OpenModel& om, const CreateOptions& options) -> Result<lm::LmModel> {
    if (!o.attention) return unimplemented("qwen4_moe: no attention kernels");
    TS_ASSIGN_OR_RETURN(Description desc, describe_qwen4_moe(om.model, options));
    const ModelSpec& s = desc.spec;
    TS_ASSIGN_OR_RETURN(std::unique_ptr<lm::Attention> attention, o.attention());
    const std::vector<int32_t> ban =
        desc.serve.reply.think_open >= 0 ? std::vector<int32_t>{desc.serve.reply.think_open} : std::vector<int32_t>{};
    TS_ASSIGN_OR_RETURN(std::unique_ptr<lm::BlockSampler> sampler, lm::BlockSampler::create(s.sample_rows, ban));

    const weights::Qwen3Config& cfg = om.model.config;
    const weights::Qwen35Hybrid& hyb = om.model.hybrid;
    const weights::Qwen4MoeConfig& q4 = om.model.qwen4_moe;
    const TensorList& tl = om.folder.tensors();

    // Detect prefix: "model.language_model." (ConditionalGeneration) vs "model." (CausalLM).
    const std::string pre = tl.find("model.language_model.embed_tokens.weight") ? "model.language_model." : "model.";

    Qwen4ImageBuilder ib(tl);
    Qwen4ModelData md;
    md.width = s.width;
    md.hc_count = static_cast<int>(q4.hc_count);
    md.hc_lowrank = static_cast<int>(q4.hc_lowrank);
    md.num_experts = static_cast<int>(q4.num_experts);
    md.top_k = static_cast<int>(q4.num_experts_per_tok);
    md.moe_ffn = static_cast<int>(q4.moe_intermediate_size);
    md.shared_ffn = static_cast<int>(q4.shared_expert_intermediate_size);
    md.norm_topk_prob = q4.norm_topk_prob;
    md.ple_embed_dim = static_cast<int>(q4.ple_embed_dim);
    md.ple_conv_kernel = static_cast<int>(q4.ple_conv_kernel_size);
    md.ple_conv_dilation = static_cast<int>(q4.ngram_size);
    md.indexer_n_heads = static_cast<int>(q4.indexer_n_heads);
    md.indexer_kv_heads = static_cast<int>(q4.indexer_kv_heads);
    md.indexer_head_dim = static_cast<int>(q4.indexer_head_dim);
    md.indexer_budget = static_cast<int>(q4.indexer_budget);
    md.indexer_compress_ratio = static_cast<int>(q4.indexer_compress_ratio);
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
    md.attention.norm_eps = s.rms_eps;
    md.attention.norm_gain_bias = 1.0f;
    md.attention.rope_theta = s.rope_theta;
    md.attention.score_scale = s.score_scale;

    md.gdn.k_heads = static_cast<int>(hyb.linear_num_key_heads);
    md.gdn.v_heads = static_cast<int>(hyb.linear_num_value_heads);
    md.gdn.head_dim = static_cast<int>(hyb.linear_key_head_dim);
    md.gdn.conv_kernel = static_cast<int>(hyb.linear_conv_kernel_dim);
    md.gdn.rms_eps = static_cast<float>(s.rms_eps);
    md.gdn.gate_sigmoid = q4.output_gate_sigmoid;

    const int hc_dim = md.hc_count * md.width;
    const int q_dim = s.heads * s.head_dim;
    const int kv_dim = s.kv_heads * s.head_dim;
    const int gdn_qkv = md.gdn.qkv_dim();
    const int gdn_v = md.gdn.v_dim();
    const int n_layers = static_cast<int>(cfg.num_hidden_layers);

    // Embedding & head.
    const StTensor* emb_t = tl.find(pre + "embed_tokens.weight");
    if (!emb_t || !emb_t->data) return not_found("qwen4: missing embed_tokens.weight");
    md.embedding_q8_0 = (emb_t->dtype == StDType::kU8 && emb_t->shape.size() == 3 && emb_t->shape[2] == 34);
    md.embedding = reinterpret_cast<const uint16_t*>(ib.add_raw(emb_t, !md.embedding_q8_0));
    if (cfg.tie_word_embeddings) {
      md.head.format = blocks::MatrixFormat::kBF16;
      md.head.n = s.embed_rows;
      md.head.k = s.width;
      md.head.data = md.embedding;
    } else {
      TS_ASSIGN_OR_RETURN(md.head, ib.add_linear("lm_head", s.embed_rows, s.width));
    }

    auto load_hc = [&](const std::string& p, bool has_inject, HcWeights* out) -> Status {
      const StTensor* nw = tl.find(p + "hc_norm.weight");
      if (!nw) return not_found("qwen4: missing '%shc_norm.weight'", p.c_str());
      out->hc_norm = reinterpret_cast<const uint16_t*>(ib.add_raw(nw, true));
      if (has_inject) {
        TS_RETURN_IF_ERROR(ib.add_stacked_linears(
            {{p + "input_mix_weight_down", md.hc_lowrank}, {p + "block_inject_weight", md.hc_count}}, hc_dim,
            {&out->down, &out->inject}, &out->down_inject));
      } else {
        TS_ASSIGN_OR_RETURN(out->down, ib.add_linear(p + "input_mix_weight_down", md.hc_lowrank, hc_dim));
      }
      TS_ASSIGN_OR_RETURN(out->up, ib.add_linear(p + "input_mix_weight_up", hc_dim, md.hc_lowrank));
      return Status::ok();
    };

    TS_RETURN_IF_ERROR(load_hc(pre + "hyper_connection_mixer.", false, &md.final_mixer));

    int gdn_idx = 0, kv_idx = 0;
    int total_gdn = 0;
    for (bool lin : hyb.layer_is_linear)
      if (lin) ++total_gdn;
    const size_t ple_state_off = static_cast<size_t>(total_gdn) * md.gdn.layer_state_bytes();

    md.layers.reserve(static_cast<size_t>(n_layers));
    for (int l = 0; l < n_layers; ++l) {
      Qwen4Layer ly;
      ly.is_linear = hyb.layer_is_linear[static_cast<size_t>(l)];
      ly.sub_index = ly.is_linear ? gdn_idx++ : kv_idx++;
      const std::string lp = pre + "layers." + std::to_string(l) + ".";

      // Check PLE layer (config ple_layer_ids is 1-based: layer_idx + 1).
      auto ple_it = std::find(q4.ple_layer_ids.begin(), q4.ple_layer_ids.end(), static_cast<int64_t>(l + 1));
      if (ple_it != q4.ple_layer_ids.end()) {
        const int ple_i = static_cast<int>(ple_it - q4.ple_layer_ids.begin());
        const std::string pp = lp + "ple.";
        ly.ple.present = true;
        ly.ple.state_offset = ple_state_off;
        md.ple_layer_idx = l;
        TS_ASSIGN_OR_RETURN(ly.ple.key_proj, ib.add_linear(pp + "key_proj", hc_dim, md.ple_embed_dim));
        TS_ASSIGN_OR_RETURN(ly.ple.value_proj, ib.add_linear(pp + "value_proj", md.width, md.ple_embed_dim));
        const StTensor* nk = tl.find(pp + "norm_key.weight");
        const StTensor* nq = tl.find(pp + "norm_query.weight");
        const StTensor* nc = tl.find(pp + "norm_conv.weight");
        const StTensor* cw = tl.find(pp + "conv1d.weight");
        if (!nk || !nq || !nc || !cw) return not_found("qwen4: missing PLE norm/conv weights at layer %d", l);
        ly.ple.norm_key = reinterpret_cast<const uint16_t*>(ib.add_raw(nk, true));
        ly.ple.norm_query = reinterpret_cast<const uint16_t*>(ib.add_raw(nq, true));
        ly.ple.norm_conv = reinterpret_cast<const uint16_t*>(ib.add_raw(nc, true));
        ly.ple.conv1d = reinterpret_cast<const uint16_t*>(ib.add_raw(cw, true));
        md.ngram_table = std::make_unique<Qwen4NgramTable>();
        TS_RETURN_IF_ERROR(md.ngram_table->init(om.folder.dir(), pp, cfg, q4, ple_i));
      }

      TS_RETURN_IF_ERROR(load_hc(lp + "attn_hyper_connection.", true, &ly.attn_hc));
      TS_RETURN_IF_ERROR(load_hc(lp + "mlp_hyper_connection.", true, &ly.mlp_hc));

      if (ly.is_linear) {
        const std::string gp = lp + "linear_attn.";
        TS_RETURN_IF_ERROR(ib.add_stacked_linears(
            {{gp + "in_proj_qkv", gdn_qkv}, {gp + "in_proj_z", gdn_v}}, md.width,
            {&ly.in_proj_qkv, &ly.in_proj_z}, &ly.in_proj_qkvz));
        TS_RETURN_IF_ERROR(ib.add_stacked_linears(
            {{gp + "in_proj_a", md.gdn.v_heads}, {gp + "in_proj_b", md.gdn.v_heads}}, md.width,
            {&ly.in_proj_a, &ly.in_proj_b}, &ly.in_proj_ab));
        TS_ASSIGN_OR_RETURN(ly.out_proj, ib.add_linear(gp + "out_proj", md.width, gdn_v));
        const StTensor* cw = tl.find(gp + "conv1d.weight");
        const StTensor* al = tl.find(gp + "A_log");
        const StTensor* db = tl.find(gp + "dt_bias");
        const StTensor* gn = tl.find(gp + "norm.weight");
        if (!cw || !al || !db || !gn) return not_found("qwen4: missing GDN weights at layer %d", l);
        ly.conv_weight = reinterpret_cast<const uint16_t*>(ib.add_raw(cw, true));
        if (al->dtype == StDType::kF32) ly.a_log_f32 = reinterpret_cast<const float*>(ib.add_raw(al, false));
        else ly.a_log_bf16 = reinterpret_cast<const uint16_t*>(ib.add_raw(al, true));
        if (db->dtype == StDType::kF32) ly.dt_bias_f32 = reinterpret_cast<const float*>(ib.add_raw(db, false));
        else ly.dt_bias_bf16 = reinterpret_cast<const uint16_t*>(ib.add_raw(db, true));
        if (gn->dtype == StDType::kF32) ly.gdn_norm_f32 = reinterpret_cast<const float*>(ib.add_raw(gn, false));
        else ly.gdn_norm_bf16 = reinterpret_cast<const uint16_t*>(ib.add_raw(gn, true));
      } else {
        const std::string ap = lp + "self_attn.";
        TS_RETURN_IF_ERROR(ib.add_stacked_linears(
            {{ap + "q_proj", 2 * q_dim, true, s.heads, s.head_dim},
             {ap + "k_proj", kv_dim},
             {ap + "v_proj", kv_dim}},
            md.width, {&ly.q, &ly.k, &ly.v}, &ly.qkv));
        TS_ASSIGN_OR_RETURN(ly.o, ib.add_linear(ap + "o_proj", md.width, q_dim));
        const StTensor* qn = tl.find(ap + "q_norm.weight");
        const StTensor* kn = tl.find(ap + "k_norm.weight");
        if (!qn || !kn) return not_found("qwen4: missing q/k norm at layer %d", l);
        ly.q_norm = reinterpret_cast<const uint16_t*>(ib.add_raw(qn, true));
        ly.k_norm = reinterpret_cast<const uint16_t*>(ib.add_raw(kn, true));
        if (kn->data) {
          std::vector<float> g(static_cast<size_t>(s.head_dim)), scale(static_cast<size_t>(s.head_dim));
          for (int j = 0; j < s.head_dim; ++j) {
            float gv = 0.0f;
            if (kn->dtype == StDType::kF32) std::memcpy(&gv, kn->data + 4 * j, 4);
            else { uint16_t b = 0; std::memcpy(&b, kn->data + 2 * j, 2); gv = bf16_to_f32(b); }
            g[static_cast<size_t>(j)] = gv + 1.0f;
          }
          blocks::kv_pair_scales(g.data(), s.head_dim, scale.data());
          md.attention.pair_scales.push_back(std::move(scale));
        }
        // Optional QSA block-4 sparse attention indexer weights.
        const std::string ip = ap + "indexer.";
        const StTensor* iqk = tl.find(ip + "index_qk_proj.weight");
        if (!iqk) iqk = tl.find(ip + "index_qk_proj.weight_packed");
        const StTensor* iqn = tl.find(ip + "q_layernorm.weight");
        const StTensor* ikn = tl.find(ip + "k_layernorm.weight");
        if (iqk && iqn && ikn && md.indexer_n_heads == 4 && md.indexer_kv_heads == 1 && md.indexer_head_dim == 128 &&
            md.indexer_compress_ratio == 4 && md.indexer_budget >= 256) {
          const int qsa_out = (md.indexer_n_heads + md.indexer_kv_heads) * md.indexer_head_dim;
          auto lr = ib.add_linear(ip + "index_qk_proj", qsa_out, md.width);
          if (lr.is_ok()) {
            ly.indexer_qk = *lr;
            ly.indexer_q_norm = reinterpret_cast<const uint16_t*>(ib.add_raw(iqn, true));
            ly.indexer_k_norm = reinterpret_cast<const uint16_t*>(ib.add_raw(ikn, true));
            ly.has_indexer = true;
            ly.indexer_layer_idx = md.num_qsa_layers++;
          }
        }
      }

      // Sparse MoE + Shared Expert.
      const std::string mp = lp + "mlp.";
      TS_RETURN_IF_ERROR(ib.add_stacked_linears(
          {{mp + "gate", md.num_experts}, {mp + "shared_expert_gate", 1}}, md.width,
          {&ly.router, &ly.shared_exp_gate}, &ly.router_sgate));
      TS_ASSIGN_OR_RETURN(ly.gate_up, ib.add_experts(mp + "experts.gate_up_proj", md.num_experts, 2 * md.moe_ffn, md.width));
      TS_ASSIGN_OR_RETURN(ly.down, ib.add_experts(mp + "experts.down_proj", md.num_experts, md.width, md.moe_ffn));
      TS_ASSIGN_OR_RETURN(ly.shared_gate, ib.add_linear(mp + "shared_expert.gate_proj", md.shared_ffn, md.width));
      TS_ASSIGN_OR_RETURN(ly.shared_up, ib.add_linear(mp + "shared_expert.up_proj", md.shared_ffn, md.width));
      TS_ASSIGN_OR_RETURN(ly.shared_down, ib.add_linear(mp + "shared_expert.down_proj", md.width, md.shared_ffn));

      md.layers.push_back(ly);
    }

    // Optional native MTP drafter (mtp.layers.0 + pre_fc norms + fc_embedding/fc_hidden + hyper_connection_mixer).
    if (options.spec_enabled && hyb.has_mtp) {
      const StTensor* pfe = tl.find("mtp.pre_fc_norm_embedding.weight");
      const StTensor* pfh = tl.find("mtp.pre_fc_norm_hidden.weight");
      if (!pfe || !pfh) return not_found("qwen4: missing mtp.pre_fc_norm_{embedding,hidden}.weight");
      md.mtp.present = true;
      md.mtp.pre_fc_norm_embed = reinterpret_cast<const uint16_t*>(ib.add_raw(pfe, true));
      md.mtp.pre_fc_norm_hidden = reinterpret_cast<const uint16_t*>(ib.add_raw(pfh, true));
      TS_ASSIGN_OR_RETURN(md.mtp.fc_embedding, ib.add_linear("mtp.fc_embedding", md.width, md.width));
      TS_ASSIGN_OR_RETURN(md.mtp.fc_hidden, ib.add_linear("mtp.fc_hidden", md.width, md.width));
      TS_RETURN_IF_ERROR(load_hc("mtp.hyper_connection_mixer.", false, &md.mtp.final_mixer));

      Qwen4Layer& ml = md.mtp.layer;
      ml.is_linear = false;
      ml.sub_index = kv_idx++;
      const std::string mlp_pre = "mtp.layers.0.";
      TS_RETURN_IF_ERROR(load_hc(mlp_pre + "attn_hyper_connection.", true, &ml.attn_hc));
      TS_RETURN_IF_ERROR(load_hc(mlp_pre + "mlp_hyper_connection.", true, &ml.mlp_hc));
      const std::string ap = mlp_pre + "self_attn.";
      TS_RETURN_IF_ERROR(ib.add_stacked_linears(
          {{ap + "q_proj", 2 * q_dim, true, s.heads, s.head_dim},
           {ap + "k_proj", kv_dim},
           {ap + "v_proj", kv_dim}},
          md.width, {&ml.q, &ml.k, &ml.v}, &ml.qkv));
      TS_ASSIGN_OR_RETURN(ml.o, ib.add_linear(ap + "o_proj", md.width, q_dim));
      const StTensor* qn = tl.find(ap + "q_norm.weight");
      const StTensor* kn = tl.find(ap + "k_norm.weight");
      if (!qn || !kn) return not_found("qwen4: missing mtp q/k norm");
      ml.q_norm = reinterpret_cast<const uint16_t*>(ib.add_raw(qn, true));
      ml.k_norm = reinterpret_cast<const uint16_t*>(ib.add_raw(kn, true));
      if (kn->data) {
        std::vector<float> g(static_cast<size_t>(s.head_dim)), scale(static_cast<size_t>(s.head_dim));
        for (int j = 0; j < s.head_dim; ++j) {
          float gv = 0.0f;
          if (kn->dtype == StDType::kF32) std::memcpy(&gv, kn->data + 4 * j, 4);
          else { uint16_t b = 0; std::memcpy(&b, kn->data + 2 * j, 2); gv = bf16_to_f32(b); }
          g[static_cast<size_t>(j)] = gv + 1.0f;
        }
        blocks::kv_pair_scales(g.data(), s.head_dim, scale.data());
        md.attention.pair_scales.push_back(std::move(scale));
      }
      const std::string mp = mlp_pre + "mlp.";
      TS_RETURN_IF_ERROR(ib.add_stacked_linears(
          {{mp + "gate", md.num_experts}, {mp + "shared_expert_gate", 1}}, md.width,
          {&ml.router, &ml.shared_exp_gate}, &ml.router_sgate));
      TS_ASSIGN_OR_RETURN(ml.gate_up, ib.add_experts(mp + "experts.gate_up_proj", md.num_experts, 2 * md.moe_ffn, md.width));
      TS_ASSIGN_OR_RETURN(ml.down, ib.add_experts(mp + "experts.down_proj", md.num_experts, md.width, md.moe_ffn));
      TS_ASSIGN_OR_RETURN(ml.shared_gate, ib.add_linear(mp + "shared_expert.gate_proj", md.shared_ffn, md.width));
      TS_ASSIGN_OR_RETURN(ml.shared_up, ib.add_linear(mp + "shared_expert.up_proj", md.shared_ffn, md.width));
      TS_ASSIGN_OR_RETURN(ml.shared_down, ib.add_linear(mp + "shared_expert.down_proj", md.width, md.shared_ffn));
    }

    NgramOffload effective_offload = options.ngram_offload;
    if (md.ngram_table && effective_offload == NgramOffload::kAuto) {
      size_t free_vram = 0, total_vram = 0;
      const Status ms = device.memory_usage(&free_vram, &total_vram);
      const size_t ngram_bytes = md.ngram_table->table_bytes();
      constexpr size_t kHeadroom = size_t{8} << 30;
      const size_t host_ram = host_ram_bytes();
      if (ms.ok() && free_vram >= ib.total_bytes() + ngram_bytes + kHeadroom) {
        effective_offload = NgramOffload::kGpu;
      } else if (host_ram == 0 || host_ram >= ngram_bytes + kHeadroom) {
        effective_offload = NgramOffload::kRam;
      } else {
        effective_offload = NgramOffload::kDisk;
      }
    }

    if (md.ngram_table) {
      TS_LOG_INFO("%s: uploading %.2f GiB GPU weights (PLE n-gram table %.2f GiB -> %s)", s.name.c_str(),
                  static_cast<double>(ib.total_bytes()) / (1024.0 * 1024.0 * 1024.0),
                  static_cast<double>(md.ngram_table->table_bytes()) / (1024.0 * 1024.0 * 1024.0),
                  ngram_offload_name(effective_offload));
    } else {
      TS_LOG_INFO("%s: uploading %.2f GiB GPU weights", s.name.c_str(),
                  static_cast<double>(ib.total_bytes()) / (1024.0 * 1024.0 * 1024.0));
    }
    backend::Buffer image;
    {
      TS_ASSIGN_OR_RETURN(std::unique_ptr<backend::Stream> stream, device.create_stream());
      TS_ASSIGN_OR_RETURN(image, ib.upload(device, *stream));
      if (md.ngram_table) {
        if (effective_offload == NgramOffload::kGpu) {
          TS_RETURN_IF_ERROR(md.ngram_table->upload_to_gpu(device, *stream));
        } else {
          md.ngram_table->advise_host(effective_offload);
        }
      }
#if defined(TWOSTROKE_HAVE_HIP)
      // Preserve the raw head for prefill and verification. Reserve room for KV and capture.
      if ((device.info().arch == "gfx1151" || device.info().arch == "gfx1201") && !o.all_logits &&
          md.head_rows == 248080 && md.width == 2048 &&
          md.head.format == blocks::MatrixFormat::kFP8 && md.head.scales && !tl.find("lm_head.weight_packed")) {
        size_t free_bytes = 0, total_bytes = 0;
        const auto* w = tl.find("lm_head.weight");
        const size_t min_free = (device.info().arch == "gfx1151") ? (size_t{9} << 30) : (size_t{16} << 30);
        if (w && device.memory_usage(&free_bytes, &total_bytes).is_ok() && free_bytes >= min_free) {
          TS_RETURN_IF_ERROR(pack_head7(device, *stream, *w, md.packed_head));
          TS_LOG_INFO("qwen4: lossless FP8 head ready for %s", device.info().arch.c_str());
        }
      }
#endif
    }
    const uint8_t* base = image.as<uint8_t>();

    // Rebase all device pointers.
    md.embedding = rebase_ptr(base, md.embedding);
    rebase_matrix(base, md.head);
    rebase_hc(base, md.final_mixer);
    for (auto& ly : md.layers) {
      if (ly.ple.present) {
        rebase_matrix(base, ly.ple.key_proj);
        rebase_matrix(base, ly.ple.value_proj);
        ly.ple.norm_key = rebase_ptr(base, ly.ple.norm_key);
        ly.ple.norm_query = rebase_ptr(base, ly.ple.norm_query);
        ly.ple.norm_conv = rebase_ptr(base, ly.ple.norm_conv);
        ly.ple.conv1d = rebase_ptr(base, ly.ple.conv1d);
      }
      rebase_hc(base, ly.attn_hc);
      rebase_hc(base, ly.mlp_hc);
      if (ly.is_linear) {
        rebase_matrix(base, ly.in_proj_qkv);
        rebase_matrix(base, ly.in_proj_z);
        rebase_matrix(base, ly.in_proj_a);
        rebase_matrix(base, ly.in_proj_b);
        rebase_matrix(base, ly.in_proj_qkvz);
        rebase_matrix(base, ly.in_proj_ab);
        rebase_matrix(base, ly.out_proj);
        ly.conv_weight = rebase_ptr(base, ly.conv_weight);
        ly.a_log_bf16 = rebase_ptr(base, ly.a_log_bf16);
        ly.a_log_f32 = rebase_ptr(base, ly.a_log_f32);
        ly.dt_bias_bf16 = rebase_ptr(base, ly.dt_bias_bf16);
        ly.dt_bias_f32 = rebase_ptr(base, ly.dt_bias_f32);
        ly.gdn_norm_bf16 = rebase_ptr(base, ly.gdn_norm_bf16);
        ly.gdn_norm_f32 = rebase_ptr(base, ly.gdn_norm_f32);
      } else {
        rebase_matrix(base, ly.q);
        rebase_matrix(base, ly.k);
        rebase_matrix(base, ly.v);
        rebase_matrix(base, ly.qkv);
        rebase_matrix(base, ly.o);
        ly.q_norm = rebase_ptr(base, ly.q_norm);
        ly.k_norm = rebase_ptr(base, ly.k_norm);
        if (ly.has_indexer) {
          rebase_matrix(base, ly.indexer_qk);
          ly.indexer_q_norm = rebase_ptr(base, ly.indexer_q_norm);
          ly.indexer_k_norm = rebase_ptr(base, ly.indexer_k_norm);
        }
      }
      rebase_matrix(base, ly.router);
      rebase_experts(base, ly.gate_up);
      rebase_experts(base, ly.down);
      rebase_matrix(base, ly.shared_gate);
      rebase_matrix(base, ly.shared_up);
      rebase_matrix(base, ly.shared_down);
      rebase_matrix(base, ly.shared_exp_gate);
      rebase_matrix(base, ly.router_sgate);
    }
    if (md.mtp.present) {
      md.mtp.pre_fc_norm_embed = rebase_ptr(base, md.mtp.pre_fc_norm_embed);
      md.mtp.pre_fc_norm_hidden = rebase_ptr(base, md.mtp.pre_fc_norm_hidden);
      rebase_matrix(base, md.mtp.fc_embedding);
      rebase_matrix(base, md.mtp.fc_hidden);
      rebase_hc(base, md.mtp.final_mixer);
      Qwen4Layer& ml = md.mtp.layer;
      rebase_hc(base, ml.attn_hc);
      rebase_hc(base, ml.mlp_hc);
      rebase_matrix(base, ml.q);
      rebase_matrix(base, ml.k);
      rebase_matrix(base, ml.v);
      rebase_matrix(base, ml.qkv);
      rebase_matrix(base, ml.o);
      ml.q_norm = rebase_ptr(base, ml.q_norm);
      ml.k_norm = rebase_ptr(base, ml.k_norm);
      rebase_matrix(base, ml.router);
      rebase_experts(base, ml.gate_up);
      rebase_experts(base, ml.down);
      rebase_matrix(base, ml.shared_gate);
      rebase_matrix(base, ml.shared_up);
      rebase_matrix(base, ml.shared_down);
      rebase_matrix(base, ml.shared_exp_gate);
      rebase_matrix(base, ml.router_sgate);
    }

    std::unique_ptr<blocks::QwenVisionEncoder> vision;
    if (om.folder.tensors().find("model.visual.pos_embed.weight")) {
      auto vr = blocks::QwenVisionEncoder::create(device, om.folder.tensors(), 1024);
      if (vr.is_ok()) {
        vision = std::move(*vr);
        TS_LOG_INFO("%s: loaded Qwen4 vision encoder (27 ViT blocks, max 1024 image tokens)", s.name.c_str());
      } else {
        TS_LOG_WARN("%s: vision encoder skipped (%s); serving text only", s.name.c_str(), vr.status().message().c_str());
      }
    }

    lm::LmModel m;
    m.id = s.name;
    m.max_context = s.max_context;
    m.prefill_chunk = s.prefill_chunk;
    m.max_prefill_chunk = attention->max_prefill_tokens();
    m.kv_auto_limit = s.kv_auto_limit;
    m.forward = std::make_unique<Qwen4MoeForward>(std::move(md), std::move(image), std::move(attention), std::move(vision));
    m.sampler = std::move(sampler);
    m.ops = std::make_unique<lm::BlockOps>();
    return m;
  };
  return f;
}

}  // namespace family
}  // namespace ts
