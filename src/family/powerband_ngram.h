// Optional Powerband gated n-gram conditional memory module (inspired by DeepSeek Engram).
// Self-contained, backend-portable (Metal, CUDA, ROCm), zero-copy mmap over .2sw weights.
// Controlled by --no-powerband / --no-powerband=ngram and --ngram-offload=auto|gpu|ram|disk.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__APPLE__) || defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "core/log.h"
#include "core/status.h"
#include "family/family.h"
#include "weights/hf_folder.h"
#include "weights/safetensors.h"

namespace ts {
namespace family {

class PowerbandNgram {
 public:
  static constexpr int64_t kConfigVersion = 1;
  static constexpr int64_t kConfigElems = 8;

  // Deterministic SplitMix64 n-gram hash shared byte-for-byte with the offline PyTorch trainer.
  static uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
  }

  static int64_t hash_bucket(uint64_t seed, int n, int head, const int32_t* toks, int64_t num_buckets,
                             bool shuffle) {
    uint64_t h = splitmix64(seed ^ (static_cast<uint64_t>(n) * 0x9e3779b97f4a7c15ULL) ^
                            (static_cast<uint64_t>(head) * 0xbf58476d1ce4e5b9ULL));
    for (int i = 0; i < n; ++i) {
      const uint64_t tid = static_cast<uint64_t>(static_cast<uint32_t>(toks[i]));
      h = splitmix64(h ^ (tid + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2)));
    }
    if (shuffle) {
      h = splitmix64(h ^ 0x517cc1b727220a95ULL);
    }
    return static_cast<int64_t>(h % static_cast<uint64_t>(num_buckets));
  }

  bool active() const { return active_; }
  int inject_layer() const { return inject_layer_; }
  int width() const { return width_; }
  int mem_dim() const { return mem_dim_; }
  int64_t num_buckets() const { return num_buckets_; }

  // Loads optional powerband.ngram.* tensors from `tl` (or internal test env TWOSTROKE_TEST_POWERBAND_FILE).
  Status load(const weights::TensorList& tl, int expected_width, NgramOffload offload, bool enabled) {
    active_ = false;
    ext_file_.reset();

    auto find_tensor = [&](const std::string& name) -> const weights::StTensor* {
      if (ext_file_) return ext_file_->find(name);
      return tl.find(name);
    };

    if (const char* ext_path = std::getenv("TWOSTROKE_TEST_POWERBAND_FILE"); ext_path && ext_path[0] != '\0') {
      if (!enabled) {
        TS_LOG_INFO("powerband.ngram: external test file skipped via --no-powerband");
        return Status::ok();
      }
      auto f = std::make_unique<weights::SafetensorsFile>();
      TS_RETURN_IF_ERROR(f->open(ext_path).with_context("TWOSTROKE_TEST_POWERBAND_FILE"));
      ext_file_ = std::move(f);
    }

    const weights::StTensor* cfg_t = find_tensor("powerband.ngram.config");
    if (!cfg_t) return Status::ok();
    if (!enabled) {
      TS_LOG_INFO("powerband.ngram: present in model, disabled via --no-powerband");
      return Status::ok();
    }
    if (cfg_t->dtype != weights::StDType::kI64 || !cfg_t->data || cfg_t->shape.size() != 1 ||
        cfg_t->shape[0] != kConfigElems) {
      return invalid_argument("powerband.ngram.config: expected I64[8]");
    }
    int64_t cfg[kConfigElems] = {};
    std::memcpy(cfg, cfg_t->data, sizeof(cfg));
    if (cfg[0] != kConfigVersion) {
      return invalid_argument("powerband.ngram.config: unsupported version %lld", static_cast<long long>(cfg[0]));
    }
    inject_layer_ = static_cast<int>(cfg[1]);
    ngram_min_ = static_cast<int>(cfg[2]);
    ngram_max_ = static_cast<int>(cfg[3]);
    num_heads_ = static_cast<int>(cfg[4]);
    num_buckets_ = cfg[5];
    mem_dim_ = static_cast<int>(cfg[6]);
    seed_ = static_cast<uint64_t>(cfg[7]);
    width_ = expected_width;

    if (inject_layer_ < 0 || ngram_min_ < 2 || ngram_max_ < ngram_min_ || ngram_max_ > 8 || num_heads_ < 1 ||
        num_buckets_ < 1 || mem_dim_ < 1) {
      return invalid_argument("powerband.ngram.config: invalid dimensions");
    }

    const weights::StTensor* tbl = find_tensor("powerband.ngram.table.weight");
    const weights::StTensor* kp = find_tensor("powerband.ngram.key_proj.weight");
    const weights::StTensor* vp = find_tensor("powerband.ngram.val_proj.weight");
    const weights::StTensor* gs = find_tensor("powerband.ngram.gate_scale");
    if (!tbl || !kp || !vp || !gs || !tbl->data || !kp->data || !vp->data || !gs->data) {
      return not_found("powerband.ngram: missing required weight tensors");
    }
    if (tbl->shape.size() != 2 || tbl->shape[0] != num_buckets_ || tbl->shape[1] != mem_dim_) {
      return invalid_argument("powerband.ngram.table.weight: shape mismatch");
    }
    if (kp->shape.size() != 2 || kp->shape[0] != width_ || kp->shape[1] != mem_dim_ ||
        kp->dtype != weights::StDType::kBF16) {
      return invalid_argument("powerband.ngram.key_proj.weight: expected BF16[%d, %d]", width_, mem_dim_);
    }
    if (vp->shape.size() != 2 || vp->shape[0] != width_ || vp->shape[1] != mem_dim_ ||
        vp->dtype != weights::StDType::kBF16) {
      return invalid_argument("powerband.ngram.val_proj.weight: expected BF16[%d, %d]", width_, mem_dim_);
    }

    size_t table_bytes = 0;
    if (tbl->dtype == weights::StDType::kBF16) {
      table_bf16_ = reinterpret_cast<const uint16_t*>(tbl->data);
      table_i8_ = nullptr;
      table_bytes = static_cast<size_t>(num_buckets_) * static_cast<size_t>(mem_dim_) * sizeof(uint16_t);
    } else if (tbl->dtype == weights::StDType::kI8) {
      const weights::StTensor* sc = find_tensor("powerband.ngram.table.scale");
      if (!sc || !sc->data || sc->shape.size() != 1 || sc->shape[0] != num_buckets_ ||
          (sc->dtype != weights::StDType::kBF16 && sc->dtype != weights::StDType::kF32)) {
        return invalid_argument("powerband.ngram.table.scale: expected BF16/F32[%lld]",
                                static_cast<long long>(num_buckets_));
      }
      table_bf16_ = nullptr;
      table_i8_ = reinterpret_cast<const int8_t*>(tbl->data);
      table_scale_f32_ = (sc->dtype == weights::StDType::kF32) ? reinterpret_cast<const float*>(sc->data) : nullptr;
      table_scale_bf16_ =
          (sc->dtype == weights::StDType::kBF16) ? reinterpret_cast<const uint16_t*>(sc->data) : nullptr;
      table_bytes = static_cast<size_t>(num_buckets_) * static_cast<size_t>(mem_dim_);
    } else {
      return invalid_argument("powerband.ngram.table.weight: unsupported dtype (expected BF16 or I8)");
    }

    // Honor --ngram-offload mmap hints for the table.
#if defined(__APPLE__) || defined(__linux__)
    if (table_bytes > 0) {
      const size_t ps = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
      const uintptr_t addr = reinterpret_cast<uintptr_t>(tbl->data);
      const uintptr_t base = addr & ~(ps - 1);
      const size_t len = (addr - base) + table_bytes;
      const int advice = (offload == NgramOffload::kDisk) ? MADV_RANDOM : MADV_WILLNEED;
      ::madvise(reinterpret_cast<void*>(base), len, advice);
    }
#endif

    // Unpack small projection matrices ([width, mem_dim]) to FP32 host cache for fast CPU gating.
    const size_t proj_elems = static_cast<size_t>(width_) * static_cast<size_t>(mem_dim_);
    key_proj_.resize(proj_elems);
    val_proj_.resize(proj_elems);
    const uint16_t* kp_src = reinterpret_cast<const uint16_t*>(kp->data);
    const uint16_t* vp_src = reinterpret_cast<const uint16_t*>(vp->data);
    for (size_t i = 0; i < proj_elems; ++i) {
      key_proj_[i] = bf16_to_f32(kp_src[i]);
      val_proj_[i] = bf16_to_f32(vp_src[i]);
    }

    if (gs->dtype == weights::StDType::kF32) {
      std::memcpy(&gate_scale_, gs->data, sizeof(float));
    } else if (gs->dtype == weights::StDType::kBF16) {
      uint16_t b = 0;
      std::memcpy(&b, gs->data, sizeof(b));
      gate_scale_ = bf16_to_f32(b);
    } else {
      return invalid_argument("powerband.ngram.gate_scale: expected F32 or BF16");
    }

    const char* shuf_env = std::getenv("TWOSTROKE_TEST_POWERBAND_SHUFFLE");
    shuffle_ = (shuf_env && shuf_env[0] == '1');
    active_ = true;

    TS_LOG_INFO("powerband.ngram: active at layer %d (%d-%d-grams, %d heads, %lld buckets x %d, %.1f MiB%s)",
           inject_layer_, ngram_min_, ngram_max_, num_heads_, static_cast<long long>(num_buckets_), mem_dim_,
           static_cast<double>(table_bytes) / (1024.0 * 1024.0), shuffle_ ? ", TEST SHUFFLE ON" : "");
    return Status::ok();
  }

  // Applies gated n-gram memory update in-place to host BF16 buffer `h_bf16` ([T, ld], active width `width_`).
  void apply_host_bf16(uint16_t* h_bf16, int ld, int T, const int32_t* input_ids, const int32_t* row_seq,
                       const int32_t* row_ntok, const int32_t* row_tok0, int rows) {
    if (!active_ || T <= 0 || !input_ids || !row_seq || !row_ntok || !row_tok0 || rows <= 0) return;

    const int total_heads = (ngram_max_ - ngram_min_ + 1) * num_heads_;
    const float inv_sqrt_heads = 1.0f / std::sqrt(static_cast<float>(total_heads));
    const float inv_sqrt_w = 1.0f / std::sqrt(static_cast<float>(width_));
    const int hist_cap = ngram_max_ - 1;

    std::vector<float> e(static_cast<size_t>(mem_dim_), 0.0f);
    std::vector<float> k(static_cast<size_t>(width_), 0.0f);
    std::vector<float> v(static_cast<size_t>(width_), 0.0f);
    int32_t window[8] = {};

    for (int r = 0; r < rows; ++r) {
      const int seq_id = row_seq[r];
      const int ntok = row_ntok[r];
      const int tok0 = row_tok0[r];
      auto& hist = seq_hist_[seq_id];

      for (int j = 0; j < ntok; ++j) {
        const int t = tok0 + j;
        if (t < 0 || t >= T) continue;
        const int32_t cur_tok = input_ids[t];

        // Build trailing window [hist..., cur_tok] of length up to ngram_max_.
        const int hlen = static_cast<int>(hist.size());
        const int wlen = std::min(ngram_max_, hlen + 1);
        for (int i = 0; i < wlen - 1; ++i) {
          window[i] = hist[static_cast<size_t>(hlen - (wlen - 1) + i)];
        }
        window[wlen - 1] = cur_tok;

        // Gather hashed n-gram vectors into e[0..mem_dim_-1].
        std::fill(e.begin(), e.end(), 0.0f);
        int hits = 0;
        for (int n = ngram_min_; n <= ngram_max_; ++n) {
          if (wlen < n) continue;
          const int32_t* suffix = window + (wlen - n);
          for (int hd = 0; hd < num_heads_; ++hd) {
            const int64_t b = hash_bucket(seed_, n, hd, suffix, num_buckets_, shuffle_);
            accumulate_row(b, e.data());
            ++hits;
          }
        }

        if (hits > 0 && gate_scale_ != 0.0f) {
          for (int d = 0; d < mem_dim_; ++d) e[static_cast<size_t>(d)] *= inv_sqrt_heads;

          // k = key_proj @ e, dot = h . k / sqrt(width)
          uint16_t* h_row = h_bf16 + static_cast<size_t>(t) * static_cast<size_t>(ld);
          float dot = 0.0f;
          for (int i = 0; i < width_; ++i) {
            const float* kp_row = key_proj_.data() + static_cast<size_t>(i) * static_cast<size_t>(mem_dim_);
            float acc = 0.0f;
            for (int d = 0; d < mem_dim_; ++d) acc += kp_row[d] * e[static_cast<size_t>(d)];
            k[static_cast<size_t>(i)] = acc;
            dot += bf16_to_f32(h_row[i]) * acc;
          }
          const float alpha = 1.0f / (1.0f + std::exp(-dot * inv_sqrt_w));
          const float coeff = gate_scale_ * alpha;

          // h += coeff * (val_proj @ e)
          for (int i = 0; i < width_; ++i) {
            const float* vp_row = val_proj_.data() + static_cast<size_t>(i) * static_cast<size_t>(mem_dim_);
            float acc = 0.0f;
            for (int d = 0; d < mem_dim_; ++d) acc += vp_row[d] * e[static_cast<size_t>(d)];
            v[static_cast<size_t>(i)] = acc;
            h_row[i] = f32_to_bf16(bf16_to_f32(h_row[i]) + coeff * acc);
          }
        }

        // Update trailing token history for this sequence.
        if (hist_cap > 0) {
          if (static_cast<int>(hist.size()) >= hist_cap) hist.erase(hist.begin());
          hist.push_back(cur_tok);
        }
      }
    }
  }

  void clear_seq(int seq_id) { seq_hist_.erase(seq_id); }

 private:
  static inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
  }

  static inline uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t r = 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + r) >> 16);
  }

  void accumulate_row(int64_t bucket, float* dst) const {
    const size_t off = static_cast<size_t>(bucket) * static_cast<size_t>(mem_dim_);
    if (table_bf16_) {
      const uint16_t* row = table_bf16_ + off;
      for (int d = 0; d < mem_dim_; ++d) dst[d] += bf16_to_f32(row[d]);
    } else if (table_i8_) {
      const float sc = table_scale_f32_ ? table_scale_f32_[bucket] : bf16_to_f32(table_scale_bf16_[bucket]);
      const int8_t* row = table_i8_ + off;
      for (int d = 0; d < mem_dim_; ++d) dst[d] += static_cast<float>(row[d]) * sc;
    }
  }

  bool active_ = false;
  bool shuffle_ = false;
  int inject_layer_ = 1;
  int ngram_min_ = 2;
  int ngram_max_ = 4;
  int num_heads_ = 2;
  int64_t num_buckets_ = 0;
  int mem_dim_ = 0;
  int width_ = 0;
  uint64_t seed_ = 0;
  float gate_scale_ = 0.0f;

  const uint16_t* table_bf16_ = nullptr;
  const int8_t* table_i8_ = nullptr;
  const float* table_scale_f32_ = nullptr;
  const uint16_t* table_scale_bf16_ = nullptr;

  std::unique_ptr<weights::SafetensorsFile> ext_file_;
  std::vector<float> key_proj_;
  std::vector<float> val_proj_;
  std::unordered_map<int, std::vector<int32_t>> seq_hist_;
};

}  // namespace family
}  // namespace ts
