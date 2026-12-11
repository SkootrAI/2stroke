// Native min-MSE W4A16_NVFP4 quantizer for 2stroke.
// Reads a BF16/F16/F32 Hugging Face model folder, quantizes eligible 2D language-model linear
// weights to ModelOpt NVFP4 layout (U8 codes, F8_E4M3 per-16 scales, F32 global scale S) using
// per-block minimum-MSE scale search, and writes a sharded Hugging Face folder ready for
// `2stroke pack` or direct `2stroke serve`.
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "blocks/nvfp4_format.h"
#include "core/thread_pool.h"
#include "kernels/dense/dense_format.h"
#include "weights/hf_folder.h"
#include "weights/safetensors.h"

namespace {

using namespace ts;
using namespace ts::weights;

constexpr float kE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
constexpr uint64_t kMaxShardBytes = 4ull << 30;  // 4 GiB per output shard

inline float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

inline float f16_to_f32(uint16_t h) {
  const uint32_t s = (h & 0x8000u) << 16;
  const uint32_t e = (h >> 10) & 0x1fu;
  const uint32_t m = h & 0x3ffu;
  uint32_t u = 0;
  if (e == 0) {
    if (m == 0) {
      u = s;
    } else {
      float f = std::ldexp(static_cast<float>(m), -24);
      return s ? -f : f;
    }
  } else if (e == 31) {
    u = s | 0x7f800000u | (m << 13);
  } else {
    u = s | ((e + 112u) << 23) | (m << 13);
  }
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

inline float load_elem(const uint8_t* data, StDType dtype, size_t idx) {
  if (dtype == StDType::kBF16) {
    uint16_t v;
    std::memcpy(&v, data + idx * 2, 2);
    return bf16_to_f32(v);
  }
  if (dtype == StDType::kF16) {
    uint16_t v;
    std::memcpy(&v, data + idx * 2, 2);
    return f16_to_f32(v);
  }
  float v;
  std::memcpy(&v, data + idx * 4, 4);
  return v;
}

const char* st_dtype_str(StDType t) {
  switch (t) {
    case StDType::kBF16: return "BF16";
    case StDType::kF16: return "F16";
    case StDType::kF32: return "F32";
    case StDType::kF64: return "F64";
    case StDType::kU8: return "U8";
    case StDType::kI8: return "I8";
    case StDType::kI16: return "I16";
    case StDType::kU16: return "U16";
    case StDType::kI32: return "I32";
    case StDType::kU32: return "U32";
    case StDType::kI64: return "I64";
    case StDType::kU64: return "U64";
    case StDType::kF8E4M3: return "F8_E4M3";
    case StDType::kF8E5M2: return "F8_E5M2";
    case StDType::kBool: return "BOOL";
  }
  return "U8";
}

bool ends_with(const std::string& s, const char* suf) {
  const size_t n = std::strlen(suf);
  return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

bool starts_with(const std::string& s, const char* pre) {
  const size_t n = std::strlen(pre);
  return s.size() >= n && s.compare(0, n, pre) == 0;
}

bool contains(const std::string& s, const char* sub) { return s.find(sub) != std::string::npos; }

// Decide whether a tensor should be quantized to NVFP4.
// Keeps embeddings, lm_head, vision tower, MTP drafter, mHC routers, and tiny GDN a/b projections untouched.
bool should_quantize(const StTensor& t) {
  if (t.shape.size() != 2) return false;
  if (t.dtype != StDType::kBF16 && t.dtype != StDType::kF16 && t.dtype != StDType::kF32) return false;
  if (!ends_with(t.name, ".weight")) return false;
  if (t.shape[0] % 16 != 0 || t.shape[1] % 64 != 0) return false;
  if (starts_with(t.name, "model.visual.") || starts_with(t.name, "visual.") || starts_with(t.name, "vision_tower.")) return false;
  if (starts_with(t.name, "mtp.")) return false;
  if (contains(t.name, "embed_tokens") || contains(t.name, "lm_head")) return false;
  if (contains(t.name, "mhc_attn") || contains(t.name, "mhc_ffn")) return false;
  if (contains(t.name, "hyper_connection")) return false;
  if (contains(t.name, "self_attn.indexer")) return false;
  if (contains(t.name, "ngram_embedding")) return false;
  if (contains(t.name, "shared_expert_gate") || ends_with(t.name, ".mlp.gate.weight")) return false;
  if (contains(t.name, "in_proj_a") || contains(t.name, "in_proj_b")) return false;
  if (contains(t.name, "conv1d") || contains(t.name, "norm")) return false;
  return true;
}

bool should_quantize_3d_experts(const StTensor& t) {
  if (t.shape.size() != 3) return false;
  if (t.dtype != StDType::kBF16 && t.dtype != StDType::kF16 && t.dtype != StDType::kF32) return false;
  if (starts_with(t.name, "mtp.")) return false;
  if (!ends_with(t.name, ".experts.gate_up_proj") && !ends_with(t.name, ".experts.down_proj")) return false;
  return (t.shape[0] > 0 && t.shape[1] % 16 == 0 && t.shape[2] % 64 == 0);
}

bool should_quantize_ngram_int8(const StTensor& t) {
  if (t.shape.size() != 2) return false;
  if (t.dtype != StDType::kBF16 && t.dtype != StDType::kF16 && t.dtype != StDType::kF32) return false;
  return contains(t.name, "ngram_embedding") && ends_with(t.name, ".weight");
}

bool should_quantize_inkling_q8(const StTensor& t) {
  if (t.shape.size() != 2 || t.dtype != StDType::kBF16) return false;
  if (!starts_with(t.name, "model.llm.")) return false;
  if (t.name == "model.llm.unembed.weight") return true;
  if (contains(t.name, ".attn.wq_du.weight") || contains(t.name, ".attn.gate_attn.weight") ||
      contains(t.name, ".attn.wr_du.weight") || contains(t.name, ".attn.attn_sink_proj.weight") ||
      contains(t.name, ".attn.wk_dv.weight") || contains(t.name, ".attn.wv_dv.weight") ||
      contains(t.name, ".attn.k_sconv.weight_proj") || contains(t.name, ".attn.v_sconv.weight_proj") ||
      contains(t.name, ".attn.wo_ud.weight")) {
    return true;
  }
  return false;
}

bool is_minicpm5_routed_expert(const StTensor& t) {
  if (t.shape.size() != 2) return false;
  if (t.dtype != StDType::kBF16 && t.dtype != StDType::kF16 && t.dtype != StDType::kF32) return false;
  if (t.shape[0] % 16 != 0 || t.shape[1] % 64 != 0) return false;
  if (!contains(t.name, ".mlp.experts.")) return false;
  return ends_with(t.name, ".gate_proj.weight") || ends_with(t.name, ".up_proj.weight") ||
         ends_with(t.name, ".down_proj.weight");
}

bool is_minicpm5_dense_q8(const StTensor& t) {
  if (t.shape.size() != 2 || t.dtype != StDType::kBF16) return false;
  if (t.name == "lm_head.weight" || t.name == "model.embed_tokens.weight") return true;
  if (contains(t.name, ".self_attn.") &&
      (ends_with(t.name, ".q_proj.weight") || ends_with(t.name, ".k_proj.weight") ||
       ends_with(t.name, ".v_proj.weight") || ends_with(t.name, ".o_proj.weight"))) {
    return true;
  }
  if (contains(t.name, ".mlp.shared_experts.") &&
      (ends_with(t.name, ".gate_proj.weight") || ends_with(t.name, ".up_proj.weight") ||
       ends_with(t.name, ".down_proj.weight"))) {
    return true;
  }
  if (starts_with(t.name, "model.layers.0.mlp.") &&
      (ends_with(t.name, ".gate_proj.weight") || ends_with(t.name, ".up_proj.weight") ||
       ends_with(t.name, ".down_proj.weight"))) {
    return true;
  }
  return false;
}

bool is_dspark_nvfp4(const StTensor& t) {
  if (t.shape.size() != 2) return false;
  if (t.dtype != StDType::kBF16 && t.dtype != StDType::kF16 && t.dtype != StDType::kF32) return false;
  if (t.shape[0] % 16 != 0 || t.shape[1] % 64 != 0) return false;
  if (t.name == "fc.weight" || t.name == "markov_head.markov_w1.weight" ||
      t.name == "markov_head.markov_w2.weight") {
    return true;
  }
  return starts_with(t.name, "layers.") && contains(t.name, ".mlp.") &&
         (ends_with(t.name, ".gate_proj.weight") || ends_with(t.name, ".up_proj.weight") ||
          ends_with(t.name, ".down_proj.weight"));
}

bool is_dspark_q8(const StTensor& t) {
  if (t.shape.size() != 2 || t.dtype != StDType::kBF16) return false;
  return starts_with(t.name, "layers.") && contains(t.name, ".self_attn.") &&
         (ends_with(t.name, ".q_proj.weight") || ends_with(t.name, ".k_proj.weight") ||
          ends_with(t.name, ".v_proj.weight") || ends_with(t.name, ".o_proj.weight"));
}

struct OutTensor {
  std::string name;
  StDType dtype = StDType::kU8;
  std::vector<int64_t> shape;
  std::vector<uint8_t> owned;     // non-empty if newly quantized
  const uint8_t* borrowed = nullptr;  // points into source HfFolder mmap if pass-through
  size_t nbytes = 0;

  const uint8_t* ptr() const { return borrowed ? borrowed : owned.data(); }
};

struct QuantStats {
  double sum_sq_err = 0.0;
  double sum_sq_sig = 0.0;
  uint64_t elements = 0;
};

// Quantize a 2D [out, in] matrix to ModelOpt NVFP4 using per-16-block min-MSE E4M3 scale search.
QuantStats quantize_matrix(const StTensor& src, ThreadPool& pool, std::vector<uint8_t>* out_codes,
                           std::vector<uint8_t>* out_scales, float* out_s) {
  const int64_t rows = src.shape[0];
  const int64_t cols = src.shape[1];
  const int64_t blocks_per_row = cols / 16;

  // Precompute legal positive E4M3 table: codes 0..126 (0x00..0x7E).
  float e4m3_vals[127];
  for (int c = 0; c < 127; ++c) e4m3_vals[c] = blocks::nvfp4::e4m3(static_cast<uint32_t>(c));

  // Pass 1: find matrix amax across rows in parallel.
  std::vector<float> row_amax(static_cast<size_t>(rows), 0.0f);
  pool.parallel_for(0, static_cast<size_t>(rows), [&](size_t r) {
    float mx = 0.0f;
    const size_t base = r * static_cast<size_t>(cols);
    for (int64_t c = 0; c < cols; ++c) {
      const float a = std::fabs(load_elem(src.data, src.dtype, base + static_cast<size_t>(c)));
      if (a > mx) mx = a;
    }
    row_amax[r] = mx;
  });
  float amax = 0.0f;
  for (float v : row_amax)
    if (v > amax) amax = v;
  const float S = std::max(amax / (6.0f * 448.0f), 1e-12f);
  *out_s = S;

  out_codes->assign(static_cast<size_t>(rows) * static_cast<size_t>(cols / 2), 0);
  out_scales->assign(static_cast<size_t>(rows) * static_cast<size_t>(blocks_per_row), 0);

  // Pass 2: quantize every 16-element block with min-MSE E4M3 scale search.
  std::vector<double> row_err(static_cast<size_t>(rows), 0.0);
  std::vector<double> row_sig(static_cast<size_t>(rows), 0.0);

  pool.parallel_for(0, static_cast<size_t>(rows), [&](size_t r) {
    const size_t base = r * static_cast<size_t>(cols);
    uint8_t* codes_row = out_codes->data() + r * static_cast<size_t>(cols / 2);
    uint8_t* scales_row = out_scales->data() + r * static_cast<size_t>(blocks_per_row);
    double r_err = 0.0;
    double r_sig = 0.0;

    float w[16];
    float aw[16];
    for (int64_t b = 0; b < blocks_per_row; ++b) {
      float bmax = 0.0f;
      for (int j = 0; j < 16; ++j) {
        const float v = load_elem(src.data, src.dtype, base + static_cast<size_t>(b * 16 + j));
        w[j] = v;
        const float a = std::fabs(v);
        aw[j] = a;
        if (a > bmax) bmax = a;
        r_sig += static_cast<double>(v) * static_cast<double>(v);
      }
      if (bmax == 0.0f) {
        scales_row[b] = 0;
        std::memset(codes_row + b * 8, 0, 8);
        continue;
      }

      // Target E4M3 scale for naive absmax mapping.
      const float s_target = bmax / (6.0f * S);
      const float* it = std::lower_bound(e4m3_vals + 1, e4m3_vals + 127, s_target);
      int c0 = static_cast<int>(it - e4m3_vals);
      if (c0 > 126) c0 = 126;
      if (c0 < 1) c0 = 1;

      // Search a window around c0 for minimum squared error.
      const int c_lo = std::max(1, c0 - 12);
      const int c_hi = std::min(126, c0 + 4);
      int best_c = c0;
      float best_err = 1e38f;
      uint8_t best_q[16];

      for (int c = c_lo; c <= c_hi; ++c) {
        const float step = e4m3_vals[c] * S;
        const float inv_step = 1.0f / step;
        float err = 0.0f;
        uint8_t q[16];
        for (int j = 0; j < 16; ++j) {
          const float x = aw[j] * inv_step;
          const uint32_t m = static_cast<uint32_t>(x > 0.25f) + static_cast<uint32_t>(x > 0.75f) +
                             static_cast<uint32_t>(x > 1.25f) + static_cast<uint32_t>(x > 1.75f) +
                             static_cast<uint32_t>(x > 2.5f) + static_cast<uint32_t>(x > 3.5f) +
                             static_cast<uint32_t>(x > 5.0f);
          const float recon_abs = kE2M1[m] * step;
          const float diff = aw[j] - recon_abs;
          err += diff * diff;
          q[j] = static_cast<uint8_t>((w[j] < 0.0f && m != 0) ? (m | 8u) : m);
        }
        if (err < best_err) {
          best_err = err;
          best_c = c;
          std::memcpy(best_q, q, 16);
        }
      }

      scales_row[b] = static_cast<uint8_t>(best_c);
      for (int j = 0; j < 8; ++j) {
        codes_row[b * 8 + j] = static_cast<uint8_t>((best_q[2 * j] & 0x0fu) | ((best_q[2 * j + 1] & 0x0fu) << 4));
      }
      r_err += static_cast<double>(best_err);
    }
    row_err[r] = r_err;
    row_sig[r] = r_sig;
  });

  QuantStats st;
  for (size_t r = 0; r < static_cast<size_t>(rows); ++r) {
    st.sum_sq_err += row_err[r];
    st.sum_sq_sig += row_sig[r];
  }
  st.elements = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);
  return st;
}

std::string json_escape(const std::string& s) {
  std::string out = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') out.push_back('\\');
    out.push_back(c);
  }
  out.push_back('"');
  return out;
}

bool write_all(int fd, const void* buf, size_t n) {
  const uint8_t* p = static_cast<const uint8_t*>(buf);
  while (n > 0) {
    const ssize_t w = ::write(fd, p, std::min<size_t>(n, 1u << 30));
    if (w < 0 && errno == EINTR) continue;
    if (w <= 0) return false;
    p += static_cast<size_t>(w);
    n -= static_cast<size_t>(w);
  }
  return true;
}

bool write_shard(const std::string& path, const std::vector<const OutTensor*>& tensors) {
  std::string hdr = "{";
  uint64_t off = 0;
  for (size_t i = 0; i < tensors.size(); ++i) {
    const OutTensor& t = *tensors[i];
    if (i > 0) hdr += ",";
    hdr += json_escape(t.name) + ":{\"dtype\":\"" + st_dtype_str(t.dtype) + "\",\"shape\":[";
    for (size_t d = 0; d < t.shape.size(); ++d) {
      if (d > 0) hdr += ",";
      hdr += std::to_string(t.shape[d]);
    }
    hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + t.nbytes) + "]}";
    off += t.nbytes;
  }
  hdr += "}";
  while (hdr.size() % 8 != 0) hdr.push_back(' ');

  const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
  if (fd < 0) {
    std::fprintf(stderr, "error: open %s: %s\n", path.c_str(), std::strerror(errno));
    return false;
  }
  const uint64_t hlen = hdr.size();
  bool ok = write_all(fd, &hlen, 8) && write_all(fd, hdr.data(), hdr.size());
  for (const OutTensor* t : tensors) {
    if (!ok) break;
    ok = write_all(fd, t->ptr(), t->nbytes);
  }
  if (::close(fd) != 0) ok = false;
  if (!ok) std::fprintf(stderr, "error: write %s failed\n", path.c_str());
  return ok;
}

bool copy_file(const std::string& src, const std::string& dst) {
  std::ifstream in(src, std::ios::binary);
  std::ofstream out(dst, std::ios::binary | std::ios::trunc);
  if (!in || !out) return false;
  out << in.rdbuf();
  return static_cast<bool>(out);
}

bool copy_aux_files(const std::string& in_dir, const std::string& out_dir) {
  DIR* d = ::opendir(in_dir.c_str());
  if (!d) return false;
  while (struct dirent* e = ::readdir(d)) {
    const std::string name = e->d_name;
    if (name == "." || name == "..") continue;
    if (ends_with(name, ".safetensors") || name == "model.safetensors.index.json" ||
        name == "hf_quant_config.json" || name == "DOWNLOAD_MANIFEST.json" || ends_with(name, ".log"))
      continue;
    const std::string sp = in_dir + "/" + name;
    struct stat st;
    if (::stat(sp.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;
    if (!copy_file(sp, out_dir + "/" + name)) {
      ::closedir(d);
      return false;
    }
  }
  ::closedir(d);
  return true;
}

bool emit_q8g(const StTensor& t, const std::string& out_name, int threads, std::vector<OutTensor>* outputs,
              uint64_t* total_out_bytes) {
  const int rows = static_cast<int>(t.shape[0]);
  const int cols = static_cast<int>(t.shape[1]);
  auto qr = kernels::dense::quantize_q8_bf16(reinterpret_cast<const uint16_t*>(t.data), rows, cols,
                                             kernels::dense::kDefaultGroup, kernels::dense::QuantMethod::kMinMse,
                                             threads);
  if (!qr.is_ok()) {
    std::fprintf(stderr, "error: quantize_q8_bf16 failed for %s: %s\n", out_name.c_str(), qr.status().message().c_str());
    return false;
  }
  OutTensor w;
  w.name = out_name;
  w.dtype = StDType::kI8;
  w.shape = t.shape;
  w.nbytes = qr->q.size();
  w.owned.resize(w.nbytes);
  std::memcpy(w.owned.data(), qr->q.data(), w.nbytes);

  OutTensor sc;
  sc.name = out_name + "_q8_scale";
  sc.dtype = StDType::kF32;
  sc.shape = {rows, kernels::dense::groups_per_row(cols, kernels::dense::kDefaultGroup)};
  sc.nbytes = qr->scales.size() * 4;
  sc.owned.resize(sc.nbytes);
  std::memcpy(sc.owned.data(), qr->scales.data(), sc.nbytes);

  *total_out_bytes += w.nbytes + sc.nbytes;
  outputs->push_back(std::move(w));
  outputs->push_back(std::move(sc));
  return true;
}

bool emit_nvfp4(const StTensor& t, const std::string& out_name, ThreadPool& pool, std::vector<OutTensor>* outputs,
                uint64_t* total_out_bytes, QuantStats* total_stats) {
  if (!ends_with(out_name, ".weight")) {
    std::fprintf(stderr, "error: emit_nvfp4 expects '.weight' suffix, got '%s'\n", out_name.c_str());
    return false;
  }
  const std::string base = out_name.substr(0, out_name.size() - 7);  // strip ".weight"
  std::vector<uint8_t> codes, scales;
  float S = 0.0f;
  QuantStats st = quantize_matrix(t, pool, &codes, &scales, &S);
  Status cs = blocks::nvfp4::check_shape(static_cast<int>(t.shape[0]), static_cast<int>(t.shape[1]), out_name.c_str());
  if (cs.is_ok()) cs = blocks::nvfp4::check_s(S, out_name.c_str());
  if (cs.is_ok()) cs = blocks::nvfp4::check_scales(scales.data(), scales.size(), out_name.c_str());
  if (!cs.is_ok()) {
    std::fprintf(stderr, "error: quantized validation failed for %s: %s\n", out_name.c_str(), cs.message().c_str());
    return false;
  }

  total_stats->sum_sq_err += st.sum_sq_err;
  total_stats->sum_sq_sig += st.sum_sq_sig;
  total_stats->elements += st.elements;

  OutTensor w;
  w.name = base + ".weight";
  w.dtype = StDType::kU8;
  w.shape = {t.shape[0], t.shape[1] / 2};
  w.nbytes = codes.size();
  w.owned = std::move(codes);

  OutTensor sc;
  sc.name = base + ".weight_scale";
  sc.dtype = StDType::kF8E4M3;
  sc.shape = {t.shape[0], t.shape[1] / 16};
  sc.nbytes = scales.size();
  sc.owned = std::move(scales);

  OutTensor s2;
  s2.name = base + ".weight_scale_2";
  s2.dtype = StDType::kF32;
  s2.shape = {};
  s2.nbytes = 4;
  s2.owned.resize(4);
  std::memcpy(s2.owned.data(), &S, 4);

  OutTensor is;
  is.name = base + ".input_scale";
  is.dtype = StDType::kF32;
  is.shape = {};
  is.nbytes = 4;
  is.owned.resize(4);
  const float one = 1.0f;
  std::memcpy(is.owned.data(), &one, 4);

  *total_out_bytes += w.nbytes + sc.nbytes + s2.nbytes + is.nbytes;
  outputs->push_back(std::move(w));
  outputs->push_back(std::move(sc));
  outputs->push_back(std::move(s2));
  outputs->push_back(std::move(is));
  return true;
}

void emit_verbatim(const StTensor& t, const std::string& out_name, std::vector<OutTensor>* outputs,
                   uint64_t* total_out_bytes) {
  OutTensor ot;
  ot.name = out_name;
  ot.dtype = t.dtype;
  ot.shape = t.shape;
  ot.borrowed = t.data;
  ot.nbytes = static_cast<size_t>(t.nbytes);
  *total_out_bytes += ot.nbytes;
  outputs->push_back(std::move(ot));
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr,
                 "usage: 2stroke-quantize-nvfp4 <in_hf_dir> <out_hf_dir> "
                 "[--mode=nvfp4|inkling-q8|minicpm5-premix] [--drafter=<dir>] [--threads=N]\n");
    return 2;
  }
  const std::string in_dir = argv[1];
  const std::string out_dir = argv[2];
  std::string mode = "nvfp4";
  std::string drafter_dir;
  int threads = 0;
  bool protect_edge_experts = false;
  bool keep_non_moe = false;
  bool non_moe_fp8 = false;
  bool fp8_lm_head = false;
  bool fp8_hc = false;
  bool q8_embed = false;
  bool ngram_int4 = false;
  for (int i = 3; i < argc; ++i) {
    if (std::strncmp(argv[i], "--threads=", 10) == 0) threads = std::atoi(argv[i] + 10);
    else if (std::strncmp(argv[i], "--mode=", 7) == 0) mode = argv[i] + 7;
    else if (std::strncmp(argv[i], "--drafter=", 10) == 0) drafter_dir = argv[i] + 10;
    else if (std::strcmp(argv[i], "--protect-edge-experts") == 0) protect_edge_experts = true;
    else if (std::strcmp(argv[i], "--keep-non-moe") == 0) keep_non_moe = true;
    else if (std::strcmp(argv[i], "--non-moe-fp8") == 0) non_moe_fp8 = true;
    else if (std::strcmp(argv[i], "--fp8-lm-head") == 0) fp8_lm_head = true;
    else if (std::strcmp(argv[i], "--fp8-hc") == 0) fp8_hc = true;
    else if (std::strcmp(argv[i], "--q8-embed") == 0) q8_embed = true;
    else if (std::strcmp(argv[i], "--ngram-int4") == 0) ngram_int4 = true;
  }
  if (mode != "nvfp4" && mode != "inkling-q8" && mode != "minicpm5-premix") {
    std::fprintf(stderr,
                 "error: unknown --mode='%s' (expected nvfp4, inkling-q8, or minicpm5-premix)\n"
                 "usage: 2stroke-quantize-nvfp4 <in_hf_dir> <out_hf_dir> "
                 "[--mode=nvfp4|inkling-q8|minicpm5-premix] [--drafter=<dir>] [--threads=N]\n",
                 mode.c_str());
    return 2;
  }
  const bool inkling_q8 = (mode == "inkling-q8");
  const bool minicpm5_premix = (mode == "minicpm5-premix");

  if (::mkdir(out_dir.c_str(), 0755) != 0 && errno != EEXIST) {
    std::fprintf(stderr, "error: mkdir %s: %s\n", out_dir.c_str(), std::strerror(errno));
    return 1;
  }

  HfFolder folder;
  Status s = folder.open(in_dir);
  if (!s.is_ok()) {
    std::fprintf(stderr, "error: open %s: %s\n", in_dir.c_str(), s.message().c_str());
    return 1;
  }

  std::vector<std::unique_ptr<SafetensorsFile>> drafter_files;
  if (!drafter_dir.empty()) {
    DIR* d = ::opendir(drafter_dir.c_str());
    if (!d) {
      std::fprintf(stderr, "error: opendir drafter %s: %s\n", drafter_dir.c_str(), std::strerror(errno));
      return 1;
    }
    std::vector<std::string> shard_names;
    while (struct dirent* e = ::readdir(d)) {
      const std::string name = e->d_name;
      if (ends_with(name, ".safetensors")) shard_names.push_back(name);
    }
    ::closedir(d);
    std::sort(shard_names.begin(), shard_names.end());
    if (shard_names.empty()) {
      std::fprintf(stderr, "error: no .safetensors files in drafter %s\n", drafter_dir.c_str());
      return 1;
    }
    for (const std::string& name : shard_names) {
      auto sf = std::make_unique<SafetensorsFile>();
      Status ds = sf->open(drafter_dir + "/" + name);
      if (!ds.is_ok()) {
        std::fprintf(stderr, "error: open drafter %s/%s: %s\n", drafter_dir.c_str(), name.c_str(), ds.message().c_str());
        return 1;
      }
      drafter_files.push_back(std::move(sf));
    }
  }

  const auto& all = folder.tensors().all();
  std::printf("Loaded %zu tensors from %s\n", all.size(), in_dir.c_str());

  ThreadPool pool(threads > 0 ? static_cast<size_t>(threads) : 0);
  std::vector<OutTensor> outputs;
  outputs.reserve(all.size() * 2);

  size_t q_count = 0;
  size_t keep_count = 0;
  uint64_t total_in_bytes = 0;
  uint64_t total_out_bytes = 0;
  QuantStats total_stats;

  for (size_t i = 0; i < all.size(); ++i) {
    const StTensor& t = all[i];
    total_in_bytes += t.nbytes;
    if (minicpm5_premix) {
      if (is_minicpm5_routed_expert(t)) {
        if (!emit_nvfp4(t, t.name, pool, &outputs, &total_out_bytes, &total_stats)) return 1;
        ++q_count;
        if (q_count % 500 == 0) {
          const double snr = 10.0 * std::log10(total_stats.sum_sq_sig / std::max(total_stats.sum_sq_err, 1e-30));
          std::printf("  quantized %zu matrices (running NVFP4 SNR %.2f dB)...\n", q_count, snr);
          std::fflush(stdout);
        }
      } else if (is_minicpm5_dense_q8(t)) {
        if (!emit_q8g(t, t.name, threads, &outputs, &total_out_bytes)) return 1;
        ++q_count;
      } else {
        emit_verbatim(t, t.name, &outputs, &total_out_bytes);
        ++keep_count;
      }
      continue;
    }
    if (inkling_q8) {
      if (!should_quantize_inkling_q8(t)) {
        OutTensor ot;
        ot.name = t.name;
        ot.dtype = t.dtype;
        ot.shape = t.shape;
        ot.borrowed = t.data;
        ot.nbytes = static_cast<size_t>(t.nbytes);
        total_out_bytes += ot.nbytes;
        outputs.push_back(std::move(ot));
        ++keep_count;
        continue;
      }
      const int rows = static_cast<int>(t.shape[0]);
      const int cols = static_cast<int>(t.shape[1]);
      auto qr = kernels::dense::quantize_q8_bf16(reinterpret_cast<const uint16_t*>(t.data), rows, cols,
                                                 kernels::dense::kDefaultGroup, kernels::dense::QuantMethod::kMinMse,
                                                 threads);
      if (!qr.is_ok()) {
        std::fprintf(stderr, "error: quantize_q8_bf16 failed for %s: %s\n", t.name.c_str(), qr.status().message().c_str());
        return 1;
      }
      OutTensor w;
      w.name = t.name;
      w.dtype = StDType::kI8;
      w.shape = t.shape;
      w.nbytes = qr->q.size();
      w.owned.resize(w.nbytes);
      std::memcpy(w.owned.data(), qr->q.data(), w.nbytes);

      OutTensor sc;
      sc.name = t.name + "_q8_scale";
      sc.dtype = StDType::kF32;
      sc.shape = {rows, kernels::dense::groups_per_row(cols, kernels::dense::kDefaultGroup)};
      sc.nbytes = qr->scales.size() * 4;
      sc.owned.resize(sc.nbytes);
      std::memcpy(sc.owned.data(), qr->scales.data(), sc.nbytes);

      total_out_bytes += w.nbytes + sc.nbytes;
      outputs.push_back(std::move(w));
      outputs.push_back(std::move(sc));
      ++q_count;
      if (q_count % 25 == 0) {
        std::printf("  quantized %zu dense matrices to Q8 (group-128 min-MSE)...\n", q_count);
        std::fflush(stdout);
      }
      continue;
    }
    const bool is_edge_layer = contains(t.name, ".layers.0.") || contains(t.name, ".layers.39.");
    if (!inkling_q8 && should_quantize_3d_experts(t) && !(protect_edge_experts && is_edge_layer)) {
      const int64_t E = t.shape[0];
      const int64_t N = t.shape[1];
      const int64_t K = t.shape[2];
      const size_t elem_sz = st_dtype_size(t.dtype);
      const size_t slice_bytes = static_cast<size_t>(N) * static_cast<size_t>(K) * elem_sz;
      const size_t codes_per_e = static_cast<size_t>(N) * static_cast<size_t>(K / 2);
      const size_t scales_per_e = static_cast<size_t>(N) * static_cast<size_t>(K / 16);

      OutTensor w, sc, s2;
      w.name = t.name; w.dtype = StDType::kU8; w.shape = {E, N, K / 2};
      w.nbytes = static_cast<size_t>(E) * codes_per_e; w.owned.resize(w.nbytes);
      sc.name = t.name + "_scale"; sc.dtype = StDType::kF8E4M3; sc.shape = {E, N, K / 16};
      sc.nbytes = static_cast<size_t>(E) * scales_per_e; sc.owned.resize(sc.nbytes);
      s2.name = t.name + "_scale_2"; s2.dtype = StDType::kF32; s2.shape = {E};
      s2.nbytes = static_cast<size_t>(E) * 4; s2.owned.resize(s2.nbytes);

      for (int64_t e = 0; e < E; ++e) {
        StTensor slice = t;
        slice.shape = {N, K};
        slice.data = t.data + static_cast<size_t>(e) * slice_bytes;
        slice.nbytes = slice_bytes;
        std::vector<uint8_t> ec, es;
        float eS = 0.0f;
        QuantStats st = quantize_matrix(slice, pool, &ec, &es, &eS);
        total_stats.sum_sq_err += st.sum_sq_err;
        total_stats.sum_sq_sig += st.sum_sq_sig;
        total_stats.elements += st.elements;
        std::memcpy(w.owned.data() + static_cast<size_t>(e) * codes_per_e, ec.data(), codes_per_e);
        std::memcpy(sc.owned.data() + static_cast<size_t>(e) * scales_per_e, es.data(), scales_per_e);
        std::memcpy(s2.owned.data() + static_cast<size_t>(e) * 4, &eS, 4);
      }
      total_out_bytes += w.nbytes + sc.nbytes + s2.nbytes;
      outputs.push_back(std::move(w));
      outputs.push_back(std::move(sc));
      outputs.push_back(std::move(s2));
      ++q_count;
      const double snr = 10.0 * std::log10(total_stats.sum_sq_sig / std::max(total_stats.sum_sq_err, 1e-30));
      std::printf("  quantized 3D experts %s [%lld, %lld, %lld] -> NVFP4 (running SNR %.2f dB)\n", t.name.c_str(),
                  static_cast<long long>(E), static_cast<long long>(N), static_cast<long long>(K), snr);
      std::fflush(stdout);
      continue;
    }
    if (!inkling_q8 && should_quantize_ngram_int8(t)) {
      const int64_t rows = t.shape[0];
      const int64_t cols = t.shape[1];
      const std::string base = t.name.substr(0, t.name.size() - 7);  // strip ".weight"
      if (ngram_int4 && (cols % 2 == 0)) {
        OutTensor w, sc;
        w.name = t.name; w.dtype = StDType::kU8; w.shape = {rows, cols / 2};
        w.nbytes = static_cast<size_t>(rows) * static_cast<size_t>(cols / 2); w.owned.resize(w.nbytes);
        sc.name = base + ".weight_scale"; sc.dtype = StDType::kF32; sc.shape = {rows};
        sc.nbytes = static_cast<size_t>(rows) * 4; sc.owned.resize(sc.nbytes);
        uint8_t* qdst = w.owned.data();
        float* sdst = reinterpret_cast<float*>(sc.owned.data());
        pool.parallel_for(0, static_cast<size_t>(rows), [&](size_t r) {
          const size_t off = r * static_cast<size_t>(cols);
          const size_t qoff = r * static_cast<size_t>(cols / 2);
          float amax = 0.0f;
          for (int64_t c = 0; c < cols; ++c) {
            const float a = std::fabs(load_elem(t.data, t.dtype, off + static_cast<size_t>(c)));
            if (a > amax) amax = a;
          }
          const float scale = amax > 0.0f ? (amax / 7.0f) : 1.0f;
          const float inv = 1.0f / scale;
          sdst[r] = scale;
          for (int64_t c = 0; c < cols; c += 2) {
            const int q0 = std::max(-7, std::min(7, static_cast<int>(std::lrintf(load_elem(t.data, t.dtype, off + static_cast<size_t>(c)) * inv))));
            const int q1 = std::max(-7, std::min(7, static_cast<int>(std::lrintf(load_elem(t.data, t.dtype, off + static_cast<size_t>(c + 1)) * inv))));
            qdst[qoff + static_cast<size_t>(c / 2)] = static_cast<uint8_t>(((q0 + 8) & 0xf) | (((q1 + 8) & 0xf) << 4));
          }
        });
        total_out_bytes += w.nbytes + sc.nbytes;
        outputs.push_back(std::move(w));
        outputs.push_back(std::move(sc));
        ++q_count;
        continue;
      }
      OutTensor w, sc;
      w.name = t.name; w.dtype = StDType::kI8; w.shape = {rows, cols};
      w.nbytes = static_cast<size_t>(rows) * static_cast<size_t>(cols); w.owned.resize(w.nbytes);
      sc.name = base + ".weight_scale"; sc.dtype = StDType::kF32; sc.shape = {rows};
      sc.nbytes = static_cast<size_t>(rows) * 4; sc.owned.resize(sc.nbytes);
      int8_t* qdst = reinterpret_cast<int8_t*>(w.owned.data());
      float* sdst = reinterpret_cast<float*>(sc.owned.data());
      pool.parallel_for(0, static_cast<size_t>(rows), [&](size_t r) {
        const size_t off = r * static_cast<size_t>(cols);
        float amax = 0.0f;
        for (int64_t c = 0; c < cols; ++c) {
          const float a = std::fabs(load_elem(t.data, t.dtype, off + static_cast<size_t>(c)));
          if (a > amax) amax = a;
        }
        const float scale = amax > 0.0f ? (amax / 127.0f) : 1.0f;
        const float inv = 1.0f / scale;
        sdst[r] = scale;
        for (int64_t c = 0; c < cols; ++c) {
          const float v = load_elem(t.data, t.dtype, off + static_cast<size_t>(c)) * inv;
          const int q = std::max(-127, std::min(127, static_cast<int>(std::lrintf(v))));
          qdst[off + static_cast<size_t>(c)] = static_cast<int8_t>(q);
        }
      });
      total_out_bytes += w.nbytes + sc.nbytes;
      outputs.push_back(std::move(w));
      outputs.push_back(std::move(sc));
      ++q_count;
      continue;
    }
    if (!inkling_q8 && q8_embed && t.shape.size() == 2 && contains(t.name, "embed_tokens") &&
        ends_with(t.name, ".weight") && (t.shape[1] % 32 == 0) &&
        (t.dtype == StDType::kBF16 || t.dtype == StDType::kF16 || t.dtype == StDType::kF32)) {
      const int64_t rows = t.shape[0];
      const int64_t cols = t.shape[1];
      const int64_t nb = cols / 32;
      OutTensor w;
      w.name = t.name;
      w.dtype = StDType::kU8;
      w.shape = {rows, nb, 34};
      w.nbytes = static_cast<size_t>(rows) * static_cast<size_t>(nb) * 34;
      w.owned.resize(w.nbytes);
      auto f32_to_f16 = [](float x) -> uint16_t {
        uint32_t u;
        std::memcpy(&u, &x, 4);
        const uint32_t s = (u >> 16) & 0x8000u;
        int e = static_cast<int>((u >> 23) & 0xffu) - 127 + 15;
        uint32_t m = u & 0x7fffffu;
        if (e <= 0) {
          if (e < -10) return static_cast<uint16_t>(s);
          m |= 0x800000u;
          const uint32_t shift = static_cast<uint32_t>(14 - e);
          const uint32_t round_bit = 1u << (shift - 1);
          return static_cast<uint16_t>(s | ((m + round_bit) >> shift));
        }
        if (e >= 31) return static_cast<uint16_t>(s | 0x7bffu);
        return static_cast<uint16_t>(s | (static_cast<uint32_t>(e) << 10) | ((m + 0x1000u) >> 13));
      };
      pool.parallel_for(0, static_cast<size_t>(rows), [&](size_t r) {
        const size_t row_off = r * static_cast<size_t>(cols);
        uint8_t* dst_row = w.owned.data() + r * static_cast<size_t>(nb) * 34;
        for (int64_t b = 0; b < nb; ++b) {
          float amax = 0.0f;
          for (int c = 0; c < 32; ++c) {
            const float a = std::fabs(load_elem(t.data, t.dtype, row_off + static_cast<size_t>(b * 32 + c)));
            if (a > amax) amax = a;
          }
          const float scale = amax > 0.0f ? (amax / 127.0f) : 0.0f;
          const float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
          const uint16_t d16 = f32_to_f16(scale);
          uint8_t* blk = dst_row + static_cast<size_t>(b) * 34;
          std::memcpy(blk, &d16, 2);
          int8_t* qs = reinterpret_cast<int8_t*>(blk + 2);
          for (int c = 0; c < 32; ++c) {
            const float v = load_elem(t.data, t.dtype, row_off + static_cast<size_t>(b * 32 + c)) * inv;
            qs[c] = static_cast<int8_t>(std::max(-127, std::min(127, static_cast<int>(std::lrintf(v)))));
          }
        }
      });
      total_out_bytes += w.nbytes;
      outputs.push_back(std::move(w));
      ++q_count;
      continue;
    }

    const bool want_fp8_non_moe = !inkling_q8 && non_moe_fp8 && should_quantize(t);
    const bool want_fp8_lm_head = !inkling_q8 && fp8_lm_head && t.shape.size() == 2 && contains(t.name, "lm_head") &&
                                  ends_with(t.name, ".weight") && (t.shape[1] % 16 == 0) &&
                                  (t.dtype == StDType::kBF16 || t.dtype == StDType::kF16 || t.dtype == StDType::kF32);
    const bool want_fp8_hc = !inkling_q8 && fp8_hc && t.shape.size() == 2 && contains(t.name, "hyper_connection") &&
                             ends_with(t.name, ".weight") && (t.shape[1] % 16 == 0) &&
                             (t.dtype == StDType::kBF16 || t.dtype == StDType::kF16 || t.dtype == StDType::kF32);
    if (want_fp8_non_moe || want_fp8_lm_head || want_fp8_hc) {
      const int64_t rows = t.shape[0];
      const int64_t cols = t.shape[1];
      const std::string base = t.name.substr(0, t.name.size() - 7);
      OutTensor w, sc;
      w.name = t.name;
      w.dtype = StDType::kF8E4M3;
      w.shape = {rows, cols};
      w.nbytes = static_cast<size_t>(rows) * static_cast<size_t>(cols);
      w.owned.resize(w.nbytes);
      sc.name = base + ".weight_scale";
      sc.dtype = StDType::kF32;
      sc.shape = {rows};
      sc.nbytes = static_cast<size_t>(rows) * 4;
      sc.owned.resize(sc.nbytes);
      float e4m3_vals[127];
      for (int c = 0; c < 127; ++c) e4m3_vals[c] = blocks::nvfp4::e4m3(static_cast<uint32_t>(c));
      uint8_t* qdst = w.owned.data();
      float* sdst = reinterpret_cast<float*>(sc.owned.data());
      pool.parallel_for(0, static_cast<size_t>(rows), [&](size_t r) {
        const size_t off = r * static_cast<size_t>(cols);
        float amax = 0.0f;
        for (int64_t c = 0; c < cols; ++c) {
          const float a = std::fabs(load_elem(t.data, t.dtype, off + static_cast<size_t>(c)));
          if (a > amax) amax = a;
        }
        const float scale = amax > 0.0f ? (amax / 448.0f) : 1.0f;
        const float inv = 1.0f / scale;
        sdst[r] = scale;
        for (int64_t c = 0; c < cols; ++c) {
          const float v = load_elem(t.data, t.dtype, off + static_cast<size_t>(c)) * inv;
          const uint8_t sign = (v < 0.0f) ? 0x80u : 0x00u;
          const float av = std::fabs(v);
          const float* it = std::lower_bound(e4m3_vals, e4m3_vals + 127, av);
          int idx = static_cast<int>(it - e4m3_vals);
          if (idx >= 127) idx = 126;
          else if (idx > 0 && (av - e4m3_vals[idx - 1]) < (e4m3_vals[idx] - av)) --idx;
          qdst[off + static_cast<size_t>(c)] = sign | static_cast<uint8_t>(idx);
        }
      });
      total_out_bytes += w.nbytes + sc.nbytes;
      outputs.push_back(std::move(w));
      outputs.push_back(std::move(sc));
      ++q_count;
      continue;
    }

    if (keep_non_moe || !should_quantize(t)) {
      OutTensor ot;
      ot.name = t.name;
      ot.dtype = t.dtype;
      ot.shape = t.shape;
      ot.borrowed = t.data;
      ot.nbytes = static_cast<size_t>(t.nbytes);
      total_out_bytes += ot.nbytes;
      outputs.push_back(std::move(ot));
      ++keep_count;
      continue;
    }

    const std::string base = t.name.substr(0, t.name.size() - 7);  // strip ".weight"
    std::vector<uint8_t> codes, scales;
    float S = 0.0f;
    QuantStats st = quantize_matrix(t, pool, &codes, &scales, &S);
    Status cs = blocks::nvfp4::check_shape(static_cast<int>(t.shape[0]), static_cast<int>(t.shape[1]), t.name.c_str());
    if (cs.is_ok()) cs = blocks::nvfp4::check_s(S, t.name.c_str());
    if (cs.is_ok()) cs = blocks::nvfp4::check_scales(scales.data(), scales.size(), t.name.c_str());
    if (!cs.is_ok()) {
      std::fprintf(stderr, "error: quantized validation failed for %s: %s\n", t.name.c_str(), cs.message().c_str());
      return 1;
    }

    total_stats.sum_sq_err += st.sum_sq_err;
    total_stats.sum_sq_sig += st.sum_sq_sig;
    total_stats.elements += st.elements;

    OutTensor w;
    w.name = base + ".weight";
    w.dtype = StDType::kU8;
    w.shape = {t.shape[0], t.shape[1] / 2};
    w.nbytes = codes.size();
    w.owned = std::move(codes);

    OutTensor sc;
    sc.name = base + ".weight_scale";
    sc.dtype = StDType::kF8E4M3;
    sc.shape = {t.shape[0], t.shape[1] / 16};
    sc.nbytes = scales.size();
    sc.owned = std::move(scales);

    OutTensor s2;
    s2.name = base + ".weight_scale_2";
    s2.dtype = StDType::kF32;
    s2.shape = {};
    s2.nbytes = 4;
    s2.owned.resize(4);
    std::memcpy(s2.owned.data(), &S, 4);

    OutTensor is;
    is.name = base + ".input_scale";
    is.dtype = StDType::kF32;
    is.shape = {};
    is.nbytes = 4;
    is.owned.resize(4);
    const float one = 1.0f;
    std::memcpy(is.owned.data(), &one, 4);

    total_out_bytes += w.nbytes + sc.nbytes + s2.nbytes + is.nbytes;
    outputs.push_back(std::move(w));
    outputs.push_back(std::move(sc));
    outputs.push_back(std::move(s2));
    outputs.push_back(std::move(is));
    ++q_count;
    if (q_count % 25 == 0) {
      const double snr = 10.0 * std::log10(total_stats.sum_sq_sig / std::max(total_stats.sum_sq_err, 1e-30));
      std::printf("  quantized %zu matrices (running SNR %.2f dB)...\n", q_count, snr);
      std::fflush(stdout);
    }
  }

  if (!drafter_files.empty()) {
    size_t d_total = 0;
    for (const auto& sf : drafter_files) d_total += sf->tensors().size();
    std::printf("Loaded %zu drafter tensors from %s (%zu file(s))\n", d_total, drafter_dir.c_str(),
                drafter_files.size());
    size_t d_nvfp4 = 0;
    size_t d_q8 = 0;
    size_t d_keep = 0;
    for (const auto& sf : drafter_files) {
      for (const StTensor& t : sf->tensors()) {
        total_in_bytes += t.nbytes;
        const std::string out_name = "dspark." + t.name;
        if (is_dspark_nvfp4(t)) {
          if (!emit_nvfp4(t, out_name, pool, &outputs, &total_out_bytes, &total_stats)) return 1;
          ++q_count;
          ++d_nvfp4;
        } else if (is_dspark_q8(t)) {
          if (!emit_q8g(t, out_name, threads, &outputs, &total_out_bytes)) return 1;
          ++q_count;
          ++d_q8;
        } else {
          emit_verbatim(t, out_name, &outputs, &total_out_bytes);
          ++keep_count;
          ++d_keep;
        }
      }
    }
    std::printf("Bundled DSpark drafter: %zu NVFP4, %zu Q8G, %zu verbatim\n", d_nvfp4, d_q8, d_keep);
  }

  const double final_snr = 10.0 * std::log10(total_stats.sum_sq_sig / std::max(total_stats.sum_sq_err, 1e-30));
  const double rel_rmse = std::sqrt(total_stats.sum_sq_err / std::max(total_stats.sum_sq_sig, 1e-30));
  std::printf("Quantized %zu matrices, kept %zu tensors (%.2f GB -> %.2f GB, SNR %.2f dB, rel-RMSE %.4f)\n",
              q_count, keep_count, static_cast<double>(total_in_bytes) / 1e9,
              static_cast<double>(total_out_bytes) / 1e9, final_snr, rel_rmse);

  // Partition outputs into ~4 GiB shards.
  std::vector<std::vector<const OutTensor*>> shards;
  shards.emplace_back();
  uint64_t shard_bytes = 0;
  for (const OutTensor& ot : outputs) {
    if (!shards.back().empty() && shard_bytes + ot.nbytes > kMaxShardBytes) {
      shards.emplace_back();
      shard_bytes = 0;
    }
    shards.back().push_back(&ot);
    shard_bytes += ot.nbytes;
  }

  std::string index_json = "{\"metadata\":{\"total_size\":" + std::to_string(total_out_bytes) + "},\"weight_map\":{";
  bool first_map = true;
  for (size_t si = 0; si < shards.size(); ++si) {
    char fname[128];
    std::snprintf(fname, sizeof fname, "model-%05zu-of-%05zu.safetensors", si + 1, shards.size());
    std::printf("Writing %s (%zu tensors)...\n", fname, shards[si].size());
    std::fflush(stdout);
    if (!write_shard(out_dir + "/" + fname, shards[si])) return 1;
    for (const OutTensor* t : shards[si]) {
      if (!first_map) index_json += ",";
      first_map = false;
      index_json += json_escape(t->name) + ":" + json_escape(fname);
    }
  }
  index_json += "}}\n";

  {
    std::ofstream idx(out_dir + "/model.safetensors.index.json", std::ios::binary | std::ios::trunc);
    idx << index_json;
    if (!idx) {
      std::fprintf(stderr, "error: failed to write model.safetensors.index.json\n");
      return 1;
    }
  }
  if (!inkling_q8) {
    std::ofstream qf(out_dir + "/hf_quant_config.json", std::ios::binary | std::ios::trunc);
    qf << "{\n"
          "  \"producer\": {\n"
          "    \"name\": \"modelopt\",\n"
          "    \"version\": \"0.35.0\"\n"
          "  },\n"
          "  \"quantization\": {\n"
          "    \"quant_algo\": \"MIXED_PRECISION\"\n"
          "  }\n"
          "}\n";
    if (!qf) {
      std::fprintf(stderr, "error: failed to write hf_quant_config.json\n");
      return 1;
    }
  }
  if (!copy_aux_files(in_dir, out_dir)) {
    std::fprintf(stderr, "error: failed to copy auxiliary files from %s\n", in_dir.c_str());
    return 1;
  }
  if (!drafter_dir.empty()) {
    if (!copy_file(drafter_dir + "/config.json", out_dir + "/dspark_config.json")) {
      std::fprintf(stderr, "error: failed to copy %s/config.json to %s/dspark_config.json\n",
                   drafter_dir.c_str(), out_dir.c_str());
      return 1;
    }
  }

  std::printf("Done! Output written to %s\n", out_dir.c_str());
  return 0;
}
