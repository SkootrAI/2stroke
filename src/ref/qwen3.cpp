#include "ref/qwen3.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "ref/gemm.h"
#include "ref/numeric.h"
#include "ref/parallel.h"
#include "server/json.h"

namespace ts {
namespace ref {
namespace qwen3 {

namespace {

// The same bytes read with the first index fastest: W[n][k] = p[k * rows + n].
class ColumnMajorRows : public RowSource {
 public:
  ColumnMajorRows(const uint16_t* p, int64_t rows, int64_t cols) : p_(p), rows_(rows), cols_(cols) {}
  int64_t rows() const override { return rows_; }
  int64_t cols() const override { return cols_; }
  void fill(int64_t n0, int64_t count, float* dst) const override {
    for (int64_t k = 0; k < cols_; ++k)
      for (int64_t n = 0; n < count; ++n) dst[n * cols_ + k] = bf16_to_float(p_[k * rows_ + n0 + n]);
  }

 private:
  const uint16_t* p_;
  int64_t rows_, cols_;
};

double mean_square(const float* x, int64_t n) {
  double s = 0.0;
  for (int64_t i = 0; i < n; ++i) s += static_cast<double>(x[i]) * x[i];
  return s / static_cast<double>(n);
}

// Normalizes one head vector in place.
void qk_normalize(float* x, const uint16_t* gain, int64_t n, QkNorm kind, double eps, EpsPlace place) {
  switch (kind) {
    case QkNorm::kNone: return;
    case QkNorm::kRms: rms_norm(x, gain, n, eps, place, x); return;
    case QkNorm::kLayerNorm: {
      double mean = 0.0;
      for (int64_t i = 0; i < n; ++i) mean += x[i];
      mean /= static_cast<double>(n);
      for (int64_t i = 0; i < n; ++i) x[i] = static_cast<float>(x[i] - mean);
      rms_norm(x, gain, n, eps, place, x);
      return;
    }
    case QkNorm::kL2: {
      const double l2 = std::sqrt(mean_square(x, n) * static_cast<double>(n) + eps);
      for (int64_t i = 0; i < n; ++i) x[i] = static_cast<float>(bf16_to_float(gain[i]) * (x[i] / l2));
      return;
    }
  }
}

// Copies head c out of a row of `count` heads.
void take_head(const float* src, int64_t c, int64_t count, int64_t d, bool interleaved, float* dst) {
  if (interleaved)
    for (int64_t j = 0; j < d; ++j) dst[j] = src[c + count * j];
  else
    std::memcpy(dst, src + c * d, static_cast<size_t>(d) * sizeof(float));
}

void put_head(const float* src, int64_t c, int64_t count, int64_t d, bool interleaved, float* dst) {
  if (interleaved)
    for (int64_t j = 0; j < d; ++j) dst[c + count * j] = src[j];
  else
    std::memcpy(dst + c * d, src, static_cast<size_t>(d) * sizeof(float));
}

// Rotates one head vector in place; cs holds (cos, sin) of the d/2 pairs.
void rotate(float* x, const float* cs, int64_t d, RopeLayout layout) {
  const int64_t half = d / 2;
  for (int64_t i = 0; i < half; ++i) {
    const int64_t a = layout == RopeLayout::kAdjacent ? 2 * i : i;
    const int64_t b = layout == RopeLayout::kAdjacent ? 2 * i + 1 : i + half;
    const float u = x[a], w = x[b], c = cs[2 * i], s = cs[2 * i + 1];
    x[a] = u * c - w * s;
    x[b] = u * s + w * c;
  }
}

void add_scaled(Mat& x, const Mat& y, float scale) {
  for (size_t i = 0; i < x.v.size(); ++i) x.v[i] += scale * y.v[i];
}

// Reads n values at a byte offset; short reads are continued.
Status read_values(int fd, uint64_t offset, int64_t n, uint16_t* dst) {
  char* p = reinterpret_cast<char*>(dst);
  uint64_t left = static_cast<uint64_t>(n) * sizeof(uint16_t);
  while (left > 0) {
    const ssize_t got = ::pread(fd, p, std::min<uint64_t>(left, 1u << 26), static_cast<off_t>(offset));
    if (got < 0 && errno == EINTR) continue;
    if (got < 0) return io_error("pread: %s", std::strerror(errno));
    if (got == 0) return io_error("pread: the file ends early");
    p += got;
    offset += static_cast<uint64_t>(got);
    left -= static_cast<uint64_t>(got);
  }
  return Status::ok();
}

}  // namespace

void rms_norm(const float* x, const uint16_t* gain, int64_t n, double eps, EpsPlace place, float* out) {
  const double m = mean_square(x, n);
  double r = 0.0;
  switch (place) {
    case EpsPlace::kInside: r = std::sqrt(m + eps); break;
    case EpsPlace::kOutside: r = std::sqrt(m) + eps; break;
    case EpsPlace::kMax: r = std::max(std::sqrt(m), eps); break;
  }
  const float inv = static_cast<float>(1.0 / r);
  for (int64_t i = 0; i < n; ++i) out[i] = (gain ? bf16_to_float(gain[i]) : 1.0f) * (x[i] * inv);
}

Status Config::validate() const {
  if (hidden <= 0 || layers <= 0 || heads <= 0 || kv_heads <= 0 || head_dim <= 0 || ffn <= 0 || vocab <= 0)
    return invalid_argument("qwen3 config: sizes must be positive");
  if (heads % kv_heads != 0)
    return invalid_argument("qwen3 config: %lld heads do not divide into %lld groups", (long long)heads,
                            (long long)kv_heads);
  if (hidden % 16 != 0 || ffn % 16 != 0 || head_dim % 16 != 0)
    return unimplemented("qwen3 config: hidden, intermediate and head sizes must be multiples of 16");
  if (!(rms_eps > 0) || !(rope_theta > 1)) return invalid_argument("qwen3 config: bad rms_norm_eps or rope_theta");
  return Status::ok();
}

Result<Config> parse_config(std::string_view json_text) {
  TS_ASSIGN_OR_RETURN(json::Value root, json::parse(json_text));
  Config c;
  auto integer = [&](const char* key, int64_t* out) {
    const json::Value* v = root.find(key);
    return v && v->is_integer() && v->get_int64(out);
  };
  auto number = [&](const char* key, double* out) {
    const json::Value* v = root.find(key);
    if (!v || !v->is_number()) return false;
    *out = v->as_double();
    return true;
  };
  auto text_is = [&](const char* key, const char* want) {
    const json::Value* v = root.find(key);
    return v && v->is_string() && v->as_string() == want;
  };
  auto is_false = [&](const char* key) {
    const json::Value* v = root.find(key);
    return v && v->is_bool() && !v->as_bool();
  };
  auto absent_or_null = [&](const char* key) {
    const json::Value* v = root.find(key);
    return !v || v->is_null();
  };
  if (!text_is("model_type", "qwen3")) return unimplemented("config.json: model_type is not qwen3");
  if (!text_is("hidden_act", "silu")) return unimplemented("config.json: hidden_act is not silu");
  if (!is_false("attention_bias")) return unimplemented("config.json: attention_bias is not false");
  if (!is_false("use_sliding_window")) return unimplemented("config.json: use_sliding_window is not false");
  if (!absent_or_null("rope_scaling")) return unimplemented("config.json: rope_scaling is set");
  if (!absent_or_null("sliding_window")) return unimplemented("config.json: sliding_window is set");
  if (!integer("hidden_size", &c.hidden) || !integer("num_hidden_layers", &c.layers) ||
      !integer("num_attention_heads", &c.heads) || !integer("num_key_value_heads", &c.kv_heads) ||
      !integer("head_dim", &c.head_dim) || !integer("intermediate_size", &c.ffn) || !integer("vocab_size", &c.vocab) ||
      !number("rms_norm_eps", &c.rms_eps) || !number("rope_theta", &c.rope_theta))
    return invalid_argument("config.json: a size, rms_norm_eps or rope_theta is missing");
  const json::Value* tie = root.find("tie_word_embeddings");
  if (!tie || !tie->is_bool()) return invalid_argument("config.json: tie_word_embeddings is missing");
  c.tied_head = tie->as_bool();
  TS_RETURN_IF_ERROR(c.validate());
  return c;
}

Model::~Model() { close_files(); }

void Model::close_files() {
  for (int fd : fds_) ::close(fd);
  fds_.clear();
}

Status Model::bind(const Config& config, const std::vector<const weights::SafetensorsFile*>& files) {
  stream_ = false;
  return bind_all(config, files);
}

Status Model::bind_stream(const Config& config, const std::vector<const weights::SafetensorsFile*>& files) {
  stream_ = true;
  return bind_all(config, files);
}

Status Model::bind_all(const Config& config, const std::vector<const weights::SafetensorsFile*>& files) {
  TS_RETURN_IF_ERROR(config.validate());
  cfg_ = config;
  close_files();
  embed_ = head_ = Matrix();
  final_norm_ = nullptr;
  layers_.assign(static_cast<size_t>(cfg_.layers), Layer());
  layer_tensors_.assign(static_cast<size_t>(cfg_.layers), Tensors());
  head_tensors_ = Tensors();
  if (stream_)
    for (const weights::SafetensorsFile* f : files) {
      const int fd = ::open(f->path().c_str(), O_RDONLY | O_CLOEXEC);
      if (fd < 0) return io_error("%s: open: %s", f->path().c_str(), std::strerror(errno));
      fds_.push_back(fd);
    }
  size_t bound = 0;
  auto find = [&](const std::string& name, const std::vector<int64_t>& shape) -> Result<Source> {
    for (size_t i = 0; i < files.size(); ++i) {
      if (!files[i]->find(name)) continue;
      TS_ASSIGN_OR_RETURN(const weights::StTensor* t, files[i]->get(name, weights::StDType::kBF16, shape));
      Source s;
      s.n = t->numel();
      if (stream_) {
        s.fd = fds_[i];
        s.offset = files[i]->data_offset() + t->begin;
      } else {
        if (reinterpret_cast<uintptr_t>(t->data) % alignof(uint16_t) != 0)
          return invalid_argument("%s: data is not 2-byte aligned", name.c_str());
        s.p = reinterpret_cast<const uint16_t*>(t->data);
      }
      ++bound;
      return s;
    }
    return not_found("tensor %s is missing", name.c_str());
  };
  // Points *out at the tensor now (full mode), or whenever `group` is loaded.
  auto attach = [&](Tensors& group, const std::string& name, const std::vector<int64_t>& shape,
                    const uint16_t** out) -> Status {
    TS_ASSIGN_OR_RETURN(Source s, find(name, shape));
    if (stream_)
      group.slots.push_back({out, s});
    else
      *out = s.p;
    return Status::ok();
  };
  auto mat = [&](Tensors& group, const std::string& name, int64_t rows, int64_t cols, Matrix* out) -> Status {
    TS_RETURN_IF_ERROR(attach(group, name, {rows, cols}, &out->p));
    out->rows = rows;
    out->cols = cols;
    return Status::ok();
  };
  const int64_t D = cfg_.hidden, d = cfg_.head_dim, F = cfg_.ffn;
  TS_ASSIGN_OR_RETURN(embed_src_, find("model.embed_tokens.weight", {cfg_.vocab, D}));
  embed_.p = embed_src_.p;
  embed_.rows = cfg_.vocab;
  embed_.cols = D;
  TS_ASSIGN_OR_RETURN(Source norm_src, find("model.norm.weight", {D}));
  final_norm_ = norm_src.p;
  if (stream_) {
    norm_bytes_.resize(static_cast<size_t>(D));
    TS_RETURN_IF_ERROR(read_values(norm_src.fd, norm_src.offset, D, norm_bytes_.data()));
    final_norm_ = norm_bytes_.data();
  }
  for (int64_t l = 0; l < cfg_.layers; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    Layer& L = layers_[static_cast<size_t>(l)];
    Tensors& g = layer_tensors_[static_cast<size_t>(l)];
    TS_RETURN_IF_ERROR(attach(g, p + "input_layernorm.weight", {D}, &L.input_norm));
    TS_RETURN_IF_ERROR(attach(g, p + "post_attention_layernorm.weight", {D}, &L.post_norm));
    TS_RETURN_IF_ERROR(attach(g, p + "self_attn.q_norm.weight", {d}, &L.q_norm));
    TS_RETURN_IF_ERROR(attach(g, p + "self_attn.k_norm.weight", {d}, &L.k_norm));
    TS_RETURN_IF_ERROR(mat(g, p + "self_attn.q_proj.weight", cfg_.q_dim(), D, &L.q));
    TS_RETURN_IF_ERROR(mat(g, p + "self_attn.k_proj.weight", cfg_.kv_dim(), D, &L.k));
    TS_RETURN_IF_ERROR(mat(g, p + "self_attn.v_proj.weight", cfg_.kv_dim(), D, &L.v));
    TS_RETURN_IF_ERROR(mat(g, p + "self_attn.o_proj.weight", D, cfg_.q_dim(), &L.o));
    TS_RETURN_IF_ERROR(mat(g, p + "mlp.gate_proj.weight", F, D, &L.gate));
    TS_RETURN_IF_ERROR(mat(g, p + "mlp.up_proj.weight", F, D, &L.up));
    TS_RETURN_IF_ERROR(mat(g, p + "mlp.down_proj.weight", D, F, &L.down));
  }
  bool stored_head = false;
  size_t total = 0;
  for (const weights::SafetensorsFile* f : files) {
    total += f->tensors().size();
    stored_head = stored_head || f->find("lm_head.weight");
  }
  if (stored_head || !cfg_.tied_head) {
    TS_RETURN_IF_ERROR(mat(head_tensors_, "lm_head.weight", cfg_.vocab, D, &head_));
  } else {
    head_ = embed_;
    if (stream_) head_tensors_.slots.push_back({&head_.p, embed_src_});
  }
  if (cfg_.tied_head && stored_head) {
    bool same = true;
    if (stream_) {
      const Source& h = head_tensors_.slots.back().src;
      const int64_t block = std::min<int64_t>(cfg_.vocab * D, 1 << 22);
      std::vector<uint16_t> a(static_cast<size_t>(block)), b(static_cast<size_t>(block));
      for (int64_t i = 0; same && i < h.n; i += block) {
        const int64_t n = std::min(block, h.n - i);
        TS_RETURN_IF_ERROR(read_values(h.fd, h.offset + static_cast<uint64_t>(2 * i), n, a.data()));
        TS_RETURN_IF_ERROR(read_values(embed_src_.fd, embed_src_.offset + static_cast<uint64_t>(2 * i), n, b.data()));
        same = std::memcmp(a.data(), b.data(), static_cast<size_t>(2 * n)) == 0;
      }
    } else {
      same = std::memcmp(head_.p, embed_.p, static_cast<size_t>(cfg_.vocab * D) * 2) == 0;
    }
    if (!same) return invalid_argument("the head is tied, but the stored lm_head.weight differs from the embedding");
  }
  if (total != bound) return invalid_argument("%zu tensors in the files, %zu in the model", total, bound);
  return Status::ok();
}

Status Model::load(Tensors& t) {
  if (!t.bytes.empty()) return Status::ok();
  for (const Slot& s : t.slots) {
    std::vector<uint16_t> b(static_cast<size_t>(s.src.n));
    const Status st = read_values(s.src.fd, s.src.offset, s.src.n, b.data());
    if (!st.is_ok()) {
      drop(t);
      return st;
    }
#ifdef POSIX_FADV_DONTNEED
    posix_fadvise(s.src.fd, static_cast<off_t>(s.src.offset), static_cast<off_t>(2 * s.src.n), POSIX_FADV_DONTNEED);
#endif
    *s.p = b.data();
    t.bytes.push_back(std::move(b));
  }
  return Status::ok();
}

void Model::drop(Tensors& t) {
  for (const Slot& s : t.slots) *s.p = nullptr;
  std::vector<std::vector<uint16_t>>().swap(t.bytes);
}

Status Model::load_layer(int layer) { return load(layer_tensors_[static_cast<size_t>(layer)]); }
void Model::drop_layer(int layer) { drop(layer_tensors_[static_cast<size_t>(layer)]); }
Status Model::load_head() { return load(head_tensors_); }
void Model::drop_head() { drop(head_tensors_); }

Result<std::vector<Mat>> Model::run_all(const std::vector<Run>& runs) {
  const Conventions saved = conv;
  auto chunks_of = [](const Run& r) {
    return r.chunks.empty() ? std::vector<int64_t>{static_cast<int64_t>(r.ids.size())} : r.chunks;
  };
  std::vector<Mat> x;
  for (const Run& r : runs) {
    int64_t sum = 0;
    for (int64_t c : chunks_of(r)) {
      if (c <= 0) return invalid_argument("run_all: empty chunk");
      sum += c;
    }
    if (sum != static_cast<int64_t>(r.ids.size())) return invalid_argument("run_all: the chunks do not add up");
    for (int64_t id : r.ids)
      if (id < 0 || id >= cfg_.vocab) return out_of_range("run_all: token id %lld", (long long)id);
  }
  auto slice = [](const Mat& m, int64_t row0, int64_t rows) {
    Mat s(rows, m.cols);
    std::copy(m.row(row0), m.row(row0) + rows * m.cols, s.data());
    return s;
  };
  // fn(chunk of `in`, first row) for every chunk of a run; the results replace the rows of `in`.
  auto each_chunk = [&](const Run& r, Mat& m, const std::function<Mat(const Mat&, int64_t)>& fn) {
    int64_t n0 = 0;
    for (int64_t c : chunks_of(r)) {
      const Mat y = fn(slice(m, n0, c), n0);
      std::copy(y.v.begin(), y.v.end(), m.row(n0));
      n0 += c;
    }
  };
  for (const Run& r : runs) {
    conv = r.conv;
    x.push_back(embed(r.ids));
    if (r.tap) each_chunk(r, x.back(), [&](const Mat& m, int64_t) { r.tap(-1, "embed", m); return m; });
  }
  Status status = Status::ok();
  for (int l = 0; l < static_cast<int>(cfg_.layers) && status.is_ok(); ++l) {
    status = load_layer(l);
    if (!status.is_ok()) break;
    for (size_t i = 0; i < runs.size(); ++i) {
      conv = runs[i].conv;
      LayerCache cache;
      each_chunk(runs[i], x[i], [&](const Mat& m, int64_t n0) { return run_layer(l, cache, n0, m, runs[i].tap); });
    }
    drop_layer(l);
  }
  for (size_t i = 0; i < runs.size() && status.is_ok(); ++i) {
    conv = runs[i].conv;
    each_chunk(runs[i], x[i], [&](const Mat& m, int64_t) {
      Mat z = final_norm(m);
      if (runs[i].tap) runs[i].tap(-1, "final_norm", z);
      return z;
    });
  }
  conv = saved;
  TS_RETURN_IF_ERROR(status);
  return x;
}

Mat Model::mul(const Mat& a, const Matrix& w, bool transposed) const {
  Mat c(a.rows, w.rows);
  if (transposed)
    matmul(a.data(), a.rows, ColumnMajorRows(w.p, w.rows, w.cols), c.data(), Pool::global());
  else
    matmul(a.data(), a.rows, Bf16Rows(w.p, w.rows, w.cols), c.data(), Pool::global());
  return c;
}

Mat Model::norm(const Mat& x, const uint16_t* gain) const {
  Mat out(x.rows, x.cols);
  const double eps = conv.eps < 0 ? cfg_.rms_eps : conv.eps;
  for (int64_t t = 0; t < x.rows; ++t) rms_norm(x.row(t), gain, x.cols, eps, conv.eps_place, out.row(t));
  return out;
}

Mat Model::embed(const std::vector<int64_t>& ids) const {
  Mat x(static_cast<int64_t>(ids.size()), cfg_.hidden);
  std::vector<uint16_t> row(static_cast<size_t>(cfg_.hidden));
  for (int64_t t = 0; t < x.rows; ++t) {
    const int64_t id = ids[static_cast<size_t>(t)];
    if (id < 0 || id >= cfg_.vocab) std::abort();  // callers pass checked ids
    const uint16_t* e = row.data();
    if (!stream_)
      e = embed_.p + id * cfg_.hidden;
    else if (!read_values(embed_src_.fd, embed_src_.offset + static_cast<uint64_t>(2 * id * cfg_.hidden), cfg_.hidden,
                          row.data())
                  .is_ok())
      std::abort();  // an I/O error in a file whose length was checked
    for (int64_t i = 0; i < cfg_.hidden; ++i) x.row(t)[i] = bf16_to_float(e[i]) * conv.embed_scale;
  }
  return x;
}

Mat Model::attention(const Layer& L, LayerCache& cache, int64_t n0, const Mat& h) const {
  const int64_t T = h.rows, H = cfg_.heads, G = cfg_.kv_heads, d = cfg_.head_dim, half = d / 2, kv = cfg_.kv_dim();
  const Mat q = mul(h, L.q, conv.transpose_q);
  const Mat k = mul(h, L.k, conv.transpose_k);
  const Mat v = mul(h, L.v, conv.transpose_v);

  // (cos, sin) of every position of the call and pair.
  Mat cs(T, d);
  const double theta = conv.rope_theta < 0 ? cfg_.rope_theta : conv.rope_theta;
  const double sign = conv.rope_negative ? -1.0 : 1.0;
  for (int64_t t = 0; t < T; ++t) {
    const int64_t pos = conv.position_start + conv.position_step * (n0 + t);
    for (int64_t i = 0; i < half; ++i) {
      const int64_t f = conv.rope_reversed ? half - 1 - i : i;
      if (conv.rope_precision == Precision::kF64) {
        const double angle = sign * static_cast<double>(pos) * std::pow(theta, -2.0 * f / static_cast<double>(d));
        cs.row(t)[2 * i] = static_cast<float>(std::cos(angle));
        cs.row(t)[2 * i + 1] = static_cast<float>(std::sin(angle));
      } else {
        const float ti = 1.0f / std::pow(static_cast<float>(theta), static_cast<float>(2 * f) / static_cast<float>(d));
        const float angle = static_cast<float>(sign) * (static_cast<float>(pos) * ti);
        cs.row(t)[2 * i] = std::cos(angle);
        cs.row(t)[2 * i + 1] = std::sin(angle);
      }
    }
  }

  const double qk_eps = conv.qk_eps < 0 ? cfg_.rms_eps : conv.qk_eps;
  auto norm_and_rotate = [&](float* x, const uint16_t* gain, int64_t t) {
    if (!conv.norm_after_rope) qk_normalize(x, gain, d, conv.qk_norm, qk_eps, conv.qk_eps_place);
    rotate(x, cs.row(t), d, conv.rope_layout);
    if (conv.norm_after_rope) qk_normalize(x, gain, d, conv.qk_norm, qk_eps, conv.qk_eps_place);
  };

  cache.k.resize(static_cast<size_t>((n0 + T) * kv));
  cache.v.resize(static_cast<size_t>((n0 + T) * kv));
  for (int64_t t = 0; t < T; ++t)
    for (int64_t g = 0; g < G; ++g) {
      float* kd = cache.k.data() + (n0 + t) * kv + g * d;
      take_head(k.row(t), g, G, d, conv.interleaved_heads, kd);
      norm_and_rotate(kd, L.k_norm, t);
      take_head(v.row(t), g, G, d, conv.interleaved_heads, cache.v.data() + (n0 + t) * kv + g * d);
    }

  float scale = 1.0f;
  switch (conv.score_scale) {
    case ScoreScale::kInvSqrtHeadDim: scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(d))); break;
    case ScoreScale::kOne: break;
    case ScoreScale::kInvHeadDim: scale = 1.0f / static_cast<float>(d); break;
    case ScoreScale::kInvSqrtHiddenPerHead:
      scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(cfg_.hidden) / static_cast<double>(H)));
      break;
  }

  Mat o(T, H * d);
  Pool::global().parallel_for(T, [&](int64_t t) {
    const int64_t n = n0 + t + 1;  // this position and every earlier one
    std::vector<float> qh(static_cast<size_t>(d)), score(static_cast<size_t>(n)), out(static_cast<size_t>(d));
    for (int64_t c = 0; c < H; ++c) {
      take_head(q.row(t), c, H, d, conv.interleaved_heads, qh.data());
      norm_and_rotate(qh.data(), L.q_norm, t);
      const int64_t g = conv.group_modulo ? c % G : c / (H / G);
      float mx = -INFINITY;
      for (int64_t p = 0; p < n; ++p) {
        const float s = dot16(qh.data(), cache.k.data() + p * kv + g * d, d) * scale;
        score[static_cast<size_t>(p)] = s;
        mx = std::max(mx, s);
      }
      double sum = 0.0;
      for (float& s : score) {
        s = std::exp(s - mx);
        sum += s;
      }
      const float inv = static_cast<float>(1.0 / sum);
      std::fill(out.begin(), out.end(), 0.0f);
      for (int64_t p = 0; p < n; ++p) {
        const float a = score[static_cast<size_t>(p)] * inv;
        const float* vr = cache.v.data() + p * kv + g * d;
        for (int64_t j = 0; j < d; ++j) out[static_cast<size_t>(j)] += a * vr[j];
      }
      put_head(out.data(), c, H, d, conv.interleaved_heads, o.row(t));
    }
  });
  return mul(o, L.o, conv.transpose_o);
}

Mat Model::mlp(const Layer& L, const Mat& h) const {
  Mat gate = mul(h, L.gate, conv.transpose_mlp);
  Mat up = mul(h, L.up, conv.transpose_mlp);
  for (size_t i = 0; i < gate.v.size(); ++i) {
    const float z = conv.silu_on_up ? up.v[i] : gate.v[i];
    const float other = conv.silu_on_up ? gate.v[i] : up.v[i];
    gate.v[i] = z / (1.0f + std::exp(-z)) * other;
  }
  return mul(gate, L.down, conv.transpose_mlp);
}

Mat Model::attn_branch(int layer, LayerCache& cache, int64_t n0, const Mat& x) const {
  const Layer& L = layers_[static_cast<size_t>(layer)];
  return attention(L, cache, n0, norm(x, L.input_norm));
}

Mat Model::mlp_branch(int layer, const Mat& a) const {
  const Layer& L = layers_[static_cast<size_t>(layer)];
  return mlp(L, norm(a, L.post_norm));
}

Mat Model::run_layer(int layer, LayerCache& cache, int64_t n0, const Mat& x, const Tap& tap) const {
  const Layer& L = layers_[static_cast<size_t>(layer)];
  auto show = [&](const char* name, const Mat& m) {
    if (tap) tap(layer, name, m);
  };
  Mat y = x;
  Mat attn = attn_branch(layer, cache, n0, x);
  Mat ff;
  switch (conv.order) {
    case LayerOrder::kSequential:
      show("attn_out", attn);
      add_scaled(y, attn, conv.residual_scale);
      show("after_attn_add", y);
      ff = mlp_branch(layer, y);
      break;
    case LayerOrder::kParallel:
      show("attn_out", attn);
      ff = mlp_branch(layer, x);
      add_scaled(y, attn, conv.residual_scale);
      break;
    case LayerOrder::kBranchNorm:
      attn = norm(attn, L.post_norm);
      show("attn_out", attn);
      add_scaled(y, attn, conv.residual_scale);
      show("after_attn_add", y);
      ff = mlp(L, y);
      break;
  }
  show("mlp_out", ff);
  add_scaled(y, ff, conv.residual_scale);
  show("after_mlp_add", y);
  return y;
}

Mat Model::final_norm(const Mat& x) const { return norm(x, final_norm_); }

Mat Model::forward(Cache& cache, const std::vector<int64_t>& ids, const Tap& tap) const {
  if (stream_) std::abort();  // use run_all
  cache.layers.resize(static_cast<size_t>(cfg_.layers));
  Mat x = embed(ids);
  if (tap) tap(-1, "embed", x);
  for (int64_t l = 0; l < cfg_.layers; ++l)
    x = run_layer(static_cast<int>(l), cache.layers[static_cast<size_t>(l)], cache.n, x, tap);
  cache.n += static_cast<int64_t>(ids.size());
  Mat z = final_norm(x);
  if (tap) tap(-1, "final_norm", z);
  return z;
}

Mat Model::head(const Mat& normed, int64_t row0, int64_t rows) const {
  Mat logits(rows, cfg_.vocab);
  matmul(normed.row(row0), rows, Bf16Rows(head_.p, head_.rows, head_.cols), logits.data(), Pool::global());
  if (conv.logit_scale != 1.0f)
    for (float& z : logits.v) z *= conv.logit_scale;
  if (conv.logit_cap > 0.0f)
    for (float& z : logits.v) z = conv.logit_cap * std::tanh(z / conv.logit_cap);
  return logits;
}

}  // namespace qwen3
}  // namespace ref
}  // namespace ts
