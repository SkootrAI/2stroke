#include "weights/convert.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>
#include <functional>
#include <memory>
#include <set>
#include <sstream>

#include "core/log.h"
#include "core/thread_pool.h"
#include "core/timer.h"
#include "blocks/inkling2/layout.h"
#include "server/json.h"
#include "weights/file.h"
#include "weights/inkling.h"
#include "weights/safetensors.h"

namespace ts {
namespace weights {

namespace m = ::ts::model;
namespace dense = ::ts::kernels::dense;

namespace {

constexpr const char* kCheckpointFile = "model-00001-of-00001.safetensors";

Result<std::string> read_text(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return io_error("cannot open %s", path.c_str());
  std::ostringstream ss;
  ss << in.rdbuf();
  if (!in.good() && !in.eof()) return io_error("cannot read %s", path.c_str());
  return ss.str();
}

Status get_int(const json::Value& obj, const char* key, int32_t* out) {
  const json::Value* v = obj.find(key);
  int64_t i = 0;
  if (!v || !v->get_int64(&i) || i < INT32_MIN || i > INT32_MAX)
    return invalid_argument("config.json: '%s' missing or not an integer", key);
  *out = static_cast<int32_t>(i);
  return Status::ok();
}

Status get_float(const json::Value& obj, const char* key, float* out) {
  const json::Value* v = obj.find(key);
  if (!v || !v->is_number()) return invalid_argument("config.json: '%s' missing or not a number", key);
  *out = static_cast<float>(v->as_double());
  return Status::ok();
}

Status expect_int(const json::Value& obj, const char* key, int64_t want) {
  const json::Value* v = obj.find(key);
  int64_t i = 0;
  if (!v || !v->get_int64(&i) || i != want)
    return invalid_argument("config.json: '%s' must be %lld", key, static_cast<long long>(want));
  return Status::ok();
}

Status expect_bool(const json::Value& obj, const char* key, bool want) {
  const json::Value* v = obj.find(key);
  if (!v || !v->is_bool() || v->as_bool() != want)
    return invalid_argument("config.json: '%s' must be %s", key, want ? "true" : "false");
  return Status::ok();
}

inline float bf16_to_f32(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

const uint16_t* bf16_ptr(const StTensor* t) { return reinterpret_cast<const uint16_t*>(t->data); }
const float* f32_ptr(const StTensor* t) { return reinterpret_cast<const float*>(t->data); }

template <typename T>
std::vector<uint8_t> to_bytes(const std::vector<T>& v) {
  std::vector<uint8_t> b(v.size() * sizeof(T));
  std::memcpy(b.data(), v.data(), b.size());
  return b;
}

// One unit of conversion work: produces the bytes of one or more output tensors.
struct Job {
  std::string label;
  std::vector<size_t> outputs;  // indices into the tensor list
  std::function<Status(std::vector<std::vector<uint8_t>>&)> make;
};

struct TensorView {
  const std::vector<StTensor>* list = nullptr;
  std::function<const StTensor*(const std::string&)> find_fn;

  const std::vector<StTensor>& tensors() const { return *list; }
  const StTensor* find(const std::string& name) const { return find_fn(name); }
  Result<const StTensor*> get(const std::string& name, StDType dtype, const std::vector<int64_t>& shape) const {
    const StTensor* t = find(name);
    if (!t) return not_found("tensor '%s' is missing", name.c_str());
    if (t->dtype != dtype || t->shape != shape)
      return invalid_argument("tensor '%s' is %s; unexpected dtype or shape", name.c_str(), t->describe().c_str());
    return t;
  }
};

class Planner {
 public:
  Planner(const TensorView& st, const ConvertOptions& opt, ThreadPool& pool, ConvertStats& stats)
      : st_(st), opt_(opt), pool_(pool), stats_(stats) {}

  // Fetches a source tensor (checked dtype and shape) and marks it used.
  Result<const StTensor*> src(const std::string& name, StDType dtype, const std::vector<int64_t>& shape) {
    auto r = st_.get(name, dtype, shape);
    if (r.is_ok()) used_.insert(name);
    return r;
  }

  struct DenseSrc {
    const StTensor* t = nullptr;
    const StTensor* q8_scale = nullptr;  // non-null when t is pre-quantized I8 with companion F32 scale
  };

  // Fetches a dense source weight: accepts either pre-quantized I8 + <name>_q8_scale (F32) or raw BF16.
  Result<DenseSrc> src_dense(const std::string& name, const std::vector<int64_t>& shape) {
    const StTensor* t = st_.find(name);
    if (!t) return not_found("tensor '%s' is missing", name.c_str());
    if (t->shape != shape)
      return invalid_argument("tensor '%s' is %s; unexpected shape", name.c_str(), t->describe().c_str());
    if (t->dtype == StDType::kI8 && (opt_.dense == DenseMode::kQ8 || opt_.dense == DenseMode::kNvfp4)) {
      const std::string sname = name + "_q8_scale";
      const std::vector<int64_t> sshape = {shape[0], dense::groups_per_row(static_cast<int>(shape[1]), opt_.group)};
      TS_ASSIGN_OR_RETURN(const StTensor* sc, src(sname, StDType::kF32, sshape));
      used_.insert(name);
      return DenseSrc{t, sc};
    }
    if (t->dtype != StDType::kBF16)
      return invalid_argument("tensor '%s' is %s; expected BF16 or pre-quantized I8", name.c_str(), t->describe().c_str());
    used_.insert(name);
    return DenseSrc{t, nullptr};
  }
  void skip(const std::string& name) { used_.insert(name); }

  size_t add_output(const std::string& name, DType dtype, Layout layout, std::vector<int64_t> shape,
                    Group group = Group::kText) {
    TensorInfo t;
    t.name = name;
    t.dtype = dtype;
    t.layout = layout;
    t.group = group;
    t.shape = std::move(shape);
    tensors_.push_back(std::move(t));
    return tensors_.size() - 1;
  }

  void add_job(std::string label, std::vector<size_t> outputs,
               std::function<Status(std::vector<std::vector<uint8_t>>&)> make) {
    jobs_.push_back(Job{std::move(label), std::move(outputs), std::move(make)});
  }

  // ---- job kinds -----------------------------------------------------------------------------------
  // BF16 vector -> F32 (exact upcast).
  Status f32_from_bf16(const std::string& out, const std::string& in, std::vector<int64_t> shape) {
    TS_ASSIGN_OR_RETURN(const StTensor* t, src(in, StDType::kBF16, shape));
    const size_t o = add_output(out, DType::kF32, Layout::kPlain, shape);
    add_job(out, {o}, [t](std::vector<std::vector<uint8_t>>& r) {
      std::vector<float> v(static_cast<size_t>(t->numel()));
      for (size_t i = 0; i < v.size(); ++i) v[i] = bf16_to_f32(bf16_ptr(t)[i]);
      r[0] = to_bytes(v);
      return Status::ok();
    });
    return Status::ok();
  }

  // Copy as stored (dtype kept), optionally with a new shape of the same element count.
  Status copy(const std::string& out, const std::string& in, StDType sdt, DType dt, std::vector<int64_t> shape,
              std::vector<int64_t> out_shape = {}, Group group = Group::kText) {
    TS_ASSIGN_OR_RETURN(const StTensor* t, src(in, sdt, shape));
    const size_t o = add_output(out, dt, Layout::kPlain, out_shape.empty() ? shape : out_shape, group);
    add_job(out, {o}, [t](std::vector<std::vector<uint8_t>>& r) {
      r[0].assign(t->data, t->data + t->nbytes);
      return Status::ok();
    });
    return Status::ok();
  }

  // A dense matrix [sum rows][k] from row-stacked BF16 sources (first `rows` rows of each) plus
  // `zero_rows` zero rows, stored per the dense mode.
  struct Part {
    DenseSrc ds;
    int rows;
  };
  void dense(const std::string& name, std::vector<Part> parts, int zero_rows, int k) {
    int n = zero_rows;
    bool all_pre_q8 = !parts.empty();
    for (const Part& p : parts) {
      n += p.rows;
      if (!p.ds.q8_scale) all_pre_q8 = false;
    }
    const DenseMode mode = opt_.dense;
    const bool use_nvfp4 = (mode == DenseMode::kNvfp4 && (n % 16 == 0) && (k % 64 == 0));
    const DenseMode eff_mode = (mode == DenseMode::kNvfp4 && !use_nvfp4) ? DenseMode::kQ8 : mode;
    const int gpr = dense::groups_per_row(k, opt_.group);
    std::vector<size_t> outs;
    if (use_nvfp4) {
      outs.push_back(add_output(name + ".codes", DType::kU8, Layout::kT16Nvfp4Codes, {n, k / 2}));
      outs.push_back(add_output(name + ".scales", DType::kU8, Layout::kT16Nvfp4Scales, {n, k / 16}));
      outs.push_back(add_output(name + ".gscale", DType::kF32, Layout::kPlain, {1}));
    } else if (eff_mode == DenseMode::kQ8) {
      outs.push_back(add_output(dense_values_name(name, DenseMode::kQ8), DType::kI8, Layout::kQ8Values, {n, k}));
      outs.push_back(add_output(dense_scales_name(name), DType::kF32, Layout::kQ8Scales, {n, gpr}));
    } else {
      outs.push_back(add_output(dense_values_name(name, eff_mode), eff_mode == DenseMode::kBF16 ? DType::kBF16 : DType::kF16,
                                Layout::kPlain, {n, k}));
    }
    ConvertStats* stats = &stats_;
    const ConvertOptions* opt = &opt_;
    add_job(name, outs, [=](std::vector<std::vector<uint8_t>>& r) -> Status {
      if (use_nvfp4) {
        std::vector<float> wf(static_cast<size_t>(n) * k, 0.0f);
        size_t row = 0;
        const int gsize = opt->group > 0 ? opt->group : k;
        for (const Part& p : parts) {
          if (p.ds.q8_scale) {
            const int8_t* qp = reinterpret_cast<const int8_t*>(p.ds.t->data);
            const float* sp = reinterpret_cast<const float*>(p.ds.q8_scale->data);
            for (int rr = 0; rr < p.rows; ++rr) {
              float* dst = wf.data() + (row + static_cast<size_t>(rr)) * k;
              const int8_t* qr = qp + static_cast<size_t>(rr) * k;
              const float* sr = sp + static_cast<size_t>(rr) * gpr;
              for (int c = 0; c < k; ++c) dst[c] = static_cast<float>(qr[c]) * sr[c / gsize];
            }
          } else {
            const uint16_t* bp = reinterpret_cast<const uint16_t*>(p.ds.t->data);
            for (int rr = 0; rr < p.rows; ++rr) {
              float* dst = wf.data() + (row + static_cast<size_t>(rr)) * k;
              const uint16_t* br = bp + static_cast<size_t>(rr) * k;
              for (int c = 0; c < k; ++c) dst[c] = bf16_to_f32(br[c]);
            }
          }
          row += static_cast<size_t>(p.rows);
        }
        float amax = 0.0f;
        for (float v : wf) amax = std::fmax(amax, std::fabs(v));
        const float gscale = amax > 0.0f ? (amax / (6.0f * 448.0f)) : 1.0f;
        const float inv_gs = 1.0f / gscale;
        auto encode_ue4m3 = [](float v) -> uint8_t {
          if (v <= 0.0f) return 0u;
          if (v >= 448.0f) return 0x7eu;
          if (v < (1.0f / 64.0f)) {
            int m = static_cast<int>(std::lrintf(v * 512.0f));
            if (m < 0) m = 0;
            if (m > 7) return 8u;
            return static_cast<uint8_t>(m);
          }
          int e = 0;
          float frac = std::frexp(v, &e);  // v = frac * 2^e, frac in [0.5, 1)
          int exp_field = e + 6;           // bias 7 -> exp_field = (e - 1) + 7
          int mant = static_cast<int>(std::lrintf((frac * 2.0f - 1.0f) * 8.0f));
          if (mant == 8) {
            mant = 0;
            ++exp_field;
          }
          if (exp_field <= 0) return 0u;
          if (exp_field >= 15) {
            if (mant > 6) mant = 6;
            exp_field = 15;
          }
          return static_cast<uint8_t>((exp_field << 3) | (mant & 7));
        };
        auto decode_ue4m3 = [](uint8_t b) -> float {
          const int exp_field = (b >> 3) & 0xf;
          const int mant = b & 7;
          if (exp_field == 0) return static_cast<float>(mant) * (1.0f / 512.0f);
          return std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, exp_field - 7);
        };
        auto encode_e2m1 = [](float x) -> uint8_t {
          const uint8_t s = x < 0.0f ? 8u : 0u;
          const float a = std::fabs(x);
          const uint8_t c = a < 0.25f ? 0u : a < 0.75f ? 1u : a < 1.25f ? 2u : a < 1.75f ? 3u
                          : a < 2.5f  ? 4u : a < 3.5f  ? 5u : a < 5.0f  ? 6u : 7u;
          return static_cast<uint8_t>(s | c);
        };
        std::vector<uint8_t> codes_rm(static_cast<size_t>(n) * (k / 2), 0);
        std::vector<uint8_t> scales_rm(static_cast<size_t>(n) * (k / 16), 0);
        for (int rr = 0; rr < n; ++rr) {
          const float* wr = wf.data() + static_cast<size_t>(rr) * k;
          uint8_t* cr = codes_rm.data() + static_cast<size_t>(rr) * (k / 2);
          uint8_t* sr = scales_rm.data() + static_cast<size_t>(rr) * (k / 16);
          for (int blk = 0; blk < k / 16; ++blk) {
            const float* wb = wr + blk * 16;
            float bmax = 0.0f;
            for (int j = 0; j < 16; ++j) bmax = std::fmax(bmax, std::fabs(wb[j]));
            const uint8_t sb = encode_ue4m3((bmax * (1.0f / 6.0f)) * inv_gs);
            sr[blk] = sb;
            const float eff = decode_ue4m3(sb) * gscale;
            const float inv = eff > 0.0f ? (1.0f / eff) : 0.0f;
            for (int j = 0; j < 8; ++j) {
              const uint8_t lo = encode_e2m1(wb[2 * j] * inv);
              const uint8_t hi = encode_e2m1(wb[2 * j + 1] * inv);
              cr[blk * 8 + j] = static_cast<uint8_t>(lo | (hi << 4));
            }
          }
        }
        r[0].resize(codes_rm.size());
        r[1].resize(scales_rm.size());
        t16_tile(codes_rm.data(), n, k / 2, 16, r[0].data());
        t16_tile(scales_rm.data(), n, k / 16, 4, r[1].data());
        r[2].resize(sizeof(float));
        std::memcpy(r[2].data(), &gscale, sizeof(float));
        return Status::ok();
      }
      if (eff_mode == DenseMode::kQ8 && all_pre_q8) {
        r[0].assign(static_cast<size_t>(n) * k, 0);
        r[1].assign(static_cast<size_t>(n) * gpr * 4, 0);
        size_t row = 0;
        for (const Part& p : parts) {
          std::memcpy(r[0].data() + row * k, p.ds.t->data, static_cast<size_t>(p.rows) * k);
          std::memcpy(r[1].data() + row * gpr * 4, p.ds.q8_scale->data, static_cast<size_t>(p.rows) * gpr * 4);
          row += static_cast<size_t>(p.rows);
        }
        return Status::ok();
      }
      std::vector<uint16_t> w(static_cast<size_t>(n) * k, 0);
      size_t row = 0;
      for (const Part& p : parts) {
        std::memcpy(w.data() + row * k, p.ds.t->data, static_cast<size_t>(p.rows) * k * 2);
        row += static_cast<size_t>(p.rows);
      }
      if (eff_mode == DenseMode::kQ8) {
        TS_ASSIGN_OR_RETURN(dense::HostQ8Weights q,
                            dense::quantize_q8_bf16(w.data(), n, k, opt->group, opt->method, opt->threads));
        std::vector<float> wf(w.size());
        for (size_t i = 0; i < w.size(); ++i) wf[i] = bf16_to_f32(w[i]);
        const dense::QuantError e = dense::quant_error(wf.data(), q);
        stats->q8_rel_rms.emplace_back(name, e.rel_rms);
        if (e.rel_rms > stats->q8_worst) {
          stats->q8_worst = e.rel_rms;
          stats->q8_worst_name = name;
        }
        q8_weighted_ += e.rel_rms * static_cast<double>(w.size());
        q8_elems_ += static_cast<double>(w.size());
        r[0].resize(q.q.size());
        std::memcpy(r[0].data(), q.q.data(), q.q.size());
        r[1] = to_bytes(q.scales);
      } else if (mode == DenseMode::kBF16) {
        r[0] = to_bytes(w);
      } else {
        std::vector<uint16_t> h(w.size());
        uint64_t inexact = 0;
        for (size_t i = 0; i < w.size(); ++i) {
          const float f = bf16_to_f32(w[i]);
          h[i] = dense::float_to_half_bits(f);
          if (dense::half_bits_to_float(h[i]) != f) ++inexact;
        }
        stats->f16_inexact += inexact;
        stats->f16_values += w.size();
        r[0] = to_bytes(h);
      }
      return Status::ok();
    });
  }

  // Experts of one layer and matrix (W13 or W2).
  Status experts(int l, bool w13) {
    const bool nv = m::layer_is_nvfp4(l);
    const m::ExpertFormat fmt = nv ? m::ExpertFormat::kNvfp4 : m::ExpertFormat::kMxfp8;
    const int rows = m::kW13Rows;
    const int cols = w13 ? m::kHidden : m::kInter;
    const int cb = m::expert_row_code_bytes(fmt, cols);
    const int sb = m::expert_row_scale_bytes(fmt, cols);
    const std::string in = "model.llm.layers." + std::to_string(l) + ".mlp.experts." + (w13 ? "w13" : "w2");
    const std::string out = layer_name(l, w13 ? "experts.w13" : "experts.w2");
    TS_ASSIGN_OR_RETURN(const StTensor* codes, src(in + "_weight", nv ? StDType::kU8 : StDType::kF8E4M3,
                                                   {m::kExperts, rows, cb}));
    TS_ASSIGN_OR_RETURN(const StTensor* scales, src(in + "_weight_scale", nv ? StDType::kF8E4M3 : StDType::kU8,
                                                    {m::kExperts, rows, sb}));
    std::vector<size_t> outs;
    outs.push_back(add_output(out + ".codes", DType::kU8, nv ? Layout::kT16Nvfp4Codes : Layout::kT16Mxfp8Codes,
                              {m::kExperts, rows, cb}));
    outs.push_back(add_output(out + ".scales", DType::kU8, nv ? Layout::kT16Nvfp4Scales : Layout::kT16Mxfp8Scales,
                              {m::kExperts, rows, sb}));
    const StTensor* amax = nullptr;
    const StTensor* den = nullptr;
    if (nv) {
      TS_ASSIGN_OR_RETURN(amax, src(in + "_weight_amax", StDType::kF32, {m::kExperts}));
      TS_ASSIGN_OR_RETURN(den, src(in + "_weight_outer_scale_denominator", StDType::kF32, {1}));
      // The denominator is checked at plan time so a bad file fails before anything is written.
      const float d = f32_ptr(den)[0];
      if (d != 2688.0f)
        return invalid_argument("%s_weight_outer_scale_denominator is %.9g; only 2688 (= 6 * 448) is understood",
                                in.c_str(), d);
      for (int e = 0; e < m::kExperts; ++e) {
        const float a = f32_ptr(amax)[e];
        if (!(a > 0.0f) || !std::isfinite(a))
          return invalid_argument("%s_weight_amax[%d] = %g is not a positive finite value", in.c_str(), e, a);
      }
      outs.push_back(add_output(out + ".gscale", DType::kF32, Layout::kPlain, {m::kExperts}));
    }
    ThreadPool* pool = &pool_;
    add_job(out, outs, [=](std::vector<std::vector<uint8_t>>& r) -> Status {
      const size_t cplane = static_cast<size_t>(rows) * cb;
      const size_t splane = static_cast<size_t>(rows) * sb;
      r[0].resize(cplane * m::kExperts);
      r[1].resize(splane * m::kExperts);
      std::vector<int> bad(m::kExperts, 0);
      pool->parallel_for(0, m::kExperts, [&](size_t e) {
        t16_tile(codes->data + e * cplane, rows, cb, kT16CodeUnit, r[0].data() + e * cplane);
        const uint8_t* s = scales->data + e * splane;
        for (size_t i = 0; i < splane; ++i) {
          // NVFP4: E4M3 block scales must be non-negative and not NaN (0x7f / 0xff).
          // MXFP8: UE8M0 exponents must keep 448 * 2^(s - 127) finite (s <= 246, so never 0xff).
          if (nv ? (s[i] & 0x80u) != 0 || s[i] == 0x7fu : s[i] > 246u) bad[e] = 1;
        }
        t16_tile(s, rows, sb, kT16ScaleUnit, r[1].data() + e * splane);
      });
      for (int e = 0; e < m::kExperts; ++e)
        if (bad[e])
          return invalid_argument("%s: expert %d has an invalid %s block scale", in.c_str(), e, nv ? "E4M3" : "UE8M0");
      if (nv) {
        std::vector<float> gs(m::kExperts);
        for (int e = 0; e < m::kExperts; ++e) gs[e] = nvfp4_global_scale(f32_ptr(amax)[e], f32_ptr(den)[0]);
        r[2] = to_bytes(gs);
      }
      return Status::ok();
    });
    return Status::ok();
  }

  // Static conv [C, 1, 4] (tap 3 = current) -> taps[c][lag] = w[c][0][3 - lag], FP32.
  Status static_taps(const std::string& out, const std::string& in, int channels) {
    TS_ASSIGN_OR_RETURN(const StTensor* t, src(in, StDType::kBF16, {channels, 1, m::kConvTaps}));
    const size_t o = add_output(out, DType::kF32, Layout::kPlain, {channels, m::kConvTaps});
    add_job(out, {o}, [t, channels](std::vector<std::vector<uint8_t>>& r) {
      std::vector<float> v(static_cast<size_t>(channels) * m::kConvTaps);
      for (int c = 0; c < channels; ++c)
        for (int lag = 0; lag < m::kConvTaps; ++lag)
          v[c * m::kConvTaps + lag] = bf16_to_f32(bf16_ptr(t)[c * m::kConvTaps + (m::kConvTaps - 1 - lag)]);
      r[0] = to_bytes(v);
      return Status::ok();
    });
    return Status::ok();
  }

  // Dynamic conv static part [4][C] (row = lag) -> taps[c][lag], FP32.
  Status dynamic_taps(const std::string& out, const std::string& in, int channels) {
    TS_ASSIGN_OR_RETURN(const StTensor* t, src(in, StDType::kBF16, {m::kConvTaps, channels}));
    const size_t o = add_output(out, DType::kF32, Layout::kPlain, {channels, m::kConvTaps});
    add_job(out, {o}, [t, channels](std::vector<std::vector<uint8_t>>& r) {
      std::vector<float> v(static_cast<size_t>(channels) * m::kConvTaps);
      for (int c = 0; c < channels; ++c)
        for (int lag = 0; lag < m::kConvTaps; ++lag) v[c * m::kConvTaps + lag] = bf16_to_f32(bf16_ptr(t)[lag * channels + c]);
      r[0] = to_bytes(v);
      return Status::ok();
    });
    return Status::ok();
  }

  Status plan() {
    constexpr int H = m::kHidden;
    const std::string P = "model.llm.";

    TS_RETURN_IF_ERROR(copy("embed", P + "embed.weight", StDType::kBF16, DType::kBF16, {m::kVocabEmbed, H}));
    TS_RETURN_IF_ERROR(f32_from_bf16("embed_norm", P + "embed_norm.weight", {H}));
    TS_RETURN_IF_ERROR(f32_from_bf16("final_norm", P + "norm.weight", {H}));
    TS_RETURN_IF_ERROR(copy("output_query", P + "attn_res.output_query", StDType::kF32, DType::kF32, {H}));
    {
      TS_ASSIGN_OR_RETURN(const StTensor* q, src(P + "middle_cycle_cross_pass_queries", StDType::kF32, {24, H}));
      TS_ASSIGN_OR_RETURN(const StTensor* kv, src(P + "middle_cycle_cross_pass_kv_queries", StDType::kF32, {24, H}));
      const size_t o = add_output("msg_queries", DType::kF32, Layout::kPlain, {m::kLoopLayers, 4, H});
      add_job("msg_queries", {o}, [q, kv](std::vector<std::vector<uint8_t>>& r) {
        // Per loop layer l: q = Q[2l], k = KV[2l], v = KV[2l+1], mlp = Q[2l+1].
        std::vector<float> v(static_cast<size_t>(m::kLoopLayers) * 4 * H);
        for (int l = 0; l < m::kLoopLayers; ++l) {
          const float* rows[4] = {f32_ptr(q) + (2 * l) * H, f32_ptr(kv) + (2 * l) * H, f32_ptr(kv) + (2 * l + 1) * H,
                                  f32_ptr(q) + (2 * l + 1) * H};
          for (int g = 0; g < 4; ++g) std::memcpy(v.data() + (static_cast<size_t>(l) * 4 + g) * H, rows[g], H * 4);
        }
        r[0] = to_bytes(v);
        return Status::ok();
      });
    }
    {
      // LM head: unembed rows 0..kVocab-1 only.
      TS_ASSIGN_OR_RETURN(DenseSrc u, src_dense(P + "unembed.weight", {m::kVocabEmbed, H}));
      dense("lm_head", {{u, m::kVocab}}, 0, H);
    }

    for (int l = 0; l < m::kLayers; ++l) {
      const bool global = m::layer_is_global(l);
      const std::string L = P + "layers." + std::to_string(l) + ".";
      auto out = [l](const char* s) { return layer_name(l, s); };
      if (l > 0) {
        const int nq = global ? 3 : 1;
        const std::string in = P + "attn_res.attn_queries." + std::to_string(l - 1);  // index shift +1
        TS_RETURN_IF_ERROR(copy(out("attn_query"), in, StDType::kF32, DType::kF32,
                                global ? std::vector<int64_t>{nq, H} : std::vector<int64_t>{H}, {nq, H}));
      }
      TS_RETURN_IF_ERROR(copy(out("mlp_query"), P + "attn_res.mlp_queries." + std::to_string(l), StDType::kF32,
                              DType::kF32, {H}));
      if (global) {
        TS_RETURN_IF_ERROR(f32_from_bf16(out("q_norm"), L + "q_input_norm.weight", {H}));
        TS_RETURN_IF_ERROR(f32_from_bf16(out("k_norm"), L + "k_input_norm.weight", {H}));
        TS_RETURN_IF_ERROR(f32_from_bf16(out("v_norm"), L + "v_input_norm.weight", {H}));
      } else {
        TS_RETURN_IF_ERROR(f32_from_bf16(out("attn_norm"), L + "attn_norm.weight", {H}));
      }
      TS_RETURN_IF_ERROR(f32_from_bf16(out("mlp_norm"), L + "mlp_norm.weight", {H}));
      TS_RETURN_IF_ERROR(static_taps(out("attn_sconv_taps"), L + "attn_sconv.weight", H));
      TS_RETURN_IF_ERROR(static_taps(out("mlp_sconv_taps"), L + "mlp_sconv.weight", H));

      // Attention input projections, stacked (layout.h 3.1).
      const std::string A = L + "attn.";
      TS_ASSIGN_OR_RETURN(DenseSrc wq, src_dense(A + "wq_du.weight", {m::kQDim, H}));
      TS_ASSIGN_OR_RETURN(DenseSrc gate, src_dense(A + "gate_attn.weight", {m::kQDim, H}));
      TS_ASSIGN_OR_RETURN(DenseSrc wr, src_dense(A + "wr_du.weight", {m::kHeads * m::kRelDim, H}));
      TS_ASSIGN_OR_RETURN(DenseSrc sink, src_dense(A + "attn_sink_proj.weight", {m::kHeads, H}));
      dense(out("attn.wq_side"), {{wq, m::kQDim}, {gate, m::kQDim}, {wr, m::kHeads * m::kRelDim}, {sink, m::kHeads}},
            m::kWqSideRows - (m::kProjSink + m::kHeads), H);
      TS_ASSIGN_OR_RETURN(DenseSrc wk, src_dense(A + "wk_dv.weight", {m::kKvDim, H}));
      TS_ASSIGN_OR_RETURN(DenseSrc wv, src_dense(A + "wv_dv.weight", {m::kKvDim, H}));
      if (global) {
        TS_ASSIGN_OR_RETURN(DenseSrc kp, src_dense(A + "k_sconv.weight_proj", {m::kDynTaps, H}));
        TS_ASSIGN_OR_RETURN(DenseSrc vp, src_dense(A + "v_sconv.weight_proj", {m::kDynTaps, H}));
        dense(out("attn.wk_side"), {{wk, m::kKvDim}, {kp, m::kDynTaps}}, 0, H);
        dense(out("attn.wv_side"), {{wv, m::kKvDim}, {vp, m::kDynTaps}}, 0, H);
        TS_RETURN_IF_ERROR(dynamic_taps(out("attn.k_taps"), A + "k_sconv.static_w", m::kKvDim));
        TS_RETURN_IF_ERROR(dynamic_taps(out("attn.v_taps"), A + "v_sconv.static_w", m::kKvDim));
      } else {
        dense(out("attn.wk_side"), {{wk, m::kKvDim}}, 0, H);
        dense(out("attn.wv_side"), {{wv, m::kKvDim}}, 0, H);
        TS_RETURN_IF_ERROR(static_taps(out("attn.k_taps"), A + "k_sconv.weight", m::kKvDim));
        TS_RETURN_IF_ERROR(static_taps(out("attn.v_taps"), A + "v_sconv.weight", m::kKvDim));
      }
      TS_ASSIGN_OR_RETURN(DenseSrc wo, src_dense(A + "wo_ud.weight", {H, m::kQDim}));
      dense(out("attn.wo"), {{wo, H}}, 0, m::kQDim);
      TS_RETURN_IF_ERROR(f32_from_bf16(out("attn.q_clip_scale"), A + "q_l2_clip.scale", {m::kHeads, m::kHeadDim}));
      TS_RETURN_IF_ERROR(f32_from_bf16(out("attn.rel_clip_scale"), A + "rel_l2_clip.scale", {m::kHeads, m::kRelDim}));
      {
        TS_ASSIGN_OR_RETURN(const StTensor* rp, src(A + "rel_logits_proj.proj", StDType::kBF16, {m::kRelDim, m::kRelExtent}));
        const size_t o = add_output(out("attn.rel_table"), DType::kBF16, Layout::kPlain, {m::kRelExtent, m::kRelDim});
        add_job(out("attn.rel_table"), {o}, [rp](std::vector<std::vector<uint8_t>>& r) {
          std::vector<uint16_t> v(static_cast<size_t>(m::kRelExtent) * m::kRelDim);
          for (int c = 0; c < m::kRelExtent; ++c)
            for (int i = 0; i < m::kRelDim; ++i) v[c * m::kRelDim + i] = bf16_ptr(rp)[i * m::kRelExtent + c];
          r[0] = to_bytes(v);
          return Status::ok();
        });
      }

      // Router and experts.
      TS_RETURN_IF_ERROR(copy(out("router"), L + "mlp.gate.weight", StDType::kBF16, DType::kBF16, {m::kExperts, H}));
      TS_RETURN_IF_ERROR(copy(out("router_bias"), L + "mlp.gate.bias", StDType::kF32, DType::kF32, {m::kExperts}));
      TS_RETURN_IF_ERROR(experts(l, true));
      TS_RETURN_IF_ERROR(experts(l, false));

      // Message gates of loop layers, role order q (controllers.attn), k, v, mlp.
      if (m::layer_is_loop(l)) {
        const char* roles[4] = {"attn", "k", "v", "mlp"};
        const StTensor* down[4];
        const StTensor* forget[4];
        const StTensor* gain[4];
        for (int g = 0; g < 4; ++g) {
          const std::string C = L + "controllers." + roles[g] + ".";
          TS_ASSIGN_OR_RETURN(down[g], src(C + "down_weight", StDType::kBF16, {m::kGateRank, m::kGateIn}));
          TS_ASSIGN_OR_RETURN(forget[g], src(C + "forget_weight", StDType::kBF16, {H, m::kGateRank}));
          TS_ASSIGN_OR_RETURN(gain[g], src(C + "gain_weight", StDType::kBF16, {H, m::kGateRank}));
        }
        const size_t od = add_output(out("gates.down"), DType::kBF16, Layout::kPlain, {4, m::kGateRank, m::kGateIn});
        const size_t of = add_output(out("gates.fg"), DType::kBF16, Layout::kPlain, {4, H, 2 * m::kGateRank});
        std::vector<const StTensor*> d(down, down + 4), fo(forget, forget + 4), ga(gain, gain + 4);
        add_job(out("gates"), {od, of}, [d, fo, ga](std::vector<std::vector<uint8_t>>& r) {
          const size_t dn = static_cast<size_t>(m::kGateRank) * m::kGateIn * 2;
          r[0].resize(4 * dn);
          for (int g = 0; g < 4; ++g) std::memcpy(r[0].data() + g * dn, d[g]->data, dn);
          constexpr int R = m::kGateRank;
          std::vector<uint16_t> v(static_cast<size_t>(4) * H * 2 * R);
          for (int g = 0; g < 4; ++g)
            for (int c = 0; c < H; ++c) {
              uint16_t* row = v.data() + (static_cast<size_t>(g) * H + c) * 2 * R;
              std::memcpy(row, bf16_ptr(fo[g]) + static_cast<size_t>(c) * R, R * 2);
              std::memcpy(row + R, bf16_ptr(ga[g]) + static_cast<size_t>(c) * R, R * 2);
            }
          r[1] = to_bytes(v);
          return Status::ok();
        });
      }
    }

    // Vision tower: as stored, or skipped.
    const std::string V = "model.visual.";
    for (const StTensor& t : st_.tensors()) {
      if (t.name.compare(0, V.size(), V) != 0) continue;
      if (!opt_.vision) {
        skip(t.name);
        continue;
      }
      if (t.dtype != StDType::kBF16) return invalid_argument("vision tensor '%s' is %s, expected BF16", t.name.c_str(),
                                                             t.describe().c_str());
      TS_RETURN_IF_ERROR(copy("vis." + t.name.substr(V.size()), t.name, StDType::kBF16, DType::kBF16, t.shape, {},
                              Group::kVision));
    }

    // Coverage: every checkpoint tensor must have been used or explicitly skipped (mtp.* belongs to the drafter).
    for (const StTensor& t : st_.tensors()) {
      if (t.name.compare(0, 4, "mtp.") == 0) continue;
      if (!used_.count(t.name)) return invalid_argument("checkpoint tensor '%s' (%s) is not mapped by the converter",
                                                        t.name.c_str(), t.describe().c_str());
    }
    return Status::ok();
  }

  void finish_stats() {
    if (q8_elems_ > 0) stats_.q8_mean = q8_weighted_ / q8_elems_;
  }

  std::vector<TensorInfo>& tensors() { return tensors_; }
  std::vector<Job>& jobs() { return jobs_; }

 private:
  const TensorView& st_;
  const ConvertOptions& opt_;
  ThreadPool& pool_;
  ConvertStats& stats_;
  std::set<std::string> used_;
  std::vector<TensorInfo> tensors_;
  std::vector<Job> jobs_;
  double q8_weighted_ = 0.0, q8_elems_ = 0.0;
};

std::string hex64(uint64_t v) {
  char b[24];
  std::snprintf(b, sizeof(b), "%016llx", static_cast<unsigned long long>(v));
  return b;
}

}  // namespace

Result<ModelConfig> parse_model_config(const std::string& config_json) {
  TS_ASSIGN_OR_RETURN(json::Value root, json::parse(config_json));
  if (!root.is_object()) return invalid_argument("config.json is not an object");
  const json::Value* tc = root.find("text_config");
  if (!tc || !tc->is_object()) return invalid_argument("config.json: no text_config");
  const json::Value& t = *tc;
  ModelConfig c;
  std::memset(&c, 0, sizeof(c));
  TS_RETURN_IF_ERROR(get_int(t, "hidden_size", &c.hidden));
  TS_RETURN_IF_ERROR(get_int(t, "num_hidden_layers", &c.layers));
  TS_RETURN_IF_ERROR(get_int(t, "num_attention_heads", &c.heads));
  TS_RETURN_IF_ERROR(get_int(t, "num_key_value_heads", &c.kv_heads));
  TS_RETURN_IF_ERROR(get_int(t, "head_dim", &c.head_dim));
  TS_RETURN_IF_ERROR(get_int(t, "d_rel", &c.d_rel));
  TS_RETURN_IF_ERROR(get_int(t, "rel_extent", &c.rel_extent));
  TS_RETURN_IF_ERROR(get_int(t, "sliding_window_size", &c.window));
  TS_RETURN_IF_ERROR(get_int(t, "n_routed_experts", &c.experts));
  TS_RETURN_IF_ERROR(get_int(t, "num_experts_per_tok", &c.top_k));
  TS_RETURN_IF_ERROR(get_int(t, "intermediate_size", &c.inter));
  TS_RETURN_IF_ERROR(get_int(t, "unpadded_vocab_size", &c.vocab));
  TS_RETURN_IF_ERROR(get_int(t, "vocab_size", &c.vocab_embed));
  TS_RETURN_IF_ERROR(get_int(t, "sconv_kernel_size", &c.conv_taps));
  TS_RETURN_IF_ERROR(get_int(t, "n_layers_per_attn_res_block", &c.block_every));
  TS_RETURN_IF_ERROR(get_float(t, "rms_norm_eps", &c.rms_eps));
  TS_RETURN_IF_ERROR(get_float(t, "qk_l2_clip_threshold", &c.qk_clip));
  TS_RETURN_IF_ERROR(get_float(t, "rel_l2_clip_threshold", &c.rel_clip));
  TS_RETURN_IF_ERROR(get_float(t, "log_scaling_n_floor", &c.log_floor));
  TS_RETURN_IF_ERROR(get_float(t, "log_scaling_alpha", &c.log_alpha));
  TS_RETURN_IF_ERROR(get_float(t, "mlp_gate_softcap", &c.gate_cap));
  TS_RETURN_IF_ERROR(get_float(t, "mlp_up_softcap", &c.up_cap));
  TS_RETURN_IF_ERROR(get_float(t, "route_scale", &c.route_scale));
  TS_RETURN_IF_ERROR(get_float(t, "final_logit_softcapping", &c.logit_cap));
  const json::Value* loop = t.find("loop_config");
  if (!loop || !loop->is_object()) return invalid_argument("config.json: no loop_config");
  TS_RETURN_IF_ERROR(get_int(*loop, "core_start", &c.loop_begin));
  TS_RETURN_IF_ERROR(get_int(*loop, "core_end", &c.loop_end));
  TS_RETURN_IF_ERROR(get_int(*loop, "num_passes", &c.passes));
  TS_RETURN_IF_ERROR(get_int(*loop, "gate_rank", &c.gate_rank));
  TS_RETURN_IF_ERROR(expect_bool(*loop, "is_varloop", false));
  // Keys whose other values would change the layout or the math the contract was written for.
  TS_RETURN_IF_ERROR(expect_int(t, "n_shared_experts", 0));
  TS_RETURN_IF_ERROR(expect_int(t, "swa_head_dim", c.head_dim));
  TS_RETURN_IF_ERROR(expect_int(t, "swa_num_attention_heads", c.heads));
  TS_RETURN_IF_ERROR(expect_int(t, "swa_num_key_value_heads", c.kv_heads));
  TS_RETURN_IF_ERROR(expect_bool(t, "q_bias", false));
  TS_RETURN_IF_ERROR(expect_bool(t, "o_bias", false));
  TS_RETURN_IF_ERROR(expect_bool(t, "use_value_norm_no_gamma", true));
  TS_RETURN_IF_ERROR(expect_bool(t, "attn_res_normalize_values", true));
  const json::Value* local = t.find("local_layer_ids");
  if (!local || !local->is_array()) return invalid_argument("config.json: no local_layer_ids");
  uint32_t local_mask = 0;
  for (const json::Value& v : local->as_array()) {
    int64_t i = 0;
    if (!v.get_int64(&i) || i < 0 || i >= c.layers || i >= 32) return invalid_argument("config.json: bad local layer id");
    local_mask |= 1u << i;
  }
  for (int l = 0; l < c.layers && l < 32; ++l)
    if (!(local_mask & (1u << l))) c.global_mask |= 1u << l;
  c.nvfp4_layers = m::kNvfp4Layers;  // confirmed against the checkpoint dtypes by the planner
  const json::Value* eos = root.find("eos_token_id");
  int64_t e = -1;
  if (eos && eos->get_int64(&e)) c.eos_token_id = static_cast<int32_t>(e);
  return c;
}

Result<ConvertStats> convert_inkling2_mini(const ConvertOptions& options) {
  Timer timer;
  if (options.model_dir.empty() || options.out_path.empty()) return invalid_argument("model_dir and out_path are required");
  if (options.dense == DenseMode::kQ8) TS_RETURN_IF_ERROR(dense::check_q8_shape(16, m::kHidden, options.group));

  TS_ASSIGN_OR_RETURN(std::string config_text, read_text(options.model_dir + "/config.json"));
  TS_ASSIGN_OR_RETURN(ModelConfig cfg, parse_model_config(config_text));
  std::string quant_method = "?";
  {
    auto q = read_text(options.model_dir + "/hf_quant_config.json");
    if (q.is_ok()) {
      json::ParseOptions po;
      po.max_values = 1u << 22;
      auto qv = json::parse(q.value(), po);
      if (qv.is_ok() && qv.value().find("quant_method") && qv.value().find("quant_method")->is_string())
        quant_method = qv.value().find("quant_method")->as_string();
    }
  }
  if (quant_method != "inkling2")
    return invalid_argument("hf_quant_config.json quant_method is '%s'; this converter knows 'inkling2'",
                            quant_method.c_str());

  SafetensorsFile st;
  TS_RETURN_IF_ERROR(st.open(options.model_dir + "/" + kCheckpointFile));
  st.advise_sequential();
  cfg.nvfp4_denominator = 2688.0f;  // each NVFP4 tensor's value is checked against it by the planner
  TS_RETURN_IF_ERROR(check_config(cfg).with_context(options.model_dir + "/config.json"));

  ConvertStats stats;
  ThreadPool pool(options.threads > 0 ? static_cast<size_t>(options.threads) : 0);
  TensorView tv{&st.tensors(), [&st](const std::string& n) { return st.find(n); }};
  Planner planner(tv, options, pool, stats);
  TS_RETURN_IF_ERROR(planner.plan());

  json::Value meta = json::Value::object();
  meta.set("converter", "2stroke-convert");
  meta.set("converter_version", 1);
  meta.set("model", "inkling2-mini");
  meta.set("source_dir", options.model_dir);
  meta.set("source_file", std::string(kCheckpointFile));
  meta.set("source_bytes", static_cast<int64_t>(st.file_bytes()));
  meta.set("source_header_hash64", hex64(hash64(st.header_text(), st.header_bytes())));
  meta.set("source_tensors", static_cast<int64_t>(st.tensors().size()));
  meta.set("dense_mode", dense_mode_name(options.dense));
  meta.set("q8_group", options.group);
  meta.set("q8_method", options.method == dense::QuantMethod::kMinMse ? "minmse" : "absmax");
  meta.set("vision", options.vision);
  meta.set("created_unix", static_cast<int64_t>(std::time(nullptr)));
  meta.set("config_json", config_text);

  FileOptions fo;
  fo.dense_mode = options.dense;
  fo.q8_group = (options.dense == DenseMode::kQ8 || options.dense == DenseMode::kNvfp4)
                    ? static_cast<uint32_t>(options.group)
                    : 0;
  fo.q8_method = static_cast<uint32_t>(options.method);
  fo.config = cfg;
  fo.meta_json = json::serialize(meta);

  FileWriter writer;
  TS_RETURN_IF_ERROR(writer.begin(options.out_path, fo, planner.tensors()));
  const std::vector<Job>& jobs = planner.jobs();
  for (size_t j = 0; j < jobs.size(); ++j) {
    const Job& job = jobs[j];
    Timer jt;
    std::vector<std::vector<uint8_t>> outs(job.outputs.size());
    TS_RETURN_IF_ERROR(job.make(outs).with_context(job.label));
    uint64_t bytes = 0;
    for (size_t i = 0; i < job.outputs.size(); ++i) {
      TS_RETURN_IF_ERROR(writer.write(job.outputs[i], outs[i].data(), outs[i].size()).with_context(job.label));
      bytes += outs[i].size();
    }
    if (options.progress && (bytes > (16u << 20) || j + 1 == jobs.size()))
      TS_LOG_INFO("[%zu/%zu] %s: %.1f MB in %.2f s (%.0f s total)", j + 1, jobs.size(), job.label.c_str(),
                  static_cast<double>(bytes) / 1e6, jt.elapsed_s(), timer.elapsed_s());
  }
  TS_RETURN_IF_ERROR(writer.finish());
  planner.finish_stats();
  stats.tensors = writer.tensors().size();
  stats.data_bytes = writer.data_bytes();
  stats.file_bytes = writer.file_bytes();
  for (const TensorInfo& t : writer.tensors())
    if (t.group == Group::kText) stats.text_bytes = std::max<uint64_t>(stats.text_bytes, align_up(t.offset + t.nbytes, kTensorAlign));
  stats.seconds = timer.elapsed_s();
  return stats;
}

Result<ConvertStats> convert_inkling2_mini_source(const ModelSource& source, const ConvertOptions& options) {
  Timer timer;
  if (options.out_path.empty()) return invalid_argument("out_path is required");
  if (options.dense == DenseMode::kQ8) TS_RETURN_IF_ERROR(dense::check_q8_shape(16, m::kHidden, options.group));

  const std::string& config_text = source.config_text();
  TS_ASSIGN_OR_RETURN(ModelConfig cfg, parse_model_config(config_text));
  cfg.nvfp4_denominator = 2688.0f;
  TS_RETURN_IF_ERROR(check_config(cfg).with_context(source.dir() + "/config.json"));

  ConvertStats stats;
  ThreadPool pool(options.threads > 0 ? static_cast<size_t>(options.threads) : 0);
  const TensorList& tl = source.tensors();
  TensorView tv{&tl.all(), [&tl](const std::string& n) { return tl.find(n); }};
  Planner planner(tv, options, pool, stats);
  TS_RETURN_IF_ERROR(planner.plan());

  json::Value meta = json::Value::object();
  meta.set("converter", "2stroke-convert");
  meta.set("converter_version", 1);
  meta.set("model", "inkling2-mini");
  meta.set("source_dir", source.dir());
  meta.set("dense_mode", dense_mode_name(options.dense));
  meta.set("q8_group", options.group);
  meta.set("q8_method", options.method == dense::QuantMethod::kMinMse ? "minmse" : "absmax");
  meta.set("vision", options.vision);
  meta.set("created_unix", static_cast<int64_t>(std::time(nullptr)));
  meta.set("config_json", config_text);

  FileOptions fo;
  fo.dense_mode = options.dense;
  fo.q8_group = (options.dense == DenseMode::kQ8 || options.dense == DenseMode::kNvfp4)
                    ? static_cast<uint32_t>(options.group)
                    : 0;
  fo.q8_method = static_cast<uint32_t>(options.method);
  fo.config = cfg;
  fo.meta_json = json::serialize(meta);

  FileWriter writer;
  TS_RETURN_IF_ERROR(writer.begin(options.out_path, fo, planner.tensors()));
  const std::vector<Job>& jobs = planner.jobs();
  for (size_t j = 0; j < jobs.size(); ++j) {
    const Job& job = jobs[j];
    std::vector<std::vector<uint8_t>> outs(job.outputs.size());
    TS_RETURN_IF_ERROR(job.make(outs).with_context(job.label));
    for (size_t i = 0; i < job.outputs.size(); ++i)
      TS_RETURN_IF_ERROR(writer.write(job.outputs[i], outs[i].data(), outs[i].size()).with_context(job.label));
  }
  TS_RETURN_IF_ERROR(writer.finish());
  planner.finish_stats();
  stats.tensors = writer.tensors().size();
  stats.data_bytes = writer.data_bytes();
  stats.file_bytes = writer.file_bytes();
  for (const TensorInfo& t : writer.tensors())
    if (t.group == Group::kText) stats.text_bytes = std::max<uint64_t>(stats.text_bytes, align_up(t.offset + t.nbytes, kTensorAlign));
  stats.seconds = timer.elapsed_s();
  return stats;
}

Status stream_inkling2_mini_source(
    const ModelSource& source, const ConvertOptions& options,
    std::function<Status(const ModelConfig&, const std::vector<TensorInfo>&, uint64_t)> on_ready,
    std::function<Status(const TensorInfo&, const uint8_t*, size_t)> on_tensor) {
  if (options.dense == DenseMode::kQ8) TS_RETURN_IF_ERROR(dense::check_q8_shape(16, m::kHidden, options.group));

  const std::string& config_text = source.config_text();
  TS_ASSIGN_OR_RETURN(ModelConfig cfg, parse_model_config(config_text));
  cfg.nvfp4_denominator = 2688.0f;
  TS_RETURN_IF_ERROR(check_config(cfg).with_context(source.dir() + "/config.json"));

  ConvertOptions opt = options;
  opt.vision = false;  // text backbone only; vision is uploaded separately
  ConvertStats stats;
  ThreadPool pool(opt.threads > 0 ? static_cast<size_t>(opt.threads) : 0);
  const TensorList& tl = source.tensors();
  TensorView tv{&tl.all(), [&tl](const std::string& n) { return tl.find(n); }};
  Planner planner(tv, opt, pool, stats);
  TS_RETURN_IF_ERROR(planner.plan());

  std::vector<TensorInfo> tensors = planner.tensors();
  uint64_t off = 0;
  for (TensorInfo& t : tensors) {
    if (t.group != Group::kText) continue;
    uint64_t nb = dtype_size(t.dtype);
    for (int64_t d : t.shape) nb *= static_cast<uint64_t>(d);
    t.offset = off;
    t.nbytes = nb;
    off = align_up(off + nb, kTensorAlign);
  }
  TS_RETURN_IF_ERROR(on_ready(cfg, tensors, off));

  const std::vector<Job>& jobs = planner.jobs();
  for (size_t j = 0; j < jobs.size(); ++j) {
    const Job& job = jobs[j];
    std::vector<std::vector<uint8_t>> outs(job.outputs.size());
    TS_RETURN_IF_ERROR(job.make(outs).with_context(job.label));
    for (size_t i = 0; i < job.outputs.size(); ++i) {
      const TensorInfo& ti = tensors[job.outputs[i]];
      if (ti.group != Group::kText) continue;
      TS_RETURN_IF_ERROR(on_tensor(ti, outs[i].data(), outs[i].size()).with_context(job.label));
    }
  }
  return Status::ok();
}

Status build_inkling2_vision_memory(const ModelSource& source, WeightFile* out) {
  if (!out) return invalid_argument("build_inkling2_vision_memory: null out");
  const TensorList& tl = source.tensors();
  const std::string V = "model.visual.";
  std::vector<const StTensor*> srcs;
  std::vector<TensorInfo> infos;
  uint64_t off = 0;
  for (const StTensor& t : tl.all()) {
    if (t.name.compare(0, V.size(), V) != 0) continue;
    if (t.dtype != StDType::kBF16)
      return invalid_argument("vision tensor '%s' is %s, expected BF16", t.name.c_str(), t.describe().c_str());
    TensorInfo ti;
    ti.name = "vis." + t.name.substr(V.size());
    ti.dtype = DType::kBF16;
    ti.layout = Layout::kPlain;
    ti.group = Group::kVision;
    ti.shape = t.shape;
    ti.offset = off;
    ti.nbytes = t.nbytes;
    off = align_up(off + t.nbytes, kTensorAlign);
    srcs.push_back(&t);
    infos.push_back(std::move(ti));
  }
  if (infos.empty()) return not_found("no model.visual.* vision tensors");
  std::vector<uint8_t> data(static_cast<size_t>(off), 0);
  for (size_t i = 0; i < srcs.size(); ++i) {
    std::memcpy(data.data() + infos[i].offset, srcs[i]->data, static_cast<size_t>(srcs[i]->nbytes));
  }
  FileHeader h{};
  h.format_version = kFormatVersion;
  h.model_id = kModelInkling2Mini;
  h.dense_mode = static_cast<uint32_t>(DenseMode::kBF16);
  h.data_bytes = off;
  h.text_bytes = 0;
  out->open_memory(h, expected_config(), std::move(infos), std::move(data), "<inkling2-vision>");
  return Status::ok();
}

}  // namespace weights
}  // namespace ts
