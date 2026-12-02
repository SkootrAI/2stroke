// Shared by the record / check tests of the linear blocks (linear_rig.h): outputs with guards, inputs by index function,
// and the comparisons of the check process.
#pragma once

#include <cmath>
#include <functional>
#include <limits>

#include "linear_rig.h"
#include "core/device_error.h"
#if TS_BLOCKS_RECORD
#include "blocks/decode_copies.h"
#include "blocks/decode_split.h"
#include "blocks/embed.h"
#include "blocks/gemm_bf16.h"
#include "blocks/head.h"
#include "blocks/linear.h"
#include "blocks/mlp.h"
#include "blocks/norm.h"
#include "blocks/step_end.h"
#else
#include "ref/gemm.h"
#include "ref/qwen3.h"
#endif


namespace ts {
namespace blocks_test {

using kernels::dense::DType;
#if TS_BLOCKS_RECORD
using namespace ts::blocks;
#endif

constexpr int kS = 8;             // sequence slots in the error tests
constexpr size_t kBand = 4096;    // guard bytes in front of an output
constexpr int kTailRows = 3;      // guard rows behind it

inline size_t esize(DType t) { return t == DType::kF32 ? 4 : 2; }
inline int pad64(int v) { return (v + 63) / 64 * 64; }

// The token rows a check looks at: all of them, or edges and some others.
inline std::vector<int> pick_rows(int m, int most) {
  std::vector<int> r;
  if (m <= most) {
    for (int i = 0; i < m; ++i) r.push_back(i);
    return r;
  }
  for (int c : {0, 1, 15, 16, 63, 64, 127, 128, 129, 255, 256, m / 2, m - 129, m - 128, m - 127, m - 2, m - 1})
    if (c >= 0 && c < m) r.push_back(c);
  kernels::dense::Rng g(99);
  while (static_cast<int>(r.size()) < most) r.push_back(static_cast<int>(g.next_u64() % static_cast<uint64_t>(m)));
  std::sort(r.begin(), r.end());
  r.erase(std::unique(r.begin(), r.end()), r.end());
  return r;
}

// An output array with a guard band in front, guard rows behind and guard padding in every row.
struct Out {
  DType t = DType::kBF16;
  int rows = 0, cols = 0, ld = 0;
  uint8_t* base = nullptr;

  size_t row_bytes() const { return static_cast<size_t>(ld) * esize(t); }
  size_t bytes() const { return kBand + static_cast<size_t>(rows + kTailRows) * row_bytes(); }
  size_t at(int r) const { return kBand + static_cast<size_t>(r) * row_bytes(); }
  Out(Rig& g, DType type, int r, int c, int l) : t(type), rows(r), cols(c), ld(l) {
#if TS_BLOCKS_RECORD
    base = g.filled<uint8_t>(bytes(), kGuard);
#else
    (void)g;
#endif
  }
  void* ptr() const { return base + kBand; }
  uint16_t* bf16() const { return reinterpret_cast<uint16_t*>(base + kBand); }

#if TS_BLOCKS_RECORD
  // The live elements = fn(row, col); the padding keeps the guard.
  template <typename F>
  void set(Rig& g, const F& fn) const {
    if (t == DType::kF32) {
      uint32_t guard;
      std::memset(&guard, kGuard, 4);
      g.put(reinterpret_cast<uint32_t*>(ptr()), static_cast<size_t>(rows) * ld, [&](size_t i) {
        const int c = static_cast<int>(i % ld);
        uint32_t u = guard;
        if (c < cols) {
          const float v = fn(static_cast<int>(i / ld), c);
          std::memcpy(&u, &v, 4);
        }
        return u;
      });
    } else {
      g.put(bf16(), static_cast<size_t>(rows) * ld, [&](size_t i) {
        const int c = static_cast<int>(i % ld);
        return c < cols ? kernels::dense::float_to_bf16_bits(fn(static_cast<int>(i / ld), c)) : static_cast<uint16_t>(kGuard * 257);
      });
    }
  }
  void save(Rig& g, const std::vector<int>& pick) const {
    g.save(base, kBand);
    for (int r : pick) g.save(base + at(r), row_bytes());
    g.save(base + at(rows), kTailRows * row_bytes());
  }
  void save(Rig& g) const { g.save(base, bytes()); }
#else
  // The picked rows as floats; *broken counts changed guard bytes.
  std::vector<float> read(Rig& g, const std::vector<int>& pick, size_t* broken) const {
    for (uint8_t b : g.load(kBand)) *broken += b != kGuard;
    std::vector<float> v(pick.size() * cols);
    for (size_t i = 0; i < pick.size(); ++i) {
      const auto raw = g.load(row_bytes());
      for (int c = 0; c < cols; ++c) v[i * cols + c] = kernels::dense::load_as(t, raw.data(), c);
      for (size_t b = static_cast<size_t>(cols) * esize(t); b < raw.size(); ++b) *broken += raw[b] != kGuard;
    }
    for (uint8_t b : g.load(kTailRows * row_bytes())) *broken += b != kGuard;
    return v;
  }
  // All rows; a row for which live(r) is false must still hold the guard.
  std::vector<float> read(Rig& g, size_t* broken, const std::function<bool(int)>& live = nullptr) const {
    const auto raw = g.load(bytes());
    std::vector<uint8_t> may(raw.size(), 0);
    std::vector<float> v(static_cast<size_t>(rows) * cols);
    for (int r = 0; r < rows; ++r) {
      if (!live || live(r)) std::memset(may.data() + at(r), 1, cols * esize(t));
      for (int c = 0; c < cols; ++c) v[static_cast<size_t>(r) * cols + c] = kernels::dense::load_as(t, raw.data() + at(r), c);
    }
    for (size_t i = 0; i < raw.size(); ++i) *broken += !may[i] && raw[i] != kGuard;
    return v;
  }
#endif
};

// A BF16 matrix and BF16 inputs by index function. The device copies are followed by NaN, and input padding is NaN.
struct Weights {
  uint64_t seed;
  int n, k;
  float scale;
  uint16_t at(size_t i) const { return value_bf16(seed, i, scale); }
  size_t size() const { return static_cast<size_t>(n) * k; }
};
struct Inputs {
  uint64_t seed;
  int m, k, ld;
  float at(int r, int c) const { return to_float(value_bf16(seed, static_cast<size_t>(r) * k + c, 1.0f)); }
};

#if TS_BLOCKS_RECORD

struct Diff {};  // the check process has the real one

inline const uint16_t* up(Rig& g, const Weights& w) {
  return g.up<uint16_t>(w.size() + 2048, [&](size_t i) { return i < w.size() ? w.at(i) : static_cast<uint16_t>(0x7fc0); });
}
inline const uint16_t* up(Rig& g, const Inputs& x) {
  return g.up<uint16_t>(static_cast<size_t>(x.m + 2) * x.ld, [&](size_t i) {
    const int r = static_cast<int>(i / x.ld), c = static_cast<int>(i % x.ld);
    return r < x.m && c < x.k ? value_bf16(x.seed, static_cast<size_t>(r) * x.k + c, 1.0f) : static_cast<uint16_t>(0x7fc0);
  });
}
inline MatrixDesc desc(const uint16_t* dev, int n, int k) {
  MatrixDesc m;
  m.n = n;
  m.k = k;
  m.data = dev;
  return m;
}

#else

constexpr double kBar = 2e-6;

inline double half_ulp(double v) { return v == 0.0 ? 1e-40 : std::ldexp(1.0, std::ilogb(v) - 8); }
inline float round_bf(float f) { return to_float(kernels::dense::float_to_bf16_bits(f)); }

inline std::vector<uint16_t> host(const Weights& w) {
  std::vector<uint16_t> v(w.size());
  ref::Pool::global().parallel_for(static_cast<int64_t>((v.size() + 65535) / 65536), [&](int64_t c) {
    for (size_t i = static_cast<size_t>(c) * 65536; i < std::min(v.size(), static_cast<size_t>(c + 1) * 65536); ++i) v[i] = w.at(i);
  });
  return v;
}

struct Diff {
  double rel = 0;    // relative norm
  double worst = 0;  // worst element, in units of its tolerance
  double backward = 0;  // norm of the error over the norm of the sums of absolute products
  size_t n = 0;
  std::string str() const {
    char b[96];
    std::snprintf(b, sizeof b, "rel %.2e, worst element %.2f of its tolerance", rel, worst);
    return b;
  }
};

// got against ref (FP32 values before the output rounding), with the per-element scale `mag` (sum of |products| and
// |residual|); BF16 outputs add half a step.
inline Diff compare(const std::vector<float>& got, const std::vector<float>& ref, const std::vector<float>& mag, DType t) {
  Diff d;
  d.n = got.size();
  double num = 0, den = 0, all = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    const double g = got[i], r = ref[i];
    const double tol = kBar * mag[i] + (t == DType::kBF16 ? half_ulp(std::fabs(r) + kBar * mag[i]) : 0.0) + 1e-38;
    const double e = std::fabs(g - r);
    d.worst = std::isfinite(e) ? std::max(d.worst, e / tol) : 1e30;
    num += e * e;
    den += r * r;
    all += static_cast<double>(mag[i]) * mag[i];
  }
  d.backward = std::sqrt(num / (all > 0 ? all : 1));
  d.rel = std::sqrt(num / (den > 0 ? den : 1));
  return d;
}

// The bar is 2e-6 in norm. For 64 values and more the error is taken relative to the result. Fewer values can all cancel:
// the result is then small by accident while the rounding errors are those of the products, which no summation avoids. The
// measure that stays fair is the normwise backward error, |y - y_ref| <= 2e-6 * |sum of absolute products|: the same
// number, over what the sum was made of.
constexpr size_t kNormElements = 64;

inline void expect(const Diff& d, DType t, const std::string& what) {
  const double err = d.n >= kNormElements ? d.rel : d.backward;
  if (!(d.worst <= 1.0) || (t == DType::kF32 && !(err <= kBar))) {
    std::fprintf(stderr, "    %s: %s, backward %.2e\n", what.c_str(), d.str().c_str(), d.backward);
    CHECK(d.worst <= 1.0);
    CHECK(t != DType::kF32 || err <= kBar);
  }
}

struct Sums {
  std::vector<float> v, mag;
};
// Reference sums of the picked rows, and their sums of absolute products.
inline Sums ref_sums(const std::vector<uint16_t>& w, int n, int k, const std::vector<float>& a) {
  const int64_t R = static_cast<int64_t>(a.size() / k);
  Sums s;
  s.v.resize(static_cast<size_t>(R) * n);
  s.mag.resize(s.v.size());
  ref::matmul(a.data(), R, ref::Bf16Rows(w.data(), n, k), s.v.data(), ref::Pool::global());
  std::vector<float> aa(a);
  for (auto& v : aa) v = std::fabs(v);
  std::vector<uint16_t> wa(w);
  for (auto& b : wa) b &= 0x7fff;
  ref::matmul(aa.data(), R, ref::Bf16Rows(wa.data(), n, k), s.mag.data(), ref::Pool::global());
  return s;
}
inline std::vector<float> rows_of(const Inputs& x, const std::vector<int>& pick) {
  std::vector<float> a;
  a.reserve(pick.size() * x.k);
  for (int r : pick)
    for (int c = 0; c < x.k; ++c) a.push_back(x.at(r, c));
  return a;
}
inline double rel_between(const std::vector<float>& a, const std::vector<float>& b) {
  double num = 0, den = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    num += (static_cast<double>(a[i]) - b[i]) * (static_cast<double>(a[i]) - b[i]);
    den += static_cast<double>(b[i]) * b[i];
  }
  return std::sqrt(num / den);
}

#endif

}  // namespace blocks_test
}  // namespace ts

