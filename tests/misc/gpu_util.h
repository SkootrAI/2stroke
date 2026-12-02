// Small helpers shared by the misc / sampling GPU tests: device iteration and a buffer pool that
// uploads host vectors and downloads device ranges.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "backend/backend.h"
#include "core/test.h"
#include "kernels/dense/dense_format.h"

namespace ts {
namespace misc_test {

inline backend::Backend* backend_or_null() {
  static auto b = backend::create_default_backend();
  return b.is_ok() ? b->get() : nullptr;
}

inline void for_each_device(const std::function<void(backend::Device&, backend::Stream&)>& fn) {
  backend::Backend* b = backend_or_null();
  if (!b) SKIP("no GPU backend");
  for (int i = 0; i < b->device_count(); ++i) {
    auto dev = b->open_device(i);
    REQUIRE_OK(dev);
    auto stream = (*dev)->create_stream();
    REQUIRE_OK(stream);
    std::printf("  [device %d: %s]\n", i, (*dev)->info().arch.c_str());
    fn(**dev, **stream);
  }
}

inline void ok_or_throw(const Status& s) {
  if (!s.is_ok()) throw std::runtime_error(s.to_string());
}

// Owns device buffers; every allocation is 256-byte aligned (the runtime's alignment) and zeroed.
class Pool {
 public:
  explicit Pool(backend::Device& d) : d_(d) {}
  backend::Device& device() { return d_; }

  void* raw(size_t bytes) {
    auto b = d_.alloc(bytes < 256 ? 256 : bytes);
    if (!b.is_ok()) throw std::runtime_error(b.status().to_string());
    bufs_.push_back(std::move(*b));
    if (!zs_) {
      auto s = d_.create_stream();
      if (!s.is_ok()) throw std::runtime_error(s.status().to_string());
      zs_ = std::move(*s);
    }
    ok_or_throw(d_.fill_bytes_async(bufs_.back(), 0, 0, bufs_.back().size(), *zs_));
    ok_or_throw(zs_->synchronize());
    return bufs_.back().data();
  }
  template <typename T>
  T* zeros(size_t n) {
    return static_cast<T*>(raw(n * sizeof(T)));
  }
  template <typename T>
  T* up(const std::vector<T>& v) {
    T* p = zeros<T>(v.size() ? v.size() : 1);
    if (!v.empty()) ok_or_throw(d_.copy_to_device(find(p), 0, v.data(), v.size() * sizeof(T)));
    return p;
  }
  template <typename T>
  void put(T* p, const std::vector<T>& v, size_t elem_off = 0) {
    backend::Buffer& b = find(p);
    const size_t off = reinterpret_cast<const uint8_t*>(p) - static_cast<const uint8_t*>(b.data()) + elem_off * sizeof(T);
    ok_or_throw(d_.copy_to_device(b, off, v.data(), v.size() * sizeof(T)));
  }
  template <typename T>
  std::vector<T> down(const T* p, size_t n) {
    std::vector<T> v(n);
    backend::Buffer& b = find(p);
    const size_t off = reinterpret_cast<const uint8_t*>(p) - static_cast<const uint8_t*>(b.data());
    ok_or_throw(d_.copy_to_host(v.data(), b, off, n * sizeof(T)));
    return v;
  }

 private:
  backend::Buffer& find(const void* p) {
    const uint8_t* q = static_cast<const uint8_t*>(p);
    for (auto& b : bufs_) {
      const uint8_t* s = static_cast<const uint8_t*>(b.data());
      if (q >= s && q < s + b.size()) return b;
    }
    throw std::runtime_error("pointer not in pool");
  }
  backend::Device& d_;
  std::vector<backend::Buffer> bufs_;
  std::unique_ptr<backend::Stream> zs_;
};

inline std::vector<uint16_t> to_bf16(const std::vector<float>& v) {
  std::vector<uint16_t> o(v.size());
  for (size_t i = 0; i < v.size(); ++i) o[i] = kernels::dense::float_to_bf16_bits(v[i]);
  return o;
}
inline std::vector<float> from_bf16(const std::vector<uint16_t>& v) {
  std::vector<float> o(v.size());
  for (size_t i = 0; i < v.size(); ++i) o[i] = kernels::dense::bf16_bits_to_float(v[i]);
  return o;
}
inline std::vector<float> normal(size_t n, uint64_t seed, double scale, double mean = 0.0) {
  kernels::dense::Rng r(seed);
  std::vector<float> v(n);
  for (auto& x : v) x = static_cast<float>(mean + scale * r.normal());
  return v;
}
// bf16-rounded copy (values exactly representable).
inline std::vector<float> bf16_round(std::vector<float> v) {
  for (auto& x : v) x = kernels::dense::bf16_bits_to_float(kernels::dense::float_to_bf16_bits(x));
  return v;
}

// bf16 comparison statistics. A difference counts as "1 ulp" when it is at most one bf16 ulp of the
// larger magnitude plus abs_slack (fp32 noise of a value that comes out of a cancelling sum is relative
// to the vector, not to the element), else as "more".
struct UlpStats {
  size_t n = 0, diff1 = 0, diff_more = 0;
  double max_rel = 0.0;
  float worst_gpu = 0, worst_ref = 0;
  double worst = 0;
  void add(float gpu, float ref, double abs_slack = 0.0) {
    ++n;
    if (gpu == ref) return;
    const double m = std::fmax(std::fabs(gpu), std::fabs(ref));
    const double ulp = m > 0 ? std::ldexp(1.0, std::ilogb(m) - 7) : 1e-38;
    const double ad = std::fabs(static_cast<double>(gpu) - ref);
    const double d = ad / (ulp + abs_slack);
    if (d <= 1.0 + 1e-9)
      ++diff1;
    else
      ++diff_more;
    if (d > worst) {
      worst = d;
      worst_gpu = gpu;
      worst_ref = ref;
    }
    max_rel = std::fmax(max_rel, ad / (m > 0 ? m : 1));
  }
  std::string str() const {
    std::string s = std::to_string(n) + " values, " + std::to_string(diff1) + " differ by 1 ulp, " +
                    std::to_string(diff_more) + " by more";
    if (diff_more) s += " (worst gpu " + std::to_string(worst_gpu) + " ref " + std::to_string(worst_ref) + ")";
    return s;
  }
};

}  // namespace misc_test
}  // namespace ts
