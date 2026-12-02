// A minimal non-owning view of contiguous elements (C++17 has no std::span).
#pragma once

#include <cassert>
#include <cstddef>
#include <type_traits>
#include <vector>

namespace ts {

template <typename T>
class Span {
 public:
  using element_type = T;
  using value_type = typename std::remove_cv<T>::type;

  constexpr Span() = default;
  constexpr Span(T* data, size_t size) : data_(data), size_(size) {}
  template <size_t N>
  constexpr Span(T (&array)[N]) : data_(array), size_(N) {}  // NOLINT: implicit by design
  template <typename A, typename U = T, typename = typename std::enable_if<std::is_const<U>::value>::type>
  Span(const std::vector<value_type, A>& v) : data_(v.data()), size_(v.size()) {}  // NOLINT
  template <typename A>
  Span(std::vector<value_type, A>& v) : data_(v.data()), size_(v.size()) {}  // NOLINT
  // Span<T> converts to Span<const T>.
  template <typename U, typename = typename std::enable_if<std::is_same<const U, T>::value>::type>
  constexpr Span(Span<U> other) : data_(other.data()), size_(other.size()) {}  // NOLINT

  constexpr T* data() const { return data_; }
  constexpr size_t size() const { return size_; }
  constexpr bool empty() const { return size_ == 0; }
  constexpr T* begin() const { return data_; }
  constexpr T* end() const { return data_ + size_; }
  T& operator[](size_t i) const {
    assert(i < size_);
    return data_[i];
  }
  Span subspan(size_t offset, size_t count) const {
    assert(offset <= size_ && count <= size_ - offset);
    return Span(data_ + offset, count);
  }
  Span subspan(size_t offset) const {
    assert(offset <= size_);
    return Span(data_ + offset, size_ - offset);
  }

 private:
  T* data_ = nullptr;
  size_t size_ = 0;
};

}  // namespace ts
