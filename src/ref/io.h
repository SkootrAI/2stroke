// File access for the CPU reference: a read-only mmap safetensors reader and a small .npy
// reader/writer (little-endian, C order; dtypes f2, f4, f8, i8 on read; f4 on write).
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "core/status.h"

namespace ts {
namespace ref {

struct TensorView {
  std::string dtype;           // safetensors dtype string: "BF16", "F32", "U8", "F8_E4M3", ...
  std::vector<int64_t> shape;  // row-major
  const uint8_t* data = nullptr;
  size_t nbytes = 0;
  int64_t numel() const {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return n;
  }
};

class SafetensorsFile {
 public:
  SafetensorsFile() = default;
  ~SafetensorsFile();
  SafetensorsFile(const SafetensorsFile&) = delete;
  SafetensorsFile& operator=(const SafetensorsFile&) = delete;

  Status open(const std::string& path);
  bool has(const std::string& name) const { return tensors_.count(name) != 0; }
  // nullptr if absent.
  const TensorView* find(const std::string& name) const;
  const std::map<std::string, TensorView>& tensors() const { return tensors_; }

 private:
  void* map_ = nullptr;
  size_t map_size_ = 0;
  std::map<std::string, TensorView> tensors_;
};

// A loaded .npy array, converted to the given element type on load.
struct NpyArray {
  std::vector<int64_t> shape;
  std::vector<float> f;     // float data (from f2/f4/f8)
  std::vector<int64_t> i;   // integer data (from i8/i4)
  int64_t numel() const {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return n;
  }
};

Result<NpyArray> npy_load(const std::string& path);
// Loads rows [row0, row0 + nrows) of the first axis only (float arrays); avoids reading
// multi-GB files whole.
Result<NpyArray> npy_load_rows(const std::string& path, int64_t row0, int64_t nrows);
Status npy_save_f32(const std::string& path, const std::vector<int64_t>& shape, const float* data);

}  // namespace ref
}  // namespace ts
