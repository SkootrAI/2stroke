// A read-only, memory-mapped safetensors reader that treats the file as untrusted input.
//
// Format (the public safetensors description): an 8-byte little-endian header length N, then N
// bytes of UTF-8 JSON (an object; it may be padded at the end with spaces), then the byte buffer.
// Each JSON member except "__metadata__" describes one tensor:
//   "name": {"dtype": "BF16", "shape": [d0, d1, ...], "data_offsets": [begin, end]}
// with offsets relative to the start of the byte buffer. "__metadata__" maps strings to strings.
//
// open() validates everything before any tensor is handed out:
//  - the header length fits in the file and is at most max_header_bytes; the JSON is strict
//    (server/json.h), an object, and has no duplicate names;
//  - every tensor has a known dtype, a shape of non-negative integers whose element count and byte
//    size do not overflow, and data_offsets with begin <= end <= buffer size and
//    end - begin == numel * dtype size;
//  - tensors do not overlap. With require_dense (the default) they must also cover the byte buffer
//    without holes, as the format asks of writers.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "core/status.h"

namespace ts {
namespace weights {

enum class StDType : uint8_t {
  kBool,
  kU8,
  kI8,
  kU16,
  kI16,
  kF16,
  kBF16,
  kU32,
  kI32,
  kF32,
  kU64,
  kI64,
  kF64,
  kF8E4M3,  // "F8_E4M3" (e4m3fn)
  kF8E5M2,  // "F8_E5M2"
};
size_t st_dtype_size(StDType t);
const char* st_dtype_name(StDType t);  // the safetensors spelling, e.g. "F8_E4M3"
// Parses a safetensors dtype string; kInvalidArgument for unknown ones.
Result<StDType> parse_st_dtype(const std::string& s);

struct StTensor {
  std::string name;
  StDType dtype = StDType::kU8;
  std::vector<int64_t> shape;
  uint64_t begin = 0;  // offset in the byte buffer
  uint64_t nbytes = 0;
  const uint8_t* data = nullptr;  // into the mapping

  int64_t numel() const {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return n;
  }
  // "BF16[201024, 2304]"
  std::string describe() const;
};

struct StOpenOptions {
  size_t max_header_bytes = 100u << 20;
  bool require_dense = true;  // tensors must tile the byte buffer exactly (no holes)
};

class SafetensorsFile {
 public:
  SafetensorsFile() = default;
  ~SafetensorsFile();
  SafetensorsFile(const SafetensorsFile&) = delete;
  SafetensorsFile& operator=(const SafetensorsFile&) = delete;

  Status open(const std::string& path, const StOpenOptions& options = StOpenOptions());
  void close();

  const std::string& path() const { return path_; }
  uint64_t file_bytes() const { return map_size_; }
  uint64_t data_offset() const { return 8 + header_bytes_; }
  // The raw JSON header (for provenance hashes).
  const char* header_text() const { return static_cast<const char*>(map_) + 8; }
  uint64_t header_bytes() const { return header_bytes_; }

  // nullptr if absent.
  const StTensor* find(const std::string& name) const;
  // Like find, but checks the dtype and shape and returns a descriptive error otherwise.
  Result<const StTensor*> get(const std::string& name, StDType dtype, const std::vector<int64_t>& shape) const;
  // All tensors, sorted by name.
  const std::vector<StTensor>& tensors() const { return tensors_; }
  const std::map<std::string, std::string>& metadata() const { return metadata_; }

  // Hint the kernel to read ahead (sequential use of the whole mapping).
  void advise_sequential() const;

 private:
  std::string path_;
  void* map_ = nullptr;
  size_t map_size_ = 0;
  uint64_t header_bytes_ = 0;
  std::vector<StTensor> tensors_;
  std::map<std::string, size_t> by_name_;
  std::map<std::string, std::string> metadata_;
};

}  // namespace weights
}  // namespace ts
