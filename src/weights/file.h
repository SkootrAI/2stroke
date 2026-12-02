// Writing and reading .2sw files (format.h). Host-only.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "core/status.h"
#include "weights/format.h"

namespace ts {
namespace weights {

// A tensor as the writer plans it and as the reader returns it.
struct TensorInfo {
  std::string name;
  DType dtype = DType::kU8;
  Layout layout = Layout::kPlain;
  Group group = Group::kText;
  std::vector<int64_t> shape;
  uint64_t offset = 0;  // from the start of the data section
  uint64_t nbytes = 0;
  uint64_t checksum = 0;

  int64_t numel() const {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return n;
  }
  std::string describe() const;  // "bf16[201024, 2304] plain @0x0"
};

// Header fields chosen by the producer of a file.
struct FileOptions {
  uint32_t model_id = kModelInkling2Mini;
  DenseMode dense_mode = DenseMode::kQ8;
  uint32_t q8_group = 128;
  uint32_t q8_method = 1;
  ModelConfig config{};
  std::string meta_json = "{}";
};

// Writes a .2sw file in two phases: begin() fixes the tensor list (names, dtypes, shapes; every
// byte size follows from them), assigns aligned offsets (text tensors first) and creates
// "<path>.tmp" at its final size; write() stores one tensor's bytes (any order, each once);
// finish() checks that every tensor was written, writes the index and the header, syncs and
// renames the file to <path>. A writer destroyed before finish() removes the temporary file.
class FileWriter {
 public:
  FileWriter() = default;
  ~FileWriter();
  FileWriter(const FileWriter&) = delete;
  FileWriter& operator=(const FileWriter&) = delete;

  Status begin(const std::string& path, const FileOptions& options, std::vector<TensorInfo> tensors);
  // Writes tensor `index` (its position in the list given to begin()). bytes must equal its nbytes.
  Status write(size_t index, const void* data, size_t bytes);
  Status finish();

  const std::vector<TensorInfo>& tensors() const { return tensors_; }
  uint64_t data_bytes() const { return data_bytes_; }
  uint64_t file_bytes() const { return data_offset_ + data_bytes_; }

 private:
  void abort();

  std::string path_, tmp_path_;
  int fd_ = -1;
  FileOptions options_;
  std::vector<TensorInfo> tensors_;
  std::vector<bool> written_;
  std::string strings_;
  uint64_t index_offset_ = 0, strings_offset_ = 0, config_offset_ = 0, meta_offset_ = 0;
  uint64_t data_offset_ = 0, data_bytes_ = 0, text_bytes_ = 0;
};

struct ReadOptions {
  // Recompute every tensor checksum on open (reads the whole file; uses `threads` threads,
  // 0 = all cores). The header and index checksums are always checked.
  bool verify_data = false;
  int threads = 0;
};

// A memory-mapped, validated .2sw file. Validation on open (before anything is returned):
// magic, versions, header checksum, section bounds and non-overlap, meta checksum, and for every
// tensor: a unique printable name, known dtype/layout/group, 1..4 positive dims, nbytes equal to
// the element count times the dtype size, kTensorAlign-aligned offset, inside the data section,
// no overlap with another tensor, text tensors inside [0, text_bytes) and vision ones after.
class WeightFile {
 public:
  WeightFile() = default;
  ~WeightFile();
  WeightFile(const WeightFile&) = delete;
  WeightFile& operator=(const WeightFile&) = delete;

  Status open(const std::string& path, const ReadOptions& options = ReadOptions());
  Status open_slice(const std::string& path, uint64_t slice_offset, uint64_t slice_bytes,
                    const ReadOptions& options = ReadOptions());
  // Populate an in-memory WeightFile without writing any file to disk.
  void open_memory(const FileHeader& header, const ModelConfig& config, std::vector<TensorInfo> tensors,
                   std::vector<uint8_t> data, std::string label = "<memory>");
  void release_memory_data() { owned_data_.clear(); owned_data_.shrink_to_fit(); data_ = nullptr; }
  void close();

  const std::string& path() const { return path_; }
  const FileHeader& header() const { return header_; }
  const ModelConfig& config() const { return config_; }
  const std::string& meta_json() const { return meta_; }
  DenseMode dense_mode() const { return static_cast<DenseMode>(header_.dense_mode); }

  const std::vector<TensorInfo>& tensors() const { return tensors_; }
  const TensorInfo* find(const std::string& name) const;
  // Host pointer to a tensor's bytes inside the mapping.
  const uint8_t* data(const TensorInfo& t) const { return data_ + t.offset; }
  const uint8_t* data_base() const { return data_; }
  uint64_t data_bytes() const { return header_.data_bytes; }
  uint64_t text_bytes() const { return header_.text_bytes; }

  // Recomputes all tensor checksums (also done by open() with verify_data).
  Status verify_checksums(int threads = 0) const;

 private:
  std::string path_;
  void* map_ = nullptr;
  size_t map_size_ = 0;
  std::vector<uint8_t> owned_data_;
  const uint8_t* data_ = nullptr;
  FileHeader header_{};
  ModelConfig config_{};
  std::string meta_;
  std::vector<TensorInfo> tensors_;
  std::map<std::string, size_t> by_name_;
};

}  // namespace weights
}  // namespace ts
