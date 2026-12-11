// Where a model comes from: a Hugging Face folder (hf_folder.h) or a .2sw version 2 file (sw2.h). Both give the same
// texts and tensors, so detect_hf_model() and everything after it cannot tell them apart.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/status.h"
#include "weights/safetensors.h"

namespace ts {
namespace weights {

struct HfLimits {
  size_t max_config_bytes = 1u << 20;       // each of the config files
  size_t max_index_bytes = 16u << 20;       // model.safetensors.index.json
  size_t max_header_bytes = 16u << 20;      // sum over all shards
  size_t max_tensors = 65536;               // sum over all shards
  size_t max_shards = 1024;
  size_t max_dir_entries = 4096;
  size_t max_tensor_name = 256;
  uint64_t max_tokenizer_bytes = 64u << 20;  // each tokenizer file
};

// All tensors of a model, sorted by name; names are unique. data pointers belong to the source's mappings.
class TensorList {
 public:
  // Refuses duplicate names, bad names and too many tensors.
  static Result<TensorList> make(std::vector<StTensor> tensors, const HfLimits& limits = HfLimits());
  const StTensor* find(std::string_view name) const;  // nullptr if absent
  // Position in all(), or npos.
  size_t index_of(std::string_view name) const;
  const std::vector<StTensor>& all() const { return tensors_; }
  static constexpr size_t npos = static_cast<size_t>(-1);

 private:
  std::vector<StTensor> tensors_;
};

class ModelSource {
 public:
  virtual ~ModelSource() = default;

  virtual const std::string& dir() const = 0;  // the folder or the file, for messages
  virtual const TensorList& tensors() const = 0;
  virtual uint64_t tensor_bytes() const = 0;
  // Raw text of the configs ("" if absent).
  virtual const std::string& config_text() const = 0;
  virtual const std::string& quant_text() const = 0;       // hf_quant_config.json
  virtual const std::string& generation_text() const = 0;  // generation_config.json
  // The content of a tokenizer or template file (the names of HfFolder::text_file). kNotFound if the model has none.
  virtual Result<std::string> text(const std::string& name) const = 0;
  // Base pointer of a single-file mmap backing all tensors (nullptr for multi-file HF folders or memory-only).
  virtual const uint8_t* file_mmap_base() const { return nullptr; }
  // Advises the OS to drop clean file-backed mmap pages from the page cache after weights have been uploaded.
  virtual void drop_page_cache() const {}

 protected:
  ModelSource() = default;
  ModelSource(ModelSource&&) = default;
  ModelSource& operator=(ModelSource&&) = default;
};

}  // namespace weights
}  // namespace ts
