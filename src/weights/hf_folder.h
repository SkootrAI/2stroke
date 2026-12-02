// A Hugging Face model folder (safetensors), read as untrusted input: one weight file or a sharded index, the JSON
// configs, and the tokenizer files. Nothing here knows a model family (hf_detect.h does) and nothing is allocated on a
// device.
//
// open() refuses, naming what was found:
//  - a file that is not a regular file, or a symlink that resolves outside the folder (absolute or relative). The one
//    exception is the Hugging Face download cache: in models--ORG--NAME/snapshots/REVISION a link may end in a file of
//    models--ORG--NAME/blobs that is named by its hash, and nowhere else;
//  - a shard name with anything but [A-Za-z0-9._-], a leading dot, or no ".safetensors" suffix (so no path at all);
//  - a *.safetensors file in the folder that the index does not name, several single files, or an index and a
//    model.safetensors together: it must be clear which bytes are the model;
//  - an index entry whose tensor is not in the named shard, a shard tensor that is not in the index, a tensor in two
//    shards, an index total_size that is not the sum of the tensors;
//  - everything SafetensorsFile refuses (header, dtype, shape overflow, bounds, overlap, holes), for every shard;
//  - a text file, header, tensor count, shard count or name over its limit (HfLimits).
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "core/status.h"
#include "server/json.h"
#include "weights/model_source.h"
#include "weights/safetensors.h"

namespace ts {
namespace weights {

// A text from a file made safe for a message or a log: control and non-ASCII bytes become '?', long texts are cut.
std::string shown(std::string_view text, size_t max = 160);

// The shard index. In memory, so that it can be tested and fuzzed without files.
struct HfIndex {
  std::vector<std::string> shards;                 // unique, sorted
  std::map<std::string, size_t> shard_of_tensor;   // index into shards
  bool has_total_size = false;
  uint64_t total_size = 0;
};
Result<HfIndex> parse_hf_index(std::string_view text, const HfLimits& limits = HfLimits());
// OK if `name` may be used as a file name inside the folder.
Status check_shard_name(std::string_view name);
// Checks the tensors of every shard against the index (per_shard[i] belongs to index.shards[i]).
Status check_hf_index(const HfIndex& index, const std::vector<const std::vector<StTensor>*>& per_shard);

// A weight file of the folder, as it was when it was opened.
struct HfShard {
  std::string name;
  const uint8_t* data = nullptr;  // the whole file
  uint64_t bytes = 0;
  uint64_t dev = 0, inode = 0;
  int64_t mtime_s = 0, mtime_ns = 0;
};

class HfFolder final : public ModelSource {
 public:
  Status open(const std::string& dir, const HfLimits& limits = HfLimits());
  // The configs and texts only, with the same checks: no weight file is looked at, and there are no tensors.
  Status open_texts(const std::string& dir, const HfLimits& limits = HfLimits());

  const std::string& dir() const override { return dir_; }  // resolved
  const TensorList& tensors() const override { return tensors_; }
  size_t shard_count() const { return shards_.size(); }
  uint64_t tensor_bytes() const override { return tensor_bytes_; }

  // Raw text of the configs ("" if the file is absent; config.json is required).
  const std::string& config_text() const override { return config_; }
  const std::string& quant_text() const override { return quant_; }            // hf_quant_config.json
  const std::string& generation_text() const override { return generation_; }  // generation_config.json

  // Resolved path of a tokenizer or template file, "" if absent. Checked for being a regular file inside the folder and
  // for its size only; the text module reads it. tokenizer.json is required.
  // Keys: tokenizer.json, tokenizer_config.json, vocab.json, merges.txt, added_tokens.json, special_tokens_map.json,
  // chat_template.jinja.
  std::string text_file(const std::string& name) const;
  Result<std::string> text(const std::string& name) const override;

  // For packing (pack.h).
  const std::vector<HfShard>& shard_files() const { return shard_files_; }
  bool sharded() const { return sharded_; }
  // The snapshot's revision when the folder is in a shared download cache, else "".
  std::string cache_revision() const;
  // A small file that is not part of the model (a license). Same checks as the others; kNotFound if absent.
  Result<std::string> extra_text(const std::string& name, size_t max_bytes) const;

 private:
  Status open_files(const std::string& dir, const HfLimits& limits, bool weights);

  std::string dir_, config_, quant_, generation_;
  std::vector<std::unique_ptr<SafetensorsFile>> shards_;
  TensorList tensors_;
  std::map<std::string, std::string> text_files_;
  uint64_t tensor_bytes_ = 0;
  std::vector<HfShard> shard_files_;
  bool sharded_ = false;
  HfLimits limits_;
};

}  // namespace weights
}  // namespace ts
