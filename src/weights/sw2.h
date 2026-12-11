// The 2stroke model file (.2sw), version 2: one file with all a model needs. Version 1 is
// format.h and stays as it is; the two share the magic and the place of the version number.
//
// Everything is little-endian. The layout is fixed by the content, so there is exactly one valid file for given content:
//
//   [0, 4096)      header: Sw2Header, the rest zero
//   [4096, ...)    the section table: Sw2Section[section_count], in the order of their kinds, the data last
//   then           the sections in that order, each at the next multiple of 64; the last one (the data) at the next
//                  multiple of 4096, and it ends the file. All padding is zero.
//
// Sections (Sw2Kind): the tensor index and the tensor names, the texts of the model folder byte for byte, the manifest
// (where the model came from), and the tensor data: every tensor's bytes as stored in the source, each at the next
// multiple of 256. The tensors of the model's TensorPlan come first, in plan order, so the first plan.total_bytes bytes
// of the data section are the plan's image; then the tensors the plan checks but does not place.
//
// The number format of a matrix is not written down. It is read from the tensors, as for a folder, so a label cannot
// disagree with them.
//
// Hashes are SHA-256: of the header, the section table, every section but the data, and every tensor. open() checks all
// but the tensors'; verify() checks those and the padding between them.
//
// Reading treats the file as untrusted. Refused, with a message that names what was found: another version, an unknown
// section, flag, dtype or manifest key, a non-zero reserved byte, a missing section, anything that is not exactly where
// the layout puts it, sizes over HfLimits, shapes that overflow, tensor names that are not printable ASCII or not unique,
// a file that is shorter or longer than the header says, and what is not a regular file.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "core/sha256.h"
#include "core/status.h"
#include "weights/format.h"
#include "weights/model_source.h"

namespace ts {
namespace weights {

constexpr uint32_t kSw2Version = 2;
constexpr uint32_t kSw2LayoutAsStored = 1;  // tensor bytes as in the source, placed as above
constexpr uint64_t kSw2SectionAlign = 64;
constexpr size_t kSw2MaxDims = 8;  // as the safetensors reader
constexpr size_t kSw2MaxManifest = 1u << 20;
constexpr size_t kSw2MaxLicense = 1u << 20;

enum class Sw2Kind : uint32_t {
  kIndex = 1,   // Sw2Tensor[], in offset order
  kNames = 2,   // the names in the same order, with nothing between them
  kConfig = 3,  // the texts; the number is part of the format, the file name is in sw2.cpp
  kQuant = 4,
  kGeneration = 5,
  kTokenizer = 6,
  kTokenizerConfig = 7,
  kVocab = 8,
  kMerges = 9,
  kAddedTokens = 10,
  kSpecialTokensMap = 11,
  kChatTemplate = 12,
  kLicense = 13,
  kManifest = 14,
  kData = 15,  // sha256 all zero: the tensors have their own. Always last in the file.
};
constexpr uint32_t kSw2Kinds = 15;
constexpr bool sw2_is_text(uint32_t k) {
  return k >= static_cast<uint32_t>(Sw2Kind::kConfig) && k <= static_cast<uint32_t>(Sw2Kind::kLicense);
}
// "config.json", ...; nullptr for the kinds that are not texts.
const char* sw2_text_name(uint32_t kind);
// Whether a file of this layout must have, and may have, the section.
bool sw2_required(uint32_t kind, uint32_t layout);
bool sw2_allowed(uint32_t kind, uint32_t layout);
uint64_t sw2_max_bytes(uint32_t kind, const HfLimits& limits);

#pragma pack(push, 1)
struct Sw2Header {
  char magic[8];           // kMagic (format.h)
  uint32_t version;        // kSw2Version, at the same place as in version 1
  uint32_t header_bytes;   // 4096
  uint32_t layout;         // kSw2LayoutAsStored
  uint32_t section_count;
  uint64_t file_bytes;
  uint8_t table_sha256[32];
  uint8_t header_sha256[32];  // of the 4096 bytes with this field zero
};
static_assert(sizeof(Sw2Header) == 96);

struct Sw2Section {
  uint32_t kind;
  uint32_t flags;  // 0
  uint64_t offset;
  uint64_t bytes;
  uint8_t sha256[32];
  uint64_t reserved;  // 0
};
static_assert(sizeof(Sw2Section) == 64);

struct Sw2Tensor {
  uint32_t name_bytes;
  uint8_t dtype;       // sw2_dtype_code
  uint8_t ndim;        // 0..8
  uint16_t reserved;   // 0
  int64_t shape[kSw2MaxDims];  // unused: 0
  uint64_t offset;     // in the data section
  uint64_t nbytes;
  uint8_t sha256[32];
  uint64_t reserved2;  // 0
};
static_assert(sizeof(Sw2Tensor) == 128);
#pragma pack(pop)

// The dtype's number in the file. Part of the format: a number never changes its meaning.
uint8_t sw2_dtype_code(StDType t);
bool sw2_dtype(uint8_t code, StDType* out);

// The manifest: a record of where the file came from. Nothing in it changes what the model can do; the family is
// compared with the one that the tensors and the config give.
struct Sw2SourceFile {
  std::string name;
  uint64_t bytes = 0;
  std::string sha256;  // hex
};
struct Sw2Manifest {
  std::string packer;    // "2stroke v2026.11.23"
  std::string family;    // "qwen3"
  std::string name;      // display name, "" = unknown
  std::string repo;      // "" = unknown
  std::string revision;  // "" = unknown
  std::string quantization;                // how the weights were quantized, "" = as published by the source
  std::vector<Sw2SourceFile> files;        // the source's weight files
};
std::string sw2_manifest_json(const Sw2Manifest& m);
Result<Sw2Manifest> sw2_parse_manifest(std::string_view text);

class Sw2File final : public ModelSource {
 public:
  Sw2File() = default;
  ~Sw2File() override;
  Sw2File(const Sw2File&) = delete;
  Sw2File& operator=(const Sw2File&) = delete;

  Status open(const std::string& path, const HfLimits& limits = HfLimits());
  // The same checks on bytes in memory, which must stay valid (tests and fuzzing).
  Status open_memory(const uint8_t* data, size_t bytes, const HfLimits& limits = HfLimits());

  const std::string& dir() const override { return path_; }
  const TensorList& tensors() const override { return tensors_; }
  uint64_t tensor_bytes() const override { return tensor_bytes_; }
  const std::string& config_text() const override { return config_; }
  const std::string& quant_text() const override { return quant_; }
  const std::string& generation_text() const override { return generation_; }
  Result<std::string> text(const std::string& name) const override;
  const uint8_t* file_mmap_base() const override { return map_ ? base_ : nullptr; }
  void drop_page_cache() const override;

  const Sw2Manifest& manifest() const { return manifest_; }
  uint32_t layout() const { return layout_; }
  // In data order.
  const std::vector<Sw2Tensor>& records() const { return records_; }
  const std::vector<std::string>& names() const { return names_; }
  uint64_t data_offset() const { return data_offset_; }
  const std::vector<Sw2Section>& sections() const { return sections_; }
  std::string_view section(Sw2Kind kind) const;  // "" if absent
  uint64_t file_bytes() const { return size_; }
  // Device and inode of the open file (0 from memory).
  uint64_t dev() const { return dev_; }
  uint64_t inode() const { return inode_; }

  // Every tensor's SHA-256 and the zero padding between tensors. threads 0 = all cores.
  Status verify(int threads = 0) const;

 private:
  void close();
  Status parse(const HfLimits& limits);
  bool zeros(uint64_t from, uint64_t to) const;

  std::string path_, config_, quant_, generation_;
  const uint8_t* base_ = nullptr;
  uint64_t size_ = 0, dev_ = 0, inode_ = 0;
  uint32_t layout_ = 0;
  void* map_ = nullptr;
  std::vector<Sw2Section> sections_;
  std::vector<Sw2Tensor> records_;       // in offset order
  std::vector<std::string> names_;       // same order
  uint64_t data_offset_ = 0;
  TensorList tensors_;
  uint64_t tensor_bytes_ = 0;
  Sw2Manifest manifest_;
};

// Refuses a file whose manifest names another family than its tensors and config give.
Status check_sw2_family(const Sw2File& file, const std::string& detected);

// The format version of a .2sw file (1 or 2; other numbers are returned as they are). kInvalidArgument: not a .2sw file.
Result<uint32_t> sw2_file_version(const std::string& path);

// A model at `path`: a folder, or a .2sw version 2 file. A version 1 file is refused: it holds one model's device image
// and is opened by WeightFile (file.h).
Result<std::unique_ptr<ModelSource>> open_model_source(const std::string& path, const HfLimits& limits = HfLimits());

}  // namespace weights
}  // namespace ts
