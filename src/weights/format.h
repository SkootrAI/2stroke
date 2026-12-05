// The 2stroke weight file (.2sw), version 1: on-disk structures, enums and the checksum.
//
// A .2sw file holds one model's weights already in the device layouts of src/model/layout.h, so a
// loader only copies bytes: the data section IS the device image (one allocation, one sequential
// copy, every tensor pointer = device base + offset). src/weights/README.md describes the tensors.
//
// File layout (little-endian, all offsets in bytes from the start of the file):
//
//   [0, 4096)                    FileHeader (512 bytes used, the rest zero)
//   [index_offset, +index_bytes) TensorRecord[tensor_count], sorted by data offset
//   [strings_offset, +bytes)     tensor names, concatenated (no terminators)
//   [config_offset, +bytes)      ModelConfig (binary, fixed size)
//   [meta_offset, +bytes)        meta JSON (UTF-8): converter, source, options, the source config.json
//   (zero padding to a multiple of 4096)
//   [data_offset, +data_bytes)   tensor data; every tensor starts at a multiple of kTensorAlign
//                                from data_offset. Text-model tensors first ([0, text_bytes)),
//                                then the optional vision tower.
//
// Integrity: header_checksum covers the header (with that field zeroed); meta_checksum covers the
// index, strings, config and meta sections; every TensorRecord carries the checksum of its bytes.
// The checksum is our own 64-bit hash (hash64 below): it detects corruption and truncation, it is
// not a cryptographic digest.
#pragma once

#include <cstddef>
#include <cstdint>

namespace ts {
namespace weights {

constexpr char kMagic[8] = {'2', 'S', 'T', 'R', 'O', 'K', 'E', 'W'};
constexpr uint32_t kFormatVersion = 1;
// Version of the device-memory contract (src/model/layout.h, "contract version 1")
// whose layouts the data section uses. A loader refuses other versions.
constexpr uint32_t kLayoutVersion = 1;
constexpr uint32_t kModelInkling2Mini = 1;

constexpr size_t kHeaderRegion = 4096;  // header region size; data_offset is a multiple of it
constexpr size_t kTensorAlign = 256;    // == model::kDeviceAlign
constexpr int kMaxDims = 4;
constexpr size_t kMaxNameBytes = 256;

// Element type of a stored tensor.
enum class DType : uint8_t {
  kU8 = 0,    // raw bytes (expert codes / scales planes)
  kI8 = 1,    // Q8G values
  kBF16 = 2,
  kF16 = 3,
  kF32 = 4,
};
constexpr int kNumDTypes = 5;
size_t dtype_size(DType t);
const char* dtype_name(DType t);

// How the bytes of a tensor are arranged. kPlain is row-major C order of `shape`.
enum class Layout : uint8_t {
  kPlain = 0,
  kQ8Values = 1,        // Q8G int8 values [n][k] (kernels/dense/dense_format.h)
  kQ8Scales = 2,        // Q8G FP32 group scales [n][groups]
  kT16Nvfp4Codes = 3,   // expert codes, shape [experts][rows][row_bytes], T16 tiling (layout.h 3.2)
  kT16Nvfp4Scales = 4,  // E4M3 block scales, [experts][rows][row_scale_bytes], T16 tiling
  kT16Mxfp8Codes = 5,
  kT16Mxfp8Scales = 6,  // UE8M0 scales
};
constexpr int kNumLayouts = 7;
const char* layout_name(Layout l);

// Which part of the model a tensor belongs to. The loader uploads [0, text_bytes) by default.
enum class Group : uint8_t {
  kText = 0,
  kVision = 1,
};

// Storage of the dense projections and the LM head (the header's dense_mode).
enum class DenseMode : uint32_t {
  kQ8 = 0,    // Q8G int8 + FP32 group scales: tensors "<name>.q" and "<name>.s" (production)
  kBF16 = 1,  // the checkpoint's BF16 values unchanged: "<name>.w" (exact; parity work)
  kF16 = 2,   // FP16 conversion of the BF16 values: "<name>.w" (not exact for |w| < 6.1e-5)
  kNvfp4 = 3, // T16 NVFP4 dense projections (.codes/.scales/.gscale); lm_head stays Q8
};
const char* dense_mode_name(DenseMode m);

#pragma pack(push, 1)
struct FileHeader {
  char magic[8];
  uint32_t format_version;
  uint32_t header_bytes;  // sizeof(FileHeader)
  uint32_t layout_version;
  uint32_t model_id;
  uint32_t dense_mode;    // DenseMode
  uint32_t q8_group;      // Q8G group size (0 = per row) when dense_mode == kQ8
  uint32_t q8_method;     // kernels::dense::QuantMethod
  uint32_t tensor_count;
  uint32_t flags;         // bit 0: vision tensors present
  uint32_t reserved0;
  uint64_t index_offset, index_bytes;
  uint64_t strings_offset, strings_bytes;
  uint64_t config_offset, config_bytes;
  uint64_t meta_offset, meta_bytes;
  uint64_t data_offset, data_bytes;
  uint64_t text_bytes;    // data bytes of the text model (a prefix of the data section)
  uint64_t file_bytes;
  uint64_t meta_checksum;
  uint64_t header_checksum;  // hash64 of this header with header_checksum = 0
  uint8_t reserved[512 - 8 - 4 * 10 - 8 * 14];
};
static_assert(sizeof(FileHeader) == 512, "FileHeader is 512 bytes");

struct TensorRecord {
  uint32_t name_offset;  // into the strings section
  uint32_t name_bytes;
  uint8_t dtype;         // DType
  uint8_t layout;        // Layout
  uint8_t ndim;          // 1..kMaxDims
  uint8_t group;         // Group
  uint32_t reserved;
  int64_t shape[kMaxDims];  // unused dims are 0
  uint64_t offset;       // from data_offset; a multiple of kTensorAlign
  uint64_t nbytes;
  uint64_t checksum;     // hash64 of the bytes
};
static_assert(sizeof(TensorRecord) == 72, "TensorRecord is 72 bytes");

// Model hyper-parameters, written by the converter from config.json (and checked there against the
// checkpoint), checked again by the loader against the constants of src/model/layout.h.
struct ModelConfig {
  int32_t hidden;
  int32_t layers;
  int32_t heads;
  int32_t kv_heads;
  int32_t head_dim;
  int32_t d_rel;
  int32_t rel_extent;
  int32_t window;
  int32_t experts;
  int32_t top_k;
  int32_t inter;
  int32_t vocab;        // unpadded_vocab_size: LM head rows
  int32_t vocab_embed;  // vocab_size: embedding rows
  int32_t conv_taps;
  int32_t gate_rank;
  int32_t loop_begin;
  int32_t loop_end;
  int32_t passes;
  int32_t block_every;
  int32_t nvfp4_layers;   // experts of layers [0, nvfp4_layers) are NVFP4, the rest MXFP8
  uint32_t global_mask;   // bit l = layer l is global (not in local_layer_ids)
  int32_t eos_token_id;
  float rms_eps;
  float qk_clip;
  float rel_clip;
  float log_floor;
  float log_alpha;
  float gate_cap;
  float up_cap;
  float route_scale;
  float logit_cap;
  float nvfp4_denominator;  // outer_scale_denominator of every NVFP4 tensor (checked equal)
  uint8_t reserved[256 - 22 * 4 - 10 * 4];
};
static_assert(sizeof(ModelConfig) == 256, "ModelConfig is 256 bytes");
#pragma pack(pop)

// 64-bit checksum of a byte range (our own design: four 64-bit lanes over 32-byte stripes, each a
// multiply-xorshift mix, combined with the length). Not cryptographic. Same value on every host
// (little-endian is assumed and checked at compile time where it matters).
uint64_t hash64(const void* data, size_t n, uint64_t seed = 0);

// Streaming form of hash64: feeding the bytes in any split gives the same result as one call.
class Hasher {
 public:
  explicit Hasher(uint64_t seed = 0);
  void update(const void* data, size_t n);
  uint64_t finish() const;

 private:
  void stripe(const uint8_t* p);
  uint64_t lane_[4];
  uint8_t tail_[32];
  size_t tail_n_ = 0;
  uint64_t total_ = 0;
};

inline uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

}  // namespace weights
}  // namespace ts
