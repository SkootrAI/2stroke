// What to place where when a model is loaded: a list of source tensors with their role and an offset, and the number
// format of each matrix. Sizes come from the model's config as values. A plan allocates nothing on a device: run_plan()
// pushes bounded pieces into a PlanSink (device upload, .2sw writer, or a test).
//
// The bytes are placed as stored (lossless). Layouts that a kernel wants (tiling, order of nibbles) are
// the next step's business: a producer for such a layout reads row ranges through read_rows().
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "core/status.h"
#include "weights/safetensors.h"

namespace ts {
namespace weights {

enum class NumberFormat : uint8_t {
  kBF16,
  kF32,
  kF16,
  kNVFP4,  // U8 (two E2M1 codes a byte), F8_E4M3 scale per 16 inputs, F32 scale per matrix (Nvfp4Layout: by what names)
  kFP8,    // F8_E4M3 values with a scale per matrix or per output row
  kQ8_0,   // GGML Q8_0 packed blocks: U8 [out, in/32, 34] (FP16 scale + 32 x INT8 per block)
  kOctane, // Octane Tile-16x16 2D-WHT L=12 trellis: .octane U8 + .octane_meta U8[E, 32]
};
const char* number_format_name(NumberFormat f);
constexpr uint32_t format_bit(NumberFormat f) { return 1u << static_cast<uint32_t>(f); }

// How an NVFP4 matrix is stored. The codes and the block scales are the same; the F32 number is not.
//   kModelOpt           .weight, .weight_scale, .weight_scale_2, .input_scale (F32[]):              value = e s S
//   kCompressedTensors  .weight_packed, .weight_scale, .weight_global_scale, .input_global_scale (F32[1]):  value = e s / G
enum class Nvfp4Layout : uint8_t { kNone, kModelOpt, kCompressedTensors };
const char* nvfp4_layout_name(Nvfp4Layout l);  // "none", "modelopt", "compressed-tensors"

// The number format of one matrix and the tensors that hold it. Pointers are into the TensorList. Tensors that the
// format does not have are nullptr.
struct MatrixFormat {
  NumberFormat kind = NumberFormat::kBF16;
  int64_t out = 0, in = 0;  // logical shape: y = W x, W[out, in]
  int group = 0;            // NVFP4: inputs per scale
  Nvfp4Layout layout = Nvfp4Layout::kNone;
  bool scale_per_row = false;             // FP8: one scale per output row, else one per matrix
  const StTensor* values = nullptr;       // .weight (or .weight_packed)
  const StTensor* scales = nullptr;       // .weight_scale
  const StTensor* global_scale = nullptr; // .weight_scale_2 (or .weight_global_scale)
  const StTensor* input_scale = nullptr;  // .input_scale (or .input_global_scale): activations, not used
  // NVFP4: the factor of the whole matrix, S or FP32(1 / G).
  float nvfp4_scale() const;
  std::string describe() const;  // "NVFP4 [8, 32] group 16 (U8[8, 16], scales F8_E4M3[8, 2], ...)"
};

enum class TensorRole : uint8_t {
  kEmbedding, kHead, kFinalNorm,
  kInputNorm, kPostNorm, kPreFfnNorm, kPostFfnNorm, kLayerScalar, kQNorm, kKNorm,
  kQProj, kKProj, kVProj, kOProj, kGateProj, kUpProj, kDownProj,
  kGdnInProjQkv, kGdnInProjZ, kGdnInProjA, kGdnInProjB, kGdnOutProj,
  kGdnConv1d, kGdnALog, kGdnDtBias, kGdnNorm,
  kMhcAttnWeight, kMhcAttnBias, kMhcFfnWeight, kMhcFfnBias,
  kMtpPreFcNormEmbed, kMtpPreFcNormHidden, kMtpFc, kMtpNorm,
};
enum class TensorPart : uint8_t { kValues, kScales, kGlobalScale, kInputScale, kKvScale };

struct PlanItem {
  const StTensor* src = nullptr;
  TensorRole role = TensorRole::kEmbedding;
  int layer = -1;  // -1: not in a layer
  TensorPart part = TensorPart::kValues;
  uint64_t rows = 1;       // first dimension of a matrix; 1 for vectors and scalars
  uint64_t row_bytes = 0;
  uint64_t offset = 0;     // in the image, 256-byte aligned
  uint64_t nbytes = 0;     // rows * row_bytes
};

struct PlanMatrix {
  TensorRole role = TensorRole::kEmbedding;
  int layer = -1;
  MatrixFormat format;
};

// The tensor must be valid as long as the plan (they point into the HfFolder).
struct TensorPlan {
  static constexpr uint64_t kAlign = 256;
  std::vector<PlanItem> items;        // in offset order, no gaps but the alignment
  std::vector<PlanMatrix> matrices;   // every weight matrix, embedding and head included
  std::vector<const StTensor*> skipped;  // source tensors that are checked but not placed (a tied head)
  uint64_t total_bytes = 0;           // end of the last item

  const PlanItem* find(TensorRole role, int layer, TensorPart part = TensorPart::kValues) const;
  const PlanMatrix* matrix(TensorRole role, int layer) const;
  // Appends with the next aligned offset. `src` needs a shape whose byte size does not overflow (the reader checks that).
  Status add(const StTensor* src, TensorRole role, int layer, TensorPart part);
};

// Copies rows [first, first + count) of an item to out (count * row_bytes bytes). Refuses values that no model has: a
// non-finite BF16, F16 or F32, an E4M3 NaN code, and a negative E4M3 scale.
Status read_rows(const PlanItem& item, uint64_t first, uint64_t count, uint8_t* out);

class PlanSink {
 public:
  virtual ~PlanSink() = default;
  virtual Status begin(const TensorPlan& plan) = 0;
  // Bytes [offset, offset + n) of the image. Pieces arrive in order and do not overlap.
  virtual Status write(const PlanItem& item, uint64_t offset, const uint8_t* bytes, size_t n) = 0;
  virtual Status finish() = 0;
};

// Runs the plan through a buffer of at most piece_bytes (this is all the host memory it takes). A row longer than
// piece_bytes is refused.
Status run_plan(const TensorPlan& plan, PlanSink* sink, size_t piece_bytes = 64u << 20);

}  // namespace weights
}  // namespace ts
