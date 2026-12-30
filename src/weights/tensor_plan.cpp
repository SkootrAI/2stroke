#include "weights/tensor_plan.h"

#include <algorithm>
#include <cstring>

#include "weights/hf_folder.h"

namespace ts {
namespace weights {

const char* number_format_name(NumberFormat f) {
  switch (f) {
    case NumberFormat::kBF16: return "BF16";
    case NumberFormat::kF32: return "F32";
    case NumberFormat::kF16: return "F16";
    case NumberFormat::kNVFP4: return "NVFP4";
    case NumberFormat::kFP8: return "FP8";
    case NumberFormat::kQ8_0: return "Q8_0";
    case NumberFormat::kOctane: return "Octane";
  }
  return "?";
}

const char* nvfp4_layout_name(Nvfp4Layout l) {
  switch (l) {
    case Nvfp4Layout::kNone: return "none";
    case Nvfp4Layout::kModelOpt: return "modelopt";
    case Nvfp4Layout::kCompressedTensors: return "compressed-tensors";
  }
  return "?";
}

float MatrixFormat::nvfp4_scale() const {
  float f = 0;
  if (global_scale && global_scale->data) std::memcpy(&f, global_scale->data, 4);
  return layout == Nvfp4Layout::kCompressedTensors ? 1.0f / f : f;
}

std::string MatrixFormat::describe() const {
  std::string s = std::string(number_format_name(kind)) + " [" + std::to_string(out) + ", " + std::to_string(in) + "]";
  if (kind == NumberFormat::kNVFP4) s += " group " + std::to_string(group);
  if (kind == NumberFormat::kFP8) s += scale_per_row ? " one scale per row" : " one scale";
  const bool ct = layout == Nvfp4Layout::kCompressedTensors;
  if (values) s += std::string(ct ? " (weight_packed " : " (weight ") + values->describe();
  if (scales) s += ", weight_scale " + scales->describe();
  if (global_scale) s += std::string(ct ? ", weight_global_scale " : ", weight_scale_2 ") + global_scale->describe();
  if (input_scale) s += std::string(ct ? ", input_global_scale " : ", input_scale ") + input_scale->describe();
  return s + (values ? ")" : "");
}

const PlanItem* TensorPlan::find(TensorRole role, int layer, TensorPart part) const {
  for (const PlanItem& i : items)
    if (i.role == role && i.layer == layer && i.part == part) return &i;
  return nullptr;
}

const PlanMatrix* TensorPlan::matrix(TensorRole role, int layer) const {
  for (const PlanMatrix& m : matrices)
    if (m.role == role && m.layer == layer) return &m;
  return nullptr;
}

Status TensorPlan::add(const StTensor* src, TensorRole role, int layer, TensorPart part) {
  PlanItem i;
  i.src = src;
  i.role = role;
  i.layer = layer;
  i.part = part;
  i.rows = src->shape.size() >= 2 ? static_cast<uint64_t>(src->shape[0]) : 1;
  if (src->nbytes == 0 || i.rows == 0 || src->nbytes % i.rows != 0)
    return invalid_argument("tensor '%s' %s has no data", shown(src->name).c_str(), src->describe().c_str());
  i.row_bytes = src->nbytes / i.rows;
  i.nbytes = src->nbytes;
  constexpr uint64_t kMax = 1ull << 60;
  const uint64_t at = (total_bytes + kAlign - 1) / kAlign * kAlign;
  if (total_bytes > kMax || i.nbytes > kMax - at) return resource_exhausted("the model is larger than 2^60 bytes");
  i.offset = at;
  total_bytes = at + i.nbytes;
  items.push_back(i);
  return Status::ok();
}

namespace {

// Index of the first value that must not be there, or n.
size_t first_bad(StDType t, bool is_scale, const uint8_t* p, size_t n) {
  auto scan16 = [&](uint16_t exp) {
    for (size_t i = 0; i < n; ++i) {
      uint16_t v;
      std::memcpy(&v, p + 2 * i, 2);
      if ((v & exp) == exp) return i;
    }
    return n;
  };
  switch (t) {
    case StDType::kBF16: return scan16(0x7F80);
    case StDType::kF16: return scan16(0x7C00);
    case StDType::kF32:
      for (size_t i = 0; i < n; ++i) {
        uint32_t v;
        std::memcpy(&v, p + 4 * i, 4);
        if ((v & 0x7F800000u) == 0x7F800000u) return i;
      }
      return n;
    case StDType::kF8E4M3:
      for (size_t i = 0; i < n; ++i)
        if ((p[i] & 0x7F) == 0x7F || (is_scale && (p[i] & 0x80))) return i;
      return n;
    default: return n;
  }
}

}  // namespace

Status read_rows(const PlanItem& item, uint64_t first, uint64_t count, uint8_t* out) {
  if (first > item.rows || count > item.rows - first) return out_of_range("rows outside '%s'", shown(item.src->name).c_str());
  const size_t n = static_cast<size_t>(count * item.row_bytes);
  std::memcpy(out, item.src->data + first * item.row_bytes, n);  // the source is not aligned
  const size_t size = st_dtype_size(item.src->dtype);
  const bool scale = item.part != TensorPart::kValues;
  const size_t bad = first_bad(item.src->dtype, scale, out, n / size);
  if (bad != n / size)
    return invalid_argument("tensor '%s' %s: element %llu is %s", shown(item.src->name).c_str(),
                            item.src->describe().c_str(),
                            static_cast<unsigned long long>(first * item.row_bytes / size + bad),
                            item.src->dtype == StDType::kF8E4M3 && (out[bad] & 0x7F) != 0x7F ? "a negative scale"
                                                                                             : "not finite");
  return Status::ok();
}

Status run_plan(const TensorPlan& plan, PlanSink* sink, size_t piece_bytes) {
  uint64_t largest = 0;
  for (const PlanItem& i : plan.items) {
    if (i.row_bytes > piece_bytes)
      return resource_exhausted("tensor '%s': a row has %llu bytes, the piece limit is %zu", shown(i.src->name).c_str(),
                                static_cast<unsigned long long>(i.row_bytes), piece_bytes);
    largest = std::max(largest, i.nbytes);
  }
  std::vector<uint8_t> buf(static_cast<size_t>(std::min<uint64_t>(largest, piece_bytes)));
  TS_RETURN_IF_ERROR(sink->begin(plan));
  for (const PlanItem& i : plan.items) {
    const uint64_t step = piece_bytes / i.row_bytes;
    for (uint64_t r = 0; r < i.rows; r += step) {
      const uint64_t k = std::min(step, i.rows - r);
      TS_RETURN_IF_ERROR(read_rows(i, r, k, buf.data()));
      TS_RETURN_IF_ERROR(sink->write(i, i.offset + r * i.row_bytes, buf.data(), static_cast<size_t>(k * i.row_bytes)));
    }
  }
  return sink->finish();
}

}  // namespace weights
}  // namespace ts
