#include "blocks/matrix.h"

#include <cmath>

namespace ts {
namespace blocks {

const char* matrix_format_name(MatrixFormat f) {
  switch (f) {
    case MatrixFormat::kBF16: return "bf16";
    case MatrixFormat::kNVFP4: return "nvfp4";
    case MatrixFormat::kFP8: return "fp8";
    case MatrixFormat::kOctane: return "octane";
    case MatrixFormat::kQ8_0: return "q8_0";
  }
  return "?";
}

size_t MatrixDesc::bytes() const {
  const size_t e = static_cast<size_t>(n) * static_cast<size_t>(k);
  switch (format) {
    case MatrixFormat::kBF16: return e * 2;
    case MatrixFormat::kNVFP4: return e / 2 + e / 16;
    case MatrixFormat::kFP8: return e;
    case MatrixFormat::kOctane: return e / 2 + 32;
    case MatrixFormat::kQ8_0: return (e / 32) * 34;
  }
  return 0;
}

namespace {

bool aligned(const void* p, size_t a) { return reinterpret_cast<uintptr_t>(p) % a == 0; }

// Every row must be in exactly one segment.
Status check_segments(const MatrixDesc& m, const char* what) {
  if (m.num_segments < 1 || m.num_segments > kMaxScaleSegments)
    return invalid_argument("%s: %d scale segments (1..%d)", what, m.num_segments, kMaxScaleSegments);
  for (int i = 0; i < m.num_segments; ++i) {
    const ScaleSegment& s = m.segments[i];
    if (!(s.scale > 0.0f) || !std::isfinite(s.scale))
      return invalid_argument("%s: the scale of segment %d is not a positive finite number", what, i);
    if (s.row_step == 1) {
      if (s.row_begin % 16 != 0 || s.row_end % 16 != 0)
        return invalid_argument("%s: segment %d covers rows %d..%d; bounds must be multiples of 16", what, i, s.row_begin,
                                s.row_end);
    } else if (s.row_step != 2) {
      return invalid_argument("%s: segment %d has row step %d (1 or 2)", what, i, s.row_step);
    }
    if (s.row_begin < 0 || s.row_begin >= s.row_end || s.row_end > m.n)
      return invalid_argument("%s: segment %d covers rows %d..%d of %d", what, i, s.row_begin, s.row_end, m.n);
  }
  if (m.segments[0].row_step == 2) {
    const ScaleSegment &a = m.segments[0], &b = m.segments[1];
    if (m.num_segments != 2 || b.row_step != 2 || a.row_begin != 0 || b.row_begin != 1 || a.row_end != m.n || b.row_end != m.n)
      return invalid_argument("%s: an interleaved pair is two segments with row step 2 over all rows, from row 0 and row 1",
                              what);
    return Status::ok();
  }
  int next = 0;
  for (int i = 0; i < m.num_segments; ++i) {
    const ScaleSegment& s = m.segments[i];
    if (s.row_step != 1 || s.row_begin != next)
      return invalid_argument("%s: segment %d starts at row %d with step %d; expected row %d, step 1", what, i, s.row_begin,
                              s.row_step, next);
    next = s.row_end;
  }
  if (next != m.n) return invalid_argument("%s: the segments end at row %d of %d", what, next, m.n);
  return Status::ok();
}

}  // namespace

Status check_matrix_shape(const MatrixDesc& m, const char* what) {
  if (m.n <= 0 || m.k <= 0) return invalid_argument("%s: shape %d x %d", what, m.n, m.k);
  if (!m.data) return invalid_argument("%s: no data", what);
  if (!aligned(m.data, 256) || !aligned(m.scales, 256)) return invalid_argument("%s: data and scales must be 256-byte aligned", what);
  switch (m.format) {
    case MatrixFormat::kBF16:
      if (m.k % 16 != 0) return invalid_argument("%s: a bf16 matrix needs inputs in multiples of 16 (found %d)", what, m.k);
      if (m.ld != 0 && m.ld != m.k) return invalid_argument("%s: a bf16 matrix has no gaps (ld %d, inputs %d)", what, m.ld, m.k);
      if (m.scales || m.num_segments != 0) return invalid_argument("%s: a bf16 matrix has no scales", what);
      return Status::ok();
    case MatrixFormat::kNVFP4:
      if (m.n % 16 != 0 || m.k % 64 != 0)
        return invalid_argument("%s: an nvfp4 matrix needs outputs in multiples of 16 and inputs in multiples of 64 (found %d x %d)",
                                what, m.n, m.k);
      if (m.ld != 0) return invalid_argument("%s: an nvfp4 matrix has no leading dimension", what);
      if (!m.scales) return invalid_argument("%s: an nvfp4 matrix needs its block scales", what);
      return check_segments(m, what);
    case MatrixFormat::kFP8:
      if (m.k % 64 != 0)
        return invalid_argument("%s: an fp8 matrix needs inputs in multiples of 64 (found %d x %d)", what, m.n, m.k);
      if (m.ld != 0 && m.ld != m.k) return invalid_argument("%s: an fp8 matrix has no gaps (ld %d, inputs %d)", what, m.ld, m.k);
      if (m.scales) return Status::ok();  // per-row FP32 scales [n] on device
      return check_segments(m, what);
    case MatrixFormat::kOctane:
      if (m.n % 16 != 0 || m.k % 16 != 0)
        return invalid_argument("%s: an octane matrix needs outputs and inputs in multiples of 16 (found %d x %d)", what, m.n, m.k);
      if (m.ld != 0) return invalid_argument("%s: an octane matrix has no leading dimension", what);
      if (!m.scales) return invalid_argument("%s: an octane matrix needs its 32-byte metadata", what);
      return Status::ok();
    case MatrixFormat::kQ8_0:
      if (m.k % 32 != 0)
        return invalid_argument("%s: a q8_0 matrix needs inputs in multiples of 32 (found %d x %d)", what, m.n, m.k);
      if (m.ld != 0) return invalid_argument("%s: a q8_0 matrix has no leading dimension", what);
      if (m.num_segments != 0) return invalid_argument("%s: a q8_0 matrix has no scale segments", what);
      return Status::ok();
  }
  return invalid_argument("%s: unknown number format %d", what, static_cast<int>(m.format));
}

Status check_matrix(const MatrixDesc& m, const char* what) {
  TS_RETURN_IF_ERROR(check_matrix_shape(m, what));
  if (m.format == MatrixFormat::kNVFP4 && m.segments[0].row_step != 1)
    return unimplemented("%s: no kernel for interleaved %s pairs", what, matrix_format_name(m.format));
  if (m.format == MatrixFormat::kFP8 && !m.scales && m.segments[0].row_step != 1)
    return unimplemented("%s: no kernel for interleaved %s pairs", what, matrix_format_name(m.format));
  return Status::ok();
}

}  // namespace blocks
}  // namespace ts
