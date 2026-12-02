// libFuzzer target: PNG / JPEG decoding of untrusted image bytes (src/vision/image.h) and the
// EXIF / orientation / compositing helpers. Nothing may crash or read out of bounds; a decoded
// image must be valid and within the limits.
//
// Mutated PNGs would almost all stop at the first chunk CRC, so a second decode runs on a copy
// whose chunk CRCs are recomputed (our own CRC-32, ISO 3309 / the PNG standard, clause 5.5).
// Note: libpng and libjpeg are system libraries and are not ASan-instrumented; overflows inside
// them are only caught where they touch memory we allocated (the row buffers).
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "vision/image.h"

using namespace ts;
using namespace ts::vision;

namespace {

uint32_t crc32(const uint8_t* p, size_t n) {
  static uint32_t table[256];
  static bool init = false;
  if (!init) {
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
      table[i] = c;
    }
    init = true;
  }
  uint32_t c = 0xFFFFFFFFu;
  for (size_t i = 0; i < n; ++i) c = table[(c ^ p[i]) & 0xFF] ^ (c >> 8);
  return c ^ 0xFFFFFFFFu;
}

// Rewrites every complete chunk's CRC in place.
void fix_png_crcs(std::vector<uint8_t>* b) {
  size_t at = 8;
  while (at + 12 <= b->size()) {
    const uint8_t* q = b->data() + at;
    const uint64_t len = (uint64_t(q[0]) << 24) | (q[1] << 16) | (q[2] << 8) | q[3];
    if (len > b->size() - at - 12) break;
    const uint32_t c = crc32(q + 4, static_cast<size_t>(len) + 4);
    uint8_t* out = b->data() + at + 8 + len;
    out[0] = static_cast<uint8_t>(c >> 24);
    out[1] = static_cast<uint8_t>(c >> 16);
    out[2] = static_cast<uint8_t>(c >> 8);
    out[3] = static_cast<uint8_t>(c);
    at += 12 + static_cast<size_t>(len);
  }
}

void check_decoded(const Result<Image>& r, const ImageLimits& lim) {
  if (!r.is_ok()) {
    const StatusCode c = r.status().code();
    if (c != StatusCode::kInvalidArgument && c != StatusCode::kResourceExhausted && c != StatusCode::kUnimplemented)
      std::abort();
    return;
  }
  const Image& img = r.value();
  if (!img.valid()) std::abort();
  // EXIF orientation may swap the sides, so check against the larger limit.
  const uint32_t side = lim.max_width > lim.max_height ? lim.max_width : lim.max_height;
  if (img.width > side || img.height > side || img.pixel_count() > lim.max_pixels) std::abort();
  for (int o = 1; o <= 8; ++o) {
    const Image t = apply_orientation(img, o);
    if (!t.valid() || t.pixel_count() != img.pixel_count()) std::abort();
  }
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  ImageLimits lim;
  lim.max_encoded_bytes = 1u << 20;
  lim.max_width = 1024;
  lim.max_height = 1024;
  lim.max_pixels = 1u << 18;
  const Span<const uint8_t> in(data, size);
  check_decoded(decode(in, lim), lim);
  if (sniff_format(in) == ImageFormat::kPng) {
    std::vector<uint8_t> fixed(data, data + size);
    fix_png_crcs(&fixed);
    check_decoded(decode(Span<const uint8_t>(fixed.data(), fixed.size()), lim), lim);
  }
  // The APP1 parser on raw bytes (with and without the "Exif\0\0" header).
  const int o = jpeg_exif_orientation(in);
  if (o < 1 || o > 8) std::abort();
  std::vector<uint8_t> exif(6 + size);
  std::memcpy(exif.data(), "Exif\0\0", 6);
  if (size) std::memcpy(exif.data() + 6, data, size);
  const int o2 = jpeg_exif_orientation(Span<const uint8_t>(exif.data(), exif.size()));
  if (o2 < 1 || o2 > 8) std::abort();
  // Compositing on the raw bytes as a small RGBA image.
  if (size >= 4) {
    const uint32_t w = 1 + data[0] % 17, h = static_cast<uint32_t>((size / 4) / w);
    if (h > 0) {
      std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
      composite_rgba_checkerboard(data, w, h, rgb.data());
    }
  }
  return 0;
}
