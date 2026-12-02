// Image decoding for vision inputs, on the system libpng and libjpeg-turbo (dynamic link). Input bytes
// are untrusted (they come from HTTP requests), so every limit is checked BEFORE pixel memory is
// allocated: the encoded size first, then the header dimensions.
//
// Preprocessing for the model (padding to 40-px cells, normalisation) is a separate step
// (vision/preprocess.h). decode() only produces 8-bit RGB.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/span.h"
#include "core/status.h"

namespace ts {
namespace vision {

// Row-major, tightly packed 8-bit RGB: pixel (x, y) is rgb[3 * (y * width + x) + c].
struct Image {
  uint32_t width = 0;
  uint32_t height = 0;
  std::vector<uint8_t> rgb;

  size_t pixel_count() const { return static_cast<size_t>(width) * height; }
  bool valid() const { return width > 0 && height > 0 && rgb.size() == pixel_count() * 3; }
};

struct ImageLimits {
  size_t max_encoded_bytes = 20u << 20;  // compressed input size
  uint32_t max_width = 8192;
  uint32_t max_height = 8192;
  uint64_t max_pixels = 16u << 20;       // width * height (16 Mpx = 48 MB of RGB)
  // JPEG only: rotate / mirror by the EXIF orientation tag (APP1), as a decoder of a file does.
  bool apply_exif_orientation = true;
};

enum class ImageFormat { kUnknown, kPng, kJpeg };

// Detects the format from magic bytes only.
ImageFormat sniff_format(Span<const uint8_t> bytes);

// Decodes PNG or JPEG to RGB8:
//  - Grayscale and palette images are expanded to RGB; 16-bit PNG keeps the high byte of each sample.
//  - Alpha (RGBA, gray+alpha, palette or tRNS transparency) is composited on the 8x8 checkerboard of
//    (204 / 153), with out = (rgb * a + bg * (255 - a) + 127) / 255 in integers.
//  - JPEG: YCbCr and grayscale are converted by libjpeg; Adobe (inverted) CMYK as r = c * k / 255.
//    The EXIF orientation is applied when limits.apply_exif_orientation is set. PNG eXIf is ignored.
//  - No gamma or colour-profile conversion.
// Errors: kInvalidArgument (unknown format, corrupt or truncated data, unsupported encoding),
// kResourceExhausted (a limit was exceeded). Decoder warnings about corrupt data are errors.
Result<Image> decode(Span<const uint8_t> bytes, const ImageLimits& limits = ImageLimits());

// The EXIF orientation (1..8) found in a JPEG's APP1 segment, or 1 if there is none or it cannot be
// read. Exposed for tests; decode() uses it.
int jpeg_exif_orientation(Span<const uint8_t> app1_payload);

// Applies an EXIF orientation 1..8 to an RGB image (2: mirror, 3: rotate 180, 4: flip, 5: transpose,
// 6: rotate 90 clockwise, 7: transverse, 8: rotate 90 counter-clockwise).
Image apply_orientation(const Image& in, int orientation);

// Composites 8-bit RGBA (row-major, 4 bytes a pixel) on the checkerboard.
void composite_rgba_checkerboard(const uint8_t* rgba, uint32_t width, uint32_t height, uint8_t* rgb_out);

}  // namespace vision
}  // namespace ts
