// Stand-in for vision::decode (vision/image.h) for server tests and the mock server: it reads
// only a PNG signature and IHDR size and returns a gray image of that size (limits enforced).
// Link it only into binaries that do not link the real vision module.
#include <cstring>

#include "vision/image.h"
#include "vision/video_decode.h"

namespace ts {
namespace vision {

ImageFormat sniff_format(Span<const uint8_t> bytes) {
  if (bytes.size() >= 8 && std::memcmp(bytes.data(), "\x89PNG\r\n\x1a\n", 8) == 0) return ImageFormat::kPng;
  if (bytes.size() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF) return ImageFormat::kJpeg;
  return ImageFormat::kUnknown;
}

Result<Image> decode(Span<const uint8_t> bytes, const ImageLimits& limits) {
  if (bytes.size() > limits.max_encoded_bytes) return resource_exhausted("stub decode: image too large");
  if (sniff_format(bytes) != ImageFormat::kPng || bytes.size() < 24 || std::memcmp(bytes.data() + 12, "IHDR", 4) != 0)
    return invalid_argument("stub decode: only PNG headers are understood");
  auto be32 = [&](size_t at) {
    return (static_cast<uint32_t>(bytes[at]) << 24) | (static_cast<uint32_t>(bytes[at + 1]) << 16) |
           (static_cast<uint32_t>(bytes[at + 2]) << 8) | bytes[at + 3];
  };
  Image img;
  img.width = be32(16);
  img.height = be32(20);
  if (img.width == 0 || img.height == 0) return invalid_argument("stub decode: zero size");
  if (img.width > limits.max_width || img.height > limits.max_height ||
      static_cast<uint64_t>(img.width) * img.height > limits.max_pixels)
    return resource_exhausted("stub decode: %ux%u is above the limits", img.width, img.height);
  img.rgb.assign(img.pixel_count() * 3, 128);
  return img;
}

Result<std::vector<Image>> decode_video(Span<const uint8_t>, VideoDecoderMode, const VideoDecodeLimits&) {
  return unimplemented("stub decode_video: not available in stub vision build");
}

}  // namespace vision
}  // namespace ts
