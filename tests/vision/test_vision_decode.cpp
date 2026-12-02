// Host tests for vision::decode (src/vision/decode.cpp): PNG colour types, alpha compositing, 16-bit, palette
// and tRNS, interlacing; JPEG colour, grayscale, EXIF orientation; limits checked before allocation; and
// truncated / bit-flipped inputs (must fail cleanly, never crash). Test images are encoded here with the
// same system libraries.
#include <png.h>
#include <jpeglib.h>

#include <csetjmp>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "core/test.h"
#include "vision/image.h"

using namespace ts;
using namespace ts::vision;

namespace {

using Bytes = std::vector<uint8_t>;

Span<const uint8_t> span(const Bytes& b) { return Span<const uint8_t>(b.data(), b.size()); }

uint32_t rng_state = 12345;
uint32_t rnd() {
  rng_state ^= rng_state << 13;
  rng_state ^= rng_state >> 17;
  rng_state ^= rng_state << 5;
  return rng_state;
}

// ---- PNG encoder (test fixture) ---------------------------------------------------------------------
struct PngOut {
  Bytes bytes;
};
void png_write_cb(png_structp png, png_bytep data, size_t len) {
  PngOut* o = static_cast<PngOut*>(png_get_io_ptr(png));
  o->bytes.insert(o->bytes.end(), data, data + len);
}
void png_flush_cb(png_structp) {}

struct PngSpec {
  uint32_t w = 0, h = 0;
  int color = PNG_COLOR_TYPE_RGB;
  int depth = 8;
  bool interlace = false;
  std::vector<png_color> palette;
  std::vector<uint8_t> trns;  // palette alpha entries
  bool gray_trns = false;
  uint16_t gray_trns_value = 0;
};

// `samples`: rows of packed samples in the PNG's own layout (big-endian for 16-bit).
Bytes encode_png(const PngSpec& s, const Bytes& samples) {
  PngOut out;
  png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
  png_infop info = png_create_info_struct(png);
  if (setjmp(png_jmpbuf(png))) {
    png_destroy_write_struct(&png, &info);
    return Bytes();
  }
  png_set_write_fn(png, &out, png_write_cb, png_flush_cb);
  png_set_IHDR(png, info, s.w, s.h, s.depth, s.color, s.interlace ? PNG_INTERLACE_ADAM7 : PNG_INTERLACE_NONE,
               PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
  if (!s.palette.empty()) png_set_PLTE(png, info, s.palette.data(), static_cast<int>(s.palette.size()));
  if (!s.trns.empty()) png_set_tRNS(png, info, s.trns.data(), static_cast<int>(s.trns.size()), nullptr);
  if (s.gray_trns) {
    png_color_16 c{};
    c.gray = s.gray_trns_value;
    png_set_tRNS(png, info, nullptr, 0, &c);
  }
  png_write_info(png, info);
  const size_t rowbytes = png_get_rowbytes(png, info);
  std::vector<png_bytep> rows(s.h);
  for (uint32_t y = 0; y < s.h; ++y) rows[y] = const_cast<png_bytep>(samples.data() + y * rowbytes);
  png_write_image(png, rows.data());
  png_write_end(png, nullptr);
  png_destroy_write_struct(&png, &info);
  return out.bytes;
}

Bytes random_bytes(size_t n) {
  Bytes b(n);
  for (auto& v : b) v = static_cast<uint8_t>(rnd());
  return b;
}

uint8_t blend(uint8_t c, uint8_t a, uint32_t x, uint32_t y) {
  const uint32_t bg = (((y >> 3) + (x >> 3)) & 1u) == 0 ? 204u : 153u;
  return static_cast<uint8_t>((c * a + bg * (255u - a) + 127u) / 255u);
}

// ---- JPEG encoder (test fixture) --------------------------------------------------------------------
struct JpegSpec {
  uint32_t w = 0, h = 0;
  int components = 3;       // 1 or 3
  int quality = 95;
  bool progressive = false;
  Bytes app1;               // written as an APP1 marker if not empty
};

Bytes encode_jpeg(const JpegSpec& s, const Bytes& pixels) {
  jpeg_compress_struct c;
  jpeg_error_mgr err;
  c.err = jpeg_std_error(&err);
  jpeg_create_compress(&c);
  unsigned char* buf = nullptr;
  unsigned long size = 0;
  jpeg_mem_dest(&c, &buf, &size);
  c.image_width = s.w;
  c.image_height = s.h;
  c.input_components = s.components;
  c.in_color_space = s.components == 1 ? JCS_GRAYSCALE : JCS_RGB;
  jpeg_set_defaults(&c);
  jpeg_set_quality(&c, s.quality, TRUE);
  if (s.progressive) jpeg_simple_progression(&c);
  jpeg_start_compress(&c, TRUE);
  if (!s.app1.empty()) jpeg_write_marker(&c, JPEG_APP0 + 1, s.app1.data(), static_cast<unsigned>(s.app1.size()));
  while (c.next_scanline < c.image_height) {
    JSAMPROW row = const_cast<JSAMPROW>(pixels.data() + static_cast<size_t>(c.next_scanline) * s.w * s.components);
    jpeg_write_scanlines(&c, &row, 1);
  }
  jpeg_finish_compress(&c);
  Bytes out(buf, buf + size);
  jpeg_destroy_compress(&c);
  std::free(buf);
  return out;
}

// EXIF APP1 payload with one orientation entry (TIFF, little- or big-endian).
Bytes exif_orientation(int o, bool little) {
  Bytes p = {'E', 'x', 'i', 'f', 0, 0};
  auto u16 = [&](uint32_t v) {
    if (little) { p.push_back(v & 0xff); p.push_back((v >> 8) & 0xff); }
    else { p.push_back((v >> 8) & 0xff); p.push_back(v & 0xff); }
  };
  auto u32 = [&](uint32_t v) {
    if (little) for (int i = 0; i < 4; ++i) p.push_back((v >> (8 * i)) & 0xff);
    else for (int i = 3; i >= 0; --i) p.push_back((v >> (8 * i)) & 0xff);
  };
  p.push_back(little ? 'I' : 'M');
  p.push_back(little ? 'I' : 'M');
  u16(42);
  u32(8);
  u16(1);         // one entry
  u16(0x0112);    // Orientation
  u16(3);         // SHORT
  u32(1);
  u16(static_cast<uint32_t>(o));
  u16(0);
  u32(0);         // next IFD
  return p;
}

// Smooth test image (JPEG-friendly): values vary slowly so lossy coding stays close.
Bytes smooth_rgb(uint32_t w, uint32_t h) {
  Bytes b(static_cast<size_t>(w) * h * 3);
  for (uint32_t y = 0; y < h; ++y)
    for (uint32_t x = 0; x < w; ++x) {
      uint8_t* p = &b[3 * (static_cast<size_t>(y) * w + x)];
      p[0] = static_cast<uint8_t>(x * 255 / (w > 1 ? w - 1 : 1));
      p[1] = static_cast<uint8_t>(y * 255 / (h > 1 ? h - 1 : 1));
      p[2] = static_cast<uint8_t>(128);
    }
  return b;
}

int max_diff(const Bytes& a, const std::vector<uint8_t>& b) {
  if (a.size() != b.size()) return 1 << 30;
  int m = 0;
  for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(static_cast<int>(a[i]) - b[i]));
  return m;
}

}  // namespace

TEST(vision_sniff) {
  const Bytes png = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
  const Bytes jpg = {0xFF, 0xD8, 0xFF, 0xE0};
  CHECK(sniff_format(span(png)) == ImageFormat::kPng);
  CHECK(sniff_format(span(jpg)) == ImageFormat::kJpeg);
  CHECK(sniff_format(span(Bytes{'G', 'I', 'F', '8'})) == ImageFormat::kUnknown);
  CHECK(sniff_format(span(Bytes())) == ImageFormat::kUnknown);
  auto r = decode(span(Bytes{'G', 'I', 'F', '8', '9', 'a'}));
  CHECK(!r.is_ok());
  CHECK(r.status().code() == StatusCode::kInvalidArgument);
}

TEST(vision_png_rgb_exact) {
  PngSpec s;
  s.w = 37;
  s.h = 23;
  const Bytes px = random_bytes(s.w * s.h * 3);
  auto r = decode(span(encode_png(s, px)));
  REQUIRE_OK(r.status());
  CHECK_EQ(r.value().width, 37u);
  CHECK_EQ(r.value().height, 23u);
  CHECK_EQ(max_diff(px, r.value().rgb), 0);
}

TEST(vision_png_interlaced_exact) {
  PngSpec s;
  s.w = 50;
  s.h = 31;
  s.interlace = true;
  const Bytes px = random_bytes(s.w * s.h * 3);
  auto r = decode(span(encode_png(s, px)));
  REQUIRE_OK(r.status());
  CHECK_EQ(max_diff(px, r.value().rgb), 0);
}

TEST(vision_png_rgba_checkerboard) {
  PngSpec s;
  s.w = 33;
  s.h = 20;
  s.color = PNG_COLOR_TYPE_RGB_ALPHA;
  Bytes px = random_bytes(s.w * s.h * 4);
  for (uint32_t i = 0; i < 10; ++i) px[4 * i + 3] = 0;    // some fully transparent
  for (uint32_t i = 10; i < 20; ++i) px[4 * i + 3] = 255; // some opaque
  auto r = decode(span(encode_png(s, px)));
  REQUIRE_OK(r.status());
  Bytes want(s.w * s.h * 3);
  for (uint32_t y = 0; y < s.h; ++y)
    for (uint32_t x = 0; x < s.w; ++x) {
      const size_t i = y * s.w + x;
      for (int c = 0; c < 3; ++c) want[3 * i + c] = blend(px[4 * i + c], px[4 * i + 3], x, y);
    }
  CHECK_EQ(max_diff(want, r.value().rgb), 0);
  // Fully transparent pixel (0,0) is the light checker colour; opaque keeps its colour.
  CHECK_EQ(static_cast<int>(r.value().rgb[0]), 204);
  CHECK_EQ(static_cast<int>(r.value().rgb[3 * 10]), static_cast<int>(px[4 * 10]));
}

TEST(vision_png_transparent_red_is_checker) {
  // A fully transparent PNG with red = 200 composites to (204, 204, 204) at (0,0).
  PngSpec s;
  s.w = 16;
  s.h = 16;
  s.color = PNG_COLOR_TYPE_RGB_ALPHA;
  Bytes px(s.w * s.h * 4, 0);
  for (size_t i = 0; i < s.w * s.h; ++i) px[4 * i] = 200;
  auto r = decode(span(encode_png(s, px)));
  REQUIRE_OK(r.status());
  const auto& o = r.value().rgb;
  CHECK_EQ(static_cast<int>(o[0]), 204);
  CHECK_EQ(static_cast<int>(o[1]), 204);
  CHECK_EQ(static_cast<int>(o[3 * 8]), 153);  // (x=8, y=0): the dark cell
  CHECK_EQ(static_cast<int>(o[3 * (8 * 16 + 8)]), 204);
}

TEST(vision_png_gray_and_gray_alpha) {
  PngSpec s;
  s.w = 19;
  s.h = 7;
  s.color = PNG_COLOR_TYPE_GRAY;
  const Bytes g = random_bytes(s.w * s.h);
  auto r = decode(span(encode_png(s, g)));
  REQUIRE_OK(r.status());
  Bytes want(s.w * s.h * 3);
  for (size_t i = 0; i < g.size(); ++i) want[3 * i] = want[3 * i + 1] = want[3 * i + 2] = g[i];
  CHECK_EQ(max_diff(want, r.value().rgb), 0);

  s.color = PNG_COLOR_TYPE_GRAY_ALPHA;
  const Bytes ga = random_bytes(s.w * s.h * 2);
  auto r2 = decode(span(encode_png(s, ga)));
  REQUIRE_OK(r2.status());
  for (uint32_t y = 0; y < s.h; ++y)
    for (uint32_t x = 0; x < s.w; ++x) {
      const size_t i = y * s.w + x;
      const uint8_t v = blend(ga[2 * i], ga[2 * i + 1], x, y);
      want[3 * i] = want[3 * i + 1] = want[3 * i + 2] = v;
    }
  CHECK_EQ(max_diff(want, r2.value().rgb), 0);
}

TEST(vision_png_gray_low_depth) {
  PngSpec s;
  s.w = 9;
  s.h = 3;
  s.color = PNG_COLOR_TYPE_GRAY;
  s.depth = 1;
  // rows of 2 bytes (9 bits used): alternating bits
  Bytes rows(2 * s.h, 0xAA);
  auto r = decode(span(encode_png(s, rows)));
  REQUIRE_OK(r.status());
  const auto& o = r.value().rgb;
  CHECK_EQ(static_cast<int>(o[0]), 255);  // first bit 1 -> white
  CHECK_EQ(static_cast<int>(o[3]), 0);
}

TEST(vision_png_palette_trns) {
  PngSpec s;
  s.w = 12;
  s.h = 10;
  s.color = PNG_COLOR_TYPE_PALETTE;
  s.palette = {{255, 0, 0}, {0, 255, 0}, {0, 0, 255}, {10, 20, 30}};
  s.trns = {255, 0, 128};  // entry 3 has no alpha entry -> opaque
  Bytes idx(s.w * s.h);
  for (size_t i = 0; i < idx.size(); ++i) idx[i] = static_cast<uint8_t>(rnd() % 4);
  auto r = decode(span(encode_png(s, idx)));
  REQUIRE_OK(r.status());
  for (uint32_t y = 0; y < s.h; ++y)
    for (uint32_t x = 0; x < s.w; ++x) {
      const size_t i = y * s.w + x;
      const png_color pc = s.palette[idx[i]];
      const uint8_t a = idx[i] < 3 ? s.trns[idx[i]] : 255;
      const uint8_t rgb[3] = {pc.red, pc.green, pc.blue};
      for (int c = 0; c < 3; ++c) CHECK_EQ(static_cast<int>(r.value().rgb[3 * i + c]), static_cast<int>(blend(rgb[c], a, x, y)));
    }
}

TEST(vision_png_gray_trns) {
  PngSpec s;
  s.w = 8;
  s.h = 2;
  s.color = PNG_COLOR_TYPE_GRAY;
  s.gray_trns = true;
  s.gray_trns_value = 50;
  Bytes g(16, 100);
  g[0] = 50;  // transparent
  auto r = decode(span(encode_png(s, g)));
  REQUIRE_OK(r.status());
  CHECK_EQ(static_cast<int>(r.value().rgb[0]), 204);
  CHECK_EQ(static_cast<int>(r.value().rgb[3]), 100);
}

TEST(vision_png_16bit_high_byte) {
  PngSpec s;
  s.w = 5;
  s.h = 4;
  s.depth = 16;
  const Bytes px = random_bytes(s.w * s.h * 6);
  auto r = decode(span(encode_png(s, px)));
  REQUIRE_OK(r.status());
  for (size_t i = 0; i < s.w * s.h * 3; ++i) CHECK_EQ(static_cast<int>(r.value().rgb[i]), static_cast<int>(px[2 * i]));
}

TEST(vision_png_limits_before_allocation) {
  PngSpec s;
  s.w = 300;
  s.h = 200;
  const Bytes png = encode_png(s, Bytes(s.w * s.h * 3, 7));
  ImageLimits lim;
  lim.max_width = 299;
  auto r = decode(span(png), lim);
  CHECK(r.status().code() == StatusCode::kResourceExhausted);
  lim = ImageLimits();
  lim.max_pixels = 300 * 200 - 1;
  CHECK(decode(span(png), lim).status().code() == StatusCode::kResourceExhausted);
  lim = ImageLimits();
  lim.max_encoded_bytes = png.size() - 1;
  CHECK(decode(span(png), lim).status().code() == StatusCode::kResourceExhausted);
  lim.max_encoded_bytes = png.size();
  {
    auto exact = decode(span(png), lim);
    CHECK_OK(exact.status());
  }

  // A header claiming 100000 x 100000 (patched IHDR with a valid CRC): a limit error, before any pixel
  // memory is allocated (30 GB would fail or be noticed).
  Bytes big = png;
  const uint32_t d = 100000;
  for (int i = 0; i < 4; ++i) {
    big[16 + i] = static_cast<uint8_t>(d >> (24 - 8 * i));
    big[20 + i] = static_cast<uint8_t>(d >> (24 - 8 * i));
  }
  uint32_t crc = 0xffffffffu;
  for (int i = 12; i < 29; ++i) {  // chunk type + 13 data bytes
    crc ^= big[i];
    for (int k = 0; k < 8; ++k) crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1u)));
  }
  crc ^= 0xffffffffu;
  for (int i = 0; i < 4; ++i) big[29 + i] = static_cast<uint8_t>(crc >> (24 - 8 * i));
  auto rb = decode(span(big));
  CHECK(rb.status().code() == StatusCode::kResourceExhausted);
}

TEST(vision_jpeg_rgb_close) {
  JpegSpec s;
  s.w = 64;
  s.h = 48;
  const Bytes px = smooth_rgb(s.w, s.h);
  auto r = decode(span(encode_jpeg(s, px)));
  REQUIRE_OK(r.status());
  CHECK_EQ(r.value().width, 64u);
  CHECK_EQ(r.value().height, 48u);
  CHECK_LE(max_diff(px, r.value().rgb), 12);
}

TEST(vision_jpeg_progressive_and_gray) {
  JpegSpec s;
  s.w = 40;
  s.h = 41;
  s.progressive = true;
  const Bytes px = smooth_rgb(s.w, s.h);
  auto r = decode(span(encode_jpeg(s, px)));
  REQUIRE_OK(r.status());
  CHECK_LE(max_diff(px, r.value().rgb), 12);

  JpegSpec g;
  g.w = 17;
  g.h = 9;
  g.components = 1;
  Bytes gp(g.w * g.h, 90);
  auto rg = decode(span(encode_jpeg(g, gp)));
  REQUIRE_OK(rg.status());
  for (size_t i = 0; i < gp.size(); ++i) {
    CHECK_LE(std::abs(rg.value().rgb[3 * i] - 90), 2);
    CHECK_EQ(rg.value().rgb[3 * i], rg.value().rgb[3 * i + 2]);
  }
}

TEST(vision_exif_parse) {
  for (int o = 1; o <= 8; ++o) {
    const Bytes le = exif_orientation(o, true), be = exif_orientation(o, false);
    CHECK_EQ(jpeg_exif_orientation(span(le)), o);
    CHECK_EQ(jpeg_exif_orientation(span(be)), o);
  }
  Bytes bad = exif_orientation(6, true);
  bad[6] = 'X';
  CHECK_EQ(jpeg_exif_orientation(span(bad)), 1);
  Bytes cut = exif_orientation(6, true);
  for (size_t n = 0; n < cut.size(); ++n) {
    const Bytes part(cut.begin(), cut.begin() + n);
    const int o = jpeg_exif_orientation(span(part));
    CHECK(o == 1 || o == 6);
  }
  Bytes v9 = exif_orientation(9, true);
  CHECK_EQ(jpeg_exif_orientation(span(v9)), 1);
}

TEST(vision_orientation_transforms) {
  Image im;
  im.width = 3;
  im.height = 2;
  // pixel value = 10 * y + x in channel 0
  im.rgb.assign(18, 0);
  for (uint32_t y = 0; y < 2; ++y)
    for (uint32_t x = 0; x < 3; ++x) im.rgb[3 * (y * 3 + x)] = static_cast<uint8_t>(10 * y + x);
  auto at = [](const Image& m, uint32_t x, uint32_t y) { return static_cast<int>(m.rgb[3 * (y * m.width + x)]); };
  const Image r6 = apply_orientation(im, 6);  // 90 clockwise: new (0,0) = old bottom-left
  CHECK_EQ(r6.width, 2u);
  CHECK_EQ(r6.height, 3u);
  CHECK_EQ(at(r6, 0, 0), 10);
  CHECK_EQ(at(r6, 1, 0), 0);
  CHECK_EQ(at(r6, 0, 2), 12);
  const Image r8 = apply_orientation(im, 8);  // 90 counter-clockwise: new (0,0) = old top-right
  CHECK_EQ(at(r8, 0, 0), 2);
  CHECK_EQ(at(r8, 1, 0), 12);
  const Image r3 = apply_orientation(im, 3);
  CHECK_EQ(at(r3, 0, 0), 12);
  const Image r2 = apply_orientation(im, 2);
  CHECK_EQ(at(r2, 0, 0), 2);
  const Image r4 = apply_orientation(im, 4);
  CHECK_EQ(at(r4, 0, 0), 10);
  const Image r5 = apply_orientation(im, 5);  // transpose
  CHECK_EQ(at(r5, 1, 0), 10);
  CHECK_EQ(at(r5, 0, 2), 2);
  const Image r7 = apply_orientation(im, 7);  // transverse
  CHECK_EQ(at(r7, 0, 0), 12);
  // Inverse pairs give the identity.
  CHECK(apply_orientation(apply_orientation(im, 6), 8).rgb == im.rgb);
  CHECK(apply_orientation(apply_orientation(im, 5), 5).rgb == im.rgb);
  CHECK(apply_orientation(apply_orientation(im, 7), 7).rgb == im.rgb);
}

TEST(vision_jpeg_exif_rotation) {
  // An 80x40 JPEG with orientation 6 becomes 40 wide and 80 high.
  JpegSpec s;
  s.w = 80;
  s.h = 40;
  s.app1 = exif_orientation(6, false);
  const Bytes jpg = encode_jpeg(s, smooth_rgb(80, 40));
  auto r = decode(span(jpg));
  REQUIRE_OK(r.status());
  CHECK_EQ(r.value().width, 40u);
  CHECK_EQ(r.value().height, 80u);
  ImageLimits lim;
  lim.apply_exif_orientation = false;
  auto r2 = decode(span(jpg), lim);
  REQUIRE_OK(r2.status());
  CHECK_EQ(r2.value().width, 80u);
  CHECK(apply_orientation(r2.value(), 6).rgb == r.value().rgb);
}

TEST(vision_jpeg_limits) {
  JpegSpec s;
  s.w = 120;
  s.h = 90;
  const Bytes jpg = encode_jpeg(s, smooth_rgb(120, 90));
  ImageLimits lim;
  lim.max_height = 89;
  CHECK(decode(span(jpg), lim).status().code() == StatusCode::kResourceExhausted);
  lim = ImageLimits();
  lim.max_pixels = 120 * 90 - 1;
  CHECK(decode(span(jpg), lim).status().code() == StatusCode::kResourceExhausted);
}

// Every truncation and many random byte corruptions: decode returns an error or a valid image of a size
// within the limits; it never crashes (run under ASan / UBSan in the sanitizer builds).
TEST(vision_corrupt_inputs_fail_cleanly) {
  PngSpec ps;
  ps.w = 24;
  ps.h = 18;
  ps.color = PNG_COLOR_TYPE_RGB_ALPHA;
  const Bytes png = encode_png(ps, random_bytes(24 * 18 * 4));
  JpegSpec js;
  js.w = 48;
  js.h = 32;
  const Bytes jpg = encode_jpeg(js, smooth_rgb(48, 32));
  JpegSpec jp = js;
  jp.progressive = true;
  jp.app1 = exif_orientation(6, true);
  const Bytes jpgp = encode_jpeg(jp, smooth_rgb(48, 32));
  int ok = 0, failed = 0;
  ImageLimits lim;
  lim.max_width = lim.max_height = 64;
  lim.max_pixels = 64 * 64;
  for (const Bytes* src : {&png, &jpg, &jpgp}) {
    for (size_t n = 0; n < src->size(); n += (n < 64 ? 1 : 7)) {
      const Bytes part(src->begin(), src->begin() + n);
      auto r = decode(span(part), lim);
      if (r.is_ok()) {
        CHECK(r.value().valid());
        ++ok;
      } else {
        ++failed;
      }
    }
    for (int t = 0; t < 400; ++t) {
      Bytes b = *src;
      const int flips = 1 + static_cast<int>(rnd() % 4);
      for (int f = 0; f < flips; ++f) b[rnd() % b.size()] ^= static_cast<uint8_t>(1u << (rnd() % 8));
      auto r = decode(span(b), lim);
      if (r.is_ok()) {
        CHECK(r.value().valid());
        CHECK_LE(r.value().width, 64u);
        CHECK_LE(r.value().height, 64u);
        ++ok;
      } else {
        CHECK(r.status().code() == StatusCode::kInvalidArgument || r.status().code() == StatusCode::kResourceExhausted);
        ++failed;
      }
    }
  }
  CHECK_GT(failed, 0);
  CHECK_GT(ok, 0);
}

TEST(vision_composite_formula) {
  const uint32_t w = 20, h = 17;
  const Bytes rgba = random_bytes(w * h * 4);
  std::vector<uint8_t> out(w * h * 3);
  composite_rgba_checkerboard(rgba.data(), w, h, out.data());
  for (uint32_t y = 0; y < h; ++y)
    for (uint32_t x = 0; x < w; ++x)
      for (int c = 0; c < 3; ++c) {
        const size_t i = y * w + x;
        CHECK_EQ(static_cast<int>(out[3 * i + c]), static_cast<int>(blend(rgba[4 * i + c], rgba[4 * i + 3], x, y)));
      }
}
