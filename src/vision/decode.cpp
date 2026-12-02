// PNG and JPEG decoding on the system libpng and libjpeg-turbo (image.h).
//
// Both libraries report errors by longjmp. The decoding functions that call them keep every piece
// of state in a plain struct owned by the caller (no C++ object with a destructor lives in a frame
// that a longjmp crosses), and pixel memory is malloc'd and freed by the caller.
#include "vision/image.h"

#include <csetjmp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#if defined(TWOSTROKE_HAVE_PNG)
#include <png.h>
#endif
#if defined(TWOSTROKE_HAVE_JPEG)
#include <jpeglib.h>
#include <jerror.h>
#endif

namespace ts {
namespace vision {

ImageFormat sniff_format(Span<const uint8_t> bytes) {
  if (bytes.size() >= 8 && std::memcmp(bytes.data(), "\x89PNG\r\n\x1a\n", 8) == 0) return ImageFormat::kPng;
  if (bytes.size() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF) return ImageFormat::kJpeg;
  return ImageFormat::kUnknown;
}

void composite_rgba_checkerboard(const uint8_t* rgba, uint32_t width, uint32_t height, uint8_t* rgb_out) {
  for (uint32_t y = 0; y < height; ++y) {
    for (uint32_t x = 0; x < width; ++x) {
      const size_t i = static_cast<size_t>(y) * width + x;
      const uint32_t bg = (((y >> 3) + (x >> 3)) & 1u) == 0 ? 204u : 153u;
      const uint32_t a = rgba[4 * i + 3];
      for (int c = 0; c < 3; ++c)
        rgb_out[3 * i + c] = static_cast<uint8_t>((rgba[4 * i + c] * a + bg * (255u - a) + 127u) / 255u);
    }
  }
}

Image apply_orientation(const Image& in, int o) {
  if (o < 2 || o > 8 || !in.valid()) return in;
  const uint32_t W = in.width, H = in.height;
  const bool swap = o >= 5;
  Image out;
  out.width = swap ? H : W;
  out.height = swap ? W : H;
  out.rgb.resize(in.rgb.size());
  for (uint32_t yo = 0; yo < out.height; ++yo) {
    for (uint32_t xo = 0; xo < out.width; ++xo) {
      uint32_t xi = 0, yi = 0;
      switch (o) {
        case 2: xi = W - 1 - xo; yi = yo; break;
        case 3: xi = W - 1 - xo; yi = H - 1 - yo; break;
        case 4: xi = xo; yi = H - 1 - yo; break;
        case 5: xi = yo; yi = xo; break;
        case 6: xi = yo; yi = H - 1 - xo; break;
        case 7: xi = W - 1 - yo; yi = H - 1 - xo; break;
        default: xi = W - 1 - yo; yi = xo; break;  // 8
      }
      std::memcpy(&out.rgb[3 * (static_cast<size_t>(yo) * out.width + xo)], &in.rgb[3 * (static_cast<size_t>(yi) * W + xi)], 3);
    }
  }
  return out;
}

int jpeg_exif_orientation(Span<const uint8_t> p) {
  // "Exif\0\0", then a TIFF header: byte order, 42, offset of IFD0; IFD0 = count, 12-byte entries.
  if (p.size() < 14 || std::memcmp(p.data(), "Exif\0\0", 6) != 0) return 1;
  const uint8_t* t = p.data() + 6;
  const size_t n = p.size() - 6;
  bool le;
  if (t[0] == 'I' && t[1] == 'I') le = true;
  else if (t[0] == 'M' && t[1] == 'M') le = false;
  else return 1;
  auto u16 = [&](size_t at) -> uint32_t { return le ? (t[at] | (t[at + 1] << 8)) : ((t[at] << 8) | t[at + 1]); };
  auto u32 = [&](size_t at) -> uint32_t {
    return le ? (t[at] | (t[at + 1] << 8) | (t[at + 2] << 16) | (static_cast<uint32_t>(t[at + 3]) << 24))
              : ((static_cast<uint32_t>(t[at]) << 24) | (t[at + 1] << 16) | (t[at + 2] << 8) | t[at + 3]);
  };
  if (u16(2) != 42) return 1;
  const uint32_t ifd = u32(4);
  if (ifd < 8 || ifd > n || n - ifd < 2) return 1;
  const uint32_t count = u16(ifd);
  for (uint32_t e = 0; e < count; ++e) {
    const size_t at = ifd + 2 + static_cast<size_t>(e) * 12;
    if (at + 12 > n) return 1;
    if (u16(at) != 0x0112) continue;
    if (u16(at + 2) != 3 || u32(at + 4) != 1) return 1;  // SHORT, count 1
    const uint32_t v = u16(at + 8);
    return v >= 1 && v <= 8 ? static_cast<int>(v) : 1;
  }
  return 1;
}

namespace {

Status check_dims(uint64_t w, uint64_t h, const ImageLimits& lim) {
  if (w == 0 || h == 0) return invalid_argument("image has zero size (%llux%llu)", (unsigned long long)w, (unsigned long long)h);
  if (w > lim.max_width || h > lim.max_height || w * h > lim.max_pixels)
    return resource_exhausted("image %llux%llu is above the limits (%ux%u, %llu pixels)", (unsigned long long)w,
                              (unsigned long long)h, lim.max_width, lim.max_height, (unsigned long long)lim.max_pixels);
  return Status::ok();
}

// ---------------------------------------------------------------------------------------------------
#if defined(TWOSTROKE_HAVE_PNG)
struct PngCtx {
  const uint8_t* src = nullptr;
  size_t size = 0;
  size_t pos = 0;
  const ImageLimits* lim = nullptr;
  png_structp png = nullptr;
  png_infop info = nullptr;
  uint8_t* pixels = nullptr;       // malloc'd, width * height * channels
  png_bytep* rows = nullptr;       // malloc'd
  uint32_t width = 0, height = 0;
  int channels = 0;
  int failure = 0;                 // 1 invalid, 2 limits
  char msg[256] = {0};
};

void png_read_cb(png_structp png, png_bytep out, size_t len) {
  PngCtx* c = static_cast<PngCtx*>(png_get_io_ptr(png));
  if (len > c->size - c->pos) png_error(png, "truncated PNG data");
  std::memcpy(out, c->src + c->pos, len);
  c->pos += len;
}

[[noreturn]] void png_error_cb(png_structp png, png_const_charp msg) {
  PngCtx* c = static_cast<PngCtx*>(png_get_error_ptr(png));
  if (c->failure == 0) c->failure = 1;
  std::snprintf(c->msg, sizeof(c->msg), "%s", msg ? msg : "PNG error");
  std::longjmp(png_jmpbuf(png), 1);
}

void png_warning_cb(png_structp, png_const_charp) {}  // ancillary-chunk problems: the chunk is dropped

// Returns 0 on success; on failure c->failure / c->msg say why. Plain C-style: no destructors here.
int png_decode_into(PngCtx* c) {
  c->png = png_create_read_struct(PNG_LIBPNG_VER_STRING, c, png_error_cb, png_warning_cb);
  if (!c->png) {
    std::snprintf(c->msg, sizeof(c->msg), "png_create_read_struct failed");
    c->failure = 1;
    return 1;
  }
  c->info = png_create_info_struct(c->png);
  if (!c->info) {
    std::snprintf(c->msg, sizeof(c->msg), "png_create_info_struct failed");
    c->failure = 1;
    return 1;
  }
  if (setjmp(png_jmpbuf(c->png))) return 1;
  png_set_read_fn(c->png, c, png_read_cb);
  // Our own check_dims below reports the size limits (as kResourceExhausted); libpng's limit is only the
  // format's own maximum. No pixel memory exists before check_dims.
  png_set_user_limits(c->png, 0x7fffffffu, 0x7fffffffu);
  png_set_chunk_cache_max(c->png, 1000);
  png_set_chunk_malloc_max(c->png, 8u << 20);
  png_read_info(c->png, c->info);
  png_uint_32 w = 0, h = 0;
  int depth = 0, color = 0, interlace = 0;
  png_get_IHDR(c->png, c->info, &w, &h, &depth, &color, &interlace, nullptr, nullptr);
  {
    const Status st = check_dims(w, h, *c->lim);
    if (!st.is_ok()) {
      c->failure = st.code() == StatusCode::kResourceExhausted ? 2 : 1;
      std::snprintf(c->msg, sizeof(c->msg), "%s", st.message().c_str());
      return 1;
    }
  }
  if (depth == 16) png_set_strip_16(c->png);
  if (color == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(c->png);
  if (color == PNG_COLOR_TYPE_GRAY && depth < 8) png_set_expand_gray_1_2_4_to_8(c->png);
  if (png_get_valid(c->png, c->info, PNG_INFO_tRNS)) png_set_tRNS_to_alpha(c->png);
  if (color == PNG_COLOR_TYPE_GRAY || color == PNG_COLOR_TYPE_GRAY_ALPHA) png_set_gray_to_rgb(c->png);
  png_set_interlace_handling(c->png);
  png_read_update_info(c->png, c->info);
  const int ch = png_get_channels(c->png, c->info);
  if ((ch != 3 && ch != 4) || png_get_bit_depth(c->png, c->info) != 8 ||
      png_get_rowbytes(c->png, c->info) != static_cast<size_t>(w) * ch) {
    std::snprintf(c->msg, sizeof(c->msg), "unsupported PNG layout after conversion (%d channels)", ch);
    c->failure = 1;
    return 1;
  }
  c->width = w;
  c->height = h;
  c->channels = ch;
  c->pixels = static_cast<uint8_t*>(std::malloc(static_cast<size_t>(w) * h * ch));
  c->rows = static_cast<png_bytep*>(std::malloc(sizeof(png_bytep) * h));
  if (!c->pixels || !c->rows) {
    std::snprintf(c->msg, sizeof(c->msg), "out of memory for %ux%u PNG", w, h);
    c->failure = 2;
    return 1;
  }
  for (png_uint_32 y = 0; y < h; ++y) c->rows[y] = c->pixels + static_cast<size_t>(y) * w * ch;
  png_read_image(c->png, c->rows);
  png_read_end(c->png, nullptr);
  return 0;
}

Result<Image> decode_png(Span<const uint8_t> bytes, const ImageLimits& lim) {
  PngCtx c;
  c.src = bytes.data();
  c.size = bytes.size();
  c.lim = &lim;
  const int rc = png_decode_into(&c);
  if (c.png) png_destroy_read_struct(&c.png, c.info ? &c.info : nullptr, nullptr);
  std::free(c.rows);
  if (rc != 0) {
    std::free(c.pixels);
    if (c.failure == 2) return resource_exhausted("PNG: %s", c.msg);
    return invalid_argument("PNG: %s", c.msg);
  }
  Image img;
  img.width = c.width;
  img.height = c.height;
  img.rgb.resize(img.pixel_count() * 3);
  if (c.channels == 4) composite_rgba_checkerboard(c.pixels, c.width, c.height, img.rgb.data());
  else std::memcpy(img.rgb.data(), c.pixels, img.rgb.size());
  std::free(c.pixels);
  return img;
}
#endif  // TWOSTROKE_HAVE_PNG

// ---------------------------------------------------------------------------------------------------
#if defined(TWOSTROKE_HAVE_JPEG)
constexpr int kMaxJpegScans = 256;            // progressive scans (CPU cost bound)
constexpr long kJpegMaxMemory = 512L << 20;   // libjpeg working memory

struct JpegErr {
  jpeg_error_mgr pub;
  jmp_buf jb;
  int failure = 0;  // 1 invalid, 2 limits
  char msg[JMSG_LENGTH_MAX + 64] = {0};
};

[[noreturn]] void jpeg_error_exit_cb(j_common_ptr cinfo) {
  JpegErr* e = reinterpret_cast<JpegErr*>(cinfo->err);
  if (e->failure == 0) {
    e->failure = 1;
    char buf[JMSG_LENGTH_MAX];
    cinfo->err->format_message(cinfo, buf);
    std::snprintf(e->msg, sizeof(e->msg), "%s", buf);
  }
  std::longjmp(e->jb, 1);
}

// Warnings (level -1) are corrupt-data reports (premature end, bad Huffman code, ...): errors here,
// except bytes between markers, which many encoders leave.
void jpeg_emit_message_cb(j_common_ptr cinfo, int level) {
  if (level >= 0) return;
  if (cinfo->err->msg_code == JWRN_EXTRANEOUS_DATA) return;
  jpeg_error_exit_cb(cinfo);
}

struct JpegProgress {
  jpeg_progress_mgr pub;
  JpegErr* err;
};

void jpeg_progress_cb(j_common_ptr cinfo) {
  j_decompress_ptr d = reinterpret_cast<j_decompress_ptr>(cinfo);
  if (d->input_scan_number > kMaxJpegScans) {
    JpegErr* e = reinterpret_cast<JpegErr*>(cinfo->err);
    e->failure = 2;
    std::snprintf(e->msg, sizeof(e->msg), "more than %d scans", kMaxJpegScans);
    std::longjmp(e->jb, 1);
  }
}

struct JpegCtx {
  jpeg_decompress_struct cinfo;
  JpegErr err;
  JpegProgress progress;
  bool created = false;
  const ImageLimits* lim = nullptr;
  uint8_t* pixels = nullptr;  // malloc'd, width * height * components
  uint32_t width = 0, height = 0;
  int components = 0;
  bool cmyk = false;
  bool adobe = false;
  int orientation = 1;
};

int jpeg_decode_into(JpegCtx* c, const uint8_t* src, size_t size) {
  c->cinfo.err = jpeg_std_error(&c->err.pub);
  c->err.pub.error_exit = jpeg_error_exit_cb;
  c->err.pub.emit_message = jpeg_emit_message_cb;
  if (setjmp(c->err.jb)) return 1;
  jpeg_create_decompress(&c->cinfo);
  c->created = true;
  c->cinfo.mem->max_memory_to_use = kJpegMaxMemory;
  c->progress.pub.progress_monitor = jpeg_progress_cb;
  c->progress.err = &c->err;
  c->cinfo.progress = &c->progress.pub;
  jpeg_mem_src(&c->cinfo, src, static_cast<unsigned long>(size));
  jpeg_save_markers(&c->cinfo, JPEG_APP0 + 1, 0xFFFF);
  jpeg_read_header(&c->cinfo, TRUE);
  {
    const Status st = check_dims(c->cinfo.image_width, c->cinfo.image_height, *c->lim);
    if (!st.is_ok()) {
      c->err.failure = st.code() == StatusCode::kResourceExhausted ? 2 : 1;
      std::snprintf(c->err.msg, sizeof(c->err.msg), "%s", st.message().c_str());
      return 1;
    }
  }
  for (jpeg_saved_marker_ptr m = c->cinfo.marker_list; m; m = m->next) {
    if (m->marker == JPEG_APP0 + 1) {
      const int o = jpeg_exif_orientation(Span<const uint8_t>(m->data, m->data_length));
      if (o != 1) {
        c->orientation = o;
        break;
      }
    }
  }
  const J_COLOR_SPACE cs = c->cinfo.jpeg_color_space;
  if (cs == JCS_CMYK || cs == JCS_YCCK) {
    c->cinfo.out_color_space = JCS_CMYK;
    c->cmyk = true;
    c->adobe = c->cinfo.saw_Adobe_marker;
  } else if (cs == JCS_GRAYSCALE || cs == JCS_YCbCr || cs == JCS_RGB) {
    c->cinfo.out_color_space = JCS_RGB;
  } else {
    c->err.failure = 1;
    std::snprintf(c->err.msg, sizeof(c->err.msg), "unsupported JPEG colour space %d", static_cast<int>(cs));
    return 1;
  }
  jpeg_start_decompress(&c->cinfo);
  const uint32_t w = c->cinfo.output_width, h = c->cinfo.output_height;
  const int comp = c->cinfo.output_components;
  if (w != c->cinfo.image_width || h != c->cinfo.image_height || comp != (c->cmyk ? 4 : 3)) {
    c->err.failure = 1;
    std::snprintf(c->err.msg, sizeof(c->err.msg), "unexpected JPEG output %ux%ux%d", w, h, comp);
    return 1;
  }
  c->width = w;
  c->height = h;
  c->components = comp;
  c->pixels = static_cast<uint8_t*>(std::malloc(static_cast<size_t>(w) * h * comp));
  if (!c->pixels) {
    c->err.failure = 2;
    std::snprintf(c->err.msg, sizeof(c->err.msg), "out of memory for %ux%u JPEG", w, h);
    return 1;
  }
  while (c->cinfo.output_scanline < h) {
    JSAMPROW row = c->pixels + static_cast<size_t>(c->cinfo.output_scanline) * w * comp;
    if (jpeg_read_scanlines(&c->cinfo, &row, 1) != 1) {
      c->err.failure = 1;
      std::snprintf(c->err.msg, sizeof(c->err.msg), "JPEG decoder made no progress");
      return 1;
    }
  }
  jpeg_finish_decompress(&c->cinfo);
  return 0;
}

Result<Image> decode_jpeg(Span<const uint8_t> bytes, const ImageLimits& lim) {
  JpegCtx* c = new JpegCtx();  // jmp_buf and libjpeg state: keep them off the C++ stack frames
  c->lim = &lim;
  const int rc = jpeg_decode_into(c, bytes.data(), bytes.size());
  if (c->created) jpeg_destroy_decompress(&c->cinfo);
  if (rc != 0) {
    std::free(c->pixels);
    const int failure = c->err.failure;
    const std::string msg = c->err.msg;
    delete c;
    if (failure == 2) return resource_exhausted("JPEG: %s", msg.c_str());
    return invalid_argument("JPEG: %s", msg.c_str());
  }
  Image img;
  img.width = c->width;
  img.height = c->height;
  img.rgb.resize(img.pixel_count() * 3);
  const size_t np = img.pixel_count();
  if (c->cmyk) {
    // Adobe CMYK JPEGs store inverted values (255 = no ink); r = c * k / 255 then. Plain CMYK: invert.
    for (size_t i = 0; i < np; ++i) {
      uint32_t v[4];
      for (int k = 0; k < 4; ++k) v[k] = c->adobe ? c->pixels[4 * i + k] : 255u - c->pixels[4 * i + k];
      for (int k = 0; k < 3; ++k) img.rgb[3 * i + k] = static_cast<uint8_t>((v[k] * v[3] + 127u) / 255u);
    }
  } else {
    std::memcpy(img.rgb.data(), c->pixels, np * 3);
  }
  std::free(c->pixels);
  const int orientation = c->orientation;
  delete c;
  if (lim.apply_exif_orientation && orientation != 1) img = apply_orientation(img, orientation);
  return img;
}
#endif  // TWOSTROKE_HAVE_JPEG

}  // namespace

Result<Image> decode(Span<const uint8_t> bytes, const ImageLimits& limits) {
  if (bytes.size() > limits.max_encoded_bytes)
    return resource_exhausted("encoded image is %zu bytes, above the limit of %zu", bytes.size(), limits.max_encoded_bytes);
  switch (sniff_format(bytes)) {
    case ImageFormat::kPng:
#if defined(TWOSTROKE_HAVE_PNG)
      return decode_png(bytes, limits);
#else
      return unimplemented("PNG decoding is not built (libpng not found)");
#endif
    case ImageFormat::kJpeg:
#if defined(TWOSTROKE_HAVE_JPEG)
      return decode_jpeg(bytes, limits);
#else
      return unimplemented("JPEG decoding is not built (libjpeg not found)");
#endif
    default:
      return invalid_argument("unknown image format (only PNG and JPEG are supported)");
  }
}

}  // namespace vision
}  // namespace ts
