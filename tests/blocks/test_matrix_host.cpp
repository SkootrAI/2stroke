// The matrix contract (blocks/matrix.h): what is accepted, what is refused, and with what words.
#include "blocks/decode_split.h"
#include "blocks/matrix.h"
#include "core/test.h"

using namespace ts;
using namespace ts::blocks;

namespace {

alignas(256) unsigned char g_mem[512];

MatrixDesc bf16(int n, int k) {
  MatrixDesc m;
  m.n = n;
  m.k = k;
  m.data = g_mem;
  return m;
}

MatrixDesc nvfp4(int n, int k) {
  MatrixDesc m = bf16(n, k);
  m.format = MatrixFormat::kNVFP4;
  m.scales = g_mem + 256;
  m.num_segments = 1;
  m.segments[0] = ScaleSegment{0, n, 1, 0.5f};
  return m;
}

bool says(const Status& s, const char* word) { return !s.is_ok() && s.to_string().find(word) != std::string::npos; }

}  // namespace

// Which decode launches get another cut than the kernel's own: BF16 on one architecture, by the width of the weights alone.
TEST(decode_split_rule) {
  namespace kd = kernels::dense;
  kd::GemvArgs a;
  a.w.type = kd::WeightType::kBF16;
  a.x_type = kd::DType::kBF16;
  const auto cut = [&](const char* arch, int k) {
    a.w.k = k;
    const kd::GemvConfig c = blocks::decode_split(arch, a);
    return c.lanes_per_row * 100 + c.ksplit;
  };
  for (int k : {2048, 4096, 6144, 8192, 12288}) CHECK_EQ(cut("gfx1151", k), 3208);
  for (int k : {1024, 3072}) CHECK_EQ(cut("gfx1151", k), 1608);
  for (int k : {64, 512, 1536, 5120, 17408}) CHECK_EQ(cut("gfx1151", k), 0);  // not measured, or not whole turns
  for (const char* arch : {"gfx1201", "gfx1150", "gfx1100", "host", ""})
    for (int k : {1024, 2048, 3072, 4096, 12288}) CHECK_EQ(cut(arch, k), 0);
  for (int n : {1, 4096, 151669})
    for (int b : {1, 2, 4, 16}) {
      a.w.n = n;
      a.batch = b;
      CHECK_EQ(cut("gfx1151", 4096), 3208);
    }
  a.x_type = kd::DType::kF32;
  CHECK_EQ(cut("gfx1151", 4096), 0);
  a.x_type = kd::DType::kBF16;
  a.w.type = kd::WeightType::kQ8;
  CHECK_EQ(cut("gfx1151", 4096), 0);
}

TEST(matrix_bf16) {
  MatrixDesc m = bf16(151669, 4096);
  CHECK_OK(check_matrix(m, "head"));
  CHECK_EQ(m.bytes(), size_t{151669} * 4096 * 2);
  m.ld = 4096;
  CHECK_OK(check_matrix(m, "head"));
  m.ld = 4160;
  CHECK(says(check_matrix(m, "head"), "no gaps"));
  CHECK(says(check_matrix(bf16(0, 64), "a"), "shape"));
  CHECK(says(check_matrix(bf16(64, -64), "a"), "shape"));
  CHECK(says(check_matrix(bf16(64, 72), "model.layers.3.q"), "model.layers.3.q"));
  m = bf16(64, 64);
  m.data = nullptr;
  CHECK(says(check_matrix(m, "a"), "no data"));
  m.data = g_mem + 16;
  CHECK(says(check_matrix(m, "a"), "aligned"));
  m = bf16(64, 64);
  m.scales = g_mem;
  CHECK(says(check_matrix(m, "a"), "no scales"));
  m = bf16(64, 64);
  m.num_segments = 1;
  CHECK(says(check_matrix(m, "a"), "no scales"));
}

TEST(matrix_nvfp4) {
  MatrixDesc m = nvfp4(1024, 4096);
  CHECK_OK(check_matrix_shape(m, "a"));
  CHECK_EQ(m.bytes(), size_t{1024} * 4096 / 2 + size_t{1024} * 4096 / 16);
  CHECK_OK(check_matrix(m, "a"));
  CHECK(!check_matrix_shape(nvfp4(1032, 4096), "a").is_ok());
  CHECK(!check_matrix_shape(nvfp4(1024, 4128), "a").is_ok());
  m.scales = nullptr;
  CHECK(says(check_matrix_shape(m, "a"), "block scales"));
}

TEST(matrix_scale_segments) {
  // Stacked q, k, v: one scale per source matrix.
  MatrixDesc m = nvfp4(6144, 4096);
  m.num_segments = 3;
  m.segments[0] = ScaleSegment{0, 4096, 1, 0.5f};
  m.segments[1] = ScaleSegment{4096, 5120, 1, 0.25f};
  m.segments[2] = ScaleSegment{5120, 6144, 1, 0.75f};
  CHECK_OK(check_matrix_shape(m, "qkv"));
  m.segments[1].row_end = 5104;  // a hole
  CHECK(!check_matrix_shape(m, "qkv").is_ok());
  m.segments[1].row_end = 5136;  // an overlap
  CHECK(!check_matrix_shape(m, "qkv").is_ok());
  m.segments[1].row_end = 5121;
  CHECK(says(check_matrix_shape(m, "qkv"), "multiples of 16"));
  m.segments[1].row_end = 5120;
  m.segments[2].row_end = 6128;
  CHECK(!check_matrix_shape(m, "qkv").is_ok());
  m.segments[2].row_end = 6160;
  CHECK(!check_matrix_shape(m, "qkv").is_ok());
  m.segments[2].row_end = 6144;
  for (float bad : {0.0f, -1.0f, INFINITY, NAN}) {
    m.segments[2].scale = bad;
    CHECK(says(check_matrix_shape(m, "qkv"), "scale"));
  }
  m.segments[2].scale = 1.0f;
  m.num_segments = 0;
  CHECK(!check_matrix_shape(m, "qkv").is_ok());
  m.num_segments = kMaxScaleSegments + 1;
  CHECK(!check_matrix_shape(m, "qkv").is_ok());
  // Interleaved gate and up rows.
  m = nvfp4(24576, 4096);
  m.num_segments = 2;
  m.segments[0] = ScaleSegment{0, 24576, 2, 0.5f};
  m.segments[1] = ScaleSegment{1, 24576, 2, 0.25f};
  CHECK_OK(check_matrix_shape(m, "gate_up"));
  CHECK(says(check_matrix(m, "gate_up"), "interleaved"));
  m.segments[1].row_begin = 0;
  CHECK(!check_matrix_shape(m, "gate_up").is_ok());
  m.segments[1] = ScaleSegment{1, 24576, 3, 0.25f};
  CHECK(!check_matrix_shape(m, "gate_up").is_ok());
  m.segments[0].row_step = 1;
  m.segments[0].row_end = 24576;
  m.segments[1] = ScaleSegment{1, 24576, 2, 0.25f};
  CHECK(!check_matrix_shape(m, "gate_up").is_ok());
}

TEST(matrix_fp8_and_unknown_are_refused) {
  MatrixDesc m = bf16(1024, 4096);
  m.format = MatrixFormat::kFP8;
  CHECK(!check_matrix(m, "a").is_ok());  // needs scales or scale segments
  alignas(256) static const float kScale = 1.0f;
  m.scales = &kScale;
  CHECK_OK(check_matrix(m, "a"));
  m.scales = nullptr;
  m.format = static_cast<MatrixFormat>(9);
  CHECK(says(check_matrix(m, "a"), "unknown number format"));
}
