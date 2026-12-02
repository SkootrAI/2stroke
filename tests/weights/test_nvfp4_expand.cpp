// The reader's values of NVFP4 matrices against an expansion made by another program (nvfp4_expand.py), bit for bit, in both layouts.
// TWOSTROKE_NVFP4_DIR (a model folder) and TWOSTROKE_NVFP4_ROWS (the output of `nvfp4_expand.py rows FOLDER`): the same on a real one.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "blocks/nvfp4_format.h"
#include "core/sha256.h"
#include "core/test.h"
#include "weights/hf_detect.h"
#include "weights/hf_folder.h"

using namespace ts;
using namespace ts::weights;

namespace {

void decode(const MatrixFormat& f, int64_t row, float* out) {
  const size_t k = static_cast<size_t>(f.in), r = static_cast<size_t>(row);
  blocks::nvfp4::decode_row(f.values->data + r * k / 2, f.scales->data + r * k / 16, static_cast<int>(k), f.nvfp4_scale(), out);
}

}  // namespace

TEST(nvfp4_expansion_of_both_layouts) {
  SafetensorsFile file;
  REQUIRE_OK(file.open(std::string(TWOSTROKE_NVFP4_FIXTURES) + "/expanded.safetensors"));
  std::vector<StTensor> v;
  for (const auto& t : file.tensors()) v.push_back(t);
  auto list = TensorList::make(std::move(v));
  REQUIRE_OK(list);
  int ct = 0, modelopt = 0;
  for (int m = 0; m < 10; ++m) {
    const std::string base = "m" + std::to_string(m);
    auto f = describe_matrix(*list, base, nullptr);
    REQUIRE_OK(f);
    CHECK(f->kind == NumberFormat::kNVFP4);
    (f->layout == Nvfp4Layout::kCompressedTensors ? ct : modelopt) += 1;
    const StTensor* want = list->find(base + ".expanded");
    REQUIRE(want != nullptr);
    std::vector<float> row(static_cast<size_t>(f->in));
    for (int64_t r = 0; r < f->out; ++r) {
      decode(*f, r, row.data());
      CHECK(std::memcmp(row.data(), want->data + static_cast<size_t>(r * f->in) * 4, row.size() * 4) == 0);
    }
    // through the kernels' layout too
    std::vector<uint8_t> codes(static_cast<size_t>(f->out * f->in / 2)), scales(static_cast<size_t>(f->out * f->in / 16)), c2(codes.size()), s2(scales.size());
    const int k = static_cast<int>(f->in), n = static_cast<int>(f->out);
    blocks::nvfp4::pack_codes(f->values->data, k, 0, n, codes.data());
    blocks::nvfp4::pack_scales(f->scales->data, k, 0, n, scales.data());
    blocks::nvfp4::unpack_codes(codes.data(), k, 0, n, c2.data());
    blocks::nvfp4::unpack_scales(scales.data(), k, 0, n, s2.data());
    for (int r = 0; r < n; ++r) {
      blocks::nvfp4::decode_row(&c2[static_cast<size_t>(r) * k / 2], &s2[static_cast<size_t>(r) * k / 16], k, f->nvfp4_scale(), row.data());
      CHECK(std::memcmp(row.data(), want->data + static_cast<size_t>(r) * static_cast<size_t>(k) * 4, row.size() * 4) == 0);
    }
  }
  CHECK_EQ(modelopt, 4);
  CHECK_EQ(ct, 6);
}

TEST(nvfp4_expansion_of_a_real_folder) {
  const char *dir = std::getenv("TWOSTROKE_NVFP4_DIR"), *rows = std::getenv("TWOSTROKE_NVFP4_ROWS");
  if (!dir || !rows) SKIP("TWOSTROKE_NVFP4_DIR and TWOSTROKE_NVFP4_ROWS are not set");
  HfFolder folder;
  REQUIRE(folder.open(dir).is_ok());
  DetectOptions o;
  o.allow_untested = true;
  auto m = detect_hf_model(folder, o);
  REQUIRE_OK(m);
  std::map<std::string, std::string> want;
  std::ifstream in(rows);
  for (std::string a, b; in >> a >> b;) want[a] = b;
  size_t done = 0;
  for (const PlanMatrix& p : m->plan.matrices) {
    if (p.format.kind != NumberFormat::kNVFP4) continue;
    std::string base = p.format.values->name;
    base = base.substr(0, base.rfind('.'));
    REQUIRE(want.count(base) == 1);
    Sha256 h;
    std::vector<float> row(static_cast<size_t>(p.format.in));
    for (int64_t i = 0; i < 4; ++i) {
      decode(p.format, i * (p.format.out - 1) / 3, row.data());
      h.update(row.data(), row.size() * 4);
    }
    const Sha256::Digest d = h.finish();
    std::string hex;
    for (uint8_t x : d) {
      char b[3];
      std::snprintf(b, sizeof b, "%02x", x);
      hex += b;
    }
    CHECK_EQ(hex, want[base]);
    ++done;
  }
  CHECK_EQ(done, want.size());
  std::printf("%zu matrices, %s layout\n", done, nvfp4_layout_name(m->quant.layout));
}
