// Device loader test on a small synthetic .2sw file (a few MB; the whole model is uploaded only by
// tools/convert/2stroke-load). Runs on every visible device.
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "backend/backend.h"
#include "core/test.h"
#include "kernels/dense/dense_format.h"
#include "weights/file.h"
#include "weights/inkling.h"
#include "weights/loader.h"

using namespace ts;
using namespace ts::weights;

TEST(weights_upload_synthetic) {
  auto be = backend::create_default_backend();
  if (!be.is_ok() || be.value()->device_count() == 0) SKIP("no device");

  // 9 tensors of odd sizes (text) + 1 vision tensor; ~5.3 MB, so several 1 MiB pieces.
  std::vector<TensorInfo> specs;
  std::vector<std::vector<uint8_t>> bytes;
  kernels::dense::Rng rng(99);
  for (int i = 0; i < 10; ++i) {
    TensorInfo t;
    t.name = "t" + std::to_string(i);
    t.dtype = DType::kU8;
    t.group = i == 9 ? Group::kVision : Group::kText;
    t.shape = {static_cast<int64_t>(300000 + 77777 * i)};
    std::vector<uint8_t> b(static_cast<size_t>(t.shape[0]));
    for (auto& x : b) x = static_cast<uint8_t>(rng.next_u64());
    specs.push_back(t);
    bytes.push_back(std::move(b));
  }
  const char* d = std::getenv("TMPDIR");
  const std::string path = std::string(d && *d ? d : "/tmp") + "/2stroke_weights_gpu_" + std::to_string(::getpid()) + ".2sw";
  {
    FileWriter w;
    REQUIRE_OK(w.begin(path, FileOptions(), specs));
    for (size_t i = 0; i < specs.size(); ++i) REQUIRE_OK(w.write(i, bytes[i].data(), bytes[i].size()));
    REQUIRE_OK(w.finish());
  }
  WeightFile f;
  REQUIRE_OK(f.open(path));
  ::unlink(path.c_str());

  for (int dev = 0; dev < be.value()->device_count(); ++dev) {
    auto device = be.value()->open_device(dev);
    REQUIRE_OK(device);
    for (bool vision : {false, true}) {
      UploadOptions uo;
      uo.include_vision = vision;
      uo.piece_bytes = 1u << 20;
      UploadStats st;
      auto buf = upload_data(*device.value(), f, uo, &st);
      REQUIRE_OK(buf);
      CHECK_EQ(st.bytes, vision ? f.data_bytes() : f.text_bytes());
      CHECK_EQ(st.copies, (st.bytes + uo.piece_bytes - 1) / uo.piece_bytes);
      std::vector<uint8_t> back(st.bytes);
      REQUIRE_OK(device.value()->copy_to_host(back.data(), buf.value(), 0, back.size()));
      CHECK(std::memcmp(back.data(), f.data_base(), back.size()) == 0);
      std::printf("    device %d (%s), vision %d: %llu bytes in %llu copies, %.2f GB/s\n", dev,
                  device.value()->info().arch.c_str(), vision ? 1 : 0, static_cast<unsigned long long>(st.bytes),
                  static_cast<unsigned long long>(st.copies), st.gb_per_s());
    }
    // A file that is not a model does not bind, and upload_model fails before allocating.
    CHECK(!upload_model(*device.value(), f).is_ok());
  }
}
