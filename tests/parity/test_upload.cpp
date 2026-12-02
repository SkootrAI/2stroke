// lm::upload_plan: the bytes arrive, through a bounded pool, whatever the piece size; bad values and failures leave nothing.
#include <cstring>

#include "lm/upload.h"
#include "parity/small_model.h"

using namespace ts;
using namespace ts::test_parity;
using backend::host::Op;

namespace {
struct Source {
  std::vector<std::vector<uint8_t>> bytes;
  std::vector<std::unique_ptr<weights::StTensor>> t;
  weights::TensorPlan plan;
  void add(int rows, int cols, uint8_t salt) {
    bytes.emplace_back(static_cast<size_t>(rows) * cols * 2);
    for (size_t i = 0; i < bytes.back().size(); ++i) bytes.back()[i] = i % 2 ? 0x3f : static_cast<uint8_t>(i * 7 + salt);
    auto x = std::make_unique<weights::StTensor>();
    x->name = "t" + std::to_string(t.size());
    x->dtype = weights::StDType::kBF16;
    x->shape = {rows, cols};
    x->nbytes = bytes.back().size();
    x->data = bytes.back().data();
    REQUIRE_OK(plan.add(x.get(), weights::TensorRole::kQProj, static_cast<int>(t.size()), weights::TensorPart::kValues));
    t.push_back(std::move(x));
  }
  Source() {
    bytes.reserve(8);
    add(100, 64, 1);
    add(1, 33, 2);
    add(7, 128, 3);
    add(500, 16, 4);
  }
};
}  // namespace

TEST(upload_places_every_byte) {
  Source src;
  for (size_t piece : {size_t{256}, size_t{300}, size_t{4096}, size_t{1} << 20})
    for (int pieces : {1, 2, 5}) {
      auto dev = backend::host::create_host_device(test_lm::host_options());
      auto s = std::move(dev->create_stream()).value();
      backend::Buffer image;
      lm::UploadOptions o;
      o.piece_bytes = piece;
      o.pieces = pieces;
      lm::UploadStats st;
      REQUIRE_OK(lm::upload_plan(src.plan, *dev, *s, &image, o, &st));
      CHECK_EQ(image.size(), src.plan.total_bytes);
      uint64_t n = 0;
      for (size_t i = 0; i < src.plan.items.size(); ++i) {
        CHECK(std::memcmp(image.as<uint8_t>() + src.plan.items[i].offset, src.bytes[i].data(), src.bytes[i].size()) == 0);
        n += src.bytes[i].size();
      }
      CHECK_EQ(st.bytes, n);
      CHECK_EQ(st.pinned_bytes, piece * static_cast<size_t>(pieces));
      size_t pinned = 0;
      for (const auto& a : dev->allocations()) pinned += a.kind == backend::MemoryKind::kHostPinned ? a.bytes : 0;
      CHECK_EQ(pinned, st.pinned_bytes);  // the pool, once
      CHECK_EQ(dev->live_buffers(), 1u);  // only the image stays
      CHECK_EQ(dev->count(Op::kCopyToDevice), 0u);
      CHECK_EQ(dev->violations(), 0u);    // no buffer was filled again while its copy was queued
    }
}

TEST(upload_refusals_and_failures) {
  Source src;
  auto dev = backend::host::create_host_device(test_lm::host_options());
  auto s = std::move(dev->create_stream()).value();
  backend::Buffer image;
  lm::UploadOptions o;
  o.piece_bytes = 128;  // a row of t2 has 256 bytes
  CHECK(lm::upload_plan(src.plan, *dev, *s, &image, o).code() == StatusCode::kResourceExhausted);
  o.piece_bytes = 4096;
  o.pieces = 0;
  CHECK(!lm::upload_plan(src.plan, *dev, *s, &image, o).is_ok());
  CHECK(!lm::upload_plan(weights::TensorPlan(), *dev, *s, &image).is_ok());
  o.pieces = 2;
  src.bytes[3][1001] = 0xff;  // a NaN in the last tensor
  src.bytes[3][1000] = 0xff;
  const Status bad = lm::upload_plan(src.plan, *dev, *s, &image, o);
  CHECK(bad.message().find("not finite") != std::string::npos);
  CHECK(!image.valid());
  CHECK_EQ(dev->live_buffers(), 0u);
  src.bytes[3][1001] = 0x3f;
  for (Op op : {Op::kAlloc, Op::kCopyToDeviceAsync})
    for (uint64_t nth = 1; nth < 30; ++nth) {
      dev->fail(op, nth);
      const Status st = lm::upload_plan(src.plan, *dev, *s, &image, o);
      dev->fail(op, 1, 0);
      if (st.is_ok()) {
        image.reset();
        break;
      }
      CHECK(!image.valid());
      CHECK_EQ(dev->live_buffers(), 0u);
    }
  CHECK_EQ(dev->violations(), 0u);
}
