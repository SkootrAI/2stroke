// Fuzz target: the .2sw version 2 reader (src/weights/sw2.h) and detection on it. The first byte is flags, the rest is
// the file. Flag 1: make the hashes right first, so that the checks behind them are reached. Flag 2: the header's file
// size is made right too.
// Properties: nothing crashes or reads outside the block; every refusal is a printable message of a limited size; every
// tensor of an accepted file lies inside it; an accepted model's plan runs or is refused; a tensor's bytes that do not
// change have the hash that verify() wants.
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "weights/hf_detect.h"
#include "weights/sw2.h"
#include "weights/sw2_test_util.h"

using namespace ts;
using namespace ts::weights;

namespace {
void check_message(const Status& s) {
  if (s.message().empty() || s.message().size() > 8192) std::abort();
  for (char c : s.message())
    if (c < 0x20 || c > 0x7e) std::abort();
}
struct Sink final : PlanSink {
  uint64_t bytes = 0;
  Status begin(const TensorPlan&) override { return Status::ok(); }
  Status write(const PlanItem&, uint64_t, const uint8_t* p, size_t n) override {
    for (size_t i = 0; i < n; ++i) bytes += p[i];
    return Status::ok();
  }
  Status finish() override { return Status::ok(); }
};
}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (size < 1 || size > 262144) return 0;
  const uint8_t flags = data[0];
  std::string file(reinterpret_cast<const char*>(data) + 1, size - 1);
  if ((flags & 2) && file.size() >= kHeaderRegion) {
    const uint64_t n = file.size();
    std::memcpy(&file[offsetof(Sw2Header, file_bytes)], &n, 8);
  }
  if (flags & 1) sw2_test::reseal(&file);
  std::vector<uint8_t> block(file.begin(), file.end());
  block.shrink_to_fit();
  HfLimits limits;
  limits.max_tensors = 4096;
  Sw2File f;
  Status s = f.open_memory(block.data(), block.size(), limits);
  if (!s.is_ok()) {
    check_message(s);
    return 0;
  }
  uint64_t sum = 0;
  for (const StTensor& t : f.tensors().all()) {
    if (t.data < block.data() || t.nbytes > block.size() || t.data + t.nbytes > block.data() + block.size()) std::abort();
    sum += t.nbytes;
  }
  if (sum != f.tensor_bytes() || sum > block.size()) std::abort();
  s = f.verify(1);
  if (!s.is_ok()) check_message(s);
  if (f.text("tokenizer.json").value().empty()) std::abort();
  DetectOptions o;
  o.allow_untested = true;
  auto m = detect_hf_model(f, o);
  if (!m.is_ok()) {
    check_message(m.status());
    return 0;
  }
  s = check_sw2_family(f, m->family);
  if (!s.is_ok()) check_message(s);
  Sink sink;
  s = run_plan(m->plan, &sink, 1 << 20);
  if (!s.is_ok()) check_message(s);
  return 0;
}
