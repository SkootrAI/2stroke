// TFLOP/s of the matrix steps (matrix_rates.h): the compute bound of a kernel that only multiplies. Not a ctest; under
// tools/gpu-guard.sh, a few seconds.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "device_trace.h"
#include "matrix_rates.h"

using namespace ts;
using namespace ts::backend;

namespace {
void must(const Status& s) {
  if (s.is_ok()) return;
  std::fprintf(stderr, "%s\n", s.to_string().c_str());
  std::exit(1);
}
template <typename T>
T must(Result<T> r) {
  must(r.status());
  return std::move(*r);
}
}  // namespace

int main() {
  auto backend = must(create_default_backend());
  blocks_test::TracedDevice traced(must(backend->open_device(0)));
  Device& dev = *traced.dev;
  auto s = must(dev.create_stream());
  auto e0 = must(dev.create_event(true)), e1 = must(dev.create_event(true));
  Buffer sink = must(dev.alloc(4096));
  const std::string arch = dev.info().arch;
  std::printf("%s\n", arch.c_str());
  const int blocks = 2048;
  double bf16 = 0;
  for (int r = 0; r < blocks_test::kRates; ++r) {
    if (!blocks_test::rate_exists(arch.c_str(), r)) continue;
    const auto once = [&](int iters) {
      must(e0->record(*s));
      must(blocks_test::matrix_rate(*s, r, blocks, iters, sink.as<uint32_t>()));
      must(e1->record(*s));
      must(e1->synchronize());
      return must(e1->elapsed_ms_since(*e0));
    };
    const double probe = once(50);
    const int iters = std::max(50, std::min(20000, static_cast<int>(50 * 40 / std::max(probe, 0.05))));
    std::vector<double> t;
    for (int i = 0; i < 9; ++i) t.push_back(once(iters));
    std::sort(t.begin(), t.end());
    const double flop = 2.0 * 4096 * 16 * iters * 8 * blocks, tf = flop / t[4] * 1e-9;
    if (r == 0) bf16 = tf;
    std::printf("%-20s %8.1f TFLOP/s (products of the tile), %.2f of BF16, spread %.1f %%\n", blocks_test::rate_name(r), tf, tf / bf16, (t[6] - t[2]) / t[4] * 100);
    std::fflush(stdout);
  }
  return 0;
}
