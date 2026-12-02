// Parts of kernels/dense that the emulated tests link but do not run.
#include "kernels/dense/dense.h"
#include "kernels/dense/gemv_internal.h"

namespace ts {
namespace kernels {
namespace dense {
Status launch_gemv_wmma(backend::Stream&, const WmmaGemvParams&, DType, int, int, int) { return unimplemented("emu: no Q8 WMMA GEMV"); }
Status fill_random(backend::Stream&, void*, DType, size_t, uint64_t, float, float) { return unimplemented("emu: fill_random"); }
}  // namespace dense
}  // namespace kernels
}  // namespace ts

#include "blocks/decode_copies.h"

namespace ts {
namespace blocks {
bool has_decode_copy(const kernels::dense::GemvArgs&) { return false; }
const char* device_arch(backend::Stream&) { return ""; }
kernels::dense::GemvConfig decode_config(backend::Stream&, const kernels::dense::GemvArgs&) { return {}; }
bool has_split_copy(const kernels::dense::GemvArgs&, const kernels::dense::GemvConfig&) { return false; }
Status decode(backend::Stream& s, const kernels::dense::GemvArgs& a) { return kernels::dense::gemv(s, a); }
}  // namespace blocks
}  // namespace ts
