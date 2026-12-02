// The decode kernel of kernels/dense compiled for exact shapes: those whose run-time build is more than 2 % slower than a
// build with constants (measured on gfx1201 by tests/blocks/bench_linear.cpp, mode "gate"). Chosen by exact match, same
// bits. Today, with 1 to 4 rows: 4096 x 4096 with a BF16 residual add (an attention output matrix), and 6144 x 4096 without
// (q, k and v stacked).
#pragma once

#include "backend/backend.h"
#include "core/status.h"
#include "kernels/dense/dense.h"

namespace ts {
namespace blocks {

bool has_decode_copy(const kernels::dense::GemvArgs& args);
// The architecture of the stream's device, if it is one the blocks treat apart ("gfx1151", "gfx1201"), else "".
const char* device_arch(backend::Stream& stream);
// How the stream's device cuts this matrix (decode_split.h).
kernels::dense::GemvConfig decode_config(backend::Stream& stream, const kernels::dense::GemvArgs& args);
// A copy for this shape with this cut (decode_copies_split.hip), and the launch: the copy if there is one, else gemv with the cut.
bool has_split_copy(const kernels::dense::GemvArgs& args, const kernels::dense::GemvConfig& cut);
Status decode_split_copy(backend::Stream& stream, const kernels::dense::GemvArgs& args, const kernels::dense::GemvConfig& cut);
// kernels::dense::gemv with that cut, through a copy when one has exactly this shape and the cut it is compiled for.
Status decode(backend::Stream& stream, const kernels::dense::GemvArgs& args);

}  // namespace blocks
}  // namespace ts
