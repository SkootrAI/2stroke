// Which expansion of the packed weights the prefill tile of nvfp4_gemm() uses (nvfp4_table_device.h): one by arithmetic for every element, or
// one by a table of the eight magnitudes times a block scale, made once for 16 elements. Both give the same bits.
#pragma once

#include <cstring>

#include "blocks/nvfp4.h"

namespace ts {
namespace blocks {

// By device and by whether there is a build for exactly this shape (measured: bench_linear.cpp, mode nvfp4-table). On gfx1201 every shape
// gains. On gfx1151 the copies do (9 to 20 %); the run-time build of the table loses on some shapes, so shapes without a copy keep the
// other expansion there.
inline bool nvfp4_table(const char* arch, bool has_copy) {
  return !std::strcmp(arch, "gfx1201") || (!std::strcmp(arch, "gfx1151") && has_copy);
}

// nvfp4_gemm() with each of them. Rows that take the batch tile (16 and fewer) are not for the table.
Status nvfp4_gemm_plain(backend::Stream& stream, const Nvfp4Args& args);
// copies: a build for exactly this shape when there is one (has_table_copy), else and without it the run-time build.
Status nvfp4_gemm_table(backend::Stream& stream, const Nvfp4Args& args, bool copies);
bool has_table_copy(const Nvfp4Args& args);
// Which of them nvfp4_gemm() is on this stream's device.
bool nvfp4_gemm_by_table(backend::Stream& stream, const Nvfp4Args& args);

}  // namespace blocks
}  // namespace ts
