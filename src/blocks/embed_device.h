// The embedding kernel and its launch plan (embed.hip; the fixed-size builds of the 2 % gate). .hip files only.
#pragma once

#include "blocks/block_device.h"
#include "blocks/embed.h"

namespace ts {
namespace blocks {
namespace embed_detail {

constexpr int kThreads = 256;

struct Params {
  const uint16_t* table;
  int table_rows;
  int width;
  int tokens;
  const int32_t* input_ids;
  const int32_t* embed_row;
  const char* embed_table;
  int embed_rows;
  int embed_ld;
  char* x;
  int x_f32;
  int table_q8_0;
  int ldx;
  RowErrors rows;
};

TS_DEVICE uint32_t q8_pack_bf16(float a, float b) {
  const uint32_t ua = __float_as_uint(a), ub = __float_as_uint(b);
  const uint32_t ba = (ua + 0x7fffu + ((ua >> 16) & 1u)) >> 16;
  const uint32_t bb = (ub + 0x7fffu + ((ub >> 16) & 1u)) >> 16;
  return (ba & 0xffffu) | (bb << 16);
}

// Dequantize 8 elements (at sub-offset 0, 8, 16, or 24) of a GGML Q8_0 block (2-byte FP16 scale + 32 x int8).
TS_DEVICE void load_q8_0_8(const uint8_t* table_u8, int id, int width, int c8, float out[8]) {
  const int blk = c8 >> 2;
  const int sub = (c8 & 3) * 8;
  const uint8_t* bp = table_u8 + (static_cast<size_t>(id) * static_cast<size_t>(width >> 5) + blk) * 34;
  const uint16_t dbits = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
  const float scale = static_cast<float>(__builtin_bit_cast(_Float16, dbits));
#pragma unroll
  for (int i = 0; i < 8; ++i) out[i] = scale * static_cast<float>(static_cast<int8_t>(bp[2 + sub + i]));
}

// One block per token row; each thread copies 8 elements at a time.
// F32: the residual is FP32. HOST: rows may come from a table of the host.
template <bool F32, bool HOST, class Shape>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) embed_kernel(Params p) {
  Shape::apply(p);
  const int t = static_cast<int>(ts_block_x());
  const int seq = dev::live_seq(p.rows, t);
  if (seq == -1) return;
  const int er = HOST ? p.embed_row[t] : -1;
  const int id = p.input_ids[t];
  const bool ok = er >= 0 ? er < p.embed_rows : id >= 0 && id < p.table_rows;
  if (!ok && ts_thread_x() == 0) dev::set_error(p.rows, seq, model::kErrBadToken);
  constexpr int esize = F32 ? 4 : 2;
  char* dst = p.x + static_cast<size_t>(t) * p.ldx * esize;
  const uint16_t* src = p.table + static_cast<size_t>(ok && er < 0 ? id : 0) * p.width;
  const uint8_t* src_u8 = reinterpret_cast<const uint8_t*>(p.table);
  const char* esrc = p.embed_table + static_cast<size_t>(ok && er >= 0 ? er : 0) * p.embed_ld * esize;
  for (int c = static_cast<int>(ts_thread_x()); c < p.width / 8; c += kThreads) {
    const dev::u32x4 zero = {0, 0, 0, 0};
    if constexpr (F32) {
      dev::u32x4* d = reinterpret_cast<dev::u32x4*>(dst) + 2 * c;
      dev::u32x4 lo = zero, hi = zero;
      if (ok && er >= 0) {
        lo = reinterpret_cast<const dev::u32x4*>(esrc)[2 * c];
        hi = reinterpret_cast<const dev::u32x4*>(esrc)[2 * c + 1];
      } else if (ok && p.table_q8_0) {
        float fv[8];
        load_q8_0_8(src_u8, id, p.width, c, fv);
        lo = dev::u32x4{__float_as_uint(fv[0]), __float_as_uint(fv[1]), __float_as_uint(fv[2]), __float_as_uint(fv[3])};
        hi = dev::u32x4{__float_as_uint(fv[4]), __float_as_uint(fv[5]), __float_as_uint(fv[6]), __float_as_uint(fv[7])};
      } else if (ok) {
        const dev::u32x4 v = reinterpret_cast<const dev::u32x4*>(src)[c];
        lo = dev::u32x4{v.x << 16, v.x & 0xffff0000u, v.y << 16, v.y & 0xffff0000u};
        hi = dev::u32x4{v.z << 16, v.z & 0xffff0000u, v.w << 16, v.w & 0xffff0000u};
      }
      d[0] = lo;
      d[1] = hi;
    } else {
      dev::u32x4 v = zero;
      if (ok && er >= 0) {
        v = reinterpret_cast<const dev::u32x4*>(esrc)[c];
      } else if (ok && p.table_q8_0) {
        float fv[8];
        load_q8_0_8(src_u8, id, p.width, c, fv);
        v = dev::u32x4{q8_pack_bf16(fv[0], fv[1]), q8_pack_bf16(fv[2], fv[3]),
                       q8_pack_bf16(fv[4], fv[5]), q8_pack_bf16(fv[6], fv[7])};
      } else if (ok) {
        v = reinterpret_cast<const dev::u32x4*>(src)[c];
      }
      reinterpret_cast<dev::u32x4*>(dst)[c] = v;
    }
  }
}

Status plan(const EmbedArgs& a, Params* p);

template <class Shape>
Status launch(backend::Stream& s, const Params& p) {
  const dim3 grid(static_cast<unsigned>(p.tokens));
  if (p.embed_row) {
    if (p.x_f32) return TS_LAUNCH((embed_kernel<true, true, Shape>), grid, dim3(kThreads), 0, s, p);
    return TS_LAUNCH((embed_kernel<false, true, Shape>), grid, dim3(kThreads), 0, s, p);
  }
  if (p.x_f32) return TS_LAUNCH((embed_kernel<true, false, Shape>), grid, dim3(kThreads), 0, s, p);
  return TS_LAUNCH((embed_kernel<false, false, Shape>), grid, dim3(kThreads), 0, s, p);
}

}  // namespace embed_detail
}  // namespace blocks
}  // namespace ts
