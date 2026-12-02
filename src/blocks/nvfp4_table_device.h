// The expansion of the packed weights by table, for the prefill tile of the NVFP4 GEMM (nvfp4_gemm_device.h): the same BF16 operands, bit
// for bit, in half the instructions. .hip files only.
#pragma once

#include "blocks/nvfp4_gemm_device.h"
#include "blocks/nvfp4_table.h"

namespace ts {
namespace blocks {
namespace nvfp4_detail {

// Byte i of the result: byte sel[i] of {lo, hi} (0 .. 7), or zero (12).
TS_DEVICE uint32_t byte_select(uint32_t hi, uint32_t lo, uint32_t sel) {
#if defined(__HIP_DEVICE_COMPILE__)
  return __builtin_amdgcn_perm(hi, lo, sel);
#else
  uint32_t r = 0;
  for (int i = 0; i < 4; ++i) {
    const uint32_t k = (sel >> (8 * i)) & 0xffu;
    r |= (k < 8 ? ((k < 4 ? lo : hi) >> (8 * (k & 3))) & 0xffu : 0u) << (8 * i);
  }
  return r;
#endif
}
// The eight magnitudes 0 .5 1 1.5 2 3 4 6 times one block scale, as BF16: the upper bytes and the lower bytes, four a word. Exact, as
// the product of a code and its scale is.
struct MagTable {
  uint32_t hi[2], lo[2];
};
TS_DEVICE MagTable mag_table(float s) {  // s: e4m3_f, which carries 2^14
  const float one = s * 6.103515625e-05f;
  const uint32_t v1 = __float_as_uint(one * 0.5f), v2 = __float_as_uint(one), v3 = __float_as_uint(one * 1.5f), v4 = __float_as_uint(one * 2.0f),
                 v5 = __float_as_uint(one * 3.0f), v6 = __float_as_uint(one * 4.0f), v7 = __float_as_uint(one * 6.0f);
  MagTable t;  // byte 3 and byte 2 of each
  t.hi[0] = byte_select(v1, 0u, 0x0c0c070cu) | byte_select(v3, v2, 0x07030c0cu);
  t.lo[0] = byte_select(v1, 0u, 0x0c0c060cu) | byte_select(v3, v2, 0x06020c0cu);
  t.hi[1] = byte_select(v5, v4, 0x0c0c0703u) | byte_select(v7, v6, 0x07030c0cu);
  t.lo[1] = byte_select(v5, v4, 0x0c0c0602u) | byte_select(v7, v6, 0x06020c0cu);
  return t;
}
// Eight codes (one word) as eight BF16 values.
TS_DEVICE dev::u32x4 expand_word(uint32_t word, const MagTable& t) {
  const uint32_t se = word & 0x07070707u, so = (word >> 4) & 0x07070707u;  // elements 0 2 4 6 and 1 3 5 7
  const uint32_t he = byte_select(t.hi[1], t.hi[0], se) | ((word << 4) & 0x80808080u), le = byte_select(t.lo[1], t.lo[0], se);
  const uint32_t ho = byte_select(t.hi[1], t.hi[0], so) | (word & 0x80808080u), lo = byte_select(t.lo[1], t.lo[0], so);
  const uint32_t e01 = byte_select(he, le, 0x05010400u), o01 = byte_select(ho, lo, 0x05010400u);
  const uint32_t e23 = byte_select(he, le, 0x07030602u), o23 = byte_select(ho, lo, 0x07030602u);
  return dev::u32x4{byte_select(o01, e01, 0x05040100u), byte_select(o01, e01, 0x07060302u), byte_select(o23, e23, 0x05040100u),
                    byte_select(o23, e23, 0x07060302u)};
}

// ---- sources -------------------------------------------------------------------------------------------------------------------
// The 128-row tile's fetches, with the table.
template <class T>
struct Nvfp4TableSource : Nvfp4Source<T> {
  TS_DEVICE void put(dev::u32x4* d) const {
#pragma unroll
    for (int i = 0; i < Nvfp4Source<T>::kC; ++i) {
      const MagTable t0 = mag_table(e4m3_f(this->s[i])), t1 = mag_table(e4m3_f(this->s[i] >> 8));
#pragma unroll
      for (int w = 0; w < 4; ++w) d[i * 4 + w] = expand_word(this->q[i][w], w < 2 ? t0 : t1);
    }
  }
};

}  // namespace nvfp4_detail
}  // namespace blocks
}  // namespace ts
