// What the attention over the KV formats checks before a launch (blocks/attn_kv.h).
#include <set>
#include <string>

#include "blocks/attn_kv.h"
#include "blocks/kv_codecs_split.h"
#include "core/test.h"

using namespace ts;
using namespace ts::blocks;

namespace {

struct Case {
  int32_t i32[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  uint32_t err[1] = {0};
  uint16_t u16[8] = {};
  uint64_t u64[2] = {};
  float f32[2] = {};
  AttnShape shape{16, 8, 128};
  AttnOptions opt;
  AttnArgs a;
  AttnPrefillArgs p;
  explicit Case(int codec) {
    a.step.rows = a.step.tokens = 1;
    a.step.kv_len = 64;
    a.step.row_seq = a.step.row_npast = a.step.row_tok0 = a.step.tok_pos = i32;
    a.seqs = {i32, err, 1};
    a.kv = {u16, i32, 4, 1, 1, 4, kKvBlockTokens, attn_kv_block_bytes(codec, 8, 128), codec, 8, 128};
    a.kv.block_bytes = (a.kv.block_bytes + 15) / 16 * 16;
    a.qkv = u16;
    a.rope = u64;
    a.out = u16;
    p.step = a.step;
    p.step.decode = false;
    p.step.row_ntok = p.step.tok_row = i32;
    p.seqs = a.seqs;
    p.kv = a.kv;
    p.qkv = u16;
    p.rope = u64;
    p.out = u16;
    p.workspace = f32;
  }
};

#define TS_X(id, ns, split, name, pairs) {id, name, pairs, split::block_bytes(8, 128)},
const struct {
  int id;
  const char* name;
  bool pairs;
  size_t bytes;
} kFormats[] = {{kKvFp16, "fp16", false, size_t{4} * 8 * 16 * 128}, TS_ATTN_KV_FORMATS(TS_X)};
#undef TS_X

}  // namespace

TEST(attn_kv_formats_have_numbers_of_their_own) {
  std::set<int> ids;
  std::set<std::string> names;
  for (const auto& f : kFormats) {
    CHECK(ids.insert(f.id).second);
    CHECK(names.insert(f.name).second);
    CHECK_EQ(std::string(attn_kv_name(f.id)), std::string(f.name));
    CHECK_EQ(attn_kv_block_bytes(f.id, 8, 128), f.bytes);
    CHECK(f.id == kKvFp16 || f.id == kKvInt4 || f.id == kKvNvfp4 || f.id == kKvTurboQuant || f.id > kKvTurboQuant);
    CHECK_EQ(attn_kv_block_bytes(f.id, 0, 128), 0u);
  }
  for (int id : {-1, static_cast<int>(kKvBf16), static_cast<int>(kKvInt8), 1000}) {
    CHECK_EQ(attn_kv_block_bytes(id, 8, 128), 0u);
    CHECK_EQ(std::string(attn_kv_name(id)), std::string());
  }
}

TEST(attn_kv_copy_choice) {
  for (const auto& f : kFormats) {
    Case c(f.id);
    uint16_t gain[1] = {0};
    c.a.q_gain = c.a.k_gain = c.p.q_gain = c.p.k_gain = gain;
    c.a.kv.block_bytes = c.p.kv.block_bytes = (f.bytes + 255) / 256 * 256;
    auto both = [&](const char* want) {
      CHECK_EQ(attn_kv_copy(c.shape, c.opt, c.a), std::string(want));
      CHECK_EQ(attn_prefill_kv_copy(c.shape, c.opt, c.p), std::string(want));
    };
    both("16x8x128");
    c.shape.heads = 32;
    both("32x8x128");
    c.a.kv.block_bytes = c.p.kv.block_bytes += 256;
    both("");
    c.a.kv.block_bytes = c.p.kv.block_bytes -= 256;
    c.opt.chunk = 64;
    both("");
    c.opt.chunk = 0;
    c.a.q_codes = c.p.q_codes = gain;
    both("");
  }
}

TEST(attn_kv_checks) {
  for (const auto& f : kFormats) {
    const float scales[1] = {1.0f};
    AttnKvArgs kv;
    kv.pair_scales = f.pairs ? scales : nullptr;
    {
      Case c(f.id);
      REQUIRE_OK(attn_decode_kv_check(c.shape, c.opt, c.a, kv));
      REQUIRE_OK(attn_prefill_kv_check(c.shape, c.opt, c.p, kv));
    }
    auto refused = [&](auto change, StatusCode code, AttnKvArgs with) {
      Case c(f.id);
      change(c);
      const Status d = attn_decode_kv_check(c.shape, c.opt, c.a, with), p = attn_prefill_kv_check(c.shape, c.opt, c.p, with);
      CHECK(d.code() == code);
      CHECK(p.code() == code);
    };
    refused([](Case& c) { c.a.kv.block_bytes = c.p.kv.block_bytes -= 16; }, StatusCode::kInvalidArgument, kv);
    refused([](Case& c) { c.a.kv.block_bytes = c.p.kv.block_bytes = 0; }, StatusCode::kInvalidArgument, kv);
    refused([](Case& c) { c.a.kv.head_dim = c.p.kv.head_dim = 256; }, StatusCode::kInvalidArgument, kv);
    refused([](Case& c) { c.a.kv.codec = c.p.kv.codec = kKvInt8; }, StatusCode::kUnimplemented, kv);
    refused([](Case& c) { c.a.layer = c.p.layer = 1; }, StatusCode::kInvalidArgument, kv);
    refused([](Case& c) { c.a.kv.table = c.p.kv.table = nullptr; }, StatusCode::kInvalidArgument, kv);
    if (f.id == kKvFp16) continue;
    AttnKvArgs other;
    other.pair_scales = f.pairs ? nullptr : scales;
    refused([](Case&) {}, StatusCode::kInvalidArgument, other);
    refused([](Case& c) { c.a.kv.block_bytes = c.p.kv.block_bytes += 4; }, StatusCode::kInvalidArgument, kv);
    refused([](Case& c) { c.shape.kv_heads = 0; }, StatusCode::kInvalidArgument, kv);
  }
}
