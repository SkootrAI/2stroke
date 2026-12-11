// lm::KvPool: the block geometry is a value; reservation, tables, budget and refusals.
#include <set>
#include <vector>

#include "backend/host/host_backend.h"
#include "core/log.h"
#include "core/test.h"
#include "lm/fake_blocks.h"
#include "lm/kv_pool.h"
#include "lm/kv_type.h"

using namespace ts;
using namespace ts::lm;

namespace {
struct PoolRig {
  std::unique_ptr<backend::host::HostDevice> dev;
  std::unique_ptr<backend::Stream> s;
  KvPool pool;
  explicit PoolRig(size_t memory = size_t{1} << 30) {
    backend::host::HostOptions o;
    o.total_memory = memory;
    dev = backend::host::create_host_device(o);
    s = std::move(dev->create_stream()).value();
  }
  Status init(const blocks::KvLayout& l, const KvPoolOptions& o) {
    TS_RETURN_IF_ERROR(pool.init_tables(*dev, *s, l, o));
    TS_RETURN_IF_ERROR(s->synchronize());
    return pool.init_pool(*dev);
  }
};
KvPoolOptions opts(int seqs, int context, size_t bytes) {
  KvPoolOptions o;
  o.max_seqs = seqs;
  o.max_context = context;
  o.bytes = bytes;
  return o;
}
}  // namespace

TEST(kv_fp16_layouts_of_the_planned_models) {
  auto a = kv_layout(KvType::kFp16, 36, 8, 128);
  CHECK_OK(a.status());
  CHECK_EQ(a->block_bytes, size_t{64} << 10);
  CHECK_EQ(a->block_bytes * 36 / 16, 147456u);  // bytes a token of Qwen3-8B
  auto b = kv_layout(KvType::kFp16, 16, 4, 256);
  CHECK_OK(b.status());
  CHECK_EQ(b->block_bytes, size_t{64} << 10);
  CHECK_EQ(a->format, std::string("fp16"));
  CHECK(!kv_layout(KvType::kFp16, 0, 8, 128).is_ok());
}

TEST(kv_types_without_a_gate_are_refused_by_name) {
  for (const char* name : {"bf16", "int8"}) {
    auto t = parse_kv_type(name);
    CHECK_OK(t.status());
    auto l = kv_layout(*t, 36, 8, 128);
    CHECK(l.status().code() == StatusCode::kUnimplemented);
    CHECK(l.status().message().find(name) != std::string::npos);
  }
  for (const char* name : {"int4", "nvfp4", "turboquant", "turbo4"}) {
    auto t = parse_kv_type(name);
    CHECK_OK(t.status());
    CHECK_OK(kv_layout(*t, 36, 8, 128).status());
  }
  CHECK_OK(parse_kv_type("fp8").status());
  CHECK(kv_layout(KvType::kFp8, 36, 8, 128).status().code() == StatusCode::kUnimplemented);
  CHECK(parse_kv_type("nonsense").status().message().find("fp16+nvfp4s") != std::string::npos);
}

// Bytes a token of Qwen3-8B, blocks rounded up to 256.
TEST(kv_layouts_of_the_compressed_types) {
  const struct {
    const char* name;
    KvType type;
    size_t token;
  } cases[] = {{"fp16+int8", KvType::kFp16Int8, 111744}, {"int8-pair", KvType::kInt8Pair, 76032}, {"fp16+int4s", KvType::kFp16Int4s, 94464},
               {"fp16+nvfp4s", KvType::kFp16Nvfp4s, 95616}};
  for (const auto& c : cases) {
    auto t = parse_kv_type(c.name);
    CHECK_OK(t.status());
    CHECK(*t == c.type);
    auto again = parse_kv_type(kv_type_name(c.type));
    CHECK(again.is_ok() && *again == c.type);
    auto l = kv_layout(c.type, 36, 8, 128);
    CHECK_OK(l.status());
    CHECK_EQ(l->codec, static_cast<int>(c.type));
    CHECK_EQ(l->block_bytes % 256, 0u);
    CHECK(l->block_bytes * 36 / 16 >= c.token && l->block_bytes * 36 / 16 < c.token + 256 * 36 / 16);
    CHECK(!kv_layout(c.type, 36, 8, 100).is_ok());  // a head the format does not take
  }
}

// The planned types, as block bytes: the pool takes any of them and only multiplies.
TEST(kv_pool_takes_any_block_geometry) {
  const size_t values = size_t{2} * 8 * 16 * 128;  // elements of a block
  const size_t groups = size_t{2} * 8 * 16;        // (token, head) groups
  const struct {
    const char* name;
    size_t bytes;
  } kinds[] = {{"fp16", values * 2},
               {"int8", values + groups * 4},
               {"int4", values / 2 + values / 32},
               {"nvfp4", values / 2 + values / 16 + groups * 4},
               {"turboquant", values * 3 / 8 + groups * 2}};
  for (const auto& k : kinds) {
    blocks::KvLayout l;
    l.format = k.name;
    l.layers = 36;
    l.heads = 8;
    l.head_dim = 128;
    l.block_bytes = kv_align_block(k.bytes);
    PoolRig r;
    CHECK_OK(r.init(l, opts(2, 64, l.block_bytes * 36 * 5 + 100)));
    CHECK_EQ(r.pool.blocks_total(), 36 * 5);
    CHECK_EQ(r.pool.view().block_bytes, l.block_bytes);
    CHECK_EQ(r.pool.blocks_for_cap(17), 72);
    CHECK_EQ(r.pool.layout().format, std::string(k.name));
  }
}

TEST(kv_pool_reserves_whole_caps_and_writes_tables) {
  PoolRig r;
  const blocks::KvLayout l = kv_layout(KvType::kFp16, 3, 2, 4).value();
  CHECK_OK(r.init(l, opts(4, 100, l.block_bytes * 30)));
  CHECK_EQ(r.pool.blocks_for_cap(0), 0);
  CHECK_EQ(r.pool.blocks_for_cap(1), 3);
  CHECK_EQ(r.pool.blocks_for_cap(16), 3);
  CHECK_EQ(r.pool.blocks_for_cap(17), 6);
  CHECK_EQ(r.pool.longest_sequence(), 100);
  CHECK_OK(r.pool.reserve(*r.dev, 1, 33));
  CHECK_OK(r.pool.reserve(*r.dev, 3, 16));
  CHECK_EQ(r.pool.blocks_free(), 30 - 9 - 3);
  std::set<int32_t> seen;
  const auto& v = r.pool.view();
  CHECK_EQ(v.blocks_per_seq, 7);
  for (int s = 0; s < 4; ++s)
    for (int la = 0; la < 3; ++la)
      for (int j = 0; j < 7; ++j) {
        const int32_t b = v.table[(s * 3 + la) * 7 + j];
        const bool held = (s == 1 && j < 3) || (s == 3 && j < 1);
        CHECK_EQ(b >= 0, held);
        if (b >= 0) CHECK(seen.insert(b).second);
      }
  CHECK(r.pool.reserve(*r.dev, 1, 16).code() == StatusCode::kInternal);  // still held
  CHECK(r.pool.reserve(*r.dev, 0, 100).code() == StatusCode::kResourceExhausted);
  r.pool.release(1);
  r.pool.release(3);
  CHECK_EQ(r.pool.blocks_free(), 30);
  CHECK_OK(r.pool.reserve(*r.dev, 0, 100));
  CHECK(!r.pool.reserve(*r.dev, 4, 1).is_ok());
  CHECK(!r.pool.reserve(*r.dev, 2, 101).is_ok());
}

TEST(kv_pool_failed_reserve_gives_everything_back) {
  PoolRig r;
  const blocks::KvLayout l = kv_layout(KvType::kFp16, 3, 2, 4).value();
  CHECK_OK(r.init(l, opts(2, 100, l.block_bytes * 30)));
  r.dev->fail(backend::host::Op::kCopyToDevice);
  CHECK(!r.pool.reserve(*r.dev, 0, 50).is_ok());
  CHECK_EQ(r.pool.blocks_free(), 30);
  CHECK_OK(r.pool.reserve(*r.dev, 0, 50));
  std::set<int32_t> seen(r.pool.blocks_of(0).begin(), r.pool.blocks_of(0).end());
  CHECK_EQ(seen.size(), 12u);
}

TEST(kv_pool_automatic_budget) {
  const blocks::KvLayout l = kv_layout(KvType::kFp16, 4, 8, 128).value();
  // free memory minus the margin
  {
    PoolRig r(size_t{100} << 20);
    KvPoolOptions o = opts(16, 4096, 0);
    o.margin = size_t{20} << 20;
    CHECK_OK(r.pool.init_tables(*r.dev, *r.s, l, o));
    CHECK_OK(r.s->synchronize());
    size_t free_b = 0;
    CHECK_OK(r.dev->memory_usage(&free_b, nullptr));
    CHECK_OK(r.pool.init_pool(*r.dev));
    CHECK_EQ(static_cast<size_t>(r.pool.blocks_total()), (free_b - o.margin) / l.block_bytes);
  }
  // the family's limit
  {
    PoolRig r;
    KvPoolOptions o = opts(16, 4096, 0);
    o.margin = 0;
    o.auto_limit = l.block_bytes * 100;
    CHECK_OK(r.init(l, o));
    CHECK_EQ(r.pool.blocks_total(), 100);
  }
  // never more than every slot at full length can use
  {
    PoolRig r;
    KvPoolOptions o = opts(2, 64, 0);
    o.margin = 0;
    CHECK_OK(r.init(l, o));
    CHECK_EQ(r.pool.blocks_total(), 2 * 4 * 4);
  }
  // nothing left
  {
    PoolRig r(size_t{10} << 20);
    KvPoolOptions o = opts(2, 4096, 0);
    CHECK(r.init(l, o).code() == StatusCode::kResourceExhausted);  // the 2 GiB margin
  }
}

TEST(kv_pool_never_shrinks_the_context) {
  std::vector<std::string> warnings;
  set_log_sink([&](LogLevel lv, const std::string& line) {
    if (lv == LogLevel::kWarn) warnings.push_back(line);
  });
  PoolRig r;
  const blocks::KvLayout l = kv_layout(KvType::kFp16, 3, 2, 4).value();
  CHECK_OK(r.init(l, opts(2, 40960, l.block_bytes * 3 * 10)));
  set_log_sink(nullptr);
  CHECK_EQ(r.pool.longest_sequence(), 160);
  CHECK_EQ(r.pool.view().blocks_per_seq, 2560);  // the model's own context
  CHECK_EQ(warnings.size(), 1u);
  CHECK(warnings[0].find("160 of the model's 40960") != std::string::npos);
}

TEST(kv_pool_bad_layouts) {
  PoolRig r;
  blocks::KvLayout l = kv_layout(KvType::kFp16, 3, 2, 4).value();
  l.block_bytes = 100;
  CHECK(!r.init(l, opts(2, 64, 1 << 20)).is_ok());
  l.block_bytes = 0;
  CHECK(!r.init(l, opts(2, 64, 1 << 20)).is_ok());
}
