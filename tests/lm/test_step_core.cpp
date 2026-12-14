// lm::StepCore on the host backend with the fake blocks. Each rule of step_core.h has a test; several
// come from bugs fixed in the Inkling core.
#include <cmath>
#include <functional>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "core/log.h"
#include "lm/rig.h"

using namespace ts;
using namespace ts::test_lm;
using ts::lm::CoreOptions;
using ts::lm::StepCore;
using ts::lm::StepTokens;

namespace {

CoreOptions core_options(int seqs = 16, int batch = 16) {
  CoreOptions o;
  o.max_seqs = seqs;
  o.max_batch = batch;
  return o;
}

}  // namespace

// ---- tokens come from the device state --------------------------------------------------------------

TEST(core_prefill_and_decode_follow_the_oracle) {
  Rig r;
  Seq a(r, 300, ids(20));
  for (int i = 0; i < 200; ++i) decode(r, {&a});
  CHECK_EQ(r.core->npast(a.id), 220);
  CHECK(r.clean());
}

// Replayed decode steps and single launches give the same ids.
TEST(core_graph_equals_eager) {
  std::vector<Hist> out;
  for (bool graphs : {true, false}) {
    CoreOptions o;
    o.graphs = graphs;
    Rig r(FakeModelConfig(), o);
    Seq a(r, 300, ids(20)), b(r, 300, ids(90, 1));
    for (int i = 0; i < 100; ++i) decode(r, {&a, &b});
    CHECK_EQ(r.core->graphs() > 0, graphs);
    CHECK_EQ(r.dev->count(Op::kGraphLaunch), graphs ? 100u : 0u);
    out.push_back(a.hist);
    out.push_back(b.hist);
    CHECK(r.clean());
  }
  CHECK(out[0] == out[2]);
  CHECK(out[1] == out[3]);
}

TEST(core_mtp_plain_decode_before_speculation) {
  for (bool graphs : {false, true}) {
    FakeModelConfig c;
    c.mtp = c.sync_mtp_on_decode = true;
    CoreOptions o = core_options();
    o.graphs = graphs;
    Rig r(c, o);
    Seq other(r, 32, ids(1)), a(r, 32, ids(1, 1));
    // A batched step leaves the single-row optimization idle.
    decode(r, {&other, &a});
    CHECK(r.probe->mtp_decode_ids.empty());
    Hist consumed;
    for (int i = 0; i < 3; ++i) {
      consumed.push_back(a.last);
      decode(r, {&a});
    }
    CHECK(r.probe->mtp_decode_ids == consumed);
    Hist out;
    uint32_t error = 0;
    REQUIRE_OK(r.core->speculate(a.id, 2, {}, &out, &error));
    REQUIRE_OK(r.core->stream().synchronize());
    CHECK(r.probe->mtp_positions == Hist({2, 3, 4, 5}));  // three plain inputs, then draft zero
    CHECK_EQ(error, 0u);
    CHECK(r.clean());
  }
}

TEST(core_mtp_offset_one_prefill_boundaries) {
  for (bool graphs : {false, true}) {
    FakeModelConfig c;
    c.mtp = true;
    c.fixed_bytes = 16;
    c.prefill_chunk = 3;
    c.mtp_prompt = ids(12);
    CoreOptions o = core_options();
    o.graphs = graphs;
    Rig r(c, o);
    auto reserved = r.core->add_sequence(32);
    REQUIRE_OK(reserved.status());
    auto seq = r.core->add_sequence(32);
    REQUIRE_OK(seq.status());
    REQUIRE(*seq == 1);
    const auto* prompt = c.mtp_prompt.data();
    StepTokens t;
    // The first call ends on a state-only chunk. The last two extend sampled prefixes.
    REQUIRE_OK(r.core->prefill(*seq, prompt, 6, false, nullptr));
    REQUIRE_OK(r.core->prefill(*seq, prompt + 6, 1, false, &t));
    REQUIRE_OK(r.core->prefill(*seq, prompt + 7, 4, false, &t));
    REQUIRE_OK(r.core->prefill(*seq, prompt + 11, 1, false, &t));
    Hist out;
    uint32_t error = 0;
    REQUIRE_OK(r.core->speculate(*seq, 2, {}, &out, &error));
    REQUIRE_OK(r.core->stream().synchronize());
    CHECK_EQ(error, 0u);
    CHECK(out == Hist(3, 201));
    CHECK(r.probe->mtp_decode_ids == Hist({prompt[3], prompt[6], prompt[7], prompt[10], prompt[11]}));
    CHECK(r.probe->mtp_positions == Hist({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14}));
    CHECK_EQ(r.probe->committed_tokens, 15);
    CHECK(r.clean());
  }
}

TEST(core_mtp_offset_one_extension_after_scoring) {
  FakeModelConfig c;
  c.mtp = true;
  c.mtp_prompt = ids(4);
  Rig r(c);
  Seq a(r, 32, ids(2));
  REQUIRE_OK(r.core->score_decode({a.id}, {c.mtp_prompt[2]}, [](auto&, auto, int, const auto&) {
    return Status::ok();
  }));
  a.hist.push_back(c.mtp_prompt[2]);
  a.prefill({c.mtp_prompt[3]});
  CHECK(r.probe->mtp_decode_ids == Hist({c.mtp_prompt[3]}));
  CHECK_EQ(r.probe->committed_tokens, 4);
  CHECK(r.clean());
}

TEST(core_mtp_offset_one_clears_reused_position_zero) {
  FakeModelConfig c;
  c.mtp = c.sync_mtp_on_decode = true;
  Rig r(c);
  const auto& kv = r.core->kv().view();
  REQUIRE(kv.layers == 3);
  const int block = kv.block_tokens;
  const int available = r.core->kv().blocks_free();
  r.dev->fail(Op::kFillAsync, 2);
  CHECK(!r.core->add_sequence(block).is_ok());
  CHECK_EQ(r.core->kv().blocks_free(), available);
  // Shrinking from three to two blocks per layer remaps the fifth block from
  // a populated target layer to the offset-one draft layer's unwritten slot.
  Seq live(r, block, ids(1));
  Seq old(r, 3 * block, Hist(3 * block, 201));
  REQUIRE_OK(r.core->stream().synchronize());
  const auto preserved = r.kv_bytes(live.id);
  auto* used = kv_block(kv, old.id, 1, block);
  auto* tail = kv_block(kv, old.id, 1, 2 * block);
  REQUIRE(used && tail && kv_get(kv, used, 0) != 0 && kv_get(kv, tail, block - 1) != 0);
  REQUIRE_OK(r.core->remove_sequence(old.id));
  auto fresh = r.core->add_sequence(2 * block);
  REQUIRE_OK(fresh.status());
  REQUIRE_OK(r.core->stream().synchronize());
  REQUIRE(kv_block(kv, *fresh, 2, 0) == used);
  REQUIRE(kv_block(kv, *fresh, 2, block) == tail);
  for (const auto* b : {used, tail})
    CHECK(std::all_of(b, b + kv.block_bytes, [](uint8_t v) { return v == 0; }));
  CHECK(r.kv_bytes(live.id) == preserved);
  CHECK(r.clean());
}

TEST(core_mtp_lookup_then_draft) {
  for (bool graphs : {false, true}) {
    auto run = [&](Hist prompt, Hist accepted) {
      FakeModelConfig c;
      c.mtp = true;
      c.mtp_prompt = prompt;
      c.token_base = 202;  // Prompt samples 202. Slot 1 verifies and drafts 201.
      c.token_mod = 1;
      CoreOptions o = core_options();
      o.graphs = graphs;
      o.spec_prompt_lookup = true;
      Rig r(c, o);
      auto reserved = r.core->add_sequence(32);
      REQUIRE_OK(reserved.status());
      Seq a(r, 64, prompt);
      REQUIRE(a.id == 1);
      auto round = [&](int count) {
        Hist out;
        uint32_t error = 0;
        REQUIRE_OK(r.core->speculate(a.id, 2, {}, &out, &error));
        CHECK_EQ(error, 0u);
        CHECK(out == Hist(count, 201));
      };
      for (int n : accepted) round(n + 1);
      round(3);  // Miss: ordinary draft zero writes the next position.
      REQUIRE_OK(r.core->stream().synchronize());
      Hist anchors(accepted.size(), 201);
      anchors.front() = 202;
      CHECK(r.probe->mtp_decode_ids == anchors);
      Hist positions;
      for (int pos = 1; pos < r.core->npast(a.id); ++pos) positions.push_back(pos);
      CHECK(r.probe->mtp_positions == positions);
      CHECK(r.clean());
    };
    // A four-token suffix matches the earlier 202. The 99 forces a rejection.
    run({11, 12, 13, 202, 99, 11, 12, 13}, {0});
    run({11, 12, 13, 202, 201, 99, 11, 12, 13}, {1});
    run({11, 12, 13, 202, 99, 12, 13, 202, 201, 99, 11, 12, 13}, {0, 0});
  }
}

TEST(core_spec_metadata_tracks_active_shape) {
  for (bool graphs : {false, true}) for (bool host : {false, true}) {
    FakeModelConfig c;
    c.prefill_chunk = 8192;
    c.mtp = true;
    c.host_verify = host;
    CoreOptions o = core_options();
    o.graphs = graphs;
    Rig r(c, o);
    Seq a(r, 256, ids(7)), b(r, 256, ids(11));
    CHECK_EQ(r.core->metadata_bytes(), 4u * (4 * 6 + 3 * (7 + 6 + 11 + 10)));
    auto round = [&](const std::vector<int>& seqs, int k) {
      std::vector<Hist> ids_out;
      std::vector<uint32_t> errors;
      const auto before = r.core->metadata_bytes();
      const auto copies = r.dev->count(Op::kCopyToHostAsync);
      REQUIRE_OK(r.core->speculate_batch(seqs, k, {}, &ids_out, &errors));
      // Draft ids, target ids and errors. Host verification already read the drafts before prepare_step.
      CHECK_EQ(r.dev->count(Op::kCopyToHostAsync) - copies, 3u);
      for (size_t i = 0; i < seqs.size(); ++i) {
        CHECK_EQ(errors[i], 0u);
        CHECK(ids_out[i] == Hist(k + 1, 200 + seqs[i]));
      }
      const size_t B = seqs.size(), T = B * (k + 1);
      const size_t draft = k * (8 * B + 1), verify = 5 * B + 1 + 2 * T, head = 2 * T;
      // Batched sync retains the gap after each row to match target hidden states.
      const size_t sync = 5 * B + 1 + (B == 1 ? 3 * (T - 1) : 3 * T - 1);
      CHECK_EQ(r.core->metadata_bytes() - before, 4 * (draft + verify + head + sync));
    };
    round({a.id}, 2);
    round({a.id, b.id}, 5);
    round({b.id}, 2);
    round({b.id, a.id}, 5);
    CHECK_OK(r.core->stream().synchronize());
    CHECK(r.clean());
  }
}

// The next speculate can rebind pf_ immediately, even after a different sequence's failed launch.
TEST(core_spec_reuses_pinned_rows_after_restart_and_errors) {
  enum class Case { restart, history_error, prefill_error, spec_error, batch_error };
  for (Case test : {Case::restart, Case::history_error, Case::prefill_error, Case::spec_error, Case::batch_error}) {
    FakeModelConfig c;
    c.mtp = true;
    CoreOptions o = core_options();
    o.graphs = false;
    Rig r(c, o);
    Seq a(r, 100, ids(12)), b(r, 100, ids(3)), live(r, 100, ids(1));
    Hist out;
    uint32_t error = 0;
    if (test == Case::restart || test == Case::history_error) {
      lm::SampleParams params;
      params.repetition_penalty = 1.2f;
      if (test == Case::history_error) r.dev->fail(Op::kKernel, 2);  // add_prompt after reset and upload
      CHECK_EQ(r.core->start_request(a.id, params).is_ok(), test == Case::restart);
    } else {
      r.dev->fail(Op::kKernel);
      if (test == Case::prefill_error) {
        CHECK(!r.core->prefill(a.id, a.hist.data(), 3, false, nullptr).is_ok());
      } else if (test == Case::spec_error) {
        CHECK(!r.core->speculate(a.id, 2, {}, &out, &error).is_ok());
      } else {
        std::vector<Hist> rows;
        std::vector<uint32_t> errors;
        CHECK(!r.core->speculate_batch({a.id, b.id}, 2, {}, &rows, &errors).is_ok());
      }
    }
    CHECK(r.core->stream().idle());
    const auto syncs = r.dev->count(Op::kSynchronize);
    REQUIRE_OK(r.core->speculate(live.id, 5, {}, &out, &error));
    CHECK_EQ(r.dev->count(Op::kSynchronize) - syncs, 1u);
    CHECK(out == Hist(6, 200 + live.id));
    CHECK_OK(r.core->stream().synchronize());
    CHECK(r.clean());
  }
}

TEST(core_prefill_chunks_equal_one_shot) {
  FakeModelConfig c;
  c.prefill_chunk = 1024;
  c.fixed_bytes = 24;  // a recurrent state too
  Rig one(c);
  c.prefill_chunk = 47;
  Rig many(c);
  for (int n : {1, 46, 47, 48, 94, 95, 1000}) {
    Seq a(one, 1024, ids(n)), b(many, 1024, ids(n));
    CHECK_EQ(a.last, b.last);
    CHECK(one.kv_bytes(a.id).size() == many.kv_bytes(b.id).size());
    CHECK_OK(one.core->remove_sequence(a.id));
    CHECK_OK(many.core->remove_sequence(b.id));
  }
  CHECK(one.clean());
  CHECK(many.clean());
}

// A prompt in several calls; only the last one samples, and only it has a head and a read.
TEST(core_prefill_slices) {
  Rig r;
  auto s = r.core->add_sequence(500);
  REQUIRE_OK(s.status());
  const Hist p = ids(300);
  const int heads = r.probe->heads;
  const uint64_t reads = r.dev->count(Op::kCopyToHostAsync);
  CHECK_OK(r.core->prefill(*s, p.data(), 100, false, nullptr));
  CHECK_OK(r.core->prefill(*s, p.data() + 100, 133, false, nullptr));
  CHECK_EQ(r.probe->state_only.load(), r.probe->forwards.load());
  CHECK_EQ(r.probe->heads - heads, 0);
  CHECK_EQ(r.dev->count(Op::kCopyToHostAsync), reads);
  StepTokens t;
  CHECK(!r.core->decode({*s}, {}, &t).is_ok());  // nothing sampled yet
  CHECK_OK(r.core->prefill(*s, p.data() + 233, 67, false, &t));
  CHECK_EQ(r.probe->state_only.load(), r.probe->forwards.load() - 1);
  CHECK_EQ(r.probe->heads - heads, 1);
  CHECK_EQ(t.ids[0], fake_token(p, r.cfg));
  CHECK(r.clean());
}

TEST(core_scoring_needs_deferred_head) {
  Rig r;
  auto s = r.core->add_sequence(500);
  REQUIRE_OK(s.status());
  const Hist p = ids(300);
  int rows = 0;
  CHECK_OK(r.core->score_prompt(*s, p.data(), 300, {0, 299},
      [&](backend::Stream&, const float*, int, const std::vector<int>& positions) {
        rows += static_cast<int>(positions.size());
        return Status::ok();
      }));
  CHECK_EQ(rows, 2);
  CHECK_EQ(r.probe->state_only.load(), 0);
  CHECK(r.clean());
}

// A sequence that decoded gets more ids (a continued conversation), then decodes on.
TEST(core_prefill_after_decode) {
  Rig r;
  Seq a(r, 600, ids(30)), b(r, 600, ids(31, 1));
  for (int i = 0; i < 5; ++i) decode(r, {&a, &b});
  Hist more = {a.last};
  for (int id : ids(80, 2)) more.push_back(id);
  a.prefill(more);  // the decode batch held a's old position and id
  for (int i = 0; i < 20; ++i) decode(r, {&a, &b});
  CHECK(r.clean());
}

// ---- batches --------------------------------------------------------------------------------------

TEST(core_batches_of_1_to_16_rows) {
  FakeModelConfig c;
  c.fixed_bytes = 16;
  Rig r(c);
  std::vector<std::unique_ptr<Seq>> all;
  for (int i = 0; i < 16; ++i) all.push_back(std::make_unique<Seq>(r, 400, ids(10 + i * 9, i)));
  for (int n = 1; n <= 16; ++n) {
    std::vector<Seq*> q;
    for (int i = 0; i < n; ++i) q.push_back(all[static_cast<size_t>((i * 5 + n) % 16)].get());
    for (int k = 0; k < 4; ++k) decode(r, q);
  }
  // buckets 1, 2, 4, 8, 16 only
  CHECK_EQ(r.probe->rows_seen.load(), (1 << 1) | (1 << 2) | (1 << 4) | (1 << 8) | (1 << 16));
  CHECK(r.clean());
}

TEST(core_row_bucket_is_clamped_to_the_batch) {
  CHECK_EQ(StepCore::row_bucket(1, 16), 1);
  CHECK_EQ(StepCore::row_bucket(3, 16), 4);
  CHECK_EQ(StepCore::row_bucket(9, 16), 16);
  CHECK_EQ(StepCore::row_bucket(9, 12), 12);
  CHECK_EQ(StepCore::row_bucket(5, 5), 5);
  Rig r(FakeModelConfig(), core_options(6, 5));
  std::vector<std::unique_ptr<Seq>> all;
  std::vector<Seq*> q;
  for (int i = 0; i < 5; ++i) {
    all.push_back(std::make_unique<Seq>(r, 100, ids(10, i)));
    q.push_back(all.back().get());
  }
  for (int k = 0; k < 8; ++k) decode(r, q);
  CHECK(r.clean());
}

// Rows 3 of a 4-row bucket is inactive, and so is every slot that is not in the batch: not a byte of theirs changes.
TEST(core_inactive_rows_and_other_slots_are_untouched) {
  FakeModelConfig c;
  c.fixed_bytes = 64;
  Rig r(c, core_options(8, 4));
  Seq canary(r, 200, ids(50, 9));
  Seq a(r, 200, ids(20)), b(r, 200, ids(21, 1)), d(r, 200, ids(22, 2));
  decode(r, {&canary});  // it was in a batch before
  CHECK_OK(r.core->stream().synchronize());
  const std::vector<uint8_t> kv = r.kv_bytes(canary.id);
  const Hist hist = canary.hist;
  for (int i = 0; i < 40; ++i) decode(r, {&a, &b, &d});
  CHECK_OK(r.core->stream().synchronize());
  CHECK(r.kv_bytes(canary.id) == kv);
  decode(r, {&canary});  // its last token, position, sampler and fixed state are as they were (checked by the oracle)
  CHECK_EQ(canary.hist.size(), hist.size() + 1);
  CHECK(r.clean());
}

TEST(core_bad_batches_change_nothing) {
  Rig r(FakeModelConfig(), core_options(4, 2));
  Seq a(r, 24, ids(20)), b(r, 100, ids(20, 1)), d(r, 100, ids(20, 2));
  StepTokens t;
  CHECK(!r.core->decode({}, {}, &t).is_ok());
  CHECK(!r.core->decode({a.id, b.id, d.id}, {}, &t).is_ok());  // more than max_batch
  CHECK(!r.core->decode({a.id, a.id}, {}, &t).is_ok());
  CHECK(!r.core->decode({a.id, 3}, {}, &t).is_ok());           // not in use
  CHECK(!r.core->decode({a.id, -1}, {}, &t).is_ok());
  CHECK(!r.core->decode({a.id}, {true, false}, &t).is_ok());
  const Hist p = ids(5);
  CHECK(r.core->prefill(a.id, p.data(), 5, false, &t).code() == StatusCode::kOutOfRange);  // past the cap
  CHECK(!r.core->prefill(a.id, p.data(), 0, false, &t).is_ok());
  CHECK(!r.core->prefill(3, p.data(), 5, false, &t).is_ok());
  for (int i = 0; i < 4; ++i) decode(r, {&a, &b});
  CHECK(r.core->decode({a.id, b.id}, {}, &t).code() == StatusCode::kOutOfRange);  // a is at its cap
  decode(r, {&b, &d});  // b is not harmed
  CHECK(r.clean());
}

// ---- the read: one pinned copy -----------------------------------------------------------

TEST(core_one_pinned_copy_per_step) {
  Rig r;
  std::vector<std::unique_ptr<Seq>> all;
  std::vector<Seq*> q;
  for (int i = 0; i < 16; ++i) {
    const uint64_t async = r.dev->count(Op::kCopyToHostAsync), sync = r.dev->count(Op::kCopyToHost), bytes = r.dev->bytes_to_host();
    all.push_back(std::make_unique<Seq>(r, 300, ids(150, i)));  // three chunks
    CHECK_EQ(r.dev->count(Op::kCopyToHostAsync) - async, 1u);
    CHECK_EQ(r.dev->count(Op::kCopyToHost) - sync, 0u);
    CHECK_EQ(r.dev->bytes_to_host() - bytes, 16u * 8u);  // ids and error words of every slot
    q.push_back(all.back().get());
  }
  for (size_t n : {size_t{1}, size_t{7}, size_t{16}}) {
    const std::vector<Seq*> rows(q.begin(), q.begin() + static_cast<long>(n));
    decode(r, rows);
    const uint64_t async = r.dev->count(Op::kCopyToHostAsync), sync = r.dev->count(Op::kCopyToHost), bytes = r.dev->bytes_to_host();
    decode(r, rows);
    CHECK_EQ(r.dev->count(Op::kCopyToHostAsync) - async, 1u);
    CHECK_EQ(r.dev->count(Op::kCopyToHost) - sync, 0u);
    CHECK_EQ(r.dev->bytes_to_host() - bytes, 16u * 8u);
  }
  CHECK(r.clean());  // also: never to pageable memory
}

// In a stable batch a step is one graph launch, one copy and one wait.
TEST(core_stable_batch_step_is_minimal) {
  Rig r;
  Seq a(r, 300, ids(10)), b(r, 300, ids(10, 1));
  decode(r, {&a, &b});
  uint64_t before[static_cast<int>(Op::kCount)];
  for (int i = 0; i < static_cast<int>(Op::kCount); ++i) before[i] = r.dev->count(static_cast<Op>(i));
  for (int i = 0; i < 10; ++i) decode(r, {&a, &b});
  auto d = [&](Op o) { return r.dev->count(o) - before[static_cast<int>(o)]; };
  CHECK_EQ(d(Op::kGraphLaunch), 10u);
  CHECK_EQ(d(Op::kCopyToHostAsync), 10u);
  CHECK_EQ(d(Op::kSynchronize), 10u);
  CHECK_EQ(d(Op::kKernel), 0u);
  CHECK_EQ(d(Op::kCopyToDeviceAsync), 0u);
  CHECK_EQ(d(Op::kCopyToDevice), 0u);
  CHECK_EQ(d(Op::kAlloc), 0u);
}

TEST(core_logits_only_for_rows_that_ask) {
  Rig r;
  Seq a(r, 100, ids(10)), b(r, 100, ids(10, 1));
  const uint64_t sync = r.dev->count(Op::kCopyToHost);
  StepTokens t;
  CHECK_OK(r.core->decode({a.id, b.id}, {false, true}, &t));
  CHECK_EQ(r.dev->count(Op::kCopyToHost) - sync, 1u);
  CHECK(t.logits[0].empty());
  REQUIRE(t.logits[1].size() == 1000u);
  CHECK_EQ(t.logits[1][static_cast<size_t>(t.ids[1])], 20.0f);
  CHECK(r.clean());
}

// ---- stream recycle ----------------------------------------------------------------------------

TEST(core_stream_recycled_every_n_reads_and_graphs_survive) {
  CoreOptions o;
  o.stream_recycle = 10;
  Rig r(FakeModelConfig(), o);
  Seq a(r, 300, ids(10));  // read 1
  decode(r, {&a});
  void* h = r.core->stream().native_handle();
  const uint64_t captures = r.dev->count(Op::kBeginCapture);
  for (int i = 0; i < 7; ++i) decode(r, {&a});
  CHECK_EQ(r.core->recycles(), 0u);
  CHECK(r.core->stream().native_handle() == h);
  decode(r, {&a});  // read 10
  CHECK_EQ(r.core->recycles(), 1u);
  CHECK(r.core->stream().native_handle() != h);
  for (int i = 0; i < 25; ++i) decode(r, {&a});
  CHECK_EQ(r.core->recycles(), 3u);
  CHECK_EQ(r.dev->count(Op::kRecycle), 3u);
  CHECK_EQ(r.dev->count(Op::kBeginCapture), captures);  // the same graphs
  CHECK(r.clean());
}

TEST(core_stream_recycle_zero_is_never) {
  CoreOptions o;
  o.stream_recycle = 0;
  Rig r(FakeModelConfig(), o);
  Seq a(r, 600, ids(10));
  for (int i = 0; i < 500; ++i) decode(r, {&a});
  CHECK_EQ(r.dev->count(Op::kRecycle), 0u);
}

TEST(core_stream_recycle_environment_and_default) {
  auto make = [](const char* env) {
    if (env)
      setenv("TWOSTROKE_STREAM_RECYCLE", env, 1);
    else
      unsetenv("TWOSTROKE_STREAM_RECYCLE");
    auto d = backend::host::create_host_device(host_options());
    FakeModelConfig c;
    c.max_context = 70000;
    c.kv = lm::kv_layout(lm::KvType::kFp16, 1, 1, 4).value();
    auto probe = std::make_shared<FakeProbe>();
    auto core = std::move(StepCore::create(*d, fake_model(c, probe), CoreOptions())).value();
    unsetenv("TWOSTROKE_STREAM_RECYCLE");
    const int s = *core->add_sequence(64);
    StepTokens t;
    const int32_t id = 100;
    uint64_t reads = 0;
    // One prefilled id a time keeps the history short: 60 reads, then a new sequence.
    int seq = s;
    auto run = [&](uint64_t n) {
      for (; reads < n; ++reads) {
        if (core->npast(seq) >= 60) {
          (void)core->remove_sequence(seq);
          seq = *core->add_sequence(64);
        }
        REQUIRE_OK(core->prefill(seq, &id, 1, false, &t));
      }
    };
    run(4);
    const uint64_t early = core->recycles();
    if (env) return early;
    run(32767);
    CHECK_EQ(core->recycles(), 0u);
    run(32768);
    return core->recycles();
  };
  CHECK_EQ(make("2"), 2u);
  CHECK_EQ(make("0"), 0u);
  CHECK_EQ(make(nullptr), 1u);  // 32,768
}

TEST(core_failed_recycle_keeps_the_step) {
  set_log_sink([](LogLevel, const std::string&) {});
  CoreOptions o;
  o.stream_recycle = 2;
  Rig r(FakeModelConfig(), o);
  Seq a(r, 100, ids(10));
  r.dev->fail(Op::kRecycle);
  decode(r, {&a});  // its tokens are good
  decode(r, {&a});
  decode(r, {&a});
  CHECK_EQ(r.core->recycles(), 1u);
  set_log_sink(nullptr);
  CHECK(r.clean());
}

// ---- graphs ---------------------------------------------------------------------------------------

TEST(core_kv_bucket_is_clamped_to_the_context) {
  CHECK_EQ(StepCore::kv_bucket(1, 40960), 64);
  CHECK_EQ(StepCore::kv_bucket(64, 40960), 64);
  CHECK_EQ(StepCore::kv_bucket(65, 40960), 128);
  CHECK_EQ(StepCore::kv_bucket(32768, 40960), 32768);
  CHECK_EQ(StepCore::kv_bucket(32769, 40960), 40960);  // not 65,536
  CHECK_EQ(StepCore::kv_bucket(40960, 40960), 40960);
  CHECK_EQ(StepCore::kv_bucket(1, 40), 40);
  CHECK_EQ(StepCore::kv_bucket(262144, 262144), 262144);
  // and in a run: 700 positions, buckets 64 .. 512, 700
  FakeModelConfig c;
  c.max_context = 700;
  Rig r(c);
  Seq a(r, 700, ids(500));
  for (int i = 0; i < 200; ++i) decode(r, {&a});
  CHECK_EQ(r.probe->max_kv_len.load(), 700);
  CHECK_EQ(r.core->graphs(), 2u);  // (1, 512) and (1, 700)
  CHECK(r.clean());
}

TEST(core_graph_cache_one_capture_per_bucket_pair) {
  Rig r;
  Seq a(r, 1000, ids(40)), b(r, 1000, ids(41, 1));
  for (int i = 0; i < 300; ++i) {
    decode(r, {&a});
    decode(r, {&a, &b});
  }
  // one row: lengths 41..640 (64 .. 1024: 5 buckets); two rows the same
  CHECK_EQ(r.core->graphs(), 10u);
  CHECK_EQ(r.dev->count(Op::kBeginCapture), 10u);
  CHECK_EQ(r.dev->count(Op::kGraphLaunch), 600u);
  CHECK(r.clean());
}

TEST(core_warm_graphs_captures_everything_up_to_a_length) {
  FakeModelConfig c;
  c.max_context = 700;
  Rig r(c, core_options(16, 12));
  CHECK_OK(r.core->warm_graphs(100000));
  CHECK_EQ(r.core->graphs(), 5u * 5u);  // rows 1 2 4 8 12; lengths 64 128 256 512 700
  const uint64_t captures = r.dev->count(Op::kBeginCapture);
  std::vector<std::unique_ptr<Seq>> all;
  std::vector<Seq*> q;
  for (int i = 0; i < 9; ++i) {
    all.push_back(std::make_unique<Seq>(r, 700, ids(60 * i + 5, i)));
    q.push_back(all.back().get());
  }
  for (int i = 0; i < 20; ++i) decode(r, q);
  CHECK_EQ(r.dev->count(Op::kBeginCapture), captures);
  auto nodes = r.core->decode_graph_nodes(1, 10);
  CHECK_OK(nodes.status());
  CHECK_EQ(*nodes, 4u);  // layers, head, sample, step end
  // a smaller warm
  Rig s(c, core_options(3, 16));
  CHECK_OK(s.core->warm_graphs(65));
  CHECK_EQ(s.core->graphs(), 3u * 2u);  // rows 1 2 4; 64 128
  CHECK(r.clean());
}

// Capturing, replaying, adding and removing sequences allocate no device and no pinned memory.
TEST(core_allocates_nothing_after_create) {
  FakeModelConfig c;
  c.fixed_bytes = 100;
  Rig r(c);
  const size_t n = r.dev->allocations().size();
  for (int round = 0; round < 3; ++round) {
    Seq a(r, 1000, ids(300)), b(r, 400, ids(10, 1));
    std::vector<uint32_t> mask(static_cast<size_t>(r.core->model().sampler->mask_words()), ~0u);
    CHECK_OK(r.core->set_masks({mask.data(), nullptr}));
    for (int i = 0; i < 300; ++i) decode(r, {&a, &b});
    CHECK_OK(r.core->remove_sequence(a.id));
    CHECK_OK(r.core->remove_sequence(b.id));
  }
  CHECK_EQ(r.dev->allocations().size(), n);
  CHECK(r.clean());  // also: none was tried during a capture
}

// A launcher that fails in a capture: the stream leaves the capture, the next step works.
TEST(core_failed_capture) {
  FakeModelConfig c;
  auto bad = std::make_shared<bool>(false);
  c.forward_status = [bad] { return *bad ? device_error("launch failed") : Status::ok(); };
  Rig r(c);
  Seq a(r, 100, ids(10)), b(r, 100, ids(11, 1));
  *bad = true;
  StepTokens t;
  CHECK(r.core->decode({a.id}, {}, &t).code() == StatusCode::kDeviceError);
  *bad = false;
  CHECK_EQ(r.core->graphs(), 0u);
  decode(r, {&b});
  r.dev->fail(Op::kBeginCapture);
  Seq d(r, 100, ids(12, 2));
  CHECK(!r.core->decode({d.id, b.id}, {}, &t).is_ok());
  Seq e(r, 100, ids(12, 3));
  r.dev->fail(Op::kEndCapture);
  Seq f(r, 100, ids(12, 4));
  CHECK(!r.core->decode({e.id, f.id}, {}, &t).is_ok());
  Seq g(r, 100, ids(12, 5)), h(r, 100, ids(12, 6));
  decode(r, {&g, &h});
  CHECK(r.clean());
}

// ---- slots ----------------------------------------------------------------------------------------

TEST(core_add_sequence_limits) {
  Rig r(FakeModelConfig(), core_options(2, 2));
  CHECK(r.core->add_sequence(0).status().code() == StatusCode::kInvalidArgument);
  CHECK(r.core->add_sequence(1025).status().code() == StatusCode::kInvalidArgument);
  CHECK(r.core->add_sequence(10).is_ok());
  CHECK(r.core->add_sequence(10).is_ok());
  CHECK(r.core->add_sequence(10).status().code() == StatusCode::kResourceExhausted);
  CHECK_OK(r.core->remove_sequence(0));
  CHECK(!r.core->remove_sequence(0).is_ok());
  CHECK_EQ(*r.core->add_sequence(10), 0);
  // KV blocks: 3 layers x 64 blocks a full sequence
  CoreOptions o = core_options(4, 2);
  o.kv_gb = 100 * 512 / 1e9;
  FakeModelConfig c;
  c.kv = lm::kv_layout(lm::KvType::kFp16, 3, 2, 4).value();
  REQUIRE(c.kv.block_bytes == 512u);
  Rig s(c, o);
  CHECK_EQ(s.core->kv().blocks_total(), 100);
  CHECK(s.core->add_sequence(1024).status().code() == StatusCode::kResourceExhausted);
  CHECK(s.core->add_sequence(512).is_ok());  // 96
  CHECK(s.core->add_sequence(32).status().code() == StatusCode::kResourceExhausted);
  CHECK(s.core->add_sequence(16).is_ok());
  CHECK_EQ(s.core->kv().blocks_free(), 1);
}

// A new user of a slot sees nothing of the last one: error word, sampler history, fixed state, KV table, parameters.
TEST(core_slot_reuse_is_clean) {
  FakeModelConfig c;
  c.fixed_bytes = 32;
  c.device_error = [](const Hist& h) { return h[0] == 999 && h.size() >= 12 ? uint32_t{model::kErrNonFinite} : 0u; };
  Rig r(c, core_options(1, 1));
  for (int round = 0; round < 3; ++round) {
    auto s = r.core->add_sequence(200);
    REQUIRE_OK(s.status());
    CHECK_EQ(*s, 0);
    lm::SampleParams p;
    p.temperature = 0.7f;
    p.seed = 42;
    p.repetition_penalty = 1.2f;
    p.ban = true;
    CHECK_OK(r.core->set_params(0, p));
    Hist bad = ids(20);
    bad[0] = 999;
    StepTokens t;
    CHECK_OK(r.core->prefill(0, bad.data(), 20, false, &t));
    CHECK_EQ(t.errors[0], uint32_t{model::kErrNonFinite});
    for (int i = 0; i < 5; ++i) CHECK_OK(r.core->decode({0}, {}, &t));
    CHECK_EQ(t.errors[0], uint32_t{model::kErrNonFinite});  // sticky
    CHECK_OK(r.core->remove_sequence(0));

    Seq a(r, 100, ids(30, round));  // greedy again, error 0, the oracle's ids
    CHECK_EQ(a.id, 0);
    for (int i = 0; i < 10; ++i) decode(r, {&a});
    CHECK_OK(r.core->remove_sequence(0));

    // the random position starts at 0 again
    auto u = r.core->add_sequence(100);
    p.repetition_penalty = 1.0f;
    p.ban = false;
    CHECK_OK(r.core->set_params(*u, p));
    Hist h = ids(10, 3);
    CHECK_OK(r.core->prefill(*u, h.data(), 10, false, &t));
    CHECK_EQ(t.ids[0], fake_token(h, r.cfg, 0.7f, 42, 0));
    h.push_back(t.ids[0]);
    CHECK_OK(r.core->decode({*u}, {}, &t));
    CHECK_EQ(t.ids[0], fake_token(h, r.cfg, 0.7f, 42, 1));
    CHECK_OK(r.core->remove_sequence(*u));
  }
  CHECK_EQ(r.core->kv().blocks_free(), r.core->kv().blocks_total());
  CHECK(r.clean());
}

// The last token of a slot's former user is never fed for its next one.
TEST(core_no_decode_before_a_sample) {
  Rig r(FakeModelConfig(), core_options(1, 1));
  Seq a(r, 100, ids(30));
  decode(r, {&a});
  CHECK_OK(r.core->remove_sequence(a.id));
  auto s = r.core->add_sequence(100);
  StepTokens t;
  CHECK(!r.core->decode({*s}, {}, &t).is_ok());
  const Hist p = ids(5);
  CHECK_OK(r.core->prefill(*s, p.data(), 5, false, nullptr));
  CHECK(!r.core->decode({*s}, {}, &t).is_ok());
}

// Every step of an admission can fail; nothing is left behind.
TEST(core_failed_admission_leaks_nothing) {
  FakeModelConfig c;
  c.fixed_bytes = 32;
  Rig r(c, core_options(2, 2));
  const int blocks = r.core->kv().blocks_free();
  for (Op op : {Op::kCopyToDevice, Op::kFillAsync, Op::kKernel}) {
    for (uint64_t nth = 1; nth <= 3; ++nth) {
      r.dev->fail(op, nth);
      auto s = r.core->add_sequence(100);
      r.dev->fail(op, 1, 0);  // not reached: take it back
      if (s.is_ok()) {
        CHECK_OK(r.core->remove_sequence(*s));
      } else {
        CHECK(!r.core->in_use(0));
      }
      CHECK_EQ(r.core->kv().blocks_free(), blocks);
      Seq a(r, 100, ids(20));
      CHECK_EQ(a.id, 0);
      decode(r, {&a});
      CHECK_OK(r.core->remove_sequence(0));
    }
  }
  CHECK(r.clean());
}

TEST(core_thousand_sequences_leak_nothing) {
  FakeModelConfig c;
  c.fixed_bytes = 16;
  Rig r(c);
  std::vector<std::unique_ptr<Seq>> live;
  const size_t buffers = r.dev->live_buffers();
  for (int i = 0; i < 1000; ++i) {
    if (live.size() == 16) {
      const size_t k = static_cast<size_t>(i * 7) % 16;
      CHECK_OK(r.core->remove_sequence(live[k]->id));
      live.erase(live.begin() + static_cast<long>(k));
    }
    live.push_back(std::make_unique<Seq>(r, 20 + i % 200, ids(1 + i % 19, i)));
    if (i % 5 == 0) {
      std::vector<Seq*> q;
      for (auto& s : live)
        if (s->hist.size() < 20) q.push_back(s.get());
      if (!q.empty()) decode(r, q);
    }
  }
  for (auto& s : live) CHECK_OK(r.core->remove_sequence(s->id));
  CHECK_EQ(r.core->kv().blocks_free(), r.core->kv().blocks_total());
  CHECK_EQ(r.dev->live_buffers(), buffers);
  CHECK(r.clean());
}

// ---- state kinds ----------------------------------------------------------------------------------

TEST(core_fixed_state_is_allocated_before_the_pool) {
  FakeModelConfig c;
  c.fixed_bytes = 12345;
  Rig r(c);
  const auto a = r.dev->allocations();
  REQUIRE(!a.empty());
  size_t fixed = a.size(), scratch_last = 0, pool = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i].bytes == 16u * ((12345 + 255) / 256 * 256)) fixed = i;
    if (a[i].data == r.core->kv().view().pool) pool = i;
    else if (a[i].kind == backend::MemoryKind::kDevice) scratch_last = i;
  }
  CHECK(fixed < pool);
  CHECK(scratch_last < pool);
  CHECK_EQ(pool, a.size() - 1);  // the pool gets what everything else left
  CHECK(!r.core->can_truncate());
}

// The automatic pool is sized after the fixed state took its bytes.
TEST(core_pool_is_what_the_fixed_state_leaves) {
  auto total = [](size_t fixed) {
    backend::host::HostOptions h = host_options();
    h.total_memory = size_t{40} << 20;
    FakeModelConfig c;
    c.max_context = 65536;
    c.fixed_bytes = fixed;
    CoreOptions o;
    o.kv_margin = size_t{1} << 20;
    Rig r(c, o, h);
    return r.core->kv().blocks_total();
  };
  const int without = total(0), with = total(size_t{1} << 20);  // 16 slots of 1 MiB
  CHECK_EQ(without - with, (16 << 20) / 512);
}

TEST(core_fixed_state_is_cleared_on_admission) {
  FakeModelConfig c;
  c.fixed_bytes = 16;
  Rig r(c, core_options(2, 2));
  for (int round = 0; round < 4; ++round) {
    Seq a(r, 100, ids(20 + round, round));  // the fake checks count and hash against the KV history
    for (int i = 0; i < 5; ++i) decode(r, {&a});
    CHECK_OK(r.core->remove_sequence(a.id));
  }
  CHECK(r.clean());
}

TEST(core_pure_recurrent_model_needs_no_pool) {
  FakeModelConfig c;
  c.no_kv = true;
  c.fixed_bytes = 16;
  Rig r(c, core_options(3, 2));
  CHECK_EQ(r.core->kv().blocks_total(), 0);
  CHECK_EQ(r.core->kv().blocks_for_cap(1000), 0);
  auto s = r.core->add_sequence(1000);
  REQUIRE_OK(s.status());
  StepTokens t;
  Hist h = ids(30);
  CHECK_OK(r.core->prefill(*s, h.data(), 30, false, &t));
  for (int i = 0; i < 20; ++i) {
    CHECK_EQ(t.ids[0], fake_token(h, r.cfg));
    h.push_back(t.ids[0]);
    CHECK_OK(r.core->decode({*s}, {}, &t));
  }
  CHECK(r.clean());
}

TEST(core_pure_kv_model_can_truncate) {
  Rig r;
  CHECK(r.core->can_truncate());
}

// Another KV type: other bytes, scales inside the block. The core is the same code.
TEST(core_second_kv_codec_needs_no_core_change) {
  FakeModelConfig c;
  c.kv = test_layout8(5, 3, 8);
  Rig r(c);
  CHECK_EQ(r.core->kv().layout().format, std::string("test8"));
  CHECK_EQ(r.core->kv().view().block_bytes, lm::kv_align_block(2 * 3 * 16 * 12));
  Seq a(r, 300, ids(100)), b(r, 300, ids(50, 1));
  for (int i = 0; i < 100; ++i) decode(r, {&a, &b});
  CHECK(r.clean());
}

// ---- errors ---------------------------------------------------------------------------------------

TEST(core_device_error_is_per_sequence_and_sticky) {
  FakeModelConfig c;
  c.device_error = [](const Hist& h) { return h[0] == 999 && h.size() == 13 ? uint32_t{model::kErrNonFinite} : 0u; };
  Rig r(c);
  Hist p = ids(10, 1);
  p[0] = 999;
  Seq a(r, 100, ids(10)), b(r, 100, p), d(r, 100, ids(10, 2));
  for (int step = 1; step <= 6; ++step) {
    StepTokens t;
    CHECK_OK(r.core->decode({a.id, b.id, d.id}, {}, &t));  // the call succeeds
    CHECK_EQ(t.errors[0], 0u);
    CHECK_EQ(t.errors[1], step >= 3 ? uint32_t{model::kErrNonFinite} : 0u);
    CHECK_EQ(t.errors[2], 0u);
    for (Seq* s : {&a, &b, &d}) s->hist.push_back(s->last);
    a.last = t.ids[0], b.last = t.ids[1], d.last = t.ids[2];
    CHECK_EQ(a.last, fake_token(a.hist, r.cfg));
    CHECK_EQ(d.last, fake_token(d.hist, r.cfg));
  }
}

// An error in an early slice comes with the slice that samples.
TEST(core_device_error_in_an_early_prefill_chunk) {
  FakeModelConfig c;
  c.prefill_chunk = 16;
  c.device_error = [](const Hist& h) { return h.size() == 32 ? uint32_t{model::kErrPastCap} : 0u; };
  Rig r(c);
  auto s = r.core->add_sequence(200);
  const Hist p = ids(100);
  StepTokens t;
  CHECK_OK(r.core->prefill(*s, p.data(), 60, false, nullptr));
  CHECK_OK(r.core->prefill(*s, p.data() + 60, 40, false, &t));
  CHECK_EQ(t.errors[0], uint32_t{model::kErrPastCap});
}

TEST(core_bad_token_sets_the_bit) {
  Rig r;
  auto s = r.core->add_sequence(100);
  const Hist p = {100, 5000, 101};
  StepTokens t;
  CHECK_OK(r.core->prefill(*s, p.data(), 3, false, &t));
  CHECK_EQ(t.errors[0], uint32_t{model::kErrBadToken});
}

// A step that fails leaves its rows unusable, and only them, until they are removed.
TEST(core_failed_step_drops_its_sequences) {
  for (Op op : {Op::kGraphLaunch, Op::kCopyToHostAsync}) {
    Rig r;
    Seq a(r, 100, ids(10)), b(r, 100, ids(11, 1)), d(r, 100, ids(12, 2));
    decode(r, {&a, &b});
    r.dev->fail(op);
    StepTokens t;
    CHECK(r.core->decode({a.id, b.id}, {}, &t).code() == StatusCode::kDeviceError);
    CHECK(r.core->decode({a.id}, {}, &t).code() == StatusCode::kInternal);
    CHECK(r.core->decode({b.id}, {}, &t).code() == StatusCode::kInternal);
    const Hist p = ids(3);
    CHECK(!r.core->prefill(a.id, p.data(), 3, false, &t).is_ok());
    decode(r, {&d});  // another sequence goes on
    CHECK_OK(r.core->remove_sequence(a.id));
    CHECK_OK(r.core->remove_sequence(b.id));
    Seq e(r, 100, ids(20, 3)), f(r, 100, ids(21, 4));  // the same slots, clean
    CHECK_EQ(e.id, a.id);
    for (int i = 0; i < 10; ++i) decode(r, {&e, &d, &f});
    CHECK_EQ(r.core->kv().blocks_free(), r.core->kv().blocks_total() - 3 * r.core->kv().blocks_for_cap(100));
    CHECK(r.clean());
  }
}

TEST(core_failed_prefill_drops_the_sequence) {
  FakeModelConfig c;
  auto bad = std::make_shared<bool>(false);
  c.forward_status = [bad] { return *bad ? device_error("launch failed") : Status::ok(); };
  Rig r(c);
  Seq a(r, 100, ids(10));
  auto s = r.core->add_sequence(200);
  const Hist p = ids(100);
  StepTokens t;
  CHECK_OK(r.core->prefill(*s, p.data(), 50, false, nullptr));
  *bad = true;
  CHECK(!r.core->prefill(*s, p.data() + 50, 50, false, &t).is_ok());
  *bad = false;
  CHECK(r.core->prefill(*s, p.data() + 50, 50, false, &t).code() == StatusCode::kInternal);
  decode(r, {&a});
  CHECK_OK(r.core->remove_sequence(*s));
  Seq b(r, 200, p);
  CHECK_EQ(b.id, *s);
  CHECK(r.clean());
}

// Queued work that fails shows at the synchronize. Then nothing can be trusted: no sequence continues, none is
// admitted, and nothing hangs or leaks on the host's side.
TEST(core_lost_device_refuses_work) {
  std::vector<std::string> errors;
  set_log_sink([&](LogLevel l, const std::string& s) {
    if (l == LogLevel::kError) errors.push_back(s);
  });
  Rig r;
  Seq a(r, 100, ids(10)), b(r, 100, ids(10, 1));
  decode(r, {&a});
  r.dev->fail(Op::kExec, 3);
  StepTokens t;
  CHECK(r.core->decode({a.id}, {}, &t).code() == StatusCode::kDeviceError);
  CHECK(r.core->decode({b.id}, {}, &t).code() == StatusCode::kDeviceError);
  CHECK(r.core->add_sequence(10).status().code() == StatusCode::kDeviceError);
  const Hist p = ids(3);
  CHECK(r.core->prefill(b.id, p.data(), 3, false, &t).code() == StatusCode::kDeviceError);
  CHECK(r.core->warm_graphs(100).code() == StatusCode::kDeviceError);
  CHECK(!r.core->remove_sequence(a.id).is_ok());  // reported, but done
  CHECK(!r.core->in_use(a.id));
  CHECK(!r.core->remove_sequence(b.id).is_ok());
  CHECK_EQ(r.core->kv().blocks_free(), r.core->kv().blocks_total());
  set_log_sink(nullptr);
  CHECK_EQ(errors.size(), 1u);  // one line, without request data
}

// ---- parameters and masks ---------------------------------------------------------------------------

TEST(core_params_change_in_a_running_batch) {
  Rig r;
  Seq a(r, 100, ids(10)), b(r, 100, ids(10, 1));
  decode(r, {&a, &b});
  lm::SampleParams p;
  p.temperature = 1.0f;
  p.seed = 5;
  CHECK_OK(r.core->set_params(b.id, p));
  StepTokens t;
  CHECK_OK(r.core->decode({a.id, b.id}, {}, &t));
  a.hist.push_back(a.last);
  b.hist.push_back(b.last);
  CHECK_EQ(t.ids[0], fake_token(a.hist, r.cfg));
  CHECK_EQ(t.ids[1], fake_token(b.hist, r.cfg, 1.0f, 5, 2));
}

TEST(core_masks_follow_the_rows) {
  Rig r;
  Seq a(r, 100, ids(10)), b(r, 100, ids(10, 1));
  const size_t words = static_cast<size_t>(r.core->model().sampler->mask_words());
  CHECK_EQ(words, (1000u + 31) / 32);
  std::vector<uint32_t> ma(words, 0), mb(words, 0);
  lm::SampleParams p;
  p.use_mask = true;
  CHECK_OK(r.core->set_params(a.id, p));
  CHECK_OK(r.core->set_params(b.id, p));
  StepTokens t;
  for (int i = 0; i < 8; ++i) {
    std::fill(ma.begin(), ma.end(), 0u);
    std::fill(mb.begin(), mb.end(), 0u);
    ma[static_cast<size_t>(i)] = 1u << i;
    mb[static_cast<size_t>(i + 9)] = 1u << (31 - i);
    CHECK_OK(r.core->set_masks({ma.data(), mb.data()}));
    CHECK_OK(r.core->decode({a.id, b.id}, {}, &t));
    CHECK_EQ(t.ids[0], i * 32 + i);
    CHECK_EQ(t.ids[1], (i + 9) * 32 + 31 - i);
  }
  // a second upload before the step: the pinned rows of the first may still be in flight
  CHECK_OK(r.core->set_masks({ma.data(), mb.data()}));
  // rows swapped: a mask belongs to the row position
  CHECK_OK(r.core->set_masks({mb.data(), ma.data()}));
  CHECK_OK(r.core->decode({b.id, a.id}, {}, &t));
  CHECK_EQ(t.ids[0], 16 * 32 + 24);
  CHECK_EQ(t.ids[1], 7 * 32 + 7);
  // the prefill's sample reads row 0
  auto s = r.core->add_sequence(50);
  CHECK_OK(r.core->set_params(*s, p));
  CHECK_OK(r.core->set_masks({ma.data()}));
  const Hist h = ids(10, 3);
  CHECK_OK(r.core->prefill(*s, h.data(), 10, false, &t));
  CHECK_EQ(t.ids[0], 7 * 32 + 7);
  // an empty mask: id 0 and the error bit
  std::fill(ma.begin(), ma.end(), 0u);
  CHECK_OK(r.core->set_masks({ma.data()}));
  CHECK_OK(r.core->decode({*s}, {}, &t));
  CHECK_EQ(t.ids[0], 0);
  CHECK_EQ(t.errors[0], uint32_t{model::kErrNonFinite});
  std::vector<const uint32_t*> many(17, ma.data());
  CHECK(!r.core->set_masks(many).is_ok());
  CHECK(r.clean());
}

// The repetition penalty sees every prompt id, however the prompt is cut.
TEST(core_prompt_history_for_penalties_is_slice_free) {
  Rig r;
  lm::SampleParams p;
  p.repetition_penalty = 1.1f;
  const Hist h = ids(200);
  std::vector<int32_t> got;
  for (int cut : {200, 100, 33}) {
    auto s = r.core->add_sequence(300);
    CHECK_OK(r.core->set_params(*s, p));
    StepTokens t;
    for (int i = 0; i < 200; i += cut) {
      const int n = std::min(cut, 200 - i);
      CHECK_OK(r.core->prefill(*s, h.data() + i, n, false, i + n == 200 ? &t : nullptr));
    }
    got.push_back(t.ids[0]);
  }
  CHECK_EQ(got[0], got[1]);
  CHECK_EQ(got[0], got[2]);
  CHECK_NE(got[0], fake_token(h, r.cfg));
}

// ---- creation -------------------------------------------------------------------------------------

TEST(core_create_refusals) {
  auto d = backend::host::create_host_device(host_options());
  auto probe = std::make_shared<FakeProbe>();
  auto make = [&](CoreOptions o, FakeModelConfig c = FakeModelConfig()) { return StepCore::create(*d, fake_model(c, probe), o).status(); };
  CoreOptions o;
  o.max_batch = 17;
  CHECK(!make(o).is_ok());
  o = CoreOptions();
  o.max_context = 1025;  // above the model's own
  CHECK(make(o).code() == StatusCode::kInvalidArgument);
  o = CoreOptions();
  o.max_seqs = 0;
  CHECK(!make(o).is_ok());
  o = CoreOptions();
  o.kv_gb = -1;
  CHECK(!make(o).is_ok());
  o.kv_gb = 100;  // more than the device has
  CHECK(make(o).code() == StatusCode::kResourceExhausted);
  FakeModelConfig c;
  c.sample_rows = 2000;  // more than the embedding
  CHECK(!make(CoreOptions(), c).is_ok());
  lm::LmModel none;
  none.max_context = 10;
  CHECK(!StepCore::create(*d, std::move(none), CoreOptions()).is_ok());
  CHECK_EQ(d->live_buffers(), 0u);
  CHECK_EQ(d->violations(), 0u);
}

// Any allocation, copy, fill or wait of create() may fail: an error, and no memory kept.
TEST(core_create_survives_every_failure) {
  set_log_sink([](LogLevel, const std::string&) {});
  FakeModelConfig c;
  c.fixed_bytes = 100;
  for (Op op : {Op::kAlloc, Op::kFillAsync, Op::kCopyToDevice, Op::kSynchronize}) {
    for (uint64_t nth = 1;; ++nth) {
      auto d = backend::host::create_host_device(host_options());
      d->fail(op, nth);
      auto r = StepCore::create(*d, fake_model(c, std::make_shared<FakeProbe>()), CoreOptions());
      const bool ok = r.is_ok();
      { auto drop = std::move(r); }
      CHECK_EQ(d->live_buffers(), 0u);
      CHECK_EQ(d->violations(), 0u);
      if (ok) {
        CHECK(nth > 1);
        break;
      }
      REQUIRE(nth < 100);
    }
  }
  set_log_sink(nullptr);
}

TEST(core_destroyed_with_work_in_flight) {
  auto d = backend::host::create_host_device(host_options());
  {
    auto probe = std::make_shared<FakeProbe>();
    auto core = std::move(StepCore::create(*d, fake_model(FakeModelConfig(), probe), CoreOptions())).value();
    const int s = *core->add_sequence(100);
    StepTokens t;
    const Hist h = ids(10);
    CHECK_OK(core->prefill(s, h.data(), 10, false, &t));
    CHECK_OK(core->decode({s}, {}, &t));
    CHECK_OK(core->start_request(s, {}));  // sampler reset is queued without a history upload
    CHECK(!core->stream().idle());
  }
  CHECK_EQ(d->violations(), 0u);
  CHECK_EQ(d->live_buffers(), 0u);
}

// ---- the row arrays -----------------------------------------------------------------------------------

// Kernels trust the row arrays: a bad one is refused on the host, before any copy or launch.
TEST(core_refuses_bad_row_arrays) {
  struct Case {
    const char* what;
    std::function<void(int32_t* seq, int32_t* tok0, int32_t* ntok)> damage;
    bool decode_only;
  };
  const std::vector<Case> cases = {
      {"token row past the end", [](int32_t*, int32_t* t, int32_t*) { t[0] = 1 << 20; }, false},
      {"negative token row", [](int32_t*, int32_t* t, int32_t*) { t[0] = -1; }, false},
      {"slot outside the table", [](int32_t* q, int32_t*, int32_t*) { q[0] = 16; }, false},
      {"no tokens", [](int32_t*, int32_t*, int32_t* n) { n[0] = 0; }, false},
      {"too many tokens", [](int32_t*, int32_t*, int32_t* n) { n[0] = 1 << 20; }, false},
      {"two rows of one slot", [](int32_t* q, int32_t*, int32_t*) { q[1] = q[0]; }, true},
      {"two rows on one token row", [](int32_t*, int32_t* t, int32_t*) { t[1] = t[0]; }, true},
  };
  for (const Case& c : cases)
    for (bool graphs : {true, false})
      for (bool decode : {true, false}) {
        if (c.decode_only && !decode) continue;
        CoreOptions o = core_options();
        o.graphs = graphs;
        Rig r(FakeModelConfig(), o);
        Seq a(r, 300, ids(20)), b(r, 300, ids(30, 1)), other(r, 300, ids(25, 2));
        const int forwards = r.probe->forwards;
        const uint64_t launches = r.dev->count(Op::kKernel) + r.dev->count(Op::kGraphLaunch) + r.dev->count(Op::kCopyToDeviceAsync);
        r.core->set_rows_hook(c.damage);
        StepTokens out;
        const Hist more = ids(5, 3);
        const Status s = decode ? r.core->decode({a.id, b.id}, {}, &out) : r.core->prefill(a.id, more.data(), 5, false, &out);
        if (s.is_ok()) std::printf("accepted: %s\n", c.what);
        CHECK(!s.is_ok());
        CHECK_EQ(r.probe->forwards.load(), forwards);
        CHECK_EQ(r.dev->count(Op::kKernel) + r.dev->count(Op::kGraphLaunch) + r.dev->count(Op::kCopyToDeviceAsync), launches);
        // the sequence is unusable, the others go on
        r.core->set_rows_hook(nullptr);
        CHECK(!r.core->decode({a.id}, {}, &out).is_ok());
        for (int i = 0; i < 3; ++i) test_lm::decode(r, {&other});
        CHECK(r.clean());
      }
}

// ---- truncation --------------------------------------------------------------------------

// A cut sequence, continued, samples what a cold one does: at block borders, inside blocks, at both ends, again and again.
TEST(core_truncate_equals_cold) {
  Rig r;
  Seq a(r, 600, ids(100));
  for (int i = 0; i < 20; ++i) decode(r, {&a});
  for (int n : {119, 113, 112, 97, 96, 80, 33, 16, 15, 1}) {
    if (n > r.core->npast(a.id)) continue;
    CHECK_OK(r.core->truncate(a.id, n));
    CHECK_EQ(r.core->npast(a.id), n);
    a.hist.resize(static_cast<size_t>(n));
    StepTokens t;
    CHECK(!r.core->decode({a.id}, {}, &t).is_ok());  // its last token is gone
    a.prefill(ids(130 - n % 7, n));                  // checked against the oracle
    for (int i = 0; i < 10; ++i) decode(r, {&a});
  }
  CHECK(r.clean());
}

TEST(core_truncate_next_to_others) {
  Rig r;
  Seq a(r, 300, ids(60)), b(r, 300, ids(61, 1)), c(r, 300, ids(62, 2));
  for (int i = 0; i < 5; ++i) decode(r, {&a, &b, &c});
  CHECK_OK(r.core->truncate(b.id, 30));
  b.hist.resize(30);
  decode(r, {&a, &c});  // the batch with b in it is gone
  b.prefill(ids(40, 5));
  for (int i = 0; i < 20; ++i) decode(r, {&a, &b, &c});
  CHECK(r.clean());
}

// The fed ids are cut too: the next request's penalty history is that of a cold run.
TEST(core_truncate_cuts_the_fed_ids) {
  Rig r;
  lm::SampleParams p;
  p.repetition_penalty = 1.2f;
  const Hist first = ids(100), tail = ids(50, 7);
  Hist full(first.begin(), first.begin() + 40);
  full.insert(full.end(), tail.begin(), tail.end());
  auto cold = r.core->add_sequence(300);
  CHECK_OK(r.core->start_request(*cold, p));
  StepTokens want, got;
  CHECK_OK(r.core->prefill(*cold, full.data(), static_cast<int>(full.size()), false, &want));
  Seq a(r, 300, first);
  for (int i = 0; i < 9; ++i) decode(r, {&a});
  CHECK_OK(r.core->truncate(a.id, 40));
  CHECK_OK(r.core->start_request(a.id, p));
  CHECK_OK(r.core->prefill(a.id, tail.data(), 50, false, &got));
  CHECK_EQ(got.ids[0], want.ids[0]);
  for (int i = 0; i < 10; ++i) {
    CHECK_OK(r.core->decode({*cold}, {}, &want));
    CHECK_OK(r.core->decode({a.id}, {}, &got));
    CHECK_EQ(got.ids[0], want.ids[0]);
  }
  CHECK(r.clean());
}

TEST(core_truncate_refusals) {
  Rig r;
  Seq a(r, 100, ids(50));
  CHECK(r.core->truncate(a.id, 0).code() == StatusCode::kOutOfRange);
  CHECK(r.core->truncate(a.id, 51).code() == StatusCode::kOutOfRange);
  CHECK(!r.core->truncate(3, 1).is_ok());
  decode(r, {&a});  // nothing changed
  const uint64_t syncs = r.dev->count(Op::kSynchronize), copies = r.dev->count(Op::kCopyToDevice);
  CHECK_OK(r.core->truncate(a.id, 51));  // all of it
  CHECK_EQ(r.dev->count(Op::kSynchronize), syncs);
  CHECK_EQ(r.dev->count(Op::kCopyToDevice), copies);
  FakeModelConfig c;
  c.fixed_bytes = 16;
  Rig f(c);
  Seq b(f, 100, ids(50));
  CHECK(f.core->truncate(b.id, 10).code() == StatusCode::kUnimplemented);
  decode(f, {&b});
}
