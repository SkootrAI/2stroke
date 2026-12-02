// The reference files and the scoring: pooled numbers, ties, bars, refusals, small readbacks; a real model when there is one.
#include <cmath>
#include <cstring>

#include "parity/small_model.h"
#include "ref/io.h"

using namespace ts;
using namespace ts::parity;
using namespace ts::test_parity;
using backend::host::Op;

namespace {

struct Set {
  SmallFolder folder;
  Dir golden;
  Set() {
    for (const auto& c : {std::make_pair("a", 30), std::make_pair("b", 9)}) {
      const auto ids = prompt(c.second, c.second);
      write_case(golden, c.first, ids, folder.reference(ids), std::string(c.first) == "b" ? 4 : 0);
    }
  }
};
bool has(const Status& s, const std::string& part) { return !s.is_ok() && s.message().find(part) != std::string::npos; }

}  // namespace

TEST(parity_golden_files) {
  Set s;
  auto g = open_golden_set(s.golden.path);
  REQUIRE_OK(g.status());
  REQUIRE(g->cases.size() == 2u);
  CHECK_EQ(g->vocab, 320);
  CHECK_EQ(g->cases[0].name, "a");
  CHECK_EQ(g->cases[0].positions().size(), 30u);
  CHECK_EQ(g->cases[1].positions().front(), 5);
  CHECK_EQ(g->cases[1].positions().back(), 8);
  CHECK(g->cases[1].piece_of(4) == nullptr);
  CHECK(!g->manifest);
  std::vector<float> row(320);
  CHECK_OK(g->cases[1].pieces[0].logits->read_row(3, row.data()));
  const auto all = s.folder.reference(g->cases[1].ids);
  CHECK(std::memcmp(row.data(), all.data() + 8 * 320, 320 * 4) == 0);
  CHECK(!g->cases[1].pieces[0].logits->read_row(4, row.data()).is_ok());
  CHECK(!open_golden_set(s.golden.path + "/none").is_ok());
  Dir empty;
  CHECK(open_golden_set(empty.path).status().code() == StatusCode::kNotFound);
}

TEST(parity_golden_files_are_checked) {
  const std::vector<float> f(40, 1.0f);
  const std::vector<int32_t> i = {1, 2};
  auto with = [&](const std::string& ids, const std::string& logits) {
    Dir d;
    d.write("x.ids.npy", ids);
    d.write("x.logits.npy", logits);
    return open_golden_set(d.path).status();
  };
  const std::string good_i = npy("<i4", "2,", i.data(), 8), good_f = npy("<f4", "2, 20", f.data(), 160);
  CHECK_OK(with(good_i, good_f));
  CHECK(has(with(good_i, npy("<f8", "2, 20", f.data(), 160)), "<f4"));
  CHECK(has(with(npy("<f4", "2,", i.data(), 8), good_f), "<i4"));
  CHECK(has(with(good_i, npy("<f4", "3, 20", f.data(), 160)), "its shape needs"));
  CHECK(has(with(good_i, npy("<f4", "1, 40", f.data(), 160)), "1 logit rows for 2 ids"));
  CHECK(has(with(good_i, npy("<f4", "2, 2, 10", f.data(), 160)), "shape"));
  CHECK(has(with(good_i, npy("<f4", "0, 20", f.data(), 0)), "shape"));
  CHECK(has(with(good_i, npy("<f4", "99999999999999999999, 20", f.data(), 160)), "shape"));
  CHECK(has(with(good_i, "junk"), "npy") || !with(good_i, "junk").is_ok());
  CHECK(!with(good_i, good_f.substr(0, 40)).is_ok());
  Dir d;
  d.write("x.logits.npy", good_f);  // no ids
  CHECK(!open_golden_set(d.path).is_ok());
}

// Every way of feeding the prompts gives the same score, against a reference that is close.
TEST(parity_scores_all_ways) {
  Set s;
  auto g = open_golden_set(s.golden.path);
  REQUIRE_OK(g.status());
  std::vector<ParityResult> rs;
  for (int mode = 0; mode < 5; ++mode) {
    lm::CoreOptions co;
    if (mode == 1) co.prefill_chunk = 7;
    co.graphs = mode != 3;
    Rig r(s.folder.path, s.folder.create(), co);
    ParityOptions o;
    o.decode = mode >= 2;
    o.batch = mode == 4 ? 3 : 1;
    const uint64_t sync_reads = r.dev->count(Op::kCopyToHost), bytes = r.dev->bytes_to_host();
    auto p = run_parity(*r.core, *r.dev, *g, o, &test_lm::host_score);
    REQUIRE_OK(p.status());
    CHECK_EQ(r.dev->count(Op::kCopyToHost), sync_reads);  // no logits are read back
    const size_t rows = o.decode ? static_cast<size_t>(34 * o.batch) : 34u;
    const size_t steps = o.decode ? 29 + 1 + 8 + 1 : 0;   // each decode step and first id also reads nothing but its scores
    (void)steps;
    CHECK_LE(r.dev->bytes_to_host() - bytes, rows * sizeof(blocks::ScoreRow));
    CHECK_EQ(p->pooled.positions, 34);
    CHECK_EQ(p->bad, 0);
    CHECK_EQ(p->copies_differ, 0);
    CHECK_LT(p->pooled.median_kl, 2e-3);
    CHECK_GE(p->pooled.top1(), 0.9);
    CHECK_GT(p->pooled.top_k, 0.8);
    CHECK_EQ(p->cases[0].positions, 30);
    CHECK_EQ(p->cases[1].positions, 4);
    CHECK(judge(*p, bf16_bar()) == Verdict::kTooFew);  // 34 positions are never a pass
    ParityBar bar = bf16_bar();
    bar.min_positions = 30;
    bar.top1 = 0.9;
    CHECK(judge(*p, bar) == Verdict::kPass);
    CHECK_EQ(r.core->kv().blocks_free(), r.core->kv().blocks_total());
    CHECK_EQ(r.dev->violations(), 0u);
    rs.push_back(*p);
    CHECK_EQ(report(*p, bar, o).size(), 9u);
    CHECK(report_json(*p, bar, o).find("\"verdict\":\"PASS\"") != std::string::npos);
  }
  for (size_t i = 1; i < rs.size(); ++i) {
    CHECK_EQ(rs[i].pooled.agree, rs[0].pooled.agree);
    CHECK_EQ(rs[i].pooled.median_kl, rs[0].pooled.median_kl);
    CHECK_EQ(rs[i].pooled.max_kl, rs[0].pooled.max_kl);
  }
}

TEST(parity_fails_a_wrong_model) {
  Set s;
  SmallFolder other(SmallSizes(), 9);
  auto g = open_golden_set(s.golden.path);
  Rig r(other.path, other.create());
  auto p = run_parity(*r.core, *r.dev, *g, ParityOptions(), &test_lm::host_score);
  REQUIRE_OK(p.status());
  CHECK_LT(p->pooled.top1(), 0.5);
  CHECK_GT(p->pooled.median_kl, 0.1);
  ParityBar bar;
  bar.min_positions = 1;
  CHECK(judge(*p, bar) == Verdict::kFail);
}

TEST(parity_ties_and_bars) {
  ParityResult r;
  PoolScore& p = r.pooled;
  p.positions = 1000;
  p.agree = 975;
  p.ties = 5;
  p.median_kl = 2e-3;
  CHECK(judge(r, bf16_bar()) == Verdict::kPass);
  p.ties = 4;
  CHECK(judge(r, bf16_bar()) == Verdict::kFail);
  CHECK(judge(r, nvfp4_bar()) == Verdict::kPass);
  p.median_kl = 1.1e-2;
  CHECK(judge(r, nvfp4_bar()) == Verdict::kFail);
  p.median_kl = NAN;
  CHECK(judge(r, nvfp4_bar()) == Verdict::kFail);
  p.median_kl = 0;
  r.bad = 1;
  CHECK(judge(r, nvfp4_bar()) == Verdict::kFail);
  r.bad = 0;
  p.positions = 499;
  CHECK(judge(r, nvfp4_bar()) == Verdict::kTooFew);
}

// The kinds of difference are told apart: a shift of every logit, a factor, one unlikely value.
TEST(parity_diff_names_the_kind) {
  SmallFolder folder;
  Dir golden;
  const std::vector<int32_t> ids = prompt(30, 1);
  std::vector<float> la = folder.reference(ids);
  auto row = [&](int p) { return la.begin() + p * 320; };
  for (int i = 0; i < 320; ++i) row(5)[i] -= 8.9f;
  for (int i = 0; i < 320; ++i) row(6)[i] *= 0.9f;
  const int low = static_cast<int>(std::min_element(row(7), row(7) + 320) - row(7));
  row(7)[low] -= 30.0f;
  write_case(golden, "a", ids, la);
  auto g = open_golden_set(golden.path);
  REQUIRE_OK(g.status());
  for (const bool decode : {false, true}) {
    Rig r(folder.path, folder.create());
    ParityOptions o;
    o.decode = decode;
    o.batch = decode ? 3 : 1;
    o.diff = &test_lm::host_score_diff;
    auto p = run_parity(*r.core, *r.dev, *g, o, &test_lm::host_score);
    REQUIRE_OK(p.status());
    REQUIRE(p->diffs.size() == 30u);  // the other copies are not listed
    for (int i = 0; i < 30; ++i) CHECK_EQ(p->diffs[static_cast<size_t>(i)].position, i);
    const RowDiff &base = p->diffs[4], &shift = p->diffs[5], &factor = p->diffs[6], &tail = p->diffs[7];
    CHECK_EQ(base.row.n, 320.0);
    CHECK_LT(std::fabs(base.mean()), 0.2);
    CHECK_GE(shift.mean(), 8.7);
    CHECK_LT(shift.spread(), 0.2);
    CHECK_LT(shift.p_spread(), 0.2);
    CHECK_LT(shift.kl, 2e-3);
    CHECK_GE(factor.slope(), 0.09);
    CHECK_LT(factor.fit_spread(), 0.5 * factor.spread() + 0.2);
    CHECK_EQ(tail.row.worst_id, low);
    CHECK_LT(tail.row.worst_logp, -20.0);
    CHECK_GE(tail.row.max_abs[3], 29.0f);
    CHECK_LT(tail.row.max_abs[0], 0.5f);
    CHECK_LT(tail.p_spread(), 0.2);
    CHECK_EQ(report_diffs(*p).size(), 32u);
  }
  Rig r(folder.path, folder.create());
  auto p = run_parity(*r.core, *r.dev, *g, ParityOptions(), &test_lm::host_score);
  REQUIRE_OK(p.status());
  CHECK(p->diffs.empty());
}

namespace {
struct Four {
  SmallFolder folder;
  Dir golden;
  Four() {
    const int n[] = {60, 33, 21, 9, 14};
    for (int i = 0; i < 5; ++i) {
      const std::vector<int32_t> ids = prompt(n[i], 10 + i);
      std::vector<float> l = folder.reference(ids);
      write_case(golden, std::string(1, static_cast<char>('a' + i)), ids, l, i == 0 ? 20 : 0);
    }
  }
  Result<ParityResult> run(const ScoreFn& score, int seqs = 16, bool graphs = true) {
    auto g = open_golden_set(golden.path);
    REQUIRE_OK(g.status());
    lm::CoreOptions co;
    co.graphs = graphs;
    Rig r(folder.path, folder.create(), co, true, size_t{1} << 30, true, test_lm::host_attention(), seqs);
    ParityOptions o;
    o.decode = o.mixed = true;
    auto p = run_parity(*r.core, *r.dev, *g, o, score);
    REQUIRE_OK(r.core->stream().synchronize());
    CHECK_EQ(r.dev->violations(), 0u);
    for (int q = 0; q < seqs; ++q) CHECK(!r.core->in_use(q));
    return p;
  }
};
}  // namespace

TEST(parity_mixed_prompts) {
  Four f;
  for (const bool graphs : {true, false}) {
    auto p = f.run(&test_lm::host_score, 16, graphs);
    REQUIRE_OK(p.status());
    CHECK(p->mixed);
    CHECK_EQ(p->most_prompts, 5);
    CHECK_GE(p->wide_steps, 9);
    CHECK_EQ(p->alone.positions, 59 + 32 + 20 + 8 + 13);  // all but each first id
    CHECK_EQ(p->alone.agree, p->alone.positions);
    CHECK_LT(p->alone.max_kl, 1e-9);
    CHECK_EQ(p->pooled.positions, 20 + 33 + 21 + 9 + 14);
    CHECK_GE(p->pooled.top1(), 0.9);
    CHECK_LT(p->pooled.median_kl, 2e-3);
    CHECK_EQ(p->bad, 0);
    ParityBar bar;
    bar.top1 = 0.9;
    bar.min_positions = 97;
    CHECK(judge(*p, bar) == Verdict::kPass);
    bar.min_positions = 98;
    CHECK(judge(*p, bar) == Verdict::kTooFew);
    bar.min_positions = 90;
    ParityResult worse = *p;
    worse.alone.agree = 0;
    CHECK(judge(worse, bar) == Verdict::kFail);
    CHECK_EQ(report(*p, bar, ParityOptions()).size(), 5u + 9u - 2u + 3u);
    CHECK(report_json(*p, bar, ParityOptions()).find("\"alone\":{\"positions\":132") != std::string::npos);
  }
}

// Rows of a batch in the wrong places are found, in both comparisons; a batch of one hides nothing.
TEST(parity_mixed_prompts_finds_swapped_rows) {
  Four f;
  auto p = f.run([](backend::Stream& s, const blocks::ScoreArgs& a) {
    blocks::ScoreArgs b = a;
    if (a.rows > 1) b.logits += a.ld;  // the next row's
    return test_lm::host_score(s, b);
  });
  REQUIRE_OK(p.status());
  CHECK_LT(p->alone.top1(), 0.8);
  CHECK_LT(p->pooled.top1(), 0.8);
}

TEST(parity_mixed_prompts_refusals) {
  Four f;
  CHECK(has(f.run(&test_lm::host_score, 8).status(), "5 prompts side by side (4 to 4)"));
  int calls = 0;  // a failure in the middle leaves nothing behind (run checks it)
  CHECK(has(f.run([&](backend::Stream& s, const blocks::ScoreArgs& a) { return ++calls == 12 ? internal_error("boom") : test_lm::host_score(s, a); }).status(), "boom"));
  auto g = open_golden_set(f.golden.path);
  REQUIRE_OK(g.status());
  Rig r(f.folder.path, f.folder.create());
  ParityOptions o;
  o.mixed = true;
  CHECK(has(run_parity(*r.core, *r.dev, *g, o, &test_lm::host_score).status(), "need decode"));
  o.decode = true;
  g->cases.resize(3);
  CHECK(has(run_parity(*r.core, *r.dev, *g, o, &test_lm::host_score).status(), "3 prompts"));
}

// ---- added rows -------------------------------------------------------------------------------------------

namespace {
// Golden: a 40 ids (last 10), b 9 ids (all, shares its first three with a), code 12 ids (all). Added: a 2..11 and 15..24.
struct Scored {
  SmallFolder folder;
  Dir golden, added;
  std::vector<int32_t> a = prompt(40, 1), b = prompt(9, 2), code = prompt(12, 3);
  std::vector<float> la;
  std::string head = "{\"what\": \"w\", \"golden\": \"g\", \"cpuref\": \"c\", ";
  std::string totals = "\"positions\": 51, \"natural_text_positions\": 39, \"distinct_prefixes\": 50, ";
  std::vector<std::string> pieces;
  Scored() {
    for (int i = 0; i < 3; ++i) b[static_cast<size_t>(i)] = a[static_cast<size_t>(i)];
    la = folder.reference(a);
    write_case(golden, "a", a, la, 10);
    write_case(golden, "b", b, folder.reference(b));
    write_case(golden, "code", code, folder.reference(code));
    piece("a", 30, 10, "a.logits_last10.npy", "golden", true);
    piece("b", 0, 9, "b.logits.npy", "golden", true);
    piece("code", 0, 12, "code.logits.npy", "golden", false);
    add_rows(2, 10);
    add_rows(15, 10);
  }
  void piece(const std::string& p, int first, int rows, const std::string& file, const std::string& source, bool natural) {
    pieces.push_back("{\"prompt\": \"" + p + "\", \"first_row\": " + std::to_string(first) + ", \"rows\": " + std::to_string(rows) + ", \"file\": \"" + file +
                     "\", \"source\": \"" + source + "\", \"natural_text\": " + (natural ? "true" : "false") + "}");
  }
  static std::string name(int first, int rows) { return "a.rows" + std::to_string(first) + "-" + std::to_string(first + rows - 1) + ".cpuref_logits.npy"; }
  void add_rows(int first, int rows) {
    REQUIRE_OK(ref::npy_save_f32(added.path + "/" + name(first, rows), {rows, 320}, la.data() + static_cast<size_t>(first) * 320));  // as the reference writes it
    piece("a", first, rows, name(first, rows), "cpuref", true);
  }
  Status load(GoldenSet* out, const std::string& manifest = "") {
    std::string m = head + totals + "\"pieces\": [";
    for (size_t i = 0; i < pieces.size(); ++i) m += (i ? "," : "") + pieces[i];
    added.write("MANIFEST.json", manifest.empty() ? m + "]}" : manifest);
    auto g = open_golden_set(golden.path);
    REQUIRE_OK(g.status());
    *out = std::move(g).value();
    return add_score_rows(added.path, out);
  }
};
}  // namespace

TEST(parity_added_rows) {
  Scored s;
  GoldenSet set;
  REQUIRE_OK(s.load(&set));
  CHECK(set.manifest);
  REQUIRE(set.cases.size() == 3u);
  CHECK_EQ(set.cases[0].pieces.size(), 3u);
  CHECK_EQ(set.cases[0].positions().size(), 30u);
  CHECK(set.cases[0].piece_of(2)->source == RowSource::kAdded);
  CHECK(set.cases[0].piece_of(12) == nullptr);
  CHECK(set.cases[0].piece_of(24)->first == 15);
  CHECK(set.cases[0].piece_of(30)->source == RowSource::kGolden);
  CHECK(!set.cases[2].natural);
  CHECK_EQ(distinct_prefixes(set, true), 38);  // position 2 of b has a's ids
  std::vector<ParityResult> rs;
  for (const bool decode : {false, true}) {
    lm::CoreOptions co;
    co.prefill_chunk = 11;
    Rig r(s.folder.path, s.folder.create(), co);
    ParityOptions o;
    o.decode = decode;
    auto p = run_parity(*r.core, *r.dev, set, o, &test_lm::host_score);
    REQUIRE_OK(p.status());
    CHECK_EQ(p->golden.positions, 19);
    CHECK_EQ(p->added.positions, 20);
    CHECK_EQ(p->pooled.positions, 39);
    CHECK_EQ(p->pooled.distinct, 38);
    CHECK_EQ(p->other.positions, 12);
    CHECK_EQ(p->pooled.agree, p->golden.agree + p->added.agree);
    CHECK_EQ(p->pooled.ties, p->golden.ties + p->added.ties);
    CHECK_EQ(p->pooled.max_kl, std::max(p->golden.max_kl, p->added.max_kl));
    CHECK_GE(p->added.top1(), 0.9);  // the rows are matched to the right positions
    CHECK_LT(p->added.median_kl, 2e-3);
    CHECK_EQ(p->cases[0].added, 20);
    CHECK_EQ(p->cases[0].positions, 30);
    CHECK(!p->cases[2].natural);
    ParityBar bar;
    bar.top1 = 0.9;
    bar.min_positions = 39;
    CHECK(judge(*p, bar) == Verdict::kPass);
    CHECK(judge(p->golden, 0, bar) == Verdict::kTooFew);
    bar.min_positions = 40;  // the 12 of code do not count
    CHECK(judge(*p, bar) == Verdict::kTooFew);
    std::string all;
    for (const std::string& l : report(*p, bar, o)) all += l + "\n";
    for (const char* part : {"golden rows only", "added rows only", "pooled", "NOT NATURAL TEXT", "19 golden + 20 added", "10 golden, 20 added"})
      CHECK(all.find(part) != std::string::npos);
    CHECK(report_json(*p, bar, o).find("\"added\":{\"positions\":20") != std::string::npos);
    rs.push_back(*p);
  }
  CHECK_EQ(rs[0].pooled.median_kl, rs[1].pooled.median_kl);
}

// A wrong row anywhere in an added piece shows in the added score.
TEST(parity_added_rows_are_where_the_name_says) {
  Scored s;
  REQUIRE_OK(ref::npy_save_f32(s.added.path + "/" + Scored::name(2, 10), {10, 320}, s.la.data() + 3 * 320));  // one row late
  GoldenSet set;
  REQUIRE_OK(s.load(&set));
  Rig r(s.folder.path, s.folder.create());
  auto p = run_parity(*r.core, *r.dev, set, ParityOptions(), &test_lm::host_score);
  REQUIRE_OK(p.status());
  CHECK_LT(p->added.top1(), 0.7);
  CHECK_GE(p->golden.top1(), 0.9);
}

TEST(parity_added_rows_refusals) {
  auto refused = [](const char* part, const std::function<void(Scored&)>& change) {
    Scored s;
    change(s);
    GoldenSet set;
    const Status st = s.load(&set);
    if (!has(st, part)) test::report_failure(__FILE__, __LINE__, std::string("wanted '") + part + "', got " + st.to_string());
  };
  auto swap = [](Scored& s, size_t i, const std::string& from, const std::string& to) {
    const size_t at = s.pieces[i].find(from);
    REQUIRE(at != std::string::npos);
    s.pieces[i].replace(at, from.size(), to);
  };
  refused("already has", [](Scored& s) { s.add_rows(25, 6); });   // the golden rows begin at 30
  refused("already has", [](Scored& s) { s.add_rows(11, 2); });   // another added piece
  refused("already has", [](Scored& s) { s.pieces.push_back(s.pieces[3]); });
  refused("outside the prompt", [&](Scored& s) { swap(s, 3, "\"rows\": 10", "\"rows\": 39"); });
  refused("its name should be", [&](Scored& s) { swap(s, 3, "a.rows2-11", "a.rows2-12"); });
  refused("its name should be", [&](Scored& s) { swap(s, 3, "a.rows2-11.cpuref_logits.npy", "../x.npy"); });
  refused("it should be [10, 320]", [](Scored& s) { REQUIRE_OK(ref::npy_save_f32(s.added.path + "/" + Scored::name(2, 10), {9, 320}, s.la.data())); });
  refused("it should be [10, 320]", [](Scored& s) { REQUIRE_OK(ref::npy_save_f32(s.added.path + "/" + Scored::name(2, 10), {10, 319}, s.la.data())); });
  refused("No such file", [](Scored& s) { ::unlink((s.added.path + "/" + Scored::name(2, 10)).c_str()); });
  refused("does not list", [](Scored& s) { s.pieces.pop_back(); });
  refused("is not listed", [](Scored& s) { s.pieces.erase(s.pieces.begin() + 1); });
  refused("listed twice", [](Scored& s) { s.pieces.push_back(s.pieces[1]); });
  refused("is not the golden piece", [&](Scored& s) { swap(s, 0, "\"first_row\": 30", "\"first_row\": 29"); });
  refused("natural text in one piece", [&](Scored& s) { swap(s, 3, "true", "false"); });
  refused("no golden ids", [&](Scored& s) { swap(s, 3, "\"prompt\": \"a\"", "\"prompt\": \"z\""); });
  refused("unknown source", [&](Scored& s) { swap(s, 3, "cpuref\"", "other\""); });
  refused("unknown key", [&](Scored& s) { swap(s, 3, "\"rows\"", "\"rowz\""); });
  refused("incomplete", [&](Scored& s) { swap(s, 3, "\"first_row\": 2, ", ""); });
  refused("not an integer", [&](Scored& s) { swap(s, 3, "\"rows\": 10", "\"rows\": \"10\""); });
  refused("totals", [](Scored& s) { s.totals.replace(s.totals.find("51"), 2, "52"); });
  refused("totals", [](Scored& s) { s.totals.replace(s.totals.find("39"), 2, "51"); });
  refused("totals", [](Scored& s) { s.totals.replace(s.totals.find("50"), 2, "51"); });
  refused("unknown key", [](Scored& s) { s.head += "\"more\": 1, "; });
  refused("are needed", [](Scored& s) { s.totals = ""; });
  Scored s;
  GoldenSet set;
  CHECK(!s.load(&set, "{").is_ok());
  CHECK(!s.load(&set, "[]").is_ok());
  CHECK(!s.load(&set, std::string((1 << 20) + 1, ' ')).is_ok());
  auto g = open_golden_set(s.golden.path);
  CHECK(!add_score_rows(s.golden.path, &*g).is_ok());  // no manifest there
}

// The scores themselves, on rows made by hand: KL, order, ties, values that are not finite.
TEST(parity_score_rows) {
  auto dev = backend::host::create_host_device();
  auto s = std::move(dev->create_stream()).value();
  const int V = 1000;
  std::vector<float> x(2 * V, 0.0f), r(2 * V, 0.0f);
  x[5] = r[5] = 3.0f;
  x[6] = r[7] = 3.0f;         // row 0: the best is 5 for both (the lower id), second 6 against 7
  x[V + 1] = NAN;
  r[V + 2] = INFINITY;
  r[V + 3] = 1.0f;
  std::vector<blocks::ScoreRow> out(2);
  blocks::ScoreArgs a;
  a.logits = x.data();
  a.ref = r.data();
  a.ld = a.ref_ld = a.vocab = V;
  a.rows = 2;
  a.out = out.data();
  REQUIRE_OK(test_lm::host_score(*s, a));
  CHECK_OK(s->synchronize());
  CHECK_EQ(out[0].top[0], 5);
  CHECK_EQ(out[0].ref_top[0], 5);
  CHECK_EQ(out[0].top[1], 6);
  CHECK_EQ(out[0].ref_top[1], 7);
  CHECK_EQ(out[0].top[2], 0);
  CHECK_EQ(out[0].margin, 0.0f);
  CHECK_EQ(out[0].max_abs, 3.0f);
  const double z = 2 * std::exp(3.0) + 998, p3 = std::exp(3.0) / z;
  CHECK_NEAR(out[0].kl, p3 * 3 - 1 / z * 3, 1e-9);
  CHECK_EQ(out[1].bad, 1);
  CHECK_EQ(out[1].ref_bad, 1);
  CHECK(std::isinf(out[1].kl));
  CHECK_EQ(out[1].ref_top[0], 3);
  a.vocab = 19;
  CHECK(!test_lm::host_score(*s, a).is_ok());
}

TEST(parity_refusals_and_failures) {
  Set s;
  auto g = open_golden_set(s.golden.path);
  REQUIRE_OK(g.status());
  {
    Rig r(s.folder.path, s.folder.create(), lm::CoreOptions(), false);  // only 300 ids have logits (320 a row by rounding)
    (void)r;
  }
  Rig r(s.folder.path, s.folder.create());
  ParityOptions o;
  o.batch = 2;
  CHECK(has(run_parity(*r.core, *r.dev, *g, o, &test_lm::host_score).status(), "decode"));
  o.batch = 1;
  o.top_k = 21;
  CHECK(!run_parity(*r.core, *r.dev, *g, o, &test_lm::host_score).is_ok());
  o.top_k = 5;
  CHECK(!run_parity(*r.core, *r.dev, GoldenSet(), o, &test_lm::host_score).is_ok());
  CHECK(!run_parity(*r.core, *r.dev, *g, o, nullptr).is_ok());
  auto again = open_golden_set(s.golden.path);
  GoldenSet wide = std::move(again).value();
  wide.vocab = 100000;
  CHECK(has(run_parity(*r.core, *r.dev, wide, o, &test_lm::host_score).status(), "logits a row"));
  // a comparison, a copy or an allocation that fails: an error, nothing kept, and the core goes on
  const size_t live = r.dev->live_buffers();
  for (bool decode : {false, true}) {
    o.decode = decode;
    int left = 3;
    auto failing = [&](backend::Stream& st, const blocks::ScoreArgs& a) -> Status {
      if (--left == 0) return device_error("planned");
      return test_lm::host_score(st, a);
    };
    CHECK(has(run_parity(*r.core, *r.dev, *g, o, failing).status(), "planned"));
    for (Op op : {Op::kAlloc, Op::kCopyToHostAsync, Op::kGraphLaunch}) {
      if (op == Op::kGraphLaunch && !decode) continue;
      r.dev->fail(op, 2);
      CHECK(!run_parity(*r.core, *r.dev, *g, o, &test_lm::host_score).is_ok());
      r.dev->fail(op, 1, 0);
    }
    CHECK_EQ(r.dev->live_buffers(), live);
    CHECK_EQ(r.core->kv().blocks_free(), r.core->kv().blocks_total());
    CHECK(run_parity(*r.core, *r.dev, *g, o, &test_lm::host_score).is_ok());
  }
  CHECK_EQ(r.dev->violations(), 0u);
}

// The whole 0.6B on the host is slow; its shortest prompts are enough to show the assembly against the real numbers.
TEST(parity_real_qwen3_06b) {
  const char *dir = std::getenv("TWOSTROKE_QWEN06_DIR"), *golden = std::getenv("TWOSTROKE_QWEN06_GOLDEN");
  if (!dir || !*dir || !golden || !*golden) SKIP("TWOSTROKE_QWEN06_DIR and TWOSTROKE_QWEN06_GOLDEN are not set");
#if !defined(__OPTIMIZE__)
  SKIP("needs an optimized build");
#endif
  Quiet q;
  auto g = open_golden_set(golden);
  REQUIRE_OK(g.status());
  GoldenSet small;
  small.vocab = g->vocab;
  for (auto& c : g->cases)
    if (c.name == "p7" || c.name == "p47") small.cases.push_back(std::move(c));
  REQUIRE(small.cases.size() == 2u);
  family::CreateOptions o;
  o.allow_untested = true;
  lm::CoreOptions co;
  co.max_context = 256;
  co.prefill_chunk = 64;
  co.kv_gb = 0.2;
  Rig r(dir, o, co, true, size_t{6} << 30);
  auto p = run_parity(*r.core, *r.dev, small, ParityOptions(), &test_lm::host_score);
  REQUIRE_OK(p.status());
  for (const std::string& l : report(*p, bf16_bar(), ParityOptions())) std::printf("    %s\n", l.c_str());
  CHECK_EQ(p->pooled.positions, 54);
  CHECK_LT(p->pooled.median_kl, 2e-3);
  CHECK_GE(p->pooled.top1(), 0.96);
}
