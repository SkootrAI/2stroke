#include "parity/parity.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <set>

namespace ts {
namespace parity {

namespace {

size_t align256(size_t n) { return (n + 255) / 256 * 256; }

// The device and pinned memory of a run, made once.
struct Arena {
  int rows = 0, vocab = 0;
  backend::Buffer ref, out, h_ref, h_out, diff, h_diff;
  Status make(backend::Device& d, int B, int V, bool with_diff) {
    rows = B;
    vocab = V;
    const size_t row = static_cast<size_t>(V) * 4, n = static_cast<size_t>(B);
    TS_ASSIGN_OR_RETURN(ref, d.alloc(align256(n * row)));
    TS_ASSIGN_OR_RETURN(out, d.alloc(align256(n * sizeof(blocks::ScoreRow))));
    TS_ASSIGN_OR_RETURN(h_ref, d.alloc(align256(n * row), backend::MemoryKind::kHostPinned));
    TS_ASSIGN_OR_RETURN(h_out, d.alloc(align256(n * sizeof(blocks::ScoreRow)), backend::MemoryKind::kHostPinned));
    if (with_diff) {
      TS_ASSIGN_OR_RETURN(diff, d.alloc(align256(n * sizeof(blocks::DiffRow))));
      TS_ASSIGN_OR_RETURN(h_diff, d.alloc(align256(n * sizeof(blocks::DiffRow)), backend::MemoryKind::kHostPinned));
    }
    return Status::ok();
  }
};

struct Pool {
  PoolScore score;
  std::vector<double> kls;
  double top_sum = 0;
  void add(const blocks::ScoreRow& s, const ParityOptions& o, bool distinct) {
    score.positions += 1;
    score.distinct += distinct;
    if (s.top[0] == s.ref_top[0])
      score.agree += 1;
    else if (s.margin < o.tie)
      score.ties += 1;
    int in = 0;
    for (int i = 0; i < o.top_k; ++i)
      for (int j = 0; j < o.top_k; ++j) in += s.ref_top[i] == s.top[j];
    top_sum += static_cast<double>(in) / o.top_k;
    kls.push_back(s.kl);
    score.max_abs = std::max(score.max_abs, s.max_abs);
  }
  PoolScore done() {
    if (score.positions == 0) return score;
    score.top_k = top_sum / score.positions;
    for (double k : kls) {
      score.mean_kl += k / score.positions;
      score.max_kl = std::isnan(k) || std::isnan(score.max_kl) ? NAN : std::max(score.max_kl, k);
    }
    // NaN sorts last, so it cannot make the median look good.
    std::sort(kls.begin(), kls.end(), [](double a, double b) { return std::isnan(b) ? !std::isnan(a) : a < b; });
    const size_t m = kls.size() / 2;
    score.median_kl = kls.size() % 2 ? kls[m] : 0.5 * (kls[m - 1] + kls[m]);
    return score;
  }
};

struct Row {
  const GoldenCase* g = nullptr;
  int position = 0;
  CaseScore* c = nullptr;
};

struct Scorer {
  backend::Device& dev;
  const ScoreFn& score;
  const ParityOptions& opt;
  Arena arena;
  ParityResult result;
  Pool pooled, golden, added, other;
  std::set<std::vector<int32_t>> seen;  // of the pooled positions
  std::vector<Row> pending;             // of the last queued comparison

  // The results of the last comparison (its work is done).
  void harvest() {
    int32_t first = -1;
    for (size_t r = 0; r < pending.size(); ++r) {
      blocks::ScoreRow s;
      std::memcpy(&s, arena.h_out.as<uint8_t>() + r * sizeof s, sizeof s);
      const Row& row = pending[r];
      if (!row.g) continue;  // no reference
      CaseScore& c = *row.c;
      if (s.bad > 0 || s.ref_bad > 0) result.bad += 1;
      c.max_abs = std::max(c.max_abs, s.max_abs);
      if (opt.decode && !opt.mixed && r > 0) {  // another copy
        result.copies_differ += s.top[0] != first;
        continue;
      }
      first = s.top[0];
      if (opt.diff) {
        RowDiff d;
        d.name = row.g->name;
        d.position = row.position;
        d.kl = s.kl;
        std::memcpy(&d.row, arena.h_diff.as<uint8_t>() + r * sizeof d.row, sizeof d.row);
        result.diffs.push_back(std::move(d));
      }
      const bool is_added = row.g->piece_of(row.position)->source == RowSource::kAdded;
      c.positions += 1;
      c.added += is_added;
      if (s.top[0] == s.ref_top[0])
        c.agree += 1;
      else if (s.margin < opt.tie)
        c.ties += 1;
      c.max_kl = std::isnan(s.kl) || std::isnan(c.max_kl) ? NAN : std::max(c.max_kl, s.kl);
      if (!row.g->natural) {
        other.add(s, opt, true);
        continue;
      }
      const bool fresh = seen.insert(std::vector<int32_t>(row.g->ids.begin(), row.g->ids.begin() + row.position + 1)).second;
      pooled.add(s, opt, fresh);
      (is_added ? added : golden).add(s, opt, fresh);
    }
    pending.clear();
  }

  // Queues the comparison of rows of logits with rows of the references. The last one's work must be done.
  Status queue(backend::Stream& s, const float* logits, int ld, const std::vector<Row>& rows) {
    harvest();
    const size_t bytes = static_cast<size_t>(arena.vocab) * 4;
    for (size_t r = 0; r < rows.size(); ++r) {
      if (!rows[r].g) {
        std::memset(arena.h_ref.as<uint8_t>() + r * bytes, 0, bytes);
        continue;
      }
      const GoldenPiece* p = rows[r].g->piece_of(rows[r].position);
      if (!p) return internal_error("parity: no reference for position %d", rows[r].position);
      TS_RETURN_IF_ERROR(p->logits->read_row(rows[r].position - p->first, arena.h_ref.as<uint8_t>() + r * bytes));
    }
    TS_RETURN_IF_ERROR(dev.copy_to_device_async(arena.ref, 0, arena.h_ref.data(), rows.size() * bytes, s));
    blocks::ScoreArgs a;
    a.logits = logits;
    a.ld = ld;
    a.ref = arena.ref.as<float>();
    a.ref_ld = arena.vocab;
    a.vocab = arena.vocab;
    a.rows = static_cast<int>(rows.size());
    a.out = arena.out.as<blocks::ScoreRow>();
    TS_RETURN_IF_ERROR(score(s, a));
    TS_RETURN_IF_ERROR(dev.copy_to_host_async(arena.h_out.data(), arena.out, 0, rows.size() * sizeof(blocks::ScoreRow), s));
    if (opt.diff) {
      TS_RETURN_IF_ERROR(opt.diff(s, a, arena.diff.as<blocks::DiffRow>()));
      TS_RETURN_IF_ERROR(dev.copy_to_host_async(arena.h_diff.data(), arena.diff, 0, rows.size() * sizeof(blocks::DiffRow), s));
    }
    pending = rows;
    return Status::ok();
  }
};

Status run_case(lm::StepCore& core, Scorer& sc, const GoldenCase& g, CaseScore* cs, int batch) {
  const int n = static_cast<int>(g.ids.size());
  std::vector<int> seqs;
  Status s;
  for (int i = 0; i < batch && s.is_ok(); ++i) {
    auto q = core.add_sequence(n);
    if (q.is_ok())
      seqs.push_back(*q);
    else
      s = q.status();
  }
  auto score_rows = [&](backend::Stream& st, const float* logits, int ld, const std::vector<int>& at) -> Status {
    std::vector<Row> rows;
    for (int p : at) rows.push_back(Row{&g, p, cs});
    return sc.queue(st, logits, ld, rows);
  };
  const std::vector<int> positions = g.positions();
  if (s.is_ok() && !sc.opt.decode) {
    s = core.score_prompt(seqs[0], g.ids.data(), n, positions, score_rows);
  } else if (s.is_ok()) {
    // The first id as a prompt, every other as a decode step.
    for (int q : seqs)
      if (s.is_ok())
        s = core.score_prompt(q, g.ids.data(), 1, positions[0] == 0 && q == seqs[0] ? std::vector<int>{0} : std::vector<int>{}, score_rows);
    for (int p = 1; p < n && s.is_ok(); ++p)
      s = core.score_decode(seqs, std::vector<int32_t>(seqs.size(), g.ids[static_cast<size_t>(p)]),
                            [&](backend::Stream& st, const float* logits, int ld, const std::vector<int>& at) -> Status {
                              return g.piece_of(p) ? score_rows(st, logits, ld, at) : Status::ok();
                            });
  }
  if (s.is_ok()) sc.harvest();  // score_prompt and score_decode end with a synchronize
  sc.pending.clear();
  for (int q : seqs) {
    Status r = core.remove_sequence(q);
    if (s.is_ok()) s = r;
  }
  return s;
}

std::string line(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
std::string line(const char* fmt, ...) {
  char b[512];
  va_list ap;
  va_start(ap, fmt);
  std::vsnprintf(b, sizeof b, fmt, ap);
  va_end(ap);
  return b;
}

}  // namespace

ParityBar bf16_bar() { return ParityBar(); }
ParityBar nvfp4_bar() {
  ParityBar b;
  b.top1 = 0.96;
  b.median_kl = 1e-2;
  return b;
}

Verdict judge(const PoolScore& r, int bad, const ParityBar& b) {
  if (r.positions < b.min_positions) return Verdict::kTooFew;
  return bad == 0 && r.top1() >= b.top1 && r.median_kl <= b.median_kl ? Verdict::kPass : Verdict::kFail;  // a NaN fails
}
Verdict judge(const ParityResult& r, const ParityBar& b) {
  const Verdict v = judge(r.pooled, r.bad, b);
  if (!r.mixed || v == Verdict::kFail) return v;
  const Verdict w = judge(r.alone, r.bad, b);
  return w == Verdict::kPass ? v : w;
}

const char* verdict_name(Verdict v) { return v == Verdict::kPass ? "PASS" : v == Verdict::kFail ? "FAIL" : "TOO FEW POSITIONS"; }

namespace {
// Every prompt twice: once in a batch of all that are running, once alone. A step feeds both the same ids; the alone rows stay
// on the device as the reference of the batch's.
Status run_mixed(lm::StepCore& core, Scorer& sc, const GoldenSet& set) {
  struct Live {
    const GoldenCase* g = nullptr;
    CaseScore* c = nullptr;
    int batch = -1, alone = -1;  // sequences
    int join = 0, at = 0;        // the step it joins, the ids fed
  };
  constexpr int kStagger = 3;
  std::vector<Live> all;
  for (size_t i = 0; i < set.cases.size(); ++i) {
    Live l;
    l.g = &set.cases[i];
    l.c = &sc.result.cases[i];
    all.push_back(l);
  }
  // The longest first, so the short ones find the others running.
  std::stable_sort(all.begin(), all.end(), [](const Live& a, const Live& b) { return a.g->ids.size() > b.g->ids.size(); });
  for (size_t i = 0; i < all.size(); ++i) all[i].join = static_cast<int>(i) * kStagger;
  Arena ref;
  TS_RETURN_IF_ERROR(ref.make(sc.dev, sc.arena.rows, sc.arena.vocab, false));
  Pool alone, other;
  const size_t row_bytes = static_cast<size_t>(sc.arena.vocab) * 4, ld_bytes = static_cast<size_t>(core.shape().logits_ld) * 4;
  size_t done = 0;
  Status s = [&]() -> Status {
    for (int step = 0; done < all.size(); ++step) {
      for (Live& l : all) {
        if (l.join != step) continue;
        const int n = static_cast<int>(l.g->ids.size());
        TS_ASSIGN_OR_RETURN(l.batch, core.add_sequence(n));
        TS_ASSIGN_OR_RETURN(l.alone, core.add_sequence(n));
        auto first = [&](backend::Stream& st, const float* logits, int ld, const std::vector<int>&) -> Status {
          return sc.queue(st, logits, ld, {Row{l.g, 0, l.c}});
        };
        const bool scored = l.g->piece_of(0) != nullptr;
        TS_RETURN_IF_ERROR(core.score_prompt(l.batch, l.g->ids.data(), 1, scored ? std::vector<int>{0} : std::vector<int>{}, first));
        sc.harvest();
        TS_RETURN_IF_ERROR(core.score_prompt(l.alone, l.g->ids.data(), 1, {}, first));
        l.at = 1;
      }
      std::vector<Live*> rows;
      for (Live& l : all) {
        if (l.batch < 0) continue;
        if (l.at < static_cast<int>(l.g->ids.size())) {
          rows.push_back(&l);
          continue;
        }
        const int a = l.batch, b = l.alone;
        l.batch = l.alone = -1;
        done += 1;
        Status r = core.remove_sequence(a);
        TS_RETURN_IF_ERROR(core.remove_sequence(b));
        TS_RETURN_IF_ERROR(r);
      }
      if (rows.empty()) continue;
      std::vector<int> seqs;
      std::vector<int32_t> ids;
      for (size_t r = 0; r < rows.size(); ++r) {
        const int32_t id = rows[r]->g->ids[static_cast<size_t>(rows[r]->at)];
        TS_RETURN_IF_ERROR(core.score_decode({rows[r]->alone}, {id}, [&](backend::Stream& st, const float*, int, const std::vector<int>&) -> Status {
          return sc.dev.copy_device_async(ref.ref, r * row_bytes, core.logits(), 0, std::min(row_bytes, ld_bytes), st);
        }));
        seqs.push_back(rows[r]->batch);
        ids.push_back(id);
      }
      TS_RETURN_IF_ERROR(core.score_decode(seqs, ids, [&](backend::Stream& st, const float* logits, int ld, const std::vector<int>& at) -> Status {
        blocks::ScoreArgs a;
        a.logits = logits;
        a.ld = ld;
        a.ref = ref.ref.as<float>();
        a.ref_ld = a.vocab = sc.arena.vocab;
        a.rows = static_cast<int>(rows.size());
        a.out = ref.out.as<blocks::ScoreRow>();
        TS_RETURN_IF_ERROR(sc.score(st, a));
        TS_RETURN_IF_ERROR(sc.dev.copy_to_host_async(ref.h_out.data(), ref.out, 0, rows.size() * sizeof(blocks::ScoreRow), st));
        std::vector<Row> want;
        bool any = false;
        for (size_t r = 0; r < rows.size(); ++r) {
          if (at[r] != rows[r]->at) return internal_error("parity: a row at %d, %d was fed", at[r], rows[r]->at);
          const bool has = rows[r]->g->piece_of(at[r]) != nullptr;
          want.push_back(has ? Row{rows[r]->g, at[r], rows[r]->c} : Row());
          any = any || has;
        }
        return any ? sc.queue(st, logits, ld, want) : Status::ok();
      }));
      sc.harvest();
      for (size_t r = 0; r < rows.size(); ++r) {
        blocks::ScoreRow x;
        std::memcpy(&x, ref.h_out.as<uint8_t>() + r * sizeof x, sizeof x);
        if (x.bad > 0 || x.ref_bad > 0) sc.result.bad += 1;
        (rows[r]->g->natural ? alone : other).add(x, sc.opt, true);
        rows[r]->at += 1;
      }
      sc.result.steps += 1;
      sc.result.most_prompts = std::max(sc.result.most_prompts, static_cast<int>(rows.size()));
      sc.result.wide_steps += rows.size() >= static_cast<size_t>(kMixedPrompts);
    }
    return Status::ok();
  }();
  if (!s.is_ok()) (void)core.stream().synchronize();  // queued work may use ref
  sc.pending.clear();
  for (Live& l : all)
    for (int q : {l.batch, l.alone})
      if (q >= 0) {
        Status r = core.remove_sequence(q);
        if (s.is_ok()) s = r;
      }
  sc.result.alone = alone.done();
  sc.result.alone_other = other.done();
  if (s.is_ok() && sc.result.wide_steps == 0)
    return invalid_argument("parity: at most %d prompts ran side by side, %d are needed", sc.result.most_prompts, kMixedPrompts);
  return s;
}
}  // namespace

Result<ParityResult> run_parity(lm::StepCore& core, backend::Device& device, const GoldenSet& set, const ParityOptions& o, const ScoreFn& score) {
  if (set.cases.empty() || !score) return invalid_argument("parity: nothing to compare");
  if (o.top_k < 1 || o.top_k > blocks::kScoreTop || o.batch < 1 || o.batch > core.options().max_batch)
    return invalid_argument("parity: top %d, batch %d", o.top_k, o.batch);
  if (o.batch > 1 && !o.decode) return invalid_argument("parity: a batch needs decode steps");
  if (o.mixed && (!o.decode || o.batch > 1)) return invalid_argument("parity: mixed prompts need decode steps and one copy");
  if (o.mixed && (set.cases.size() < static_cast<size_t>(kMixedPrompts) || 2 * set.cases.size() > static_cast<size_t>(core.options().max_seqs) ||
                  set.cases.size() > static_cast<size_t>(core.options().max_batch)))
    return invalid_argument("parity: %zu prompts side by side (%d to %d)", set.cases.size(), kMixedPrompts, std::min(core.options().max_seqs / 2, core.options().max_batch));
  if (set.vocab > core.shape().logits_ld || set.vocab < blocks::kScoreTop)
    return invalid_argument("parity: the references have %d logits a row, the model has %d", set.vocab, core.shape().logits_ld);
  size_t longest = 0;
  for (const GoldenCase& c : set.cases) {
    longest = std::max(longest, c.ids.size());
    for (int32_t id : c.ids)
      if (id < 0 || id >= core.shape().embed_rows) return invalid_argument("parity: %s has the id %d", c.name.c_str(), id);
  }
  if (longest > static_cast<size_t>(core.options().max_context))
    return invalid_argument("parity: a prompt of %zu ids, the context is %d", longest, core.options().max_context);
  Scorer sc{device, score, o, Arena(), ParityResult(), Pool(), Pool(), Pool(), Pool(), {}, {}};
  TS_RETURN_IF_ERROR(sc.arena.make(device, core.options().max_batch, set.vocab, static_cast<bool>(o.diff)));
  sc.result.cases.resize(set.cases.size());
  for (size_t i = 0; i < set.cases.size(); ++i) {
    sc.result.cases[i].name = set.cases[i].name;
    sc.result.cases[i].natural = set.cases[i].natural;
    if (o.mixed) continue;
    Status s = run_case(core, sc, set.cases[i], &sc.result.cases[i], o.decode ? o.batch : 1);
    if (!s.is_ok()) {
      (void)core.stream().synchronize();  // queued work may use the arena
      return s.with_context(set.cases[i].name);
    }
  }
  if (o.mixed) {
    Status s = run_mixed(core, sc, set);
    if (!s.is_ok()) {
      (void)core.stream().synchronize();
      return s.with_context("mixed prompts");
    }
  }
  ParityResult& r = sc.result;
  r.mixed = o.mixed;
  r.manifest = set.manifest;
  r.pooled = sc.pooled.done();
  r.golden = sc.golden.done();
  r.added = sc.added.done();
  r.other = sc.other.done();
  return r;
}

namespace {
void pool_lines(std::vector<std::string>* out, const char* name, const PoolScore& s, int bad, const ParityBar& b, const ParityOptions& o) {
  if (s.positions == 0) {
    out->push_back(line("%-22s no positions", name));
    return;
  }
  out->push_back(line("%-22s %d positions (%d distinct): top-1 %.2f %% (%d + %d ties within %g; bar %.0f %%), top-%d %.2f %%, KL median %.3e (bar %.0e), "
                      "mean %.3e, max %.3e, max |d| %.3e: %s", name, s.positions, s.distinct, 100 * s.top1(), s.agree, s.ties, static_cast<double>(o.tie),
                      100 * b.top1, o.top_k, 100 * s.top_k, s.median_kl, b.median_kl, s.mean_kl, s.max_kl, static_cast<double>(s.max_abs),
                      verdict_name(judge(s, bad, b))));
}
std::string pool_json(const PoolScore& s) {
  auto f = [](double x) { return std::isfinite(x) ? x : -1.0; };
  return line("{\"positions\":%d,\"distinct\":%d,\"agree\":%d,\"ties\":%d,\"top1\":%.6f,\"top_k\":%.6f,\"kl_median\":%.6e,\"kl_mean\":%.6e,\"kl_max\":%.6e,"
              "\"max_abs\":%.6e}", s.positions, s.distinct, s.agree, s.ties, s.top1(), s.top_k, f(s.median_kl), f(s.mean_kl), f(s.max_kl),
              static_cast<double>(s.max_abs));
}
}  // namespace

std::vector<std::string> report(const ParityResult& r, const ParityBar& b, const ParityOptions& o) {
  std::vector<std::string> out;
  for (const CaseScore& c : r.cases)
    out.push_back(line("%-12s %5d positions (%d golden, %d added)%s  top-1 %d (+%d ties)  max KL %.3e  max |d| %.3e", c.name.c_str(), c.positions,
                       c.positions - c.added, c.added, c.natural ? "" : " NOT NATURAL TEXT, not pooled", c.agree, c.ties, c.max_kl, static_cast<double>(c.max_abs)));
  out.push_back(line("%s, copies %d; %s", o.mixed ? "decode, different prompts" : o.decode ? "decode" : "prefill", o.batch,
                     r.manifest ? "natural text as the manifest says" : "no manifest: every prompt counts as natural text"));
  pool_lines(&out, "golden rows only", r.golden, r.bad, b, o);
  pool_lines(&out, "added rows only", r.added, r.bad, b, o);
  pool_lines(&out, "pooled", r.pooled, r.bad, b, o);
  pool_lines(&out, "not natural, not pooled", r.other, r.bad, b, o);
  if (r.mixed) {
    pool_lines(&out, "batch against alone", r.alone, r.bad, b, o);
    pool_lines(&out, "  not natural text", r.alone_other, r.bad, b, o);
    out.push_back(line("different prompts side by side: at most %d, %d of %d steps with at least %d", r.most_prompts, r.wide_steps, r.steps, kMixedPrompts));
  }
  out.push_back(line("%d rows with non-finite values; %d rows of other copies differ", r.bad, r.copies_differ));
  out.push_back(line("%s: %d golden + %d added positions (at least %d)", verdict_name(judge(r, b)), r.golden.positions, r.added.positions, b.min_positions));
  return out;
}

double RowDiff::mean() const { return row.n > 0 ? row.d / row.n : 0.0; }
double RowDiff::spread() const { return row.n > 0 ? std::sqrt(std::max(0.0, row.dd / row.n - mean() * mean())) : 0.0; }
double RowDiff::slope() const {
  if (row.n <= 0) return 0.0;
  const double var = row.rr / row.n - row.r / row.n * (row.r / row.n);
  return var > 0 ? (row.dr / row.n - mean() * (row.r / row.n)) / var : 0.0;
}
double RowDiff::fit_spread() const {
  if (row.n <= 0) return 0.0;
  const double var = row.rr / row.n - row.r / row.n * (row.r / row.n);
  return std::sqrt(std::max(0.0, spread() * spread() - slope() * slope() * var));
}
double RowDiff::p_mean() const { return row.pd; }
double RowDiff::p_spread() const { return std::sqrt(std::max(0.0, row.pdd - row.pd * row.pd)); }

std::vector<std::string> report_diffs(const ParityResult& r) {
  std::vector<std::string> out;
  out.push_back("differences: d = logit - reference; spread = around the row's mean d; fit = around mean and slope x reference logit; p = weighted with the reference's "
                "probabilities; worst = the largest |d|: id, logit, reference, ln p; bands = largest |d| (count) for p over 1e-3, 1e-6, 1e-9, the rest");
  struct Sum {
    std::string name;
    int rows = 0;
    double mean = 0, spread = 0, fit = 0, p_spread = 0;
    float dev = 0, band[blocks::kDiffBands] = {};
  };
  std::vector<Sum> sums;
  for (const RowDiff& d : r.diffs) {
    const blocks::DiffRow& x = d.row;
    std::string l = line("diff %-8s %5d  KL %.2e  mean %+.4f spread %.4f max|d-mean| %.4f  slope %+.2e fit %.4f  p mean %+.5f p spread %.5f  worst id %d %.4f ref %.4f ln p %.1f  bands",
                         d.name.c_str(), d.position, d.kl, d.mean(), d.spread(), static_cast<double>(x.max_dev), d.slope(), d.fit_spread(), d.p_mean(), d.p_spread(),
                         static_cast<int>(x.worst_id), static_cast<double>(x.worst_logit), static_cast<double>(x.worst_ref), x.worst_logp);
    for (int k = 0; k < blocks::kDiffBands; ++k) l += line(" %.4f (%.0f)", static_cast<double>(x.max_abs[k]), x.band[k].n);
    out.push_back(l);
    if (sums.empty() || sums.back().name != d.name) {
      sums.emplace_back();
      sums.back().name = d.name;
    }
    Sum& s = sums.back();
    s.rows += 1;
    s.mean = std::max(s.mean, std::fabs(d.mean()));
    s.spread = std::max(s.spread, d.spread());
    s.fit = std::max(s.fit, d.fit_spread());
    s.p_spread = std::max(s.p_spread, d.p_spread());
    s.dev = std::max(s.dev, x.max_dev);
    for (int k = 0; k < blocks::kDiffBands; ++k) s.band[k] = std::max(s.band[k], x.max_abs[k]);
  }
  for (const Sum& s : sums)
    out.push_back(line("diff %-8s %d rows, the largest of each: |mean| %.4f, spread %.4f, fit %.4f, p spread %.5f, |d - mean| %.4f, |d| by band %.4f %.4f %.4f %.4f", s.name.c_str(),
                       s.rows, s.mean, s.spread, s.fit, s.p_spread, static_cast<double>(s.dev), static_cast<double>(s.band[0]), static_cast<double>(s.band[1]),
                       static_cast<double>(s.band[2]), static_cast<double>(s.band[3])));
  return out;
}

std::string report_json(const ParityResult& r, const ParityBar& b, const ParityOptions& o) {
  return line("{\"mode\":\"%s\",\"batch\":%d,\"manifest\":%s,\"bad\":%d,\"copies_differ\":%d,\"verdict\":\"%s\",", o.mixed ? "mixed" : o.decode ? "decode" : "prefill", o.batch,
              r.manifest ? "true" : "false", r.bad, r.copies_differ, verdict_name(judge(r, b))) +
         "\"golden\":" + pool_json(r.golden) + ",\"added\":" + pool_json(r.added) + ",\"pooled\":" + pool_json(r.pooled) + ",\"other\":" + pool_json(r.other) +
         (r.mixed ? ",\"alone\":" + pool_json(r.alone) + ",\"alone_other\":" + pool_json(r.alone_other) +
                        line(",\"most_prompts\":%d,\"wide_steps\":%d,\"steps\":%d", r.most_prompts, r.wide_steps, r.steps)
                  : std::string()) +
         "}";
}

}  // namespace parity
}  // namespace ts
