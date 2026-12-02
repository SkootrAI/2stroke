#include "parity/kv_compare.h"

#include <dirent.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>

#include "blocks/kv.h"

namespace ts {
namespace parity {

namespace {

size_t align256(size_t n) { return (n + 255) / 256 * 256; }

struct Sums {
  PoolScore s;
  std::vector<double> kls;
  double top = 0;
  void add(const blocks::ScoreRow& r, const KvCompareOptions& o) {
    s.positions += 1;
    s.agree += r.top[0] == r.ref_top[0];
    s.ties += r.top[0] != r.ref_top[0] && r.margin < o.tie;
    int in = 0;
    for (int i = 0; i < o.top_k; ++i)
      for (int j = 0; j < o.top_k; ++j) in += r.ref_top[i] == r.top[j];
    top += static_cast<double>(in) / o.top_k;
    kls.push_back(r.kl);
    s.max_abs = std::max(s.max_abs, r.max_abs);
  }
  PoolScore done() {
    if (s.positions == 0) return s;
    s.top_k = top / s.positions;
    for (double k : kls) {
      s.mean_kl += k / s.positions;
      s.max_kl = std::isnan(k) || std::isnan(s.max_kl) ? NAN : std::max(s.max_kl, k);
    }
    std::sort(kls.begin(), kls.end(), [](double a, double b) { return std::isnan(b) ? !std::isnan(a) : a < b; });  // NaN last
    const size_t m = kls.size() / 2;
    s.median_kl = kls.size() % 2 ? kls[m] : 0.5 * (kls[m - 1] + kls[m]);
    return s;
  }
};

struct Compare {
  lm::StepCore& fp16;
  lm::StepCore& core;
  backend::Device& dev;
  const KvCompareOptions& opt;
  const ScoreFn& score;
  int vocab = 0, width = 0;  // values compared, rows at once
  backend::Buffer ref, out, h_out;
  KvCompareResult result;
  Sums natural, other;

  size_t row_bytes() const { return static_cast<size_t>(vocab) * 4; }

  Status make() {
    vocab = core.shape().sample_rows;  // the ids that exist
    width = core.options().max_batch;
    if (vocab < blocks::kScoreTop) return invalid_argument("%d logits a row", vocab);
    TS_ASSIGN_OR_RETURN(ref, dev.alloc(align256(static_cast<size_t>(width) * row_bytes())));
    TS_ASSIGN_OR_RETURN(out, dev.alloc(align256(static_cast<size_t>(width) * sizeof(blocks::ScoreRow))));
    TS_ASSIGN_OR_RETURN(h_out, dev.alloc(align256(static_cast<size_t>(width) * sizeof(blocks::ScoreRow)), backend::MemoryKind::kHostPinned));
    return Status::ok();
  }
  // FP16's rows to the reference rows from `first` on.
  Status keep(backend::Stream& st, int first, int rows) {
    const size_t ld = static_cast<size_t>(fp16.shape().logits_ld) * 4;
    for (int r = 0; r < rows; ++r)
      TS_RETURN_IF_ERROR(dev.copy_device_async(ref, static_cast<size_t>(first + r) * row_bytes(), fp16.logits(), static_cast<size_t>(r) * ld, row_bytes(), st));
    return Status::ok();
  }
  Status compare(backend::Stream& st, const float* logits, int ld, int first, int rows) {
    blocks::ScoreArgs a;
    a.logits = logits;
    a.ld = ld;
    a.ref = ref.as<float>() + static_cast<size_t>(first) * static_cast<size_t>(vocab);
    a.ref_ld = a.vocab = vocab;
    a.rows = rows;
    a.out = out.as<blocks::ScoreRow>() + first;
    TS_RETURN_IF_ERROR(score(st, a));
    const size_t n = sizeof(blocks::ScoreRow);
    return dev.copy_to_host_async(h_out.as<uint8_t>() + static_cast<size_t>(first) * n, out, static_cast<size_t>(first) * n, static_cast<size_t>(rows) * n, st);
  }
  void harvest(const GoldenCase& g, CaseScore* c, const std::vector<int>& at) {  // the work is done
    for (size_t r = 0; r < at.size(); ++r) {
      blocks::ScoreRow s;
      std::memcpy(&s, h_out.as<uint8_t>() + r * sizeof s, sizeof s);
      KvRow row;
      row.name = g.name;
      row.position = at[r];
      row.natural = g.natural;
      row.agree = s.top[0] == s.ref_top[0];
      row.tie = !row.agree && s.margin < opt.tie;
      row.bad = s.bad > 0 || s.ref_bad > 0;
      row.kl = s.kl;
      result.rows.push_back(row);
      result.bad += s.bad > 0 || s.ref_bad > 0;
      c->positions += 1;
      c->agree += s.top[0] == s.ref_top[0];
      c->ties += s.top[0] != s.ref_top[0] && s.margin < opt.tie;
      c->max_kl = std::isnan(s.kl) || std::isnan(c->max_kl) ? NAN : std::max(c->max_kl, s.kl);
      c->max_abs = std::max(c->max_abs, s.max_abs);
      (g.natural ? natural : other).add(s, opt);
    }
  }
  Status read_error(lm::StepCore& c, int seq) {
    TS_ASSIGN_OR_RETURN(const uint32_t w, c.device_error(seq));
    result.errors += w != 0;
    return Status::ok();
  }
  // A sequence of each core for one use.
  Status with_pair(int cap, const std::function<Status(int, int)>& work) {
    TS_ASSIGN_OR_RETURN(const int a, fp16.add_sequence(cap));
    auto b = core.add_sequence(cap);
    Status s = b.is_ok() ? work(a, *b) : b.status();
    if (b.is_ok()) {
      if (s.is_ok()) s = read_error(core, *b);
      if (s.is_ok()) s = read_error(fp16, a);
      Status r = core.remove_sequence(*b);
      if (s.is_ok()) s = r;
    }
    Status r = fp16.remove_sequence(a);
    return s.is_ok() ? r : s;
  }

  Status prompt(const GoldenCase& g, const std::vector<int>& positions, CaseScore* c) {
    for (size_t at = 0; at < positions.size(); at += static_cast<size_t>(width)) {
      const std::vector<int> some(positions.begin() + static_cast<long>(at), positions.begin() + static_cast<long>(std::min(positions.size(), at + static_cast<size_t>(width))));
      const int n = some.back() + 1;
      TS_RETURN_IF_ERROR(with_pair(n, [&](int a, int b) -> Status {
        int done = 0;
        TS_RETURN_IF_ERROR(fp16.score_prompt(a, g.ids.data(), n, some, [&](backend::Stream& st, const float*, int, const std::vector<int>& rows) -> Status {
          TS_RETURN_IF_ERROR(keep(st, done, static_cast<int>(rows.size())));
          done += static_cast<int>(rows.size());
          return Status::ok();
        }));
        done = 0;
        TS_RETURN_IF_ERROR(core.score_prompt(b, g.ids.data(), n, some, [&](backend::Stream& st, const float* l, int ld, const std::vector<int>& rows) -> Status {
          TS_RETURN_IF_ERROR(compare(st, l, ld, done, static_cast<int>(rows.size())));
          done += static_cast<int>(rows.size());
          return Status::ok();
        }));
        if (done != static_cast<int>(some.size())) return internal_error("%d rows of %zu positions", done, some.size());
        harvest(g, c, some);
        return Status::ok();
      }));
    }
    return Status::ok();
  }
  Status steps(const GoldenCase& g, const std::vector<int>& positions, CaseScore* c) {
    const int n = positions.back() + 1;
    return with_pair(n, [&](int a, int b) -> Status {
      for (int p = 0; p < n; ++p) {
        const bool scored = std::binary_search(positions.begin(), positions.end(), p);
        auto save = [&](backend::Stream& st, const float*, int, const std::vector<int>&) -> Status { return scored ? keep(st, 0, 1) : Status::ok(); };
        auto check = [&](backend::Stream& st, const float* l, int ld, const std::vector<int>&) -> Status {
          return scored ? compare(st, l, ld, 0, 1) : Status::ok();
        };
        for (int f = 0; f < 2; ++f) {
          lm::StepCore& c_ = f ? core : fp16;
          const int seq = f ? b : a;
          const lm::StepCore::LogitsFn fn = f ? lm::StepCore::LogitsFn(check) : lm::StepCore::LogitsFn(save);
          if (p == 0) TS_RETURN_IF_ERROR(c_.score_prompt(seq, g.ids.data(), 1, scored ? std::vector<int>{0} : std::vector<int>{}, fn));
          else TS_RETURN_IF_ERROR(c_.score_decode({seq}, {g.ids[static_cast<size_t>(p)]}, fn));
        }
        if (scored) harvest(g, c, {p});
      }
      return Status::ok();
    });
  }
};

}  // namespace

Result<GoldenSet> open_ids_set(const std::string& dir) {
  std::vector<std::string> names;
  DIR* d = ::opendir(dir.c_str());
  if (!d) return io_error("%s: %s", dir.c_str(), std::strerror(errno));
  const std::string tail = ".ids.npy";
  while (const dirent* e = ::readdir(d)) {
    const std::string n = e->d_name;
    if (n.size() > tail.size() && n.compare(n.size() - tail.size(), tail.size(), tail) == 0) names.push_back(n);
  }
  ::closedir(d);
  std::sort(names.begin(), names.end());
  GoldenSet set;
  for (const std::string& n : names) {
    TS_ASSIGN_OR_RETURN(std::unique_ptr<NpyFile> f, NpyFile::open(dir + "/" + n, "<i4"));
    if (f->cols() != 1) return invalid_argument("%s: ids of two dimensions", n.c_str());
    GoldenCase c;
    c.name = n.substr(0, n.size() - tail.size());
    for (int64_t i = 0; i < f->rows(); ++i) {
      int32_t id = 0;
      TS_RETURN_IF_ERROR(f->read_row(i, &id));
      c.ids.push_back(id);
    }
    set.cases.push_back(std::move(c));
  }
  if (set.cases.empty()) return not_found("%s: no NAME.ids.npy", dir.c_str());
  return set;
}

Result<lm::LmModel> with_kv_type(const lm::LmModel& base, lm::KvType type, std::unique_ptr<lm::Attention> attention,
                                 std::unique_ptr<lm::Sampler> sampler, std::unique_ptr<lm::CoreOps> ops) {
  const auto* dense = dynamic_cast<const lm::DenseForward*>(base.forward.get());
  if (!dense) return unimplemented("a second KV type over the same weights: not this model");
  lm::DenseModel d = dense->model();
  const blocks::KvLayout& kv = d.state.kv;
  TS_ASSIGN_OR_RETURN(d.state.kv, lm::kv_layout(type, kv.layers, kv.heads, kv.head_dim));
  lm::LmModel m;
  m.id = base.id;
  m.max_context = base.max_context;
  m.prefill_chunk = base.prefill_chunk;
  m.max_prefill_chunk = base.max_prefill_chunk;
  m.kv_auto_limit = base.kv_auto_limit;
  TS_ASSIGN_OR_RETURN(m.forward, lm::DenseForward::create(std::move(d), backend::Buffer(), std::move(attention)));
  m.sampler = std::move(sampler);
  m.ops = std::move(ops);
  return m;
}

Result<ParityBar> kv_bar(const std::string& format) {
  ParityBar b;
  if (format == "fp16") {
    b.top1 = 1.0;
    b.median_kl = 1e-9;
  } else if (format == "fp16+int8" || format == "int8 pair") {
    b.top1 = 0.98;
    b.median_kl = 2e-3;
  } else if (format == "fp16+int4s" || format == "fp16+nvfp4s" || format == "int4" || format == "nvfp4" || format == "turboquant") {
    b.top1 = 0.96;
    b.median_kl = 1e-2;
  } else {
    return invalid_argument("KV format '%s' has no bar", format.c_str());
  }
  return b;
}

Status keep_prompts(const std::vector<std::string>& names, GoldenSet* set) {
  std::vector<GoldenCase> kept;
  for (const std::string& n : names) {
    auto it = std::find_if(set->cases.begin(), set->cases.end(), [&](const GoldenCase& c) { return c.name == n; });
    if (it == set->cases.end()) return not_found("no prompt '%s' (or twice)", n.c_str());
    kept.push_back(std::move(*it));
    set->cases.erase(it);
  }
  set->cases = std::move(kept);
  return Status::ok();
}

std::string rows_text(const KvCompareResult& r, const std::string& format, const std::string& pool) {
  std::string out = "# kv rows 1\t" + format + "\t" + pool + "\terrors " + std::to_string(r.errors) + "\n";
  char b[256];
  for (const KvRow& x : r.rows) {
    std::snprintf(b, sizeof b, "\t%d\t%d\t%d\t%d\t%d\t%.17g\n", x.position, x.natural, x.agree, x.tie, x.bad, x.kl);
    out += x.name + b;
  }
  return out;
}

Verdict judge(const KvCompareResult& r, const ParityBar& b) {
  if (r.errors > 0) return Verdict::kFail;
  return judge(r.natural, r.bad, b);
}

Result<KvCompareResult> run_kv_compare(lm::StepCore& fp16, lm::StepCore& core, backend::Device& device, const GoldenSet& set,
                                       const KvCompareOptions& o, const ScoreFn& score) {
  if (!score) return invalid_argument("KV comparison: no scoring");
  if (fp16.kv().layout().codec != blocks::kKvFp16) return invalid_argument("KV comparison: the first core has KV %s, not fp16", fp16.kv().layout().format.c_str());
  const lm::ModelShape a = fp16.shape(), b = core.shape();
  if (a.logits_ld != b.logits_ld || a.sample_rows != b.sample_rows || a.embed_rows != b.embed_rows || fp16.options().max_batch != core.options().max_batch ||
      fp16.options().max_context != core.options().max_context || fp16.options().prefill_chunk != core.options().prefill_chunk)
    return invalid_argument("KV comparison: the two cores are not alike");
  if (o.top_k < 1 || o.top_k > blocks::kScoreTop) return invalid_argument("top-k %d", o.top_k);
  if (set.cases.empty()) return invalid_argument("KV comparison: no prompts");
  for (const GoldenCase& g : set.cases) {
    if (g.ids.empty() || static_cast<int>(g.ids.size()) > core.options().max_context)
      return invalid_argument("%s: %zu ids, the context is %d", g.name.c_str(), g.ids.size(), core.options().max_context);
    for (int32_t id : g.ids)
      if (id < 0 || id >= core.shape().embed_rows) return invalid_argument("%s: id %d is not one of %d", g.name.c_str(), id, core.shape().embed_rows);
  }
  Compare c{fp16, core, device, o, score, 0, 0, {}, {}, {}, {}, {}, {}};
  TS_RETURN_IF_ERROR(c.make());
  Status s;
  for (const GoldenCase& g : set.cases) {
    std::vector<int> positions = g.positions();
    if (g.pieces.empty())
      for (int p = 0; p < static_cast<int>(g.ids.size()); ++p) positions.push_back(p);
    CaseScore cs;
    cs.name = g.name;
    cs.natural = g.natural;
    if (s.is_ok()) s = (o.decode ? c.steps(g, positions, &cs) : c.prompt(g, positions, &cs)).with_context(g.name);
    c.result.cases.push_back(cs);
  }
  TS_RETURN_IF_ERROR(s);
  c.result.natural = c.natural.done();
  c.result.other = c.other.done();
  return std::move(c.result);
}

std::vector<std::string> report(const KvCompareResult& r, const ParityBar& bar, const std::string& format, const std::string& pool) {
  std::vector<std::string> out;
  char b[512];
  for (const CaseScore& c : r.cases) {
    std::snprintf(b, sizeof b, "  %-24s %5d positions  agree %5d  ties %3d  max KL %.3e  max |dlogit| %.3f%s", c.name.c_str(), c.positions, c.agree, c.ties,
                  c.max_kl, static_cast<double>(c.max_abs), c.natural ? "" : "  (not pooled)");
    out.push_back(b);
  }
  const auto line = [&](const char* what, const PoolScore& p) {
    std::snprintf(b, sizeof b, "%s, %s against fp16, %s: %d positions, top-1 %.2f %% (%d ties), top-k %.4f, KL median %.3e mean %.3e max %.3e", pool.c_str(),
                  format.c_str(), what, p.positions, 100 * p.top1(), p.ties, p.top_k, p.median_kl, p.mean_kl, p.max_kl);
    out.push_back(b);
  };
  line("pooled", r.natural);
  if (r.other.positions) line("not pooled", r.other);
  std::snprintf(b, sizeof b, "%s: %s (bar: top-1 %.0f %%, KL median %.0e, %d positions; rows not finite %d, sequences with an error %d)", pool.c_str(),
                verdict_name(judge(r, bar)), 100 * bar.top1, bar.median_kl, bar.min_positions, r.bad, r.errors);
  out.push_back(b);
  return out;
}

}  // namespace parity
}  // namespace ts
