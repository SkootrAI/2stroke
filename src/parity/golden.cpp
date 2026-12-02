#include "parity/golden.h"

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>

#include "server/json.h"

namespace ts {
namespace parity {

namespace {

Status read_at(int fd, uint64_t at, void* out, size_t n, const std::string& path) {
  uint8_t* p = static_cast<uint8_t*>(out);
  while (n > 0) {
    const ssize_t r = ::pread(fd, p, n, static_cast<off_t>(at));
    if (r < 0 && errno == EINTR) continue;
    if (r < 0) return io_error("%s: %s", path.c_str(), std::strerror(errno));
    if (r == 0) return invalid_argument("%s: the file is too short", path.c_str());
    p += r;
    at += static_cast<uint64_t>(r);
    n -= static_cast<size_t>(r);
  }
  return Status::ok();
}

bool ends_with(const std::string& s, const std::string& tail) {
  return s.size() >= tail.size() && s.compare(s.size() - tail.size(), tail.size(), tail) == 0;
}

// The numbers of "'shape': (a, b), ".
bool parse_shape(const std::string& header, std::vector<int64_t>* out) {
  const size_t key = header.find("'shape':");
  const size_t open = key == std::string::npos ? key : header.find('(', key);
  const size_t close = open == std::string::npos ? open : header.find(')', open);
  if (close == std::string::npos) return false;
  size_t at = open + 1;
  while (at < close) {
    while (at < close && (header[at] == ' ' || header[at] == ',')) ++at;
    if (at >= close) break;
    char* end = nullptr;
    const long long v = std::strtoll(header.c_str() + at, &end, 10);
    const size_t next = static_cast<size_t>(end - header.c_str());
    if (next == at || v < 1 || v > (int64_t{1} << 31)) return false;
    out->push_back(v);
    at = next;
  }
  return !out->empty();
}

}  // namespace

NpyFile::~NpyFile() {
  if (fd_ >= 0) ::close(fd_);
}

Result<std::unique_ptr<NpyFile>> NpyFile::open(const std::string& path, const char* descr) {
  std::unique_ptr<NpyFile> f(new NpyFile());
  f->path_ = path;
  f->fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (f->fd_ < 0) return io_error("%s: %s", path.c_str(), std::strerror(errno));
  struct stat st;
  if (::fstat(f->fd_, &st) != 0 || !S_ISREG(st.st_mode)) return invalid_argument("%s: not a regular file", path.c_str());
  unsigned char head[10];
  TS_RETURN_IF_ERROR(read_at(f->fd_, 0, head, sizeof head, path));
  if (std::memcmp(head, "\x93NUMPY\x01\x00", 8) != 0) return invalid_argument("%s: not a version 1.0 .npy file", path.c_str());
  const size_t n = static_cast<size_t>(head[8]) | static_cast<size_t>(head[9]) << 8;
  std::string h(n, '\0');
  TS_RETURN_IF_ERROR(read_at(f->fd_, 10, &h[0], n, path));
  if (h.find("'descr': '" + std::string(descr) + "'") == std::string::npos || h.find("'fortran_order': False") == std::string::npos)
    return invalid_argument("%s: not a C-order %s array", path.c_str(), descr);
  std::vector<int64_t> shape;
  if (!parse_shape(h, &shape) || shape.size() > 2) return invalid_argument("%s: its shape is not one or two positive sizes", path.c_str());
  f->rows_ = shape[0];
  f->cols_ = shape.size() == 2 ? shape[1] : 1;
  f->data_ = 10 + n;
  const uint64_t want = f->data_ + static_cast<uint64_t>(f->rows_) * static_cast<uint64_t>(f->cols_) * 4;
  if (static_cast<uint64_t>(st.st_size) != want)
    return invalid_argument("%s: %llu bytes, its shape needs %llu", path.c_str(), static_cast<unsigned long long>(st.st_size), static_cast<unsigned long long>(want));
  return f;
}

Status NpyFile::read_row(int64_t row, void* out) const {
  if (row < 0 || row >= rows_) return out_of_range("%s: row %lld of %lld", path_.c_str(), static_cast<long long>(row), static_cast<long long>(rows_));
  const size_t n = static_cast<size_t>(cols_) * 4;
  return read_at(fd_, data_ + static_cast<uint64_t>(row) * n, out, n, path_);
}

Result<GoldenSet> open_golden_set(const std::string& dir) {
  std::vector<std::string> names;
  {
    DIR* d = ::opendir(dir.c_str());
    if (!d) return io_error("%s: %s", dir.c_str(), std::strerror(errno));
    while (const dirent* e = ::readdir(d))
      if (ends_with(e->d_name, ".npy")) names.push_back(e->d_name);
    ::closedir(d);
  }
  std::sort(names.begin(), names.end());
  GoldenSet set;
  for (const std::string& n : names) {
    const size_t at = n.find(".logits");
    if (at == std::string::npos || at == 0) continue;
    GoldenCase c;
    c.name = n.substr(0, at);
    const std::string tail = n.substr(at);
    if (tail != ".logits.npy" && tail.compare(0, 12, ".logits_last") != 0) continue;
    TS_ASSIGN_OR_RETURN(std::unique_ptr<NpyFile> ids, NpyFile::open(dir + "/" + c.name + ".ids.npy", "<i4"));
    if (ids->cols() != 1) return invalid_argument("%s: ids of two dimensions", c.name.c_str());
    for (int64_t i = 0; i < ids->rows(); ++i) {
      int32_t id = 0;
      TS_RETURN_IF_ERROR(ids->read_row(i, &id));
      c.ids.push_back(id);
    }
    GoldenPiece piece;
    piece.file = n;
    TS_ASSIGN_OR_RETURN(piece.logits, NpyFile::open(dir + "/" + n, "<f4"));
    const int64_t T = static_cast<int64_t>(c.ids.size()), rows = piece.logits->rows();
    if (rows > T || (tail == ".logits.npy" && rows != T))
      return invalid_argument("%s: %lld logit rows for %lld ids", n.c_str(), static_cast<long long>(rows), static_cast<long long>(T));
    piece.first = static_cast<int>(T - rows);
    piece.rows = static_cast<int>(rows);
    if (set.vocab != 0 && piece.logits->cols() != set.vocab)
      return invalid_argument("%s: %lld logits a row, another file has %d", n.c_str(), static_cast<long long>(piece.logits->cols()), set.vocab);
    set.vocab = static_cast<int>(piece.logits->cols());
    for (const GoldenCase& o : set.cases)
      if (o.name == c.name) return invalid_argument("%s: two files of logits", c.name.c_str());
    c.pieces.push_back(std::move(piece));
    set.cases.push_back(std::move(c));
  }
  if (set.cases.empty()) return not_found("%s: no reference logits (NAME.logits.npy with NAME.ids.npy)", dir.c_str());
  return set;
}

std::vector<int> GoldenCase::positions() const {
  std::vector<int> p;
  for (const GoldenPiece& x : pieces)
    for (int r = 0; r < x.rows; ++r) p.push_back(x.first + r);
  return p;
}

const GoldenPiece* GoldenCase::piece_of(int position) const {
  for (const GoldenPiece& x : pieces)
    if (position >= x.first && position < x.first + x.rows) return &x;
  return nullptr;
}

int distinct_prefixes(const GoldenSet& set, bool natural_only) {
  std::set<std::vector<int32_t>> seen;
  for (const GoldenCase& c : set.cases)
    if (c.natural || !natural_only)
      for (int p : c.positions()) seen.insert(std::vector<int32_t>(c.ids.begin(), c.ids.begin() + p + 1));
  return static_cast<int>(seen.size());
}

Status add_score_rows(const std::string& dir, GoldenSet* set) {
  const std::string path = dir + "/MANIFEST.json";
  std::string text;
  {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return io_error("%s: %s", path.c_str(), std::strerror(errno));
    struct stat st;
    Status s;
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size > (1 << 20)) {
      s = invalid_argument("%s: not a regular file of at most 1 MiB", path.c_str());
    } else {
      text.resize(static_cast<size_t>(st.st_size));
      s = read_at(fd, 0, &text[0], text.size(), path);
    }
    ::close(fd);
    TS_RETURN_IF_ERROR(s);
  }
  auto parsed = json::parse(text);
  if (!parsed.is_ok()) return parsed.status().with_context(path);
  auto bad = [&](const std::string& what) { return invalid_argument("%s: %s", path.c_str(), what.c_str()); };
  if (!parsed->is_object()) return bad("not an object");
  const json::Value* pieces = nullptr;
  int64_t positions = -1, natural = -1, distinct = -1;
  for (const json::Member& m : parsed->as_object()) {
    int64_t* number = m.key == "positions" ? &positions : m.key == "natural_text_positions" ? &natural : m.key == "distinct_prefixes" ? &distinct : nullptr;
    if (number) {
      if (!m.value.get_int64(number)) return bad("'" + m.key + "' is not an integer");
    } else if (m.key == "pieces") {
      if (!m.value.is_array()) return bad("'pieces' is not an array");
      pieces = &m.value;
    } else if (m.key != "what" && m.key != "golden" && m.key != "cpuref") {
      return bad("unknown key '" + m.key + "'");
    }
  }
  if (!pieces || positions < 0 || natural < 0 || distinct < 0) return bad("'pieces', 'positions', 'natural_text_positions' and 'distinct_prefixes' are needed");

  std::set<std::string> golden_seen, files;
  std::map<std::string, bool> is_natural;
  int64_t total = 0, total_natural = 0;
  for (const json::Value& v : pieces->as_array()) {
    if (!v.is_object()) return bad("a piece is not an object");
    std::string prompt, file, source;
    int64_t first = -1, rows = -1;
    int text_flag = -1;
    for (const json::Member& m : v.as_object()) {
      std::string* str = m.key == "prompt" ? &prompt : m.key == "file" ? &file : m.key == "source" ? &source : nullptr;
      if (str) {
        if (!m.value.is_string()) return bad("'" + m.key + "' of a piece is not a string");
        *str = m.value.as_string();
      } else if (m.key == "first_row" || m.key == "rows") {
        if (!m.value.get_int64(m.key == "rows" ? &rows : &first)) return bad("'" + m.key + "' of a piece is not an integer");
      } else if (m.key == "natural_text") {
        if (!m.value.is_bool()) return bad("'natural_text' of a piece is not a boolean");
        text_flag = m.value.as_bool();
      } else {
        return bad("unknown key '" + m.key + "' of a piece");
      }
    }
    if (prompt.empty() || file.empty() || source.empty() || first < 0 || rows < 1 || text_flag < 0) return bad("a piece is incomplete");
    GoldenCase* c = nullptr;
    for (GoldenCase& x : set->cases)
      if (x.name == prompt) c = &x;
    if (!c) return bad("a piece of '" + prompt + "', which has no golden ids and logits");
    if (first > static_cast<int64_t>(c->ids.size()) || rows > static_cast<int64_t>(c->ids.size()) - first)
      return bad(file + ": rows outside the prompt");
    const auto known = is_natural.emplace(prompt, text_flag != 0);
    if (known.first->second != (text_flag != 0)) return bad("'" + prompt + "' is natural text in one piece and not in another");
    total += rows;
    total_natural += text_flag ? rows : 0;
    if (source == "golden") {
      const GoldenPiece& g = c->pieces[0];
      bool match = false;
      for (const GoldenPiece& x : c->pieces) match = match || (x.source == RowSource::kGolden && x.file == file && x.first == first && x.rows == rows);
      if (!match) return bad(file + " is not the golden piece of '" + prompt + "' (" + g.file + ")");
      if (!golden_seen.insert(file).second) return bad(file + " is listed twice");
      continue;
    }
    if (source != "cpuref") return bad("unknown source '" + source + "'");
    const std::string want = prompt + ".rows" + std::to_string(first) + "-" + std::to_string(first + rows - 1) + ".cpuref_logits.npy";
    if (file != want) return bad(file + ": its name should be " + want);
    for (const GoldenPiece& x : c->pieces)
      if (first < x.first + x.rows && x.first < first + rows) return bad(file + ": rows that " + x.file + " already has");
    GoldenPiece p;
    p.source = RowSource::kAdded;
    p.first = static_cast<int>(first);
    p.rows = static_cast<int>(rows);
    p.file = file;
    TS_ASSIGN_OR_RETURN(p.logits, NpyFile::open(dir + "/" + file, "<f4"));
    if (p.logits->rows() != rows || p.logits->cols() != set->vocab)
      return bad(file + " is [" + std::to_string(p.logits->rows()) + ", " + std::to_string(p.logits->cols()) + "], it should be [" + std::to_string(rows) + ", " +
                 std::to_string(set->vocab) + "]");
    files.insert(file);
    c->pieces.push_back(std::move(p));
    std::sort(c->pieces.begin(), c->pieces.end(), [](const GoldenPiece& a, const GoldenPiece& b) { return a.first < b.first; });
  }
  for (GoldenCase& c : set->cases) {
    for (const GoldenPiece& x : c.pieces)
      if (x.source == RowSource::kGolden && !golden_seen.count(x.file)) return bad("the golden piece " + x.file + " is not listed");
    c.natural = is_natural[c.name];
  }
  DIR* d = ::opendir(dir.c_str());
  if (!d) return io_error("%s: %s", dir.c_str(), std::strerror(errno));
  std::string stray;
  while (const dirent* e = ::readdir(d))
    if (ends_with(e->d_name, ".cpuref_logits.npy") && !files.count(e->d_name)) stray = e->d_name;
  ::closedir(d);
  if (!stray.empty()) return bad("does not list " + stray);
  const int unique = distinct_prefixes(*set, false);
  if (total != positions || total_natural != natural || unique != distinct)
    return bad("its totals (" + std::to_string(positions) + " positions, " + std::to_string(natural) + " natural, " + std::to_string(distinct) +
               " distinct) are not those of its pieces (" + std::to_string(total) + ", " + std::to_string(total_natural) + ", " + std::to_string(unique) + ")");
  set->manifest = true;
  return Status::ok();
}

}  // namespace parity
}  // namespace ts
