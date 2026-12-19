#include "weights/hf_folder.h"

#include <dirent.h>
#include <fcntl.h>
#include <limits.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace ts {
namespace weights {

namespace {

constexpr const char* kIndexName = "model.safetensors.index.json";
constexpr const char* kAltIndexName = "consolidated.safetensors.index.json";
constexpr const char* kSingleName = "model.safetensors";
constexpr const char* kAltSingleName = "consolidated.safetensors";
constexpr const char* kTextFiles[] = {"tokenizer.json",   "tekken.json",           "tokenizer_config.json",
                                      "vocab.json",       "merges.txt",            "added_tokens.json",
                                      "special_tokens_map.json", "chat_template.jinja"};

bool ends_with(std::string_view s, std::string_view tail) {
  return s.size() >= tail.size() && s.substr(s.size() - tail.size()) == tail;
}

unsigned long long ull(uint64_t v) { return static_cast<unsigned long long>(v); }

class Fd {
 public:
  explicit Fd(int fd = -1) : fd_(fd) {}
  ~Fd() {
    if (fd_ >= 0) ::close(fd_);
  }
  Fd(Fd&& o) noexcept : fd_(std::exchange(o.fd_, -1)) {}
  Fd(const Fd&) = delete;
  Fd& operator=(const Fd&) = delete;
  int get() const { return fd_; }

 private:
  int fd_;
};

struct OpenFile {
  Fd fd;
  uint64_t size = 0;
  std::string path;  // resolved
  uint64_t dev = 0, inode = 0;
  int64_t mtime_s = 0, mtime_ns = 0;
};

// The blobs directory of a Hugging Face download cache, if `dir` (resolved) is a snapshot of one, else "":
//   <root>/models--ORG--NAME/snapshots/REVISION/<files>, links to ../../blobs/HASH
// Only the layout counts, and blobs must be a directory of its own, not a link to another place.
std::string cache_blobs(const std::string& dir) {
  const size_t rev = dir.rfind('/');
  if (rev == std::string::npos || rev == 0) return "";
  const size_t snap = dir.rfind('/', rev - 1);
  if (snap == std::string::npos || snap == 0 || dir.compare(snap + 1, rev - snap - 1, "snapshots") != 0) return "";
  const size_t repo = dir.rfind('/', snap - 1);
  if (repo == std::string::npos || dir.compare(repo + 1, 8, "models--") != 0) return "";
  const std::string blobs = dir.substr(0, snap) + "/blobs";
  struct stat st;
  if (::lstat(blobs.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) return "";
  return blobs;
}

// A blob's name is the hash the download was checked against: 40 or 64 lower-case hex digits.
bool is_blob(const std::string& real, const std::string& blobs) {
  if (blobs.empty() || real.compare(0, blobs.size() + 1, blobs + "/") != 0) return false;
  const std::string n = real.substr(blobs.size() + 1);
  return (n.size() == 40 || n.size() == 64) && n.find_first_not_of("0123456789abcdef") == std::string::npos;
}

// Opens dir/name. `name` is one path component. The file must be regular and, after symlinks, inside `dir` (which is
// already resolved), or a blob of the download cache that `dir` is a snapshot of. The file that was checked is the file that is open: later changes of the name do not matter.
// kNotFound only if there is no such entry.
Result<OpenFile> open_inside(const std::string& dir, const std::string& name) {
  const std::string path = dir + "/" + name;
  struct stat link;
  if (::lstat(path.c_str(), &link) != 0) {
    if (errno == ENOENT) return not_found("%s: no such file in the model folder", shown(name).c_str());
    return io_error("%s: lstat: %s", shown(name).c_str(), std::strerror(errno));
  }
  char buf[PATH_MAX];
  if (!::realpath(path.c_str(), buf))
    return invalid_argument("%s: broken link or unreadable path: %s", shown(name).c_str(), std::strerror(errno));
  const std::string real = buf;
  const std::string prefix = dir == "/" ? dir : dir + "/";
  if (real.compare(0, prefix.size(), prefix) != 0 && !is_blob(real, cache_blobs(dir)))
    return invalid_argument("%s: is a symlink out of the model folder (to '%s'); only files inside the folder, and the blobs "
                            "of the download cache it belongs to, are read",
                            shown(name).c_str(), shown(real).c_str());
  struct stat st;
  // stat before open: opening a device or a pipe can block or have side effects.
  if (::stat(real.c_str(), &st) != 0) return io_error("%s: stat: %s", shown(name).c_str(), std::strerror(errno));
  if (!S_ISREG(st.st_mode)) return invalid_argument("%s: is not a regular file", shown(name).c_str());
  OpenFile f{Fd(::open(real.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOFOLLOW)), 0, real, 0, 0, 0, 0};
  if (f.fd.get() < 0) return io_error("%s: open: %s", shown(name).c_str(), std::strerror(errno));
  struct stat now;
  if (::fstat(f.fd.get(), &now) != 0) return io_error("%s: fstat: %s", shown(name).c_str(), std::strerror(errno));
  if (!S_ISREG(now.st_mode) || now.st_dev != st.st_dev || now.st_ino != st.st_ino)
    return invalid_argument("%s: changed while it was opened", shown(name).c_str());
  f.size = static_cast<uint64_t>(now.st_size);
  f.dev = static_cast<uint64_t>(now.st_dev);
  f.inode = static_cast<uint64_t>(now.st_ino);
#if defined(__APPLE__)
  f.mtime_s = now.st_mtimespec.tv_sec;
  f.mtime_ns = now.st_mtimespec.tv_nsec;
#else
  f.mtime_s = now.st_mtim.tv_sec;
  f.mtime_ns = now.st_mtim.tv_nsec;
#endif
  return f;
}

Status read_exact(int fd, uint64_t offset, char* out, size_t n) {
  while (n > 0) {
    const ssize_t r = ::pread(fd, out, n, static_cast<off_t>(offset));
    if (r < 0 && errno == EINTR) continue;
    if (r < 0) return io_error("read: %s", std::strerror(errno));
    if (r == 0) return invalid_argument("file became shorter while it was read");
    out += r;
    offset += static_cast<uint64_t>(r);
    n -= static_cast<size_t>(r);
  }
  return Status::ok();
}

// Reads a small file. Absent: kNotFound.
Result<std::string> read_text(const std::string& dir, const std::string& name, size_t max_bytes) {
  TS_ASSIGN_OR_RETURN(OpenFile f, open_inside(dir, name));
  if (f.size > max_bytes)
    return resource_exhausted("%s: %llu bytes, the limit is %zu", name.c_str(), ull(f.size), max_bytes);
  std::string text(static_cast<size_t>(f.size), '\0');
  Status s = read_exact(f.fd.get(), 0, &text[0], text.size());
  if (!s.is_ok()) return s.with_context(name);
  return text;
}

// The safetensors JSON is parsed into a tree before any count is known, so its memory is bounded here first: the number
// of commas bounds the number of values (nesting is limited by the reader).
Status check_header_size(const OpenFile& f, size_t* bytes_left, uint64_t* commas_left, const HfLimits& limits) {
  if (f.size < 8) return Status::ok();  // the reader gives the error
  unsigned char b[8];
  TS_RETURN_IF_ERROR(read_exact(f.fd.get(), 0, reinterpret_cast<char*>(b), 8));
  uint64_t n = 0;
  for (int i = 0; i < 8; ++i) n |= static_cast<uint64_t>(b[i]) << (8 * i);
  if (n > f.size - 8) return Status::ok();  // same
  if (n > *bytes_left)
    return resource_exhausted("safetensors headers are over the limit of %zu bytes in all", limits.max_header_bytes);
  *bytes_left -= static_cast<size_t>(n);
  char buf[16384];
  for (uint64_t at = 0; at < n;) {
    const size_t k = static_cast<size_t>(std::min<uint64_t>(sizeof buf, n - at));
    TS_RETURN_IF_ERROR(read_exact(f.fd.get(), 8 + at, buf, k));
    const uint64_t c = static_cast<uint64_t>(std::count(buf, buf + k, ','));
    if (c > *commas_left)
      return resource_exhausted("safetensors headers describe more than the limit of %zu tensors", limits.max_tensors);
    *commas_left -= c;
    at += k;
  }
  return Status::ok();
}

std::string join(const std::vector<std::string>& v, size_t max = 8) {
  std::string s;
  for (size_t i = 0; i < v.size() && i < max; ++i) s += (i ? ", " : "") + shown(v[i]);
  if (v.size() > max) s += ", and " + std::to_string(v.size() - max) + " more";
  return s;
}

}  // namespace

std::string shown(std::string_view text, size_t max) {
  std::string s;
  for (char c : text.substr(0, max)) s += (c >= 0x20 && c < 0x7f) ? c : '?';
  if (text.size() > max) s += "...";
  return s;
}

Status check_shard_name(std::string_view name) {
  bool ok = !name.empty() && name.size() <= 255 && name[0] != '.' && ends_with(name, ".safetensors");
  for (char c : name) {
    ok = ok && ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' || c == '_' ||
                c == '-');
  }
  if (!ok)
    return invalid_argument("'%s' is not a shard file name: supported is a plain NAME.safetensors with letters, digits, "
                            "'.', '_' and '-', inside the model folder",
                            shown(name).c_str());
  return Status::ok();
}

Result<HfIndex> parse_hf_index(std::string_view text, const HfLimits& limits) {
  json::ParseOptions po;
  po.max_bytes = limits.max_index_bytes;
  po.max_values = limits.max_tensors + 64;
  po.max_depth = 4;
  auto parsed = json::parse(text, po);
  if (!parsed.is_ok()) return parsed.status();
  if (!parsed->is_object()) return invalid_argument("not a JSON object");
  HfIndex out;
  const json::Value* map = nullptr;
  for (const json::Member& m : parsed->as_object()) {
    if (m.key == "weight_map") {
      if (!m.value.is_object())
        return invalid_argument("'weight_map' is a JSON %s, supported: an object", json::type_name(m.value.type()));
      map = &m.value;
    } else if (m.key == "metadata") {
      if (!m.value.is_object())
        return invalid_argument("'metadata' is a JSON %s, supported: an object", json::type_name(m.value.type()));
      for (const json::Member& kv : m.value.as_object()) {
        uint64_t n = 0;
        if (kv.key == "total_size") {
          if (!kv.value.get_uint64(&n)) {
            if (kv.value.is_number() && std::isfinite(kv.value.as_double()) && kv.value.as_double() >= 0.0 &&
                std::floor(kv.value.as_double()) == kv.value.as_double()) {
              n = static_cast<uint64_t>(kv.value.as_double());
            } else {
              return invalid_argument("metadata.total_size is not a non-negative integer");
            }
          }
          out.has_total_size = true;
          out.total_size = n;
        } else if (kv.key == "total_parameters") {
          // Counts stored elements of some dtypes only: not checkable, not used.
          if (!kv.value.get_uint64(&n)) return invalid_argument("metadata.total_parameters is not a non-negative integer");
        } else {
          return invalid_argument("unknown key 'metadata.%s'; supported: total_size, total_parameters",
                                  shown(kv.key).c_str());
        }
      }
    } else {
      return invalid_argument("unknown key '%s'; supported: metadata, weight_map", shown(m.key).c_str());
    }
  }
  if (!map) return invalid_argument("no 'weight_map'");
  if (map->size() == 0) return invalid_argument("'weight_map' is empty");
  if (map->size() > limits.max_tensors)
    return resource_exhausted("'weight_map' has %zu tensors, the limit is %zu", map->size(), limits.max_tensors);
  std::map<std::string, size_t> ids;
  for (const json::Member& m : map->as_object()) {
    if (!m.value.is_string()) return invalid_argument("weight_map entry '%s' is not a string", shown(m.key).c_str());
    const std::string& file = m.value.as_string();
    if (ids.emplace(file, 0).second) {
      Status s = check_shard_name(file);
      if (!s.is_ok()) return s.with_context("weight_map entry '" + shown(m.key) + "'");
      if (ids.size() > limits.max_shards)
        return resource_exhausted("'weight_map' names more than %zu shards", limits.max_shards);
    }
  }
  for (auto& kv : ids) {
    kv.second = out.shards.size();
    out.shards.push_back(kv.first);
  }
  for (const json::Member& m : map->as_object()) out.shard_of_tensor[m.key] = ids[m.value.as_string()];
  return out;
}

Status check_hf_index(const HfIndex& index, const std::vector<const std::vector<StTensor>*>& per_shard) {
  if (per_shard.size() != index.shards.size()) return internal_error("shard count");
  std::map<std::string_view, size_t> found;  // tensor -> shard that has it
  uint64_t bytes = 0;
  for (size_t s = 0; s < per_shard.size(); ++s) {
    for (const StTensor& t : *per_shard[s]) {
      auto ins = found.emplace(t.name, s);
      if (!ins.second)
        return invalid_argument("tensor '%s' is in two shards, %s and %s", shown(t.name).c_str(),
                                index.shards[ins.first->second].c_str(), index.shards[s].c_str());
      auto it = index.shard_of_tensor.find(t.name);
      if (it == index.shard_of_tensor.end())
        return invalid_argument("tensor '%s' in shard %s is not in the index", shown(t.name).c_str(),
                                index.shards[s].c_str());
      if (it->second != s)
        return invalid_argument("tensor '%s' is in shard %s, but the index names %s", shown(t.name).c_str(),
                                index.shards[s].c_str(), index.shards[it->second].c_str());
      bytes += t.nbytes;  // no overflow: the sum of mapped bytes
    }
  }
  for (const auto& kv : index.shard_of_tensor)
    if (!found.count(kv.first))
      return invalid_argument("the index names tensor '%s' in shard %s, but the shard does not have it",
                              shown(kv.first).c_str(), index.shards[kv.second].c_str());
  // Some exporters (e.g. ModelOpt) record total shard file size (including safetensors JSON headers)
  // in metadata.total_size rather than raw tensor payload bytes; allow up to 16 MiB of header overhead.
  if (index.has_total_size && (index.total_size < bytes || index.total_size - bytes > (uint64_t{16} << 20)))
    return invalid_argument("index total_size is %llu, but the shards hold %llu tensor bytes", ull(index.total_size),
                            ull(bytes));
  return Status::ok();
}

Result<TensorList> TensorList::make(std::vector<StTensor> tensors, const HfLimits& limits) {
  if (tensors.empty()) return invalid_argument("no tensors");
  if (tensors.size() > limits.max_tensors)
    return resource_exhausted("%zu tensors, the limit is %zu", tensors.size(), limits.max_tensors);
  std::sort(tensors.begin(), tensors.end(), [](const StTensor& a, const StTensor& b) { return a.name < b.name; });
  for (size_t i = 0; i < tensors.size(); ++i) {
    const std::string& n = tensors[i].name;
    bool ok = !n.empty() && n.size() <= limits.max_tensor_name;
    for (char c : n) ok = ok && c > 0x20 && c < 0x7f;
    if (!ok)
      return invalid_argument("tensor name '%s' is empty, longer than %zu bytes or not printable ASCII", shown(n).c_str(),
                              limits.max_tensor_name);
    if (i && tensors[i - 1].name == n) return invalid_argument("tensor '%s' appears twice", shown(n).c_str());
  }
  TensorList l;
  l.tensors_ = std::move(tensors);
  return l;
}

size_t TensorList::index_of(std::string_view name) const {
  auto it = std::lower_bound(tensors_.begin(), tensors_.end(), name,
                             [](const StTensor& t, std::string_view n) { return t.name < n; });
  return it != tensors_.end() && it->name == name ? static_cast<size_t>(it - tensors_.begin()) : npos;
}

const StTensor* TensorList::find(std::string_view name) const {
  const size_t i = index_of(name);
  return i == npos ? nullptr : &tensors_[i];
}

std::string HfFolder::text_file(const std::string& name) const {
  auto it = text_files_.find(name);
  return it == text_files_.end() ? std::string() : it->second;
}

Result<std::string> HfFolder::text(const std::string& name) const {
  auto it = text_files_.find(name);
  if (it == text_files_.end()) return not_found("%s: the model folder has no such file", shown(name).c_str());
  auto r = read_text(dir_, name, static_cast<size_t>(limits_.max_tokenizer_bytes));
  if (!r.is_ok() && r.status().code() == StatusCode::kNotFound && name == "tokenizer.json") {
    auto tk = text_files_.find("tekken.json");
    if (tk != text_files_.end() && tk->second == it->second)
      return read_text(dir_, "tekken.json", static_cast<size_t>(limits_.max_tokenizer_bytes));
  }
  return r;
}

Result<std::string> HfFolder::extra_text(const std::string& name, size_t max_bytes) const {
  return read_text(dir_, name, max_bytes);
}

std::string HfFolder::cache_revision() const {
  return cache_blobs(dir_).empty() ? std::string() : dir_.substr(dir_.rfind('/') + 1);
}

Status HfFolder::open(const std::string& dir, const HfLimits& limits) { return open_files(dir, limits, true); }

Status HfFolder::open_texts(const std::string& dir, const HfLimits& limits) { return open_files(dir, limits, false); }

Status HfFolder::open_files(const std::string& dir, const HfLimits& limits, bool weights) {
  *this = HfFolder();
  if (dir.empty()) return invalid_argument("model folder: empty path");
  char buf[PATH_MAX];
  if (!::realpath(dir.c_str(), buf))
    return io_error("model folder '%s': %s", shown(dir).c_str(), std::strerror(errno));
  HfFolder f;
  f.dir_ = buf;
  f.limits_ = limits;
  auto in_dir = [&](Status s) { return s.with_context("model folder " + f.dir_); };

  // What is there. Only names; only names we know are opened.
  std::vector<std::string> weight_files, index_files, other_weights;
  {
    DIR* d = ::opendir(f.dir_.c_str());
    if (!d) return io_error("model folder '%s': %s", f.dir_.c_str(), std::strerror(errno));
    size_t entries = 0;
    bool too_many = false;
    while (const dirent* e = ::readdir(d)) {
      const std::string n = e->d_name;
      if (n == "." || n == "..") continue;
      if (++entries > limits.max_dir_entries) {
        too_many = true;
        break;
      }
      if (ends_with(n, ".safetensors")) weight_files.push_back(n);
      else if (ends_with(n, ".safetensors.index.json")) index_files.push_back(n);
      else if (ends_with(n, ".bin") || ends_with(n, ".gguf") || ends_with(n, ".pt") || ends_with(n, ".pth") ||
               ends_with(n, ".2sw") || ends_with(n, ".bin.index.json"))
        other_weights.push_back(n);
    }
    ::closedir(d);
    if (too_many) return in_dir(resource_exhausted("more than %zu directory entries", limits.max_dir_entries));
  }
  std::sort(weight_files.begin(), weight_files.end());
  std::sort(index_files.begin(), index_files.end());
  std::sort(other_weights.begin(), other_weights.end());

  // Configs and text files.
  struct {
    const char* name;
    std::string* text;
    bool required;
  } const configs[] = {{"config.json", &f.config_, true},
                       {"hf_quant_config.json", &f.quant_, false},
                       {"generation_config.json", &f.generation_, false}};
  for (const auto& c : configs) {
    auto r = read_text(f.dir_, c.name, limits.max_config_bytes);
    if (r.is_ok()) {
      if (r->empty()) return in_dir(invalid_argument("%s: empty file", c.name));
      *c.text = std::move(*r);
    } else if (std::strcmp(c.name, "config.json") == 0 && r.status().code() == StatusCode::kNotFound) {
      auto p = read_text(f.dir_, "params.json", limits.max_config_bytes);
      if (p.is_ok()) {
        if (p->empty()) return in_dir(invalid_argument("params.json: empty file"));
        f.config_ = std::move(*p);
      } else if (p.status().code() == StatusCode::kNotFound) {
        return in_dir(r.status());
      } else {
        return in_dir(p.status());
      }
    } else if (c.required || r.status().code() != StatusCode::kNotFound) {
      return in_dir(r.status());
    }
  }
  Status tokenizer_missing = Status::ok();
  for (const char* name : kTextFiles) {
    auto r = open_inside(f.dir_, name);
    if (r.is_ok()) {
      if (r->size > limits.max_tokenizer_bytes)
        return in_dir(resource_exhausted("%s: %llu bytes, the limit is %llu", name, ull(r->size),
                                         ull(limits.max_tokenizer_bytes)));
      f.text_files_[name] = r->path;
    } else if (r.status().code() != StatusCode::kNotFound) {
      return in_dir(r.status());
    } else if (std::strcmp(name, "tokenizer.json") == 0) {
      tokenizer_missing = r.status();
    }
  }
  if (!f.text_files_.count("tokenizer.json")) {
    auto tk = f.text_files_.find("tekken.json");
    if (tk != f.text_files_.end()) {
      f.text_files_["tokenizer.json"] = tk->second;
    } else {
      return in_dir(tokenizer_missing);
    }
  }

  if (!weights) {
    *this = std::move(f);
    return Status::ok();
  }

  // Which files are the weights.
  HfIndex index;
  const bool sharded = !index_files.empty();
  if (sharded) {
    if (index_files.size() != 1 || (index_files[0] != kIndexName && index_files[0] != kAltIndexName))
      return in_dir(invalid_argument("found index files: %s; supported is one, named %s or %s",
                                     join(index_files).c_str(), kIndexName, kAltIndexName));
    const std::string& index_name = index_files[0];
    auto text = read_text(f.dir_, index_name, limits.max_index_bytes);
    if (!text.is_ok()) return in_dir(text.status());
    auto parsed = parse_hf_index(*text, limits);
    if (!parsed.is_ok()) return in_dir(parsed.status().with_context(index_name));
    index = std::move(*parsed);
    std::vector<std::string> strays;
    for (const std::string& n : weight_files)
      if (!std::binary_search(index.shards.begin(), index.shards.end(), n) && n != "mtp.safetensors")
        strays.push_back(n);
    if (!strays.empty())
      return in_dir(invalid_argument("weight files that %s does not name: %s", index_name.c_str(),
                                     join(strays).c_str()));
  } else if (weight_files.empty()) {
    return in_dir(not_found("no weights: found %s; supported is %s, or %s with its shards",
                            other_weights.empty() ? "no weight file" : join(other_weights).c_str(), kSingleName,
                            kIndexName));
  } else if (weight_files.size() != 1 || (weight_files[0] != kSingleName && weight_files[0] != kAltSingleName)) {
    return in_dir(invalid_argument("found %s and no index; supported is one file named %s or %s, or %s with its shards",
                                   join(weight_files).c_str(), kSingleName, kAltSingleName, kIndexName));
  } else {
    index.shards.push_back(weight_files[0]);
  }

  // Open and check every shard.
  size_t header_left = limits.max_header_bytes;
  uint64_t commas_left = 12 * static_cast<uint64_t>(limits.max_tensors) + 1024;
  std::vector<StTensor> all;
  for (const std::string& name : index.shards) {
    auto file = open_inside(f.dir_, name);
    if (!file.is_ok()) return in_dir(file.status());
    Status s = check_header_size(*file, &header_left, &commas_left, limits);
    if (!s.is_ok()) return in_dir(s.with_context(name));
    auto st = std::make_unique<SafetensorsFile>();
    StOpenOptions so;
    so.max_header_bytes = limits.max_header_bytes;
    // By descriptor: the file that was checked, not whatever has its name now.
    const std::string by_fd = "/dev/fd/" + std::to_string(file->fd.get());
    s = st->open(by_fd, so);
    if (!s.is_ok()) {
      std::string msg = s.message();
      if (msg.compare(0, by_fd.size() + 2, by_fd + ": ") == 0) msg.erase(0, by_fd.size() + 2);
      return in_dir(Status(s.code(), name + ": " + shown(msg, 400)));
    }
    if (st->tensors().size() > limits.max_tensors - all.size())
      return in_dir(resource_exhausted("more than %zu tensors", limits.max_tensors));
    for (const StTensor& t : st->tensors()) {
      all.push_back(t);
      f.tensor_bytes_ += t.nbytes;
    }
    f.shard_files_.push_back({name, reinterpret_cast<const uint8_t*>(st->header_text()) - 8, st->file_bytes(), file->dev,
                              file->inode, file->mtime_s, file->mtime_ns});
    f.shards_.push_back(std::move(st));
  }
  if (sharded) {
    std::vector<const std::vector<StTensor>*> per_shard;
    for (const auto& st : f.shards_) per_shard.push_back(&st->tensors());
    Status s = check_hf_index(index, per_shard);
    if (!s.is_ok()) return in_dir(s);
    // Optional companion drafter shard (mtp.safetensors) not listed in model.safetensors.index.json.
    if (std::binary_search(weight_files.begin(), weight_files.end(), std::string("mtp.safetensors")) &&
        !std::binary_search(index.shards.begin(), index.shards.end(), std::string("mtp.safetensors"))) {
      auto file = open_inside(f.dir_, "mtp.safetensors");
      if (!file.is_ok()) return in_dir(file.status());
      Status hs = check_header_size(*file, &header_left, &commas_left, limits);
      if (!hs.is_ok()) return in_dir(hs.with_context("mtp.safetensors"));
      auto st = std::make_unique<SafetensorsFile>();
      StOpenOptions so;
      so.max_header_bytes = limits.max_header_bytes;
      const std::string by_fd = "/dev/fd/" + std::to_string(file->fd.get());
      hs = st->open(by_fd, so);
      if (!hs.is_ok()) return in_dir(hs.with_context("mtp.safetensors"));
      if (st->tensors().size() > limits.max_tensors - all.size())
        return in_dir(resource_exhausted("more than %zu tensors", limits.max_tensors));
      for (StTensor t : st->tensors()) {
        if (t.name.compare(0, 4, "mtp.") != 0) t.name = "mtp." + t.name;
        all.push_back(std::move(t));
        f.tensor_bytes_ += t.nbytes;
      }
      f.shard_files_.push_back({"mtp.safetensors", reinterpret_cast<const uint8_t*>(st->header_text()) - 8,
                                st->file_bytes(), file->dev, file->inode, file->mtime_s, file->mtime_ns});
      f.shards_.push_back(std::move(st));
    }
  }
  auto list = TensorList::make(std::move(all), limits);
  if (!list.is_ok()) return in_dir(list.status());
  f.tensors_ = std::move(*list);
  f.sharded_ = sharded;
  *this = std::move(f);
  return Status::ok();
}

}  // namespace weights
}  // namespace ts
