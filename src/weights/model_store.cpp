#include "weights/model_store.h"

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>

#include "weights/file.h"
#include "weights/pack.h"
#include "weights/sw2.h"

namespace ts {
namespace weights {

namespace {

constexpr const char* kUsage =
    "usage: 2stroke pack FOLDER [--out FILE.2sw | --models-dir DIR] [--name NAME] [--source REPO] [--revision REV]\n"
    "                    [--license-file FILE] [--allow-untested-model] [--yes] [--keep-original | --remove-original]\n"
    "       2stroke models list [--models-dir DIR]\n"
    "       2stroke models verify NAME|FILE [--models-dir DIR]\n"
    "       2stroke models remove NAME [--models-dir DIR] [--yes]\n"
    "pack does not change a value: every tensor is stored as it is, read back and compared.";

std::string gb(uint64_t n) {
  char b[64];
  if (n >= 1000000000ull) std::snprintf(b, sizeof b, "%.2f GB", static_cast<double>(n) / 1e9);
  else if (n >= 1000000ull) std::snprintf(b, sizeof b, "%.1f MB", static_cast<double>(n) / 1e6);
  else std::snprintf(b, sizeof b, "%llu bytes", static_cast<unsigned long long>(n));
  return b;
}

struct Args {
  std::vector<std::string> words;
  std::map<std::string, std::string> values;
  std::set<std::string> flags;
  std::string get(const std::string& k) const {
    auto it = values.find(k);
    return it == values.end() ? std::string() : it->second;
  }
};

// Every option is known here: a typo must not become a default.
Status parse_args(const std::vector<std::string>& in, const std::set<std::string>& values, const std::set<std::string>& flags, Args* out) {
  for (size_t i = 0; i < in.size(); ++i) {
    const std::string& a = in[i];
    if (a.compare(0, 2, "--") != 0) {
      out->words.push_back(a);
      continue;
    }
    const size_t eq = a.find('=');
    const std::string key = a.substr(2, eq == std::string::npos ? std::string::npos : eq - 2);
    if (flags.count(key)) {
      if (eq != std::string::npos) return invalid_argument("--%s takes no value", key.c_str());
      out->flags.insert(key);
    } else if (values.count(key)) {
      std::string v;
      if (eq != std::string::npos) v = a.substr(eq + 1);
      else if (i + 1 < in.size() && in[i + 1].compare(0, 2, "--") != 0) v = in[++i];
      if (v.empty()) return invalid_argument("--%s needs a value", key.c_str());
      if (!out->values.emplace(key, v).second) return invalid_argument("--%s is given twice", key.c_str());
    } else {
      return invalid_argument("unknown option --%s", shown(key).c_str());
    }
  }
  return Status::ok();
}

Result<std::string> models_dir(const Args& a) {
  if (a.values.count("models-dir")) return a.get("models-dir");
  return default_models_dir();
}

// mkdir -p, 0755 as the umask allows.
Status make_dirs(const std::string& path) {
  for (size_t at = 1; at != std::string::npos;) {
    at = path.find('/', at);
    const std::string p = path.substr(0, at);
    if (::mkdir(p.c_str(), 0755) != 0 && errno != EEXIST) return io_error("%s: %s", shown(p, 400).c_str(), std::strerror(errno));
    if (at != std::string::npos) ++at;
  }
  struct stat st;
  if (::stat(path.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) return invalid_argument("%s is not a directory", shown(path, 400).c_str());
  return Status::ok();
}

// A model's name in the models directory: a file name without path characters. ".2sw" may be left out.
Status model_file_name(const std::string& in, std::string* out) {
  *out = in;
  if (out->size() < 4 || out->compare(out->size() - 4, 4, ".2sw") != 0) *out += ".2sw";
  if (out->size() <= 4 || out->size() > 200 || (*out)[0] == '.' ||
      out->find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-") != std::string::npos)
    return invalid_argument("'%s' is not a model name: letters, digits, '.', '_' and '-', not starting with '.'", shown(in).c_str());
  return Status::ok();
}

int failed(Terminal& t, const Status& s) {
  t.error("error: " + s.to_string());
  return 1;
}
int usage(Terminal& t, const std::string& why) {
  if (!why.empty()) t.error(why);
  t.error(kUsage);
  return 2;
}

Result<std::string> read_license(const std::string& path) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
  if (fd < 0) return io_error("%s: %s", shown(path, 400).c_str(), std::strerror(errno));
  struct stat st;
  Status s;
  std::string text;
  if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) s = invalid_argument("%s: is not a regular file", shown(path, 400).c_str());
  else if (st.st_size <= 0 || static_cast<size_t>(st.st_size) > kSw2MaxLicense)
    s = invalid_argument("%s: empty, or over %zu bytes", shown(path, 400).c_str(), kSw2MaxLicense);
  else {
    text.resize(static_cast<size_t>(st.st_size));
    if (::pread(fd, &text[0], text.size(), 0) != static_cast<ssize_t>(text.size())) s = io_error("%s: read", shown(path, 400).c_str());
  }
  ::close(fd);
  if (!s.is_ok()) return s;
  return text;
}

int cmd_pack(const std::vector<std::string>& in, Terminal& t) {
  Args a;
  Status s = parse_args(in, {"out", "models-dir", "name", "source", "revision", "license-file", "quant"},
                        {"allow-untested-model", "yes", "keep-original", "remove-original"}, &a);
  if (!s.is_ok()) return usage(t, s.message());
  if (a.words.size() != 1) return usage(t, "pack needs one model folder");
  if (a.values.count("out") && a.values.count("models-dir")) return usage(t, "--out and --models-dir exclude each other");
  if (a.flags.count("keep-original") && a.flags.count("remove-original"))
    return usage(t, "--keep-original and --remove-original exclude each other");

  HfFolder folder;
  s = folder.open(a.words[0]);
  if (!s.is_ok()) return failed(t, s);

  PackOptions o;
  o.name = a.get("name");
  o.quantization = a.get("quant");
  DetectOptions d;
  d.allow_untested = a.flags.count("allow-untested-model") != 0;
  auto model = detect_hf_model(folder, d);
  if (!model.is_ok()) return failed(t, model.status());
  if (o.name.empty() && model->profile) o.name = model->profile->name;

  // Where it came from: the flags, else the record of the download, else the cache's revision.
  o.repo = a.get("source");
  o.revision = a.get("revision");
  auto record = read_download_record(folder);
  if (!record.is_ok()) return failed(t, record.status());
  if (o.repo.empty()) o.repo = record->repo;
  if (o.revision.empty()) o.revision = record->revision;
  o.weight_sha256 = record->sha256;
  if (a.values.count("license-file")) {
    auto text = read_license(a.get("license-file"));
    if (!text.is_ok()) return failed(t, text.status());
    o.license = std::move(*text);
  }
  std::string out = a.get("out"), dir;
  if (out.empty()) {
    auto md = models_dir(a);
    if (!md.is_ok()) return failed(t, md.status());
    dir = *md;
    std::string file;
    s = model_file_name(o.name.empty() ? model->family : o.name, &file);
    if (!s.is_ok()) return failed(t, s);
    out = dir + "/" + file;
  }
  auto bytes = packed_bytes(folder, *model, o);
  if (!bytes.is_ok()) return failed(t, bytes.status());
  const std::string what = model->family + " model, " + std::to_string(folder.tensors().all().size()) + " tensors";
  if (!a.flags.count("yes")) {
    if (!t.interactive()) return failed(t, invalid_argument("packing writes %s to %s; give --yes when there is no terminal",
                                                            gb(*bytes).c_str(), shown(out, 400).c_str()));
    if (!t.yes("Write " + gb(*bytes) + " (" + what + ") to " + shown(out, 400) + "?")) {
      t.print("nothing was written");
      return 1;
    }
  }
  if (!dir.empty()) {
    s = make_dirs(dir);
    if (!s.is_ok()) return failed(t, s);
  }
  std::string last_phase;
  int last_pct = -1;
  if (t.interactive()) {
    o.on_progress = [&](const char* phase, uint64_t done, uint64_t total) {
      int pct = total > 0 ? static_cast<int>((done * 100) / total) : 100;
      if (pct > 100) pct = 100;
      if (last_phase == phase && pct == last_pct) return;
      if (!last_phase.empty() && last_phase != phase) std::fprintf(stderr, "\n");
      last_phase = phase;
      last_pct = pct;
      const int bars = pct / 4;
      char bar[26];
      for (int i = 0; i < 25; ++i) bar[i] = i < bars ? '#' : '-';
      bar[25] = '\0';
      std::fprintf(stderr, "\r  %-9s [%s] %3d%% (%s / %s)   ", phase, bar, pct, gb(done).c_str(), gb(total).c_str());
      std::fflush(stderr);
    };
  }
  auto r = pack_model(folder, *model, out, o);
  if (!last_phase.empty()) std::fprintf(stderr, "\n");
  if (!r.is_ok()) return failed(t, r.status());
  const bool quantized = !o.quantization.empty() && o.quantization != "none";
  t.print("packed " + what + " to " + shown(r->path, 400) + " (" + gb(r->file_bytes) + "); " +
          (quantized ? ("quantized (" + o.quantization + ") and verified") : "read back and equal to the source"));
  if (!r->license) t.print("note: the folder has no LICENSE file; --license-file adds one");
  if (r->revision.empty()) t.print("note: the source revision is unknown; --source and --revision record it");

  // The originals: kept, unless a person at a terminal or the flag says otherwise.
  if (a.flags.count("keep-original")) return 0;
  const bool flag = a.flags.count("remove-original") != 0;
  if (!flag && !t.interactive()) return 0;
  s = may_remove_weights(folder);
  if (!s.is_ok()) {
    if (flag) return failed(t, s);
    return 0;
  }
  if (!flag) {
    uint64_t sum = 0;
    for (const HfShard& f : folder.shard_files()) sum += f.bytes;
    if (!t.yes("Remove the original weight files (" + std::to_string(folder.shard_files().size()) + " files, " + gb(sum) +
               ") in " + shown(folder.dir(), 400) + "?")) {
      t.print("the originals are kept");
      return 0;
    }
  }
  s = remove_weights(folder, r->path);
  if (!s.is_ok()) return failed(t, s);
  t.print("removed the original weight files in " + shown(folder.dir(), 400));
  return 0;
}

struct Entry {
  std::string name;
  uint64_t bytes = 0;
  bool regular = false;
};

Result<std::vector<Entry>> entries(const std::string& dir) {
  DIR* d = ::opendir(dir.c_str());
  if (!d && errno == ENOENT) return std::vector<Entry>();
  if (!d) return io_error("%s: %s", shown(dir, 400).c_str(), std::strerror(errno));
  std::vector<Entry> out;
  while (const dirent* e = ::readdir(d)) {
    const std::string n = e->d_name;
    const bool model = n.size() > 4 && n[0] != '.' && n.compare(n.size() - 4, 4, ".2sw") == 0;
    const bool rest = n.size() > 9 && n[0] == '.' && n.find(".2sw.") != std::string::npos && n.compare(n.size() - 4, 4, ".tmp") == 0;
    if (!model && !rest) continue;
    struct stat st;
    Entry x;
    x.name = n;
    if (::fstatat(::dirfd(d), n.c_str(), &st, AT_SYMLINK_NOFOLLOW) == 0) {
      x.regular = S_ISREG(st.st_mode);
      x.bytes = static_cast<uint64_t>(st.st_size);
    }
    out.push_back(x);
  }
  ::closedir(d);
  std::sort(out.begin(), out.end(), [](const Entry& a, const Entry& b) { return a.name < b.name; });
  return out;
}

int cmd_list(const std::vector<std::string>& in, Terminal& t) {
  Args a;
  Status s = parse_args(in, {"models-dir"}, {}, &a);
  if (!s.is_ok()) return usage(t, s.message());
  if (!a.words.empty()) return usage(t, "models list takes no name");
  auto dir = models_dir(a);
  if (!dir.is_ok()) return failed(t, dir.status());
  auto list = entries(*dir);
  if (!list.is_ok()) return failed(t, list.status());
  if (list->empty()) {
    t.print("no models in " + shown(*dir, 400));
    return 0;
  }
  for (const Entry& e : *list) {
    std::string line = shown(e.name) + "  " + gb(e.bytes) + "  ";
    const std::string path = *dir + "/" + e.name;
    if (e.name[0] == '.') {
      line += "unfinished (a pack that was stopped, or one that is running)";
    } else if (!e.regular) {
      line += "not a regular file";
    } else {
      auto v = sw2_file_version(path);
      if (!v.is_ok()) {
        line += "not readable: " + v.status().message();
      } else if (*v == kFormatVersion) {
        line += "version 1 weights";
      } else {
        Sw2File f;
        s = f.open(path);
        if (!s.is_ok()) {
          line += "not readable: " + s.message();
        } else {
          const Sw2Manifest& m = f.manifest();
          line += m.family + (m.name.empty() ? "" : " (" + m.name + ")") + (m.repo.empty() ? "" : "  from " + m.repo) +
                  (m.revision.empty() ? "" : " @ " + m.revision);
        }
      }
    }
    t.print(line);
  }
  return 0;
}

int cmd_verify(const std::vector<std::string>& in, Terminal& t) {
  Args a;
  Status s = parse_args(in, {"models-dir"}, {}, &a);
  if (!s.is_ok()) return usage(t, s.message());
  if (a.words.size() != 1) return usage(t, "models verify needs one name or file");
  std::string path = a.words[0];
  if (path.find('/') == std::string::npos) {
    auto dir = models_dir(a);
    if (!dir.is_ok()) return failed(t, dir.status());
    std::string file;
    s = model_file_name(path, &file);
    if (!s.is_ok()) return failed(t, s);
    path = *dir + "/" + file;
  }
  auto v = sw2_file_version(path);
  if (!v.is_ok()) return failed(t, v.status());
  if (*v == kFormatVersion) {
    WeightFile f;
    ReadOptions ro;
    ro.verify_data = true;
    s = f.open(path, ro);
    if (!s.is_ok()) return failed(t, s);
    t.print(shown(path, 400) + ": OK, version 1, " + std::to_string(f.tensors().size()) + " tensors");
    return 0;
  }
  Sw2File f;
  s = f.open(path);
  if (s.is_ok()) s = f.verify();
  if (!s.is_ok()) return failed(t, s);
  DetectOptions d;
  d.allow_untested = true;
  auto m = detect_hf_model(f, d);
  if (!m.is_ok()) return failed(t, m.status());
  s = check_sw2_family(f, m->family);
  if (!s.is_ok()) return failed(t, s);
  t.print(shown(path, 400) + ": OK, " + m->family + (m->tested ? "" : " (untested model)") + ", " +
          std::to_string(f.tensors().all().size()) + " tensors, " + gb(f.file_bytes()));
  return 0;
}

int cmd_remove(const std::vector<std::string>& in, Terminal& t) {
  Args a;
  Status s = parse_args(in, {"models-dir"}, {"yes"}, &a);
  if (!s.is_ok()) return usage(t, s.message());
  if (a.words.size() != 1) return usage(t, "models remove needs one name");
  std::string file;
  s = model_file_name(a.words[0], &file);
  if (!s.is_ok()) return failed(t, s);
  auto dir = models_dir(a);
  if (!dir.is_ok()) return failed(t, dir.status());
  const int fd = ::open(dir->c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (fd < 0) return failed(t, io_error("%s: %s", shown(*dir, 400).c_str(), std::strerror(errno)));
  struct stat st;
  int rc = 1;
  if (::fstatat(fd, file.c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0) {
    failed(t, not_found("no model %s in %s", file.c_str(), shown(*dir, 400).c_str()));
  } else if (!S_ISREG(st.st_mode)) {
    failed(t, invalid_argument("%s is a link or not a regular file; it is not removed", file.c_str()));
  } else if (!a.flags.count("yes") && !t.interactive()) {
    failed(t, invalid_argument("give --yes to remove a model when there is no terminal"));
  } else if (!a.flags.count("yes") && !t.yes("Remove " + shown(*dir, 400) + "/" + file + " (" + gb(static_cast<uint64_t>(st.st_size)) + ")?")) {
    t.print("nothing was removed");
  } else if (::unlinkat(fd, file.c_str(), 0) != 0) {
    failed(t, io_error("%s: %s", file.c_str(), std::strerror(errno)));
  } else {
    t.print("removed " + file);
    rc = 0;
  }
  ::close(fd);
  return rc;
}

}  // namespace

Result<std::string> default_models_dir() {
  const char* home = std::getenv("HOME");
  if (!home || home[0] != '/') return invalid_argument("HOME is not set; give --models-dir");
  return std::string(home) + "/.local/share/2stroke/models";
}

int run_model_command(const std::vector<std::string>& args, Terminal& t) {
  auto rest = [&](size_t n) { return std::vector<std::string>(args.begin() + static_cast<long>(n), args.end()); };
  if (!args.empty() && args[0] == "pack") return cmd_pack(rest(1), t);
  if (args.size() >= 2 && args[0] == "models") {
    if (args[1] == "list") return cmd_list(rest(2), t);
    if (args[1] == "verify") return cmd_verify(rest(2), t);
    if (args[1] == "remove") return cmd_remove(rest(2), t);
  }
  return usage(t, "");
}

}  // namespace weights
}  // namespace ts
