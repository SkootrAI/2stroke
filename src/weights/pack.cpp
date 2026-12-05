#include "weights/pack.h"

#include <fcntl.h>
#include <limits.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>

#include "core/thread_pool.h"
#include "core/version.h"
#include "server/json.h"

namespace ts {
namespace weights {

namespace {

unsigned long long ull(uint64_t v) { return static_cast<unsigned long long>(v); }

Status pwrite_all(int fd, const void* data, size_t n, uint64_t offset) {
  const uint8_t* p = static_cast<const uint8_t*>(data);
  while (n > 0) {
    const ssize_t w = ::pwrite(fd, p, std::min<size_t>(n, 1u << 30), static_cast<off_t>(offset));
    if (w < 0 && errno == EINTR) continue;
    if (w < 0) return io_error("write: %s", std::strerror(errno));
    if (w == 0) return io_error("write returned 0");
    p += w;
    n -= static_cast<size_t>(w);
    offset += static_cast<uint64_t>(w);
  }
  return Status::ok();
}

struct Text {
  uint32_t kind;
  std::string bytes;
};

// The file's content but for the hashes of the tensors and the manifest's weight file hashes.
struct PackLayout {
  std::vector<Text> texts;             // by kind, without the manifest
  Sw2Manifest manifest;
  std::vector<const StTensor*> order;  // data order
  std::vector<Sw2Tensor> records;
  std::string names;
  std::vector<Sw2Section> sections;
  uint64_t file_bytes = 0, data_offset = 0;
  uint64_t tensor_bytes = 0;
};

// The folder's configs, texts and license.
Status add_texts(const HfFolder& folder, const PackOptions& o, PackLayout* l) {
  auto add_text = [&](Sw2Kind kind, std::string text) -> Status {
    const uint32_t k = static_cast<uint32_t>(kind);
    if (text.empty()) return Status::ok();  // an empty file is as good as none: the reader gives "" for both
    if (text.size() > sw2_max_bytes(k, HfLimits()))
      return resource_exhausted("%s: %zu bytes, the limit is %llu", sw2_text_name(k), text.size(), ull(sw2_max_bytes(k, HfLimits())));
    l->texts.push_back({k, std::move(text)});
    return Status::ok();
  };
  TS_RETURN_IF_ERROR(add_text(Sw2Kind::kConfig, folder.config_text()));
  TS_RETURN_IF_ERROR(add_text(Sw2Kind::kQuant, folder.quant_text()));
  TS_RETURN_IF_ERROR(add_text(Sw2Kind::kGeneration, folder.generation_text()));
  for (uint32_t k = static_cast<uint32_t>(Sw2Kind::kTokenizer); k <= static_cast<uint32_t>(Sw2Kind::kChatTemplate); ++k) {
    auto t = folder.text(sw2_text_name(k));
    if (t.is_ok()) {
      if (t->empty()) return invalid_argument("%s: empty file", sw2_text_name(k));
      TS_RETURN_IF_ERROR(add_text(static_cast<Sw2Kind>(k), std::move(*t)));
    } else if (t.status().code() != StatusCode::kNotFound) {
      return t.status();
    }
  }
  std::string license = o.license;
  for (const char* n : {"LICENSE", "LICENSE.txt", "LICENSE.md"}) {
    if (!license.empty()) break;
    auto t = folder.extra_text(n, kSw2MaxLicense);
    if (t.is_ok()) license = std::move(*t);
    else if (t.status().code() != StatusCode::kNotFound) return t.status();
  }
  TS_RETURN_IF_ERROR(add_text(Sw2Kind::kLicense, std::move(license)));
  return Status::ok();
}

// Places the sections: the index, the names, the texts, the manifest, `extra`, and the data last.
void place_sections(PackLayout* l, uint64_t data_bytes, const std::vector<Text>& extra) {
  struct Part {
    uint32_t kind;
    uint64_t bytes;
  };
  std::vector<Part> parts = {{static_cast<uint32_t>(Sw2Kind::kIndex), l->records.size() * sizeof(Sw2Tensor)},
                             {static_cast<uint32_t>(Sw2Kind::kNames), l->names.size()}};
  for (const Text& t : l->texts) parts.push_back({t.kind, t.bytes.size()});
  parts.push_back({static_cast<uint32_t>(Sw2Kind::kManifest), sw2_manifest_json(l->manifest).size()});
  for (const Text& t : extra) parts.push_back({t.kind, t.bytes.size()});
  parts.push_back({static_cast<uint32_t>(Sw2Kind::kData), data_bytes});
  uint64_t end = kHeaderRegion + parts.size() * sizeof(Sw2Section);
  for (const Part& p : parts) {
    Sw2Section s;
    std::memset(&s, 0, sizeof s);
    s.kind = p.kind;
    s.offset = align_up(end, p.kind == static_cast<uint32_t>(Sw2Kind::kData) ? kHeaderRegion : kSw2SectionAlign);
    s.bytes = p.bytes;
    end = s.offset + s.bytes;
    l->sections.push_back(s);
  }
  l->file_bytes = end;
  l->data_offset = l->sections.back().offset;
}

Result<PackLayout> make_layout(const HfFolder& folder, const HfModel& model, const PackOptions& o) {
  PackLayout l;
  TS_RETURN_IF_ERROR(add_texts(folder, o, &l));

  l.manifest.packer = std::string("2stroke v") + kVersion;
  l.manifest.family = model.family;
  l.manifest.name = o.name;
  l.manifest.repo = o.repo;
  l.manifest.revision = o.revision.empty() ? folder.cache_revision() : o.revision;
  for (const HfShard& s : folder.shard_files()) l.manifest.files.push_back({s.name, s.bytes, std::string(64, '0')});
  auto parsed = sw2_parse_manifest(sw2_manifest_json(l.manifest));
  if (!parsed.is_ok()) return parsed.status().with_context("manifest");

  // Plan order, then what the plan does not place.
  std::set<const StTensor*> seen;
  for (const PlanItem& i : model.plan.items)
    if (!seen.insert(i.src).second) return internal_error("tensor '%s' is placed twice", shown(i.src->name).c_str());
  for (const PlanItem& i : model.plan.items) l.order.push_back(i.src);
  std::vector<const StTensor*> rest = model.plan.skipped;
  std::sort(rest.begin(), rest.end(), [](const StTensor* a, const StTensor* b) { return a->name < b->name; });
  for (const StTensor* t : rest)
    if (!seen.insert(t).second) return internal_error("tensor '%s' is placed and skipped", shown(t->name).c_str());
  l.order.insert(l.order.end(), rest.begin(), rest.end());
  if (seen.size() != folder.tensors().all().size())
    return internal_error("the plan covers %zu of %zu tensors", seen.size(), folder.tensors().all().size());
  uint64_t cursor = 0;
  for (const StTensor* t : l.order) {
    Sw2Tensor r;
    std::memset(&r, 0, sizeof r);
    r.name_bytes = static_cast<uint32_t>(t->name.size());
    r.dtype = sw2_dtype_code(t->dtype);
    if (r.dtype == 0 || t->shape.size() > kSw2MaxDims || t->nbytes == 0)
      return unimplemented("tensor '%s' %s cannot be packed", shown(t->name).c_str(), t->describe().c_str());
    r.ndim = static_cast<uint8_t>(t->shape.size());
    for (size_t d = 0; d < t->shape.size(); ++d) r.shape[d] = t->shape[d];
    r.offset = align_up(cursor, kTensorAlign);
    r.nbytes = t->nbytes;
    cursor = r.offset + r.nbytes;
    l.tensor_bytes += r.nbytes;
    l.names += t->name;
    l.records.push_back(r);
  }
  for (size_t i = 0; i < model.plan.items.size(); ++i)
    if (model.plan.items[i].offset != l.records[i].offset) return internal_error("the plan's places are not the file's");

  place_sections(&l, cursor, {});
  return l;
}

// The temporary file; removed unless it was given its name.
class TempFile {
 public:
  ~TempFile() {
    if (fd_ >= 0) ::close(fd_);
    if (!path_.empty()) ::unlink(path_.c_str());
  }
  // A new file with the mode the umask gives.
  Status create(const std::string& dir, const std::string& name) {
    std::random_device rng;
    for (int attempt = 0; attempt < 100; ++attempt) {
      char suffix[16];
      std::snprintf(suffix, sizeof suffix, ".%08x.tmp", static_cast<unsigned>(rng()));
      const std::string t = dir + "/." + name + suffix;
      fd_ = ::open(t.c_str(), O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0666);
      if (fd_ < 0 && errno == EEXIST) continue;
      if (fd_ < 0) return io_error("%s: create: %s", shown(t, 400).c_str(), std::strerror(errno));
      path_ = t;
      return Status::ok();
    }
    return io_error("%s: no free name for a temporary file", shown(dir, 400).c_str());
  }
  int fd() const { return fd_; }
  const std::string& path() const { return path_; }
  Status close_file() {
    const int r = ::close(std::exchange(fd_, -1));
    if (r != 0) return io_error("close: %s", std::strerror(errno));
    return Status::ok();
  }
  // Names it `out` if that does not exist.
  Status give_name(const std::string& out) {
    if (::link(path_.c_str(), out.c_str()) == 0) {
      ::unlink(path_.c_str());
      path_.clear();
      return Status::ok();
    }
    if (errno == EEXIST) return invalid_argument("%s: exists already, and is not replaced", shown(out, 400).c_str());
    if (errno != EPERM && errno != EOPNOTSUPP && errno != ENOSYS)
      return io_error("%s: %s", shown(out, 400).c_str(), std::strerror(errno));
    // A file system without hard links.
    struct stat st;
    if (::lstat(out.c_str(), &st) == 0) return invalid_argument("%s: exists already, and is not replaced", shown(out, 400).c_str());
    if (::rename(path_.c_str(), out.c_str()) != 0) return io_error("%s: rename: %s", shown(out, 400).c_str(), std::strerror(errno));
    path_.clear();
    return Status::ok();
  }

 private:
  int fd_ = -1;
  std::string path_;
};

// The plan's image goes to the file as it would go to the device.
class FileSink final : public PlanSink {
 public:
  FileSink(int fd, uint64_t base, std::vector<Sw2Tensor>* records, uint64_t total_bytes,
           const std::function<void(const char*, uint64_t, uint64_t)>* progress)
      : fd_(fd), base_(base), records_(records), total_bytes_(total_bytes), progress_(progress) {}
  Status begin(const TensorPlan&) override { return Status::ok(); }
  Status write(const PlanItem& item, uint64_t offset, const uint8_t* bytes, size_t n) override {
    while (at_ < records_->size() && (*records_)[at_].offset + (*records_)[at_].nbytes <= offset) ++at_;
    if (at_ >= records_->size() || (*records_)[at_].offset != item.offset) return internal_error("plan order");
    if (offset == item.offset) hash_ = Sha256();
    hash_.update(bytes, n);
    TS_RETURN_IF_ERROR(pwrite_all(fd_, bytes, n, base_ + offset));
    written_ += n;
    if (progress_ && *progress_) (*progress_)("packing", written_, total_bytes_);
    if (offset + n == item.offset + item.nbytes) {
      const Sha256::Digest d = hash_.finish();
      std::memcpy((*records_)[at_].sha256, d.data(), d.size());
    }
    return Status::ok();
  }
  Status finish() override { return Status::ok(); }
  uint64_t written() const { return written_; }

 private:
  int fd_;
  uint64_t base_;
  std::vector<Sw2Tensor>* records_;
  uint64_t total_bytes_ = 0;
  uint64_t written_ = 0;
  const std::function<void(const char*, uint64_t, uint64_t)>* progress_ = nullptr;
  size_t at_ = 0;
  Sha256 hash_;
};

void put_hash(uint8_t* out, const void* data, size_t n) {
  const Sha256::Digest d = Sha256::of(data, n);
  std::memcpy(out, d.data(), d.size());
}

Status sync_dir(const std::string& dir) {
  const int fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (fd < 0) return io_error("%s: %s", shown(dir, 400).c_str(), std::strerror(errno));
  const int r = ::fsync(fd);
  const int e = errno;
  ::close(fd);
  if (r != 0 && e != EINVAL) return io_error("%s: fsync: %s", shown(dir, 400).c_str(), std::strerror(e));
  return Status::ok();
}

// Everything but the data, then the sync.
Status write_head(const TempFile& tmp, PackLayout* l, uint32_t layout, const std::vector<Text>& extra, const PackOptions& options) {
  const std::string manifest = sw2_manifest_json(l->manifest);
  for (Sw2Section& s : l->sections) {
    const void* p = nullptr;
    if (s.kind == static_cast<uint32_t>(Sw2Kind::kData)) continue;
    if (s.kind == static_cast<uint32_t>(Sw2Kind::kIndex)) p = l->records.data();
    else if (s.kind == static_cast<uint32_t>(Sw2Kind::kNames)) p = l->names.data();
    else if (s.kind == static_cast<uint32_t>(Sw2Kind::kManifest)) p = manifest.data();
    for (const Text& t : l->texts)
      if (t.kind == s.kind) p = t.bytes.data();
    for (const Text& t : extra)
      if (t.kind == s.kind) p = t.bytes.data();
    if (!p || (s.kind == static_cast<uint32_t>(Sw2Kind::kManifest) && manifest.size() != s.bytes)) return internal_error("section sizes");
    put_hash(s.sha256, p, static_cast<size_t>(s.bytes));
    TS_RETURN_IF_ERROR(pwrite_all(tmp.fd(), p, static_cast<size_t>(s.bytes), s.offset));
  }
  if (options.at_step) TS_RETURN_IF_ERROR(options.at_step("sections"));
  std::vector<uint8_t> head(kHeaderRegion, 0);
  Sw2Header h;
  std::memset(&h, 0, sizeof h);
  std::memcpy(h.magic, kMagic, sizeof kMagic);
  h.version = kSw2Version;
  h.header_bytes = kHeaderRegion;
  h.layout = layout;
  h.section_count = static_cast<uint32_t>(l->sections.size());
  h.file_bytes = l->file_bytes;
  put_hash(h.table_sha256, l->sections.data(), l->sections.size() * sizeof(Sw2Section));
  std::memcpy(head.data(), &h, sizeof h);
  put_hash(h.header_sha256, head.data(), head.size());
  std::memcpy(head.data(), &h, sizeof h);
  TS_RETURN_IF_ERROR(pwrite_all(tmp.fd(), l->sections.data(), l->sections.size() * sizeof(Sw2Section), kHeaderRegion));
  TS_RETURN_IF_ERROR(pwrite_all(tmp.fd(), head.data(), head.size(), 0));
  if (::fsync(tmp.fd()) != 0) return io_error("%s: fsync: %s", shown(tmp.path(), 400).c_str(), std::strerror(errno));
#if !defined(__APPLE__)
  // Read it back from the disk, not from what was just written (a hint: the kernel may keep pages).
  (void)::posix_fadvise(tmp.fd(), 0, 0, POSIX_FADV_DONTNEED);
#endif
  return Status::ok();
}

// The packed file against the source: every byte of every text and tensor, and nothing else in it.
Status compare(const Sw2File& f, const HfFolder& folder, const PackLayout& l) {
  if (f.config_text() != folder.config_text() || f.quant_text() != folder.quant_text() ||
      f.generation_text() != folder.generation_text())
    return internal_error("a config differs from the source");
  for (const Text& t : l.texts)
    if (f.section(static_cast<Sw2Kind>(t.kind)) != t.bytes) return internal_error("%s differs from the source", sw2_text_name(t.kind));
  if (f.sections().size() != l.sections.size()) return internal_error("the number of sections differs");
  const std::vector<StTensor>& a = folder.tensors().all();
  const std::vector<StTensor>& b = f.tensors().all();
  if (a.size() != b.size()) return internal_error("%zu tensors, the source has %zu", b.size(), a.size());
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i].name != b[i].name || a[i].dtype != b[i].dtype || a[i].shape != b[i].shape || a[i].nbytes != b[i].nbytes)
      return internal_error("tensor '%s' differs from the source", shown(a[i].name).c_str());
    if (std::memcmp(a[i].data, b[i].data, static_cast<size_t>(a[i].nbytes)) != 0)
      return internal_error("the bytes of tensor '%s' differ from the source", shown(a[i].name).c_str());
  }
  return Status::ok();
}

Status split_path(const std::string& path, std::string* dir, std::string* name) {
  const size_t slash = path.rfind('/');
  *name = slash == std::string::npos ? path : path.substr(slash + 1);
  const std::string d = slash == std::string::npos ? "." : slash == 0 ? "/" : path.substr(0, slash);
  if (name->size() < 5 || name->size() > 200 || (*name)[0] == '.' || name->compare(name->size() - 4, 4, ".2sw") != 0)
    return invalid_argument("'%s' is not a file name for a packed model: supported is NAME.2sw", shown(*name).c_str());
  char buf[PATH_MAX];
  if (!::realpath(d.c_str(), buf)) return io_error("%s: %s", shown(d, 400).c_str(), std::strerror(errno));
  *dir = buf;
  return Status::ok();
}

Status check_space(const std::string& dir, uint64_t bytes) {
  struct statvfs vfs;
  if (::statvfs(dir.c_str(), &vfs) != 0) return Status::ok();
  const uint64_t free_bytes = static_cast<uint64_t>(vfs.f_bavail) * vfs.f_frsize;
  if (free_bytes >= bytes) return Status::ok();
  return resource_exhausted("%s has %llu bytes free, the packed model needs %llu", shown(dir, 400).c_str(), ull(free_bytes), ull(bytes));
}

Status check_target(const HfFolder& folder, const std::string& dir, const std::string& name, std::string* target) {
  if (dir == folder.dir() || dir.compare(0, folder.dir().size() + 1, folder.dir() + "/") == 0)
    return invalid_argument("%s is inside the model folder, which is not changed", shown(dir, 400).c_str());
  *target = (dir == "/" ? "" : dir) + "/" + name;
  struct stat st;
  if (::lstat(target->c_str(), &st) == 0) return invalid_argument("%s: exists already, and is not replaced", shown(*target, 400).c_str());
  return Status::ok();
}

bool same_format(const MatrixFormat& a, const MatrixFormat& b) {
  auto name = [](const StTensor* t) { return t ? t->name + " " + t->describe() : std::string(); };
  return a.kind == b.kind && a.out == b.out && a.in == b.in && a.group == b.group && a.layout == b.layout && a.scale_per_row == b.scale_per_row &&
         name(a.values) == name(b.values) && name(a.scales) == name(b.scales) && name(a.global_scale) == name(b.global_scale) &&
         name(a.input_scale) == name(b.input_scale);
}

}  // namespace

Status same_model(const HfModel& a, const HfModel& b) {
  auto diff = [](const char* what) { return internal_error("the models differ in %s", what); };
  if (a.family != b.family || a.profile != b.profile || a.tested != b.tested || a.tied_head != b.tied_head ||
      a.formats != b.formats || a.quant.layout != b.quant.layout || a.vector_formats != b.vector_formats)
    return diff("family, profile or formats");
  const Qwen3Config &c = a.config, &d = b.config;
  if (c.hidden_size != d.hidden_size || c.num_hidden_layers != d.num_hidden_layers ||
      c.num_attention_heads != d.num_attention_heads || c.num_key_value_heads != d.num_key_value_heads ||
      c.head_dim != d.head_dim || c.intermediate_size != d.intermediate_size || c.vocab_size != d.vocab_size ||
      c.max_position_embeddings != d.max_position_embeddings || c.rms_norm_eps != d.rms_norm_eps ||
      c.rope_theta != d.rope_theta || c.tie_word_embeddings != d.tie_word_embeddings || c.bos_token_id != d.bos_token_id ||
      c.eos_token_id != d.eos_token_id)
    return diff("the config");
  const HfGeneration &g = a.generation, &h = b.generation;
  if (g.present != h.present || g.has_do_sample != h.has_do_sample || g.do_sample != h.do_sample ||
      g.has_temperature != h.has_temperature || g.has_top_k != h.has_top_k || g.has_top_p != h.has_top_p ||
      g.temperature != h.temperature || g.top_p != h.top_p || g.top_k != h.top_k || g.min_p != h.min_p ||
      g.repetition_penalty != h.repetition_penalty || g.presence_penalty != h.presence_penalty ||
      g.frequency_penalty != h.frequency_penalty || g.max_new_tokens != h.max_new_tokens ||
      g.bos_token_id != h.bos_token_id || g.pad_token_id != h.pad_token_id || g.eos_token_ids != h.eos_token_ids)
    return diff("the generation config");
  if (a.quant.present != b.quant.present || a.quant.excluded != b.quant.excluded || a.quant.kv_fp8 != b.quant.kv_fp8)
    return diff("the quantization config");
  const TensorPlan &p = a.plan, &q = b.plan;
  if (p.total_bytes != q.total_bytes || p.items.size() != q.items.size() || p.matrices.size() != q.matrices.size() ||
      p.skipped.size() != q.skipped.size())
    return diff("the plan");
  for (size_t i = 0; i < p.items.size(); ++i) {
    const PlanItem &x = p.items[i], &y = q.items[i];
    if (x.role != y.role || x.layer != y.layer || x.part != y.part || x.rows != y.rows || x.row_bytes != y.row_bytes ||
        x.offset != y.offset || x.nbytes != y.nbytes || x.src->name != y.src->name || x.src->describe() != y.src->describe())
      return diff("a plan item");
  }
  for (size_t i = 0; i < p.matrices.size(); ++i)
    if (p.matrices[i].role != q.matrices[i].role || p.matrices[i].layer != q.matrices[i].layer ||
        !same_format(p.matrices[i].format, q.matrices[i].format))
      return diff("a matrix format");
  for (size_t i = 0; i < p.skipped.size(); ++i)
    if (p.skipped[i]->name != q.skipped[i]->name) return diff("a skipped tensor");
  return Status::ok();
}

Result<uint64_t> packed_bytes(const HfFolder& folder, const HfModel& model, const PackOptions& options) {
  TS_ASSIGN_OR_RETURN(PackLayout l, make_layout(folder, model, options));
  return l.file_bytes;
}

Result<PackResult> pack_model(const HfFolder& folder, const HfModel& model, const std::string& out, const PackOptions& options) {
  auto step = [&](const char* name) { return options.at_step ? options.at_step(name) : Status::ok(); };
  std::string dir, name;
  TS_RETURN_IF_ERROR(split_path(out, &dir, &name));
  std::string target;
  TS_RETURN_IF_ERROR(check_target(folder, dir, name, &target));
  TS_ASSIGN_OR_RETURN(PackLayout l, make_layout(folder, model, options));
  TS_RETURN_IF_ERROR(check_space(dir, l.file_bytes));

  // The source's hashes (a record), then the file.
  if (options.on_progress) options.on_progress("hashing", 0, l.tensor_bytes);
  {
    ThreadPool pool(options.threads > 0 ? static_cast<size_t>(options.threads) : 0);
    const std::vector<HfShard>& shards = folder.shard_files();
    pool.parallel_for(0, shards.size(), [&](size_t i) {
      l.manifest.files[i].sha256 = Sha256::hex(Sha256::of(shards[i].data, static_cast<size_t>(shards[i].bytes)));
    });
  }
  if (options.on_progress) options.on_progress("hashing", l.tensor_bytes, l.tensor_bytes);
  for (const Sw2SourceFile& f : l.manifest.files) {
    const auto want = options.weight_sha256.find(f.name);
    if (want != options.weight_sha256.end() && want->second != f.sha256)
      return invalid_argument("%s is not the file that %s lists (another SHA-256)", f.name.c_str(), kDownloadRecord);
  }
  TS_RETURN_IF_ERROR(step("start"));
  TempFile tmp;
  TS_RETURN_IF_ERROR(tmp.create(dir, name));
  TS_RETURN_IF_ERROR(step("created"));
  if (::ftruncate(tmp.fd(), static_cast<off_t>(l.file_bytes)) != 0)
    return io_error("%s: resize: %s", shown(tmp.path(), 400).c_str(), std::strerror(errno));
  FileSink sink(tmp.fd(), l.data_offset, &l.records, l.tensor_bytes, &options.on_progress);
  TS_RETURN_IF_ERROR(run_plan(model.plan, &sink, options.piece_bytes));
  TS_RETURN_IF_ERROR(step("plan"));
  uint64_t written = sink.written();
  for (size_t i = model.plan.items.size(); i < l.order.size(); ++i) {
    put_hash(l.records[i].sha256, l.order[i]->data, static_cast<size_t>(l.order[i]->nbytes));
    TS_RETURN_IF_ERROR(pwrite_all(tmp.fd(), l.order[i]->data, static_cast<size_t>(l.order[i]->nbytes), l.data_offset + l.records[i].offset));
    written += l.order[i]->nbytes;
    if (options.on_progress) options.on_progress("packing", written, l.tensor_bytes);
  }
  if (options.on_progress) options.on_progress("packing", l.tensor_bytes, l.tensor_bytes);
  TS_RETURN_IF_ERROR(step("data"));
  TS_RETURN_IF_ERROR(write_head(tmp, &l, kSw2LayoutAsStored, {}, options));
  TS_RETURN_IF_ERROR(tmp.close_file());
  TS_RETURN_IF_ERROR(step("synced"));

  if (options.on_progress) options.on_progress("verifying", 0, l.tensor_bytes);
  {
    Sw2File f;
    TS_RETURN_IF_ERROR(f.open(tmp.path()).with_context("read back"));
    TS_RETURN_IF_ERROR(f.verify(options.threads).with_context("read back"));
    TS_RETURN_IF_ERROR(compare(f, folder, l).with_context("read back"));
    DetectOptions d;
    d.allow_untested = true;  // the caller decided that when it detected the folder
    auto again = detect_hf_model(f, d);
    if (!again.is_ok()) return again.status().with_context("read back");
    // `profile` may be one of the caller's own list; then only the rest is compared.
    again->profile = model.profile;
    again->tested = model.tested;
    TS_RETURN_IF_ERROR(same_model(model, *again).with_context("read back"));
  }
  if (options.on_progress) options.on_progress("verifying", l.tensor_bytes, l.tensor_bytes);
  TS_RETURN_IF_ERROR(step("checked"));
  TS_RETURN_IF_ERROR(tmp.give_name(target));
  TS_RETURN_IF_ERROR(step("named"));
  TS_RETURN_IF_ERROR(sync_dir(dir));
  PackResult r;
  r.path = target;
  r.file_bytes = l.file_bytes;
  r.tensors = l.order.size();
  r.tensor_bytes = l.tensor_bytes;
  r.revision = l.manifest.revision;
  for (const Text& t : l.texts) r.license = r.license || t.kind == static_cast<uint32_t>(Sw2Kind::kLicense);
  return r;
}

Result<DownloadRecord> read_download_record(const HfFolder& folder) {
  DownloadRecord r;
  auto text = folder.extra_text(kDownloadRecord, 1u << 20);
  if (!text.is_ok()) {
    if (text.status().code() == StatusCode::kNotFound) return r;
    return text.status();
  }
  auto bad = [](const char* what) { return invalid_argument("%s: %s", kDownloadRecord, what); };
  json::ParseOptions po;
  po.max_values = 65536;
  po.max_depth = 8;
  auto v = json::parse(*text, po);
  if (!v.is_ok()) return v.status().with_context(kDownloadRecord);
  const json::Value *repo = v->find("repo"), *revision = v->find("revision"), *files = v->find("files");
  if (!repo || !repo->is_string() || !revision || !revision->is_string()) return bad("needs 'repo' and 'revision' as strings");
  r.repo = repo->as_string();
  r.revision = revision->as_string();
  if (files) {
    if (!files->is_object()) return bad("'files' is not an object");
    for (const json::Member& m : files->as_object()) {
      const json::Value* h = m.value.find("sha256");
      if (!h) continue;
      if (!h->is_string() || h->as_string().size() != 64 || h->as_string().find_first_not_of("0123456789abcdef") != std::string::npos)
        return bad("a 'sha256' is not 64 lower-case hex digits");
      r.sha256[m.key] = h->as_string();
    }
  }
  return r;
}

Status may_remove_weights(const HfFolder& folder) {
  if (folder.dir().find("/models--") != std::string::npos || !folder.cache_revision().empty())
    return invalid_argument("%s is a shared download cache; its files are never removed", shown(folder.dir(), 400).c_str());
  for (const HfShard& s : folder.shard_files()) {
    const std::string path = folder.dir() + "/" + s.name;
    struct stat st;
    if (::lstat(path.c_str(), &st) != 0) return io_error("%s: %s", s.name.c_str(), std::strerror(errno));
    if (!S_ISREG(st.st_mode)) return invalid_argument("%s is a link or not a regular file; nothing is removed", s.name.c_str());
    if (st.st_nlink != 1) return invalid_argument("%s has other hard links; nothing is removed", s.name.c_str());
#if defined(__APPLE__)
    const auto& mt = st.st_mtimespec;
#else
    const auto& mt = st.st_mtim;
#endif
    if (static_cast<uint64_t>(st.st_dev) != s.dev || static_cast<uint64_t>(st.st_ino) != s.inode ||
        static_cast<uint64_t>(st.st_size) != s.bytes || mt.tv_sec != s.mtime_s || mt.tv_nsec != s.mtime_ns)
      return invalid_argument("%s changed since it was packed; nothing is removed", s.name.c_str());
  }
  if (folder.sharded()) {
    struct stat st;
    if (::lstat((folder.dir() + "/model.safetensors.index.json").c_str(), &st) != 0 || !S_ISREG(st.st_mode))
      return invalid_argument("the shard index is a link or gone; nothing is removed");
  }
  return Status::ok();
}

Status remove_weights(const HfFolder& folder, const std::string& packed) {
  TS_RETURN_IF_ERROR(may_remove_weights(folder));
  Sw2File f;
  TS_RETURN_IF_ERROR(f.open(packed));
  TS_RETURN_IF_ERROR(f.verify());
  const std::vector<StTensor>& a = folder.tensors().all();
  const std::vector<StTensor>& b = f.tensors().all();
  bool same = a.size() == b.size() && f.manifest().files.size() == folder.shard_files().size();
  for (size_t i = 0; same && i < a.size(); ++i)
    same = a[i].name == b[i].name && a[i].dtype == b[i].dtype && a[i].shape == b[i].shape && a[i].nbytes == b[i].nbytes &&
           std::memcmp(a[i].data, b[i].data, static_cast<size_t>(a[i].nbytes)) == 0;
  if (!same) return invalid_argument("%s is not this model; nothing is removed", shown(packed, 400).c_str());
  TS_RETURN_IF_ERROR(may_remove_weights(folder));
  for (const HfShard& s : folder.shard_files())
    if (::unlink((folder.dir() + "/" + s.name).c_str()) != 0) return io_error("%s: %s", s.name.c_str(), std::strerror(errno));
  if (folder.sharded() && ::unlink((folder.dir() + "/model.safetensors.index.json").c_str()) != 0)
    return io_error("model.safetensors.index.json: %s", std::strerror(errno));
  return Status::ok();
}

}  // namespace weights
}  // namespace ts
