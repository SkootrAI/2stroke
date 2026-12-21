#include "weights/sw2.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>

#include "core/thread_pool.h"
#include "server/json.h"
#include "weights/hf_folder.h"

namespace ts {
namespace weights {

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "the .2sw structures are read as little-endian"
#endif

namespace {

unsigned long long ull(uint64_t v) { return static_cast<unsigned long long>(v); }

struct DTypeCode {
  StDType t;
  uint8_t code;
};
constexpr DTypeCode kDTypeCodes[] = {
    {StDType::kBool, 1}, {StDType::kU8, 2},   {StDType::kI8, 3},   {StDType::kU16, 4},     {StDType::kI16, 5},
    {StDType::kF16, 6},  {StDType::kBF16, 7}, {StDType::kU32, 8},  {StDType::kI32, 9},     {StDType::kF32, 10},
    {StDType::kU64, 11}, {StDType::kI64, 12}, {StDType::kF64, 13}, {StDType::kF8E4M3, 14}, {StDType::kF8E5M2, 15}};

bool equal_hash(const uint8_t* stored, const void* data, size_t n) {
  const Sha256::Digest d = Sha256::of(data, n);
  return std::memcmp(stored, d.data(), d.size()) == 0;
}

// A short printable text of a manifest.
Status text_field(const json::Value& v, const char* key, size_t max, std::string* out) {
  if (!v.is_string()) return invalid_argument("'%s' is a JSON %s, supported: a string", key, json::type_name(v.type()));
  const std::string& s = v.as_string();
  if (s.size() > max) return resource_exhausted("'%s' has %zu bytes, the limit is %zu", key, s.size(), max);
  for (char c : s)
    if (c < 0x20 || c > 0x7e) return invalid_argument("'%s' is not printable ASCII", key);
  *out = s;
  return Status::ok();
}

// What fits a plain file name in a listing. Never used as a path.
bool plain_name(const std::string& s) {
  if (s.empty() || s.size() > 255 || s[0] == '.') return false;
  return s.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-") == std::string::npos;
}

}  // namespace

const char* sw2_text_name(uint32_t kind) {
  switch (static_cast<Sw2Kind>(kind)) {
    case Sw2Kind::kConfig: return "config.json";
    case Sw2Kind::kQuant: return "hf_quant_config.json";
    case Sw2Kind::kGeneration: return "generation_config.json";
    case Sw2Kind::kTokenizer: return "tokenizer.json";
    case Sw2Kind::kTokenizerConfig: return "tokenizer_config.json";
    case Sw2Kind::kVocab: return "vocab.json";
    case Sw2Kind::kMerges: return "merges.txt";
    case Sw2Kind::kAddedTokens: return "added_tokens.json";
    case Sw2Kind::kSpecialTokensMap: return "special_tokens_map.json";
    case Sw2Kind::kChatTemplate: return "chat_template.jinja";
    case Sw2Kind::kLicense: return "LICENSE";
    default: return nullptr;
  }
}

bool sw2_allowed(uint32_t kind, uint32_t layout) {
  (void)layout;
  return kind >= 1 && kind <= kSw2Kinds;
}

bool sw2_required(uint32_t kind, uint32_t layout) {
  (void)layout;
  switch (static_cast<Sw2Kind>(kind)) {
    case Sw2Kind::kIndex:
    case Sw2Kind::kNames:
    case Sw2Kind::kConfig:
    case Sw2Kind::kTokenizer:
    case Sw2Kind::kManifest:
    case Sw2Kind::kData: return true;
    default: return false;
  }
}

uint64_t sw2_max_bytes(uint32_t kind, const HfLimits& limits) {
  switch (static_cast<Sw2Kind>(kind)) {
    case Sw2Kind::kIndex: return limits.max_tensors * sizeof(Sw2Tensor);
    case Sw2Kind::kNames: return static_cast<uint64_t>(limits.max_tensors) * limits.max_tensor_name;
    case Sw2Kind::kConfig:
    case Sw2Kind::kQuant:
    case Sw2Kind::kGeneration: return limits.max_config_bytes;
    case Sw2Kind::kLicense: return kSw2MaxLicense;
    case Sw2Kind::kManifest: return kSw2MaxManifest;
    case Sw2Kind::kData: return 1ull << 60;
    default: return limits.max_tokenizer_bytes;
  }
}

uint8_t sw2_dtype_code(StDType t) {
  for (const DTypeCode& d : kDTypeCodes)
    if (d.t == t) return d.code;
  return 0;
}

bool sw2_dtype(uint8_t code, StDType* out) {
  for (const DTypeCode& d : kDTypeCodes)
    if (d.code == code) {
      *out = d.t;
      return true;
    }
  return false;
}

std::string sw2_manifest_json(const Sw2Manifest& m) {
  json::Value files = json::Value::array();
  for (const Sw2SourceFile& f : m.files) {
    json::Value v = json::Value::object();
    v.set("name", f.name);
    v.set("bytes", f.bytes);
    v.set("sha256", f.sha256);
    files.push_back(std::move(v));
  }
  json::Value source = json::Value::object();
  source.set("repo", m.repo);
  source.set("revision", m.revision);
  source.set("files", std::move(files));
  json::Value v = json::Value::object();
  v.set("packer", m.packer);
  v.set("family", m.family);
  v.set("name", m.name);
  v.set("quantization", m.quantization);
  v.set("source", std::move(source));
  return json::serialize(v);
}

Result<Sw2Manifest> sw2_parse_manifest(std::string_view text) {
  json::ParseOptions po;
  po.max_bytes = kSw2MaxManifest;
  po.max_values = 8192;
  po.max_depth = 5;
  auto parsed = json::parse(text, po);
  if (!parsed.is_ok()) return parsed.status();
  if (!parsed->is_object()) return invalid_argument("not a JSON object");
  // Every key must be there and no other: exactly one form.
  auto keys = [](const json::Value& v, const char* what, std::vector<const char*> want) -> Status {
    if (!v.is_object()) return invalid_argument("%s is a JSON %s, supported: an object", what, json::type_name(v.type()));
    for (const json::Member& m : v.as_object()) {
      bool known = false;
      for (const char* k : want) known = known || m.key == k;
      if (!known) return invalid_argument("unknown key '%s' in %s", shown(m.key).c_str(), what);
    }
    for (const char* k : want)
      if (!v.find(k)) return invalid_argument("no '%s' in %s", k, what);
    return Status::ok();
  };
  TS_RETURN_IF_ERROR(keys(*parsed, "the manifest", {"packer", "family", "name", "quantization", "source"}));
  Sw2Manifest m;
  TS_RETURN_IF_ERROR(text_field(*parsed->find("packer"), "packer", 64, &m.packer));
  TS_RETURN_IF_ERROR(text_field(*parsed->find("family"), "family", 64, &m.family));
  TS_RETURN_IF_ERROR(text_field(*parsed->find("name"), "name", 256, &m.name));
  TS_RETURN_IF_ERROR(text_field(*parsed->find("quantization"), "quantization", 256, &m.quantization));
  const json::Value& source = *parsed->find("source");
  TS_RETURN_IF_ERROR(keys(source, "'source'", {"repo", "revision", "files"}));
  TS_RETURN_IF_ERROR(text_field(*source.find("repo"), "repo", 256, &m.repo));
  TS_RETURN_IF_ERROR(text_field(*source.find("revision"), "revision", 128, &m.revision));
  const json::Value& files = *source.find("files");
  if (!files.is_array()) return invalid_argument("'files' is a JSON %s, supported: an array", json::type_name(files.type()));
  if (files.size() > 1024) return resource_exhausted("'files' has %zu entries, the limit is 1024", files.size());
  for (const json::Value& v : files.as_array()) {
    TS_RETURN_IF_ERROR(keys(v, "a file of 'source'", {"name", "bytes", "sha256"}));
    Sw2SourceFile f;
    TS_RETURN_IF_ERROR(text_field(*v.find("name"), "file name", 255, &f.name));
    if (!plain_name(f.name)) return invalid_argument("'%s' is not a plain file name", shown(f.name).c_str());
    if (!v.find("bytes")->get_uint64(&f.bytes)) return invalid_argument("'bytes' is not a non-negative integer");
    TS_RETURN_IF_ERROR(text_field(*v.find("sha256"), "sha256", 64, &f.sha256));
    if (f.sha256.size() != 64 || f.sha256.find_first_not_of("0123456789abcdef") != std::string::npos)
      return invalid_argument("'sha256' is not 64 lower-case hex digits");
    m.files.push_back(std::move(f));
  }
  return m;
}

Sw2File::~Sw2File() { close(); }

void Sw2File::drop_page_cache() const {
  if (map_ && size_ > 0) {
    ::madvise(map_, static_cast<size_t>(size_), MADV_DONTNEED);
  }
}

void Sw2File::close() {
  if (map_) ::munmap(map_, static_cast<size_t>(size_));
  map_ = nullptr;
  base_ = nullptr;
  size_ = dev_ = inode_ = data_offset_ = tensor_bytes_ = 0;
  layout_ = 0;
  path_.clear();
  config_.clear();
  quant_.clear();
  generation_.clear();
  sections_.clear();
  records_.clear();
  names_.clear();
  tensors_ = TensorList();
  manifest_ = Sw2Manifest();
}

Status Sw2File::open(const std::string& path, const HfLimits& limits) {
  close();
  const std::string name = shown(path, 400);
  // O_NONBLOCK: a pipe must not block. The file that is checked is the file that is mapped.
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
  if (fd < 0) return io_error("%s: open: %s", name.c_str(), std::strerror(errno));
  struct stat st;
  if (::fstat(fd, &st) != 0) {
    const int e = errno;
    ::close(fd);
    return io_error("%s: stat: %s", name.c_str(), std::strerror(e));
  }
  if (!S_ISREG(st.st_mode)) {
    ::close(fd);
    return invalid_argument("%s: is not a regular file", name.c_str());
  }
  if (st.st_size < static_cast<off_t>(kHeaderRegion)) {
    ::close(fd);
    return invalid_argument("%s: %llu bytes is too small for a .2sw file", name.c_str(), ull(static_cast<uint64_t>(st.st_size)));
  }
  size_ = static_cast<uint64_t>(st.st_size);
#if defined(__APPLE__)
  // Avoid filling macOS unified buffer cache with large .2sw files during load, which otherwise
  // compresses Metal weight buffers on tight-RAM unified-memory Macs.
  if (size_ >= (uint64_t{4} << 30)) (void)::fcntl(fd, F_NOCACHE, 1);
#endif
  void* m = ::mmap(nullptr, static_cast<size_t>(size_), PROT_READ, MAP_PRIVATE, fd, 0);
  const int map_errno = errno;
  ::close(fd);
  if (m == MAP_FAILED) {
    size_ = 0;
    return io_error("%s: mmap: %s", name.c_str(), std::strerror(map_errno));
  }
  map_ = m;
  base_ = static_cast<const uint8_t*>(m);
  path_ = path;
  dev_ = static_cast<uint64_t>(st.st_dev);
  inode_ = static_cast<uint64_t>(st.st_ino);
  Status s = parse(limits);
  if (!s.is_ok()) {
    close();
    return s.with_context(name);
  }
  return s;
}

Status Sw2File::open_memory(const uint8_t* data, size_t bytes, const HfLimits& limits) {
  close();
  if (bytes < kHeaderRegion) return invalid_argument("%zu bytes is too small for a .2sw file", bytes);
  base_ = data;
  size_ = bytes;
  path_ = "(memory)";
  Status s = parse(limits);
  if (!s.is_ok()) close();
  return s;
}

bool Sw2File::zeros(uint64_t from, uint64_t to) const {
  for (uint64_t i = from; i < to; ++i)
    if (base_[i] != 0) return false;
  return true;
}

Status Sw2File::parse(const HfLimits& limits) {
  Sw2Header h;
  std::memcpy(&h, base_, sizeof h);
  if (std::memcmp(h.magic, kMagic, sizeof kMagic) != 0) return invalid_argument("not a .2sw file (bad magic)");
  if (h.version != kSw2Version) return unimplemented("format version %u (this reads version %u)", h.version, kSw2Version);
  if (h.header_bytes != kHeaderRegion) return invalid_argument("header size %u, supported: %zu", h.header_bytes, kHeaderRegion);
  {
    std::vector<uint8_t> region(base_, base_ + kHeaderRegion);
    std::memset(region.data() + offsetof(Sw2Header, header_sha256), 0, sizeof h.header_sha256);
    if (!equal_hash(h.header_sha256, region.data(), region.size()))
      return invalid_argument("the header fails its checksum (corrupt header)");
  }
  if (!zeros(sizeof h, kHeaderRegion)) return invalid_argument("unknown header fields (bytes after the header are not zero)");
  if (h.layout != kSw2LayoutAsStored)
    return unimplemented("tensor layout %u, supported: %u", h.layout, kSw2LayoutAsStored);
  layout_ = h.layout;
  if (h.file_bytes != size_)
    return invalid_argument("file is %llu bytes, the header says %llu (truncated or extended)", ull(size_), ull(h.file_bytes));
  if (h.section_count == 0 || h.section_count > kSw2Kinds)
    return invalid_argument("%u sections, supported: 1 to %u", h.section_count, kSw2Kinds);
  const uint64_t table_bytes = static_cast<uint64_t>(h.section_count) * sizeof(Sw2Section);
  if (table_bytes > size_ - kHeaderRegion) return invalid_argument("the section table is outside the file");
  if (!equal_hash(h.table_sha256, base_ + kHeaderRegion, static_cast<size_t>(table_bytes)))
    return invalid_argument("the section table fails its checksum (corrupt table)");

  // Every section is exactly where the layout puts it.
  sections_.resize(h.section_count);
  std::memcpy(sections_.data(), base_ + kHeaderRegion, static_cast<size_t>(table_bytes));
  uint64_t end = kHeaderRegion + table_bytes;
  uint32_t last = 0;
  for (const Sw2Section& s : sections_) {
    const uint32_t k = s.kind;
    if (!sw2_allowed(k, layout_)) return unimplemented("unknown section %u", k);
    const bool is_data = k == static_cast<uint32_t>(Sw2Kind::kData);
    if (data_offset_ != 0 || (!is_data && k <= last)) return invalid_argument("section %u is out of order or there twice", k);
    last = k;
    if (s.flags != 0 || s.reserved != 0) return unimplemented("section %u has unknown flags or fields", k);
    const uint64_t at = align_up(end, is_data ? kHeaderRegion : kSw2SectionAlign);
    if (s.offset != at || at > size_ || s.bytes > size_ - at)
      return invalid_argument("section %u at %llu with %llu bytes is not where the layout puts it, or outside the file", k,
                              ull(s.offset), ull(s.bytes));
    if (s.bytes == 0) return invalid_argument("section %u is empty", k);
    if (s.bytes > sw2_max_bytes(k, limits))
      return resource_exhausted("section %u has %llu bytes, the limit is %llu", k, ull(s.bytes), ull(sw2_max_bytes(k, limits)));
    if (!zeros(end, at)) return invalid_argument("the padding before section %u is not zero", k);
    if (is_data) {
      static constexpr uint8_t kZero[32] = {};
      if (std::memcmp(s.sha256, kZero, 32) != 0) return unimplemented("section %u has an unknown checksum", k);
      data_offset_ = at;
    } else if (!equal_hash(s.sha256, base_ + at, static_cast<size_t>(s.bytes))) {
      return invalid_argument("section %u fails its checksum (corrupt)", k);
    }
    end = at + s.bytes;
  }
  if (end != size_) return invalid_argument("%llu bytes after the last section", ull(size_ - end));
  for (uint32_t k = 1; k <= kSw2Kinds; ++k)
    if (sw2_required(k, layout_) && section(static_cast<Sw2Kind>(k)).empty()) return invalid_argument("section %u is missing", k);

  // Tensors: in order, each at the next aligned place, the last one ends the data.
  const std::string_view index = section(Sw2Kind::kIndex), names = section(Sw2Kind::kNames);
  const uint64_t data_bytes = section(Sw2Kind::kData).size();
  if (index.size() % sizeof(Sw2Tensor) != 0) return invalid_argument("the index has %zu bytes, not a multiple of %zu", index.size(), sizeof(Sw2Tensor));
  records_.resize(index.size() / sizeof(Sw2Tensor));
  std::memcpy(records_.data(), index.data(), index.size());
  std::vector<StTensor> all;
  all.reserve(records_.size());
  size_t name_at = 0;
  uint64_t cursor = 0;
  for (size_t i = 0; i < records_.size(); ++i) {
    const Sw2Tensor& r = records_[i];
    if (r.name_bytes > limits.max_tensor_name || r.name_bytes > names.size() - name_at)
      return invalid_argument("tensor %zu: its name is too long or outside the names", i);
    StTensor t;
    t.name.assign(names.substr(name_at, r.name_bytes));
    name_at += r.name_bytes;
    const std::string who = "tensor '" + shown(t.name) + "'";
    if (!sw2_dtype(r.dtype, &t.dtype)) return unimplemented("%s: unknown dtype %u", who.c_str(), r.dtype);
    if (r.ndim > kSw2MaxDims) return invalid_argument("%s: %u dims, the limit is %zu", who.c_str(), r.ndim, kSw2MaxDims);
    if (r.reserved != 0 || r.reserved2 != 0) return unimplemented("%s: unknown fields", who.c_str());
    uint64_t n = st_dtype_size(t.dtype);
    for (size_t d = 0; d < kSw2MaxDims; ++d) {
      const int64_t v = r.shape[d];
      if (d >= r.ndim) {
        if (v != 0) return invalid_argument("%s: an unused dim is not zero", who.c_str());
        continue;
      }
      if (v <= 0) return invalid_argument("%s: a dim is not positive", who.c_str());
      if (__builtin_mul_overflow(n, static_cast<uint64_t>(v), &n)) return invalid_argument("%s: its size overflows", who.c_str());
      t.shape.push_back(v);
    }
    if (n != r.nbytes)
      return invalid_argument("%s: %s needs %llu bytes, the index says %llu", who.c_str(), t.describe().c_str(), ull(n), ull(r.nbytes));
    if (cursor > data_bytes) return out_of_range("%s is outside the data", who.c_str());
    const uint64_t at = align_up(cursor, kTensorAlign);
    if (r.offset != at) return invalid_argument("%s is at %llu, its place is %llu", who.c_str(), ull(r.offset), ull(at));
    if (at > data_bytes || n > data_bytes - at) return out_of_range("%s is outside the data", who.c_str());
    cursor = at + n;
    t.begin = at;
    t.nbytes = n;
    t.data = base_ + data_offset_ + at;
    tensor_bytes_ += n;
    names_.push_back(t.name);
    all.push_back(std::move(t));
  }
  if (name_at != names.size()) return invalid_argument("%zu bytes after the last tensor name", names.size() - name_at);
  if (cursor != data_bytes) return invalid_argument("%llu bytes after the last tensor", ull(data_bytes - cursor));
  TS_ASSIGN_OR_RETURN(tensors_, TensorList::make(std::move(all), limits));

  auto manifest = sw2_parse_manifest(section(Sw2Kind::kManifest));
  if (!manifest.is_ok()) return manifest.status().with_context("manifest");
  manifest_ = std::move(*manifest);
  config_ = section(Sw2Kind::kConfig);
  quant_ = section(Sw2Kind::kQuant);
  generation_ = section(Sw2Kind::kGeneration);
  return Status::ok();
}

std::string_view Sw2File::section(Sw2Kind kind) const {
  for (const Sw2Section& s : sections_)
    if (s.kind == static_cast<uint32_t>(kind))
      return std::string_view(reinterpret_cast<const char*>(base_) + s.offset, static_cast<size_t>(s.bytes));
  return {};
}

Result<std::string> Sw2File::text(const std::string& name) const {
  // The tokenizer and template files, as HfFolder::text.
  for (uint32_t k = static_cast<uint32_t>(Sw2Kind::kTokenizer); k <= static_cast<uint32_t>(Sw2Kind::kChatTemplate); ++k)
    if (name == sw2_text_name(k)) {
      const std::string_view s = section(static_cast<Sw2Kind>(k));
      if (!s.empty()) return std::string(s);
    }
  return not_found("%s: the model file has no such text", shown(name).c_str());
}

Status Sw2File::verify(int threads) const {
  if (!base_) return invalid_argument("verify of a closed file");
  uint64_t end = data_offset_;
  for (size_t i = 0; i < records_.size(); ++i) {
    if (!zeros(end, data_offset_ + records_[i].offset))
      return invalid_argument("%s: the padding before tensor '%s' is not zero (corrupt data)", shown(path_, 400).c_str(), names_[i].c_str());
    end = data_offset_ + records_[i].offset + records_[i].nbytes;
  }
  if (!zeros(end, size_)) return invalid_argument("%s: the padding after the last tensor is not zero (corrupt data)", shown(path_, 400).c_str());
  std::vector<size_t> order(records_.size());
  for (size_t i = 0; i < order.size(); ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return records_[a].nbytes > records_[b].nbytes; });
  std::atomic<size_t> bad{records_.size()};
  ThreadPool pool(threads > 0 ? static_cast<size_t>(threads) : 0);
  pool.parallel_for(0, order.size(), [&](size_t j) {
    const Sw2Tensor& r = records_[order[j]];
    if (equal_hash(r.sha256, base_ + data_offset_ + r.offset, static_cast<size_t>(r.nbytes))) return;
    size_t seen = bad.load();
    while (order[j] < seen && !bad.compare_exchange_weak(seen, order[j])) {
    }
  });
  if (bad.load() != records_.size())
    return invalid_argument("%s: tensor '%s' fails its checksum (corrupt data)", shown(path_, 400).c_str(), names_[bad.load()].c_str());
  return Status::ok();
}

Status check_sw2_family(const Sw2File& file, const std::string& detected) {
  if (file.manifest().family == detected) return Status::ok();
  return invalid_argument("%s: the manifest says family '%s', but this is '%s'", shown(file.dir(), 400).c_str(),
                          shown(file.manifest().family).c_str(), detected.c_str());
}

Result<uint32_t> sw2_file_version(const std::string& path) {
  const std::string name = shown(path, 400);
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
  if (fd < 0) return io_error("%s: open: %s", name.c_str(), std::strerror(errno));
  struct stat st;
  char b[12];
  const bool regular = ::fstat(fd, &st) == 0 && S_ISREG(st.st_mode);
  const ssize_t n = regular ? ::pread(fd, b, sizeof b, 0) : -1;
  ::close(fd);
  if (!regular) return invalid_argument("%s: is not a regular file", name.c_str());
  if (n != static_cast<ssize_t>(sizeof b) || std::memcmp(b, kMagic, sizeof kMagic) != 0)
    return invalid_argument("%s: not a .2sw file (bad magic)", name.c_str());
  uint32_t v;
  std::memcpy(&v, b + 8, 4);
  return v;
}

Result<std::unique_ptr<ModelSource>> open_model_source(const std::string& path, const HfLimits& limits) {
  struct stat st;
  if (::stat(path.c_str(), &st) != 0) return io_error("%s: %s", shown(path, 400).c_str(), std::strerror(errno));
  if (S_ISDIR(st.st_mode)) {
    auto f = std::make_unique<HfFolder>();
    TS_RETURN_IF_ERROR(f->open(path, limits));
    return std::unique_ptr<ModelSource>(std::move(f));
  }
  TS_ASSIGN_OR_RETURN(const uint32_t version, sw2_file_version(path));
  if (version == kFormatVersion)
    return unimplemented("%s: a version 1 .2sw file (Inkling 2 Mini); this opens model folders and version %u files",
                         shown(path, 400).c_str(), kSw2Version);
  auto f = std::make_unique<Sw2File>();
  TS_RETURN_IF_ERROR(f->open(path, limits));
  return std::unique_ptr<ModelSource>(std::move(f));
}

}  // namespace weights
}  // namespace ts
