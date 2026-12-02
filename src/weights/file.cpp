#include "weights/file.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <set>

#include "core/thread_pool.h"

namespace ts {
namespace weights {

namespace {

Status pwrite_all(int fd, const void* data, size_t n, uint64_t offset, const std::string& path) {
  const uint8_t* p = static_cast<const uint8_t*>(data);
  while (n > 0) {
    const size_t step = n < (1u << 30) ? n : (1u << 30);
    const ssize_t w = ::pwrite(fd, p, step, static_cast<off_t>(offset));
    if (w < 0) {
      if (errno == EINTR) continue;
      return io_error("%s: write: %s", path.c_str(), std::strerror(errno));
    }
    if (w == 0) return io_error("%s: write returned 0", path.c_str());
    p += w;
    n -= static_cast<size_t>(w);
    offset += static_cast<uint64_t>(w);
  }
  return Status::ok();
}

std::string shape_text(const std::vector<int64_t>& shape) {
  std::string s = "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i) s += ", ";
    s += std::to_string(shape[i]);
  }
  return s + "]";
}

bool printable_name(const char* p, size_t n) {
  if (n == 0 || n > kMaxNameBytes) return false;
  for (size_t i = 0; i < n; ++i)
    if (p[i] < 0x21 || p[i] > 0x7e) return false;
  return true;
}

// Bytes a tensor needs, or 0 on overflow / bad shape.
uint64_t tensor_bytes(DType dtype, const std::vector<int64_t>& shape) {
  if (shape.empty() || shape.size() > static_cast<size_t>(kMaxDims)) return 0;
  uint64_t n = dtype_size(dtype);
  for (int64_t d : shape) {
    if (d <= 0 || static_cast<uint64_t>(d) > (1ull << 40) / n) return 0;
    n *= static_cast<uint64_t>(d);
  }
  return n;
}

}  // namespace

std::string TensorInfo::describe() const {
  char buf[64];
  std::snprintf(buf, sizeof(buf), " %s @%llu", layout_name(layout), static_cast<unsigned long long>(offset));
  return std::string(dtype_name(dtype)) + shape_text(shape) + buf;
}

// ---- writer --------------------------------------------------------------------------------------

FileWriter::~FileWriter() { abort(); }

void FileWriter::abort() {
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
    ::unlink(tmp_path_.c_str());
  }
}

Status FileWriter::begin(const std::string& path, const FileOptions& options, std::vector<TensorInfo> tensors) {
  abort();
  if (tensors.empty()) return invalid_argument("a weight file needs at least one tensor");
  if (options.meta_json.size() > (64u << 20)) return invalid_argument("meta JSON too large");
  path_ = path;
  tmp_path_ = path + ".tmp";
  options_ = options;
  tensors_ = std::move(tensors);
  written_.assign(tensors_.size(), false);
  strings_.clear();

  std::set<std::string> names;
  for (const TensorInfo& t : tensors_) {
    if (!printable_name(t.name.data(), t.name.size()))
      return invalid_argument("tensor name '%s' is empty, too long or not printable ASCII", t.name.c_str());
    if (!names.insert(t.name).second) return invalid_argument("duplicate tensor name '%s'", t.name.c_str());
  }
  // Data offsets: text tensors first, then vision, each in the given order.
  uint64_t cursor = 0;
  for (int pass = 0; pass < 2; ++pass) {
    const Group g = pass == 0 ? Group::kText : Group::kVision;
    for (TensorInfo& t : tensors_) {
      if (t.group != g) continue;
      t.nbytes = tensor_bytes(t.dtype, t.shape);
      if (t.nbytes == 0) return invalid_argument("tensor '%s': bad shape %s", t.name.c_str(), shape_text(t.shape).c_str());
      t.offset = cursor;
      cursor = align_up(cursor + t.nbytes, kTensorAlign);
    }
    if (pass == 0) text_bytes_ = cursor;
  }
  data_bytes_ = cursor;

  for (const TensorInfo& t : tensors_) strings_ += t.name;
  index_offset_ = kHeaderRegion;
  const uint64_t index_bytes = tensors_.size() * sizeof(TensorRecord);
  strings_offset_ = index_offset_ + index_bytes;
  config_offset_ = align_up(strings_offset_ + strings_.size(), 8);
  meta_offset_ = config_offset_ + sizeof(ModelConfig);
  data_offset_ = align_up(meta_offset_ + options_.meta_json.size(), kHeaderRegion);

  fd_ = ::open(tmp_path_.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
  if (fd_ < 0) return io_error("%s: create: %s", tmp_path_.c_str(), std::strerror(errno));
  if (::ftruncate(fd_, static_cast<off_t>(data_offset_ + data_bytes_)) != 0) {
    const Status s = io_error("%s: resize to %llu bytes: %s", tmp_path_.c_str(),
                              static_cast<unsigned long long>(data_offset_ + data_bytes_), std::strerror(errno));
    abort();
    return s;
  }
  return Status::ok();
}

Status FileWriter::write(size_t index, const void* data, size_t bytes) {
  if (fd_ < 0) return invalid_argument("FileWriter::write before begin()");
  if (index >= tensors_.size()) return out_of_range("tensor index %zu of %zu", index, tensors_.size());
  TensorInfo& t = tensors_[index];
  if (written_[index]) return invalid_argument("tensor '%s' written twice", t.name.c_str());
  if (bytes != t.nbytes)
    return invalid_argument("tensor '%s': %zu bytes given, %llu expected", t.name.c_str(), bytes,
                            static_cast<unsigned long long>(t.nbytes));
  t.checksum = hash64(data, bytes);
  TS_RETURN_IF_ERROR(pwrite_all(fd_, data, bytes, data_offset_ + t.offset, tmp_path_));
  written_[index] = true;
  return Status::ok();
}

Status FileWriter::finish() {
  if (fd_ < 0) return invalid_argument("FileWriter::finish before begin()");
  for (size_t i = 0; i < tensors_.size(); ++i)
    if (!written_[i]) return invalid_argument("tensor '%s' was never written", tensors_[i].name.c_str());

  // Index in data-offset order.
  std::vector<size_t> order(tensors_.size());
  for (size_t i = 0; i < order.size(); ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return tensors_[a].offset < tensors_[b].offset; });
  std::vector<TensorRecord> recs(tensors_.size());
  std::vector<uint32_t> name_off(tensors_.size());
  uint32_t so = 0;
  for (size_t i = 0; i < tensors_.size(); ++i) {
    name_off[i] = so;
    so += static_cast<uint32_t>(tensors_[i].name.size());
  }
  for (size_t r = 0; r < order.size(); ++r) {
    const TensorInfo& t = tensors_[order[r]];
    TensorRecord& rec = recs[r];
    std::memset(&rec, 0, sizeof(rec));
    rec.name_offset = name_off[order[r]];
    rec.name_bytes = static_cast<uint32_t>(t.name.size());
    rec.dtype = static_cast<uint8_t>(t.dtype);
    rec.layout = static_cast<uint8_t>(t.layout);
    rec.ndim = static_cast<uint8_t>(t.shape.size());
    rec.group = static_cast<uint8_t>(t.group);
    for (size_t d = 0; d < t.shape.size(); ++d) rec.shape[d] = t.shape[d];
    rec.offset = t.offset;
    rec.nbytes = t.nbytes;
    rec.checksum = t.checksum;
  }

  // Metadata sections, contiguous from index_offset_ up to meta end (with alignment padding zero).
  const uint64_t meta_end = meta_offset_ + options_.meta_json.size();
  std::vector<uint8_t> sections(meta_end - index_offset_, 0);
  std::memcpy(sections.data(), recs.data(), recs.size() * sizeof(TensorRecord));
  std::memcpy(sections.data() + (strings_offset_ - index_offset_), strings_.data(), strings_.size());
  std::memcpy(sections.data() + (config_offset_ - index_offset_), &options_.config, sizeof(ModelConfig));
  std::memcpy(sections.data() + (meta_offset_ - index_offset_), options_.meta_json.data(), options_.meta_json.size());
  TS_RETURN_IF_ERROR(pwrite_all(fd_, sections.data(), sections.size(), index_offset_, tmp_path_));

  FileHeader h;
  std::memset(&h, 0, sizeof(h));
  std::memcpy(h.magic, kMagic, sizeof(kMagic));
  h.format_version = kFormatVersion;
  h.header_bytes = sizeof(FileHeader);
  h.layout_version = kLayoutVersion;
  h.model_id = options_.model_id;
  h.dense_mode = static_cast<uint32_t>(options_.dense_mode);
  h.q8_group = options_.q8_group;
  h.q8_method = options_.q8_method;
  h.tensor_count = static_cast<uint32_t>(tensors_.size());
  bool vision = false;
  for (const TensorInfo& t : tensors_) vision |= t.group == Group::kVision;
  h.flags = vision ? 1u : 0u;
  h.index_offset = index_offset_;
  h.index_bytes = recs.size() * sizeof(TensorRecord);
  h.strings_offset = strings_offset_;
  h.strings_bytes = strings_.size();
  h.config_offset = config_offset_;
  h.config_bytes = sizeof(ModelConfig);
  h.meta_offset = meta_offset_;
  h.meta_bytes = options_.meta_json.size();
  h.data_offset = data_offset_;
  h.data_bytes = data_bytes_;
  h.text_bytes = text_bytes_;
  h.file_bytes = data_offset_ + data_bytes_;
  h.meta_checksum = hash64(sections.data(), sections.size());
  h.header_checksum = 0;
  h.header_checksum = hash64(&h, sizeof(h));
  TS_RETURN_IF_ERROR(pwrite_all(fd_, &h, sizeof(h), 0, tmp_path_));

  if (::fsync(fd_) != 0) return io_error("%s: fsync: %s", tmp_path_.c_str(), std::strerror(errno));
  ::close(fd_);
  fd_ = -1;
  if (::rename(tmp_path_.c_str(), path_.c_str()) != 0) {
    const Status s = io_error("rename %s -> %s: %s", tmp_path_.c_str(), path_.c_str(), std::strerror(errno));
    ::unlink(tmp_path_.c_str());
    return s;
  }
  return Status::ok();
}

// ---- reader --------------------------------------------------------------------------------------

WeightFile::~WeightFile() { close(); }

void WeightFile::close() {
  if (map_) munmap(map_, map_size_);
  map_ = nullptr;
  map_size_ = 0;
  owned_data_.clear();
  owned_data_.shrink_to_fit();
  data_ = nullptr;
  std::memset(&header_, 0, sizeof(header_));
  std::memset(&config_, 0, sizeof(config_));
  meta_.clear();
  tensors_.clear();
  by_name_.clear();
  path_.clear();
}

void WeightFile::open_memory(const FileHeader& header, const ModelConfig& config, std::vector<TensorInfo> tensors,
                             std::vector<uint8_t> data, std::string label) {
  close();
  path_ = std::move(label);
  header_ = header;
  config_ = config;
  meta_ = "{}";
  tensors_ = std::move(tensors);
  for (size_t i = 0; i < tensors_.size(); ++i) by_name_[tensors_[i].name] = i;
  owned_data_ = std::move(data);
  data_ = owned_data_.empty() ? nullptr : owned_data_.data();
}

Status WeightFile::open(const std::string& path, const ReadOptions& options) {
  return open_slice(path, 0, 0, options);
}

Status WeightFile::open_slice(const std::string& path, uint64_t slice_offset, uint64_t slice_bytes,
                              const ReadOptions& options) {
  close();
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return io_error("%s: open: %s", path.c_str(), std::strerror(errno));
  struct stat st;
  if (fstat(fd, &st) != 0) {
    const int e = errno;
    ::close(fd);
    return io_error("%s: stat: %s", path.c_str(), std::strerror(e));
  }
  const uint64_t file_size = static_cast<uint64_t>(st.st_size);
  const uint64_t size = (slice_offset == 0 && slice_bytes == 0) ? file_size : slice_bytes;
  if (slice_offset > file_size || size > file_size - slice_offset || size < kHeaderRegion) {
    ::close(fd);
    return invalid_argument("%s: %llu bytes is too small for a .2sw file", path.c_str(),
                            static_cast<unsigned long long>(size));
  }
  void* m = mmap(nullptr, file_size, PROT_READ, MAP_SHARED, fd, 0);
  const int map_errno = errno;
  ::close(fd);
  if (m == MAP_FAILED) return io_error("%s: mmap: %s", path.c_str(), std::strerror(map_errno));
  map_ = m;
  map_size_ = file_size;
  path_ = path;
  auto fail = [&](Status s) {
    close();
    return s.with_context(path);
  };
  const uint8_t* base = static_cast<const uint8_t*>(map_) + slice_offset;

  std::memcpy(&header_, base, sizeof(header_));
  FileHeader h = header_;
  if (std::memcmp(h.magic, kMagic, sizeof(kMagic)) != 0) return fail(invalid_argument("not a .2sw file (bad magic)"));
  if (h.format_version != kFormatVersion)
    return fail(unimplemented("format version %u (this build reads %u)", h.format_version, kFormatVersion));
  if (h.header_bytes != sizeof(FileHeader)) return fail(invalid_argument("header size %u", h.header_bytes));
  const uint64_t want = h.header_checksum;
  h.header_checksum = 0;
  if (hash64(&h, sizeof(h)) != want) return fail(invalid_argument("header checksum mismatch (corrupt header)"));
  if (h.layout_version != kLayoutVersion)
    return fail(unimplemented("layout contract version %u (this build uses %u); reconvert the model",
                              h.layout_version, kLayoutVersion));
  if (h.file_bytes != size)
    return fail(invalid_argument("file is %llu bytes, header says %llu (truncated or extended)",
                                 static_cast<unsigned long long>(size), static_cast<unsigned long long>(h.file_bytes)));
  if (h.dense_mode > 2) return fail(invalid_argument("unknown dense mode %u", h.dense_mode));
  if (h.tensor_count == 0 || h.index_bytes != static_cast<uint64_t>(h.tensor_count) * sizeof(TensorRecord))
    return fail(invalid_argument("index of %llu bytes for %u tensors", static_cast<unsigned long long>(h.index_bytes),
                                 h.tensor_count));
  if (h.config_bytes != sizeof(ModelConfig)) return fail(invalid_argument("config section of %llu bytes",
                                                                         static_cast<unsigned long long>(h.config_bytes)));
  // Sections in order, inside [kHeaderRegion, data_offset), data to the end of the file.
  struct Sec {
    uint64_t off, n;
    const char* what;
  } secs[] = {{h.index_offset, h.index_bytes, "index"},
              {h.strings_offset, h.strings_bytes, "strings"},
              {h.config_offset, h.config_bytes, "config"},
              {h.meta_offset, h.meta_bytes, "meta"}};
  uint64_t cursor = kHeaderRegion;
  for (const Sec& s : secs) {
    if (s.off < cursor || s.off > size || s.n > size - s.off)
      return fail(invalid_argument("%s section [%llu, +%llu) is out of order or outside the file", s.what,
                                   static_cast<unsigned long long>(s.off), static_cast<unsigned long long>(s.n)));
    cursor = s.off + s.n;
  }
  if (h.index_offset != kHeaderRegion) return fail(invalid_argument("index does not follow the header"));
  if (h.data_offset % kHeaderRegion != 0 || h.data_offset < cursor || h.data_offset > size ||
      h.data_bytes != size - h.data_offset || h.text_bytes > h.data_bytes)
    return fail(invalid_argument("data section [%llu, +%llu) (text %llu) is inconsistent",
                                 static_cast<unsigned long long>(h.data_offset),
                                 static_cast<unsigned long long>(h.data_bytes),
                                 static_cast<unsigned long long>(h.text_bytes)));
  if (hash64(base + h.index_offset, cursor - h.index_offset) != h.meta_checksum)
    return fail(invalid_argument("index/meta checksum mismatch (corrupt index)"));

  std::memcpy(&config_, base + h.config_offset, sizeof(ModelConfig));
  meta_.assign(reinterpret_cast<const char*>(base + h.meta_offset), h.meta_bytes);
  data_ = base + h.data_offset;

  const char* strings = reinterpret_cast<const char*>(base + h.strings_offset);
  uint64_t prev_end = 0;
  tensors_.reserve(h.tensor_count);
  for (uint32_t i = 0; i < h.tensor_count; ++i) {
    TensorRecord r;
    std::memcpy(&r, base + h.index_offset + static_cast<uint64_t>(i) * sizeof(TensorRecord), sizeof(r));
    if (r.name_offset > h.strings_bytes || r.name_bytes > h.strings_bytes - r.name_offset ||
        !printable_name(strings + r.name_offset, r.name_bytes))
      return fail(invalid_argument("tensor %u: bad name reference", i));
    TensorInfo t;
    t.name.assign(strings + r.name_offset, r.name_bytes);
    if (r.dtype >= kNumDTypes || r.layout >= kNumLayouts || r.group > 1 || r.ndim < 1 || r.ndim > kMaxDims)
      return fail(invalid_argument("tensor '%s': bad dtype/layout/group/ndim", t.name.c_str()));
    t.dtype = static_cast<DType>(r.dtype);
    t.layout = static_cast<Layout>(r.layout);
    t.group = static_cast<Group>(r.group);
    for (int d = 0; d < r.ndim; ++d) t.shape.push_back(r.shape[d]);
    for (int d = r.ndim; d < kMaxDims; ++d)
      if (r.shape[d] != 0) return fail(invalid_argument("tensor '%s': unused dims not zero", t.name.c_str()));
    t.offset = r.offset;
    t.nbytes = r.nbytes;
    t.checksum = r.checksum;
    const uint64_t need = tensor_bytes(t.dtype, t.shape);
    if (need == 0 || need != t.nbytes)
      return fail(invalid_argument("tensor '%s': %s needs %llu bytes, record says %llu", t.name.c_str(),
                                   t.describe().c_str(), static_cast<unsigned long long>(need),
                                   static_cast<unsigned long long>(t.nbytes)));
    if (t.offset % kTensorAlign != 0)
      return fail(invalid_argument("tensor '%s': offset %llu not %zu-byte aligned", t.name.c_str(),
                                   static_cast<unsigned long long>(t.offset), kTensorAlign));
    if (t.offset < prev_end) return fail(invalid_argument("tensor '%s' overlaps the one before (or index unsorted)",
                                                         t.name.c_str()));
    if (t.offset > h.data_bytes || t.nbytes > h.data_bytes - t.offset)
      return fail(out_of_range("tensor '%s' extends past the data section", t.name.c_str()));
    const bool in_text = t.offset + t.nbytes <= h.text_bytes;
    if ((t.group == Group::kText) != in_text)
      return fail(invalid_argument("tensor '%s' is outside its group's data range", t.name.c_str()));
    prev_end = t.offset + t.nbytes;
    if (by_name_.count(t.name)) return fail(invalid_argument("duplicate tensor name '%s'", t.name.c_str()));
    by_name_[t.name] = tensors_.size();
    tensors_.push_back(std::move(t));
  }
  if (options.verify_data) {
    Status s = verify_checksums(options.threads);
    if (!s.is_ok()) return fail(s);
  }
  return Status::ok();
}

const TensorInfo* WeightFile::find(const std::string& name) const {
  auto it = by_name_.find(name);
  return it == by_name_.end() ? nullptr : &tensors_[it->second];
}

Status WeightFile::verify_checksums(int threads) const {
  if (!data_) return invalid_argument("verify_checksums on a closed file");
  ThreadPool pool(threads > 0 ? static_cast<size_t>(threads) : 0);
  std::atomic<size_t> bad{tensors_.size()};
  // Largest first, so the long hashes start early.
  std::vector<size_t> order(tensors_.size());
  for (size_t i = 0; i < order.size(); ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return tensors_[a].nbytes > tensors_[b].nbytes; });
  pool.parallel_for(0, order.size(), [&](size_t j) {
    const TensorInfo& t = tensors_[order[j]];
    if (hash64(data_ + t.offset, t.nbytes) != t.checksum) {
      size_t expected = tensors_.size();
      bad.compare_exchange_strong(expected, order[j]);
    }
  });
  if (bad.load() != tensors_.size())
    return invalid_argument("%s: tensor '%s' fails its checksum (corrupt data)", path_.c_str(),
                            tensors_[bad.load()].name.c_str());
  return Status::ok();
}

}  // namespace weights
}  // namespace ts
