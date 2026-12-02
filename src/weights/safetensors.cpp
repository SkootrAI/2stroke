#include "weights/safetensors.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <string_view>

#include "server/json.h"

namespace ts {
namespace weights {

namespace {

struct DTypeName {
  StDType t;
  const char* name;
  size_t size;
};
constexpr DTypeName kDTypes[] = {
    {StDType::kBool, "BOOL", 1}, {StDType::kU8, "U8", 1},     {StDType::kI8, "I8", 1},
    {StDType::kU16, "U16", 2},   {StDType::kI16, "I16", 2},   {StDType::kF16, "F16", 2},
    {StDType::kBF16, "BF16", 2}, {StDType::kU32, "U32", 4},   {StDType::kI32, "I32", 4},
    {StDType::kF32, "F32", 4},   {StDType::kU64, "U64", 8},   {StDType::kI64, "I64", 8},
    {StDType::kF64, "F64", 8},   {StDType::kF8E4M3, "F8_E4M3", 1}, {StDType::kF8E5M2, "F8_E5M2", 1},
};

std::string shape_text(const std::vector<int64_t>& shape) {
  std::string s = "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i) s += ", ";
    s += std::to_string(shape[i]);
  }
  return s + "]";
}

// a * b without overflow past 2^62 (sizes we accept are far below that).
bool mul_ok(uint64_t a, uint64_t b, uint64_t* out) {
  constexpr uint64_t kLimit = 1ull << 62;
  if (a != 0 && b > kLimit / a) return false;
  *out = a * b;
  return true;
}

}  // namespace

size_t st_dtype_size(StDType t) {
  for (const auto& d : kDTypes)
    if (d.t == t) return d.size;
  return 0;
}

const char* st_dtype_name(StDType t) {
  for (const auto& d : kDTypes)
    if (d.t == t) return d.name;
  return "?";
}

Result<StDType> parse_st_dtype(const std::string& s) {
  for (const auto& d : kDTypes)
    if (s == d.name) return d.t;
  return invalid_argument("unknown safetensors dtype '%s'", s.c_str());
}

std::string StTensor::describe() const { return std::string(st_dtype_name(dtype)) + shape_text(shape); }

SafetensorsFile::~SafetensorsFile() { close(); }

void SafetensorsFile::close() {
  if (map_) munmap(map_, map_size_);
  map_ = nullptr;
  map_size_ = 0;
  header_bytes_ = 0;
  tensors_.clear();
  by_name_.clear();
  metadata_.clear();
  path_.clear();
}

void SafetensorsFile::advise_sequential() const {
  if (map_) madvise(map_, map_size_, MADV_SEQUENTIAL);
}

Status SafetensorsFile::open(const std::string& path, const StOpenOptions& options) {
  close();
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return io_error("%s: open: %s", path.c_str(), std::strerror(errno));
  struct stat st;
  if (fstat(fd, &st) != 0) {
    const int e = errno;
    ::close(fd);
    return io_error("%s: stat: %s", path.c_str(), std::strerror(e));
  }
  const uint64_t size = static_cast<uint64_t>(st.st_size);
  if (size < 8) {
    ::close(fd);
    return invalid_argument("%s: %llu bytes is too small for a safetensors file", path.c_str(),
                            static_cast<unsigned long long>(size));
  }
  void* m = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
  const int map_errno = errno;
  ::close(fd);
  if (m == MAP_FAILED) return io_error("%s: mmap: %s", path.c_str(), std::strerror(map_errno));
  map_ = m;
  map_size_ = size;
  path_ = path;

  auto fail = [&](Status s) {
    close();
    return s.with_context(path);
  };

  const uint8_t* base = static_cast<const uint8_t*>(map_);
  uint64_t n = 0;
  for (int i = 0; i < 8; ++i) n |= static_cast<uint64_t>(base[i]) << (8 * i);
  if (n == 0 || n > size - 8)
    return fail(invalid_argument("header length %llu does not fit in the file (%llu bytes)",
                                 static_cast<unsigned long long>(n), static_cast<unsigned long long>(size)));
  if (n > options.max_header_bytes)
    return fail(resource_exhausted("header length %llu exceeds the limit %zu", static_cast<unsigned long long>(n),
                                   options.max_header_bytes));
  header_bytes_ = n;
  std::string_view text(reinterpret_cast<const char*>(base + 8), n);
  if (text.front() != '{') return fail(invalid_argument("header does not start with '{'"));
  while (!text.empty() && text.back() == ' ') text.remove_suffix(1);  // allowed padding

  json::ParseOptions po;
  po.max_bytes = options.max_header_bytes;
  po.max_values = 16u << 20;
  po.max_depth = 8;
  auto parsed = json::parse(text, po);
  if (!parsed.is_ok()) return fail(parsed.status().with_context("header JSON"));
  const json::Value& root = parsed.value();
  if (!root.is_object()) return fail(invalid_argument("header is not a JSON object"));

  const uint64_t buffer = size - 8 - n;
  for (const json::Member& m : root.as_object()) {
    if (m.key == "__metadata__") {
      if (!m.value.is_object()) return fail(invalid_argument("__metadata__ is not an object"));
      for (const json::Member& kv : m.value.as_object()) {
        if (!kv.value.is_string()) return fail(invalid_argument("__metadata__.%s is not a string", kv.key.c_str()));
        metadata_[kv.key] = kv.value.as_string();
      }
      continue;
    }
    const std::string& name = m.key;
    if (name.empty()) return fail(invalid_argument("empty tensor name"));
    if (!m.value.is_object()) return fail(invalid_argument("tensor '%s': entry is not an object", name.c_str()));
    const json::Value* dt = m.value.find("dtype");
    const json::Value* sh = m.value.find("shape");
    const json::Value* off = m.value.find("data_offsets");
    if (!dt || !dt->is_string() || !sh || !sh->is_array() || !off || !off->is_array() || m.value.size() != 3)
      return fail(invalid_argument("tensor '%s': needs exactly dtype (string), shape and data_offsets (arrays)",
                                   name.c_str()));
    StTensor t;
    t.name = name;
    auto dtype = parse_st_dtype(dt->as_string());
    if (!dtype.is_ok()) return fail(dtype.status().with_context("tensor '" + name + "'"));
    t.dtype = dtype.value();
    uint64_t numel = 1;
    if (sh->size() > 8) return fail(invalid_argument("tensor '%s': %zu dims", name.c_str(), sh->size()));
    for (const json::Value& d : sh->as_array()) {
      int64_t v = 0;
      if (!d.get_int64(&v) || v < 0)
        return fail(invalid_argument("tensor '%s': shape entries must be non-negative integers", name.c_str()));
      if (!mul_ok(numel, static_cast<uint64_t>(v), &numel))
        return fail(invalid_argument("tensor '%s': element count overflows", name.c_str()));
      t.shape.push_back(v);
    }
    uint64_t nbytes = 0;
    if (!mul_ok(numel, st_dtype_size(t.dtype), &nbytes))
      return fail(invalid_argument("tensor '%s': byte size overflows", name.c_str()));
    if (off->size() != 2) return fail(invalid_argument("tensor '%s': data_offsets needs 2 entries", name.c_str()));
    uint64_t b = 0, e = 0;
    if (!off->as_array()[0].get_uint64(&b) || !off->as_array()[1].get_uint64(&e))
      return fail(invalid_argument("tensor '%s': data_offsets must be non-negative integers", name.c_str()));
    if (b > e || e > buffer)
      return fail(out_of_range("tensor '%s': data_offsets [%llu, %llu) outside the %llu-byte buffer", name.c_str(),
                               static_cast<unsigned long long>(b), static_cast<unsigned long long>(e),
                               static_cast<unsigned long long>(buffer)));
    if (e - b != nbytes)
      return fail(invalid_argument("tensor '%s': %s needs %llu bytes but data_offsets span %llu", name.c_str(),
                                   t.describe().c_str(), static_cast<unsigned long long>(nbytes),
                                   static_cast<unsigned long long>(e - b)));
    t.begin = b;
    t.nbytes = nbytes;
    t.data = base + 8 + n + b;
    tensors_.push_back(std::move(t));
  }

  // Overlap / coverage check in offset order.
  std::vector<size_t> order(tensors_.size());
  for (size_t i = 0; i < order.size(); ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return tensors_[a].begin != tensors_[b].begin ? tensors_[a].begin < tensors_[b].begin
                                                  : tensors_[a].nbytes < tensors_[b].nbytes;
  });
  uint64_t cursor = 0;
  for (size_t i : order) {
    const StTensor& t = tensors_[i];
    if (t.nbytes == 0) continue;  // empty tensors occupy no bytes
    if (t.begin < cursor)
      return fail(invalid_argument("tensor '%s' overlaps the tensor before it", t.name.c_str()));
    if (options.require_dense && t.begin != cursor)
      return fail(invalid_argument("hole of %llu bytes before tensor '%s'",
                                   static_cast<unsigned long long>(t.begin - cursor), t.name.c_str()));
    cursor = t.begin + t.nbytes;
  }
  if (options.require_dense && cursor != buffer)
    return fail(invalid_argument("%llu bytes after the last tensor are not described",
                                 static_cast<unsigned long long>(buffer - cursor)));

  std::sort(tensors_.begin(), tensors_.end(), [](const StTensor& a, const StTensor& b) { return a.name < b.name; });
  for (size_t i = 0; i < tensors_.size(); ++i) by_name_[tensors_[i].name] = i;
  return Status::ok();
}

const StTensor* SafetensorsFile::find(const std::string& name) const {
  auto it = by_name_.find(name);
  return it == by_name_.end() ? nullptr : &tensors_[it->second];
}

Result<const StTensor*> SafetensorsFile::get(const std::string& name, StDType dtype,
                                             const std::vector<int64_t>& shape) const {
  const StTensor* t = find(name);
  if (!t) return not_found("%s: no tensor '%s'", path_.c_str(), name.c_str());
  if (t->dtype != dtype || t->shape != shape)
    return invalid_argument("%s: tensor '%s' is %s, expected %s%s", path_.c_str(), name.c_str(), t->describe().c_str(),
                            st_dtype_name(dtype), shape_text(shape).c_str());
  return t;
}

}  // namespace weights
}  // namespace ts
