#include "ref/io.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstring>

namespace ts {
namespace ref {

namespace {

// Minimal parser for the safetensors header: one JSON object whose values are objects with
// "dtype" (string), "shape" (int array), "data_offsets" (int array), plus an optional
// "__metadata__" object of strings. Anything else is rejected.
class HeaderParser {
 public:
  HeaderParser(const char* p, size_t n) : p_(p), end_(p + n) {}

  bool parse(std::map<std::string, TensorView>& out, std::map<std::string, std::pair<int64_t, int64_t>>& offs) {
    ws();
    if (!eat('{')) return false;
    ws();
    if (peek() == '}') return true;
    for (;;) {
      std::string key;
      if (!str(key)) return false;
      ws();
      if (!eat(':')) return false;
      ws();
      if (key == "__metadata__") {
        if (!skip_string_object()) return false;
      } else {
        TensorView tv;
        std::pair<int64_t, int64_t> off{-1, -1};
        if (!tensor(tv, off)) return false;
        out[key] = tv;
        offs[key] = off;
      }
      ws();
      if (eat(',')) {
        ws();
        continue;
      }
      if (eat('}')) return true;
      return false;
    }
  }

 private:
  char peek() const { return p_ < end_ ? *p_ : '\0'; }
  bool eat(char c) {
    if (peek() != c) return false;
    ++p_;
    return true;
  }
  void ws() {
    while (p_ < end_ && (*p_ == ' ' || *p_ == '\n' || *p_ == '\r' || *p_ == '\t')) ++p_;
  }
  bool str(std::string& s) {
    if (!eat('"')) return false;
    while (p_ < end_ && *p_ != '"') {
      if (*p_ == '\\') {
        ++p_;
        if (p_ >= end_) return false;
      }
      s.push_back(*p_++);
    }
    return eat('"');
  }
  bool integer(int64_t& v) {
    bool neg = eat('-');
    if (p_ >= end_ || *p_ < '0' || *p_ > '9') return false;
    v = 0;
    while (p_ < end_ && *p_ >= '0' && *p_ <= '9') v = v * 10 + (*p_++ - '0');
    if (neg) v = -v;
    return true;
  }
  bool int_array(std::vector<int64_t>& a) {
    if (!eat('[')) return false;
    ws();
    if (eat(']')) return true;
    for (;;) {
      ws();
      int64_t v;
      if (!integer(v)) return false;
      a.push_back(v);
      ws();
      if (eat(',')) continue;
      return eat(']');
    }
  }
  bool skip_string_object() {
    if (!eat('{')) return false;
    ws();
    if (eat('}')) return true;
    for (;;) {
      std::string k, v;
      ws();
      if (!str(k)) return false;
      ws();
      if (!eat(':')) return false;
      ws();
      if (!str(v)) return false;
      ws();
      if (eat(',')) continue;
      return eat('}');
    }
  }
  bool tensor(TensorView& tv, std::pair<int64_t, int64_t>& off) {
    if (!eat('{')) return false;
    for (;;) {
      ws();
      std::string k;
      if (!str(k)) return false;
      ws();
      if (!eat(':')) return false;
      ws();
      if (k == "dtype") {
        if (!str(tv.dtype)) return false;
      } else if (k == "shape") {
        if (!int_array(tv.shape)) return false;
      } else if (k == "data_offsets") {
        std::vector<int64_t> a;
        if (!int_array(a) || a.size() != 2) return false;
        off = {a[0], a[1]};
      } else {
        return false;
      }
      ws();
      if (eat(',')) continue;
      return eat('}');
    }
  }

  const char* p_;
  const char* end_;
};

size_t dtype_size(const std::string& d) {
  if (d == "F64" || d == "I64" || d == "U64") return 8;
  if (d == "F32" || d == "I32" || d == "U32") return 4;
  if (d == "BF16" || d == "F16" || d == "I16" || d == "U16") return 2;
  if (d == "U8" || d == "I8" || d == "F8_E4M3" || d == "F8_E5M2" || d == "BOOL") return 1;
  return 0;
}

}  // namespace

SafetensorsFile::~SafetensorsFile() {
  if (map_) munmap(map_, map_size_);
}

Status SafetensorsFile::open(const std::string& path) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) return io_error("cannot open %s", path.c_str());
  struct stat st;
  if (fstat(fd, &st) != 0) {
    ::close(fd);
    return io_error("cannot stat %s", path.c_str());
  }
  map_size_ = static_cast<size_t>(st.st_size);
  map_ = mmap(nullptr, map_size_, PROT_READ, MAP_SHARED, fd, 0);
  ::close(fd);
  if (map_ == MAP_FAILED) {
    map_ = nullptr;
    return io_error("cannot mmap %s", path.c_str());
  }
  const uint8_t* base = static_cast<const uint8_t*>(map_);
  if (map_size_ < 8) return invalid_argument("%s: too small", path.c_str());
  uint64_t hlen = 0;
  std::memcpy(&hlen, base, 8);
  if (hlen > map_size_ - 8) return invalid_argument("%s: bad header length", path.c_str());
  std::map<std::string, std::pair<int64_t, int64_t>> offs;
  HeaderParser hp(reinterpret_cast<const char*>(base + 8), hlen);
  if (!hp.parse(tensors_, offs)) return invalid_argument("%s: cannot parse header", path.c_str());
  const uint8_t* data = base + 8 + hlen;
  const size_t data_size = map_size_ - 8 - hlen;
  for (auto& kv : tensors_) {
    auto o = offs[kv.first];
    TensorView& tv = kv.second;
    const size_t es = dtype_size(tv.dtype);
    if (es == 0) return invalid_argument("%s: unknown dtype %s", kv.first.c_str(), tv.dtype.c_str());
    if (o.first < 0 || o.second < o.first || static_cast<size_t>(o.second) > data_size)
      return invalid_argument("%s: bad offsets", kv.first.c_str());
    tv.data = data + o.first;
    tv.nbytes = static_cast<size_t>(o.second - o.first);
    if (static_cast<size_t>(tv.numel()) * es != tv.nbytes)
      return invalid_argument("%s: size does not match shape", kv.first.c_str());
  }
  return Status::ok();
}

const TensorView* SafetensorsFile::find(const std::string& name) const {
  auto it = tensors_.find(name);
  return it == tensors_.end() ? nullptr : &it->second;
}

// ---- npy ----------------------------------------------------------------------------------------

namespace {

struct NpyHeader {
  std::string descr;
  bool fortran = false;
  std::vector<int64_t> shape;
  long data_offset = 0;
};

Status read_npy_header(FILE* f, const std::string& path, NpyHeader& h) {
  unsigned char magic[8];
  if (fread(magic, 1, 8, f) != 8 || std::memcmp(magic, "\x93NUMPY", 6) != 0)
    return invalid_argument("%s: not an npy file", path.c_str());
  uint32_t hlen = 0;
  if (magic[6] == 1) {
    unsigned char b[2];
    if (fread(b, 1, 2, f) != 2) return io_error("%s: short read", path.c_str());
    hlen = b[0] | (b[1] << 8);
  } else {
    unsigned char b[4];
    if (fread(b, 1, 4, f) != 4) return io_error("%s: short read", path.c_str());
    hlen = b[0] | (b[1] << 8) | (b[2] << 16) | (static_cast<uint32_t>(b[3]) << 24);
  }
  std::string hdr(hlen, '\0');
  if (fread(&hdr[0], 1, hlen, f) != hlen) return io_error("%s: short header", path.c_str());
  h.data_offset = ftell(f);
  auto field = [&](const char* key) -> std::string {
    size_t k = hdr.find(key);
    if (k == std::string::npos) return "";
    k = hdr.find(':', k);
    return hdr.substr(k + 1);
  };
  std::string d = field("'descr'");
  size_t q1 = d.find('\''), q2 = d.find('\'', q1 + 1);
  h.descr = d.substr(q1 + 1, q2 - q1 - 1);
  h.fortran = field("'fortran_order'").find("True") < 6;
  std::string s = field("'shape'");
  size_t a = s.find('('), b = s.find(')');
  std::string inner = s.substr(a + 1, b - a - 1);
  size_t pos = 0;
  while (pos < inner.size()) {
    while (pos < inner.size() && (inner[pos] == ' ' || inner[pos] == ',')) ++pos;
    if (pos >= inner.size()) break;
    int64_t v = 0;
    while (pos < inner.size() && inner[pos] >= '0' && inner[pos] <= '9') v = v * 10 + (inner[pos++] - '0');
    h.shape.push_back(v);
  }
  if (h.fortran) return unimplemented("%s: fortran order", path.c_str());
  return Status::ok();
}

float half_to_float(uint16_t h) {
  const int s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
  float r;
  if (e == 0) r = std::ldexp(static_cast<float>(m), -24);
  else if (e == 31) r = m ? NAN : INFINITY;
  else r = std::ldexp(1.0f + m / 1024.0f, e - 15);
  return s ? -r : r;
}

}  // namespace

Result<NpyArray> npy_load_rows(const std::string& path, int64_t row0, int64_t nrows) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) return io_error("cannot open %s", path.c_str());
  NpyHeader h;
  Status st = read_npy_header(f, path, h);
  if (!st) {
    fclose(f);
    return st;
  }
  NpyArray out;
  out.shape = h.shape;
  int64_t row_elems = 1;
  for (size_t i = 1; i < h.shape.size(); ++i) row_elems *= h.shape[i];
  int64_t rows = h.shape.empty() ? 1 : h.shape[0];
  if (nrows < 0) {
    row0 = 0;
    nrows = rows;
  }
  if (row0 < 0 || row0 + nrows > rows) {
    fclose(f);
    return out_of_range("%s: rows %lld+%lld out of %lld", path.c_str(), (long long)row0, (long long)nrows,
                        (long long)rows);
  }
  if (!h.shape.empty()) out.shape[0] = nrows;
  const int64_t n = nrows * row_elems;
  size_t es = 0;
  const std::string& d = h.descr;
  if (d == "<f4" || d == "<i4") es = 4;
  else if (d == "<f8" || d == "<i8") es = 8;
  else if (d == "<f2") es = 2;
  else {
    fclose(f);
    return unimplemented("%s: dtype %s", path.c_str(), d.c_str());
  }
  fseek(f, h.data_offset + static_cast<long>(row0 * row_elems * static_cast<int64_t>(es)), SEEK_SET);
  std::vector<uint8_t> raw(static_cast<size_t>(n) * es);
  if (fread(raw.data(), 1, raw.size(), f) != raw.size()) {
    fclose(f);
    return io_error("%s: short data", path.c_str());
  }
  fclose(f);
  if (d == "<f4") {
    out.f.resize(n);
    std::memcpy(out.f.data(), raw.data(), raw.size());
  } else if (d == "<f8") {
    out.f.resize(n);
    for (int64_t k = 0; k < n; ++k) {
      double v;
      std::memcpy(&v, &raw[k * 8], 8);
      out.f[k] = static_cast<float>(v);
    }
  } else if (d == "<f2") {
    out.f.resize(n);
    for (int64_t k = 0; k < n; ++k) {
      uint16_t v;
      std::memcpy(&v, &raw[k * 2], 2);
      out.f[k] = half_to_float(v);
    }
  } else if (d == "<i8") {
    out.i.resize(n);
    std::memcpy(out.i.data(), raw.data(), raw.size());
  } else {
    out.i.resize(n);
    for (int64_t k = 0; k < n; ++k) {
      int32_t v;
      std::memcpy(&v, &raw[k * 4], 4);
      out.i[k] = v;
    }
  }
  return out;
}

Result<NpyArray> npy_load(const std::string& path) { return npy_load_rows(path, 0, -1); }

Status npy_save_f32(const std::string& path, const std::vector<int64_t>& shape, const float* data) {
  std::string hdr = "{'descr': '<f4', 'fortran_order': False, 'shape': (";
  int64_t n = 1;
  for (size_t i = 0; i < shape.size(); ++i) {
    hdr += std::to_string(shape[i]);
    if (shape.size() == 1 || i + 1 < shape.size()) hdr += ",";
    if (i + 1 < shape.size()) hdr += " ";
    n *= shape[i];
  }
  hdr += "), }";
  while ((10 + hdr.size() + 1) % 64 != 0) hdr += ' ';
  hdr += '\n';
  FILE* f = fopen(path.c_str(), "wb");
  if (!f) return io_error("cannot write %s", path.c_str());
  unsigned char pre[10] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0, 0, 0};
  pre[8] = static_cast<unsigned char>(hdr.size() & 0xff);
  pre[9] = static_cast<unsigned char>(hdr.size() >> 8);
  bool ok = fwrite(pre, 1, 10, f) == 10 && fwrite(hdr.data(), 1, hdr.size(), f) == hdr.size() &&
            fwrite(data, 4, static_cast<size_t>(n), f) == static_cast<size_t>(n);
  ok = (fclose(f) == 0) && ok;
  return ok ? Status::ok() : io_error("short write %s", path.c_str());
}

}  // namespace ref
}  // namespace ts
