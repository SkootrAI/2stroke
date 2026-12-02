// Writes the BF16 values of NVFP4 matrices, for a CPU reference that knows BF16 only. Stands alone: no code of the engine. Driven by
// nvfp4_reference.py, which reads the headers and writes one line a tensor to standard input:
//   C FILE OFFSET BYTES                                             copy
//   D CODES OFFSET SCALES OFFSET ROWS COLUMNS FACTOR_BITS           expand: BF16( FP32((code x scale) x factor) ), nearest, ties to even
// usage: nvfp4_dequantize OUT (appends)
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

std::vector<uint8_t> read(const std::string& path, uint64_t at, size_t n) {
  std::vector<uint8_t> b(n);
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f || fseeko(f, static_cast<off_t>(at), SEEK_SET) != 0 || std::fread(b.data(), 1, n, f) != n) {
    std::fprintf(stderr, "cannot read %zu bytes at %llu of %s\n", n, static_cast<unsigned long long>(at), path.c_str());
    std::exit(1);
  }
  std::fclose(f);
  return b;
}

float scale(uint8_t b) {
  const int e = (b >> 3) & 15, m = b & 7;
  if ((b & 0x80) || (b & 0x7f) == 0x7f) {
    std::fprintf(stderr, "scale byte 0x%02x\n", b);
    std::exit(1);
  }
  return e == 0 ? std::ldexp(static_cast<float>(m), -9) : std::ldexp(static_cast<float>(8 + m), e - 10);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  FILE* out = std::fopen(argv[1], "ab");
  if (!out) return 1;
  const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  char op;
  while (std::cin >> op) {
    if (op == 'C') {
      std::string f;
      uint64_t at, n;
      std::cin >> f >> at >> n;
      const std::vector<uint8_t> b = read(f, at, n);
      if (std::fwrite(b.data(), 1, b.size(), out) != b.size()) return 1;
      continue;
    }
    std::string f, g;
    uint64_t at, st;
    size_t rows, cols;
    uint32_t bits;
    std::cin >> f >> at >> g >> st >> rows >> cols >> bits;
    if (!std::cin) return 1;
    float factor;
    std::memcpy(&factor, &bits, 4);
    const std::vector<uint8_t> w = read(f, at, rows * cols / 2), s = read(g, st, rows * cols / 16);
    std::vector<uint16_t> v(cols);
    for (size_t r = 0; r < rows; ++r) {
      for (size_t i = 0; i < cols; ++i) {
        const size_t k = r * cols + i;
        const uint8_t q = (w[k / 2] >> (4 * (k & 1))) & 15;
        const float x = ((q & 8) ? -mag[q & 7] : mag[q & 7]) * scale(s[k / 16]) * factor;
        uint32_t u;
        std::memcpy(&u, &x, 4);
        uint32_t h = u >> 16;
        const uint32_t low = u & 0xffffu;
        if (low > 0x8000u || (low == 0x8000u && (h & 1u))) ++h;
        v[i] = static_cast<uint16_t>(h);
      }
      if (std::fwrite(v.data(), 2, cols, out) != cols) return 1;
    }
  }
  return std::fclose(out) == 0 ? 0 : 1;
}
