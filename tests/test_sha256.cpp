// SHA-256 against the FIPS 180-4 / NIST example vectors ("abc", the two-block 448-bit message, one
// million 'a'), the empty message, and split updates.
#include <cstdio>
#include <string>

#include "core/sha256.h"
#include "core/test.h"

using ts::Sha256;

TEST(sha256_standard_vectors) {
  CHECK_EQ(Sha256::hex(Sha256::of("", 0)), std::string("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"));
  CHECK_EQ(Sha256::hex(Sha256::of("abc", 3)), std::string("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
  const std::string two = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
  CHECK_EQ(Sha256::hex(Sha256::of(two.data(), two.size())),
           std::string("248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"));
  Sha256 s;
  const std::string a(1000, 'a');
  for (int i = 0; i < 1000; ++i) s.update(a.data(), a.size());
  CHECK_EQ(Sha256::hex(s.finish()), std::string("cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"));
}

TEST(sha256_split_updates_match_one_shot) {
  std::string m;
  for (int i = 0; i < 300; ++i) m += static_cast<char>(i * 31 + 7);
  const auto whole = Sha256::of(m.data(), m.size());
  for (size_t cut : {0u, 1u, 55u, 56u, 63u, 64u, 65u, 128u, 299u}) {
    Sha256 s;
    s.update(m.data(), cut);
    s.update(m.data() + cut, m.size() - cut);
    CHECK(s.finish() == whole);
  }
}

namespace {
std::string digest(Sha256::Impl impl, const std::string& m, size_t cut) {
  Sha256 s(impl);
  s.update(m.data(), cut);
  s.update(m.data() + cut, m.size() - cut);
  return Sha256::hex(s.finish());
}
}  // namespace

// The standard's vectors on each implementation, and the two against each other on every length and split that matters.
TEST(sha256_implementations_agree) {
  if (!Sha256::has_cpu_support()) std::printf("  this CPU has no SHA-256 instructions: kCpu is plain code here\n");
  for (Sha256::Impl impl : {Sha256::Impl::kAuto, Sha256::Impl::kPlain, Sha256::Impl::kCpu}) {
    CHECK_EQ(digest(impl, "", 0), std::string("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"));
    CHECK_EQ(digest(impl, "abc", 1), std::string("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
    CHECK_EQ(digest(impl, "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq", 40),
             std::string("248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"));
    CHECK_EQ(digest(impl, "abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu", 3),
             std::string("cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1"));
    CHECK_EQ(digest(impl, std::string(1000000, 'a'), 999), std::string("cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"));
  }
  std::string m;
  uint32_t x = 12345;
  for (int i = 0; i < 700; ++i) {
    x = x * 1664525u + 1013904223u;
    m += static_cast<char>(x >> 24);
  }
  for (size_t n = 0; n <= m.size(); ++n) {
    const std::string part = m.substr(m.size() - n);  // every alignment of the data
    const std::string want = digest(Sha256::Impl::kPlain, part, 0);
    for (size_t cut : {size_t{0}, n / 3, n / 2, n > 64 ? size_t{64} : n, n}) CHECK_EQ(digest(Sha256::Impl::kCpu, part, cut), want);
  }
}
