// The .2sw version 2 file, continued: the download record and the mode of packed files.
#include <sys/stat.h>
#include <unistd.h>

#include <cstdlib>
#include <string>
#include <vector>

#include "core/test.h"
#include "weights/model_store.h"
#include "weights/pack.h"
#include "weights/sw2.h"
#include "weights/sw2_test_model.h"
#include "weights/sw2_test_util.h"

using namespace ts;
using namespace ts::weights;
using namespace ts::weights::sw2_test;

namespace {

bool has(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

struct Quiet : Terminal {
  std::string out, err;
  bool interactive() const override { return false; }
  void print(const std::string& line) override { out += line + "\n"; }
  void error(const std::string& line) override { err += line + "\n"; }
  bool yes(const std::string&) override { return false; }
};

}  // namespace

// ---- the download record -------------------------------------------------------------------------------------------

TEST(store_pack_reads_the_download_record) {
  TempDir src, out;
  SmallModel().write(src.path);
  const std::string weights = read_file(src.path + "/model.safetensors");
  const std::string good = Sha256::hex(Sha256::of(weights.data(), weights.size()));
  auto record = [&](const std::string& text) { write_file(src.path + "/DOWNLOAD_MANIFEST.json", text); };
  auto full = [&](const std::string& hash) {
    return R"({"repo":"Org/Model","revision":"c1899de","extra":1,"files":{"README.md":{"size":3},"model.safetensors":{"size":1,"sha256":")" + hash + R"("}}})";
  };
  int n = 0;
  auto pack = [&](std::vector<std::string> more, Sw2Manifest* m) {
    Quiet t;
    const std::string path = out.path + "/" + std::to_string(++n) + ".2sw";
    std::vector<std::string> a = {"pack", src.path, "--out", path, "--yes", "--allow-untested-model"};
    a.insert(a.end(), more.begin(), more.end());
    const int rc = run_model_command(a, t);
    if (rc == 0) {
      Sw2File f;
      REQUIRE_OK(f.open(path));
      *m = f.manifest();
    } else {
      CHECK(!exists(path));
      m->name = t.err;
    }
    return rc;
  };
  Sw2Manifest m;
  CHECK_EQ(pack({}, &m), 0);
  CHECK_EQ(m.repo + "@" + m.revision, "@");
  record(full(good));
  CHECK_EQ(pack({}, &m), 0);
  CHECK_EQ(m.repo + "@" + m.revision, "Org/Model@c1899de");
  CHECK_EQ(pack({"--source=a/b", "--revision=r"}, &m), 0);  // a flag wins
  CHECK_EQ(m.repo + "@" + m.revision, "a/b@r");
  record(full(std::string(64, 'a')));
  CHECK_EQ(pack({}, &m), 1);
  CHECK(has(m.name, "another SHA-256"));
  for (const char* bad : {"", "{", "[]", R"({"repo":"a"})", R"({"repo":1,"revision":"b"})", R"({"repo":"a","revision":"b","files":[]})",
                          R"({"repo":"a","revision":"b","files":{"x":{"sha256":"zz"}}})", R"({"repo":"a\u001b","revision":"b"})"}) {
    record(bad);
    CHECK_EQ(pack({}, &m), 1);
    CHECK(has(m.name, "error:"));
    for (char c : m.name) CHECK((c >= 0x20 && c < 0x7f) || c == '\n');
  }
  ::unlink((src.path + "/DOWNLOAD_MANIFEST.json").c_str());
  REQUIRE(::symlink("/etc/hosts", (src.path + "/DOWNLOAD_MANIFEST.json").c_str()) == 0);
  CHECK_EQ(pack({}, &m), 1);
  CHECK(has(m.name, "symlink out of the model folder"));
}

// ---- the umask -----------------------------------------------------------------------------------------------------

TEST(sw2_packed_files_have_the_umask_mode) {
  TempDir src;
  SmallModel().write(src.path);
  HfFolder folder;
  REQUIRE_OK(folder.open(src.path));
  auto model = detect_hf_model(folder, untested());
  REQUIRE_OK(model);
  for (mode_t mask : {0022, 0077, 0027, 0002}) {
    TempDir out;
    const mode_t old = ::umask(mask);
    auto r = pack_model(folder, *model, out.path + "/m.2sw", PackOptions());
    ::umask(old);
    REQUIRE_OK(r);
    struct stat st;
    REQUIRE(::stat(r->path.c_str(), &st) == 0);
    CHECK_EQ(static_cast<unsigned>(st.st_mode & 0777), 0666u & ~static_cast<unsigned>(mask));
  }
}

TEST(store_real_qwen3_06b_download_record) {
  const char* dir = std::getenv("TWOSTROKE_QWEN06_DIR");
  if (!dir || !*dir) SKIP("TWOSTROKE_QWEN06_DIR is not set");
  TempDir out;
  Quiet t;
  CHECK_EQ(run_model_command({"pack", dir, "--out", out.path + "/q.2sw", "--yes", "--allow-untested-model"}, t), 0);
  Sw2File f;
  REQUIRE_OK(f.open(out.path + "/q.2sw"));
  CHECK_EQ(f.manifest().repo, "Qwen/Qwen3-0.6B");
  CHECK_EQ(f.manifest().revision, "c1899de289a04d12100db370d81485cdf75e47ca");
  CHECK_EQ(f.manifest().files.at(0).sha256, "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b");
}
