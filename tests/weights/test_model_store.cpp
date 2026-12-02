// `2stroke pack` and `2stroke models`: what is written, asked and removed. Everything is in temporary directories.
#include <sys/stat.h>
#include <unistd.h>

#include "core/test.h"
#include "weights/file.h"
#include "weights/model_store.h"
#include "weights/sw2.h"
#include "weights/sw2_test_model.h"
#include "weights/sw2_test_util.h"

using namespace ts;
using namespace ts::weights;
using namespace ts::weights::sw2_test;

namespace {

class FakeTerminal final : public Terminal {
 public:
  bool tty = false;
  std::vector<bool> answers;  // used in order; none left = no
  std::vector<std::string> asked;
  std::string out, err;
  void print(const std::string& s) override { out += s + "\n"; }
  void error(const std::string& s) override { err += s + "\n"; }
  bool interactive() const override { return tty; }
  bool yes(const std::string& q) override {
    asked.push_back(q);
    if (!tty || asked.size() > answers.size()) return false;
    return answers[asked.size() - 1];
  }
};

bool has(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

struct Run {
  FakeTerminal t;
  int rc = 0;
  explicit Run(const std::vector<std::string>& args, bool tty = false, std::vector<bool> answers = {}) {
    t.tty = tty;
    t.answers = std::move(answers);
    rc = run_model_command(args, t);
  }
};

struct Src {
  TempDir dir;
  TempDir store;
  Src() { SmallModel().write(dir.path); }
  std::string models() const { return store.path + "/a/b"; }
  std::vector<std::string> pack(std::vector<std::string> more = {}) const {
    std::vector<std::string> a = {"pack", dir.path, "--models-dir", models(), "--name", "small", "--allow-untested-model"};
    a.insert(a.end(), more.begin(), more.end());
    return a;
  }
  std::string original() const { return dir.path + "/model.safetensors"; }
};

}  // namespace

TEST(store_usage) {
  for (const std::vector<std::string>& a : std::vector<std::vector<std::string>>{
           {}, {"x"}, {"models"}, {"models", "x"}, {"pack"}, {"pack", "a", "b"}, {"pack", "a", "--typo"}, {"pack", "a", "--yes=1"},
           {"pack", "a", "--name"}, {"pack", "a", "--name=x", "--name=y"}, {"pack", "a", "--keep-original", "--remove-original"},
           {"pack", "a", "--out=x.2sw", "--models-dir=y"}, {"models", "list", "x"}, {"models", "verify"}, {"models", "remove"},
           {"models", "remove", "a", "b"}, {"models", "list", "--yes"}, {"models", "delete-original", "x"}}) {
    Run r(a);
    CHECK_EQ(r.rc, 2);
    CHECK(has(r.t.err, "usage:"));
  }
}

TEST(store_pack_asks_before_writing) {
  Src s;
  {  // no terminal, no flag
    Run r(s.pack());
    CHECK_EQ(r.rc, 1);
    CHECK(has(r.t.err, "--yes"));
    CHECK(r.t.asked.empty());
  }
  {  // answered no
    Run r(s.pack(), true, {false});
    CHECK_EQ(r.rc, 1);
    CHECK_EQ(r.t.asked.size(), 1u);
    CHECK(has(r.t.asked[0], "Write "));
  }
  CHECK(!exists(s.models()));
  {  // an untested model needs its own flag
    Run r({"pack", s.dir.path, "--models-dir", s.models(), "--yes"});
    CHECK_EQ(r.rc, 1);
    CHECK(has(r.t.err, "not tested") || has(r.t.err, "untested"));
  }
  Run r(s.pack({"--yes", "--source=org/x", "--revision", "r1"}));
  CHECK_EQ(r.rc, 0);
  CHECK(r.t.asked.empty());
  CHECK(exists(s.models() + "/small.2sw") && exists(s.original()));
  CHECK(has(r.t.out, "equal to the source"));
  Run again(s.pack({"--yes"}));
  CHECK_EQ(again.rc, 1);
  CHECK(has(again.t.err, "is not replaced"));
}

// The original is removed only for a yes typed at a terminal or the flag, after a checked pack.
TEST(store_pack_and_the_original) {
  struct Case {
    std::vector<std::string> more;
    bool tty;
    std::vector<bool> answers;
    size_t asked;
    bool removed;
  };
  const Case cases[] = {
      {{"--yes"}, false, {}, 0, false},                          // a service: kept, not asked
      {{"--yes"}, true, {false}, 1, false},                      // no
      {{"--yes"}, true, {}, 1, false},                           // no answer
      {{"--yes"}, true, {true}, 1, true},                        // yes; asked once
      {{}, true, {true, false}, 2, false},                       // the yes to writing is not a yes to removing
      {{}, true, {true, true}, 2, true},
      {{"--yes", "--keep-original"}, true, {true}, 0, false},
      {{"--yes", "--remove-original"}, false, {}, 0, true},
      {{"--remove-original"}, false, {}, 0, false},              // nothing was written, so nothing is removed
  };
  for (const Case& c : cases) {
    Src s;
    Run r(s.pack(c.more), c.tty, c.answers);
    CHECK_EQ(r.t.asked.size(), c.asked);
    CHECK_EQ(exists(s.original()), !c.removed);
    CHECK(exists(s.dir.path + "/config.json") && exists(s.dir.path + "/tokenizer.json"));
    if (c.removed) CHECK_EQ(Run({"models", "verify", "small", "--models-dir", s.models()}).rc, 0);
  }
  // A failed pack removes nothing, whatever the flags say.
  Src s;
  REQUIRE(::mkdir((s.store.path + "/a").c_str(), 0700) == 0);
  REQUIRE(::mkdir(s.models().c_str(), 0700) == 0);
  write_file(s.models() + "/small.2sw", "in the way");
  Run r(s.pack({"--yes", "--remove-original"}));
  CHECK_EQ(r.rc, 1);
  CHECK(exists(s.original()));
  CHECK_EQ(read_file(s.models() + "/small.2sw"), "in the way");
  // A shared download cache: not asked, and the flag is refused.
  TempDir root;
  const std::string snap = root.path + "/models--a--b/snapshots/01";
  for (const char* d : {"/models--a--b", "/models--a--b/snapshots", "/models--a--b/snapshots/01", "/models--a--b/blobs"})
    REQUIRE(::mkdir((root.path + d).c_str(), 0700) == 0);
  SmallModel().write(snap);
  for (bool flag : {false, true}) {
    TempDir out;
    std::vector<std::string> a = {"pack", snap, "--out", out.path + "/m.2sw", "--yes", "--allow-untested-model"};
    if (flag) a.push_back("--remove-original");
    Run q(a, true, {true, true});
    CHECK_EQ(q.rc, flag ? 1 : 0);
    CHECK(q.t.asked.empty());
    CHECK(exists(snap + "/model.safetensors"));
    CHECK(exists(out.path + "/m.2sw"));
  }
}

TEST(store_list_verify_remove) {
  Src s;
  const std::vector<std::string> md = {"--models-dir", s.models()};
  auto cmd = [&](std::vector<std::string> a) {
    a.insert(a.begin(), "models");
    a.insert(a.end(), md.begin(), md.end());
    return a;
  };
  CHECK(has(Run(cmd({"list"})).t.out, "no models in"));
  REQUIRE(Run(s.pack({"--yes", "--source=org/x", "--revision=r1"})).rc == 0);
  const std::string good = s.models() + "/small.2sw";
  // Other things in the directory.
  write_file(s.models() + "/.small.2sw.abcdef.tmp", "x");
  write_file(s.models() + "/junk.2sw", "junk");
  write_file(s.models() + "/notes.txt", "x");
  REQUIRE(::symlink(good.c_str(), (s.models() + "/link.2sw").c_str()) == 0);
  std::string bad = read_file(good);
  bad[4096 + 60] ^= 1;
  write_file(s.models() + "/bad.2sw", bad);
  {
    TensorInfo t;
    t.name = "a";
    t.dtype = DType::kF32;
    t.shape = {1};
    const float v = 1;
    FileWriter w;
    REQUIRE_OK(w.begin(s.models() + "/old.2sw", FileOptions(), {t}));
    REQUIRE_OK(w.write(0, &v, 4));
    REQUIRE_OK(w.finish());
  }
  Run l(cmd({"list"}));
  CHECK_EQ(l.rc, 0);
  CHECK(has(l.t.out, "qwen3 (small)  from org/x @ r1"));
  CHECK(has(l.t.out, "unfinished") && has(l.t.out, "not a regular file") && has(l.t.out, "version 1 weights"));
  CHECK(has(l.t.out, "junk.2sw") && has(l.t.out, "bad.2sw") && has(l.t.out, "corrupt table"));
  CHECK(!has(l.t.out, "notes.txt"));

  CHECK_EQ(Run(cmd({"verify", "small"})).rc, 0);
  CHECK_EQ(Run(cmd({"verify", "small.2sw"})).rc, 0);
  CHECK_EQ(Run({"models", "verify", good}).rc, 0);
  CHECK_EQ(Run(cmd({"verify", "old"})).rc, 0);
  for (const char* n : {"bad", "junk", "none"}) CHECK_EQ(Run(cmd({"verify", n})).rc, 1);
  std::string flipped = read_file(good);
  flipped[flipped.size() - 3] ^= 4;
  write_file(s.models() + "/flip.2sw", flipped);
  Run f(cmd({"verify", "flip"}));
  CHECK_EQ(f.rc, 1);
  CHECK(has(f.t.err, "fails its checksum"));

  // Removal: a name in the directory only, with a yes.
  CHECK_EQ(Run(cmd({"remove", "small"})).rc, 1);
  CHECK_EQ(Run(cmd({"remove", "small"}), true, {false}).rc, 1);
  CHECK_EQ(Run(cmd({"remove", "small"}), true, {}).rc, 1);
  for (const char* n : {"../small", "/etc/passwd", "..", ".", ".small.2sw.abcdef.tmp", "", "a/b", "none", "link"})
    CHECK_EQ(Run(cmd({"remove", n, "--yes"})).rc, 1);
  CHECK(exists(good) && exists(s.models() + "/link.2sw") && exists(s.models() + "/.small.2sw.abcdef.tmp"));
  REQUIRE(::mkdir((s.models() + "/d.2sw").c_str(), 0700) == 0);
  CHECK_EQ(Run(cmd({"remove", "d", "--yes"})).rc, 1);
  Run r(cmd({"remove", "small"}), true, {true});
  CHECK_EQ(r.rc, 0);
  CHECK_EQ(r.t.asked.size(), 1u);
  CHECK(!exists(good));
  CHECK_EQ(Run(cmd({"remove", "bad", "--yes"})).rc, 0);
  CHECK(!exists(s.models() + "/bad.2sw"));
  CHECK(exists(s.original()));  // remove is about the packed file
}

TEST(store_license_and_names) {
  Src s;
  ::unlink((s.dir.path + "/LICENSE").c_str());
  TempDir other;
  Run r(s.pack({"--yes"}));
  CHECK_EQ(r.rc, 0);
  CHECK(has(r.t.out, "no LICENSE file") && has(r.t.out, "revision is unknown"));
  write_file(other.path + "/l", "L\n");
  Run q({"pack", s.dir.path, "--out", other.path + "/x.2sw", "--yes", "--allow-untested-model", "--license-file", other.path + "/l"});
  CHECK_EQ(q.rc, 0);
  Sw2File f;
  REQUIRE_OK(f.open(other.path + "/x.2sw"));
  CHECK(f.section(Sw2Kind::kLicense) == "L\n");
  for (const char* n : {"../x", "a b", ".hidden", "a/b"}) {
    Run b({"pack", s.dir.path, "--models-dir", other.path + "/m", "--name", n, "--yes", "--allow-untested-model"});
    CHECK_EQ(b.rc, 1);
  }
  CHECK(!exists(other.path + "/m"));
  CHECK_EQ(Run({"pack", s.dir.path, "--out", other.path + "/y.2sw", "--yes", "--allow-untested-model", "--license-file", other.path}).rc, 1);
}
