// The .2sw version 2 file and packing: the same model from the file as from the folder, refusals of damaged and hostile
// files, and what a stopped pack leaves behind. All files are in temporary directories; the real folder is only read.
#include <fcntl.h>
#include <sys/wait.h>

#include <algorithm>
#include <functional>
#include <set>

#include "core/test.h"
#include "core/version.h"
#include "weights/file.h"
#include "weights/pack.h"
#include "weights/sw2.h"
#include "weights/sw2_test_model.h"
#include "weights/sw2_test_util.h"

using namespace ts;
using namespace ts::weights;
using namespace ts::weights::sw2_test;

namespace {

constexpr StatusCode kBad = StatusCode::kInvalidArgument;
constexpr StatusCode kNoSupport = StatusCode::kUnimplemented;

// The error has this code and mentions `part`; it is printable.
#define CHECK_REFUSED(status, code, part) check_refused(__FILE__, __LINE__, status, code, part)
void check_refused(const char* file, int line, const Status& s, StatusCode code, const std::string& part) {
  if (s.is_ok()) return test::report_failure(file, line, "accepted, but must be refused: " + part);
  if (s.code() != code || s.message().find(part) == std::string::npos)
    test::report_failure(file, line, "wanted '" + part + "', got " + s.to_string());
  for (char c : s.message())
    if (c < 0x20 || c > 0x7e) return test::report_failure(file, line, "raw byte in: " + s.message());
}

struct Packed {
  TempDir src, dst;
  HfFolder folder;
  HfModel model;
  std::string path;
  PackResult result;
  explicit Packed(const SmallModel& m = SmallModel(), bool sharded = false, const PackOptions& o = PackOptions()) {
    m.write(src.path, sharded);
    Status s = folder.open(src.path);
    REQUIRE_OK(s);
    auto r = detect_hf_model(folder, untested());
    REQUIRE_OK(r.status());
    model = std::move(*r);
    path = dst.path + "/m.2sw";
    auto p = pack_model(folder, model, path, o);
    REQUIRE_OK(p.status());
    result = *p;
  }
};

struct Image final : PlanSink {
  std::string bytes;
  Status begin(const TensorPlan& p) override {
    bytes.assign(static_cast<size_t>(p.total_bytes), '\0');
    return Status::ok();
  }
  Status write(const PlanItem&, uint64_t at, const uint8_t* p, size_t n) override {
    bytes.replace(static_cast<size_t>(at), n, reinterpret_cast<const char*>(p), n);
    return Status::ok();
  }
  Status finish() override { return Status::ok(); }
};

Status open_bytes(const std::string& bytes, const HfLimits& limits = HfLimits()) {
  // A heap block of exactly this size, so that a sanitizer sees a read past it.
  std::vector<uint8_t> copy(bytes.begin(), bytes.end());
  copy.shrink_to_fit();
  Sw2File f;
  return f.open_memory(copy.data(), copy.size(), limits);
}

Sw2Header header_of(const std::string& f) {
  Sw2Header h;
  std::memcpy(&h, f.data(), sizeof h);
  return h;
}
// Changes section `kind`'s table entry.
void edit_section(std::string* f, Sw2Kind kind, const std::function<void(Sw2Section&)>& change) {
  const Sw2Header h = header_of(*f);
  for (uint32_t i = 0; i < h.section_count; ++i) {
    Sw2Section s;
    const size_t at = kHeaderRegion + i * sizeof s;
    std::memcpy(&s, f->data() + at, sizeof s);
    if (s.kind != static_cast<uint32_t>(kind)) continue;
    change(s);
    std::memcpy(&(*f)[at], &s, sizeof s);
    return;
  }
  REQUIRE(false);
}
Sw2Section section_of(const std::string& f, Sw2Kind kind) {
  Sw2Section out{};
  std::string copy = f;
  edit_section(&copy, kind, [&](Sw2Section& s) { out = s; });
  return out;
}
void edit_tensor(std::string* f, size_t i, const std::function<void(Sw2Tensor&)>& change) {
  Sw2Tensor t;
  const size_t at = section_of(*f, Sw2Kind::kIndex).offset + i * sizeof t;
  std::memcpy(&t, f->data() + at, sizeof t);
  change(t);
  std::memcpy(&(*f)[at], &t, sizeof t);
}

}  // namespace

// ---- the same model --------------------------------------------------------------------------------------------

TEST(sw2_same_model_as_the_folder) {
  for (int variant = 0; variant < 4; ++variant) {
    const bool nvfp4 = variant == 1, tied = variant == 2, sharded = variant == 3;
    PackOptions o;
    o.name = "small";
    o.repo = "org/small";
    o.revision = "abc123";
    if (variant == 1) o.piece_bytes = 256;
    Packed p(SmallModel(nvfp4, tied), sharded, o);
    CHECK(names_in(p.dst.path) == std::vector<std::string>{"m.2sw"});
    CHECK_EQ(p.result.tensors, p.folder.tensors().all().size());
    CHECK(p.result.license);

    auto source = open_model_source(p.path);
    REQUIRE_OK(source.status());
    auto* file = dynamic_cast<Sw2File*>(source->get());
    REQUIRE(file != nullptr);
    REQUIRE_OK(file->verify());
    auto m = detect_hf_model(**source, untested());
    REQUIRE_OK(m.status());
    REQUIRE_OK(same_model(p.model, *m));
    REQUIRE_OK(check_sw2_family(*file, m->family));
    CHECK_EQ((*source)->tensor_bytes(), p.folder.tensor_bytes());
    // Texts, byte for byte.
    CHECK((*source)->config_text() == p.folder.config_text());
    CHECK((*source)->quant_text() == p.folder.quant_text());
    CHECK((*source)->generation_text() == p.folder.generation_text());
    for (const char* n : {"tokenizer.json", "tokenizer_config.json", "merges.txt", "chat_template.jinja"}) {
      auto a = p.folder.text(n), b = (*source)->text(n);
      REQUIRE_OK(a.status());
      REQUIRE_OK(b.status());
      CHECK(*a == *b && *a == read_file(p.src.path + "/" + n));
    }
    for (const char* n : {"vocab.json", "added_tokens.json", "config.json", "../m.2sw", ""}) {
      CHECK(p.folder.text(n).status().code() == StatusCode::kNotFound);
      CHECK((*source)->text(n).status().code() == StatusCode::kNotFound);
    }
    CHECK(file->section(Sw2Kind::kLicense) == "The license text.\n");
    // The device would get the same bytes from both, and they are the start of the data section.
    Image a, b;
    REQUIRE_OK(run_plan(p.model.plan, &a));
    REQUIRE_OK(run_plan(m->plan, &b));
    CHECK(a.bytes == b.bytes);
    CHECK(file->section(Sw2Kind::kData).substr(0, a.bytes.size()) == a.bytes);
    // The record.
    const Sw2Manifest& r = file->manifest();
    CHECK_EQ(r.family, "qwen3");
    CHECK_EQ(r.name, "small");
    CHECK_EQ(r.repo, "org/small");
    CHECK_EQ(r.revision, "abc123");
    CHECK_EQ(r.packer, std::string("2stroke v") + kVersion);
    CHECK_EQ(r.files.size(), sharded ? 2u : 1u);
    for (const Sw2SourceFile& f : r.files) {
      const std::string bytes = read_file(p.src.path + "/" + f.name);
      CHECK_EQ(f.bytes, bytes.size());
      CHECK_EQ(f.sha256, Sha256::hex(Sha256::of(bytes.data(), bytes.size())));
    }
  }
}

TEST(sw2_packing_twice_gives_the_same_file) {
  Packed a, b;
  // The two source folders have the same content, so the only difference could be the packer's.
  CHECK(read_file(a.path) == read_file(b.path));
}

TEST(sw2_tensor_order_in_the_source_does_not_matter) {
  SmallModel m;
  SmallModel r = m;
  std::reverse(r.tensors.begin(), r.tensors.end());
  Packed a(m), b(r);
  const std::string x = read_file(a.path), y = read_file(b.path);
  Sw2File f, g;
  REQUIRE_OK(f.open(a.path));
  REQUIRE_OK(g.open(b.path));
  CHECK(f.section(Sw2Kind::kData) == g.section(Sw2Kind::kData));
  CHECK(f.section(Sw2Kind::kIndex) == g.section(Sw2Kind::kIndex));
}

TEST(sw2_manifest_round_trip_and_refusals) {
  Sw2Manifest m;
  m.packer = "p";
  m.family = "qwen3";
  m.files.push_back({"a.safetensors", 12, std::string(64, 'a')});
  const std::string text = sw2_manifest_json(m);
  auto r = sw2_parse_manifest(text);
  REQUIRE_OK(r.status());
  CHECK_EQ(sw2_manifest_json(*r), text);
  auto with = [&](const std::string& from, const std::string& to) {
    std::string t = text;
    const size_t at = t.find(from);
    REQUIRE(at != std::string::npos);
    t.replace(at, from.size(), to);
    return sw2_parse_manifest(t).status();
  };
  CHECK_REFUSED(with("\"packer\":\"p\"", "\"packer\":\"p\",\"extra\":1"), kBad, "unknown key 'extra'");
  CHECK_REFUSED(with("\"packer\":\"p\",", ""), kBad, "no 'packer'");
  CHECK_REFUSED(with("\"packer\":\"p\"", "\"packer\":\"p\",\"packer\":\"p\""), kBad, "");
  CHECK_REFUSED(with("\"packer\":\"p\"", "\"packer\":3"), kBad, "supported: a string");
  CHECK_REFUSED(with("\"packer\":\"p\"", "\"packer\":\"\\u001b[31m\""), kBad, "printable");
  CHECK_REFUSED(with("\"packer\":\"p\"", "\"packer\":\"" + std::string(65, 'p') + "\""), StatusCode::kResourceExhausted, "limit");
  CHECK_REFUSED(with("a.safetensors", "../a"), kBad, "plain file name");
  CHECK_REFUSED(with("\"bytes\":12", "\"bytes\":-1"), kBad, "'bytes'");
  CHECK_REFUSED(with("\"bytes\":12", "\"bytes\":12,\"x\":0"), kBad, "unknown key 'x'");
  CHECK_REFUSED(with(std::string(64, 'a'), std::string(64, 'G')), kBad, "hex");
  CHECK_REFUSED(with("\"files\":[", "\"files\":[3,"), kBad, "supported: an object");
  CHECK_REFUSED(sw2_parse_manifest("[]").status(), kBad, "not a JSON object");
  CHECK_REFUSED(sw2_parse_manifest("{").status(), kBad, "");
}

// ---- damaged and hostile files -----------------------------------------------------------------------------------

TEST(sw2_every_truncation_is_refused) {
  Packed p;
  const std::string good = read_file(p.path);
  REQUIRE_OK(open_bytes(good));
  for (size_t n = 0; n < good.size(); n += n < 8192 ? 61 : 997) CHECK(!open_bytes(good.substr(0, n)).is_ok());
  CHECK(!open_bytes(good.substr(0, good.size() - 1)).is_ok());
  CHECK_REFUSED(open_bytes(good + std::string(1, '\0')), kBad, "extended");
  // Also when the header says so.
  for (size_t n : {good.size() - 1, good.size() - 256, size_t{4096 + 64}}) {
    std::string t = good.substr(0, n);
    const uint64_t size = t.size();
    std::memcpy(&t[offsetof(Sw2Header, file_bytes)], &size, 8);
    reseal(&t);
    CHECK(!open_bytes(t).is_ok());
  }
}

TEST(sw2_every_changed_byte_is_found) {
  Packed p(SmallModel(true));
  const std::string good = read_file(p.path);
  size_t opened = 0;
  for (size_t i = 0; i < good.size(); i += i < 8192 ? 1 : 13) {
    std::string b = good;
    b[i] = static_cast<char>(b[i] ^ (1 << (i % 8)));
    std::vector<uint8_t> copy(b.begin(), b.end());
    Sw2File f;
    Status s = f.open_memory(copy.data(), copy.size());
    if (!s.is_ok()) continue;
    ++opened;  // only the tensor data, which verify() covers, padding included
    if (f.verify(2).is_ok()) test::report_failure(__FILE__, __LINE__, "byte " + std::to_string(i) + " is not covered");
  }
  CHECK_GT(opened, 0u);
}

TEST(sw2_refuses_unknown_versions_and_fields) {
  Packed p;
  const std::string good = read_file(p.path);
  auto changed = [&](const std::function<void(std::string&)>& f) {
    std::string b = good;
    f(b);
    reseal(&b);
    return open_bytes(b);
  };
  auto set32 = [](std::string& b, size_t at, uint32_t v) { std::memcpy(&b[at], &v, 4); };
  REQUIRE_OK(changed([](std::string&) {}));
  CHECK_REFUSED(changed([&](std::string& b) { b[0] = 'X'; }), kBad, "bad magic");
  for (uint32_t v : {0u, 1u, 3u, 0xffffffffu})
    CHECK_REFUSED(changed([&](std::string& b) { set32(b, offsetof(Sw2Header, version), v); }), kNoSupport, "format version");
  CHECK_REFUSED(changed([&](std::string& b) { set32(b, offsetof(Sw2Header, header_bytes), 512); }), kBad, "header size");
  CHECK_REFUSED(changed([&](std::string& b) { set32(b, offsetof(Sw2Header, layout), 3); }), kNoSupport, "layout");
  CHECK_REFUSED(changed([&](std::string& b) { b[4095] = 1; }), kBad, "unknown header fields");
  CHECK_REFUSED(changed([&](std::string& b) { b[sizeof(Sw2Header)] = 1; }), kBad, "unknown header fields");
  for (uint32_t v : {0u, 16u, 0xffffffffu})
    CHECK_REFUSED(changed([&](std::string& b) { set32(b, offsetof(Sw2Header, section_count), v); }), kBad, "sections");
  auto section = [&](Sw2Kind k, const std::function<void(Sw2Section&)>& f) {
    return changed([&](std::string& b) { edit_section(&b, k, f); });
  };
  CHECK_REFUSED(section(Sw2Kind::kData, [](Sw2Section& s) { s.kind = 16; }), kNoSupport, "unknown section 16");
  CHECK_REFUSED(section(Sw2Kind::kIndex, [](Sw2Section& s) { s.kind = 0; }), kNoSupport, "unknown section 0");
  CHECK_REFUSED(section(Sw2Kind::kNames, [](Sw2Section& s) { s.kind = 1; }), kBad, "there twice");
  CHECK_REFUSED(section(Sw2Kind::kTokenizer, [](Sw2Section& s) { s.kind = static_cast<uint32_t>(Sw2Kind::kMerges); }), kBad, "out of order");
  CHECK_REFUSED(section(Sw2Kind::kTokenizer, [](Sw2Section& s) { s.flags = 1; }), kNoSupport, "unknown flags");
  CHECK_REFUSED(section(Sw2Kind::kTokenizer, [](Sw2Section& s) { s.reserved = 1; }), kNoSupport, "unknown flags");
  CHECK_REFUSED(section(Sw2Kind::kConfig, [](Sw2Section& s) { s.kind = static_cast<uint32_t>(Sw2Kind::kQuant); }), kBad, "section 3 is missing");
  CHECK_REFUSED(section(Sw2Kind::kTokenizer, [](Sw2Section& s) { s.offset += 64; }), kBad, "not where the layout");
  CHECK_REFUSED(section(Sw2Kind::kTokenizer, [](Sw2Section& s) { s.offset = ~0ull; }), kBad, "not where the layout");
  for (uint64_t n : {uint64_t{0}, ~uint64_t{0}, ~uint64_t{0} - 4096, uint64_t{1} << 63})
    CHECK(!section(Sw2Kind::kTokenizer, [&](Sw2Section& s) { s.bytes = n; }).is_ok());
  CHECK_REFUSED(section(Sw2Kind::kData, [](Sw2Section& s) { s.sha256[5] = 1; }), kNoSupport, "unknown checksum");
  CHECK_REFUSED(section(Sw2Kind::kData, [](Sw2Section& s) { s.bytes -= 2; }), kBad, "after the last section");
  // Padding between sections.
  const Sw2Section names = section_of(good, Sw2Kind::kNames);
  if ((names.offset + names.bytes) % 64 != 0)
    CHECK_REFUSED(changed([&](std::string& b) { b[names.offset + names.bytes] = 1; }), kBad, "padding");
  HfLimits small;
  small.max_tokenizer_bytes = 4;
  CHECK_REFUSED(open_bytes(good, small), StatusCode::kResourceExhausted, "limit");
  small = HfLimits();
  small.max_tensors = 3;
  CHECK_REFUSED(open_bytes(good, small), StatusCode::kResourceExhausted, "limit");
}

TEST(sw2_refuses_bad_tensors) {
  Packed p;
  const std::string good = read_file(p.path);
  auto tensor = [&](size_t i, const std::function<void(Sw2Tensor&)>& f) {
    std::string b = good;
    edit_tensor(&b, i, f);
    reseal(&b);
    return open_bytes(b);
  };
  CHECK_REFUSED(tensor(0, [](Sw2Tensor& t) { t.dtype = 0; }), kNoSupport, "unknown dtype 0");
  CHECK_REFUSED(tensor(0, [](Sw2Tensor& t) { t.dtype = 16; }), kNoSupport, "unknown dtype 16");
  CHECK_REFUSED(tensor(0, [](Sw2Tensor& t) { t.ndim = 9; }), kBad, "dims");
  CHECK_REFUSED(tensor(0, [](Sw2Tensor& t) { t.reserved = 1; }), kNoSupport, "unknown fields");
  CHECK_REFUSED(tensor(0, [](Sw2Tensor& t) { t.reserved2 = 1; }), kNoSupport, "unknown fields");
  CHECK_REFUSED(tensor(0, [](Sw2Tensor& t) { t.shape[7] = 1; }), kBad, "unused dim");
  for (int64_t d : {int64_t{0}, int64_t{-1}, INT64_MIN}) CHECK_REFUSED(tensor(0, [&](Sw2Tensor& t) { t.shape[0] = d; }), kBad, "not positive");
  CHECK_REFUSED(tensor(0, [](Sw2Tensor& t) { t.shape[0] = INT64_MAX; }), kBad, "overflows");
  CHECK_REFUSED(tensor(0, [](Sw2Tensor& t) { t.nbytes -= 2; }), kBad, "needs");
  CHECK_REFUSED(tensor(0, [](Sw2Tensor& t) { t.shape[0] = t.nbytes = 1ull << 40, t.shape[1] = 1, t.nbytes *= 2; }), StatusCode::kOutOfRange, "outside the data");
  CHECK_REFUSED(tensor(1, [](Sw2Tensor& t) { t.offset += 256; }), kBad, "its place is");
  CHECK_REFUSED(tensor(1, [](Sw2Tensor& t) { t.offset = 0; }), kBad, "its place is");
  CHECK_REFUSED(tensor(1, [](Sw2Tensor& t) { t.offset = ~0ull; }), kBad, "its place is");
  CHECK_REFUSED(tensor(0, [](Sw2Tensor& t) { t.name_bytes = 0xffffffffu; }), kBad, "its name is too long");
  CHECK(!tensor(0, [](Sw2Tensor& t) { t.name_bytes = 0; }).is_ok());
  auto name = [&](const std::function<void(char*)>& f) {
    std::string b = good;
    f(&b[section_of(b, Sw2Kind::kNames).offset]);
    reseal(&b);
    return open_bytes(b);
  };
  CHECK_REFUSED(name([](char* n) { n[0] = '\n'; }), kBad, "printable ASCII");
  CHECK_REFUSED(name([](char* n) { n[0] = '\xff'; }), kBad, "printable ASCII");
  // Detection refuses what a folder would be refused for: a renamed tensor, another family in the record.
  std::string b = good;
  b[section_of(b, Sw2Kind::kNames).offset] = 'x';
  reseal(&b);
  Sw2File f;
  REQUIRE_OK(f.open_memory(reinterpret_cast<const uint8_t*>(b.data()), b.size()));
  CHECK(!detect_hf_model(f, untested()).is_ok());
  CHECK_REFUSED(check_sw2_family(f, "other"), kBad, "manifest says family 'qwen3'");
}

TEST(sw2_open_refuses_what_is_not_a_file) {
  TempDir d;
  Sw2File f;
  CHECK(!f.open(d.path + "/none.2sw").is_ok());
  CHECK_REFUSED(f.open(d.path), kBad, "not a regular file");
  const std::string fifo = d.path + "/fifo.2sw";
  REQUIRE(::mkfifo(fifo.c_str(), 0600) == 0);
  CHECK_REFUSED(f.open(fifo), kBad, "not a regular file");
  CHECK_REFUSED(sw2_file_version(fifo).status(), kBad, "not a regular file");
  write_file(d.path + "/short.2sw", "2STROKEW");
  CHECK_REFUSED(f.open(d.path + "/short.2sw"), kBad, "too small");
  CHECK_REFUSED(sw2_file_version(d.path + "/short.2sw").status(), kBad, "not a .2sw file");
  CHECK_REFUSED(open_model_source(d.path + "/short.2sw").status(), kBad, "not a .2sw file");
  CHECK(!open_model_source(d.path + "/none").is_ok());
}

// ---- version 1 ---------------------------------------------------------------------------------------------------

TEST(sw2_version_1_files) {
  TempDir d;
  const std::string v1 = d.path + "/v1.2sw";
  TensorInfo t;
  t.name = "a";
  t.dtype = DType::kF32;
  t.shape = {4};
  const float values[4] = {1, 2, 3, 4};
  FileWriter w;
  REQUIRE_OK(w.begin(v1, FileOptions(), {t}));
  REQUIRE_OK(w.write(0, values, sizeof values));
  REQUIRE_OK(w.finish());
  // Still opened by the version 1 reader, and by nothing else.
  WeightFile f;
  ReadOptions ro;
  ro.verify_data = true;
  REQUIRE_OK(f.open(v1, ro));
  CHECK(std::memcmp(f.data(*f.find("a")), values, sizeof values) == 0);
  auto version = sw2_file_version(v1);
  REQUIRE_OK(version.status());
  CHECK_EQ(*version, 1u);
  Sw2File g;
  CHECK_REFUSED(g.open(v1), kNoSupport, "format version 1");
  CHECK_REFUSED(open_model_source(v1).status(), kNoSupport, "version 1");
  // A version 2 file given to the version 1 reader (an old program) fails cleanly.
  Packed p;
  CHECK_REFUSED(f.open(p.path), kNoSupport, "format version 2");
}

// ---- writing -----------------------------------------------------------------------------------------------------

TEST(sw2_pack_refuses) {
  Packed p;
  auto pack = [&](const std::string& out) { return pack_model(p.folder, p.model, out, PackOptions()).status(); };
  const std::string before = read_file(p.path);
  CHECK_REFUSED(pack(p.path), kBad, "is not replaced");
  CHECK(read_file(p.path) == before);
  CHECK_REFUSED(pack(p.src.path + "/m.2sw"), kBad, "inside the model folder");
  REQUIRE(::mkdir((p.src.path + "/sub").c_str(), 0700) == 0);
  CHECK_REFUSED(pack(p.src.path + "/sub/m.2sw"), kBad, "inside the model folder");
  CHECK_REFUSED(pack(p.dst.path + "/m.bin"), kBad, "NAME.2sw");
  CHECK_REFUSED(pack(p.dst.path + "/.2sw"), kBad, "NAME.2sw");
  CHECK_REFUSED(pack(p.dst.path + "/none/m.2sw"), StatusCode::kIoError, "");
  REQUIRE(::symlink("/nowhere", (p.dst.path + "/link.2sw").c_str()) == 0);
  CHECK_REFUSED(pack(p.dst.path + "/link.2sw"), kBad, "is not replaced");
  CHECK_EQ(names_in(p.dst.path).size(), 2u);
  // A bad value: refused while the plan runs, and nothing is left.
  SmallModel bad;
  bad.tensors[0].data[1] = '\x7f';
  bad.tensors[0].data[0] = '\x80';
  TempDir src, dst;
  bad.write(src.path);
  HfFolder folder;
  REQUIRE_OK(folder.open(src.path));
  auto m = detect_hf_model(folder, untested());
  REQUIRE_OK(m.status());
  CHECK_REFUSED(pack_model(folder, *m, dst.path + "/x.2sw", PackOptions()).status(), kBad, "not finite");
  CHECK(names_in(dst.path).empty());
}

// A process that is killed at any step leaves no file under the name, or a whole one.
TEST(sw2_pack_stopped_at_every_step) {
  TempDir src;
  SmallModel().write(src.path);
  const char* steps[] = {"start", "created", "plan", "data", "sections", "synced", "checked", "named"};
  for (const char* at : steps) {
    for (bool kill : {true, false}) {
      TempDir dst;
      const std::string out = dst.path + "/m.2sw";
      const pid_t pid = ::fork();
      REQUIRE(pid >= 0);
      if (pid == 0) {
        HfFolder folder;
        if (!folder.open(src.path).is_ok()) ::_exit(3);
        auto m = detect_hf_model(folder, untested());
        if (!m.is_ok()) ::_exit(4);
        PackOptions o;
        o.threads = 1;
        o.at_step = [&](const char* step) -> Status {
          if (std::string(step) != at) return Status::ok();
          if (kill) ::_exit(0);  // no destructor runs
          return io_error("injected");
        };
        ::_exit(pack_model(folder, *m, out, o).is_ok() ? 5 : 6);
      }
      int status = 0;
      REQUIRE(::waitpid(pid, &status, 0) == pid);
      CHECK(WIFEXITED(status));
      CHECK_EQ(WEXITSTATUS(status), kill ? 0 : 6);
      const bool named = std::string(at) == "named";
      CHECK_EQ(exists(out), named);
      if (named) {
        Sw2File f;
        REQUIRE_OK(f.open(out));
        REQUIRE_OK(f.verify());
      }
      // An error cleans up; a kill may leave the temporary file, and never a file that opens under the name.
      for (const std::string& n : names_in(dst.path)) {
        if (n == "m.2sw") continue;
        CHECK(kill);
        CHECK(n.find(".m.2sw.") == 0);
      }
      // The next pack works.
      if (!named) {
        HfFolder folder;
        REQUIRE_OK(folder.open(src.path));
        auto m = detect_hf_model(folder, untested());
        REQUIRE_OK(m.status());
        REQUIRE_OK(pack_model(folder, *m, out, PackOptions()));
      }
    }
  }
}

// The read-back is a real comparison: a file that is complete and self-consistent but not the source is not named.
TEST(sw2_pack_read_back_finds_a_difference) {
  TempDir src, dst;
  SmallModel().write(src.path);
  HfFolder folder;
  REQUIRE_OK(folder.open(src.path));
  auto m = detect_hf_model(folder, untested());
  REQUIRE_OK(m.status());
  auto with = [&](const std::function<void(std::string&)>& change) {
    PackOptions o;
    o.at_step = [&](const char* step) -> Status {
      if (std::string(step) != "synced") return Status::ok();
      const std::string tmp = dst.path + "/" + names_in(dst.path).at(0);
      std::string b = read_file(tmp);
      change(b);
      reseal(&b);
      write_file(tmp, b);
      return Status::ok();
    };
    const Status s = pack_model(folder, *m, dst.path + "/m.2sw", o).status();
    CHECK(names_in(dst.path).empty());
    return s;
  };
  CHECK_REFUSED(with([](std::string& b) { b[section_of(b, Sw2Kind::kData).offset] ^= 1; }), StatusCode::kInternal, "differ from the source");
  CHECK_REFUSED(with([](std::string& b) { b[section_of(b, Sw2Kind::kTokenizer).offset] = '['; }), StatusCode::kInternal, "differs from the source");
  CHECK_REFUSED(with([](std::string& b) { b[section_of(b, Sw2Kind::kConfig).offset + 1] = ' '; }), StatusCode::kInternal, "differs");
}

TEST(sw2_two_packs_at_once) {
  TempDir src, dst;
  SmallModel().write(src.path);
  const std::string out = dst.path + "/m.2sw";
  std::vector<pid_t> pids;
  for (int i = 0; i < 6; ++i) {
    const pid_t pid = ::fork();
    REQUIRE(pid >= 0);
    if (pid == 0) {
      HfFolder folder;
      if (!folder.open(src.path).is_ok()) ::_exit(3);
      auto m = detect_hf_model(folder, untested());
      if (!m.is_ok()) ::_exit(4);
      PackOptions o;
      o.threads = 1;
      ::_exit(pack_model(folder, *m, out, o).is_ok() ? 0 : 1);
    }
    pids.push_back(pid);
  }
  int won = 0;
  for (pid_t pid : pids) {
    int status = 0;
    REQUIRE(::waitpid(pid, &status, 0) == pid);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) <= 1);
    won += WEXITSTATUS(status) == 0;
  }
  CHECK_EQ(won, 1);
  CHECK(names_in(dst.path) == std::vector<std::string>{"m.2sw"});
  Sw2File f;
  REQUIRE_OK(f.open(out));
  REQUIRE_OK(f.verify());
}

// ---- removing originals ------------------------------------------------------------------------------------------

TEST(sw2_remove_weights_only_what_was_packed) {
  for (bool sharded : {false, true}) {
    Packed p(SmallModel(), sharded);
    const size_t before = names_in(p.src.path).size();
    REQUIRE_OK(remove_weights(p.folder, p.path));
    CHECK_EQ(names_in(p.src.path).size(), before - (sharded ? 3u : 1u));
    CHECK(exists(p.src.path + "/config.json") && exists(p.src.path + "/tokenizer.json") && exists(p.src.path + "/LICENSE"));
  }
  const char* file = "/model.safetensors";
  {  // changed since
    Packed p;
    write_file(p.src.path + "/other", read_file(p.src.path + file));
    REQUIRE(::rename((p.src.path + "/other").c_str(), (p.src.path + file).c_str()) == 0);
    CHECK_REFUSED(remove_weights(p.folder, p.path), kBad, "changed since");
    CHECK(exists(p.src.path + file));
  }
  {  // a second name
    Packed p;
    REQUIRE(::link((p.src.path + file).c_str(), (p.dst.path + "/second").c_str()) == 0);
    CHECK_REFUSED(remove_weights(p.folder, p.path), kBad, "hard links");
    CHECK(exists(p.src.path + file));
  }
  {  // a link
    Packed p;
    REQUIRE(::rename((p.src.path + file).c_str(), (p.src.path + "/w").c_str()) == 0);
    REQUIRE(::symlink("w", (p.src.path + file).c_str()) == 0);
    CHECK_REFUSED(remove_weights(p.folder, p.path), kBad, "a link");
    CHECK(exists(p.src.path + file) && exists(p.src.path + "/w"));
  }
  {  // the packed file is damaged, gone, or another model
    Packed p;
    SmallModel other;
    other.tensors[3].data[0] ^= 1;
    Packed q(other);
    CHECK_REFUSED(remove_weights(p.folder, q.path), kBad, "is not this model");
    CHECK(!remove_weights(p.folder, p.dst.path + "/none.2sw").is_ok());
    std::string b = read_file(p.path);
    b.back() ^= 1;
    ::chmod(p.path.c_str(), 0600);
    write_file(p.path, b);
    CHECK_REFUSED(remove_weights(p.folder, p.path), kBad, "checksum");
    CHECK(exists(p.src.path + file));
  }
  {  // a shared download cache: links to blobs, and also real files in a snapshot
    for (bool links : {true, false}) {
      TempDir root, dst;
      const std::string repo = root.path + "/models--a--b", snap = repo + "/snapshots/0123abc", blobs = repo + "/blobs";
      for (const std::string& d : {repo, repo + "/snapshots", snap, blobs}) REQUIRE(::mkdir(d.c_str(), 0700) == 0);
      SmallModel().write(snap);
      const std::string blob = blobs + "/" + std::string(64, 'a');
      if (links) {
        REQUIRE(::rename((snap + file).c_str(), blob.c_str()) == 0);
        REQUIRE(::symlink(("../../blobs/" + std::string(64, 'a')).c_str(), (snap + file).c_str()) == 0);
      }
      HfFolder folder;
      REQUIRE_OK(folder.open(snap));
      auto m = detect_hf_model(folder, untested());
      REQUIRE_OK(m.status());
      auto r = pack_model(folder, *m, dst.path + "/m.2sw", PackOptions());
      REQUIRE_OK(r.status());
      CHECK_EQ(r->revision, "0123abc");
      CHECK_REFUSED(remove_weights(folder, r->path), kBad, "shared download cache");
      CHECK(exists(snap + file));
    }
  }
}

// ---- the real model ----------------------------------------------------------------------------------------------

TEST(sw2_real_qwen3_06b) {
  const char* dir = std::getenv("TWOSTROKE_QWEN06_DIR");
  if (!dir || !*dir) SKIP("TWOSTROKE_QWEN06_DIR is not set");
  TempDir dst;
  HfFolder folder;
  REQUIRE_OK(folder.open(dir));
  auto m = detect_hf_model(folder, untested());
  REQUIRE_OK(m.status());
  PackOptions o;
  o.name = "qwen3-0.6b";
  auto r = pack_model(folder, *m, dst.path + "/q.2sw", o);
  REQUIRE_OK(r.status());
  CHECK_EQ(r->tensors, 311u);
  auto source = open_model_source(r->path);
  REQUIRE_OK(source.status());
  auto again = detect_hf_model(**source, untested());
  REQUIRE_OK(again.status());
  REQUIRE_OK(same_model(*m, *again));
  CHECK_EQ((*source)->tensor_bytes(), folder.tensor_bytes());
  // Compared here once more, tensor by tensor and text by text, apart from pack's own comparison.
  for (const StTensor& t : folder.tensors().all()) {
    const StTensor* u = (*source)->tensors().find(t.name);
    REQUIRE(u != nullptr && u->nbytes == t.nbytes && u->dtype == t.dtype && u->shape == t.shape);
    CHECK(std::memcmp(t.data, u->data, static_cast<size_t>(t.nbytes)) == 0);
  }
  for (const char* n : {"tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"}) {
    auto a = folder.text(n), b = (*source)->text(n);
    REQUIRE_OK(a.status());
    REQUIRE_OK(b.status());
    CHECK(*a == *b);
  }
  struct Hash final : PlanSink {
    Sha256 h;
    Status begin(const TensorPlan&) override { return Status::ok(); }
    Status write(const PlanItem&, uint64_t, const uint8_t* p, size_t n) override {
      h.update(p, n);
      return Status::ok();
    }
    Status finish() override { return Status::ok(); }
  } a, b;
  REQUIRE_OK(run_plan(m->plan, &a));
  REQUIRE_OK(run_plan(again->plan, &b));
  CHECK(a.h.finish() == b.h.finish());
}
