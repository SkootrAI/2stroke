// family::open_model gives the same model from a folder and from the .2sw file packed from it.
#include "core/test.h"
#include "family/family.h"
#include "family/qwen3_dense.h"
#include "weights/pack.h"
#include "weights/sw2.h"
#include "weights/sw2_test_model.h"
#include "weights/sw2_test_util.h"

using namespace ts;
using namespace ts::weights::sw2_test;

namespace {

void compare(const std::string& dir, const std::string& file, const family::CreateOptions& o) {
  auto a = family::open_model(dir, o), b = family::open_model(file, o);
  REQUIRE_OK(a);
  REQUIRE_OK(b);
  REQUIRE_OK(weights::same_model((*a)->model, (*b)->model));
  auto x = family::qwen3_dense((*a)->model, o), y = family::qwen3_dense((*b)->model, o);
  REQUIRE_OK(x);
  REQUIRE_OK(y);
  CHECK_EQ(x->spec.name, y->spec.name);
  CHECK_EQ(x->spec.width, y->spec.width);
  CHECK_EQ(x->spec.ffn, y->spec.ffn);
  CHECK_EQ(x->spec.sample_rows, y->spec.sample_rows);
  CHECK_EQ(x->spec.max_context, y->spec.max_context);
  CHECK_EQ(x->spec.tied_head, y->spec.tied_head);
  CHECK_EQ(x->spec.rms_eps, y->spec.rms_eps);
  CHECK(x->serve.stop_ids == y->serve.stop_ids);
  CHECK_EQ(x->serve.thinking.temperature, y->serve.thinking.temperature);
  CHECK_EQ(x->manifest.image_bytes, y->manifest.image_bytes);
  REQUIRE(x->manifest.layers.size() == y->manifest.layers.size());
  for (size_t l = 0; l < x->manifest.layers.size(); ++l)
    CHECK(x->manifest.layers[l].q->format.describe() == y->manifest.layers[l].q->format.describe());
  auto s = (*a)->folder.text("tokenizer.json"), t = (*b)->folder.text("tokenizer.json");
  REQUIRE_OK(s);
  REQUIRE_OK(t);
  CHECK(*s == *t);
}

void pack(const std::string& dir, const std::string& out) {
  weights::HfFolder folder;
  REQUIRE_OK(folder.open(dir));
  auto m = weights::detect_hf_model(folder, untested());
  REQUIRE_OK(m);
  REQUIRE_OK(weights::pack_model(folder, *m, out, weights::PackOptions()));
}

}  // namespace

TEST(family_sw2_same_as_the_folder) {
  family::CreateOptions o;
  o.allow_untested = true;
  o.tokenizer_ids = 38;
  {
    TempDir src, dst;
    SmallModel().write(src.path);
    pack(src.path, dst.path + "/m.2sw");
    compare(src.path, dst.path + "/m.2sw", o);
    family::CreateOptions strict = o;
    strict.allow_untested = false;
    CHECK(!family::open_model(dst.path + "/m.2sw", strict).is_ok());  // the file does not make a model tested
    // A record that names another family.
    std::string b = read_file(dst.path + "/m.2sw");
    const size_t at = b.find("\"family\":\"qwen3\"");
    REQUIRE(at != std::string::npos);
    b[at + 10] = 'x';
    reseal(&b);
    write_file(dst.path + "/x.2sw", b);
    const Status s = family::open_model(dst.path + "/x.2sw", o).status();
    CHECK(s.message().find("manifest says family") != std::string::npos);
  }
}

TEST(family_sw2_real_qwen3_06b) {
  const char* dir = std::getenv("TWOSTROKE_QWEN06_DIR");
  if (!dir || !*dir) SKIP("TWOSTROKE_QWEN06_DIR is not set");
  TempDir dst;
  pack(dir, dst.path + "/q.2sw");
  family::CreateOptions o;  // tested, the packed file too: no flag
  compare(dir, dst.path + "/q.2sw", o);
  auto m = family::open_model(dst.path + "/q.2sw", o);
  REQUIRE_OK(m.status());
  CHECK((*m)->model.tested);
}
