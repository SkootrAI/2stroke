// End-to-end image prompt on one GPU (device 0 of the visible devices): image.png -> decode -> vision::Encoder
// -> model::Inkling2MiniModel prefill of the golden ids (image.ids.npy, 192 placeholders) -> the logits of the last 16
// positions against image.last16_logits.npy, then 47 decode steps fed the golden greedy ids against
// image.step_logits.npy. The same run with the golden projector rows as the image features is the baseline:
// it isolates the LM's own error, so the difference between the two is the vision path's contribution.
// SKIP without a device, the model file (TWOSTROKE_2SW) or the golden files (TWOSTROKE_GOLDEN_DIR).
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "backend/backend.h"
#include "core/env.h"
#include "core/test.h"
#include "core/timer.h"
#include "blocks/inkling2/inkling2_mini.h"
#include "ref/compare.h"
#include "ref/io.h"
#include "vision/bf16.h"
#include "vision/encoder.h"
#include "vision/image.h"
#include "weights/file.h"

using namespace ts;

namespace {

std::string golden() { return env_string("TWOSTROKE_GOLDEN_DIR", ""); }
std::string model_path() { return env_string("TWOSTROKE_2SW", "/srv/models/2stroke/inkling2-mini.2sw"); }
bool exists(const std::string& p) {
  std::ifstream f(p);
  return f.good();
}
std::vector<uint8_t> read_all(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

int argmax(const float* r) {
  int b = 0;
  for (int i = 1; i < model::kVocab; ++i)
    if (r[i] > r[b]) b = i;
  return b;
}

struct Run {
  std::vector<float> last16, steps;
  double prefill_s = 0;
};

// Prefill (one chunk, last 16 logit rows), then `forced` decode steps; steps row 0 = the last prompt position.
Status run_prompt(model::Inkling2MiniModel& m, const std::vector<int32_t>& ids, const std::vector<uint16_t>& features,
                  const std::vector<int32_t>& forced, Run* out) {
  const int n = static_cast<int>(ids.size());
  TS_ASSIGN_OR_RETURN(int seq, m.add_sequence(n + static_cast<int>(forced.size()) + 1));
  model::PrefillOptions po;
  po.chunks = {n};
  for (int i = n - 16; i < n; ++i) po.logit_positions.push_back(i);
  po.sample = true;
  po.image_features = features;
  model::PrefillResult pr;
  TS_RETURN_IF_ERROR(m.prefill(seq, ids.data(), n, po, &pr));
  out->last16 = pr.logits;
  out->prefill_s = pr.seconds;
  out->steps.assign((forced.size() + 1) * static_cast<size_t>(model::kVocab), 0.0f);
  std::memcpy(out->steps.data(), pr.logits.data() + 15 * static_cast<size_t>(model::kVocab), model::kVocab * 4);
  TS_RETURN_IF_ERROR(m.decode_set_batch({seq}));
  std::vector<float> lg;
  for (size_t s = 0; s < forced.size(); ++s) {
    model::DecodeStepOptions o;
    o.forced_ids = &forced[s];
    o.logits = &lg;
    TS_RETURN_IF_ERROR(m.decode_step(o));
    std::memcpy(out->steps.data() + (s + 1) * model::kVocab, lg.data(), model::kVocab * 4);
  }
  TS_ASSIGN_OR_RETURN(uint32_t err, m.error_bits(seq));
  if (err) return internal_error("device error bits %u", err);
  return m.remove_sequence(seq);
}

}  // namespace

TEST(vision_e2e_image_prompt) {
  const std::string g = golden();
  for (const char* f : {"/image.png", "/image.ids.npy", "/image.last16_logits.npy", "/image.step_logits.npy", "/image.projector_out.npy"})
    if (!exists(g + f)) SKIP(std::string("golden file missing: ") + f);
  if (!exists(model_path())) SKIP("no model file");
  auto be = backend::create_default_backend();
  if (!be.is_ok() || be.value()->device_count() < 1) SKIP("no device");
  auto dv = be.value()->open_device(0);
  REQUIRE_OK(dv.status());
  backend::Device& dev = *dv.value();
  weights::WeightFile file;
  REQUIRE_OK(file.open(model_path()));

  // The encoder first: Inkling2MiniModel::create sizes its KV pool from the free memory.
  vision::EncoderOptions eo;
  eo.max_image_tokens = 1024;
  auto enc = vision::Encoder::create(dev, file, eo);
  REQUIRE_OK(enc.status());
  model::Inkling2MiniOptions mo;
  mo.max_seqs = 2;
  mo.max_batch = 1;
  mo.max_context = 4096;
  mo.kv_gb = 2.0;
  Timer tl;
  auto mdl = model::Inkling2MiniModel::create(dev, file, mo);
  REQUIRE_OK(mdl.status());
  std::printf("  model created in %.1f s\n", tl.elapsed_s());
  model::Inkling2MiniModel& m = *mdl.value();

  // image.png -> rows.
  const std::vector<uint8_t> png = read_all(g + "/image.png");
  auto img = vision::decode(Span<const uint8_t>(png.data(), png.size()));
  REQUIRE_OK(img.status());
  auto ids_a = ref::npy_load(g + "/image.ids.npy");
  REQUIRE_OK(ids_a.status());
  std::vector<int32_t> ids;
  for (int64_t v : ids_a.value().i) ids.push_back(static_cast<int32_t>(v));
  std::vector<uint16_t> rows;
  std::vector<vision::EncodeTiming> tm;
  REQUIRE_OK(vision::image_features_for_prompt(**enc, ids, {img.value()}, &rows, &tm));
  REQUIRE_OK(vision::image_features_for_prompt(**enc, ids, {img.value()}, &rows, &tm));  // warm
  CHECK_EQ(rows.size(), static_cast<size_t>(192) * vision::kTextHidden);
  std::printf("  640x480 image: encode %.2f ms (tower %.2f, projector %.2f)\n", tm[0].total_ms, tm[0].tower_ms, tm[0].projector_ms);

  auto proj = ref::npy_load(g + "/image.projector_out.npy");
  REQUIRE_OK(proj.status());
  std::vector<uint16_t> golden_rows(proj.value().f.size());
  for (size_t i = 0; i < golden_rows.size(); ++i) golden_rows[i] = vision::f32_to_bf16(proj.value().f[i]);

  auto l16 = ref::npy_load(g + "/image.last16_logits.npy");
  auto stp = ref::npy_load(g + "/image.step_logits.npy");
  REQUIRE_OK(l16.status());
  REQUIRE_OK(stp.status());
  const int nsteps = static_cast<int>(stp.value().shape[0]);
  std::vector<int32_t> gen;
  for (int s = 0; s < nsteps; ++s) gen.push_back(argmax(stp.value().f.data() + static_cast<size_t>(s) * model::kVocab));
  const std::vector<int32_t> forced(gen.begin(), gen.end() - 1);

  // Optional control: rows from a file (e.g. the CPU reference's, saved by the host test with
  // TWOSTROKE_VISION_SAVE_REF_ROWS), run through the same LM.
  std::vector<uint16_t> extra_rows;
  const std::string extra = env_string("TWOSTROKE_VISION_EXTRA_ROWS", "");
  if (!extra.empty()) {
    auto ex = ref::npy_load(extra);
    REQUIRE_OK(ex.status());
    REQUIRE(ex.value().f.size() == golden_rows.size());
    for (float v : ex.value().f) extra_rows.push_back(vision::f32_to_bf16(v));
  }

  struct Variant {
    const char* name;
    const std::vector<uint16_t>* feat;
    ref::LogitStats last16, steps;
    int greedy = 0;
  } vars[2] = {{"golden projector rows (LM baseline)", &golden_rows, {}, {}, 0}, {"2stroke vision encoder", &rows, {}, {}, 0}};
  std::vector<Variant> all(vars, vars + 2);
  if (!extra_rows.empty()) all.push_back({"rows from TWOSTROKE_VISION_EXTRA_ROWS", &extra_rows, {}, {}, 0});
  for (Variant& v : all) {
    Run r;
    REQUIRE_OK(run_prompt(m, ids, *v.feat, forced, &r));
    v.last16 = ref::compare_logits(l16.value().f.data(), r.last16.data(), 16, model::kVocab);
    v.steps = ref::compare_logits(stp.value().f.data(), r.steps.data(), nsteps, model::kVocab);
    for (int s = 0; s < nsteps; ++s) v.greedy += argmax(r.steps.data() + static_cast<size_t>(s) * model::kVocab) == gen[s] ? 1 : 0;
    std::printf("  %-36s last16: top1 %lld/16, KL median %.2e max %.2e | steps: top1 %lld/%d, KL median %.2e max %.2e "
                "| greedy %d/%d | prefill %.3f s\n",
                v.name, static_cast<long long>(v.last16.top1_agree), v.last16.median_kl, v.last16.max_kl,
                static_cast<long long>(v.steps.top1_agree), nsteps, v.steps.median_kl, v.steps.max_kl, v.greedy, nsteps,
                r.prefill_s);
    std::string line = "    last16 rows (position: KL, top-1 golden/ours):";
    for (int i = 0; i < 16; ++i) {
      char b[96];
      std::snprintf(b, sizeof b, "%s %d: %.1e %lld/%lld", i % 4 == 0 ? "\n     " : "", static_cast<int>(ids.size()) - 16 + i,
                    v.last16.kl[i], static_cast<long long>(v.last16.argmax_ref[i]), static_cast<long long>(v.last16.argmax_ours[i]));
      line += b;
    }
    std::printf("%s\n", line.c_str());
  }
  // thresholds as in the text tests on the logits (the LM itself is int8 / NVFP4, so the baseline sets the scale).
  // Rows 0..3 of last16 (positions 201..204; the placeholders are 14..205) predict the next placeholder: those
  // logits have no target in the reference (the next row is an image row whatever is predicted), so they are
  // reported above but only the rows from the last placeholder on (whose next token is text) are held to top-1
  // and KL.
  int last_ph = -1;
  for (size_t i = 0; i < ids.size(); ++i)
    if (ids[i] == vision::kImageTokenId) last_ph = static_cast<int>(i);
  const int first_text_row = std::max(0, last_ph - (static_cast<int>(ids.size()) - 16));
  int text_top1 = 0;
  std::vector<double> text_kl;
  for (int i = first_text_row; i < 16; ++i) {
    text_top1 += all[1].last16.argmax_ref[i] == all[1].last16.argmax_ours[i] ? 1 : 0;
    text_kl.push_back(all[1].last16.kl[i]);
  }
  std::sort(text_kl.begin(), text_kl.end());
  const int nt = static_cast<int>(text_kl.size());
  std::printf("  vision encoder, last16 text rows (%d..15): top1 %d/%d, KL median %.2e max %.2e\n", first_text_row, text_top1,
              nt, text_kl[nt / 2], text_kl.back());
  CHECK_EQ(text_top1, nt);
  CHECK_LE(text_kl[nt / 2], 2e-2);
  CHECK_GE(all[1].steps.top1_rate(), 0.94);
  CHECK_LE(all[1].steps.median_kl, 2e-2);
}
