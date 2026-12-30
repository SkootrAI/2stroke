// Which compiled family serves a model folder. weights::detect_hf_model() is the only rule: it decides the family, what
// is refused, and whether an untested model may load (allow_untested). This only looks its answer up.
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "backend/backend.h"
#include "core/status.h"
#include "family/recipe.h"
#include "lm/kv_type.h"
#include "lm/step_blocks.h"
#include "weights/hf_detect.h"
#include "weights/hf_folder.h"
#include "weights/model_source.h"

namespace ts {
namespace family {

enum class NgramOffload : uint8_t {
  kAuto = 0,  // gpu if VRAM headroom allows, else ram if host RAM allows, else disk (mmap)
  kGpu = 1,   // resident in GPU VRAM (zero PCIe/CPU roundtrip)
  kRam = 2,   // pre-faulted in host RAM (DRAM latency, zero GPU VRAM)
  kDisk = 3,  // on-demand mmap from storage (minimal VRAM and RAM)
};

struct PowerbandOptions {
  bool ngram = true;  // optional bundled gated n-gram memory (--no-powerband / --no-powerband=ngram)
};

// Parses --no-powerband[=feat1,feat2,...] into PowerbandOptions.
// Bare --no-powerband (or true/1/all) disables every optional Powerband feature.
inline Status apply_no_powerband(const std::string& raw, PowerbandOptions* out) {
  if (!out) return invalid_argument("null PowerbandOptions");
  auto trim = [](std::string s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t')) --b;
    return s.substr(a, b - a);
  };
  const std::string v = trim(raw);
  if (v.empty() || v == "1" || v == "true" || v == "all") {
    out->ngram = false;
    return Status::ok();
  }
  if (v == "0" || v == "false" || v == "none") {
    return Status::ok();
  }
  size_t pos = 0;
  while (pos <= v.size()) {
    const size_t comma = v.find(',', pos);
    const std::string tok = trim(comma == std::string::npos ? v.substr(pos) : v.substr(pos, comma - pos));
    if (tok == "all") {
      out->ngram = false;
    } else if (tok == "ngram") {
      out->ngram = false;
    } else if (!tok.empty()) {
      return invalid_argument("--no-powerband: unknown feature '%s' (supported: all, ngram)", tok.c_str());
    }
    if (comma == std::string::npos) break;
    pos = comma + 1;
  }
  return Status::ok();
}

struct CreateOptions {
  bool allow_untested = false;  // --allow-untested-model
  lm::KvType kv_type = lm::KvType::kFp16;
  NgramOffload ngram_offload = NgramOffload::kAuto;  // --ngram-offload=auto|gpu|ram|disk
  PowerbandOptions powerband;  // --no-powerband[=ngram,...]
  bool spec_enabled = false;  // --spec / --spec-tokens (gates optional drafter weight loading)
  bool vision_enabled = true; // --vision=off skips vision encoder weight loading to save VRAM
  // The tokenizer's id count. Needed for a model without a compiled profile; checked against the profile otherwise.
  int tokenizer_ids = 0;
};

// An open folder or .2sw file and what it is. The model points into its mappings, so the two stay together and in place.
struct OpenModel {
  std::unique_ptr<weights::ModelSource> source;
  weights::ModelSource& folder;  // *source
  weights::HfModel model;
  explicit OpenModel(std::unique_ptr<weights::ModelSource> s) : source(std::move(s)), folder(*source) {}
  OpenModel(const OpenModel&) = delete;
  OpenModel& operator=(const OpenModel&) = delete;
};
// `path`: a model folder or a .2sw version 2 file.
Result<std::unique_ptr<OpenModel>> open_model(const std::string& path, const CreateOptions& options);

struct Description {
  ModelSpec spec;
  ServeSpec serve;
};

struct Family {
  std::string id;  // as HfModel::family
  // The recipe's values, from the headers and the config only.
  std::function<Result<Description>(const weights::HfModel& model, const CreateOptions& options)> describe;
  // Loads the weights and makes the device code. `model` is only valid during the call.
  std::function<Result<lm::LmModel>(backend::Device& device, const OpenModel& model, const CreateOptions& options)> create;
  bool match(const weights::HfModel& model) const { return model.family == id; }
};

// The family of an open model, or an error that names the known ones.
Result<const Family*> find_family(const std::vector<Family>& families, const OpenModel& model);

Result<lm::LmModel> create(const std::vector<Family>& families, backend::Device& device, const std::string& folder,
                           const CreateOptions& options);

}  // namespace family
}  // namespace ts
