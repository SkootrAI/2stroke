#include "family/family.h"

#include "core/log.h"
#include "weights/sw2.h"

namespace ts {
namespace family {

Result<std::unique_ptr<OpenModel>> open_model(const std::string& path, const CreateOptions& options) {
  TS_ASSIGN_OR_RETURN(std::unique_ptr<weights::ModelSource> source, weights::open_model_source(path));
  auto m = std::make_unique<OpenModel>(std::move(source));
  weights::DetectOptions o;
  o.allow_untested = options.allow_untested;
  TS_ASSIGN_OR_RETURN(m->model, weights::detect_hf_model(m->folder, o));
  if (const auto* file = dynamic_cast<const weights::Sw2File*>(m->source.get()))
    TS_RETURN_IF_ERROR(weights::check_sw2_family(*file, m->model.family));
  if (!m->model.tested) TS_LOG_WARN("%s: family '%s', untested model", m->folder.dir().c_str(), m->model.family.c_str());
  return m;
}

Result<const Family*> find_family(const std::vector<Family>& families, const OpenModel& m) {
  std::string known;
  for (const Family& f : families) {
    if (f.match(m.model)) return &f;
    known += (known.empty() ? "" : ", ") + f.id;
  }
  return unimplemented("%s: this program has no family '%s' (it has: %s)", m.folder.dir().c_str(), m.model.family.c_str(),
                       known.empty() ? "none" : known.c_str());
}

Result<lm::LmModel> create(const std::vector<Family>& families, backend::Device& device, const std::string& folder,
                           const CreateOptions& options) {
  TS_ASSIGN_OR_RETURN(std::unique_ptr<OpenModel> m, open_model(folder, options));
  TS_ASSIGN_OR_RETURN(const Family* f, find_family(families, *m));
  return f->create(device, *m, options);
}

}  // namespace family
}  // namespace ts
