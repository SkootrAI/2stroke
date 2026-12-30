// Serving a Hugging Face model folder, or the .2sw version 2 file packed from one: everything of 2stroke-serve that
// does not depend on a device. Inkling's .2sw path is tools/2stroke-serve/main.cpp and does not come here.
//
//   plan_folder()   reads the folder, the tokenizer and the flags; refuses; nothing is allocated on a device
//   start_folder()  makes the model, the engine and the HTTP server from the plan
//
// Refusals name the flag that allows them, if there is one: --allow-untested-model (a known family with sizes or number
// formats nobody tested) and --allow-unknown-template. A flag that has no meaning for a folder is
// refused, not ignored, and so is an unknown one.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "backend/backend.h"
#include "constrain/constrain.h"
#include "core/env.h"
#include "engine/engine.h"
#include "family/family.h"
#include "lm/lm_engine.h"
#include "server/api_server.h"
#include "text/chat_format.h"
#include "text/tokenizer.h"

namespace ts {
namespace serve {

// True if --model names a folder or a .2sw version 2 file. Version 1 (and anything else) is Inkling's path.
bool is_model_source(const std::string& path);

struct FolderPlan {
  std::unique_ptr<family::OpenModel> model;
  const family::Family* family = nullptr;
  family::CreateOptions create;
  family::Description about;
  std::shared_ptr<const text::Tokenizer> tokenizer;
  const text::ChatFormat* chat = nullptr;
  std::shared_ptr<const constrain::Vocabulary> vocab;  // null: --constrained=false
  lm::LmEngineOptions engine;
  server::ApiServerOptions server;
  bool spec_auto = false;           // resolve --spec-tokens=auto from device info in start()
  bool kv_dtype_explicit = false;   // true if --kv-dtype was explicitly passed by the caller
  std::vector<std::string> report;  // startup lines: the model, its formats, the defaults in force
};

// The chat template of a model: chat_template.jinja, or "chat_template" of tokenizer_config.json. "" if it has none. Two
// different ones are an error. The text is only hashed.
Result<std::string> folder_template(const weights::ModelSource& source);

// `families` must outlive the plan.
Result<std::unique_ptr<FolderPlan>> plan_folder(const Config& flags, const std::vector<family::Family>& families);

class FolderServer {
 public:
  // The device must outlive the server. The folder's mappings are closed when the weights are loaded.
  static Result<std::unique_ptr<FolderServer>> start(std::unique_ptr<FolderPlan> plan, backend::Device& device);
  ~FolderServer();

  int port() const { return server_->port(); }
  engine::Engine& engine() { return *engine_; }
  const FolderPlan& plan() const { return *plan_; }
  // Ends the running requests, then the server.
  void stop(int drain_ms = 2000);

 private:
  FolderServer() = default;
  std::unique_ptr<FolderPlan> plan_;
  std::unique_ptr<engine::Engine> engine_;
  std::unique_ptr<server::ApiServer> server_;
};

const char* folder_usage();

}  // namespace serve
}  // namespace ts
