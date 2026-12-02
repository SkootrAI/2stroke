#include "folder_main.h"

#include <signal.h>

#include <cstdio>
#include <vector>

#include "backend/backend.h"
#include "core/log.h"
#include "family/builtin.h"
#include "serve/folder_serve.h"

namespace {
int fail(const ts::Status& s) {
  std::fprintf(stderr, "2stroke-serve: %s\n", s.to_string().c_str());
  return 2;
}
}  // namespace

int serve_model_folder(const ts::Config& cfg) {
  const std::vector<ts::family::Family> families = ts::family::builtin_families();
  auto plan = ts::serve::plan_folder(cfg, families);
  if (!plan.is_ok()) return fail(plan.status());

  // Block the stop signals in every thread (before any thread starts); this thread waits for them.
  sigset_t stop_signals;
  sigemptyset(&stop_signals);
  sigaddset(&stop_signals, SIGINT);
  sigaddset(&stop_signals, SIGTERM);
  pthread_sigmask(SIG_BLOCK, &stop_signals, nullptr);
  signal(SIGPIPE, SIG_IGN);

  auto index = cfg.get_int("device", 0);
  if (!index.is_ok()) return fail(index.status());
  auto backend = ts::backend::create_default_backend();
  if (!backend.is_ok()) return fail(backend.status());
  if (*index < 0 || *index >= (*backend)->device_count())
    return fail(ts::invalid_argument("device %d not present (%d devices)", static_cast<int>(*index), (*backend)->device_count()));
  auto device = (*backend)->open_device(static_cast<int>(*index));
  if (!device.is_ok()) return fail(device.status());
  auto server = ts::serve::FolderServer::start(std::move(plan).value(), **device);
  if (!server.is_ok()) return fail(server.status());
  const ts::serve::FolderPlan& p = (*server)->plan();
  std::printf("2stroke-serve: listening on %s:%d (model %s, device %d, max-seqs %d, max-context %d, kv %s, auth %s, constrained %s)\n",
              p.server.http.host.c_str(), (*server)->port(), (*server)->engine().model_info().id.c_str(), static_cast<int>(*index),
              p.engine.core.max_seqs, p.engine.core.max_context, p.about.spec.state.kv.format.c_str(),
              p.server.api_key.empty() ? "off" : "on", p.vocab ? "on" : "off");
  std::fflush(stdout);
  int sig = 0;
  sigwait(&stop_signals, &sig);
  TS_LOG_INFO("2stroke-serve: signal %d, shutting down", sig);
  (*server)->stop(2000);
  return 0;
}
