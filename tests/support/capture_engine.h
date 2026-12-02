// An Engine for server tests: it records each submitted Request (prompt, sampling, reasoning)
// and hands it to a MockEngine, which generates the reply.
#pragma once

#include <mutex>
#include <utility>

#include "engine/mock_engine.h"

namespace ts {
namespace testing {

class CaptureEngine final : public engine::Engine {
 public:
  explicit CaptureEngine(engine::MockEngineOptions options = engine::MockEngineOptions()) : mock_(std::move(options)) {}

  const engine::ModelInfo& model_info() const override { return mock_.model_info(); }
  Result<engine::RequestHandle> submit(engine::Request request) override {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      last_ = request;
      last_.on_event = nullptr;
      ++submitted_;
    }
    return mock_.submit(std::move(request));
  }
  using engine::Engine::cancel;
  void cancel(engine::RequestId id) override { mock_.cancel(id); }
  engine::EngineStats stats() const override { return mock_.stats(); }
  void shutdown() override { mock_.shutdown(); }

  // The last submitted request.
  engine::Request last() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return last_;
  }
  int submitted() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return submitted_;
  }

 private:
  engine::MockEngine mock_;
  mutable std::mutex mutex_;
  engine::Request last_;
  int submitted_ = 0;
};

}  // namespace testing
}  // namespace ts
