// The commands `2stroke pack` and `2stroke models list | verify | remove`, without the process: the
// terminal is an object, so tests can answer. Nothing is written or removed without an answer typed at a terminal or a
// flag that says so.
#pragma once

#include <string>
#include <vector>

#include "core/status.h"

namespace ts {
namespace weights {

class Terminal {
 public:
  virtual ~Terminal() = default;
  virtual void print(const std::string& text) = 0;  // a line
  virtual void error(const std::string& text) = 0;
  // Asks a question whose default is no. False when nobody can answer (not a terminal, end of input).
  virtual bool yes(const std::string& question) = 0;
  virtual bool interactive() const = 0;
};

// --models-dir, or ~/.local/share/2stroke/models.
Result<std::string> default_models_dir();

// args: without the program name. Returns the exit code: 0 done, 1 failed or refused, 2 usage.
int run_model_command(const std::vector<std::string>& args, Terminal& terminal);

}  // namespace weights
}  // namespace ts
