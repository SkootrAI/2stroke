// Packing a checked model folder into one .2sw version 2 file (sw2.h). Lossless: no value is changed, and the file is
// read back and compared with the source, byte by byte, before it gets its name. Quantizing is another command.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "core/status.h"
#include "weights/file.h"
#include "weights/hf_detect.h"
#include "weights/hf_folder.h"
#include "weights/sw2.h"

namespace ts {
namespace weights {

struct PackOptions {
  std::string name;      // display name, "" = unknown
  std::string repo;      // where the model came from, "" = unknown
  std::string revision;  // "" = the download cache's revision if the folder is in one
  std::map<std::string, std::string> weight_sha256;  // what these weight files must hash to (DownloadRecord)
  std::string license;   // text, "" = the folder's LICENSE file if it has one
  std::string quantization;  // "", "none" = lossless; "opt1" = NemoChonk Option 1 quantization
  size_t piece_bytes = 64u << 20;
  int threads = 0;
  // Called at each step, for tests: an error stops there as a failure of that step would.
  std::function<Status(const char* step)> at_step;
  // Optional progress callback: phase ("hashing", "packing", "verifying"), bytes done, total bytes.
  std::function<void(const char* phase, uint64_t done, uint64_t total)> on_progress;
};

struct PackResult {
  std::string path;
  uint64_t file_bytes = 0;
  size_t tensors = 0;
  uint64_t tensor_bytes = 0;
  std::string revision;  // what the manifest says
  bool license = false;
};

// The size of the file pack_model() would write.
Result<uint64_t> packed_bytes(const HfFolder& folder, const HfModel& model, const PackOptions& options);

// Writes `out`, which must not exist (it is never replaced) and must not be inside the folder. Steps: a temporary file
// next to `out` is written and synced, read back, every hash is checked and every byte compared with the source, the
// model is detected from it and must be the same; then it gets its name and the directory is synced. On an error, and
// after a crash, `out` is absent or complete. A crash can leave the temporary file (".NAME.XXXXXX.tmp").
Result<PackResult> pack_model(const HfFolder& folder, const HfModel& model, const std::string& out, const PackOptions& options);

// DOWNLOAD_MANIFEST.json of a folder, if there is one: {"repo", "revision", "files": {name: {"sha256", ...}}}. A record
// of the download, so other keys are ignored; a file that is not of this form is refused.
constexpr const char* kDownloadRecord = "DOWNLOAD_MANIFEST.json";
struct DownloadRecord {
  std::string repo, revision;
  std::map<std::string, std::string> sha256;
};
Result<DownloadRecord> read_download_record(const HfFolder& folder);

// Two models are the same for everything that uses an HfModel: all values, and the plan with its names, places and formats.
Status same_model(const HfModel& a, const HfModel& b);

// Whether the folder's weight files may be removed after packing: kOk, or why not. Refused in a shared download cache,
// for links, hard links, and files that changed since the folder was opened.
Status may_remove_weights(const HfFolder& folder);
// Removes the weight files and the shard index of the folder, nothing else. Checks all of them first (may_remove_weights).
// `packed` must be the file pack_model() made of this folder: it is opened and verified again first.
Status remove_weights(const HfFolder& folder, const std::string& packed);

}  // namespace weights
}  // namespace ts
