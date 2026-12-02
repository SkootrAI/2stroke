// Fuzz target: a Hugging Face model folder (src/weights/hf_folder.h, hf_detect.h, tensor_plan.h).
// The input is one flag byte, then sections separated by the byte 0xFF (never part of UTF-8):
//   config.json, hf_quant_config.json, generation_config.json, index, shard header, shard header, ...
// An empty quant or generation section is an absent file. With an empty index the first header is model.safetensors, else
// the shards are a.safetensors, b.safetensors, ... The data of a shard has the size its header asks for (up to 64 KiB)
// and is all 0x3C (small positive numbers in every dtype). Flag bit 0: the header section is the raw file instead.
// Flag bit 1: the last byte of the data is 0x7F (a NaN or a large number). Flag bit 2: do not allow untested models.
// Properties: nothing crashes; every refusal is a Status with a printable message of a limited size; an accepted folder's
// plan runs or is refused, and places every byte of every item once.
#include <unistd.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

#include "server/json.h"
#include "weights/hf_detect.h"

using namespace ts;
using namespace ts::weights;

namespace {

std::string g_dir;

void write(const std::string& name, std::string_view bytes) {
  FILE* f = std::fopen((g_dir + "/" + name).c_str(), "wb");
  if (!f || std::fwrite(bytes.data(), 1, bytes.size(), f) != bytes.size()) std::abort();
  std::fclose(f);
}

void check_message(const Status& s) {
  static const bool verbose = std::getenv("FUZZ_HF_VERBOSE") != nullptr;
  if (verbose) std::fprintf(stderr, "%s\n", s.to_string().c_str());
  if (s.message().empty() || s.message().size() > 8192) std::abort();
  for (char c : s.message())
    if (c < 0x20 || c > 0x7e) std::abort();
}

uint64_t data_size(std::string_view header) {
  json::ParseOptions po;
  po.max_values = 4096;
  auto r = json::parse(header, po);
  uint64_t end = 0;
  if (!r.is_ok() || !r->is_object()) return 8;
  for (const json::Member& m : r->as_object()) {
    const json::Value* o = m.value.find("data_offsets");
    uint64_t e = 0;
    if (o && o->is_array() && o->size() == 2 && o->as_array()[1].get_uint64(&e) && e > end && e <= 65536) end = e;
  }
  return end;
}

struct Sink final : PlanSink {
  uint64_t total = 0, end = 0, bytes = 0;
  Status begin(const TensorPlan& p) override {
    total = p.total_bytes;
    return Status::ok();
  }
  Status write(const PlanItem& i, uint64_t at, const uint8_t* p, size_t n) override {
    if (at < end || at + n > total || at < i.offset || at + n > i.offset + i.nbytes) std::abort();
    if (std::memcmp(p, i.src->data + (at - i.offset), n) != 0) std::abort();
    end = at + n;
    bytes += n;
    return Status::ok();
  }
  Status finish() override { return Status::ok(); }
};

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (size == 0 || size > 65536) return 0;
  if (g_dir.empty()) {
    std::string t = std::string(::access("/dev/shm", W_OK) == 0 ? "/dev/shm" : "/tmp") + "/fuzz_hf_XXXXXX";
    if (!::mkdtemp(&t[0])) std::abort();
    g_dir = t;
  }
  const uint8_t flags = data[0];
  std::vector<std::string_view> parts;
  const std::string_view rest(reinterpret_cast<const char*>(data) + 1, size - 1);
  for (size_t at = 0; parts.size() < 12;) {
    const size_t end = rest.find('\xff', at);
    parts.push_back(rest.substr(at, end == std::string_view::npos ? end : end - at));
    if (end == std::string_view::npos) break;
    at = end + 1;
  }
  parts.resize(std::max<size_t>(parts.size(), 4));

  std::vector<std::string> files = {"config.json", "tokenizer.json"};
  write("config.json", parts[0]);
  write("tokenizer.json", "{}");
  const char* optional[] = {"hf_quant_config.json", "generation_config.json", "model.safetensors.index.json"};
  for (int i = 0; i < 3; ++i) {
    if (parts[1 + i].empty()) continue;
    write(optional[i], parts[1 + i]);
    files.push_back(optional[i]);
  }
  for (size_t i = 4; i < parts.size(); ++i) {
    std::string bytes;
    if (flags & 1) {
      bytes = std::string(parts[i]);
    } else {
      for (int b = 0; b < 8; ++b) bytes += static_cast<char>((parts[i].size() >> (8 * b)) & 0xff);
      bytes += parts[i];
      std::string fill(static_cast<size_t>(data_size(parts[i])), '\x3c');
      if ((flags & 2) && !fill.empty()) fill.back() = '\x7f';
      bytes += fill;
    }
    const std::string name = parts[3].empty() && i == 4 ? "model.safetensors" : std::string(1, static_cast<char>('a' + i - 4)) + ".safetensors";
    write(name, bytes);
    files.push_back(name);
  }

  {
    HfFolder folder;
    Status s = folder.open(g_dir);
    if (!s.is_ok()) {
      check_message(s);
    } else {
      DetectOptions o;
      o.allow_untested = !(flags & 4);
      auto r = detect_hf_model(folder, o);
      if (!r.is_ok()) {
        check_message(r.status());
      } else {
        Sink sink;
        uint64_t want = 0;
        for (const PlanItem& i : r->plan.items) want += i.nbytes;
        for (const StTensor* t : r->plan.skipped) want += t->nbytes;
        if (want != folder.tensor_bytes()) std::abort();
        s = run_plan(r->plan, &sink, 1 << 16);
        if (!s.is_ok()) check_message(s);
        else if (sink.end != r->plan.total_bytes) std::abort();
      }
    }
    if (!parts[3].empty()) {
      auto idx = parse_hf_index(parts[3]);
      if (!idx.is_ok()) {
        check_message(idx.status());
      } else {
        for (const std::string& n : idx->shards)
          if (!check_shard_name(n).is_ok() || n.find('/') != std::string::npos) std::abort();
      }
    }
  }
  for (const std::string& f : files) ::unlink((g_dir + "/" + f).c_str());
  return 0;
}
