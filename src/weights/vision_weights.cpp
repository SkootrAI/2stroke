#include "weights/vision_weights.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <string>

#include "core/timer.h"

namespace ts {
namespace weights {

namespace {

Status get(const WeightFile& f, const std::string& name, std::vector<int64_t> shape, const TensorInfo** out) {
  const TensorInfo* t = f.find(name);
  if (!t) return not_found("vision tensor %s is missing", name.c_str());
  if (t->group != Group::kVision || t->dtype != DType::kBF16 || t->layout != Layout::kPlain)
    return invalid_argument("vision tensor %s must be plain BF16 in the vision group", name.c_str());
  if (t->shape != shape) return invalid_argument("vision tensor %s has shape %s", name.c_str(), t->describe().c_str());
  *out = t;
  return Status::ok();
}

}  // namespace

Result<VisionTensors> bind_vision_tensors(const WeightFile& f) {
  VisionTensors v;
  const std::string E = "vis.backbone.embeddings.";
  const int64_t D = 1024, F = 4096;
  TS_RETURN_IF_ERROR(get(f, E + "class_embedding", {D}, &v.cls));
  TS_RETURN_IF_ERROR(get(f, E + "cls_position_embedding", {D}, &v.cls_pos));
  TS_RETURN_IF_ERROR(get(f, E + "patch_embedding.weight", {D, 1200}, &v.patch_w));
  TS_RETURN_IF_ERROR(get(f, E + "position_embedding", {1024, D}, &v.pos_table));
  TS_RETURN_IF_ERROR(get(f, "vis.backbone.ln_pre.weight", {D}, &v.ln_pre_w));
  TS_RETURN_IF_ERROR(get(f, "vis.backbone.ln_pre.bias", {D}, &v.ln_pre_b));
  v.layers.resize(23);
  for (int l = 0; l < 23; ++l) {
    const std::string P = "vis.backbone.layers." + std::to_string(l) + ".";
    VisionLayerTensors& L = v.layers[l];
    TS_RETURN_IF_ERROR(get(f, P + "ln_1.weight", {D}, &L.ln1_w));
    TS_RETURN_IF_ERROR(get(f, P + "ln_1.bias", {D}, &L.ln1_b));
    TS_RETURN_IF_ERROR(get(f, P + "self_attn.q_proj.weight", {D, D}, &L.q_w));
    TS_RETURN_IF_ERROR(get(f, P + "self_attn.q_proj.bias", {D}, &L.q_b));
    TS_RETURN_IF_ERROR(get(f, P + "self_attn.k_proj.weight", {D, D}, &L.k_w));
    TS_RETURN_IF_ERROR(get(f, P + "self_attn.k_proj.bias", {D}, &L.k_b));
    TS_RETURN_IF_ERROR(get(f, P + "self_attn.v_proj.weight", {D, D}, &L.v_w));
    TS_RETURN_IF_ERROR(get(f, P + "self_attn.v_proj.bias", {D}, &L.v_b));
    TS_RETURN_IF_ERROR(get(f, P + "self_attn.out_proj.weight", {D, D}, &L.o_w));
    TS_RETURN_IF_ERROR(get(f, P + "self_attn.out_proj.bias", {D}, &L.o_b));
    TS_RETURN_IF_ERROR(get(f, P + "ls_1.gamma", {D}, &L.ls1));
    TS_RETURN_IF_ERROR(get(f, P + "ln_2.weight", {D}, &L.ln2_w));
    TS_RETURN_IF_ERROR(get(f, P + "ln_2.bias", {D}, &L.ln2_b));
    TS_RETURN_IF_ERROR(get(f, P + "mlp.c_fc.weight", {F, D}, &L.fc1_w));
    TS_RETURN_IF_ERROR(get(f, P + "mlp.c_fc.bias", {F}, &L.fc1_b));
    TS_RETURN_IF_ERROR(get(f, P + "mlp.c_proj.weight", {D, F}, &L.fc2_w));
    TS_RETURN_IF_ERROR(get(f, P + "mlp.c_proj.bias", {D}, &L.fc2_b));
    TS_RETURN_IF_ERROR(get(f, P + "ls_2.gamma", {D}, &L.ls2));
  }
  TS_RETURN_IF_ERROR(get(f, "vis.proj_in.weight", {F, F}, &v.proj_in));
  TS_RETURN_IF_ERROR(get(f, "vis.proj_out.weight", {2304, F}, &v.proj_out));
  v.begin = UINT64_MAX;
  for (const TensorInfo& t : f.tensors()) {
    if (t.group != Group::kVision) continue;
    ++v.count;
    v.begin = std::min(v.begin, t.offset);
    v.end = std::max(v.end, t.offset + t.nbytes);
  }
  if (v.count != 422) return invalid_argument("the file has %zu vision tensors; the binder knows 422", v.count);
  return v;
}

#if defined(TWOSTROKE_HAVE_HIP)
Result<backend::Buffer> upload_vision(backend::Device& device, const WeightFile& file, const VisionTensors& v,
                                      size_t piece_bytes, double* seconds) {
  Timer timer;
  if (v.end <= v.begin) return invalid_argument("upload_vision: empty vision range");
  const uint64_t bytes = v.end - v.begin;
  TS_ASSIGN_OR_RETURN(backend::Buffer dst, device.alloc(bytes, backend::MemoryKind::kDevice));
  TS_ASSIGN_OR_RETURN(std::unique_ptr<backend::Stream> stream, device.create_stream());
  const size_t piece = static_cast<size_t>(std::min<uint64_t>(piece_bytes, bytes));
  backend::Buffer staging[2];
  std::unique_ptr<backend::Event> done[2];
  for (int i = 0; i < 2; ++i) {
    TS_ASSIGN_OR_RETURN(staging[i], device.alloc(piece, backend::MemoryKind::kHostPinned));
    TS_ASSIGN_OR_RETURN(done[i], device.create_event(false));
  }
  const uint8_t* src = file.data_base() + v.begin;
  bool pending[2] = {false, false};
  uint64_t off = 0;
  int slot = 0;
  Status status;
  while (off < bytes && status.is_ok()) {
    const size_t n = static_cast<size_t>(std::min<uint64_t>(piece, bytes - off));
    if (pending[slot]) {
      status = done[slot]->synchronize();
      if (!status.is_ok()) break;
    }
    std::memcpy(staging[slot].data(), src + off, n);
    status = device.copy_to_device_async(dst, off, staging[slot].data(), n, *stream);
    if (status.is_ok()) status = done[slot]->record(*stream);
    pending[slot] = true;
    off += n;
    slot ^= 1;
  }
  const Status sync = stream->synchronize();
  TS_RETURN_IF_ERROR(status);
  TS_RETURN_IF_ERROR(sync);
  if (seconds) *seconds = timer.elapsed_s();
  return dst;
}
#endif

}  // namespace weights
}  // namespace ts
