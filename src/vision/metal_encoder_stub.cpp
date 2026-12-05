// Stub vision::Encoder for Apple Metal builds (vision tower not yet ported to MSL).
#include "vision/encoder.h"

namespace ts {
namespace vision {

struct Encoder::Impl {};

Encoder::Encoder(std::unique_ptr<Impl> impl, const EncoderOptions& options)
    : impl_(std::move(impl)), opt_(options) {}
Encoder::~Encoder() = default;

Result<std::unique_ptr<Encoder>> Encoder::create(backend::Device&, const weights::WeightFile&, const EncoderOptions&) {
  return unimplemented("vision::Encoder is not yet implemented on Metal");
}

Status Encoder::check(const Image&) const { return unimplemented("vision::Encoder is not yet implemented on Metal"); }
Status Encoder::encode(const Image&, std::vector<uint16_t>*, EncodeTiming*) {
  return unimplemented("vision::Encoder is not yet implemented on Metal");
}
Status Encoder::encode_debug(const Image&, int, std::vector<uint16_t>*, std::vector<uint16_t>*) {
  return unimplemented("vision::Encoder is not yet implemented on Metal");
}
size_t Encoder::device_bytes() const { return 0; }

Status check_placeholder_runs(const std::vector<int32_t>&, const std::vector<int>&) {
  return unimplemented("vision::Encoder is not yet implemented on Metal");
}

Status image_features_for_prompt(Encoder&, const std::vector<int32_t>&, const std::vector<Image>&,
                                 std::vector<uint16_t>*, std::vector<EncodeTiming>*) {
  return unimplemented("vision::Encoder is not yet implemented on Metal");
}

}  // namespace vision
}  // namespace ts
