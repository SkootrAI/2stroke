#include "backend/backend.h"

#include <utility>

#if defined(TWOSTROKE_HAVE_HIP)
#include "backend/hip/hip_backend.h"
#elif defined(TWOSTROKE_HAVE_CUDA)
#include "backend/cuda/cuda_backend.h"
#elif defined(TWOSTROKE_HAVE_METAL)
#include "backend/metal/metal_backend.h"
#endif

namespace ts {
namespace backend {

Status check_built_for(const std::string& arch, const std::string& built) {
  if (built.empty()) return Status::ok();
  std::string list;
  size_t at = 0;
  while (at <= built.size()) {
    size_t end = built.find(',', at);
    if (end == std::string::npos) end = built.size();
    std::string one = built.substr(at, end - at);
    one = one.substr(0, one.find(':'));
    if (!one.empty()) {
      if (one == arch) return Status::ok();
      list += (list.empty() ? "" : " and ") + one;
    }
    at = end + 1;
  }
  return unimplemented("this build has GPU code for %s, not for %s (other chips are not tested)", list.c_str(), arch.c_str());
}

Buffer::~Buffer() { reset(); }

Buffer::Buffer(Buffer&& other) noexcept
    : device_(other.device_), data_(other.data_), size_(other.size_), kind_(other.kind_) {
  other.device_ = nullptr;
  other.data_ = nullptr;
  other.size_ = 0;
}

Buffer& Buffer::operator=(Buffer&& other) noexcept {
  if (this != &other) {
    reset();
    device_ = other.device_;
    data_ = other.data_;
    size_ = other.size_;
    kind_ = other.kind_;
    other.device_ = nullptr;
    other.data_ = nullptr;
    other.size_ = 0;
  }
  return *this;
}

void Buffer::reset() {
  if (data_ && device_) device_->free_buffer(data_, kind_);
  device_ = nullptr;
  data_ = nullptr;
  size_ = 0;
}

Result<std::unique_ptr<Backend>> create_default_backend() {
#if defined(TWOSTROKE_HAVE_HIP)
  return hip::create_hip_backend();
#elif defined(TWOSTROKE_HAVE_CUDA)
  return cuda::create_cuda_backend();
#elif defined(TWOSTROKE_HAVE_METAL)
  return metal::create_metal_backend();
#else
  return unavailable("this build has no GPU backend (configured with HIP=OFF, CUDA=OFF, METAL=OFF)");
#endif
}

}  // namespace backend
}  // namespace ts
