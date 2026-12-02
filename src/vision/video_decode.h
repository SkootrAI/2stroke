// Apache-2.0 video frame extraction: optional external system `ffmpeg` subprocess only.
// Never links libavcodec/libavformat or any GPL/LGPL library.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/span.h"
#include "core/status.h"
#include "vision/image.h"

namespace ts {
namespace vision {

enum class VideoDecoderMode {
  kAuto,  // use external system `ffmpeg` on PATH if installed
  kOff,   // disable video_url decoding (clients can still send video_frames / image_url arrays)
};

struct VideoDecodeLimits {
  size_t max_input_bytes = 32u << 20;  // 32 MiB compressed video cap
  int max_frames = 16;                 // maximum decoded frames per video
  double fps = 1.0;                    // target sampling rate (frames per second)
  double max_duration_sec = 60.0;      // hard duration cap passed to ffmpeg -t
  int timeout_ms = 10000;              // wall-clock timeout before SIGKILL
  ImageLimits frame_limits;            // per-frame image decode limits
};

// Decodes compressed video bytes into sampled RGB frames using an external system `ffmpeg`
// subprocess (execvp, no shell). Returns kUnimplemented if mode == kOff or `ffmpeg` is not on PATH.
Result<std::vector<Image>> decode_video(Span<const uint8_t> bytes, VideoDecoderMode mode,
                                        const VideoDecodeLimits& limits = VideoDecodeLimits());

}  // namespace vision
}  // namespace ts
