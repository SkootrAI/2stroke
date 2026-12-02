#include "vision/video_decode.h"

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>

namespace ts {
namespace vision {
namespace {

constexpr uint8_t kPngSig[8] = {0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A};

struct TempFileGuard {
  std::string path;
  ~TempFileGuard() {
    if (!path.empty()) ::unlink(path.c_str());
  }
};

struct FdGuard {
  int fd = -1;
  ~FdGuard() {
    if (fd >= 0) ::close(fd);
  }
  void close() {
    if (fd >= 0) {
      ::close(fd);
      fd = -1;
    }
  }
};

// Splits concatenated PNG images emitted by `ffmpeg -f image2pipe -vcodec png -`.
std::vector<Span<const uint8_t>> split_png_stream(const std::vector<uint8_t>& buf) {
  std::vector<Span<const uint8_t>> out;
  size_t pos = 0;
  while (pos + 8 <= buf.size()) {
    if (std::memcmp(buf.data() + pos, kPngSig, 8) != 0) break;
    size_t cur = pos + 8;
    bool found_iend = false;
    while (cur + 12 <= buf.size()) {
      const uint32_t len = (static_cast<uint32_t>(buf[cur]) << 24) | (static_cast<uint32_t>(buf[cur + 1]) << 16) |
                           (static_cast<uint32_t>(buf[cur + 2]) << 8) | static_cast<uint32_t>(buf[cur + 3]);
      const bool is_iend = std::memcmp(buf.data() + cur + 4, "IEND", 4) == 0;
      const size_t next = cur + 12 + static_cast<size_t>(len);
      if (next > buf.size()) break;
      cur = next;
      if (is_iend) {
        found_iend = true;
        break;
      }
    }
    if (!found_iend) break;
    out.push_back(Span<const uint8_t>(buf.data() + pos, cur - pos));
    pos = cur;
  }
  return out;
}

}  // namespace

Result<std::vector<Image>> decode_video(Span<const uint8_t> bytes, VideoDecoderMode mode,
                                        const VideoDecodeLimits& limits) {
  if (mode == VideoDecoderMode::kOff) {
    return unimplemented("video_url decoding is disabled (--video-decoder=off); send video_frames or image_url arrays instead");
  }
  if (bytes.empty()) return invalid_argument("video payload is empty");
  if (bytes.size() > limits.max_input_bytes) {
    return resource_exhausted("video payload (%zu bytes) exceeds limit (%zu bytes)", bytes.size(),
                              limits.max_input_bytes);
  }
  const int max_frames = std::clamp(limits.max_frames, 1, 64);
  const double fps = std::clamp(limits.fps, 0.1, 30.0);
  const double max_dur = std::clamp(limits.max_duration_sec, 1.0, 300.0);

  // Write compressed video bytes to a private temporary file (cleaned up by TempFileGuard).
  char tmpl[] = "/tmp/2stroke_vid_XXXXXX";
  const int tmp_fd = ::mkstemp(tmpl);
  if (tmp_fd < 0) return internal_error("video decode: cannot create temp file (errno %d)", errno);
  TempFileGuard tmp_guard{tmpl};
  {
    FdGuard fg{tmp_fd};
    size_t written = 0;
    while (written < bytes.size()) {
      const ssize_t n = ::write(tmp_fd, bytes.data() + written, bytes.size() - written);
      if (n < 0) {
        if (errno == EINTR) continue;
        return internal_error("video decode: write temp file failed (errno %d)", errno);
      }
      written += static_cast<size_t>(n);
    }
  }

  int pipe_out[2] = {-1, -1};
  int pipe_err[2] = {-1, -1};
  if (::pipe(pipe_out) != 0) return internal_error("video decode: pipe() failed");
  if (::pipe(pipe_err) != 0) {
    ::close(pipe_out[0]);
    ::close(pipe_out[1]);
    return internal_error("video decode: pipe() failed");
  }
  FdGuard out_r{pipe_out[0]}, out_w{pipe_out[1]}, err_r{pipe_err[0]}, err_w{pipe_err[1]};

  char dur_arg[32], fps_arg[48], frames_arg[32];
  std::snprintf(dur_arg, sizeof dur_arg, "%.2f", max_dur);
  std::snprintf(fps_arg, sizeof fps_arg, "fps=%.3f", fps);
  std::snprintf(frames_arg, sizeof frames_arg, "%d", max_frames);

  const pid_t pid = ::fork();
  if (pid < 0) return internal_error("video decode: fork() failed (errno %d)", errno);
  if (pid == 0) {
    // Child: redirect stdout/stderr to pipes, close stdin, exec system `ffmpeg` directly (no shell).
    ::dup2(pipe_out[1], STDOUT_FILENO);
    ::dup2(pipe_err[1], STDERR_FILENO);
    const int devnull = ::open("/dev/null", O_RDONLY);
    if (devnull >= 0) {
      ::dup2(devnull, STDIN_FILENO);
      ::close(devnull);
    }
    ::close(pipe_out[0]);
    ::close(pipe_out[1]);
    ::close(pipe_err[0]);
    ::close(pipe_err[1]);
    char* const argv[] = {
        const_cast<char*>("ffmpeg"),     const_cast<char*>("-v"),      const_cast<char*>("error"),
        const_cast<char*>("-nostdin"),   const_cast<char*>("-t"),      dur_arg,
        const_cast<char*>("-i"),         const_cast<char*>(tmpl),      const_cast<char*>("-vf"),
        fps_arg,                         const_cast<char*>("-frames:v"), frames_arg,
        const_cast<char*>("-f"),         const_cast<char*>("image2pipe"), const_cast<char*>("-vcodec"),
        const_cast<char*>("png"),        const_cast<char*>("-"),       nullptr,
    };
    ::execvp("ffmpeg", argv);
    _exit(errno == ENOENT ? 127 : 126);
  }

  out_w.close();
  err_w.close();
  ::fcntl(out_r.fd, F_SETFL, O_NONBLOCK);
  ::fcntl(err_r.fd, F_SETFL, O_NONBLOCK);

  constexpr size_t kMaxOutBytes = 64u << 20;  // 64 MiB cap on decoded PNG stream
  std::vector<uint8_t> png_stream;
  std::string stderr_text;
  bool timed_out = false;
  bool too_large = false;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(1000, limits.timeout_ms));

  bool out_open = true, err_open = true;
  uint8_t chunk[16384];
  while (out_open || err_open) {
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
      timed_out = true;
      break;
    }
    const int rem_ms = static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
    struct pollfd pfds[2];
    int nfds = 0;
    int out_idx = -1, err_idx = -1;
    if (out_open) {
      out_idx = nfds;
      pfds[nfds++] = {out_r.fd, POLLIN, 0};
    }
    if (err_open) {
      err_idx = nfds;
      pfds[nfds++] = {err_r.fd, POLLIN, 0};
    }
    const int pr = ::poll(pfds, static_cast<nfds_t>(nfds), std::min(rem_ms, 200));
    if (pr < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (out_idx >= 0 && (pfds[out_idx].revents & (POLLIN | POLLHUP | POLLERR))) {
      for (;;) {
        const ssize_t n = ::read(out_r.fd, chunk, sizeof chunk);
        if (n > 0) {
          if (png_stream.size() + static_cast<size_t>(n) > kMaxOutBytes) {
            too_large = true;
            break;
          }
          png_stream.insert(png_stream.end(), chunk, chunk + n);
        } else if (n == 0) {
          out_open = false;
          break;
        } else if (errno == EAGAIN || errno == EWOULDBLOCK) {
          break;
        } else {
          out_open = false;
          break;
        }
      }
      if (too_large) break;
    }
    if (err_idx >= 0 && (pfds[err_idx].revents & (POLLIN | POLLHUP | POLLERR))) {
      for (;;) {
        const ssize_t n = ::read(err_r.fd, chunk, sizeof chunk);
        if (n > 0) {
          if (stderr_text.size() < 1024) stderr_text.append(reinterpret_cast<const char*>(chunk), static_cast<size_t>(n));
        } else if (n == 0) {
          err_open = false;
          break;
        } else if (errno == EAGAIN || errno == EWOULDBLOCK) {
          break;
        } else {
          err_open = false;
          break;
        }
      }
    }
  }

  if (timed_out || too_large) {
    ::kill(pid, SIGKILL);
  }
  int wstatus = 0;
  while (::waitpid(pid, &wstatus, 0) < 0 && errno == EINTR) {}

  if (timed_out) return resource_exhausted("video decode: ffmpeg timed out after %d ms", limits.timeout_ms);
  if (too_large) return resource_exhausted("video decode: decoded frame stream exceeded 64 MiB limit");
  if (!WIFEXITED(wstatus)) return internal_error("video decode: ffmpeg terminated abnormally");
  const int code = WEXITSTATUS(wstatus);
  if (code == 127) {
    return unimplemented("video_url requires system 'ffmpeg' on PATH (not installed); install ffmpeg or send video_frames as JPEG/PNG data URLs");
  }
  if (code != 0) {
    return invalid_argument("video decode: ffmpeg exited with status %d%s%s", code,
                            stderr_text.empty() ? "" : ": ", stderr_text.c_str());
  }

  const auto pngs = split_png_stream(png_stream);
  if (pngs.empty()) return invalid_argument("video decode: ffmpeg produced 0 frames");

  std::vector<Image> frames;
  frames.reserve(pngs.size());
  for (const auto& p : pngs) {
    TS_ASSIGN_OR_RETURN(Image img, decode(p, limits.frame_limits));
    frames.push_back(std::move(img));
  }
  return frames;
}

}  // namespace vision
}  // namespace ts
