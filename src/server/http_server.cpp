#include "server/http_server.h"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>

#include "core/log.h"
#include "core/timer.h"
#include "server/json.h"

namespace ts {
namespace server {

namespace {

constexpr int kPollSliceMs = 200;  // how often a waiting connection checks for shutdown

void set_nonblocking(int fd) {
  const int flags = fcntl(fd, F_GETFL, 0);
  if (flags >= 0) fcntl(fd, F_SETFL, flags | O_NONBLOCK);
}

int64_t ms_left(int64_t deadline_ns) { return (deadline_ns - now_ns()) / 1000000; }

std::string error_json(std::string_view message, std::string_view type) {
  std::string out = "{\"error\":{\"message\":";
  json::append_quoted(message, &out);
  out += ",\"type\":";
  json::append_quoted(type, &out);
  out += ",\"param\":null,\"code\":null}}";
  return out;
}

// Ends our side, then reads and drops what the client still sends for a short while. Closing
// with unread input makes the kernel send a reset, which can destroy a response the client has
// not read yet (for example a 413 sent before the client finished its upload).
void linger_close(int fd, int max_ms) {
  ::shutdown(fd, SHUT_WR);
  const int64_t deadline = now_ns() + static_cast<int64_t>(max_ms) * 1000000;
  size_t drained = 0;
  char buf[16384];
  while (drained < (4u << 20)) {
    const int64_t left = ms_left(deadline);
    if (left <= 0) break;
    pollfd p{fd, POLLIN, 0};
    const int r = ::poll(&p, 1, static_cast<int>(left));
    if (r <= 0) break;
    const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) break;
    drained += static_cast<size_t>(n);
  }
  ::shutdown(fd, SHUT_RDWR);
}

}  // namespace

bool socket_write_all(int fd, std::string_view data, int timeout_ms) {
  size_t done = 0;
  const int64_t deadline = now_ns() + static_cast<int64_t>(timeout_ms) * 1000000;
  while (done < data.size()) {
    const ssize_t n = ::send(fd, data.data() + done, data.size() - done, MSG_NOSIGNAL);
    if (n > 0) {
      done += static_cast<size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) continue;
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
      const int64_t left = ms_left(deadline);
      if (left <= 0) return false;
      pollfd p{fd, POLLOUT, 0};
      const int r = ::poll(&p, 1, static_cast<int>(std::min<int64_t>(left, 1000)));
      if (r < 0 && errno != EINTR) return false;
      if (r > 0 && (p.revents & (POLLERR | POLLHUP | POLLNVAL))) return false;
      continue;
    }
    return false;
  }
  return true;
}

// ---- Connection --------------------------------------------------------------------------------

struct HttpServer::ConnSlot {
  std::thread thread;
  std::atomic<bool> done{false};
  std::atomic<bool> busy{false};  // a request is being read or handled
  int fd = -1;
};

class Connection {
 public:
  Connection(HttpServer* server, HttpServer::ConnSlot* slot, int fd)
      : server_(server), slot_(slot), fd_(fd), reader_(server->options_.limits) {}

  void run();

  bool write(std::string_view data) {
    if (broken_) return false;
    if (!socket_write_all(fd_, data, server_->options_.write_timeout_ms)) broken_ = true;
    return !broken_;
  }

  bool peer_closed() {
    if (broken_) return true;
    if (server_->force_close_.load()) return true;
    char c;
    const ssize_t n = ::recv(fd_, &c, 1, MSG_PEEK | MSG_DONTWAIT);
    if (n == 0) return true;
    if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
    return false;
  }

  bool broken() const { return broken_; }

 private:
  // Reads into the parser until a request is complete. Returns false to close the connection.
  bool read_request(HttpRequest* out);
  void send_error(int status, const std::string& message, int version_minor);

  HttpServer* server_;
  HttpServer::ConnSlot* slot_;
  int fd_;
  RequestReader reader_;
  bool broken_ = false;
  bool first_request_ = true;  // nothing received yet on this connection
};

void Connection::send_error(int status, const std::string& message, int version_minor) {
  const char* type = status >= 500 ? "server_error" : "invalid_request_error";
  const std::string body = error_json(message, type);
  Headers h = {{"Content-Type", "application/json"},
               {"Content-Length", std::to_string(body.size())},
               {"Connection", "close"}};
  write(response_head(status, h, version_minor) + body);
}

bool Connection::read_request(HttpRequest* out) {
  const HttpServerOptions& o = server_->options_;
  auto deadline_after = [](int ms) { return now_ns() + static_cast<int64_t>(ms) * 1000000; };
  // A new connection that sends nothing gets header_timeout, not the keep-alive idle_timeout:
  // otherwise max_connections silent sockets hold every slot for the whole idle timeout.
  const int64_t idle_deadline =
      deadline_after(first_request_ ? std::min(o.idle_timeout_ms, o.header_timeout_ms) : o.idle_timeout_ms);
  int64_t head_deadline = 0, body_deadline = 0;
  bool sent_continue = false;
  char buf[16384];
  for (;;) {
    switch (reader_.state()) {
      case RequestReader::State::kComplete:
        first_request_ = false;
        *out = reader_.take();
        return true;
      case RequestReader::State::kError:
        send_error(reader_.error_status(), reader_.error_message(), 1);
        return false;
      case RequestReader::State::kNeedMore:
        break;
    }
    const bool idle = reader_.idle();
    slot_->busy.store(!idle);
    if (idle && server_->stopping_.load()) return false;
    if (!idle && head_deadline == 0) head_deadline = deadline_after(o.header_timeout_ms);
    if (reader_.head_parsed() && body_deadline == 0) body_deadline = deadline_after(o.body_timeout_ms);
    if (reader_.wants_continue() && !sent_continue) {
      if (!write("HTTP/1.1 100 Continue\r\n\r\n")) return false;
      sent_continue = true;
    }
    const int64_t deadline = idle ? idle_deadline : (body_deadline ? body_deadline : head_deadline);
    const int64_t left = ms_left(deadline);
    if (left <= 0) {
      if (!idle) send_error(408, "request timed out", 1);
      return false;
    }
    pollfd p{fd_, POLLIN, 0};
    const int r = ::poll(&p, 1, static_cast<int>(std::min<int64_t>(left, kPollSliceMs)));
    if (r < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (server_->force_close_.load()) return false;
    if (r == 0) continue;
    const ssize_t n = ::recv(fd_, buf, sizeof(buf), 0);
    if (n == 0) return false;  // client closed
    if (n < 0) {
      if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) continue;
      return false;
    }
    reader_.feed(std::string_view(buf, static_cast<size_t>(n)));
  }
}

void Connection::run() {
  for (;;) {
    HttpRequest req;
    if (!read_request(&req)) break;
    slot_->busy.store(true);
    const bool keep_alive = req.keep_alive && !server_->stopping_.load();
    ResponseWriter w(this, req, keep_alive, server_->options_.name_server);
    try {
      server_->handler_(req, w);
    } catch (const std::exception& e) {
      TS_LOG_ERROR("http: handler threw: %s", e.what());
    } catch (...) {
      TS_LOG_ERROR("http: handler threw a non-standard exception");
    }
    if (!w.started()) {
      w.set_close();
      w.send(500, "application/json", error_json("internal error: no response", "server_error"));
    } else if (w.streaming() && !w.finished()) {
      w.set_close();
      w.end_stream();
    }
    if (w.failed() || w.close_after() || broken_) break;
  }
  linger_close(fd_, 500);
}

// ---- ResponseWriter ----------------------------------------------------------------------------

ResponseWriter::ResponseWriter(Connection* conn, const HttpRequest& request, bool keep_alive, bool name_server)
    : conn_(conn),
      head_only_(request.method == "HEAD"),
      version_minor_(request.version_minor),
      close_after_(!keep_alive),
      name_server_(name_server) {}

bool ResponseWriter::raw_write(std::string_view data) {
  if (failed_) return false;
  if (!conn_->write(data)) failed_ = true;
  return !failed_;
}

Headers ResponseWriter::base_headers(std::string_view content_type) const {
  Headers h;
  if (name_server_) h.emplace_back("Server", "2stroke");
  if (!content_type.empty()) h.emplace_back("Content-Type", std::string(content_type));
  return h;
}

bool ResponseWriter::send(int status, std::string_view content_type, std::string_view body, const Headers& extra) {
  if (started_) return false;
  started_ = true;
  status_ = status;
  Headers h = base_headers(content_type);
  h.emplace_back("Content-Length", std::to_string(body.size()));
  for (const auto& e : extra) h.push_back(e);
  if (close_after_) {
    h.emplace_back("Connection", "close");
  } else if (version_minor_ == 0) {
    h.emplace_back("Connection", "keep-alive");
  }
  std::string out = response_head(status, h, version_minor_);
  if (!head_only_) out.append(body.data(), body.size());
  finished_ = true;
  body_bytes_ = body.size();
  if (tee_) tee_->append(body.data(), body.size());
  return raw_write(out);
}

bool ResponseWriter::begin_stream(int status, std::string_view content_type, const Headers& extra) {
  if (started_) return false;
  started_ = true;
  streaming_ = true;
  status_ = status;
  Headers h = base_headers(content_type);
  for (const auto& e : extra) h.push_back(e);
  if (version_minor_ >= 1) {
    chunked_ = true;
    h.emplace_back("Transfer-Encoding", "chunked");
    if (close_after_) h.emplace_back("Connection", "close");
  } else {
    // HTTP/1.0 has no chunked coding: the body ends when the connection closes.
    close_after_ = true;
    h.emplace_back("Connection", "close");
  }
  if (head_only_) {
    finished_ = true;
    return raw_write(response_head(status, h, version_minor_));
  }
  return raw_write(response_head(status, h, version_minor_));
}

bool ResponseWriter::write(std::string_view data) {
  if (!streaming_ || finished_) return false;
  if (data.empty()) return !failed_;
  body_bytes_ += data.size();
  if (tee_) tee_->append(data.data(), data.size());
  return raw_write(chunked_ ? chunk(data) : std::string(data));
}

bool ResponseWriter::end_stream() {
  if (!streaming_ || finished_) return !failed_;
  finished_ = true;
  if (chunked_) return raw_write(kLastChunk);
  return !failed_;
}

bool ResponseWriter::peer_closed() { return failed_ || conn_->peer_closed(); }

// ---- HttpServer --------------------------------------------------------------------------------

HttpServer::HttpServer(HttpServerOptions options, Handler handler)
    : options_(std::move(options)), handler_(std::move(handler)) {}

HttpServer::~HttpServer() { stop(0); }

Status HttpServer::start() {
  if (listen_fd_ >= 0) return invalid_argument("server already started");
  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_flags = AI_PASSIVE | AI_NUMERICSERV;
  addrinfo* res = nullptr;
  const std::string port = std::to_string(options_.port);
  const int gai = getaddrinfo(options_.host.empty() ? nullptr : options_.host.c_str(), port.c_str(), &hints, &res);
  if (gai != 0) return invalid_argument("cannot resolve %s: %s", options_.host.c_str(), gai_strerror(gai));
  Status last = io_error("no usable address for %s", options_.host.c_str());
  for (addrinfo* ai = res; ai; ai = ai->ai_next) {
#if defined(__APPLE__)
    const int fd = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
    if (fd >= 0) ::fcntl(fd, F_SETFD, FD_CLOEXEC);
#else
    const int fd = ::socket(ai->ai_family, ai->ai_socktype | SOCK_CLOEXEC, ai->ai_protocol);
#endif
    if (fd < 0) {
      last = io_error("socket: %s", std::strerror(errno));
      continue;
    }
    const int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    if (::bind(fd, ai->ai_addr, ai->ai_addrlen) != 0 || ::listen(fd, options_.backlog) != 0) {
      last = io_error("bind/listen %s:%d: %s", options_.host.c_str(), options_.port, std::strerror(errno));
      ::close(fd);
      continue;
    }
    listen_fd_ = fd;
    break;
  }
  freeaddrinfo(res);
  if (listen_fd_ < 0) return last;
  set_nonblocking(listen_fd_);

  sockaddr_storage addr{};
  socklen_t len = sizeof(addr);
  if (getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &len) == 0) {
    if (addr.ss_family == AF_INET) port_ = ntohs(reinterpret_cast<sockaddr_in*>(&addr)->sin_port);
    else if (addr.ss_family == AF_INET6) port_ = ntohs(reinterpret_cast<sockaddr_in6*>(&addr)->sin6_port);
  }
#if defined(__APPLE__)
  if (::pipe(wake_pipe_) != 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
    return io_error("pipe: %s", std::strerror(errno));
  }
  ::fcntl(wake_pipe_[0], F_SETFD, FD_CLOEXEC);
  ::fcntl(wake_pipe_[1], F_SETFD, FD_CLOEXEC);
  set_nonblocking(wake_pipe_[0]);
  set_nonblocking(wake_pipe_[1]);
#else
  if (::pipe2(wake_pipe_, O_CLOEXEC | O_NONBLOCK) != 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
    return io_error("pipe: %s", std::strerror(errno));
  }
#endif
  accept_thread_ = std::thread([this] {
    try {
      accept_loop();
    } catch (const std::exception& e) {
      TS_LOG_ERROR("http: uncaught exception in accept thread: %s", e.what());
    } catch (...) {
      TS_LOG_ERROR("http: unknown uncaught exception in accept thread");
    }
  });
  TS_LOG_INFO("http: listening on %s:%d", options_.host.c_str(), port_);
  return Status::ok();
}

void HttpServer::reap(bool all) {
  std::list<std::unique_ptr<ConnSlot>> dead;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = conns_.begin(); it != conns_.end();) {
      if (all || (*it)->done.load()) {
        dead.push_back(std::move(*it));
        it = conns_.erase(it);
      } else {
        ++it;
      }
    }
  }
  for (auto& c : dead) {
    if (c->thread.joinable()) c->thread.join();
    // Closed only after the join, so stop() never shuts down a reused descriptor.
    if (c->fd >= 0) ::close(c->fd);
  }
}

void HttpServer::accept_loop() {
  for (;;) {
    pollfd p[2] = {{listen_fd_, POLLIN, 0}, {wake_pipe_[0], POLLIN, 0}};
    const int r = ::poll(p, 2, 1000);
    reap(false);
    if (stopping_.load()) return;
    if (r <= 0) continue;
    if (p[1].revents) return;
    if (!(p[0].revents & POLLIN)) continue;
    for (;;) {
#if defined(__APPLE__)
      const int fd = ::accept(listen_fd_, nullptr, nullptr);
      if (fd >= 0) {
        ::fcntl(fd, F_SETFD, FD_CLOEXEC);
        const int fl = ::fcntl(fd, F_GETFL, 0);
        if (fl >= 0) ::fcntl(fd, F_SETFL, fl | O_NONBLOCK);
      }
#else
      const int fd = ::accept4(listen_fd_, nullptr, nullptr, SOCK_CLOEXEC | SOCK_NONBLOCK);
#endif
      if (fd < 0) {
        if (errno == EINTR) continue;
        if (errno == EMFILE || errno == ENFILE || errno == ENOBUFS || errno == ENOMEM) {
          // The pending connection stays queued, so the listening socket stays readable: without a pause
          // the loop would spin (and log) at full speed until a descriptor is freed.
          TS_LOG_WARN("http: accept: %s", std::strerror(errno));
          std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        break;
      }
      const int one = 1;
      setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
      if (open_.load() >= options_.max_connections) {
        rejected_.fetch_add(1);
        const std::string body = error_json("too many connections", "server_error");
        const std::string msg = response_head(503, {{"Content-Type", "application/json"},
                                                    {"Content-Length", std::to_string(body.size())},
                                                    {"Retry-After", "1"},
                                                    {"Connection", "close"}}) +
                                body;
        socket_write_all(fd, msg, 100);
        linger_close(fd, 50);
        ::close(fd);
        continue;
      }
      auto slot = std::make_unique<ConnSlot>();
      ConnSlot* s = slot.get();
      s->fd = fd;
      open_.fetch_add(1);
      {
        std::lock_guard<std::mutex> lock(mutex_);
        conns_.push_back(std::move(slot));
      }
      s->thread = std::thread([this, s, fd] {
        try {
          Connection conn(this, s, fd);
          conn.run();
        } catch (const std::exception& e) {
          TS_LOG_ERROR("http: uncaught exception in connection thread: %s", e.what());
        } catch (...) {
          TS_LOG_ERROR("http: unknown uncaught exception in connection thread");
        }
        open_.fetch_sub(1);
        s->done.store(true);
      });
    }
  }
}

void HttpServer::stop(int drain_ms) {
  std::lock_guard<std::mutex> stop_lock(stop_mutex_);
  if (stopped_) return;
  stopped_ = true;
  stopping_.store(true);
  if (accept_thread_.joinable()) {
    const char c = 1;
    if (::write(wake_pipe_[1], &c, 1) < 0) {
      // The accept loop also polls stopping_ every second.
    }
    accept_thread_.join();
  }
  if (listen_fd_ >= 0) ::close(listen_fd_);
  listen_fd_ = -1;
  // Idle connections notice stopping_ within one poll slice. Busy ones get drain_ms.
  const int64_t deadline = now_ns() + static_cast<int64_t>(drain_ms) * 1000000;
  for (;;) {
    bool any = false;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      for (auto& c : conns_)
        if (!c->done.load()) any = true;
    }
    if (!any || now_ns() >= deadline) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  force_close_.store(true);
  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& c : conns_)
      if (!c->done.load()) ::shutdown(c->fd, SHUT_RDWR);
  }
  reap(true);
  for (int& fd : wake_pipe_) {
    if (fd >= 0) ::close(fd);
    fd = -1;
  }
}

}  // namespace server
}  // namespace ts
