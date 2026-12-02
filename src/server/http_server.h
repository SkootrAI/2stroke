// HTTP/1.1 server on POSIX sockets: one thread accepts, one thread per connection (capped).
// Connections are keep-alive by default; each request is read completely (within the limits in
// HttpLimits) before the handler runs. A handler answers with one response, either a sized body
// (send) or a stream (begin_stream / write / end_stream: chunked on HTTP/1.1, close-delimited on
// HTTP/1.0). Streams are written one event per send() with TCP_NODELAY, so each SSE event leaves
// at once.
//
// Timeouts: header_timeout (first byte -> end of head; slow-header clients; also the wait for the
// first byte on a new connection), body_timeout (end of head -> end of body), idle_timeout
// (keep-alive wait between requests), write_timeout (one blocked write). A client that times out mid-request gets 408; malformed requests get the
// parser's status (400, 413, 431, 501, 505) with a JSON error body, and the connection closes.
// Connections over max_connections get 503 and are closed.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "core/status.h"
#include "server/http.h"

namespace ts {
namespace server {

using Headers = std::vector<std::pair<std::string, std::string>>;

struct HttpServerOptions {
  std::string host = "127.0.0.1";  // IPv4/IPv6 literal or a name; "0.0.0.0" / "::" for all
  int port = 8080;                 // 0: pick a free port (see HttpServer::port())
  HttpLimits limits;
  int max_connections = 256;
  int header_timeout_ms = 15000;
  int body_timeout_ms = 120000;
  int idle_timeout_ms = 75000;
  int write_timeout_ms = 30000;
  int backlog = 256;
  bool name_server = true;  // send "Server: 2stroke"
};

class Connection;

// Writes the response of one request. Not thread-safe: use it from the handler's thread.
// Every write returns false once the connection failed (client gone, write timeout); the handler
// should then stop (and cancel its work).
class ResponseWriter {
 public:
  bool send(int status, std::string_view content_type, std::string_view body, const Headers& extra = Headers());
  bool begin_stream(int status, std::string_view content_type, const Headers& extra = Headers());
  bool write(std::string_view data);
  bool end_stream();

  // Non-blocking check: true if the client closed its side or the connection failed. Readable
  // data (a pipelined next request) is not a close.
  bool peer_closed();
  // Close the connection after this response.
  void set_close() { close_after_ = true; }
  // The client is gone: send nothing (not even the server's 500 fallback) and close.
  void abandon() {
    started_ = finished_ = failed_ = close_after_ = true;
    if (status_ == 0) status_ = 499;  // "client closed request" (for logs and metrics)
  }

  bool started() const { return started_; }
  bool streaming() const { return streaming_; }
  bool finished() const { return finished_; }
  bool failed() const { return failed_; }
  int status() const { return status_; }
  bool close_after() const { return close_after_; }
  // Also append every body byte to *out, which must outlive the writer (--debug-log=content). Default: none.
  void set_tee(std::string* out) { tee_ = out; }
  // Bytes of body written (for logs).
  uint64_t body_bytes() const { return body_bytes_; }

 private:
  friend class Connection;
  ResponseWriter(Connection* conn, const HttpRequest& request, bool keep_alive, bool name_server);
  bool raw_write(std::string_view data);
  Headers base_headers(std::string_view content_type) const;

  Connection* conn_;
  bool head_only_;
  int version_minor_;
  bool close_after_;
  bool name_server_;
  bool started_ = false;
  bool streaming_ = false;
  bool chunked_ = false;
  bool finished_ = false;
  bool failed_ = false;
  int status_ = 0;
  uint64_t body_bytes_ = 0;
  std::string* tee_ = nullptr;
};

using Handler = std::function<void(const HttpRequest&, ResponseWriter&)>;

class HttpServer {
 public:
  HttpServer(HttpServerOptions options, Handler handler);
  ~HttpServer();
  HttpServer(const HttpServer&) = delete;
  HttpServer& operator=(const HttpServer&) = delete;

  // Binds, listens and starts the accept thread.
  Status start();
  // The bound port (after start()).
  int port() const { return port_; }

  // Stops accepting and closes idle connections; requests in progress get up to drain_ms to
  // finish, then their sockets are shut down. Joins all threads. Idempotent.
  void stop(int drain_ms = 5000);

  int open_connections() const { return open_.load(); }
  uint64_t rejected_connections() const { return rejected_.load(); }
  bool stopping() const { return stopping_.load(); }

 private:
  friend class Connection;
  struct ConnSlot;
  void accept_loop();
  void reap(bool all);

  HttpServerOptions options_;
  Handler handler_;
  int listen_fd_ = -1;
  int wake_pipe_[2] = {-1, -1};
  int port_ = 0;
  std::thread accept_thread_;
  std::atomic<bool> stopping_{false};
  std::atomic<bool> force_close_{false};
  std::atomic<int> open_{0};
  std::atomic<uint64_t> rejected_{0};
  std::mutex mutex_;
  std::list<std::unique_ptr<ConnSlot>> conns_;
  std::mutex stop_mutex_;
  bool stopped_ = false;
};

// Writes all of data to a non-blocking socket, waiting up to timeout_ms whenever it would block.
bool socket_write_all(int fd, std::string_view data, int timeout_ms);

}  // namespace server
}  // namespace ts
