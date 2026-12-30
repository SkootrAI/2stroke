#include "server/api_server.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <ctime>
#include <fstream>
#include <map>
#include <random>

#include "core/version.h"
#include "core/log.h"
#include "core/sha256.h"
#include "core/timer.h"
#include "engine/reasoning_tracker.h"
#include "server/media.h"
#include "text/chat.h"
#include "text/chat_format.h"

namespace ts {
namespace server {

namespace {

// The engine's Inkling reply ids are the text module's.
static_assert(engine::reply_ids::kEndOfText == text::token::kEndOfText);
static_assert(engine::reply_ids::kMessageModel == text::token::kMessageModel);
static_assert(engine::reply_ids::kContentText == text::token::kContentText);
static_assert(engine::reply_ids::kEndSampling == text::token::kEndSampling);
static_assert(engine::reply_ids::kContentThinking == text::token::kContentThinking);
static_assert(engine::reply_ids::kEndMessage == text::token::kEndMessage);
static_assert(engine::reply_ids::kContentToolError == text::token::kContentToolError);
static_assert(engine::reply_ids::kInvokeToolJson == text::token::kInvokeToolJson);
static_assert(engine::reply_ids::kInvokeToolText == text::token::kInvokeToolText);

const std::string kFingerprint = std::string("2stroke-") + kVersion;

std::string random_suffix(size_t n) {
  static const char kChars[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
  thread_local std::mt19937_64 rng(std::random_device{}() ^ static_cast<uint64_t>(now_ns()));
  std::string out(n, 'x');
  for (char& c : out) c = kChars[rng() % (sizeof(kChars) - 1)];
  return out;
}

uint64_t random_u64() {
  thread_local std::mt19937_64 rng(std::random_device{}() ^ (static_cast<uint64_t>(now_ns()) << 1));
  return rng();
}

int http_status_for(const Status& s) {
  switch (s.code()) {
    case StatusCode::kInvalidArgument:
    case StatusCode::kOutOfRange: return 400;
    case StatusCode::kNotFound: return 404;
    case StatusCode::kResourceExhausted: return 429;
    case StatusCode::kUnavailable: return 503;
    case StatusCode::kUnimplemented: return 400;
    case StatusCode::kDeadlineExceeded: return 504;
    default: return 500;
  }
}

ApiError error_from_status(const Status& s, std::string param = std::string()) {
  ApiError e;
  e.http_status = http_status_for(s);
  e.message = s.message().empty() ? s.to_string() : s.message();
  e.param = std::move(param);
  if (e.http_status == 429) {
    e.type = "rate_limit_error";
    e.code = "rate_limit_exceeded";
  } else if (e.http_status >= 500) {
    e.type = "server_error";
  }
  return e;
}

std::string sse(const json::Value& v) {
  std::string out = "data: ";
  json::serialize_to(v, &out);
  out += "\n\n";
  return out;
}

json::Value bytes_array(std::string_view bytes) {
  json::Value a = json::Value::array();
  for (char c : bytes) a.push_back(static_cast<int>(static_cast<unsigned char>(c)));
  return a;
}

// reasoning_tokens < 0: no completion_tokens_details (the legacy completions endpoint).
json::Value usage_json(const engine::Usage& u, int reasoning_tokens = -1) {
  json::Value v = json::Value::object();
  v.set("prompt_tokens", u.prompt_tokens);
  v.set("completion_tokens", u.completion_tokens);
  v.set("total_tokens", u.prompt_tokens + u.completion_tokens);
  json::Value details = json::Value::object();
  details.set("cached_tokens", u.cached_prompt_tokens);
  v.set("prompt_tokens_details", std::move(details));
  if (reasoning_tokens >= 0) {
    json::Value cd = json::Value::object();
    cd.set("reasoning_tokens", reasoning_tokens);
    v.set("completion_tokens_details", std::move(cd));
  }
  return v;
}

// Waits for the events of one request, watching the client between events.
class EventPump {
 public:
  EventPump(engine::Engine& engine, const engine::RequestHandle& handle, ResponseWriter& writer, Metrics& metrics,
            int poll_ms, int64_t t0_ns, bool sse_keepalive = false)
      : engine_(engine),
        handle_(handle),
        writer_(writer),
        metrics_(metrics),
        poll_ms_(poll_ms),
        t0_(t0_ns),
        last_activity_(t0_ns),
        sse_keepalive_(sse_keepalive) {
    metrics_.stream_started();
  }
  ~EventPump() { metrics_.stream_ended(); }

  // The next event (the caller stops after a terminal one).
  void next(engine::Event* ev) {
    constexpr int64_t kKeepaliveNs = 10000000000LL;  // 10 s SSE heartbeat during long prefills
    for (;;) {
      if (handle_.events->pop(ev, poll_ms_)) {
        if (ev->type == engine::Event::Type::kToken) {
          const int64_t now = now_ns();
          if (last_token_ == 0) {
            metrics_.observe_ttft(static_cast<double>(now - t0_) * 1e-9);
          } else {
            metrics_.observe_inter_token(static_cast<double>(now - last_token_) * 1e-9);
          }
          last_token_ = now;
          last_activity_ = now;
          // Check the client now and then even while tokens flow (writes also detect it).
          if (now - last_check_ > 100000000) watch_client(now);
        }
        return;
      }
      const int64_t now = now_ns();
      watch_client(now);
      if (sse_keepalive_ && !client_gone_ && (now - last_activity_) >= kKeepaliveNs) {
        last_activity_ = now;
        if (!writer_.write(": keepalive\n\n")) on_write_failed();
      }
    }
  }

  // Cancels the request (idempotent); events still arrive until the terminal one.
  void cancel() {
    if (cancelled_) return;
    cancelled_ = true;
    engine_.cancel(handle_.id);
  }
  bool cancelled() const { return cancelled_; }
  bool client_gone() const { return client_gone_; }
  // A write failed: the client is gone.
  void on_write_failed() {
    if (!client_gone_) {
      client_gone_ = true;
      metrics_.count_disconnect();
    }
    cancel();
  }

 private:
  void watch_client(int64_t now) {
    last_check_ = now;
    if (!client_gone_ && writer_.peer_closed()) on_write_failed();
  }

  engine::Engine& engine_;
  const engine::RequestHandle& handle_;
  ResponseWriter& writer_;
  Metrics& metrics_;
  int poll_ms_;
  int64_t t0_;
  int64_t last_token_ = 0;
  int64_t last_check_ = 0;
  int64_t last_activity_ = 0;
  bool sse_keepalive_ = false;
  bool cancelled_ = false;
  bool client_gone_ = false;
};

// Logprob entries of tokens waiting for the text they produced.
struct LogprobEntry {
  engine::TokenId id = 0;
  float logprob = 0;
  std::vector<engine::TokenLogprob> top;
};

}  // namespace

bool secure_equals(const std::string& a, const std::string& b) {
  // Length is not secret (keys have a fixed format); the content comparison is constant time.
  unsigned char diff = a.size() == b.size() ? 0 : 1;
  const size_t n = std::max(a.size(), b.size());
  for (size_t i = 0; i < n; ++i) {
    const unsigned char x = i < a.size() ? static_cast<unsigned char>(a[i]) : 0;
    const unsigned char y = i < b.size() ? static_cast<unsigned char>(b[i]) : 0;
    diff |= static_cast<unsigned char>(x ^ y);
  }
  return diff == 0;
}

Result<std::string> ApiServer::read_api_key_file(const std::string& path) {
  std::ifstream in(path);
  if (!in) return not_found("cannot read API key file %s", path.c_str());
  std::string line;
  std::getline(in, line);
  const char* ws = " \t\r\n";
  const size_t b = line.find_first_not_of(ws);
  if (b == std::string::npos) return invalid_argument("API key file %s is empty", path.c_str());
  line = line.substr(b, line.find_last_not_of(ws) - b + 1);
  for (char c : line) {
    const unsigned char u = static_cast<unsigned char>(c);
    if (u < 0x21 || u > 0x7E) return invalid_argument("API key in %s contains spaces or non-ASCII characters", path.c_str());
  }
  return line;
}

struct ApiServer::Exchange {
  Exchange(const HttpRequest& r, ResponseWriter& writer) : req(r), w(writer) {}
  const HttpRequest& req;
  ResponseWriter& w;
  std::string route = "other";
  std::string request_id;
  int64_t t0 = 0;
};

ApiServer::ApiServer(engine::Engine& engine, const text::Tokenizer& tokenizer, ApiServerOptions options)
    : engine_(engine), tokenizer_(tokenizer), options_(std::move(options)),
      format_(options_.chat_format ? *options_.chat_format : text::inkling_chat_format()) {
  if (!options_.reasoning.effort_rules) options_.reasoning.effort_rules = &format_.effort_rules();
  if (!options_.fetch_image) {
    const int timeout = options_.image_fetch_timeout_ms;
    options_.fetch_image = [timeout](const std::string& url, size_t max_bytes) {
      return http_fetch(url, max_bytes, timeout);
    };
  }
  options_.mapping.vocab_size = engine_.model_info().vocab_size;
  options_.json_limits.max_bytes = options_.http.limits.max_body_bytes;
  created_ = static_cast<int64_t>(std::time(nullptr));
}

ApiServer::~ApiServer() { stop(0); }

Status ApiServer::start() {
  if (http_) return invalid_argument("API server already started");
  http_ = std::make_unique<HttpServer>(options_.http,
                                       [this](const HttpRequest& r, ResponseWriter& w) { handle(r, w); });
  Status s = http_->start();
  if (!s.is_ok()) http_.reset();
  return s;
}

int ApiServer::port() const { return http_ ? http_->port() : 0; }

void ApiServer::stop(int drain_ms) {
  if (http_) http_->stop(drain_ms);
}

int ApiServer::context_cap() const {
  const int model_cap = engine_.model_info().max_context;
  if (options_.max_context > 0 && (model_cap <= 0 || options_.max_context < model_cap)) return options_.max_context;
  return model_cap;
}

std::string resolve_tenant(const HttpRequest& request, const std::string& user, const ApiServerOptions& options) {
  auto scoped = [](const char* kind, const std::string& v) {
    if (v.size() <= 128) return kind + v;
    return std::string(kind) + "#" + Sha256::hex(Sha256::of(v.data(), v.size()));
  };
  if (!options.tenant_header.empty()) {
    std::string name = options.tenant_header;
    for (char& c : name) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    // The header more than once (a client copy forwarded next to the gateway's): which one the gateway
    // set is unknown, so the request gets no tenant (not cached) rather than the first, maybe spoofed, one.
    const std::string* h = nullptr;
    for (const auto& field : request.headers) {
      if (field.first != name) continue;
      if (h) return std::string();
      h = &field.second;
    }
    if (h && !h->empty()) return scoped("h:", *h);
  }
  if (options.tenant_from_user && !user.empty()) return scoped("u:", user);
  return std::string();
}

bool ApiServer::authorized(const HttpRequest& request) const {
  if (options_.api_key.empty()) return true;
  const std::string* h = request.header("authorization");
  if (!h || h->size() < 7 || !iequals(std::string_view(*h).substr(0, 7), "bearer ")) return false;
  std::string token = h->substr(7);
  while (!token.empty() && token.front() == ' ') token.erase(token.begin());
  return secure_equals(token, options_.api_key);
}

void ApiServer::send_json(Exchange& ex, int status, const json::Value& body) {
  ex.w.send(status, "application/json", json::serialize(body), {{"x-request-id", ex.request_id}});
}

void ApiServer::send_error(Exchange& ex, const ApiError& error) {
  Headers extra = {{"x-request-id", ex.request_id}};
  if (error.http_status == 401) extra.emplace_back("WWW-Authenticate", "Bearer");
  if (error.http_status == 429 || error.http_status == 503) extra.emplace_back("Retry-After", "1");
  ex.w.send(error.http_status, "application/json", json::serialize(error_json(error)), extra);
}

void ApiServer::handle(const HttpRequest& request, ResponseWriter& writer) {
  Exchange ex(request, writer);
  ex.t0 = now_ns();
  ex.request_id = random_suffix(24);
  std::string reply;
  const bool record = options_.content_log && request.method == "POST" &&
                      (request.path == "/v1/chat/completions" || request.path == "/v1/completions");
  if (record) writer.set_tee(&reply);
  route(ex);
  if (!writer.started()) {
    ApiError e;
    e.http_status = 500;
    e.type = "server_error";
    e.message = "no response";
    send_error(ex, e);
  }
  if (record) {
    writer.set_tee(nullptr);
    if (writer.status() != 401) options_.content_log->write(ex.request_id, request.path, writer.status(), request.body, reply);
  }
  metrics_.count_http(ex.route, writer.status());
  metrics_.observe_request(static_cast<double>(now_ns() - ex.t0) * 1e-9);
  TS_LOG_REQUEST("http: %s %s -> %d (%.1f ms, %llu bytes)", request.method.c_str(), request.path.c_str(), writer.status(),
               static_cast<double>(now_ns() - ex.t0) * 1e-6, static_cast<unsigned long long>(writer.body_bytes()));
}

void ApiServer::route(Exchange& ex) {
  const std::string& path = ex.req.path;
  const std::string& method = ex.req.method;
  auto method_not_allowed = [&](const char* allow) {
    ApiError e = bad_request("method " + method + " is not allowed on " + path);
    e.http_status = 405;
    ex.w.send(405, "application/json", json::serialize(error_json(e)),
              {{"Allow", allow}, {"x-request-id", ex.request_id}});
  };
  const bool get = method == "GET" || method == "HEAD";

  if ((path == "/" || path == "/index.html") && options_.serve_ui) {
    ex.route = "/";
    if (!get) return method_not_allowed("GET, HEAD");
    static constexpr const char kChatUiHtml[] = R"HTML(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>2stroke Chat</title>
<style>
:root{color-scheme:dark;--bg:#0f1115;--panel:#171a21;--border:#262b36;--text:#e6e9ef;--muted:#8c95a6;--accent:#4f8cff;--user:#1e293b}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.5 -apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif;display:flex;flex-direction:column;height:100vh}
header{display:flex;align-items:center;gap:12px;padding:12px 18px;background:var(--panel);border-bottom:1px solid var(--border)}
header h1{margin:0;font-size:16px;font-weight:600}header .meta{color:var(--muted);font-size:13px}
header .spacer{flex:1}header input{background:var(--bg);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:5px 9px;font-size:13px;width:180px}
button{background:var(--panel);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:6px 12px;cursor:pointer;font-size:13px}
button.primary{background:var(--accent);border-color:var(--accent);color:#fff;font-weight:500}button:disabled{opacity:.5;cursor:default}
#log{flex:1;overflow-y:auto;padding:20px;display:flex;flex-direction:column;gap:14px;max-width:860px;width:100%;margin:0 auto}
.msg{padding:12px 15px;border-radius:10px;word-wrap:break-word;border:1px solid var(--border)}
.msg.user{background:var(--user);align-self:flex-end;max-width:82%;white-space:pre-wrap}.msg.assistant{background:var(--panel);align-self:stretch}
.msg .role{font-size:11px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted);margin-bottom:4px}
.msg .body p{margin:0 0 8px}.msg .body p:last-child{margin-bottom:0}
.msg .body h1,.msg .body h2,.msg .body h3,.msg .body h4{margin:12px 0 6px;line-height:1.3}.msg .body h1{font-size:19px}.msg .body h2{font-size:17px}.msg .body h3{font-size:15.5px}
.msg .body ul,.msg .body ol{margin:4px 0 8px;padding-left:22px}.msg .body li{margin:2px 0}
.msg .body pre{background:var(--bg);border:1px solid var(--border);border-radius:6px;padding:10px 12px;overflow-x:auto;margin:8px 0;white-space:pre}
.msg .body code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:13px;background:var(--bg);padding:1px 5px;border-radius:4px}
.msg .body pre code{background:none;padding:0}.msg .body blockquote{margin:6px 0;padding:4px 12px;border-left:3px solid var(--accent);color:var(--muted)}
.msg .body hr{border:none;border-top:1px solid var(--border);margin:10px 0}
.msg details{margin:6px 0 8px;padding:8px 10px;background:var(--bg);border:1px solid var(--border);border-radius:6px;color:var(--muted);font-size:13px;white-space:pre-wrap}
.msg .stats{margin-top:8px;font-size:11px;color:var(--muted)}
form{display:flex;gap:10px;padding:14px 18px;background:var(--panel);border-top:1px solid var(--border)}
form .wrap{display:flex;gap:10px;max-width:860px;width:100%;margin:0 auto}
textarea{flex:1;background:var(--bg);color:var(--text);border:1px solid var(--border);border-radius:8px;padding:10px 12px;font:inherit;resize:none;min-height:44px;max-height:160px}
</style>
</head>
<body>
<header>
  <h1>2stroke</h1><span class="meta" id="model">loading...</span><span class="spacer"></span>
  <input id="key" type="password" placeholder="API key (optional)" autocomplete="off">
  <button id="clear" type="button">Clear</button>
</header>
<main id="log"></main>
<form id="f"><div class="wrap">
  <textarea id="in" rows="1" placeholder="Send a message... (Enter to send, Shift+Enter for newline)"></textarea>
  <button id="send" class="primary" type="submit">Send</button>
</div></form>
<script>
const log=document.getElementById('log'),inp=document.getElementById('in'),sendBtn=document.getElementById('send'),keyEl=document.getElementById('key'),modelEl=document.getElementById('model');
let modelId='',history=[],busy=false,ctrl=null;
function esc(s){return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');}
function inlineMd(s){
  return esc(s)
    .replace(/`([^`]+)`/g,'<code>$1</code>')
    .replace(/\*\*([^*]+)\*\*/g,'<strong>$1</strong>')
    .replace(/\*([^*\n]+)\*/g,'<em>$1</em>')
    .replace(/\[([^\]]+)\]\((https?:\/\/[^)]+)\)/g,'<a href="$2" target="_blank" rel="noopener" style="color:var(--accent)">$1</a>');
}
function renderMd(src){
  const parts=src.split(/```(?:[a-zA-Z0-9_+-]*)\n?/);
  let html='';
  for(let i=0;i<parts.length;i++){
    if(i%2===1){html+='<pre><code>'+esc(parts[i].replace(/\n$/,''))+'</code></pre>';continue;}
    const lines=parts[i].split('\n');let list='',para=[];
    const flushP=()=>{if(para.length){html+='<p>'+inlineMd(para.join('\n')).replace(/\n/g,'<br>')+'</p>';para=[];}};
    const flushL=()=>{if(list){html+='</'+list+'>';list='';}};
    for(const ln of lines){
      const t=ln.trim();
      if(!t){flushP();flushL();continue;}
      let m;
      if((m=ln.match(/^(#{1,4})\s+(.+)$/))){flushP();flushL();const lv=m[1].length;html+='<h'+lv+'>'+inlineMd(m[2])+'</h'+lv+'>';}
      else if(/^(-{3,}|\*{3,})$/.test(t)){flushP();flushL();html+='<hr>';}
      else if((m=ln.match(/^>\s?(.*)$/))){flushP();flushL();html+='<blockquote>'+inlineMd(m[1])+'</blockquote>';}
      else if((m=ln.match(/^\s*[-*]\s+(.+)$/))){flushP();if(list!=='ul'){flushL();list='ul';html+='<ul>';}html+='<li>'+inlineMd(m[1])+'</li>';}
      else if((m=ln.match(/^\s*\d+\.\s+(.+)$/))){flushP();if(list!=='ol'){flushL();list='ol';html+='<ol>';}html+='<li>'+inlineMd(m[1])+'</li>';}
      else{flushL();para.push(ln);}
    }
    flushP();flushL();
  }
  return html;
}
async function loadModel(){
  try{
    const h=keyEl.value?{Authorization:'Bearer '+keyEl.value}:{};
    const r=await fetch('/v1/models',{headers:h});
    if(!r.ok){modelEl.textContent='auth required? (HTTP '+r.status+')';return;}
    const d=await r.json();modelId=(d.data&&d.data[0]&&d.data[0].id)||'default';modelEl.textContent=modelId;
  }catch(e){modelEl.textContent='disconnected';}
}
loadModel();keyEl.addEventListener('change',loadModel);
document.getElementById('clear').onclick=()=>{if(busy&&ctrl)ctrl.abort();history=[];log.innerHTML='';};
inp.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();document.getElementById('f').requestSubmit();}});
function addMsg(role,text){
  const el=document.createElement('div');el.className='msg '+role;
  const r=document.createElement('div');r.className='role';r.textContent=role;el.appendChild(r);
  const body=document.createElement('div');body.className='body';body.textContent=text||'';el.appendChild(body);
  log.appendChild(el);log.scrollTop=log.scrollHeight;return el;
}
document.getElementById('f').addEventListener('submit',async e=>{
  e.preventDefault();
  if(busy&&ctrl){ctrl.abort();return;}
  const text=inp.value.trim();if(!text)return;
  if(!modelId)await loadModel();
  inp.value='';busy=true;ctrl=new AbortController();sendBtn.textContent='Stop';
  history.push({role:'user',content:text});addMsg('user',text);
  const aEl=addMsg('assistant','');const bodyEl=aEl.querySelector('.body');
  let thinkEl=null,thinkText='',replyText='',t0=performance.now(),tFirst=null,usage=null,stopped=false;
  try{
    const headers={'Content-Type':'application/json'};if(keyEl.value)headers.Authorization='Bearer '+keyEl.value;
    const res=await fetch('/v1/chat/completions',{method:'POST',headers,signal:ctrl.signal,body:JSON.stringify({model:modelId||'default',messages:history,stream:true,stream_options:{include_usage:true}})});
    if(!res.ok){bodyEl.textContent='Error '+res.status+': '+(await res.text());history.pop();return;}
    const rd=res.body.getReader(),dec=new TextDecoder();let buf='';
    while(true){
      const {value,done}=await rd.read();if(done)break;
      buf+=dec.decode(value,{stream:true});const lines=buf.split('\n');buf=lines.pop();
      for(const ln of lines){
        const s=ln.trim();if(!s.startsWith('data: '))continue;
        const p=s.slice(6);if(p==='[DONE]')continue;
        const obj=JSON.parse(p);if(obj.usage)usage=obj.usage;
        const d=obj.choices&&obj.choices[0]&&obj.choices[0].delta;if(!d)continue;
        if((d.content||d.reasoning_content)&&tFirst===null)tFirst=performance.now();
        if(d.reasoning_content){
          if(!thinkEl){thinkEl=document.createElement('details');thinkEl.innerHTML='<summary>Reasoning</summary><div class="rt"></div>';aEl.insertBefore(thinkEl,bodyEl);}
          thinkText+=d.reasoning_content;thinkEl.querySelector('.rt').textContent=thinkText;
        }
        if(d.content){replyText+=d.content;bodyEl.innerHTML=renderMd(replyText);}
        log.scrollTop=log.scrollHeight;
      }
    }
  }catch(err){if(err.name==='AbortError')stopped=true;else{bodyEl.textContent='Request failed: '+err;history.pop();}}
  finally{
    if(replyText)history.push({role:'assistant',content:replyText});
    const dt=(performance.now()-t0)/1000,ttft=tFirst?(tFirst-t0).toFixed(0)+' ms':'-';
    const st=document.createElement('div');st.className='stats';
    const ctok=usage&&usage.completion_tokens?usage.completion_tokens:0;
    const decS=tFirst?Math.max(0.001,(performance.now()-tFirst)/1000):dt;
    st.textContent=stopped?'stopped':(ctok?`${ctok} tokens | ${(ctok/decS).toFixed(1)} tok/s | TTFT ${ttft}`:`done in ${dt.toFixed(2)}s`);
    if(replyText||stopped)aEl.appendChild(st);
    busy=false;ctrl=null;sendBtn.textContent='Send';inp.focus();
  }
});
</script>
</body>
</html>
)HTML";
    ex.w.send(200, "text/html; charset=utf-8", kChatUiHtml, {{"x-request-id", ex.request_id}});
    return;
  }

  if (path == "/health" || path == "/v1/health") {
    ex.route = "/health";
    if (!get) return method_not_allowed("GET, HEAD");
    const bool down = http_ && http_->stopping();
    json::Value v = json::Value::object();
    v.set("status", down ? "shutting_down" : "ok");
    return send_json(ex, down ? 503 : 200, v);
  }
  if (path == "/metrics") {
    ex.route = "/metrics";
    if (!get) return method_not_allowed("GET, HEAD");
    if (options_.metrics_require_auth && !authorized(ex.req)) {
      ApiError e = bad_request("missing or invalid API key", "", "invalid_api_key");
      e.http_status = 401;
      return send_error(ex, e);
    }
    return handle_metrics(ex);
  }
  const bool v1 = path.compare(0, 4, "/v1/") == 0;
  if (v1 && !authorized(ex.req)) {
    ex.route = "unauthorized";
    ApiError e = bad_request("Incorrect or missing API key. Send it as 'Authorization: Bearer <key>'.", "",
                             "invalid_api_key");
    e.http_status = 401;
    return send_error(ex, e);
  }
  if (path == "/v1/models" || path.compare(0, 11, "/v1/models/") == 0) {
    ex.route = "/v1/models";
    if (!get) return method_not_allowed("GET, HEAD");
    return handle_models(ex, path.size() > 11 ? path.substr(11) : std::string());
  }
  if (path == "/v1/chat/completions") {
    ex.route = "/v1/chat/completions";
    if (method != "POST") return method_not_allowed("POST");
    return handle_chat(ex);
  }
  if (path == "/v1/completions") {
    ex.route = "/v1/completions";
    if (method != "POST") return method_not_allowed("POST");
    return handle_completions(ex);
  }
  ApiError e = bad_request("unknown endpoint " + path);
  e.http_status = 404;
  e.code = "unknown_url";
  send_error(ex, e);
}

void ApiServer::handle_models(Exchange& ex, const std::string& id) {
  const engine::ModelInfo& info = engine_.model_info();
  std::vector<std::string> names = {info.id};
  for (const std::string& a : options_.model_aliases) names.push_back(a);
  auto model = [&](const std::string& name) {
    json::Value m = json::Value::object();
    m.set("id", name);
    m.set("object", "model");
    m.set("created", created_);
    m.set("owned_by", "2stroke");
    m.set("max_model_len", context_cap());
    return m;
  };
  if (!id.empty()) {
    for (const std::string& n : names)
      if (n == id) return send_json(ex, 200, model(n));
    ApiError e = bad_request("The model '" + id + "' does not exist", "model", "model_not_found");
    e.http_status = 404;
    return send_error(ex, e);
  }
  json::Value data = json::Value::array();
  for (const std::string& n : names) data.push_back(model(n));
  json::Value out = json::Value::object();
  out.set("object", "list");
  out.set("data", std::move(data));
  send_json(ex, 200, out);
}

void ApiServer::handle_metrics(Exchange& ex) {
  const engine::EngineStats s = engine_.stats();
  GaugeValues g;
  g.queued_requests = s.queued_requests;
  g.active_requests = s.active_requests;
  g.open_connections = http_ ? http_->open_connections() : 0;
  g.streams_in_flight = metrics_.streams_in_flight();
  g.decode_tokens_per_s = s.decode_tokens_per_s;
  g.prefill_tokens_per_s = s.prefill_tokens_per_s;
  g.kv_blocks_used = s.kv_blocks_used;
  g.kv_blocks_total = s.kv_blocks_total;
  g.reasoning_forced_closes = s.reasoning_forced_closes;
  g.reasoning_tokens = s.reasoning_tokens;
  g.spec_rounds_skipped_reasoning = s.spec_rounds_skipped_reasoning;
  if (options_.http.name_server) g.version = kVersion;
  ex.w.send(200, "text/plain; version=0.0.4; charset=utf-8", metrics_.render(g));
}

bool ApiServer::parse_body(Exchange& ex, json::Value* out) {
  if (const std::string* ct = ex.req.header("content-type")) {
    // Accept application/json with parameters; reject other media types.
    std::string type = ct->substr(0, ct->find(';'));
    while (!type.empty() && (type.back() == ' ' || type.back() == '\t')) type.pop_back();
    if (!iequals(type, "application/json")) {
      ApiError e = bad_request("Content-Type must be application/json");
      e.http_status = 415;
      send_error(ex, e);
      return false;
    }
  }
  if (ex.req.body.empty()) {
    send_error(ex, bad_request("the request body is empty; expected a JSON object"));
    return false;
  }
  auto parsed = json::parse(ex.req.body, options_.json_limits);
  if (!parsed.is_ok()) {
    ApiError e = bad_request("invalid JSON body: " + parsed.status().message());
    if (parsed.status().code() == StatusCode::kResourceExhausted) e.http_status = 413;
    send_error(ex, e);
    return false;
  }
  *out = std::move(parsed).value();
  return true;
}

bool ApiServer::check_model(Exchange& ex, const std::string& model) {
  if (options_.accept_any_model || model == engine_.model_info().id) return true;
  for (const std::string& a : options_.model_aliases)
    if (a == model) return true;
  ApiError e = bad_request("The model '" + model + "' does not exist", "model", "model_not_found");
  e.http_status = 404;
  send_error(ex, e);
  return false;
}

bool ApiServer::load_images(Exchange& ex, const std::vector<ImageRef>& refs, std::vector<text::Message>* messages,
                            std::vector<vision::Image>* images) {
  if (!refs.empty() && !engine_.model_info().supports_images) {
    send_error(ex, bad_request("this model does not accept images", refs[0].param));
    return false;
  }
  const size_t max_bytes = std::max<size_t>(options_.image_limits.max_encoded_bytes, options_.video_limits.max_input_bytes);
  const int cap = context_cap();
  int64_t tokens_left = cap > 0 ? cap : INT64_MAX;
  std::vector<int> frame_counts(refs.size(), 1);
  for (size_t ri = 0; ri < refs.size(); ++ri) {
    const ImageRef& ref = refs[ri];
    std::string bytes;
    if (ref.url.size() >= 5 && iequals(std::string_view(ref.url).substr(0, 5), "data:")) {
      auto d = parse_data_url(ref.url, max_bytes);
      if (!d.is_ok()) {
        send_error(ex, bad_request("invalid media data URL: " + d.status().message(), ref.param));
        return false;
      }
      if (!d->media_type.empty()) {
        const bool ok_img = !ref.is_video && d->media_type.compare(0, 6, "image/") == 0;
        const bool ok_vid = ref.is_video && d->media_type.compare(0, 6, "video/") == 0;
        if (!ok_img && !ok_vid) {
          send_error(ex, bad_request(std::string("data URL media type must be ") + (ref.is_video ? "video/*" : "image/*") +
                                         ", got " + d->media_type,
                                     ref.param));
          return false;
        }
      }
      bytes = std::move(d->data);
    } else if (!options_.allow_image_urls) {
      send_error(ex, bad_request("remote media URLs are disabled on this server; send data: URLs", ref.param));
      return false;
    } else {
      auto f = options_.fetch_image(ref.url, max_bytes);
      if (!f.is_ok()) {
        send_error(ex, bad_request("cannot fetch media: " + f.status().message(), ref.param));
        return false;
      }
      bytes = std::move(f).value();
    }
    if (ref.is_video) {
      vision::VideoDecodeLimits vlim = options_.video_limits;
      vlim.fps = ref.fps;
      vlim.max_frames = ref.max_frames;
      vlim.frame_limits = options_.image_limits;
      auto frames = vision::decode_video(
          Span<const uint8_t>(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size()), options_.video_decoder,
          vlim);
      if (!frames.is_ok()) {
        send_error(ex, bad_request("cannot decode video: " + frames.status().message(), ref.param));
        return false;
      }
      frame_counts[ri] = static_cast<int>(frames->size());
      for (vision::Image& img : *frames) {
        tokens_left -= format_.image_token_count(img.width, img.height);
        if (tokens_left < 0) {
          send_error(ex, bad_request("the video frames need more tokens than the context length of " + std::to_string(cap),
                                     ref.param, "context_length_exceeded"));
          return false;
        }
        images->push_back(std::move(img));
      }
      continue;
    }
    vision::ImageLimits lim = options_.image_limits;
    constexpr uint64_t kPixelsPerToken = 40 * 40;
    if (cap > 0) lim.max_pixels = std::min<uint64_t>(lim.max_pixels, static_cast<uint64_t>(tokens_left) * kPixelsPerToken);
    auto img = vision::decode(Span<const uint8_t>(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size()), lim);
    if (!img.is_ok()) {
      send_error(ex, bad_request("cannot decode image: " + img.status().message() +
                                     (lim.max_pixels < options_.image_limits.max_pixels ? " (the images must fit the context)" : ""),
                                 ref.param));
      return false;
    }
    tokens_left -= format_.image_token_count(img->width, img->height);
    if (tokens_left < 0) {
      send_error(ex, bad_request("the images need more tokens than the context length of " + std::to_string(cap), ref.param,
                                 "context_length_exceeded"));
      return false;
    }
    images->push_back(std::move(img).value());
  }
  if (messages && std::any_of(frame_counts.begin(), frame_counts.end(), [](int c) { return c != 1; })) {
    int next_img = 0;
    for (text::Message& m : *messages) {
      if (!m.content_is_parts) continue;
      std::vector<text::ContentPart> expanded;
      expanded.reserve(m.parts.size());
      for (const text::ContentPart& p : m.parts) {
        if (p.type != text::ContentPart::Type::kImage) {
          expanded.push_back(p);
          continue;
        }
        const int cnt = (p.image_index >= 0 && static_cast<size_t>(p.image_index) < frame_counts.size())
                            ? frame_counts[static_cast<size_t>(p.image_index)]
                            : 1;
        for (int k = 0; k < cnt; ++k) {
          text::ContentPart fp = p;
          fp.image_index = next_img++;
          expanded.push_back(std::move(fp));
        }
      }
      m.parts = std::move(expanded);
    }
  }
  return true;
}

// ---- generation sessions ------------------------------------------------------------------------

namespace {

std::string finish_reason_wire(engine::FinishReason r, bool stopped_by_string, bool tool_calls) {
  if (stopped_by_string) return "stop";
  switch (r) {
    case engine::FinishReason::kStop: return tool_calls ? "tool_calls" : "stop";
    case engine::FinishReason::kLength:
    case engine::FinishReason::kContextLimit: return "length";
    case engine::FinishReason::kCancelled: return "cancelled";
  }
  return "stop";
}

}  // namespace

void ApiServer::handle_chat(Exchange& ex) {
  json::Value body;
  if (!parse_body(ex, &body)) return;
  ChatRequest req;
  ApiError err;
  if (!parse_chat_request(body, options_.mapping, options_.reasoning, &req, &err)) return send_error(ex, err);
  if (!check_model(ex, req.model)) return;

  std::vector<vision::Image> images;
  if (!load_images(ex, req.images, &req.messages, &images)) return;
  for (const vision::Image& img : images) req.render.image_token_counts.push_back(format_.image_token_count(img.width, img.height));
  static const std::vector<text::ToolDef> kNoTools;
  const int cap = context_cap();
  engine::Request er;
  BudgetPlan plan;
  engine::ReplyStart start = engine::ReplyStart::kFormat;
  for (bool again = true; again;) {
    again = false;
    auto prompt = format_.render(req.messages, req.tools_disabled ? kNoTools : req.tools, req.render, tokenizer_);
    if (!prompt.is_ok()) return send_error(ex, error_from_status(prompt.status(), "messages"));

    const int prompt_len = static_cast<int>(prompt->ids.size());
    if (cap > 0 && prompt_len >= cap) {
      return send_error(ex, bad_request("This model's maximum context length is " + std::to_string(cap) +
                                            " tokens. However, your messages resulted in " + std::to_string(prompt_len) +
                                            " tokens.",
                                        "messages", "context_length_exceeded"));
    }
    er.prompt = std::move(prompt->ids);
    start = prompt->start;
    er.stable_prefix = static_cast<int>(prompt->stable_prefix);
    er.sampling = req.sampling.params;
    int default_max = 0;
    if (!req.sampling.max_tokens_given) {
      int room = cap > 0 ? cap - prompt_len : 4096;
      if (options_.default_max_tokens > 0) room = std::min(room, options_.default_max_tokens);
      default_max = std::max(1, room);
      er.sampling.max_tokens = default_max;
    }
    // The reasoning budget against the output limit and the context.
    if (!plan_reasoning_budget(req.reasoning, options_.reasoning,
                               req.sampling.max_tokens_given ? req.sampling.params.max_tokens : 0,
                               cap > 0 ? cap - prompt_len : 0, default_max, &plan, &err,
                               engine_.model_info().reply.framing_tokens))
      return send_error(ex, err);
    if (plan.ban_only && req.render.thinking && format_.prompt_switches_thinking()) {
      // No room for any thinking, and this model's off is in the prompt: render again as an off request.
      req.render.thinking = false;
      req.reasoning.spec.mode = engine::ReasoningSpec::Mode::kHardOff;
      again = true;
    }
  }
  er.images = std::move(images);
  er.sampling.max_tokens = plan.max_tokens;
  er.reasoning = req.reasoning.spec;
  er.reasoning.budget_tokens = plan.budget;
  er.reasoning.chat = true;
  er.reasoning.start = start;
  if (plan.ban_only) er.reasoning.mode = engine::ReasoningSpec::Mode::kHardOff;
  if (options_.sampling_defaults.set)
    apply_sampling_defaults(req.sampling, er.reasoning.mode == engine::ReasoningSpec::Mode::kOn
                                              ? options_.sampling_defaults.thinking
                                              : options_.sampling_defaults.plain,
                            &er.sampling);
  if (!req.tools_disabled && (er.reasoning.mode == engine::ReasoningSpec::Mode::kHardOff || er.reasoning.budget_tokens > 0)) {
    for (const text::ToolDef& t : req.tools) er.reasoning.tool_names.push_back(format_.tool_name_ids(tokenizer_, t.name));
  }
  for (const std::string& w : req.reasoning.warnings) TS_LOG_REQUEST("%s: %s", ex.request_id.c_str(), w.c_str());
  TS_LOG_REQUEST("%s: %s", ex.request_id.c_str(), reasoning_log_line(req.reasoning, plan).c_str());
  const char* reasoning_mode = engine::reasoning_mode_name(er.reasoning.mode);
  const bool reasoning_budget = er.reasoning.budget_tokens > 0;
  const bool include_reasoning = er.reasoning.include && er.reasoning.mode != engine::ReasoningSpec::Mode::kHardOff;
  er.constraint = req.constraint;
  er.max_context = options_.max_context;
  er.tenant = resolve_tenant(ex.req, req.user, options_);
  er.tag = ex.request_id;
  auto submitted = engine_.submit(std::move(er));
  if (!submitted.is_ok()) return send_error(ex, error_from_status(submitted.status()));
  const engine::RequestHandle handle = submitted.value();
  metrics_.count_reasoning(reasoning_mode, reasoning_budget);

  const std::string id = "chatcmpl-" + ex.request_id;
  const int64_t created = static_cast<int64_t>(std::time(nullptr));
  const bool stream = req.stream;
  const bool want_logprobs = req.sampling.params.logprobs;
  const int top_n = req.sampling.params.top_logprobs;

  // Streaming helpers.
  auto chunk = [&](json::Value delta, json::Value logprobs, json::Value finish) {
    json::Value c = json::Value::object();
    c.set("id", id);
    c.set("object", "chat.completion.chunk");
    c.set("created", created);
    c.set("model", req.model);
    c.set("system_fingerprint", kFingerprint);
    json::Value choice = json::Value::object();
    choice.set("index", 0);
    choice.set("delta", std::move(delta));
    choice.set("logprobs", std::move(logprobs));
    choice.set("finish_reason", std::move(finish));
    json::Value choices = json::Value::array();
    choices.push_back(std::move(choice));
    c.set("choices", std::move(choices));
    if (req.include_usage) c.set("usage", nullptr);
    return c;
  };

  EventPump pump(engine_, handle, ex.w, metrics_, options_.event_poll_ms, ex.t0, stream);
  auto emit = [&](const std::string& data) {
    if (pump.client_gone()) return;
    if (!ex.w.write(data)) pump.on_write_failed();
  };

  if (stream) {
    if (!ex.w.begin_stream(200, "text/event-stream",
                           {{"Cache-Control", "no-cache"}, {"X-Accel-Buffering", "no"}, {"x-request-id", ex.request_id}})) {
      pump.on_write_failed();
    }
    json::Value d = json::Value::object();
    d.set("role", "assistant");
    d.set("content", "");
    emit(sse(chunk(std::move(d), nullptr, nullptr)));
  }

  text::ParseOptions popts;
  popts.tool_id_seed = random_u64();
  popts.include_reasoning = include_reasoning;
  popts.start = start;
  // Counts thinking-body tokens for usage, with the engine's own FSM on the delivered ids. It
  // sees every id, also with reasoning excluded. It only counts here: the engine steers.
  engine::ReasoningTracker thinking(engine_.model_info().reply, start);
  const std::unique_ptr<text::ReplyParser> parser = format_.make_parser(tokenizer_, popts);
  text::StopStringMatcher matcher(req.sampling.stop);
  bool stopped_by_string = false;

  // Accumulated (non-streaming) result.
  std::string content, reasoning;
  struct Call {
    std::string id, name, args;
    bool done = false;        // kToolCallEnd seen
    bool incomplete = false;  // cut off or invalid: not a real call
  };
  std::map<int, Call> calls;
  json::Value all_logprobs = json::Value::array();
  std::vector<LogprobEntry> pending_lp;

  auto logprob_entry = [&](engine::TokenId tok, float lp) {
    const std::string_view bytes = tokenizer_.token_bytes(tok);
    json::Value e = json::Value::object();
    e.set("token", json::sanitize_utf8(bytes));
    e.set("logprob", static_cast<double>(lp));
    e.set("bytes", bytes_array(bytes));
    return e;
  };
  auto take_logprobs = [&]() -> json::Value {
    json::Value list = json::Value::array();
    for (const LogprobEntry& p : pending_lp) {
      json::Value e = logprob_entry(p.id, p.logprob);
      json::Value top = json::Value::array();
      for (int k = 0; k < top_n && k < static_cast<int>(p.top.size()); ++k)
        top.push_back(logprob_entry(p.top[static_cast<size_t>(k)].id, p.top[static_cast<size_t>(k)].logprob));
      e.set("top_logprobs", std::move(top));
      list.push_back(std::move(e));
    }
    pending_lp.clear();
    return list;
  };

  auto emit_content = [&](const std::string& text) {
    if (text.empty()) return;
    json::Value lp;  // null
    if (want_logprobs) {
      json::Value list = take_logprobs();
      if (stream) {
        lp = json::Value::object();
        lp.set("content", std::move(list));
      } else {
        for (json::Value& e : list.as_array()) all_logprobs.push_back(std::move(e));
      }
    }
    if (stream) {
      json::Value d = json::Value::object();
      d.set("content", text);
      emit(sse(chunk(std::move(d), std::move(lp), nullptr)));
    } else {
      content += text;
    }
  };

  auto handle_deltas = [&](std::vector<text::ChatDelta> deltas) {
    for (text::ChatDelta& d : deltas) {
      if (stopped_by_string) return;
      switch (d.kind) {
        case text::ChatDelta::Kind::kContent: {
          auto out = matcher.push(d.text);
          emit_content(out.text);
          if (out.stopped) {
            stopped_by_string = true;
            pump.cancel();
          }
          break;
        }
        case text::ChatDelta::Kind::kReasoning: {
          if (d.text.empty()) break;
          pending_lp.clear();  // reasoning tokens are not reported in logprobs.content
          if (stream) {
            json::Value dv = json::Value::object();
            dv.set("reasoning_content", d.text);
            emit(sse(chunk(std::move(dv), nullptr, nullptr)));
          } else {
            reasoning += d.text;
          }
          break;
        }
        case text::ChatDelta::Kind::kToolCallBegin:
        case text::ChatDelta::Kind::kToolCallArgs:
        case text::ChatDelta::Kind::kToolCallEnd: {
          pending_lp.clear();
          Call& c = calls[d.tool_index];
          json::Value tc = json::Value::object();
          tc.set("index", d.tool_index);
          if (d.kind == text::ChatDelta::Kind::kToolCallBegin) {
            c.id = d.tool_id;
            c.name = d.tool_name;
            tc.set("id", d.tool_id);
            tc.set("type", "function");
            json::Value fn = json::Value::object();
            fn.set("name", d.tool_name);
            fn.set("arguments", "");
            tc.set("function", std::move(fn));
          } else if (d.kind == text::ChatDelta::Kind::kToolCallArgs) {
            c.args += d.text;
            if (d.text.empty()) break;
            json::Value fn = json::Value::object();
            fn.set("arguments", d.text);
            tc.set("function", std::move(fn));
          } else {
            c.done = true;
            c.incomplete = d.incomplete;
            break;  // nothing to send: the arguments are complete
          }
          if (stream) {
            json::Value tcs = json::Value::array();
            tcs.push_back(std::move(tc));
            json::Value dv = json::Value::object();
            dv.set("tool_calls", std::move(tcs));
            emit(sse(chunk(std::move(dv), nullptr, nullptr)));
          }
          break;
        }
      }
    }
  };

  engine::Event ev;
  for (;;) {
    pump.next(&ev);
    if (ev.type == engine::Event::Type::kToken) {
      const bool special = format_.is_markup(tokenizer_, ev.token);
      (void)thinking.advance(ev.token);
      const bool thinking_token = thinking.last_was_body();
      if (stopped_by_string || pump.client_gone()) continue;
      // An excluded thinking token sends no reasoning delta, which is what clears pending_lp: skip it here.
      if (want_logprobs && !special && (include_reasoning || !thinking_token))
        pending_lp.push_back({ev.token, ev.logprob, ev.top_logprobs});
      handle_deltas(parser->feed(ev.token));
      continue;
    }
    break;  // terminal
  }

  // Only complete calls count (an incomplete one was streamed, but is not a call).
  auto complete_calls = [&] {
    size_t n = 0;
    for (const auto& kv : calls) n += kv.second.done && !kv.second.incomplete;
    return n;
  };
  if (ev.type == engine::Event::Type::kFinished && !pump.client_gone() &&
      (ev.finish_reason != engine::FinishReason::kCancelled || stopped_by_string)) {
    if (!stopped_by_string) {
      handle_deltas(parser->finish());
      if (!stopped_by_string) emit_content(matcher.flush());
    }
    const bool any_calls = complete_calls() > 0;
    const std::string reason = finish_reason_wire(ev.finish_reason, stopped_by_string, any_calls);
    metrics_.count_finish(reason);
    metrics_.add_tokens(static_cast<uint64_t>(ev.usage.prompt_tokens), static_cast<uint64_t>(ev.usage.completion_tokens));
    if (stream) {
      emit(sse(chunk(json::Value::object(), nullptr, reason)));
      if (req.include_usage) {
        json::Value u = json::Value::object();
        u.set("id", id);
        u.set("object", "chat.completion.chunk");
        u.set("created", created);
        u.set("model", req.model);
        u.set("system_fingerprint", kFingerprint);
        u.set("choices", json::Value::array());
        u.set("usage", usage_json(ev.usage, thinking.body_tokens()));
        emit(sse(u));
      }
      emit("data: [DONE]\n\n");
      if (!pump.client_gone()) ex.w.end_stream();
    } else {
      json::Value msg = json::Value::object();
      msg.set("role", "assistant");
      msg.set("content", content.empty() && any_calls ? json::Value() : json::Value(content));
      if (!reasoning.empty()) msg.set("reasoning_content", reasoning);
      if (any_calls) {
        json::Value tcs = json::Value::array();
        for (auto& kv : calls) {
          if (!kv.second.done || kv.second.incomplete) continue;
          json::Value tc = json::Value::object();
          tc.set("id", kv.second.id);
          tc.set("type", "function");
          json::Value fn = json::Value::object();
          fn.set("name", kv.second.name);
          fn.set("arguments", kv.second.args);
          tc.set("function", std::move(fn));
          tcs.push_back(std::move(tc));
        }
        msg.set("tool_calls", std::move(tcs));
      }
      json::Value choice = json::Value::object();
      choice.set("index", 0);
      choice.set("message", std::move(msg));
      if (want_logprobs) {
        json::Value lp = json::Value::object();
        lp.set("content", std::move(all_logprobs));
        choice.set("logprobs", std::move(lp));
      } else {
        choice.set("logprobs", nullptr);
      }
      choice.set("finish_reason", reason);
      json::Value choices = json::Value::array();
      choices.push_back(std::move(choice));
      json::Value out = json::Value::object();
      out.set("id", id);
      out.set("object", "chat.completion");
      out.set("created", created);
      out.set("model", req.model);
      out.set("system_fingerprint", kFingerprint);
      out.set("choices", std::move(choices));
      out.set("usage", usage_json(ev.usage, thinking.body_tokens()));
      send_json(ex, 200, out);
    }
    return;
  }

  // Error, cancellation by shutdown, or the client went away.
  if (pump.client_gone()) {
    metrics_.count_finish("cancelled");
    metrics_.add_tokens(static_cast<uint64_t>(ev.usage.prompt_tokens), static_cast<uint64_t>(ev.usage.completion_tokens));
    if (!ex.w.started()) ex.w.abandon();
    return;
  }
  ApiError e;
  e.type = "server_error";
  if (ev.type == engine::Event::Type::kError) {
    metrics_.count_finish("error");
    e.http_status = 500;
    e.message = "generation failed: " + ev.error.to_string();
  } else {
    metrics_.count_finish("cancelled");
    e.http_status = 503;
    e.message = "the request was cancelled (server shutting down)";
  }
  if (stream) {
    emit(sse(error_json(e)));
    emit("data: [DONE]\n\n");
    if (!pump.client_gone()) ex.w.end_stream();
  } else {
    send_error(ex, e);
  }
}

void ApiServer::handle_completions(Exchange& ex) {
  json::Value body;
  if (!parse_body(ex, &body)) return;
  CompletionRequest req;
  ApiError err;
  if (!parse_completion_request(body, options_.mapping, &req, &err)) return send_error(ex, err);
  if (!check_model(ex, req.model)) return;
  // No chat template here, so reasoning fields have nothing to act on.
  static std::atomic<bool> reasoning_logged{false};
  if (has_reasoning_fields(body) && !reasoning_logged.exchange(true))
    TS_LOG_INFO("/v1/completions ignores reasoning fields (reasoning_effort, thinking, ...); logged once");

  std::vector<engine::TokenId> prompt;
  std::string prompt_text = req.prompt_text;
  if (req.prompt_is_tokens) {
    prompt = req.prompt_tokens;
    if (req.echo) prompt_text = tokenizer_.decode(Span<const engine::TokenId>(prompt));
  } else {
    // The caller writes the whole prompt, so control tokens in it are honoured.
    prompt = tokenizer_.encode(req.prompt_text, text::EncodeOptions{true});
  }
  if (prompt.empty()) return send_error(ex, bad_request("the prompt is empty after tokenization", "prompt"));
  const int cap = context_cap();
  const int prompt_len = static_cast<int>(prompt.size());
  if (cap > 0 && prompt_len >= cap) {
    return send_error(ex, bad_request("This model's maximum context length is " + std::to_string(cap) +
                                          " tokens. However, your prompt resulted in " + std::to_string(prompt_len) +
                                          " tokens.",
                                      "prompt", "context_length_exceeded"));
  }
  const std::vector<engine::TokenId> prompt_ids_copy = (req.echo && req.logprobs >= 0) ? prompt : std::vector<engine::TokenId>{};
  const bool echo_prompt_lp = req.echo && req.logprobs >= 0 && req.sampling.params.max_tokens == 0;
  engine::Request er;
  er.prompt = std::move(prompt);
  er.sampling = req.sampling.params;
  if (echo_prompt_lp) er.sampling.echo_prompt_logprobs = true;
  if (options_.sampling_defaults.set) apply_sampling_defaults(req.sampling, options_.sampling_defaults.thinking, &er.sampling);
  er.max_context = options_.max_context;
  er.tenant = resolve_tenant(ex.req, req.user, options_);
  er.tag = ex.request_id;
  auto submitted = engine_.submit(std::move(er));
  if (!submitted.is_ok()) return send_error(ex, error_from_status(submitted.status()));
  const engine::RequestHandle handle = submitted.value();

  const std::string id = "cmpl-" + ex.request_id;
  const int64_t created = static_cast<int64_t>(std::time(nullptr));
  const bool stream = req.stream;
  const bool want_logprobs = req.logprobs >= 0;

  EventPump pump(engine_, handle, ex.w, metrics_, options_.event_poll_ms, ex.t0, stream);
  auto emit = [&](const std::string& data) {
    if (pump.client_gone()) return;
    if (!ex.w.write(data)) pump.on_write_failed();
  };
  auto chunk = [&](const std::string& text, json::Value logprobs, json::Value finish) {
    json::Value c = json::Value::object();
    c.set("id", id);
    c.set("object", "text_completion");
    c.set("created", created);
    c.set("model", req.model);
    c.set("system_fingerprint", kFingerprint);
    json::Value choice = json::Value::object();
    choice.set("text", text);
    choice.set("index", 0);
    choice.set("logprobs", std::move(logprobs));
    choice.set("finish_reason", std::move(finish));
    json::Value choices = json::Value::array();
    choices.push_back(std::move(choice));
    c.set("choices", std::move(choices));
    if (req.include_usage) c.set("usage", nullptr);
    return c;
  };
  if (stream) {
    if (!ex.w.begin_stream(200, "text/event-stream",
                           {{"Cache-Control", "no-cache"}, {"X-Accel-Buffering", "no"}, {"x-request-id", ex.request_id}})) {
      pump.on_write_failed();
    }
  }

  text::DecodeOptions dopts;
  dopts.skip_special = true;
  text::StreamingDecoder decoder(tokenizer_, dopts);
  text::StopStringMatcher matcher(req.sampling.stop);
  bool stopped_by_string = false;
  std::string full_text;
  size_t text_offset = 0;
  std::vector<LogprobEntry> pending_lp;
  // Legacy logprobs accumulate in four parallel arrays.
  json::Value lp_tokens = json::Value::array(), lp_values = json::Value::array(), lp_top = json::Value::array(),
              lp_offsets = json::Value::array();

  auto legacy_logprobs = [&](size_t offset, json::Value* tokens, json::Value* values, json::Value* top,
                             json::Value* offsets) {
    for (const LogprobEntry& p : pending_lp) {
      tokens->push_back(json::sanitize_utf8(tokenizer_.token_bytes(p.id)));
      values->push_back(static_cast<double>(p.logprob));
      json::Value t = json::Value::object();
      for (int k = 0; k < req.logprobs && k < static_cast<int>(p.top.size()); ++k) {
        const auto& alt = p.top[static_cast<size_t>(k)];
        const std::string key = json::sanitize_utf8(tokenizer_.token_bytes(alt.id));
        if (!t.find(key)) t.set(key, static_cast<double>(alt.logprob));
      }
      top->push_back(std::move(t));
      offsets->push_back(static_cast<uint64_t>(offset));
    }
    pending_lp.clear();
  };

  auto emit_text = [&](const std::string& text) {
    if (text.empty()) return;
    if (stream) {
      json::Value lp;
      if (want_logprobs) {
        json::Value t = json::Value::array(), v = json::Value::array(), tp = json::Value::array(),
                    o = json::Value::array();
        legacy_logprobs(text_offset, &t, &v, &tp, &o);
        lp = json::Value::object();
        lp.set("tokens", std::move(t));
        lp.set("token_logprobs", std::move(v));
        lp.set("top_logprobs", std::move(tp));
        lp.set("text_offset", std::move(o));
      }
      emit(sse(chunk(text, std::move(lp), nullptr)));
    } else {
      if (want_logprobs) legacy_logprobs(full_text.size(), &lp_tokens, &lp_values, &lp_top, &lp_offsets);
      full_text += text;
    }
    text_offset += text.size();
  };

  if (req.echo) emit_text(prompt_text);

  engine::Event ev;
  for (;;) {
    pump.next(&ev);
    if (ev.type != engine::Event::Type::kToken) break;
    if (stopped_by_string || pump.client_gone()) continue;
    if (want_logprobs && !tokenizer_.is_special(ev.token)) pending_lp.push_back({ev.token, ev.logprob, ev.top_logprobs});
    auto out = matcher.push(decoder.push(ev.token));
    emit_text(out.text);
    if (out.stopped) {
      stopped_by_string = true;
      pump.cancel();
    }
  }

  if (ev.type == engine::Event::Type::kFinished && !pump.client_gone() &&
      (ev.finish_reason != engine::FinishReason::kCancelled || stopped_by_string)) {
    if (!stopped_by_string) {
      auto out = matcher.push(decoder.flush());
      emit_text(out.text);
      if (!out.stopped) emit_text(matcher.flush());
      stopped_by_string = out.stopped;
    }
    const std::string reason = finish_reason_wire(ev.finish_reason, stopped_by_string, false);
    metrics_.count_finish(reason);
    metrics_.add_tokens(static_cast<uint64_t>(ev.usage.prompt_tokens), static_cast<uint64_t>(ev.usage.completion_tokens));
    if (stream) {
      emit(sse(chunk("", nullptr, reason)));
      if (req.include_usage) {
        json::Value u = json::Value::object();
        u.set("id", id);
        u.set("object", "text_completion");
        u.set("created", created);
        u.set("model", req.model);
        u.set("system_fingerprint", kFingerprint);
        u.set("choices", json::Value::array());
        u.set("usage", usage_json(ev.usage));
        emit(sse(u));
      }
      emit("data: [DONE]\n\n");
      if (!pump.client_gone()) ex.w.end_stream();
    } else {
      json::Value lp;
      if (want_logprobs) {
        lp = json::Value::object();
        if (echo_prompt_lp && !prompt_ids_copy.empty()) {
          json::Value p_tokens = json::Value::array();
          json::Value p_token_ids = json::Value::array();
          json::Value p_values = json::Value::array();
          json::Value p_top = json::Value::array();
          json::Value p_offsets = json::Value::array();
          size_t off = 0;
          for (size_t i = 0; i < prompt_ids_copy.size(); ++i) {
            const engine::TokenId tid = prompt_ids_copy[i];
            if (req.prompt_is_tokens) {
              p_tokens.push_back("token_id:" + std::to_string(tid));
              p_token_ids.push_back(static_cast<int64_t>(tid));
            } else {
              p_tokens.push_back(json::sanitize_utf8(tokenizer_.token_bytes(tid)));
            }
            if (i == 0) {
              p_values.push_back(nullptr);
              p_top.push_back(nullptr);
            } else if (i - 1 < ev.prompt_logprobs.size()) {
              const auto& plp = ev.prompt_logprobs[i - 1];
              p_values.push_back(static_cast<double>(plp.logprob));
              json::Value t = json::Value::object();
              for (int k = 0; k < req.logprobs && k < static_cast<int>(plp.top_logprobs.size()); ++k) {
                const auto& alt = plp.top_logprobs[static_cast<size_t>(k)];
                const std::string key = req.prompt_is_tokens
                                            ? ("token_id:" + std::to_string(alt.id))
                                            : json::sanitize_utf8(tokenizer_.token_bytes(alt.id));
                if (!t.find(key)) t.set(key, static_cast<double>(alt.logprob));
              }
              p_top.push_back(std::move(t));
            } else {
              p_values.push_back(nullptr);
              p_top.push_back(nullptr);
            }
            p_offsets.push_back(static_cast<uint64_t>(off));
            off += tokenizer_.token_bytes(tid).size();
          }
          lp.set("tokens", std::move(p_tokens));
          if (req.prompt_is_tokens) lp.set("token_ids", std::move(p_token_ids));
          lp.set("token_logprobs", std::move(p_values));
          lp.set("top_logprobs", std::move(p_top));
          lp.set("text_offset", std::move(p_offsets));
        } else {
          lp.set("tokens", std::move(lp_tokens));
          lp.set("token_logprobs", std::move(lp_values));
          lp.set("top_logprobs", std::move(lp_top));
          lp.set("text_offset", std::move(lp_offsets));
        }
      }
      json::Value c = chunk(full_text, std::move(lp), reason);
      c.set("usage", usage_json(ev.usage));
      send_json(ex, 200, c);
    }
    return;
  }

  if (pump.client_gone()) {
    metrics_.count_finish("cancelled");
    metrics_.add_tokens(static_cast<uint64_t>(ev.usage.prompt_tokens), static_cast<uint64_t>(ev.usage.completion_tokens));
    if (!ex.w.started()) ex.w.abandon();
    return;
  }
  ApiError e;
  e.type = "server_error";
  if (ev.type == engine::Event::Type::kError) {
    metrics_.count_finish("error");
    e.http_status = 500;
    e.message = "generation failed: " + ev.error.to_string();
  } else {
    metrics_.count_finish("cancelled");
    e.http_status = 503;
    e.message = "the request was cancelled (server shutting down)";
  }
  if (stream) {
    emit(sse(error_json(e)));
    emit("data: [DONE]\n\n");
    if (!pump.client_gone()) ex.w.end_stream();
  } else {
    send_error(ex, e);
  }
}

}  // namespace server
}  // namespace ts
