// 2stroke: unified CLI for serving, chatting, pulling, packing, and managing .2sw models.
#include <arpa/inet.h>
#include <dirent.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <termios.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <set>
#include <string>
#include <vector>

#include "core/timer.h"
#include "core/version.h"
#include "server/json.h"
#include "weights/model_store.h"
#include "weights/sw2.h"

#ifdef TWOSTROKE_WITH_SERVE
#include "backend/backend.h"
#include "core/env.h"
#include "folder_main.h"
#include "serve/folder_serve.h"
#endif

namespace {

constexpr const char* kDefaultHfOrg = "SkootrAI";
volatile sig_atomic_t g_chat_interrupted = 0;
void on_chat_sigint(int) { g_chat_interrupted = 1; }

class RealTerminal final : public ts::weights::Terminal {
 public:
  void print(const std::string& s) override {
    std::printf("%s\n", s.c_str());
    std::fflush(stdout);
  }
  void error(const std::string& s) override { std::fprintf(stderr, "%s\n", s.c_str()); }
  bool interactive() const override { return ::isatty(STDIN_FILENO) && ::isatty(STDERR_FILENO); }
  bool yes(const std::string& question) override {
    if (!interactive()) return false;
    ::tcflush(STDIN_FILENO, TCIFLUSH);
    std::fprintf(stderr, "%s [y/N] ", question.c_str());
    std::fflush(stderr);
    std::string line;
    if (!std::getline(std::cin, line)) return false;
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) line.pop_back();
    return line == "y" || line == "Y" || line == "yes";
  }
};

std::string prompt_line(const char* label) {
  std::printf("%s", label);
  std::fflush(stdout);
  std::string line;
  if (!std::getline(std::cin, line)) return "";
  while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) line.pop_back();
  size_t s = 0;
  while (s < line.size() && line[s] == ' ') ++s;
  return line.substr(s);
}

// Interactive chat prompt with a dimmed inline placeholder that disappears as soon as the user types.
bool prompt_chat_line(const char* prompt, const char* placeholder, std::string* out) {
  out->clear();
  if (!::isatty(STDIN_FILENO) || !::isatty(STDOUT_FILENO)) {
    std::printf("%s", prompt);
    std::fflush(stdout);
    if (!std::getline(std::cin, *out)) return false;
    while (!out->empty() && (out->back() == '\r' || out->back() == '\n')) out->pop_back();
    return true;
  }
  termios orig{};
  if (::tcgetattr(STDIN_FILENO, &orig) != 0) return false;
  termios raw = orig;
  raw.c_lflag &= static_cast<tcflag_t>(~(ICANON | ECHO | ISIG));
  raw.c_cc[VMIN] = 1;
  raw.c_cc[VTIME] = 0;
  ::tcsetattr(STDIN_FILENO, TCSANOW, &raw);

  const int ph_len = static_cast<int>(std::strlen(placeholder));
  auto show_placeholder = [&]() {
    std::printf("\033[2m%s\033[0m\033[%dD", placeholder, ph_len);
    std::fflush(stdout);
  };
  std::printf("%s", prompt);
  show_placeholder();

  bool ok = true;
  bool has_ph = true;
  for (;;) {
    unsigned char ch = 0;
    ssize_t n = ::read(STDIN_FILENO, &ch, 1);
    if (n <= 0) {
      if (n < 0 && errno == EINTR && !g_chat_interrupted) continue;
      ok = false;
      break;
    }
    if (ch == 3) {  // Ctrl+C: clear current input first; exit chat only when empty
      if (!out->empty()) {
        out->clear();
        std::printf("\r\033[K%s", prompt);
        show_placeholder();
        has_ph = true;
        continue;
      }
      g_chat_interrupted = 1;
      std::printf("\033[K\n");
      std::fflush(stdout);
      ok = false;
      break;
    }
    if (ch == 4 && out->empty()) {  // Ctrl+D on empty line
      std::printf("\033[K\n");
      std::fflush(stdout);
      ok = false;
      break;
    }
    if (ch == '\r' || ch == '\n') {
      if (has_ph) std::printf("\033[K");
      std::printf("\n");
      std::fflush(stdout);
      break;
    }
    if (ch == 127 || ch == 8) {  // Backspace
      if (!out->empty()) {
        // Erase one UTF-8 codepoint
        while (!out->empty() && (static_cast<unsigned char>(out->back()) & 0xC0) == 0x80) out->pop_back();
        if (!out->empty()) out->pop_back();
        std::printf("\b \b");
        if (out->empty()) {
          show_placeholder();
          has_ph = true;
        }
        std::fflush(stdout);
      }
      continue;
    }
    if (ch == 27) {  // Escape sequence (e.g. arrow keys): drain quietly
      unsigned char seq[2];
      raw.c_cc[VMIN] = 0;
      raw.c_cc[VTIME] = 1;
      ::tcsetattr(STDIN_FILENO, TCSANOW, &raw);
      if (::read(STDIN_FILENO, &seq[0], 1) == 1 && seq[0] == '[') {
        while (::read(STDIN_FILENO, &seq[1], 1) == 1 && !(seq[1] >= 0x40 && seq[1] <= 0x7E)) {}
      }
      raw.c_cc[VMIN] = 1;
      raw.c_cc[VTIME] = 0;
      ::tcsetattr(STDIN_FILENO, TCSANOW, &raw);
      continue;
    }
    if (ch >= 32) {
      if (has_ph) {
        std::printf("\033[K");
        has_ph = false;
      }
      out->push_back(static_cast<char>(ch));
      std::putchar(ch);
      std::fflush(stdout);
    }
  }
  ::tcsetattr(STDIN_FILENO, TCSANOW, &orig);
  while (!out->empty() && out->back() == ' ') out->pop_back();
  size_t s = 0;
  while (s < out->size() && (*out)[s] == ' ') ++s;
  if (s > 0) out->erase(0, s);
  return ok;
}

bool ends_with(const std::string& s, const char* suf) {
  const size_t n = std::strlen(suf);
  return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

bool is_dir(const std::string& path) {
  struct stat st;
  return ::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

bool is_file(const std::string& path) {
  struct stat st;
  return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

std::string shell_quote(const std::string& s) {
  std::string out = "'";
  for (char c : s) {
    if (c == '\'') out += "'\\''";
    else out += c;
  }
  out += "'";
  return out;
}

std::string hf_org() {
  const char* env = std::getenv("TWOSTROKE_HF_ORG");
  return (env && env[0]) ? std::string(env) : std::string(kDefaultHfOrg);
}

std::string normalize_hf_repo(const std::string& input) {
  std::string s = input;
  const std::string prefixes[] = {"https://huggingface.co/", "http://huggingface.co/", "huggingface.co/", "hf://"};
  for (const auto& p : prefixes) {
    if (s.compare(0, p.size(), p) == 0) {
      s = s.substr(p.size());
      break;
    }
  }
  while (!s.empty() && s.back() == '/') s.pop_back();
  const size_t slash1 = s.find('/');
  if (slash1 == std::string::npos) return "";
  const size_t slash2 = s.find('/', slash1 + 1);
  if (slash2 != std::string::npos) s = s.substr(0, slash2);
  if (s.find("..") != std::string::npos) return "";
  for (char c : s) {
    if (!std::isalnum(static_cast<unsigned char>(c)) && c != '/' && c != '-' && c != '_' && c != '.') return "";
  }
  return s;
}

bool looks_like_hf_ref(const std::string& s) {
  if (s.empty() || s[0] == '/' || s[0] == '.') return false;
  if (is_dir(s) || is_file(s)) return false;
  if (s.compare(0, 23, "https://huggingface.co/") == 0 || s.compare(0, 22, "http://huggingface.co/") == 0 ||
      s.compare(0, 5, "hf://") == 0)
    return !normalize_hf_repo(s).empty();
  const size_t sl = s.find('/');
  return sl != std::string::npos && sl > 0 && sl + 1 < s.size() && s.find('/', sl + 1) == std::string::npos &&
         !normalize_hf_repo(s).empty();
}

std::string sanitize_model_name(const std::string& raw) {
  std::string base = raw;
  const size_t sl = base.find_last_of('/');
  if (sl != std::string::npos) base = base.substr(sl + 1);
  if (ends_with(base, ".2sw")) base.resize(base.size() - 4);
  std::string out;
  for (char c : base) {
    if (std::isalnum(static_cast<unsigned char>(c)) || c == '.' || c == '_' || c == '-') out += c;
    else out += '-';
  }
  while (!out.empty() && out.front() == '.') out.erase(out.begin());
  return out.empty() ? "model" : out;
}

struct UserSettings {
  int device = -1;                 // -1 = auto-detect
  std::string kv_dtype = "turbo4";
  bool spec_enabled = false;       // speculative decoding off by default
  std::string spec_tokens = "auto";  // "auto" (hardware-aware), "K" (1..8), or "S:B" (e.g. "1:0", "2:1")
  int max_context = 0;             // 0 = model default
  int port = 8080;
  bool web_ui = true;
};

bool valid_spec_tokens_str(const std::string& s) {
  if (s == "auto") return true;
  auto valid_k = [](const std::string& t, int lo) {
    if (t.empty()) return false;
    char* end = nullptr;
    const long v = std::strtol(t.c_str(), &end, 10);
    return end && *end == '\0' && v >= lo && v <= 8;
  };
  if (const size_t c = s.find(':'); c != std::string::npos) {
    return valid_k(s.substr(0, c), 1) && valid_k(s.substr(c + 1), 0);
  }
  return valid_k(s, 1);
}

std::string format_spec_label(const UserSettings& s) {
  if (!s.spec_enabled) return "off";
  if (s.spec_tokens == "auto" || s.spec_tokens.empty()) return "on (auto)";
  return "on (" + s.spec_tokens + ")";
}

std::string settings_file_path(const std::string& models_dir) {
  const size_t sl = models_dir.find_last_of('/');
  const std::string parent = (sl != std::string::npos && sl > 0) ? models_dir.substr(0, sl) : models_dir;
  return parent + "/settings.json";
}

UserSettings load_settings(const std::string& models_dir) {
  UserSettings s;
  const std::string p = settings_file_path(models_dir);
  FILE* f = std::fopen(p.c_str(), "r");
  if (!f) return s;
  std::string body;
  char buf[2048];
  while (size_t n = std::fread(buf, 1, sizeof buf, f)) body.append(buf, n);
  std::fclose(f);
  auto j = ts::json::parse(body);
  if (!j.is_ok() || !j->is_object()) return s;
  if (const auto* v = j->find("device"); v && v->is_number()) s.device = static_cast<int>(v->as_number().i);
  if (const auto* v = j->find("kv_dtype"); v && v->is_string() && !v->as_string().empty()) s.kv_dtype = v->as_string();
  if (const auto* v = j->find("spec_enabled"); v && v->is_bool()) s.spec_enabled = v->as_bool();
  if (const auto* v = j->find("spec_tokens"); v) {
    if (v->is_string() && valid_spec_tokens_str(v->as_string())) s.spec_tokens = v->as_string();
    else if (v->is_number() && v->as_number().i >= 1 && v->as_number().i <= 8)
      s.spec_tokens = std::to_string(v->as_number().i);
  }
  if (const auto* v = j->find("max_context"); v && v->is_number()) s.max_context = static_cast<int>(v->as_number().i);
  if (const auto* v = j->find("port"); v && v->is_number()) s.port = static_cast<int>(v->as_number().i);
  if (const auto* v = j->find("web_ui"); v && v->is_bool()) s.web_ui = v->as_bool();
  return s;
}

bool make_dirs_p(const std::string& path);

bool save_settings(const std::string& models_dir, const UserSettings& s) {
  const std::string p = settings_file_path(models_dir);
  const size_t sl = p.find_last_of('/');
  if (sl != std::string::npos && sl > 0) make_dirs_p(p.substr(0, sl));
  ts::json::Value o = ts::json::Value::object();
  o.set("device", s.device);
  o.set("kv_dtype", s.kv_dtype);
  o.set("spec_enabled", s.spec_enabled);
  o.set("spec_tokens", s.spec_tokens);
  o.set("max_context", s.max_context);
  o.set("port", s.port);
  o.set("web_ui", s.web_ui);
  const std::string data = ts::json::serialize(o) + "\n";
  FILE* f = std::fopen(p.c_str(), "w");
  if (!f) return false;
  std::fwrite(data.data(), 1, data.size(), f);
  std::fclose(f);
  return true;
}

std::string get_models_dir(const std::string& override_dir = "") {
  if (!override_dir.empty()) return override_dir;
  auto r = ts::weights::default_models_dir();
  return r.is_ok() ? *r : ".";
}

std::vector<std::string> list_installed_models(const std::string& dir) {
  std::vector<std::string> out;
  DIR* d = ::opendir(dir.c_str());
  if (!d) return out;
  while (const dirent* e = ::readdir(d)) {
    std::string n = e->d_name;
    if (n.size() > 4 && n[0] != '.' && ends_with(n, ".2sw")) out.push_back(n.substr(0, n.size() - 4));
  }
  ::closedir(d);
  std::sort(out.begin(), out.end());
  return out;
}

bool make_dirs_p(const std::string& path) {
  for (size_t at = 1; at != std::string::npos;) {
    at = path.find('/', at);
    const std::string p = path.substr(0, at);
    if (!p.empty() && ::mkdir(p.c_str(), 0755) != 0 && errno != EEXIST) return false;
    if (at != std::string::npos) ++at;
  }
  return is_dir(path);
}

void remove_dir_recursive(const std::string& dir) {
  DIR* d = ::opendir(dir.c_str());
  if (!d) return;
  while (const dirent* e = ::readdir(d)) {
    std::string n = e->d_name;
    if (n == "." || n == "..") continue;
    std::string p = dir + "/" + n;
    if (is_dir(p)) remove_dir_recursive(p);
    else ::unlink(p.c_str());
  }
  ::closedir(d);
  ::rmdir(dir.c_str());
}

// ---- Hugging Face API helpers (via system curl, zero TLS build deps) ----------------------------

std::string curl_auth_arg() {
  const char* tok = std::getenv("HF_TOKEN");
  if (!tok || !tok[0]) tok = std::getenv("HUGGING_FACE_HUB_TOKEN");
  if (!tok || !tok[0]) return "";
  return " -H " + shell_quote(std::string("Authorization: Bearer ") + tok);
}

bool curl_get_string(const std::string& url, std::string* out) {
  std::string cmd = "curl -fsSL --connect-timeout 10 --max-time 30" + curl_auth_arg() + " " + shell_quote(url) + " 2>/dev/null";
  FILE* fp = ::popen(cmd.c_str(), "r");
  if (!fp) return false;
  out->clear();
  char buf[4096];
  while (size_t n = std::fread(buf, 1, sizeof buf, fp)) out->append(buf, n);
  return ::pclose(fp) == 0;
}

bool curl_get_public_string(const std::string& url, std::string* out) {
  std::string cmd = "curl -fsSL --connect-timeout 10 --max-time 15";
  const char* gh_tok = std::getenv("GITHUB_TOKEN");
  if (gh_tok && gh_tok[0]) {
    cmd += " -H " + shell_quote(std::string("Authorization: Bearer ") + gh_tok);
  }
  cmd += " " + shell_quote(url) + " 2>/dev/null";
  FILE* fp = ::popen(cmd.c_str(), "r");
  if (!fp) return false;
  out->clear();
  char buf[4096];
  while (size_t n = std::fread(buf, 1, sizeof buf, fp)) out->append(buf, n);
  return ::pclose(fp) == 0;
}

bool parse_remote_version(const std::string& body, std::string* version_out) {
  const std::string needle = "kVersion[]";
  size_t pos = body.find(needle);
  if (pos == std::string::npos) return false;
  size_t q1 = body.find('"', pos + needle.size());
  if (q1 == std::string::npos) return false;
  size_t q2 = body.find('"', q1 + 1);
  if (q2 == std::string::npos || q2 <= q1 + 1) return false;
  std::string v = body.substr(q1 + 1, q2 - q1 - 1);
  // Basic sanity check: YYYY.MM.DD with optional trailing letter(s).
  if (v.size() < 10 || v.size() > 16) return false;
  for (char c : v) {
    if (!std::isalnum(static_cast<unsigned char>(c)) && c != '.' && c != '-') return false;
  }
  *version_out = v;
  return true;
}

int run_update(bool check_only, bool force, bool yes, RealTerminal& term) {
  const char* ref_env = std::getenv("TWOSTROKE_REF");
  const std::string ref = (ref_env && ref_env[0]) ? std::string(ref_env) : "main";
  const char* url_env = std::getenv("TWOSTROKE_UPDATE_URL");
  const std::string url = (url_env && url_env[0])
                              ? std::string(url_env)
                              : ("https://raw.githubusercontent.com/SkootrAI/2stroke/" + ref + "/src/core/version.h");

  std::printf("Checking for updates (current: v%s)...\n", ts::kVersion);
  std::string body;
  if (!curl_get_public_string(url, &body)) {
    term.error("error: failed to check GitHub for the latest 2stroke version");
    return 1;
  }
  std::string remote;
  if (!parse_remote_version(body, &remote)) {
    term.error("error: could not parse version from GitHub (" + url + ")");
    return 1;
  }

  const std::string local(ts::kVersion);
  if (remote == local && !force) {
    std::printf("2stroke is up to date (v%s).\n", local.c_str());
    return 0;
  }
  if (remote < local && !force) {
    std::printf("2stroke v%s is newer than GitHub %s (v%s).\n", local.c_str(), ref.c_str(), remote.c_str());
    return 0;
  }

  if (remote > local) {
    std::printf("Update available: v%s -> v%s\n", local.c_str(), remote.c_str());
  } else {
    std::printf("Reinstalling v%s (current: v%s)\n", remote.c_str(), local.c_str());
  }

  if (check_only) {
    std::printf("Run '2stroke update' to install.\n");
    return 0;
  }

  if (!yes) {
    if (!term.interactive()) {
      std::printf("Run '2stroke update --yes' to update non-interactively.\n");
      return 0;
    }
    std::string prompt = "Download and build v" + remote + " now? [Y/n]: ";
    std::string ans = prompt_line(prompt.c_str());
    if (!ans.empty() && ans != "y" && ans != "Y" && ans != "yes" && ans != "YES") {
      std::printf("Update cancelled.\n");
      return 0;
    }
  }

  std::string cmd = "curl -fsSL https://skootr.ai/2stroke.sh | ";
  if (yes) cmd += "TWOSTROKE_YES=1 ";
  if (ref != "main") cmd += "TWOSTROKE_REF=" + shell_quote(ref) + " ";
  cmd += "bash";
  int rc = std::system(cmd.c_str());
  if (rc != 0) {
    term.error("error: update failed");
    return 1;
  }
  return 0;
}

bool curl_download_file(const std::string& url, const std::string& dst, bool progress) {
  std::string cmd = "curl -fL -C - --retry 3 --connect-timeout 15";
  cmd += progress ? " --progress-bar" : " -sS";
  cmd += curl_auth_arg() + " -o " + shell_quote(dst) + " " + shell_quote(url);
  return std::system(cmd.c_str()) == 0;
}

struct CatalogEntry {
  std::string repo_id;
  std::string pipeline_tag;
  std::string sw2_file;  // non-empty if the repo hosts a pre-packaged .2sw
};

bool is_llm_catalog_entry(const ts::json::Value& obj, CatalogEntry* out) {
  if (!obj.is_object()) return false;
  const auto* id = obj.find("id");
  if (!id || !id->is_string() || id->as_string().empty()) return false;
  out->repo_id = id->as_string();
  out->pipeline_tag.clear();
  out->sw2_file.clear();
  if (const auto* pt = obj.find("pipeline_tag"); pt && pt->is_string()) out->pipeline_tag = pt->as_string();

  bool has_2stroke_tag = false;
  bool has_non_llm_tag = false;
  static const std::set<std::string> kNonLlm = {
      "text-to-image", "image-to-image", "text-to-video", "text-to-speech", "text-to-audio",
      "automatic-speech-recognition", "audio-classification", "feature-extraction", "embeddings",
      "sentence-similarity", "image-classification", "object-detection", "image-segmentation",
      "depth-estimation", "zero-shot-image-classification", "diffusers"};
  if (kNonLlm.count(out->pipeline_tag)) has_non_llm_tag = true;
  if (const auto* tags = obj.find("tags"); tags && tags->is_array()) {
    for (const auto& tv : tags->as_array()) {
      if (!tv.is_string()) continue;
      const std::string& t = tv.as_string();
      if (t == "2stroke" || t == "2sw") has_2stroke_tag = true;
      if (kNonLlm.count(t)) has_non_llm_tag = true;
    }
  }
  if (const auto* sibs = obj.find("siblings"); sibs && sibs->is_array()) {
    for (const auto& sv : sibs->as_array()) {
      if (!sv.is_object()) continue;
      const auto* fn = sv.find("rfilename");
      if (fn && fn->is_string() && ends_with(fn->as_string(), ".2sw") && out->sw2_file.empty()) {
        out->sw2_file = fn->as_string();
      }
    }
  }
  if (!out->sw2_file.empty() || has_2stroke_tag) return true;
  if (has_non_llm_tag) return false;
  return out->pipeline_tag == "text-generation" || out->pipeline_tag == "image-text-to-text";
}

bool fetch_hf_catalog(const std::string& org, std::vector<CatalogEntry>* out) {
  out->clear();
  std::string body;
  const std::string url = "https://huggingface.co/api/models?author=" + org + "&full=true&limit=100";
  if (!curl_get_string(url, &body)) return false;
  ts::json::ParseOptions po;
  po.max_bytes = 8u << 20;
  auto parsed = ts::json::parse(body, po);
  if (!parsed.is_ok() || !parsed->is_array()) return false;
  for (const auto& item : parsed->as_array()) {
    CatalogEntry e;
    if (is_llm_catalog_entry(item, &e)) out->push_back(std::move(e));
  }
  return true;
}

bool pull_from_hf(const std::string& raw_ref, const std::string& models_dir, bool assume_yes,
                  std::string* out_path, RealTerminal& term) {
  const std::string repo = normalize_hf_repo(raw_ref);
  if (repo.empty()) {
    term.error("error: invalid Hugging Face repository or URL: " + raw_ref);
    return false;
  }
  if (!make_dirs_p(models_dir)) {
    term.error("error: could not create models directory: " + models_dir);
    return false;
  }
  term.print("fetching model metadata for " + repo + "...");
  std::string body;
  if (!curl_get_string("https://huggingface.co/api/models/" + repo, &body)) {
    term.error("error: failed to query Hugging Face API for " + repo + " (check network or HF_TOKEN)");
    return false;
  }
  ts::json::ParseOptions po;
  po.max_bytes = 8u << 20;
  auto parsed = ts::json::parse(body, po);
  if (!parsed.is_ok() || !parsed->is_object()) {
    term.error("error: invalid metadata from Hugging Face for " + repo);
    return false;
  }
  std::vector<std::string> sw2_files;
  std::vector<std::string> hf_files;
  if (const auto* sibs = parsed->find("siblings"); sibs && sibs->is_array()) {
    for (const auto& sv : sibs->as_array()) {
      if (!sv.is_object()) continue;
      const auto* fn = sv.find("rfilename");
      if (!fn || !fn->is_string()) continue;
      const std::string& f = fn->as_string();
      if (f.find("..") != std::string::npos || f.find('/') != std::string::npos) continue;
      if (ends_with(f, ".2sw")) {
        sw2_files.push_back(f);
      } else if (ends_with(f, ".safetensors") || f == "config.json" || f == "tokenizer.json" ||
                 f == "tokenizer_config.json" || f == "generation_config.json" || f == "chat_template.jinja" ||
                 f == "hf_quant_config.json" || f == "model.safetensors.index.json" || f == "added_tokens.json" ||
                 f == "special_tokens_map.json" || f == "vocab.json" || f == "merges.txt" ||
                 f == "LICENSE" || f == "LICENSE.txt" || f == "LICENSE.md") {
        hf_files.push_back(f);
      }
    }
  }

  const std::string model_name = sanitize_model_name(repo);
  const std::string dst_2sw = models_dir + "/" + model_name + ".2sw";
  if (is_file(dst_2sw)) {
    term.print("model already installed: " + dst_2sw);
    if (out_path) *out_path = dst_2sw;
    return true;
  }

  // Path 1: Repo hosts a pre-packaged .2sw file (e.g. SkootrAI profile).
  if (!sw2_files.empty()) {
    const std::string& fname = sw2_files[0];
    const std::string url = "https://huggingface.co/" + repo + "/resolve/main/" + fname;
    const std::string part = models_dir + "/." + model_name + ".2sw.part";
    term.print("downloading pre-packaged .2sw: " + fname);
    if (!curl_download_file(url, part, term.interactive())) {
      term.error("error: download failed for " + url);
      return false;
    }
    if (::rename(part.c_str(), dst_2sw.c_str()) != 0) {
      term.error("error: failed to finalize " + dst_2sw);
      return false;
    }
    term.print("verifying " + dst_2sw + "...");
    if (ts::weights::run_model_command({"models", "verify", dst_2sw}, term) != 0) {
      term.error("error: downloaded .2sw failed verification");
      return false;
    }
    if (out_path) *out_path = dst_2sw;
    return true;
  }

  // Path 2: Standard Hugging Face checkpoint -> pre-check config.json BEFORE downloading weights.
  if (hf_files.empty()) {
    term.error("error: no supported .2sw or Hugging Face weight files found in " + repo);
    return false;
  }
  {
    std::string cfg_body;
    if (curl_get_string("https://huggingface.co/" + repo + "/resolve/main/config.json", &cfg_body)) {
      auto cfg_j = ts::json::parse(cfg_body);
      if (cfg_j.is_ok() && cfg_j->is_object()) {
        auto get_str = [](const ts::json::Value& o, const char* k) -> std::string {
          const auto* v = o.find(k);
          return (v && v->is_string()) ? v->as_string() : "";
        };
        auto get_int = [](const ts::json::Value& o, const char* k) -> int64_t {
          const auto* v = o.find(k);
          return (v && v->is_number()) ? v->as_number().i : 0;
        };
        const ts::json::Value* tc = cfg_j->find("text_config");
        const ts::json::Value& base = (tc && tc->is_object()) ? *tc : *cfg_j;
        std::string mtype = get_str(base, "model_type");
        if (mtype.empty()) mtype = get_str(*cfg_j, "model_type");
        const int64_t layers = get_int(base, "num_hidden_layers");
        const int64_t hidden = get_int(base, "hidden_size");

        const bool is_qwen3 = (mtype == "qwen3");
        const bool is_qwen35 = (mtype == "qwen3_5" || mtype == "qwen3_5_text" || mtype == "qwen3_8" || mtype == "qwen3_8_text");
        const bool is_inkling = (mtype == "inkling2" || mtype == "inkling2_mini" || cfg_j->find("local_layer_ids") != nullptr);
        const bool is_minicpm5 = (mtype == "minicpm5_moe");
        if (!is_qwen3 && !is_qwen35 && !is_inkling && !is_minicpm5) {
          term.error("unsupported model architecture '" + (mtype.empty() ? "unknown" : mtype) +
                     "' (supported families: Qwen3, Qwen3.5/3.8, Inkling 2 Mini, MiniCPM5 MoE).");
          if (assume_yes || !term.interactive()) return false;
          if (!term.yes("This model is not supported and will likely fail. Attempt anyway?")) {
            term.print("cancelled (nothing downloaded)");
            return false;
          }
        } else {
          const bool tested =
              is_inkling ||
              (is_minicpm5 && layers == 28 && hidden == 2048) ||
              (is_qwen3 && ((layers == 36 && hidden == 4096) || (layers == 28 && hidden == 1024))) ||
              (is_qwen35 && layers == 64 && hidden == 5120);
          if (!tested && !assume_yes && term.interactive()) {
            term.print("warning: " + repo + " (" + mtype + ", " + std::to_string(layers) + " layers, width " +
                       std::to_string(hidden) + ") is in a supported family but has not been officially tested with 2stroke.");
            if (!term.yes("Attempt to download and load this untested model anyway?")) {
              term.print("cancelled (nothing downloaded)");
              return false;
            }
          }
        }
      }
    }
  }
  const std::string tmp_dir = models_dir + "/.pull-" + model_name;
  if (!make_dirs_p(tmp_dir)) {
    term.error("error: could not create temp directory " + tmp_dir);
    return false;
  }
  term.print("downloading " + std::to_string(hf_files.size()) + " files from " + repo + "...");
  for (size_t i = 0; i < hf_files.size(); ++i) {
    const std::string& f = hf_files[i];
    const std::string url = "https://huggingface.co/" + repo + "/resolve/main/" + f;
    term.print("  [" + std::to_string(i + 1) + "/" + std::to_string(hf_files.size()) + "] " + f);
    if (!curl_download_file(url, tmp_dir + "/" + f, term.interactive() && ends_with(f, ".safetensors"))) {
      term.error("error: download failed for " + f);
      return false;
    }
  }
  std::vector<std::string> pack_args = {"pack", tmp_dir, "--out", dst_2sw, "--name", model_name,
                                        "--source", repo, "--keep-original", "--allow-untested-model", "--yes"};
  (void)assume_yes;
  const int rc = ts::weights::run_model_command(pack_args, term);
  remove_dir_recursive(tmp_dir);
  if (rc != 0) return false;
  if (out_path) *out_path = dst_2sw;
  return true;
}

// Resolves any user target (.2sw path, installed name, local HF folder, or HF repo/URL) to a .2sw path.
bool resolve_to_2sw(const std::string& target, const std::string& models_dir, bool assume_yes,
                    bool keep_orig, bool remove_orig, std::string* out_2sw, RealTerminal& term) {
  if (target.empty()) {
    term.error("error: model name, path, or Hugging Face repo is required");
    return false;
  }
  // 1. Direct .2sw file path
  if (is_file(target)) {
    auto v = ts::weights::sw2_file_version(target);
    if (v.is_ok()) {
      *out_2sw = target;
      return true;
    }
  }
  // 2. Installed model name in models_dir
  const std::string by_name = models_dir + "/" + sanitize_model_name(target) + ".2sw";
  if (is_file(by_name)) {
    *out_2sw = by_name;
    return true;
  }
  // 3. Local folder -> auto-pack to .2sw
  if (is_dir(target)) {
    const std::string name = sanitize_model_name(target);
    const std::string dst = models_dir + "/" + name + ".2sw";
    if (is_file(dst)) {
      term.print("using already-packed model: " + dst);
      *out_2sw = dst;
      return true;
    }
    if (!make_dirs_p(models_dir)) {
      term.error("error: cannot create models directory: " + models_dir);
      return false;
    }
    term.print("converting local folder to .2sw: " + dst);
    std::vector<std::string> pack_args = {"pack", target, "--out", dst, "--name", name, "--allow-untested-model", "--yes"};
    if (keep_orig) pack_args.push_back("--keep-original");
    if (remove_orig) pack_args.push_back("--remove-original");
    if (ts::weights::run_model_command(pack_args, term) != 0) return false;
    *out_2sw = dst;
    return true;
  }
  // 4. Hugging Face URL or owner/repo -> pull (and auto-pack if needed)
  if (looks_like_hf_ref(target)) {
    return pull_from_hf(target, models_dir, assume_yes, out_2sw, term);
  }
  term.error("error: model not found: " + target + " (expected a .2sw file, installed model name, local folder, or Hugging Face repo)");
  return false;
}

#ifdef TWOSTROKE_WITH_SERVE

struct DetectedDevice {
  int index = 0;
  std::string name;
  std::string arch;
  double total_gb = 0.0;
  bool integrated = false;
  bool supported = false;
};

std::vector<DetectedDevice> detect_devices() {
  std::vector<DetectedDevice> out;
  auto be = ts::backend::create_default_backend();
  if (!be.is_ok()) return out;
  const int n = (*be)->device_count();
  for (int i = 0; i < n; ++i) {
    auto info = (*be)->device_info(i);
    if (!info.is_ok()) continue;
    DetectedDevice d;
    d.index = i;
    d.name = info->name;
    d.arch = info->arch;
    d.total_gb = static_cast<double>(info->total_memory) / (1024.0 * 1024.0 * 1024.0);
    d.integrated = info->integrated;
    d.supported = (d.arch == "gfx1201" || d.arch == "gfx1151" || d.arch.rfind("apple_", 0) == 0 ||
                   (d.arch.rfind("sm_", 0) == 0 && std::atoi(d.arch.c_str() + 3) >= 80));
    out.push_back(std::move(d));
  }
  return out;
}

int pick_default_device(const std::vector<DetectedDevice>& devs) {
  for (const auto& d : devs) {
    if (d.supported && !d.integrated) return d.index;
  }
  for (const auto& d : devs) {
    if (d.supported) return d.index;
  }
  return devs.empty() ? 0 : devs[0].index;
}

void print_devices(const std::vector<DetectedDevice>& devs, int active_idx = -1) {
  if (devs.empty()) {
    std::printf("No compatible GPU devices detected.\n");
    return;
  }
  for (const auto& d : devs) {
    const char* mark = (d.index == active_idx) ? "*" : " ";
    std::printf(" %s [%d] %-32s %-8s %5.1f GiB  %-8s %s\n", mark, d.index, d.name.c_str(), d.arch.c_str(),
                d.total_gb, d.integrated ? "iGPU" : "discrete", d.supported ? "[supported]" : "[unsupported]");
  }
}

int invoke_serve_2sw(const std::string& path_2sw, const std::vector<std::string>& extra_flags) {
  std::vector<std::string> args = {"2stroke-serve", "--model=" + path_2sw};
  for (const auto& f : extra_flags) args.push_back(f);
  std::vector<char*> argv;
  argv.reserve(args.size() + 1);
  for (auto& a : args) argv.push_back(a.data());
  argv.push_back(nullptr);
  auto cfg = ts::Config::from_args(static_cast<int>(args.size()), argv.data());
  if (!cfg.is_ok()) {
    std::fprintf(stderr, "2stroke-serve: %s\n", cfg.status().to_string().c_str());
    return 2;
  }
  return serve_model_folder(*cfg);
}

// ---- Minimal loopback HTTP client for `2stroke chat` --------------------------------------------

int tcp_connect_loopback(int port) {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return -1;
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof addr) != 0) {
    ::close(fd);
    return -1;
  }
  return fd;
}

int pick_free_port() {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return 18880;
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = 0;
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof addr) != 0) {
    ::close(fd);
    return 18880;
  }
  socklen_t len = sizeof addr;
  int port = 18880;
  if (::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) == 0) port = ntohs(addr.sin_port);
  ::close(fd);
  return port;
}

bool send_all(int fd, const std::string& data) {
  size_t off = 0;
  while (off < data.size()) {
    ssize_t w = ::send(fd, data.data() + off, data.size() - off, 0);
    if (w < 0 && errno == EINTR) continue;
    if (w <= 0) return false;
    off += static_cast<size_t>(w);
  }
  return true;
}

bool http_get_models(int port, std::string* model_id) {
  int fd = tcp_connect_loopback(port);
  if (fd < 0) return false;
  std::string req = "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
  if (!send_all(fd, req)) {
    ::close(fd);
    return false;
  }
  std::string resp;
  char buf[4096];
  for (;;) {
    if (g_chat_interrupted) break;
    ssize_t r = ::recv(fd, buf, sizeof buf, 0);
    if (r < 0 && errno == EINTR) {
      if (g_chat_interrupted) break;
      continue;
    }
    if (r <= 0) break;
    resp.append(buf, static_cast<size_t>(r));
  }
  ::close(fd);
  const size_t sep = resp.find("\r\n\r\n");
  if (sep == std::string::npos || resp.find(" 200 ") == std::string::npos) return false;
  auto parsed = ts::json::parse(resp.substr(sep + 4));
  if (!parsed.is_ok() || !parsed->is_object()) return false;
  const auto* data = parsed->find("data");
  if (!data || !data->is_array() || data->as_array().empty()) return false;
  const auto* id = data->as_array()[0].find("id");
  if (id && id->is_string()) *model_id = id->as_string();
  return !model_id->empty();
}

bool stream_chat_turn(int port, const std::string& model_id, const ts::json::Value& messages, std::string* reply_out) {
  ts::json::Value body = ts::json::Value::object();
  body.set("model", model_id);
  body.set("messages", messages);
  body.set("stream", true);
  ts::json::Value so = ts::json::Value::object();
  so.set("include_usage", true);
  body.set("stream_options", std::move(so));
  const std::string payload = ts::json::serialize(body);

  int fd = tcp_connect_loopback(port);
  if (fd < 0) return false;
  std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                    "Content-Length: " + std::to_string(payload.size()) + "\r\nConnection: close\r\n\r\n" + payload;
  if (!send_all(fd, req)) {
    ::close(fd);
    return false;
  }

  ts::Timer t_all;
  double t_first = -1.0;
  int ctok = 0;
  bool in_think = false;
  bool header_done = false;
  bool esc_stopped = false;
  std::string acc;
  reply_out->clear();
  char buf[4096];

  const bool tty_in = ::isatty(STDIN_FILENO);
  termios orig_term{};
  bool raw_active = false;
  if (tty_in && ::tcgetattr(STDIN_FILENO, &orig_term) == 0) {
    termios raw = orig_term;
    raw.c_lflag &= static_cast<tcflag_t>(~(ICANON | ECHO));
    raw.c_cc[VMIN] = 0;
    raw.c_cc[VTIME] = 0;
    if (::tcsetattr(STDIN_FILENO, TCSANOW, &raw) == 0) raw_active = true;
  }

  auto process_line = [&](const std::string& ln) {
    std::string s = ln;
    while (!s.empty() && (s.back() == '\r' || s.back() == '\n')) s.pop_back();
    if (s.compare(0, 6, "data: ") != 0) return;
    std::string p = s.substr(6);
    if (p == "[DONE]") return;
    auto obj = ts::json::parse(p);
    if (!obj.is_ok() || !obj->is_object()) return;
    if (const auto* u = obj->find("usage"); u && u->is_object()) {
      if (const auto* c = u->find("completion_tokens"); c && c->is_number()) ctok = static_cast<int>(c->as_number().i);
    }
    const auto* ch = obj->find("choices");
    if (!ch || !ch->is_array() || ch->as_array().empty()) return;
    const auto* delta = ch->as_array()[0].find("delta");
    if (!delta || !delta->is_object()) return;
    if (const auto* rc = delta->find("reasoning_content"); rc && rc->is_string() && !rc->as_string().empty()) {
      if (t_first < 0.0) t_first = t_all.elapsed_s();
      if (!in_think) {
        in_think = true;
        std::printf("\033[2m[thinking] ");
      }
      std::fwrite(rc->as_string().data(), 1, rc->as_string().size(), stdout);
      std::fflush(stdout);
    }
    if (const auto* cc = delta->find("content"); cc && cc->is_string() && !cc->as_string().empty()) {
      if (t_first < 0.0) t_first = t_all.elapsed_s();
      if (in_think) {
        in_think = false;
        std::printf("\033[0m\n");
      }
      *reply_out += cc->as_string();
      std::fwrite(cc->as_string().data(), 1, cc->as_string().size(), stdout);
      std::fflush(stdout);
    }
  };

  for (;;) {
    if (g_chat_interrupted || esc_stopped) break;
    if (raw_active) {
      pollfd pfds[2]{};
      pfds[0].fd = fd;
      pfds[0].events = POLLIN;
      pfds[1].fd = STDIN_FILENO;
      pfds[1].events = POLLIN;
      int pr = ::poll(pfds, 2, 100);
      if (pr < 0) {
        if (errno == EINTR && !g_chat_interrupted) continue;
        break;
      }
      if (pr == 0) continue;
      if (pfds[1].revents & POLLIN) {
        unsigned char k = 0;
        if (::read(STDIN_FILENO, &k, 1) == 1) {
          if (k == 27) {  // Escape key interrupts generation cleanly
            unsigned char extra = 0;
            pollfd ep{STDIN_FILENO, POLLIN, 0};
            if (::poll(&ep, 1, 20) <= 0) {
              esc_stopped = true;
              break;
            }
            while (::poll(&ep, 1, 5) > 0 && ::read(STDIN_FILENO, &extra, 1) == 1) {}
          }
        }
      }
      if (!(pfds[0].revents & (POLLIN | POLLHUP | POLLERR))) continue;
    }
    ssize_t r = ::recv(fd, buf, sizeof buf, 0);
    if (r < 0 && errno == EINTR) {
      if (g_chat_interrupted) break;
      continue;
    }
    if (r <= 0) break;
    acc.append(buf, static_cast<size_t>(r));
    if (!header_done) {
      size_t sep = acc.find("\r\n\r\n");
      if (sep == std::string::npos) continue;
      header_done = true;
      acc.erase(0, sep + 4);
    }
    size_t nl;
    while ((nl = acc.find('\n')) != std::string::npos) {
      process_line(acc.substr(0, nl));
      acc.erase(0, nl + 1);
    }
  }
  ::close(fd);
  if (raw_active) ::tcsetattr(STDIN_FILENO, TCSANOW, &orig_term);
  if (in_think) std::printf("\033[0m");
  if (esc_stopped) {
    std::printf("\n\033[2m(stopped)\033[0m\n\n");
    return true;
  }
  const double dt = t_all.elapsed_s();
  const double dec_s = (t_first >= 0.0 && dt > t_first) ? (dt - t_first) : dt;
  if (ctok > 0 && dec_s > 1e-4) {
    std::printf("\n\033[2m[%d tokens | %.1f tok/s | TTFT %.0f ms]\033[0m\n\n", ctok, ctok / dec_s,
                (t_first >= 0.0 ? t_first : dt) * 1e3);
  } else {
    std::printf("\n\n");
  }
  return true;
}

std::string self_executable_path() {
#ifdef __APPLE__
  uint32_t sz = 0;
  _NSGetExecutablePath(nullptr, &sz);
  if (sz > 0) {
    std::string buf(sz, '\0');
    if (_NSGetExecutablePath(buf.data(), &sz) == 0) {
      buf.resize(std::strlen(buf.c_str()));
      return buf;
    }
  }
  return "2stroke";
#else
  return "/proc/self/exe";
#endif
}

int run_chat_session(const std::string& path_2sw, const std::vector<std::string>& extra_flags, RealTerminal& term) {
  const int port = pick_free_port();
  const std::string log_path = "/tmp/2stroke-chat-" + std::to_string(::getpid()) + ".log";
  const std::string disp_name = sanitize_model_name(path_2sw) + ".2sw";
  const std::string self_exe = self_executable_path();

  pid_t child = ::fork();
  if (child < 0) {
    term.error("error: fork failed");
    return 1;
  }
  if (child == 0) {
    int lfd = ::open(log_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (lfd >= 0) {
      ::dup2(lfd, STDOUT_FILENO);
      ::dup2(lfd, STDERR_FILENO);
      ::close(lfd);
    }
    std::vector<std::string> args = {"2stroke", "serve", path_2sw};
    for (const auto& f : extra_flags) args.push_back(f);
    args.push_back("--host=127.0.0.1");
    args.push_back("--port=" + std::to_string(port));
    args.push_back("--no-ui");
    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (auto& a : args) argv.push_back(a.data());
    argv.push_back(nullptr);
    ::execv(self_exe.c_str(), argv.data());
    _exit(127);
  }

  std::string model_id;
  bool ready = false;
  auto show_log_tail = [&]() {
    FILE* lf = std::fopen(log_path.c_str(), "r");
    if (!lf) return;
    std::string content;
    char buf[1024];
    while (size_t n = std::fread(buf, 1, sizeof buf, lf)) content.append(buf, n);
    std::fclose(lf);
    if (!content.empty()) std::fprintf(stderr, "%s\n", content.c_str());
  };
  ts::Timer load_timer;
  const bool tty = ::isatty(STDOUT_FILENO);
  static constexpr const char kSpin[] = {'|', '/', '-', '\\'};
  g_chat_interrupted = 0;
  struct sigaction sa{}, old_sa{};
  sa.sa_handler = on_chat_sigint;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = 0;  // no SA_RESTART so Ctrl+C interrupts stdin/recv cleanly
  ::sigaction(SIGINT, &sa, &old_sa);
  if (!tty) {
    std::printf("Loading %s...\n", disp_name.c_str());
    std::fflush(stdout);
  }
  for (int i = 0; i < 1200; ++i) {
    if (g_chat_interrupted) {
      if (tty) std::printf("\r\033[K");
      std::printf("Cancelled loading %s.\n", disp_name.c_str());
      ::sigaction(SIGINT, &old_sa, nullptr);
      ::kill(child, SIGTERM);
      ::waitpid(child, nullptr, 0);
      ::unlink(log_path.c_str());
      return 0;
    }
    int st = 0;
    if (::waitpid(child, &st, WNOHANG) > 0) {
      if (tty) std::printf("\r\033[K");
      ::sigaction(SIGINT, &old_sa, nullptr);
      term.error("error: server failed to start:");
      show_log_tail();
      ::unlink(log_path.c_str());
      return 1;
    }
    if (http_get_models(port, &model_id)) {
      ready = true;
      break;
    }
    if (tty) {
      std::printf("\r%c Loading %s... (%.1fs)   ", kSpin[i % 4], disp_name.c_str(), load_timer.elapsed_s());
      std::fflush(stdout);
    }
    ::usleep(125000);
  }
  if (tty) {
    std::printf("\r\033[K");
    std::fflush(stdout);
  }
  if (!ready) {
    ::sigaction(SIGINT, &old_sa, nullptr);
    ::kill(child, SIGTERM);
    ::waitpid(child, nullptr, 0);
    term.error("error: server timed out waiting to start:");
    show_log_tail();
    ::unlink(log_path.c_str());
    return 1;
  }

  std::printf("Ready (%s). Esc stops a reply, /clear resets, Ctrl+C returns to menu.\n\n", model_id.c_str());
  ts::json::Value history = ts::json::Value::array();
  for (;;) {
    if (g_chat_interrupted) break;
    std::string line;
    if (!prompt_chat_line("You > ", "(Ctrl+C to exit)", &line)) {
      if (g_chat_interrupted) std::cin.clear();
      break;
    }
    if (line.empty()) continue;
    if (line == "/exit" || line == "/quit") break;
    if (line == "/clear") {
      history = ts::json::Value::array();
      std::printf("(conversation cleared)\n\n");
      continue;
    }
    ts::json::Value um = ts::json::Value::object();
    um.set("role", "user");
    um.set("content", line);
    history.push_back(std::move(um));

    std::string reply;
    if (!stream_chat_turn(port, model_id, history, &reply)) {
      if (g_chat_interrupted) {
        std::printf("\n");
        break;
      }
      term.error("error: request failed");
      break;
    }
    ts::json::Value am = ts::json::Value::object();
    am.set("role", "assistant");
    am.set("content", reply);
    history.push_back(std::move(am));
  }

  ::sigaction(SIGINT, &old_sa, nullptr);
  ::kill(child, SIGTERM);
  ::waitpid(child, nullptr, 0);
  ::unlink(log_path.c_str());
  return 0;
}

#endif  // TWOSTROKE_WITH_SERVE

void print_help() {
  std::printf(
      "2stroke v%s - AMD ROCm, NVIDIA CUDA & Apple Metal LLM inference engine\n\n"
      "Usage:\n"
      "  2stroke                              Interactive menu\n"
      "  2stroke serve <model> [flags...]     Start OpenAI API server + built-in web chat UI\n"
      "  2stroke chat  <model> [flags...]     Quick interactive terminal chat\n"
      "  2stroke pull  <hf-repo | url>        Download .2sw (or pull & pack HF repo) into local library\n"
      "  2stroke catalog                      List LLM models available on huggingface.co/%s\n"
      "  2stroke devices                      List detected GPU compute devices\n"
      "  2stroke pack  <folder> [options]     Convert/pack a local model folder into .2sw\n"
      "  2stroke models list|verify|remove    Manage installed .2sw models\n"
      "  2stroke update [--check] [--yes]     Check GitHub for a newer release and update\n\n"
      "<model> may be an installed model name, a .2sw file, a local HF folder (auto-converted to .2sw),\n"
      "or a Hugging Face repo/URL (auto-pulled and converted to .2sw).\n\n"
      "Common serve/chat flags:\n"
      "  --device=N  --host=127.0.0.1  --port=8080  --kv-dtype=fp16|turbo4|int4|nvfp4|int8-pair\n"
      "  --ngram-offload=auto|gpu|ram|disk  --no-powerband[=ngram,...]  --max-context=N  --max-seqs=N\n"
      "  --spec-tokens=auto|K|S:B  --no-ui  --api-key-file=PATH\n",
      ts::kVersion, hf_org().c_str());
}

int run_interactive_menu(RealTerminal& term) {
  const std::string mdir = get_models_dir();
  UserSettings settings = load_settings(mdir);
#ifdef TWOSTROKE_WITH_SERVE
  auto devs = detect_devices();
  int selected_dev = (settings.device >= 0) ? settings.device : pick_default_device(devs);
  auto dev_valid = [&](int idx) {
    for (const auto& d : devs)
      if (d.index == idx) return true;
    return false;
  };
  if (!devs.empty() && !dev_valid(selected_dev)) selected_dev = pick_default_device(devs);
#endif
  for (;;) {
    auto installed = list_installed_models(mdir);
    std::printf("\n2stroke v%s  (%zu model%s installed in %s)\n", ts::kVersion, installed.size(),
                installed.size() == 1 ? "" : "s", mdir.c_str());
#ifdef TWOSTROKE_WITH_SERVE
    const DetectedDevice* cur = nullptr;
    for (const auto& d : devs) {
      if (d.index == selected_dev) cur = &d;
    }
    const std::string mtp_str = format_spec_label(settings);
    if (cur) {
      std::printf("Device: [%d] %s (%s, %.1f GiB) | KV: %s | MTP: %s | Port: %d\n", cur->index, cur->name.c_str(),
                  cur->arch.c_str(), cur->total_gb, settings.kv_dtype.c_str(), mtp_str.c_str(), settings.port);
    } else {
      std::printf("Device: none detected | KV: %s | MTP: %s | Port: %d\n", settings.kv_dtype.c_str(),
                  mtp_str.c_str(), settings.port);
    }
#endif
    std::printf("  1) Serve a model (OpenAI API + browser chat UI)\n");
    std::printf("  2) Chat with a model (terminal)\n");
    std::printf("  3) Pull a model from Hugging Face (%s catalog or URL)\n", hf_org().c_str());
    std::printf("  4) Import / convert a local model folder\n");
    std::printf("  5) Settings (device, KV cache, MTP, context, port, UI)\n");
    std::printf("  6) Manage installed models\n");
    std::printf("  7) Help\n");
    std::printf("  0) Exit\n");

    std::string choice = prompt_line("\nSelect [0-7]: ");
    if (!std::cin || choice == "0" || choice == "q" || choice == "exit") return 0;

    if (choice == "1" || choice == "2") {
#ifndef TWOSTROKE_WITH_SERVE
      term.error("error: this build does not include the GPU server");
      continue;
#else
      const bool do_chat = (choice == "2");
      auto menu_flags_for = [&](const std::string& p2sw) {
        std::vector<std::string> fl = {
            "--device=" + std::to_string(selected_dev),
            "--kv-dtype=" + settings.kv_dtype,
            "--spec-tokens=" + (settings.spec_enabled ? (settings.spec_tokens.empty() ? "auto" : settings.spec_tokens) : "0")};
        if (ts::serve::is_model_source(p2sw)) {
          fl.push_back("--allow-untested-model");
          fl.push_back("--allow-unknown-template");
        }
        if (settings.max_context > 0) fl.push_back("--max-context=" + std::to_string(settings.max_context));
        if (!do_chat) {
          fl.push_back("--port=" + std::to_string(settings.port));
          if (!settings.web_ui) fl.push_back("--no-ui");
        }
        return fl;
      };
      auto run_serve_and_return = [&](const std::string& p2sw, const std::vector<std::string>& fl) {
        sigset_t old_mask{};
        pthread_sigmask(SIG_SETMASK, nullptr, &old_mask);
        invoke_serve_2sw(p2sw, fl);
        pthread_sigmask(SIG_SETMASK, &old_mask, nullptr);
      };
      if (installed.empty()) {
        std::printf("No installed .2sw models found. Enter a path or Hugging Face repo (or press Enter to go back):\n");
        std::string target = prompt_line("Model: ");
        if (target.empty()) continue;
        std::string path_2sw;
        if (!resolve_to_2sw(target, mdir, false, false, false, &path_2sw, term)) continue;
        auto fl = menu_flags_for(path_2sw);
        if (do_chat) run_chat_session(path_2sw, fl, term);
        else run_serve_and_return(path_2sw, fl);
        continue;
      }
      std::printf("\nInstalled models:\n");
      for (size_t i = 0; i < installed.size(); ++i) {
        std::printf("  %zu) %s\n", i + 1, installed[i].c_str());
      }
      std::printf("  0) Back\n");
      std::string sel = prompt_line("Choose model: ");
      int idx = std::atoi(sel.c_str());
      if (idx <= 0 || static_cast<size_t>(idx) > installed.size()) continue;
      const std::string path_2sw = mdir + "/" + installed[static_cast<size_t>(idx - 1)] + ".2sw";
      auto fl = menu_flags_for(path_2sw);
      if (do_chat) run_chat_session(path_2sw, fl, term);
      else run_serve_and_return(path_2sw, fl);
#endif
    } else if (choice == "3") {
      const std::string org = hf_org();
      std::printf("\nFetching LLM catalog from huggingface.co/%s...\n", org.c_str());
      std::vector<CatalogEntry> cat;
      if (fetch_hf_catalog(org, &cat) && !cat.empty()) {
        for (size_t i = 0; i < cat.size(); ++i) {
          const char* badge = cat[i].sw2_file.empty() ? "[HF -> .2sw]" : "[.2sw]";
          std::printf("  %zu) %s  %s\n", i + 1, cat[i].repo_id.c_str(), badge);
        }
        std::printf("  u) Enter a custom Hugging Face repo or URL\n");
        std::printf("  0) Back\n");
        std::string sel = prompt_line("Select: ");
        if (sel == "0" || sel.empty()) continue;
        std::string repo;
        if (sel == "u" || sel == "U") {
          repo = prompt_line("Hugging Face repo or URL: ");
        } else {
          int idx = std::atoi(sel.c_str());
          if (idx > 0 && static_cast<size_t>(idx) <= cat.size()) repo = cat[static_cast<size_t>(idx - 1)].repo_id;
        }
        if (repo.empty()) continue;
        std::string out_2sw;
        pull_from_hf(repo, mdir, false, &out_2sw, term);
      } else {
        std::printf("No published LLM models found on huggingface.co/%s (or offline).\n", org.c_str());
        std::string repo = prompt_line("Enter a Hugging Face repo or URL (or Enter to go back): ");
        if (repo.empty()) continue;
        std::string out_2sw;
        pull_from_hf(repo, mdir, false, &out_2sw, term);
      }
    } else if (choice == "4") {
      std::string path = prompt_line("Local model folder path: ");
      if (path.empty()) continue;
      std::string out_2sw;
      resolve_to_2sw(path, mdir, false, false, false, &out_2sw, term);
    } else if (choice == "5") {
      for (;;) {
        std::printf("\nSettings (saved to %s):\n", settings_file_path(mdir).c_str());
#ifdef TWOSTROKE_WITH_SERVE
        const DetectedDevice* sc = nullptr;
        for (const auto& d : devs)
          if (d.index == selected_dev) sc = &d;
        if (sc) std::printf("  1) Compute device:         [%d] %s (%s)\n", sc->index, sc->name.c_str(), sc->arch.c_str());
        else std::printf("  1) Compute device:         [%d]\n", selected_dev);
#else
        std::printf("  1) Compute device:         (GPU support not built)\n");
#endif
        std::printf("  2) KV cache quantization:  %s\n", settings.kv_dtype.c_str());
        std::printf("  3) Speculative decoding:   %s\n", format_spec_label(settings).c_str());
        std::printf("  4) Max context cap:        %s\n",
                    settings.max_context > 0 ? std::to_string(settings.max_context).c_str() : "auto (model max)");
        std::printf("  5) Server port:            %d\n", settings.port);
        std::printf("  6) Browser chat UI:        %s\n", settings.web_ui ? "on" : "off");
        std::printf("  0) Back\n");
        std::string s_ch = prompt_line("Edit setting [0-6]: ");
        if (!std::cin || s_ch.empty() || s_ch == "0") break;
        if (s_ch == "1") {
#ifdef TWOSTROKE_WITH_SERVE
          devs = detect_devices();
          print_devices(devs, selected_dev);
          if (!devs.empty()) {
            std::string sel = prompt_line("Device index: ");
            if (!sel.empty()) {
              int idx = std::atoi(sel.c_str());
              if (dev_valid(idx)) {
                selected_dev = idx;
                settings.device = idx;
                save_settings(mdir, settings);
              } else {
                term.error("error: invalid device index: " + sel);
              }
            }
          }
#endif
        } else if (s_ch == "2") {
          static const char* const kKvOpts[] = {"turbo4", "nvfp4", "int4", "int8-pair", "fp16+int8", "fp16"};
          std::printf("  1) turbo4     (4-bit Walsh-Hadamard, 3.46x smaller KV - recommended)\n");
          std::printf("  2) nvfp4      (4-bit FP4, 3.46x smaller KV)\n");
          std::printf("  3) int4       (4-bit integer, 3.46x smaller KV)\n");
          std::printf("  4) int8-pair  (8-bit, 2x smaller KV)\n");
          std::printf("  5) fp16+int8  (mixed 16/8-bit KV)\n");
          std::printf("  6) fp16       (uncompressed 16-bit KV)\n");
          std::string kv_s = prompt_line("Choose KV format [1-6]: ");
          int kvi = std::atoi(kv_s.c_str());
          if (kvi >= 1 && kvi <= 6) {
            settings.kv_dtype = kKvOpts[kvi - 1];
            save_settings(mdir, settings);
          }
        } else if (s_ch == "3") {
          std::string sp = prompt_line("Speculative decoding (auto / off / 1..8 / S:B e.g. 4:3, Enter to toggle): ");
          if (sp.empty()) {
            settings.spec_enabled = !settings.spec_enabled;
            if (settings.spec_enabled && !valid_spec_tokens_str(settings.spec_tokens)) settings.spec_tokens = "auto";
            save_settings(mdir, settings);
          } else if (sp == "on" || sp == "true") {
            settings.spec_enabled = true;
            if (!valid_spec_tokens_str(settings.spec_tokens)) settings.spec_tokens = "auto";
            save_settings(mdir, settings);
          } else if (sp == "off" || sp == "false" || sp == "0") {
            settings.spec_enabled = false;
            save_settings(mdir, settings);
          } else if (valid_spec_tokens_str(sp)) {
            settings.spec_enabled = true;
            settings.spec_tokens = sp;
            save_settings(mdir, settings);
          } else {
            term.error("error: enter auto, on, off, 1..8, or S:B (e.g. 4:3)");
          }
        } else if (s_ch == "4") {
          std::string mc = prompt_line("Max context tokens (0 = model default, e.g. 32768): ");
          if (!mc.empty()) {
            int v = std::atoi(mc.c_str());
            if (v == 0 || (v >= 64 && v <= 262144)) {
              settings.max_context = v;
              save_settings(mdir, settings);
            } else {
              term.error("error: must be 0 or in 64..262144");
            }
          }
        } else if (s_ch == "5") {
          std::string pt = prompt_line("Server port (1..65535, default 8080): ");
          if (!pt.empty()) {
            int v = std::atoi(pt.c_str());
            if (v >= 1 && v <= 65535) {
              settings.port = v;
              save_settings(mdir, settings);
            } else {
              term.error("error: invalid port");
            }
          }
        } else if (s_ch == "6") {
          settings.web_ui = !settings.web_ui;
          save_settings(mdir, settings);
        }
      }
    } else if (choice == "6") {
      ts::weights::run_model_command({"models", "list"}, term);
      std::string sub = prompt_line("Action ([v]erify <name>, [r]emove <name>, or Enter to go back): ");
      if (sub.empty()) continue;
      size_t sp = sub.find(' ');
      if (sp == std::string::npos) continue;
      std::string act = sub.substr(0, sp), name = sub.substr(sp + 1);
      if (act == "v" || act == "verify") ts::weights::run_model_command({"models", "verify", name}, term);
      else if (act == "r" || act == "remove") ts::weights::run_model_command({"models", "remove", name}, term);
    } else if (choice == "7") {
      print_help();
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (ts::print_version(argc, argv, "2stroke")) return 0;
  RealTerminal term;

  if (argc == 1) {
    if (term.interactive()) return run_interactive_menu(term);
    print_help();
    return 0;
  }

  const std::string cmd = argv[1];
  if (cmd == "--help" || cmd == "-h" || cmd == "help") {
    print_help();
    return 0;
  }
  if (cmd == "-v" || cmd == "version") {
    std::printf("2stroke v%s\n", ts::kVersion);
    return 0;
  }
  if (cmd == "update") {
    bool check_only = false;
    bool force = false;
    bool yes = false;
    for (int i = 2; i < argc; ++i) {
      std::string a = argv[i];
      if (a == "--check") check_only = true;
      else if (a == "--force") force = true;
      else if (a == "--yes" || a == "-y") yes = true;
      else if (a == "--help" || a == "-h") {
        std::printf("Usage: 2stroke update [--check] [--yes] [--force]\n"
                    "  --check   Check GitHub for a newer version without installing\n"
                    "  --yes     Skip confirmation prompts\n"
                    "  --force   Reinstall even if already up to date\n");
        return 0;
      } else {
        term.error("error: unknown option for update: " + a);
        return 2;
      }
    }
    return run_update(check_only, force, yes, term);
  }
  if (cmd == "pack" || cmd == "models") {
    return ts::weights::run_model_command(std::vector<std::string>(argv + 1, argv + argc), term);
  }
  if (cmd == "devices") {
#ifndef TWOSTROKE_WITH_SERVE
    term.error("error: this build does not include GPU support");
    return 1;
#else
    auto devs = detect_devices();
    print_devices(devs, pick_default_device(devs));
    return devs.empty() ? 1 : 0;
#endif
  }
  if (cmd == "catalog") {
    const std::string org = hf_org();
    std::vector<CatalogEntry> cat;
    if (!fetch_hf_catalog(org, &cat)) {
      term.error("error: failed to fetch catalog from huggingface.co/" + org);
      return 1;
    }
    if (cat.empty()) {
      term.print("no LLM models found on huggingface.co/" + org);
      return 0;
    }
    for (const auto& e : cat) {
      const char* badge = e.sw2_file.empty() ? "[HF -> .2sw]" : "[.2sw]";
      std::printf("%-48s %s\n", e.repo_id.c_str(), badge);
    }
    return 0;
  }
  if (cmd == "pull") {
    std::string repo, mdir;
    bool yes = false;
    for (int i = 2; i < argc; ++i) {
      std::string a = argv[i];
      if (a == "--yes") yes = true;
      else if (a.compare(0, 13, "--models-dir=") == 0) mdir = a.substr(13);
      else if (a == "--models-dir" && i + 1 < argc) mdir = argv[++i];
      else if (repo.empty() && a.compare(0, 2, "--") != 0) repo = a;
    }
    if (repo.empty()) {
      term.error("usage: 2stroke pull <hf-repo | url> [--models-dir DIR] [--yes]");
      return 2;
    }
    std::string out_2sw;
    return pull_from_hf(repo, get_models_dir(mdir), yes, &out_2sw, term) ? 0 : 1;
  }

  if (cmd == "serve" || cmd == "chat") {
#ifndef TWOSTROKE_WITH_SERVE
    term.error("error: this build does not include the GPU server");
    return 1;
#else
    std::string target, mdir;
    bool yes = false, keep_orig = false, remove_orig = false, direct = false;
    std::vector<std::string> pass;
    for (int i = 2; i < argc; ++i) {
      std::string a = argv[i];
      if (a == "--help" || a == "-h") {
        print_help();
        return 0;
      } else if (a == "--yes") {
        yes = true;
      } else if (a == "--keep-original") {
        keep_orig = true;
      } else if (a == "--remove-original") {
        remove_orig = true;
      } else if (a == "--direct") {
        direct = true;
      } else if (a.compare(0, 13, "--models-dir=") == 0) {
        mdir = a.substr(13);
      } else if (a == "--models-dir" && i + 1 < argc) {
        mdir = argv[++i];
      } else if (a.compare(0, 8, "--model=") == 0) {
        target = a.substr(8);
      } else if (a == "--model" && i + 1 < argc) {
        target = argv[++i];
      } else if (target.empty() && a.compare(0, 2, "--") != 0) {
        target = a;
      } else {
        pass.push_back(a);
      }
    }
    std::string path_2sw;
    if (direct && is_dir(target)) {
      path_2sw = target;
    } else if (!resolve_to_2sw(target, get_models_dir(mdir), yes, keep_orig, remove_orig, &path_2sw, term)) {
      return 1;
    }
    if (cmd == "chat") return run_chat_session(path_2sw, pass, term);
    return invoke_serve_2sw(path_2sw, pass);
#endif
  }

  term.error("unknown command '" + cmd + "'");
  print_help();
  return 2;
}
