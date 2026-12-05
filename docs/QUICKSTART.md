# Quickstart

Install `2stroke` and start chatting or serving an OpenAI-compatible API in a few minutes. See [SERVING.md](SERVING.md) for the full CLI flag reference.

## 1. Prerequisites

- **Linux (AMD ROCm):** ROCm HIP, `clang` 21, CMake, Ninja, `curl`, and dev packages for ICU, `libpng`, `libjpeg`, `zlib`.
- **Linux (NVIDIA CUDA):** NVIDIA CUDA Toolkit (12.0+, 13.0+ for Blackwell `sm_120`), CMake, Ninja, `curl`, and dev packages for ICU, `libpng`, `libjpeg`, `zlib`.
- **macOS (Apple Silicon):** Xcode Command Line Tools (`xcode-select --install`), Homebrew (`cmake`, `ninja`, `icu4c`, `libpng`, `jpeg-turbo`).

## 2. Install

One-line installer (auto-detects ROCm, CUDA, or Apple Metal, installs missing dependencies, builds from source, and installs `2stroke` to `~/.local/bin`):

```bash
curl -fsSL https://skootr.ai/2stroke.sh | bash
```

Override backend detection with `TWOSTROKE_BACKEND=hip|cuda|metal` if needed. To check for newer releases and update later, run `2stroke update` (or `2stroke update --check`).

### Build from a local checkout

**AMD ROCm (Linux):**
```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_COMPILER=/usr/lib/llvm-21/bin/clang++ \
      -DCMAKE_HIP_COMPILER=/usr/lib/llvm-21/bin/clang++
ninja -C build 2stroke
cmake --install build --prefix ~/.local
```

**Apple Silicon Metal (macOS):**
```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DTWOSTROKE_ENABLE_HIP=OFF -DTWOSTROKE_ENABLE_METAL=ON \
      -DCMAKE_PREFIX_PATH="$(brew --prefix icu4c);$(brew --prefix jpeg-turbo);$(brew --prefix)"
ninja -C build 2stroke
cmake --install build --prefix ~/.local
```

**NVIDIA CUDA (Linux):**
```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DTWOSTROKE_ENABLE_HIP=OFF -DTWOSTROKE_ENABLE_CUDA=ON \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
      -DCMAKE_CUDA_ARCHITECTURES=120a
ninja -C build 2stroke
cmake --install build --prefix ~/.local
```

## 3. Run interactively

```bash
2stroke
```

The interactive menu detects your GPU on startup and lets you select a device, browse and pull models from Hugging Face (`https://huggingface.co/SkootrAI` or any repo URL), import/pack local folders into `.2sw`, verify models, chat in the terminal, or launch the HTTP server + browser UI.

List detected GPUs from the CLI with `2stroke devices`.

## 4. Command-line usage

Every model runs from a `.2sw` weight file. Passing a local Hugging Face folder or repo URL automatically packs and verifies it into `~/.local/share/2stroke/models/<name>.2sw` on first load.

```bash
# Pull a Skootr premix into your local library
2stroke pull SkootrAI/Qwen4-35B-A3B-premix

# Serve with 4-bit turbo4 KV cache and native MTP speculative decoding
2stroke serve Qwen4-35B-A3B-premix --kv-dtype=turbo4 --spec --port=8080

# Quick terminal chat
2stroke chat Qwen4-35B-A3B-premix

# Pack a local Hugging Face folder explicitly
2stroke pack /path/to/model-folder --out model.2sw
2stroke models verify model.2sw
```

Once serving, open `http://127.0.0.1:8080/` for the built-in browser chat UI, or call the API directly:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello"}]}'
```

## 5. Gateway and production notes (LiteLLM)

- Create a bearer token file (`umask 077; head -c 32 /dev/urandom | base64 > ~/.2stroke-key`) and pass `--api-key-file=$HOME/.2stroke-key`.
- Pass `--no-ui` to disable the browser chat page on `GET /`.
- Keep the listen port on `127.0.0.1` or a private interface, and pass `--tenant-from-user=false` when a gateway injects `X-2stroke-Tenant` for prefix-cache isolation.
- In LiteLLM, point a `hosted_vllm/<model>` entry at `http://127.0.0.1:8080/v1`.
