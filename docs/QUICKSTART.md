# Quickstart

Build 2stroke and start chatting or serving an OpenAI-compatible API in a few minutes. See [SERVING.md](SERVING.md) for the full flag reference.

## 1. Prerequisites

- Linux with an AMD Radeon AI PRO R9700 (`gfx1201`) or AMD Strix Halo iGPU (`gfx1151`)
- ROCm HIP (tested with ROCm 7.1), `clang` 21 (`/usr/lib/llvm-21/bin/clang++`), CMake, and Ninja
- System development packages for ICU, `libpng`, and `libjpeg`
- `curl` (used by `2stroke pull` and `2stroke catalog` for Hugging Face downloads)

## 2. Install

One-line install (builds and installs `2stroke` to `~/.local/bin`):

```bash
curl -fsSL https://skootr.ai/2stroke.sh | bash
```

Or build from a local checkout:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_COMPILER=/usr/lib/llvm-21/bin/clang++ \
      -DCMAKE_HIP_COMPILER=/usr/lib/llvm-21/bin/clang++
ninja -C build 2stroke
cmake --install build --prefix ~/.local
```

By default the build targets both `gfx1201` and `gfx1151`. Pass `-DCMAKE_HIP_ARCHITECTURES=gfx1201` (or `gfx1151`) to build for a single architecture.

## 3. Run interactively

```bash
2stroke
```

The interactive menu detects your AMD GPUs on startup and lets you:
- Select which compute device (GPU) to run on
- Serve an installed `.2sw` model (API + built-in browser chat UI at `http://127.0.0.1:8080/`)
- Chat directly in the terminal
- Browse and pull LLM models from `https://huggingface.co/SkootrAI` or any Hugging Face URL
- Import and convert a local model folder into `.2sw`
- List, verify, or remove installed models

You can also list detected GPUs from the CLI with `2stroke devices`.

## 4. Command-line usage

Every model runs from a `.2sw` weight file. If you pass a local Hugging Face folder or a Hugging Face repo/URL, `2stroke` automatically converts and verifies it into `~/.local/share/2stroke/models/<name>.2sw` on first load (and asks whether to remove the original weight files when interactive):

```bash
# Serve a model (name, .2sw file, local folder, or Hugging Face repo/URL)
2stroke serve /path/to/Qwen3-8B --device=0 --port=8080

# Serve a model with turbo4 KV cache and bundled MTP speculative decoding
2stroke serve Inkling-2-Mini-premix --kv-dtype=turbo4 --spec --device=0

# Quick terminal chat
2stroke chat Inkling-2-Mini-premix --device=0

# Pull a premix model into the local library without starting a server
2stroke pull SkootrAI/Inkling-2-Mini-premix

# Convert/pack a local folder explicitly (Inkling 2 Mini, SenseNova-Loop-9B, Gemma 4, Qwen3, Qwen3.8)
2stroke pack /path/to/model-folder --out model.2sw
```

Once serving, open `http://127.0.0.1:8080/` in a browser for quick chat, or call the API directly:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"qwen3-8b","messages":[{"role":"user","content":"Hello"}]}'
```

## 5. Optional: authentication and gateway compatibility

For multi-user or gateway deployments (such as LiteLLM):

- Create a bearer key file (`umask 077; head -c 32 /dev/urandom | base64 > ~/.2stroke-key`) and pass `--api-key-file=$HOME/.2stroke-key`.
- Pass `--no-ui` to disable the browser chat page on `GET /`.
- Bind to `127.0.0.1` or a private interface, keep `/metrics` off public networks, and pass `--tenant-from-user=false` if your gateway sets `X-2stroke-Tenant` for prefix-cache isolation.
- With LiteLLM, point a `hosted_vllm/<model>` entry at `http://127.0.0.1:8080/v1`.
