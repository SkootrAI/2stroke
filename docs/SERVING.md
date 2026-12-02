# Serving with `2stroke`

`2stroke serve` exposes an OpenAI-compatible HTTP server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/metrics`) plus a built-in browser chat UI on `GET /` (disable with `--no-ui`).

## CLI flags

| Flag | Default | Description |
|---|---|---|
| `<model>` / `--model` | required | Installed model name, `.2sw` file, local HF folder (auto-packed), or HF repo/URL |
| `--device` | `0` | GPU index (after `HIP_VISIBLE_DEVICES`) |
| `--host` / `--port` | `127.0.0.1` / `8080` | Listen address |
| `--no-ui` / `--ui=false` | UI on | Disable the built-in browser chat page at `GET /` |
| `--api-key-file` | none | File containing the bearer token (auth disabled when omitted) |
| `--served-model-name` | auto | Model ID reported by `/v1/models` and in responses |
| `--max-seqs` | `16` | Maximum concurrent active sequences (`1..64`) |
| `--max-context` | model max / `32768` | Per-request context cap (prompt + completion, up to `262144`) |
| `--kv-dtype` | `fp16` | KV cache format: `fp16`, `fp16+int8`, `int8-pair`, `int4`, `nvfp4`, `turbo4` |
| `--kv-gb` | `0` (auto) | KV pool size in GiB (`0` allocates available GPU memory minus headroom) |
| `--default-max-tokens` | `4096` | Fallback `max_tokens` when omitted by the client |
| `--prefill-budget` | `512` | Prefill tokens per scheduler step while decode streams are active |
| `--prefill-chunk` | `2048` | Maximum prefill chunk size |
| `--max-queued` | `1024` | Request queue limit (returns 429/503 when full) |
| `--prefix-cache` | `true` | Retain idle conversation KV state for follow-up turns |
| `--prefix-cache-ttl` | `30` | Idle prefix-cache lifetime in minutes (`0` = evict only under pressure) |
| `--tenant-header` | `X-2stroke-Tenant` | Header used to scope prefix-cache entries per tenant |
| `--tenant-from-user` | `true` | Fall back to the OpenAI `user` field when the tenant header is absent |
| `--single-tenant` | `false` | Share one cache scope across requests without a tenant ID |
| `--spec` | `false` | Enable speculative decoding using the model's bundled MTP drafter (default `K=3`) |
| `--spec-tokens` | `0` | Speculative draft length `K` (`0` = off, `1..8` = on; uses bundled MTP or `--drafter`) |
| `--drafter` | none | Optional external drafter `.2sw` path (not needed for models with bundled MTP) |
| `--spec-max-batch` | `1` | Maximum active decode batch size for speculative rounds |
| `--spec-default` | `false` | Whether requests use speculation by default (enabled automatically by `--spec` or `--spec-tokens > 0`) |
| `--vision` | `true` | Enable image and video inputs when supported by the model |
| `--max-image-tokens` | `4096` | Maximum visual tokens per image |
| `--allow-image-urls` | `false` | Allow remote `http://` image/video URLs (data URLs are always accepted) |
| `--video-decoder` | `auto` | Video decoding for `video_url` parts: `auto` (uses system `ffmpeg` on `PATH`) or `off` |
| `--constrained` | `true` | Enable JSON Schema (`response_format`) and forced tool-call masking |
| `--debug-log` | `off` | `off` (no per-request logs), `metadata`, or `content` (requires `--debug-log-file`) |
| `--debug-log-file` | none | Output path for `--debug-log=content` (created `0600`) |
| `--allow-untested-model` | `false` | Allow model configs outside the tested allowlist |
| `--allow-unknown-template` | `false` | Fall back to the family chat template when a folder's template is unrecognized |

### Reasoning and sampling defaults

- `--default-reasoning` (`on`/`off`), `--default-reasoning-effort` (`high`), `--default-reasoning-budget` (`0`), `--max-reasoning-budget` (`0`), `--reasoning-answer-reserve` (`1024`), `--reasoning-off` (`auto`/`true-zero`), `--reasoning-conflicts` (`lenient`/`strict`).
- Sampling defaults (`--default-temperature`, `--default-top-p`, `--default-top-k`, `--default-min-p`, `--default-presence-penalty`, `--default-frequency-penalty`, `--default-repetition-penalty`) are loaded from the model's `generation_config.json` when available.

## Context limits and KV admission

- Prompts at or above `--max-context` are rejected with HTTP 400 (`context_length_exceeded`). 2stroke never silently truncates prompts.
- Each admitted request reserves the KV blocks needed for `min(max_context, prompt + max_tokens)`, preventing mid-request OOM failures. Idle prefix-cache sequences are evicted LRU-first when queued requests need memory.

## Prefix caching and tenant isolation

Finished conversations remain cached in memory up to `--prefix-cache-ttl` minutes so subsequent turns skip re-prefilling unchanged history.

Cache entries are scoped by tenant:
1. The `--tenant-header` header (`X-2stroke-Tenant`), if present.
2. Otherwise the OpenAI `user` field (when `--tenant-from-user=true`).
3. Otherwise uncached unless `--single-tenant` is enabled.

When running behind a gateway such as LiteLLM that injects `X-2stroke-Tenant` per team or key, pass `--tenant-from-user=false`, strip client-supplied `X-2stroke-Tenant` headers at the edge, and keep the 2stroke port reachable only from the gateway.

## Images, video, tools, and structured output

- **Images:** Pass PNG or JPEG images as base64 `data:` URLs in `image_url` message parts (or enable `--allow-image-urls` for HTTP URLs). Image pixel hashes are included in prefix-cache keys.
- **Video:** Models with video support (such as Gemma 4 31B IT and SenseNova-Loop-9B) accept two content part formats on `/v1/chat/completions`:
  - `video_url`: Pass a compressed video as a base64 `data:video/*` URL (or HTTP URL with `--allow-image-urls`), with optional `fps` (default `1.0`) and `max_frames` (default `16`):
    ```json
    {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,...", "fps": 1.0, "max_frames": 16}}
    ```
    When `--video-decoder=auto` (default), 2stroke invokes the system `ffmpeg` binary on `PATH` to extract sampled RGB frames (up to 32 MiB input, 60 s duration, 10 s decode timeout).
  - `video_frames`: Pass an array of pre-extracted image frame URLs (`{"type": "video_frames", "frames": ["data:image/jpeg;base64,...", ...]}`). Works even when `ffmpeg` is not installed or `--video-decoder=off`.
- **Structured output & tools:** `response_format` (`json_object` and `json_schema`) and `tool_choice` (`required` or named function) are enforced token by token via grammar masking.

## Reasoning controls

Supported on `/v1/chat/completions`:

| Field | Behavior |
|---|---|
| `reasoning_effort` | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or a float in `[0, 0.99]` |
| `reasoning` | Object with `{enabled, effort, max_tokens, exclude}` |
| `thinking` | Object with `{type: "enabled" \| "disabled" \| "adaptive", budget_tokens}` |
| `thinking_budget` | Maximum thinking tokens (`0` = off, negative = unlimited) |
| `chat_template_kwargs` | `{enable_thinking, reasoning_effort, thinking_budget, preserve_thinking}` |
| `include_reasoning` | `false` omits `reasoning_content` from the response |

When a reasoning budget is reached, the engine closes the thinking block cleanly and continues generating the final answer, JSON object, or tool call.

## Operations

- **Privacy:** No prompt or completion text is logged at any log level unless `--debug-log=content` is explicitly configured.
- **Shutdown:** `SIGINT` and `SIGTERM` cancel active requests cleanly (`finish_reason: "cancelled"`) and drain the server.
- **Stream recycling:** Set `TWOSTROKE_STREAM_RECYCLE=0` to disable periodic HIP stream recycling if desired.
