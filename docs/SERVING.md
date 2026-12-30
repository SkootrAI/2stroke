# Serving with `2stroke`

`2stroke serve` exposes an OpenAI-compatible HTTP server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/metrics`) plus a built-in browser chat UI on `GET /` (disable with `--no-ui`).

## CLI flags

### Core & networking

| Flag | Default | Valid options | Description |
|---|---|---|---|
| `<model>` / `--model` | required | name, `.2sw`, folder, or HF URL | Model to load (folders/URLs auto-pack to `.2sw`) |
| `--device` | `0` | integer `>= 0` | GPU index (after `HIP_VISIBLE_DEVICES` / `CUDA_VISIBLE_DEVICES`) |
| `--host` | `127.0.0.1` | IP / hostname | Bind address |
| `--port` | `8080` | `0..65535` | Listen port (`0` picks an ephemeral port) |
| `--served-model-name` | model name | string | Model ID reported by `/v1/models` and in responses |
| `--ui` / `--no-ui` | `true` | `true \| false` | Enable or disable the built-in browser chat UI on `GET /` |
| `--api-key-file` | none | file path | File containing bearer token (auth disabled when omitted) |
| `--max-connections` | `256` | `1..65536` | Maximum simultaneous HTTP connections |
| `--max-body` | `64M` | size (e.g. `16M`, `128M`) | Maximum HTTP request body size |

### Memory, KV cache & scheduling

| Flag | Default | Valid options | Description |
|---|---|---|---|
| `--kv-dtype` | `fp16` | `fp16 \| fp16+int8 \| int8-pair \| fp16+int4s \| fp16+nvfp4s \| int4 \| nvfp4 \| turbo4` | KV cache quantization format (`turbo4` recommended for large/long-context models) |
| `--kv-gb` | `0` (auto) | float `>= 0` | KV pool size in GiB (`0` uses available GPU memory minus headroom) |
| `--ngram-offload` | `auto` | `auto \| gpu \| ram \| disk` | Placement for PLE n-gram tables (e.g. Qwen4): GPU if it fits, else RAM, else disk |
| `--max-seqs` | `16` | `1..64` | Maximum concurrent active sequences |
| `--max-context` | model max | `64..model max` | Per-request context cap (prompt + completion) |
| `--default-max-tokens` | `4096` | `0..16777216` | Fallback `max_tokens` when omitted by the client |
| `--prefill-budget` | `512` | `1..1048576` | Prefill tokens per scheduler step while decode streams are active |
| `--prefill-chunk` | model default | `16..8192` | Maximum prefill chunk size |
| `--warm-graphs` | `max-context` | `0..max-context` | Warm GPU decode graphs up to this sequence length at startup (`0` skips warmup) |
| `--max-queued` | `1024` | `1..1048576` | Request queue limit (returns HTTP 429/503 when full) |

### Prefix caching & tenant isolation

| Flag | Default | Valid options | Description |
|---|---|---|---|
| `--prefix-cache` | `true` | `true \| false` | Retain idle conversation KV state for follow-up turns |
| `--prefix-cache-headroom` | `2048` | `0..16777216` | Extra tokens to reserve per cacheable sequence for follow-up prompts and replies when KV space permits. Larger reservations can reduce concurrency. |
| `--prefix-cache-ttl` | `30` | `0..10080` (minutes) | Idle prefix-cache lifetime (`0` evicts only under memory pressure) |
| `--tenant-header` | `X-2stroke-Tenant` | HTTP header name | Header used to scope prefix-cache entries per tenant |
| `--tenant-from-user` | `true` | `true \| false` | Fall back to the OpenAI `user` field when the tenant header is absent |
| `--single-tenant` | `false` | `true \| false` | Share one cache scope across requests without a tenant ID |

### Speculative decoding (MTP)

| Flag | Default | Valid options | Description |
|---|---|---|---|
| `--spec` | `false` | `true \| false` | Shortcut to enable speculative decoding (`--spec-tokens=auto`) |
| `--spec-tokens` | `0` | `off \| auto \| 0..8 \| S:B` | Draft length: `off`/`0` = disabled, `auto`/`on` = hardware-tuned, `1..8` = fixed draft count, `S:B` = single-stream `S` (`1..8`) and batched `B` (`0..8`) |
| `--drafter` | none | `.2sw` path | External drafter path (not needed for models with native/bundled MTP) |
| `--spec-max-batch` | `8` | `1..16` | Maximum active decode batch size for speculative rounds |
| `--spec-default` | follows `--spec` | `true \| false` | Whether requests use speculation by default (can be overridden per request) |
| `--spec-truncated` | `true` | `true \| false` | Allow truncated speculative verification batches |

Qwen4 only loads draft weights and reserves the extra KV layer when speculation is enabled at startup. Use `--spec --spec-default=false` to keep the drafter available for individual requests.

### Vision, video, grammar & logging

| Flag | Default | Valid options | Description |
|---|---|---|---|
| `--vision` | `true` | `true \| false` | Enable image and video inputs when supported by the model |
| `--max-image-tokens` | `4096` | integer `> 0` | Maximum visual tokens per image |
| `--allow-image-urls` | `false` | `true \| false` | Allow remote `http://`/`https://` media URLs (`data:` URLs are always allowed) |
| `--video-decoder` | `auto` | `auto \| off` | Decode `video_url` parts via `ffmpeg` on `PATH` (`auto`) or disable (`off`) |
| `--constrained` | `true` | `true \| false` | Enable JSON Schema (`response_format`) and forced tool-call grammar masking |
| `--debug-log` | `off` | `off \| metadata \| content` | Per-request logging (`content` requires `--debug-log-file`) |
| `--debug-log-file` | none | file path | Output file for `--debug-log=content` (created mode `0600`) |
| `--allow-untested-model` | `false` | `true \| false` | Allow model configs outside the tested allowlist |
| `--allow-unknown-template` | `false` | `true \| false` | Fall back to the family chat template when a template is unrecognized |

### Reasoning & sampling defaults

| Flag | Default | Valid options | Description |
|---|---|---|---|
| `--default-reasoning` | model default | `on \| off` | Default thinking/reasoning mode when not set in the request |
| `--default-reasoning-effort` | `high` | `none \| minimal \| low \| medium \| high \| xhigh \| max` | Default reasoning effort level |
| `--default-reasoning-budget` | `0` | integer `>= 0` | Default max thinking tokens (`0` = unlimited) |
| `--max-reasoning-budget` | `0` | integer `>= 0` | Server-side ceiling on per-request thinking budget (`0` = unlimited) |
| `--reasoning-answer-reserve` | `1024` | integer `>= 0` | Tokens reserved for the final answer after closing a thinking block |
| `--reasoning-budget-message` | built-in wrap-up sentence | string (`""` disables) | Text forced before the closing thinking tag when a reasoning budget is hit (ignored for tiny budgets or thinking off) |
| `--reasoning-off` | `auto` | `auto \| true-zero` | How disabled reasoning suppresses thinking tags |
| `--reasoning-conflicts` | `lenient` | `lenient \| strict` | How conflicting reasoning fields in a request are handled |
| `--default-temperature` | model config | float `>= 0` | Default sampling temperature |
| `--default-top-p` | model config | `(0, 1]` | Default nucleus sampling threshold |
| `--default-top-k` | model config | integer `>= 0` | Default top-k sampling (`0` = disabled) |
| `--default-min-p` | model config | `[0, 1]` | Default min-p sampling threshold |
| `--default-presence-penalty` | model config | `[-2, 2]` | Default presence penalty |
| `--default-frequency-penalty` | model config | `[-2, 2]` | Default frequency penalty |
| `--default-repetition-penalty` | model config | float `> 0` | Default repetition penalty |

## Context limits and KV admission

- Prompts at or above `--max-context` are rejected with HTTP 400 (`context_length_exceeded`). 2stroke never silently truncates prompts.
- Each admitted request reserves KV blocks for `min(max_context, prompt + max_tokens)`, preventing mid-request OOM failures. Idle prefix-cache entries are evicted LRU-first when queued requests need memory.

## Prefix caching and tenant isolation

Finished conversations remain cached up to `--prefix-cache-ttl` minutes so follow-up turns skip re-prefilling unchanged history. Cache entries are scoped by:
1. The `--tenant-header` header (`X-2stroke-Tenant`), if present.
2. Otherwise the OpenAI `user` field (when `--tenant-from-user=true`).
3. Otherwise uncached unless `--single-tenant=true`.

Behind a gateway such as LiteLLM that injects `X-2stroke-Tenant` per key/team, pass `--tenant-from-user=false` and strip client-supplied `X-2stroke-Tenant` headers at the edge.

## Images, video, tools, and structured output

- **Images:** Pass PNG or JPEG images as base64 `data:` URLs in `image_url` parts (or enable `--allow-image-urls` for HTTP URLs). Image pixel hashes are included in prefix-cache keys.
- **Video:** Models with video support accept `video_url` (`data:video/*`, optional `fps` default `1.0` and `max_frames` default `16`, decoded via `ffmpeg` when `--video-decoder=auto`) or `video_frames` (an array of pre-extracted image frame URLs, no `ffmpeg` needed).
- **Structured output & tools:** `response_format` (`json_object` and `json_schema`) and `tool_choice` (`required` or named function) are enforced token by token.

## Per-request reasoning controls

Supported on `/v1/chat/completions`:

| Field | Valid values / behavior |
|---|---|
| `reasoning_effort` | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or a float in `[0, 0.99]` |
| `reasoning` | Object: `{enabled, effort, max_tokens, exclude}` |
| `thinking` | Object: `{type: "enabled" \| "disabled" \| "adaptive", budget_tokens}` |
| `thinking_budget` | Max thinking tokens (`0` = off, negative = unlimited) |
| `chat_template_kwargs` | `{enable_thinking, reasoning_effort, thinking_budget, preserve_thinking}` |
| `include_reasoning` | `false` omits `reasoning_content` from the response |

When a reasoning budget is reached, 2stroke injects the wrap-up message (configurable via `--reasoning-budget-message`, enabled by default), closes the thinking block cleanly, and continues generating the final answer, JSON object, or tool call.

## Operations

- **Privacy:** No prompt or completion text is logged unless `--debug-log=content` is explicitly enabled.
- **Shutdown:** `SIGINT` and `SIGTERM` cancel active requests cleanly (`finish_reason: "cancelled"`) and drain the server.

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `TWOSTROKE_LOG` | `info` | Log level (`error`, `warn`, `info`, `debug`, `trace`). |
| `TWOSTROKE_STREAM_RECYCLE` | backend default (`32768` on HIP) | Steps between periodic HIP stream recycles (`0` disables). |
| `HIP_ENABLE_DEFERRED_LOADING` | `0` (set by 2stroke on HIP) | Disables deferred HIP kernel loading to avoid first-use stalls; explicit env value overrides. |
| `HSA_ENABLE_SDMA` | `0` (set by 2stroke on HIP) | Disables ROCm SDMA engines for H2D/D2H copies to avoid GFX1201 queue hangs; explicit env value overrides. |
| `TS_QWEN4_QSA` | `1` (on CUDA, ROCm, Metal) | Enables Qwen4 QSA block-4 sparse prefill (`0` forces dense prefill). |
| `TS_QWEN4_QSA_CONTINUOUS` | `0` | Experimental. Set to `1` to index decoded and verified tokens for later sparse prefills. Adds work to decode. Requires QSA and prefix reuse to benefit subsequent requests. |
| `TS_PROMPT_LOOKUP` | `-1` (disabled) | Enables prompt-lookup speculative drafting when set `>= 0`. |
| `TS_DRAFT_HEAD_ROWS` | 65536 for Qwen4 | Limits greedy Qwen4 MTP proposals to the first rows of the vocabulary. Positive limits below the vocabulary size round down to a multiple of 256, with a minimum of 1024. Use `0` for the full head. Sampled proposals and target verification use the full vocabulary. |
| `TS_MTL_GQA_DECODE` | auto | Overrides Metal GQA decode kernel selection. |
| `TS_MTL_EARLY_FLUSH` | `1` | Flushes Metal command buffers earlier during decode (`0` disables). |
| `TS_MTL_PROFILE` | `0` | Enables Metal per-pass timing output (`1` enables). |
| `TWOSTROKE_INKLING_DENSE` | unset | Forces dense path for Inkling 2 Mini when set. |
| `TWOSTROKE_HEAP_KEEP` | unset | Keeps host heap allocations across resets when set. |
| `TWOSTROKE_REF_THREADS` | auto | Thread count for CPU reference kernels in host tests/tools. |
| `TWOSTROKE_HF_ORG` | `SkootrAI` | Default Hugging Face org for `2stroke pull` / `catalog`. |
| `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` | unset | Hugging Face authentication token for gated or private repos. |
| `GITHUB_TOKEN` | unset | GitHub token for `2stroke update` release API queries. |
| `TWOSTROKE_REF` / `TWOSTROKE_UPDATE_URL` | release default | Overrides git ref or URL used by `2stroke update`. |
